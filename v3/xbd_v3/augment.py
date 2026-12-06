"""Augmentations et construction des vues, faites sur GPU et ALIGNÉES entre avant, après et masque.

Un lot arrive en uint8 (B, 7, 128, 128) = [avant RGB | après RGB | masque]. On en tire 1 ou 2 « vues » :
  - vue CONTEXTE : toute la fenêtre 128 px, redimensionnée (voit les débris, l'eau, les voisins) ;
  - vue SERRÉE   : un zoom autour de la boîte du bâtiment (voit le détail du toit).
Les mêmes retournements/rotations s'appliquent à l'avant, l'après et au masque (sinon la comparaison
avant/après n'aurait plus de sens). La lumière, elle, varie indépendamment pour l'avant et l'après.
"""
import torch
from torchvision.ops import roi_align

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

PHOTO = {  # amplitudes : luminosité, contraste, gamma, gain par canal (balance des blancs)
    "none": None,
    "mild": (0.10, 0.10, 0.10, 0.03),
    "strong": (0.25, 0.25, 0.25, 0.08),
}


def dihedral(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Applique à chaque échantillon l'une des 8 isométries (4 rotations x miroir). k : (B,) entiers 0..7."""
    out = torch.empty_like(x)
    for t in range(8):
        idx = (k == t).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        y = x[idx]
        if t >= 4:
            y = y.flip(-1)
        out[idx] = torch.rot90(y, t % 4, dims=(-2, -1))
    return out


def photometric(rgb: torch.Tensor, strength: str) -> torch.Tensor:
    """Jitter de luminosité / contraste / gamma / balance des blancs, tiré séparément pour chaque image."""
    amp = PHOTO[strength]
    if amp is None:
        return rgb
    B, dev = rgb.shape[0], rgb.device
    u = lambda *s: torch.rand(*s, device=dev) * 2 - 1
    br, ct = 1 + u(B, 1, 1, 1) * amp[0], 1 + u(B, 1, 1, 1) * amp[1]
    gm, ch = torch.exp(u(B, 1, 1, 1) * amp[2]), 1 + u(B, 3, 1, 1) * amp[3]
    mean = rgb.mean(dim=(1, 2, 3), keepdim=True)
    x = ((rgb - mean) * ct + mean) * br * ch
    return x.clamp(0, 1) ** gm


def mask_bbox(m: torch.Tensor) -> torch.Tensor:
    """Boîte englobante (x1, y1, x2, y2) du masque, en pixels (x2, y2 exclus). m : (B,1,H,W)."""
    B, _, H, W = m.shape
    mb = m[:, 0] > 0.5
    cols, rows = mb.any(dim=1), mb.any(dim=2)                     # (B,W), (B,H)
    aw = torch.arange(W, device=m.device).expand(B, W)
    ah = torch.arange(H, device=m.device).expand(B, H)
    big_w, neg_w = torch.full_like(aw, 10 ** 6), torch.full_like(aw, -1)
    big_h, neg_h = torch.full_like(ah, 10 ** 6), torch.full_like(ah, -1)
    x1, x2 = torch.where(cols, aw, big_w).min(1).values, torch.where(cols, aw, neg_w).max(1).values + 1
    y1, y2 = torch.where(rows, ah, big_h).min(1).values, torch.where(rows, ah, neg_h).max(1).values + 1
    empty = ~cols.any(dim=1)                                      # masque vide : on vise le centre
    x1 = torch.where(empty, torch.full_like(x1, W // 2 - 1), x1)
    x2 = torch.where(empty, torch.full_like(x2, W // 2 + 1), x2)
    y1 = torch.where(empty, torch.full_like(y1, H // 2 - 1), y1)
    y2 = torch.where(empty, torch.full_like(y2, H // 2 + 1), y2)
    return torch.stack([x1, y1, x2, y2], 1).float()


def ctx_boxes(B: int, size: int, device, train: bool, scale=(0.9, 1.0)) -> torch.Tensor:
    """Boîtes de la vue contexte : toute la fenêtre (test) ou un léger recadrage aléatoire (train)."""
    if not train:
        return torch.tensor([0.0, 0.0, float(size), float(size)], device=device).repeat(B, 1)
    s = (torch.rand(B, device=device) * (scale[1] - scale[0]) + scale[0]) * size
    x1, y1 = torch.rand(B, device=device) * (size - s), torch.rand(B, device=device) * (size - s)
    return torch.stack([x1, y1, x1 + s, y1 + s], 1)


def tight_boxes(bbox: torch.Tensor, size: int, train: bool, margin=1.6, pad=8.0, min_side=36.0):
    """Boîtes carrées autour du bâtiment (1,6 x sa taille + 8 px, au moins 36 px), restées dans la fenêtre."""
    cx, cy = (bbox[:, 0] + bbox[:, 2]) / 2, (bbox[:, 1] + bbox[:, 3]) / 2
    side = (torch.maximum(bbox[:, 2] - bbox[:, 0], bbox[:, 3] - bbox[:, 1]) * margin + pad).clamp(min=min_side)
    if train:
        side = side * (0.9 + 0.2 * torch.rand_like(side))
        cx = cx + (torch.rand_like(cx) * 2 - 1) * 3
        cy = cy + (torch.rand_like(cy) * 2 - 1) * 3
    side = side.clamp(max=float(size))
    x1 = torch.minimum(torch.clamp(cx - side / 2, min=0), size - side)
    y1 = torch.minimum(torch.clamp(cy - side / 2, min=0), size - side)
    return torch.stack([x1, y1, x1 + side, y1 + side], 1)


def crop(x: torch.Tensor, boxes: torch.Tensor, out_size: int) -> torch.Tensor:
    """Recadre + redimensionne (bilinéaire) tous les canaux d'un coup, donc de façon parfaitement alignée."""
    idx = torch.arange(x.shape[0], device=x.device, dtype=x.dtype).unsqueeze(1)
    return roi_align(x, torch.cat([idx, boxes.to(x.dtype)], 1), output_size=(out_size, out_size),
                     spatial_scale=1.0, sampling_ratio=2, aligned=True)


def normalize(rgb: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(MEAN, device=rgb.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=rgb.device).view(1, 3, 1, 1)
    return (rgb - mean) / std


@torch.no_grad()
def make_views(xb: torch.Tensor, ctx_size: int, tight_size: int, scales: int,
               train: bool, photo: str = "mild", tta: int = 0):
    """xb : (B,7,H,W) uint8 déjà sur le GPU  ->  liste de vues [(avant, après, masque), ...].

    train=True : isométrie aléatoire, lumière aléatoire, léger recadrage aléatoire.
    train=False : déterministe ; tta=0..7 choisit l'une des 8 isométries (test-time augmentation).
    """
    x = xb.float().div_(255.0)
    B, _, H, W = x.shape
    if train:
        x = dihedral(x, torch.randint(0, 8, (B,), device=x.device))
        x = torch.cat([photometric(x[:, 0:3], photo), photometric(x[:, 3:6], photo), x[:, 6:7]], 1)
    elif tta:
        x = dihedral(x, torch.full((B,), int(tta), device=x.device, dtype=torch.long))
    raw = [crop(x, ctx_boxes(B, W, x.device, train), ctx_size)]
    if scales == 2:
        raw.append(crop(x, tight_boxes(mask_bbox(x[:, 6:7]), W, train), tight_size))
    return [(normalize(v[:, 0:3]), normalize(v[:, 3:6]), v[:, 6:7].clamp(0, 1)) for v in raw]
