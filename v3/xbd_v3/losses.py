"""Perte (entropie croisée lissée + terme ordinal) et conversion des sorties en probabilités."""
import torch
import torch.nn.functional as F


def ordinal_soft_targets(y, eps=(0.04, 0.16, 0.16, 0.04), sigma=0.8):
    """NOUVEAUTÉ v3 : étiquettes douces ORDONNÉES. Au lieu de répartir l'incertitude uniformément (no-damage
    pourrait alors « ressembler » à destroyed), on la donne surtout aux classes VOISINES : minor/major se
    confondent vraiment, no-damage/destroyed jamais. Plus d'incertitude pour minor et major (eps plus grand)."""
    B = y.shape[0]
    cls = torch.arange(4, device=y.device).float()
    k = torch.exp(-((cls[None, :] - y[:, None].float()) ** 2) / (2 * sigma ** 2))
    k[torch.arange(B, device=y.device), y] = 0
    k = k / k.sum(dim=1, keepdim=True)
    e = torch.tensor(eps, device=y.device)[y]
    t = k * e[:, None]
    t[torch.arange(B, device=y.device), y] = 1 - e
    return t


def damage_loss(logits, ord_logits, y, smoothing=0.1, ord_weight=0.5, soft=False):
    if soft:
        ce = -(ordinal_soft_targets(y) * F.log_softmax(logits.float(), dim=1)).sum(dim=1).mean()
    else:
        ce = F.cross_entropy(logits.float(), y, label_smoothing=smoothing)
    tgt = torch.stack([y > 0, y > 1, y > 2], dim=1).float()      # cumulatif : « au moins minor », « au moins major », « détruit »
    return ce + ord_weight * F.binary_cross_entropy_with_logits(ord_logits.float(), tgt)


def to_probs(logits, ord_logits):
    """Moyenne de la tête classe (softmax) et de la tête ordinale (probas cumulées rendues décroissantes)."""
    p_cls = logits.float().softmax(dim=1)
    c = torch.cummin(ord_logits.float().sigmoid(), dim=1).values
    p_ord = torch.stack([1 - c[:, 0], c[:, 0] - c[:, 1], c[:, 1] - c[:, 2], c[:, 2]], dim=1).clamp_min(1e-6)
    p = 0.5 * (p_cls + p_ord)
    return p / p.sum(dim=1, keepdim=True)
