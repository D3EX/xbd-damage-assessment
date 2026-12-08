"""Modèle v3 (base v2 + géométrie de prise de vue) : encodeur siamois (poids partagés) + fusion par cross-attention + pooling guidé par le masque.

Pour chaque vue (contexte, et zoom serré si scales=2) :
  1. un MÊME encodeur ViT (DINOv2) transforme l'image AVANT et l'image APRÈS en jetons (un par patch) ;
  2. fusion : chaque jeton « changement » regarde les jetons avant puis après (cross-attention), ce qui
     tolère un petit décalage entre les deux images (angle de prise de vue) ;
  3. pooling : moyenne de tous les jetons (contexte) ET moyenne pondérée par le masque du bâtiment
     (on ne résume que ce qui est sur le toit) ;
  4. toutes les vues sont concaténées puis passent dans une tête qui sort 4 logits de classe + 3 logits
     ordinaux (y>0, y>1, y>2), car les niveaux de dégât sont ordonnés.

Variantes pour l'étude d'ablation :  fusion = late | xattn ,  use_mask = 0|1 ,  scales = 1|2.
  late + sans masque + 1 échelle  ≈ siamois classique [avant, après, après-avant] (point de comparaison).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossBlock(nn.Module):
    def __init__(self, d, heads, mlp_ratio=2.0):
        super().__init__()
        self.nq, self.nkv, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, int(d * mlp_ratio)), nn.GELU(), nn.Linear(int(d * mlp_ratio), d))

    def forward(self, q, kv):
        k = self.nkv(kv)
        q = q + self.attn(self.nq(q), k, k, need_weights=False)[0]
        return q + self.mlp(self.n2(q))


class ChangeFusion(nn.Module):
    """Jetons « changement » initialisés avec [après, avant, après-avant], puis cross-attention vers avant et après."""

    def __init__(self, c, heads, layers):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(3 * c, c), nn.GELU())
        self.to_pre = nn.ModuleList([CrossBlock(c, heads) for _ in range(layers)])
        self.to_post = nn.ModuleList([CrossBlock(c, heads) for _ in range(layers)])

    def forward(self, pre, post):
        z = self.proj(torch.cat([post, pre, post - pre], dim=-1))
        for a, b in zip(self.to_pre, self.to_post):
            z = b(a(z, pre), post)
        return z


class DamageNet(nn.Module):
    def __init__(self, backbone="vit_small_patch14_dinov2.lvd142m", pretrained=True, scales=2,
                 use_mask=True, fusion="xattn", fusion_layers=1, drop=0.1, drop_path=0.1, hidden=512, aux_dim=0, grad_ckpt=False):
        super().__init__()
        import timm
        assert fusion in ("late", "xattn") and scales in (1, 2)
        self.bb = timm.create_model(backbone, pretrained=pretrained, num_classes=0,
                                    dynamic_img_size=True, drop_path_rate=drop_path)
        if grad_ckpt:  # NOUVEAUTÉ v4 : recalcule les activations au lieu de les stocker (ViT-B tient sur une T4)
            self.bb.set_grad_checkpointing(True)
        self.C = c = self.bb.num_features
        self.pfx = getattr(self.bb, "num_prefix_tokens", 1)
        self.ps = self.bb.patch_embed.patch_size[0]
        self.scales, self.use_mask, self.fusion = scales, use_mask, fusion
        if fusion == "xattn":
            self.fuse = ChangeFusion(c, max(1, c // 64), fusion_layers)
        per_view = (3 if fusion == "late" else 2) * c * (2 if use_mask else 1)
        d = per_view * scales
        self.aux_dim = aux_dim
        if aux_dim:  # NOUVEAUTÉ v3 : géométrie de prise de vue (voir aux.py)
            self.aux = nn.Sequential(nn.Linear(aux_dim, 64), nn.GELU(), nn.Dropout(0.1))
            d += 64
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, hidden), nn.GELU(),
                                  nn.Dropout(drop), nn.Linear(hidden, 4 + 3))

    def encode(self, pre, post):
        B = pre.shape[0]
        t = self.bb.forward_features(torch.cat([pre, post], dim=0))[:, self.pfx:]
        return t[:B].float(), t[B:].float()

    def view_features(self, pre, post, mask):
        a, b = self.encode(pre, post)                                   # (B, N, C) chacun
        g = pre.shape[-1] // self.ps
        assert a.shape[1] == g * g, (a.shape, g)
        w = F.adaptive_avg_pool2d(mask.float(), (g, g)).flatten(1) + 1e-6   # part de chaque patch sur le bâtiment
        w = (w / w.sum(1, keepdim=True)).unsqueeze(-1)
        ga, gb = a.mean(1), b.mean(1)
        if self.fusion == "late":
            feats = [ga, gb, gb - ga]
        else:
            z = self.fuse(a, b).float()
            feats = [z.mean(1), gb - ga]
        if self.use_mask:
            ma, mb = (a * w).sum(1), (b * w).sum(1)
            feats += [ma, mb, mb - ma] if self.fusion == "late" else [(z * w).sum(1), mb - ma]
        return torch.cat(feats, dim=1)

    def forward(self, views, aux=None):
        h = torch.cat([self.view_features(*v) for v in views], dim=1)
        if self.aux_dim:
            if aux is None:
                aux = torch.zeros(h.shape[0], self.aux_dim, device=h.device)
            if self.training:  # le modèle ne doit pas dépendre uniquement de ces variables : on les coupe 10 % du temps
                aux = aux * (torch.rand(aux.shape[0], 1, device=aux.device) > 0.1).float()
            h = torch.cat([h, self.aux(aux.float())], dim=1)
        out = self.head(h)
        return out[:, :4], out[:, 4:]

    def param_groups(self, lr_bb, lr_head, llrd=0.8, wd=0.05):
        """LR par couche (decroissant vers l'entrée du backbone) ; pas de weight decay sur biais/normes."""
        depth = len(self.bb.blocks)
        groups = {}

        def add(name, p, lr):
            no_wd = p.ndim <= 1 or name.endswith(".bias") or "pos_embed" in name or "cls_token" in name
            key = (round(lr, 12), no_wd)
            groups.setdefault(key, {"params": [], "lr": lr, "base_lr": lr,
                                    "weight_decay": 0.0 if no_wd else wd})["params"].append(p)

        for n, p in self.bb.named_parameters():
            if n.startswith(("cls_token", "pos_embed", "reg_token", "patch_embed", "mask_token")):
                lid = 0
            elif n.startswith("blocks."):
                lid = int(n.split(".")[1]) + 1
            else:
                lid = depth + 1
            add("bb." + n, p, lr_bb * llrd ** (depth + 1 - lid))
        for n, p in self.named_parameters():
            if not n.startswith("bb."):
                add(n, p, lr_head)
        return list(groups.values())
