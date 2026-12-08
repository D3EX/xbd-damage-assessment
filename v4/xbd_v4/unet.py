"""U-Net siamois (encodeur ResNet) pour comparer avant / après, avec pooling guidé par le masque.

Schéma (pour chaque vue) :
  encodeur ResNet partagé  ->  cartes de caractéristiques à 4 échelles (strides 4, 8, 16, 32) pour AVANT et APRÈS
  à chaque échelle : bloc « changement » = conv( [avant, après, |après - avant|] )
  décodeur U-Net : on remonte de l'échelle la plus grossière à la plus fine, en ajoutant à chaque étape
                   la carte de changement de même résolution (connexions de saut)
  pooling : moyenne globale de la carte finale + moyenne pondérée par le masque du bâtiment
  tête : identique au modèle ViT (4 logits de classe + 3 logits ordinaux)
Même interface que DamageNet : forward(views) et param_groups(...), donc même entraînement.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_relu(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNetDamageNet(nn.Module):
    def __init__(self, backbone="resnet34.a1_in1k", pretrained=True, scales=2, use_mask=True,
                 dec_channels=96, drop=0.1, hidden=512, aux_dim=0, **_ignored):
        super().__init__()
        import timm
        self.enc = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=(1, 2, 3, 4))
        chs = self.enc.feature_info.channels()                       # ex. resnet34 : [64, 128, 256, 512]
        self.scales, self.use_mask = scales, use_mask
        self.change = nn.ModuleList([conv_bn_relu(3 * c, c) for c in chs])
        self.reduce = nn.ModuleList([conv_bn_relu(c, dec_channels) for c in chs])
        self.dec = nn.ModuleList([conv_bn_relu(2 * dec_channels, dec_channels) for _ in chs[:-1]])
        per_view = dec_channels * (2 if use_mask else 1) + chs[-1]
        d = per_view * scales
        self.aux_dim = aux_dim
        if aux_dim:
            self.aux = nn.Sequential(nn.Linear(aux_dim, 64), nn.GELU(), nn.Dropout(0.1))
            d += 64
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, hidden), nn.GELU(),
                                  nn.Dropout(drop), nn.Linear(hidden, 4 + 3))

    def view_features(self, pre, post, mask):
        B = pre.shape[0]
        feats = self.enc(torch.cat([pre, post], dim=0))              # liste de 4 cartes, batch 2B
        ch = []
        for f, blk in zip(feats, self.change):
            a, b = f[:B], f[B:]
            ch.append(blk(torch.cat([a, b, (b - a).abs()], dim=1)))
        x = self.reduce[-1](ch[-1])
        for i in range(len(ch) - 2, -1, -1):                         # remontée type U-Net
            x = F.interpolate(x, size=ch[i].shape[-2:], mode="bilinear", align_corners=False)
            x = self.dec[i](torch.cat([x, self.reduce[i](ch[i])], dim=1))
        x = x.float()
        out = [x.mean(dim=(2, 3))]
        if self.use_mask:
            w = F.adaptive_avg_pool2d(mask.float(), x.shape[-2:]) + 1e-6
            out.append((x * w).sum(dim=(2, 3)) / w.sum(dim=(2, 3)))
        out.append(ch[-1].float().mean(dim=(2, 3)))                  # contexte global à l'échelle la plus grossière
        return torch.cat(out, dim=1)

    def forward(self, views, aux=None):
        h = torch.cat([self.view_features(*v) for v in views], dim=1)
        if self.aux_dim:
            if aux is None:
                aux = torch.zeros(h.shape[0], self.aux_dim, device=h.device)
            if self.training:
                aux = aux * (torch.rand(aux.shape[0], 1, device=aux.device) > 0.1).float()
            h = torch.cat([h, self.aux(aux.float())], dim=1)
        out = self.head(h)
        return out[:, :4], out[:, 4:]

    def param_groups(self, lr_bb, lr_head, llrd=1.0, wd=0.05):
        groups = {}
        for n, p in self.named_parameters():
            lr = lr_bb if n.startswith("enc.") else lr_head
            no_wd = p.ndim <= 1
            groups.setdefault((lr, no_wd), {"params": [], "lr": lr, "base_lr": lr,
                                            "weight_decay": 0.0 if no_wd else wd})["params"].append(p)
        return list(groups.values())
