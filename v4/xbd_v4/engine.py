"""Fonctions partagées par train.py et predict.py : modèle, EMA, prédiction (avec TTA), métriques."""
import copy
import json
from pathlib import Path

import numpy as np
import torch

from .augment import make_views
from .data import eval_loader
from .losses import to_probs
from .model import DamageNet
from .unet import UNetDamageNet


def build_model(a, pretrained):
    try:
        if getattr(a, "arch", "vit") == "unet":
            return UNetDamageNet(backbone=a.backbone, pretrained=pretrained, scales=a.scales, use_mask=bool(a.use_mask),
                                aux_dim=getattr(a, "aux_dim", 0))
        return DamageNet(backbone=a.backbone, pretrained=pretrained, scales=a.scales, use_mask=bool(a.use_mask),
                         fusion=a.fusion, fusion_layers=a.fusion_layers, drop_path=a.drop_path,
                         aux_dim=getattr(a, "aux_dim", 0), grad_ckpt=bool(getattr(a, "grad_ckpt", 0)))
    except Exception as e:  # le plus fréquent : Internet désactivé sur Kaggle -> poids pré-entraînés introuvables
        if pretrained:
            raise RuntimeError("Impossible de charger les poids pré-entraînés. Sur Kaggle : Settings > Internet = ON. "
                               f"Erreur d'origine : {e}") from e
        raise


class EMA:
    """Moyenne mobile exponentielle des poids : le modèle évalué est plus stable que le dernier pas."""

    def __init__(self, model, decay=0.999):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for e, p in zip(self.module.parameters(), model.parameters()):
            e.mul_(d).add_(p.detach(), alpha=1 - d)
        for eb, b in zip(self.module.buffers(), model.buffers()):
            eb.copy_(b)


@torch.no_grad()
def predict(model, ds, a, dev, tta=1, desc=None, aux=None):
    """Probabilités (N,4) dans l'ordre du Dataset. tta=1 : sans augmentation ; tta=8 : 8 isométries moyennées."""
    from tqdm import tqdm
    model.eval()
    P = np.zeros((len(ds), 4), np.float32)
    use_amp = dev.type == "cuda"
    it = eval_loader(ds, a.bs * 2, a.workers)
    if desc:
        it = tqdm(it, desc=desc, leave=False)
    for xb, _, ib in it:
        xb = xb.to(dev, non_blocking=True)
        m = aux[ib.to(aux.device)] if aux is not None else None
        acc = 0
        for t in range(tta):
            views = make_views(xb, a.ctx_size, a.tight_size, a.scales, train=False, tta=t)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                lo, oo = model(views, aux=m)
            acc = acc + to_probs(lo, oo)
        P[ib.numpy()] = (acc / tta).cpu().numpy()
    return P


def apply_prior(P, ratio):
    """Corrige les probabilités pour la vraie répartition des classes (ratio = prior cible / prior d'entraînement)."""
    Q = P * ratio[None, :]
    return Q / Q.sum(axis=1, keepdims=True)


def metrics(y, P):
    from sklearn.metrics import confusion_matrix, f1_score
    pred = P.argmax(1)
    f1 = f1_score(y, pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
    return {"macro_f1": float(f1.mean()), "f1": [float(v) for v in f1], "n": int(len(y)),
            "accuracy": float((pred == y).mean()),
            "confusion": confusion_matrix(y, pred, labels=[0, 1, 2, 3]).tolist()}


KEEP_COLS = ["uid", "image_id", "event", "part", "label_id", "cx", "cy", "bbox_w", "bbox_h", "area", "off_nadir",
             "off_nadir_pre", "sun_elev", "sun_elev_pre"]


def save_preds(out: Path, name: str, meta, P):
    """Écrit probs_<name>.npy et preds_<name>.csv (mêmes lignes) pour l'étape 2 et la comparaison par uid."""
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"probs_{name}.npy", P.astype(np.float32))
    cols = [c for c in KEEP_COLS if c in meta.columns]
    df = meta[cols].reset_index(drop=True).copy()
    df["pred"] = P.argmax(1)
    df.to_csv(out / f"preds_{name}.csv", index=False)


def load_args(run_dir):
    import argparse
    with open(Path(run_dir) / "config.json") as f:
        return argparse.Namespace(**json.load(f)["args"])
