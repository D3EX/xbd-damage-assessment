"""Prédire un autre bloc (par ex. 'hold', à faire UNE SEULE FOIS à la fin) avec un run déjà entraîné.

    python -m xbd_v4.predict --run /kaggle/working/runs/v4_vitb --cache /kaggle/temp/cache --parts hold
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .aux import build_aux, ensure_cols
from .data import CropDataset, load_meta
from .engine import apply_prior, build_model, load_args, metrics, predict, save_preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--parts", nargs="+", default=["hold"])
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--index", default="")
    ap.add_argument("--workers", type=int, default=3)
    x = ap.parse_args()
    a = load_args(x.run)
    a.workers = x.workers
    cfg = json.load(open(Path(x.run) / "config.json"))
    ratio = np.array(cfg["ratio"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(a, pretrained=False).to(dev)
    model.load_state_dict(torch.load(Path(x.run) / "best.pt", map_location=dev))
    for part in x.parts:
        meta = load_meta(x.cache, [part])
        ax = None
        if getattr(a, "aux_dim", 0):
            meta = ensure_cols(meta, x.index or a.index)
            ax = torch.from_numpy(build_aux(meta, cfg["aux_std"])).to(dev)
        P = predict(model, CropDataset(x.cache, meta), a, dev, tta=x.tta, desc=part, aux=ax)
        save_preds(Path(x.run), f"{a.name}_{part}", meta, P)
        y = meta.label_id.to_numpy()
        res = {"raw": metrics(y, P), "prior_corrected": metrics(y, apply_prior(P, ratio))}
        with open(Path(x.run) / f"metrics_{part}.json", "w") as f:
            json.dump(res, f, indent=1)
        print(f"[{part}] macro-F1 brut {res['raw']['macro_f1']:.4f} | corrigé prior {res['prior_corrected']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
