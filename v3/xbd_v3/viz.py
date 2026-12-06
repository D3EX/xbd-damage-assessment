"""Contrôle visuel du cache : avant / après / contour du masque, pour vérifier l'alignement.

    python -m xbd_v3.viz --cache /kaggle/temp/cache --part val --n 10
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import read_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--part", default="val")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    meta = read_table(a.cache / f"meta_{a.part}.csv")
    X = np.load(a.cache / f"X_{a.part}.npy", mmap_mode="r")
    sel = meta.sample(n=min(a.n, len(meta)), random_state=a.seed).index
    fig, ax = plt.subplots(3, len(sel), figsize=(2.1 * len(sel), 6.6), squeeze=False)
    for j, i in enumerate(sel):
        x = np.asarray(X[i])
        pre, post, m = x[0:3].transpose(1, 2, 0), x[3:6].transpose(1, 2, 0), x[6] > 127
        edge = m ^ np.pad(m, 1)[2:, 1:-1] ^ m  # contour grossier
        ov = post.copy(); ov[m] = (0.6 * ov[m] + 0.4 * np.array([255, 0, 0])).astype(np.uint8)
        for r, (im, t) in enumerate(((pre, "avant"), (post, meta.loc[i, "label"]), (ov, "après + masque"))):
            ax[r, j].imshow(im); ax[r, j].set_title(t, fontsize=8); ax[r, j].axis("off")
    out = a.cache / f"check_{a.part}.png"
    fig.tight_layout(); fig.savefig(out, dpi=110)
    print("figure :", out)


if __name__ == "__main__":
    main()
