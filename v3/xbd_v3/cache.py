"""Étape 2 : construire le cache de crops (avant, après, masque du bâtiment).

Pour chaque bâtiment on découpe une fenêtre 128x128 centrée sur lui (décalée si elle sortirait de
l'image) dans l'image AVANT et dans l'image APRÈS, et on dessine le polygone du bâtiment (masque).
Tout est rangé dans UN tableau  X_<bloc>.npy  de forme (N, 7, 128, 128) en uint8 :
    canaux 0-2 = avant (RGB) | 3-5 = après (RGB) | 6 = masque (0 ou 255)
et  meta_<bloc>.csv  contient les mêmes lignes dans le même ordre.

Blocs : tr (train sous-échantillonné), val (validation, naturelle), test, hold.
Seul 'tr' est sous-échantillonné (no-damage plafonné) ; val/test/hold gardent TOUS leurs bâtiments, car
l'étape 2 (contexte spatial) a besoin de tous les voisins d'une image.

    python -m xbd_v3.cache --index index.csv --out /kaggle/temp/cache --parts tr val test
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from shapely import wkt
from tqdm import tqdm

from .config import BLACK_MAX, SEED, WINDOW, read_table


def black_fraction(a: np.ndarray) -> float:
    """Part de pixels totalement noirs (zone sans donnée) dans un crop (H, W, 3)."""
    return float((a.max(axis=-1) == 0).mean())


def rasterize(wkt_str: str, x0: int, y0: int, window: int, cx: float, cy: float) -> np.ndarray:
    """Dessine le polygone (coordonnées image) dans une fenêtre dont le coin haut-gauche est (x0, y0)."""
    im = Image.new("L", (window, window), 0)
    dr = ImageDraw.Draw(im)
    geom = wkt.loads(wkt_str)
    polys = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    for poly in polys:
        if poly.is_empty or not hasattr(poly, "exterior"):
            continue
        dr.polygon([(x - x0, y - y0) for x, y in poly.exterior.coords], fill=255)
    m = np.asarray(im, dtype=np.uint8).copy()
    if m.max() == 0:  # bâtiment minuscule : on marque au moins le pixel central
        m[int(np.clip(round(cy - y0), 0, window - 1)), int(np.clip(round(cx - x0), 0, window - 1))] = 255
    return m


def subsample_train(df: pd.DataFrame, cap_nodamage: int, cap_per_class: int, seed: int) -> pd.DataFrame:
    parts = []
    for lab, g in df.groupby("label"):
        cap = cap_nodamage if lab == "no-damage" else cap_per_class
        parts.append(g.sample(n=min(len(g), cap), random_state=seed) if cap and cap > 0 else g)
    return pd.concat(parts)


def build_part(df: pd.DataFrame, out: Path, part: str, window: int):
    df = df.sort_values(["image_id", "uid"]).reset_index(drop=True)
    n = len(df)
    X = np.lib.format.open_memmap(out / f"X_{part}.npy", mode="w+", dtype=np.uint8,
                                  shape=(n, 7, window, window))
    kept, x0s, y0s, k, n_black = [], [], [], 0, 0
    for image_id, g in tqdm(df.groupby("image_id", sort=False), desc=f"crops {part}"):
        img_dir = Path(g.img_dir.iloc[0])
        pre = np.asarray(Image.open(img_dir / f"{image_id}_pre_disaster.png").convert("RGB"))
        post = np.asarray(Image.open(img_dir / f"{image_id}_post_disaster.png").convert("RGB"))
        H, W = pre.shape[:2]
        with open(img_dir.parent / "labels" / f"{image_id}_post_disaster.json") as f:
            wk = {ft["properties"]["uid"]: ft["wkt"] for ft in json.load(f)["features"]["xy"]}
        for r in g.itertuples():
            x0 = int(np.clip(round(r.cx) - window // 2, 0, W - window))
            y0 = int(np.clip(round(r.cy) - window // 2, 0, H - window))
            a, b = pre[y0:y0 + window, x0:x0 + window], post[y0:y0 + window, x0:x0 + window]
            if black_fraction(a) > BLACK_MAX or black_fraction(b) > BLACK_MAX:
                n_black += 1
                continue
            X[k, 0:3], X[k, 3:6] = a.transpose(2, 0, 1), b.transpose(2, 0, 1)
            X[k, 6] = rasterize(wk[r.uid], x0, y0, window, r.cx, r.cy)
            kept.append(r.Index); x0s.append(x0); y0s.append(y0)
            k += 1
    X.flush()
    meta = df.loc[kept].reset_index(drop=True)
    meta["x0"], meta["y0"] = x0s, y0s
    meta.to_csv(out / f"meta_{part}.csv", index=False)
    print(f"[{part}] {k} crops écrits ({n_black} écartés : pixels noirs) "
          f"-> {out / f'X_{part}.npy'}  ({k * 7 * window * window / 1e9:.2f} Go utiles)")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--parts", nargs="+", default=["tr", "val", "test"])
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--cap-no-damage", type=int, default=50000, help="plafond no-damage dans 'tr' (0 = aucun)")
    ap.add_argument("--cap-per-class", type=int, default=0, help="plafond des autres classes dans 'tr' (0 = aucun)")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    idx = read_table(a.index)
    for part in a.parts:
        df = idx[idx.part == part]
        if df.empty:
            print(f"[{part}] aucun bâtiment dans l'index, ignoré")
            continue
        if part == "tr":
            df = subsample_train(df, a.cap_no_damage, a.cap_per_class, a.seed)
        meta = build_part(df, a.out, part, a.window)
        print(meta.label.value_counts().to_dict())


if __name__ == "__main__":
    main()
