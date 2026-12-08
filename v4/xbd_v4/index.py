"""Étape 1 : scanner le dataset xBD et produire index.csv (1 ligne = 1 bâtiment utilisable).

Ce que fait ce script, dans l'ordre :
  1. cherche tous les fichiers  <split>/labels/*_post_disaster.json  sous --root ;
  2. lit chaque bâtiment (polygone + niveau de dégât) ;
  3. compare les effectifs bruts avec ceux de ta fiche de thème (contrôle du dataset) ;
  4. écarte 'un-classified' et les bâtiments qui touchent le bord de l'image ;
  5. découpe le split officiel "train" en train (tr) / validation (val) PAR IMAGE ;
  6. écrit index.csv.

    python -m xbd_v4.index --root /kaggle/input --out /kaggle/working/v4/index.csv
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import wkt
from tqdm import tqdm

from .config import (CLASSES, EXPECTED_RAW, IMG, LABEL_ID, PART_OF_SPLIT, SEED,
                     SPLIT_ALIASES, VAL_FRACTION)


def find_post_labels(root: Path):
    """Retourne [(split, chemin_json_post)] quel que soit le nombre de dossiers imbriqués."""
    found, ignored = [], Counter()
    for p in sorted(Path(root).rglob("*_post_disaster.json")):
        if p.parent.name != "labels":
            continue
        split = SPLIT_ALIASES.get(p.parent.parent.name.lower())
        if split is None:
            ignored[p.parent.parent.name] += 1
            continue
        found.append((split, p))
    if ignored:
        print("Dossiers de split ignorés (nom inconnu) :", dict(ignored))
    return found


def show_tree(root: Path, depth: int = 3):
    """Aide au diagnostic quand rien n'est trouvé."""
    print(f"Aucun fichier *_post_disaster.json trouvé sous {root}. Contenu :")
    for p in sorted(Path(root).glob("*"))[:20]:
        print("  ", p)
        if depth > 1 and p.is_dir():
            for q in sorted(p.glob("*"))[:10]:
                print("     ", q)


def parse_event(image_id: str) -> str:
    m = re.match(r"^(.*)_(\d+)$", image_id)
    return m.group(1) if m else image_id


def scan(root: Path, limit_images: int = 0):
    rows, raw = [], Counter()
    items = find_post_labels(root)
    if not items:
        show_tree(root)
        raise SystemExit(1)
    if limit_images:  # mode "smoke test" : quelques images par split seulement
        keep, seen = [], Counter()
        for split, p in items:
            if seen[split] < limit_images:
                keep.append((split, p)); seen[split] += 1
        items = keep
    n_missing = 0
    for split, jp in tqdm(items, desc="lecture des JSON"):
        image_id = jp.stem[: -len("_post_disaster")]
        img_dir = jp.parent.parent / "images"
        if not ((img_dir / f"{image_id}_pre_disaster.png").exists()
                and (img_dir / f"{image_id}_post_disaster.png").exists()):
            n_missing += 1
            continue
        with open(jp) as f:
            data = json.load(f)
        meta = data.get("metadata", {})
        pre_json = jp.parent / f"{image_id}_pre_disaster.json"
        try:
            with open(pre_json) as f:
                pmeta = json.load(f).get("metadata", {})
        except Exception:
            pmeta = {}
        event = parse_event(image_id)
        for ft in data["features"]["xy"]:
            pr = ft["properties"]
            if pr.get("feature_type", "building") != "building":
                continue
            label = pr.get("subtype", "un-classified")
            raw[(split, label)] += 1
            if label not in LABEL_ID:
                continue
            try:
                poly = wkt.loads(ft["wkt"])
                minx, miny, maxx, maxy = poly.bounds
                if poly.is_empty:
                    continue
            except Exception:
                continue
            if minx <= 0 or miny <= 0 or maxx >= IMG - 1 or maxy >= IMG - 1:
                raw[(split, "_border")] += 1
                continue
            rows.append(dict(
                uid=pr["uid"], image_id=image_id, event=event, split=split,
                label=label, label_id=LABEL_ID[label],
                cx=round(poly.centroid.x, 2), cy=round(poly.centroid.y, 2),
                bbox_w=round(maxx - minx, 1), bbox_h=round(maxy - miny, 1),
                area=round(poly.area, 1),
                off_nadir=meta.get("off_nadir_angle"), sun_elev=meta.get("sun_elevation"),
                sun_az=meta.get("sun_azimuth"), tgt_az=meta.get("target_azimuth"),
                off_nadir_pre=pmeta.get("off_nadir_angle"), sun_elev_pre=pmeta.get("sun_elevation"),
                sun_az_pre=pmeta.get("sun_azimuth"), tgt_az_pre=pmeta.get("target_azimuth"),
                gsd=meta.get("gsd"), date=meta.get("capture_date"), date_pre=pmeta.get("capture_date"),
                img_dir=str(img_dir),
            ))
    if n_missing:
        print(f"ATTENTION : {n_missing} paires sans image pre/post, ignorées.")
    return pd.DataFrame(rows), raw


def check_against_expected(raw: Counter, full_scan: bool):
    """Compare les effectifs bruts aux chiffres de ta fiche de thème."""
    print("\nContrôle des effectifs bruts (lus  /  attendus dans la fiche)")
    for split in ("train", "test", "hold"):
        parts = []
        for lab in CLASSES + ["un-classified"]:
            got, exp = raw.get((split, lab), 0), EXPECTED_RAW[split][lab]
            flag = "" if (got == exp or not full_scan) else " <-- différent"
            parts.append(f"{lab[:8]}={got}/{exp}{flag}")
        print(f"  {split:5s}", "  ".join(parts))


def assign_parts(df: pd.DataFrame, val_fraction: float, seed: int) -> pd.DataFrame:
    """train -> tr + val (découpe PAR IMAGE, stratifiée par événement) ; test et hold inchangés."""
    df = df.copy()
    df["part"] = df["split"].map(PART_OF_SPLIT)
    rng = np.random.RandomState(seed)
    imgs = df.loc[df.split == "train", ["image_id", "event"]].drop_duplicates()
    val_ids = set()
    for _, g in imgs.groupby("event"):
        ids = np.array(sorted(g.image_id))
        rng.shuffle(ids)
        k = int(round(len(ids) * val_fraction)) if len(ids) >= 5 else 0
        val_ids |= set(ids[:k])
    df.loc[(df.split == "train") & df.image_id.isin(val_ids), "part"] = "val"
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--limit-images", type=int, default=0, help="smoke test : N images par split")
    a = ap.parse_args()

    df, raw = scan(a.root, a.limit_images)
    check_against_expected(raw, full_scan=a.limit_images == 0)
    df = assign_parts(df, a.val_fraction, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"\nindex.csv : {len(df)} bâtiments utilisables -> {a.out}")
    print("\nBâtiments par bloc et par classe (après filtres) :")
    print(pd.crosstab(df.part, df.label).reindex(columns=CLASSES))
    print("\nImages par bloc :", df.groupby("part").image_id.nunique().to_dict())
    print("Écartés car touchant le bord :", {k[0]: v for k, v in raw.items() if k[1] == "_border"})


if __name__ == "__main__":
    main()
