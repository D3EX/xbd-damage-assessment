"""Générateur d'un FAUX mini-xBD (même format de fichiers) pour tester tout le pipeline sans le vrai dataset.

Le niveau de dégât est visible dans l'image 'après' (plus sombre / bruitée) et groupé spatialement,
donc un modèle correct doit faire mieux que le hasard. Ce n'est PAS un vrai dataset : c'est un test de plomberie.

    python -m xbd_v2.fake_data --out /tmp/fake_xbd --train 24 --test 8 --hold 6
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

LABELS = ["no-damage", "minor-damage", "major-damage", "destroyed"]
EVENTS = ["hurricane-matthew", "hurricane-michael", "hurricane-harvey", "socal-fire"]


def smooth_noise(rng, size=1024, cells=48):
    low = rng.random((cells, cells, 3)).astype(np.float32)
    im = Image.fromarray((low * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    return np.asarray(im).astype(np.float32)


def make_pair(rng, n_build, black_strip=False):
    bg = 70 + 0.35 * smooth_noise(rng)                   # fond vert/brun terne
    pre, post = bg.copy(), bg.copy()
    severity = rng.choice(4, p=[0.35, 0.25, 0.2, 0.2])   # gravité de la zone (groupe les dégâts)
    feats, centers = [], []
    tries = 0
    while len(feats) < n_build and tries < 2000:
        tries += 1
        w = int(rng.integers(14, 32))
        x, y = int(rng.integers(2, 1024 - w - 2)), int(rng.integers(2, 1024 - w - 2))
        if any(abs(x - cx) < 40 and abs(y - cy) < 40 for cx, cy in centers):
            continue
        centers.append((x, y))
        # niveau de dégât : proche de la gravité de l'image, avec du bruit
        lab = int(np.clip(severity + rng.integers(-1, 2) * (rng.random() < 0.5), 0, 3))
        roof = 175 + rng.integers(-20, 20)
        pre[y:y + w, x:x + w] = roof
        if lab == 0:
            post[y:y + w, x:x + w] = roof + rng.normal(0, 3)
        elif lab == 1:
            post[y:y + w, x:x + w] = roof * 0.85 + rng.normal(0, 8, (w, w, 1))
        elif lab == 2:
            post[y:y + w, x:x + w] = roof * 0.55 + rng.normal(0, 25, (w, w, 1))
        else:
            post[y:y + w, x:x + w] = 55 + rng.normal(0, 30, (w, w, 1))
        sub = LABELS[lab]
        if rng.random() < 0.06:
            sub = "un-classified"
        wk = f"POLYGON (({x} {y}, {x+w} {y}, {x+w} {y+w}, {x} {y+w}, {x} {y}))"
        feats.append({"properties": {"feature_type": "building", "subtype": sub,
                                      "uid": f"{rng.integers(1e12):012d}"}, "wkt": wk})
    # un bâtiment qui touche le bord (doit être écarté)
    feats.append({"properties": {"feature_type": "building", "subtype": "no-damage", "uid": "edge-building"},
                  "wkt": "POLYGON ((0 300, 20 300, 20 320, 0 320, 0 300))"})
    if black_strip:  # zone sans donnée (no-data) à gauche : les crops dessus doivent être écartés
        pre[:, :60] = 0
        post[:, :60] = 0
    tof = lambda a: Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return tof(pre), tof(post), feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--train", type=int, default=24)
    ap.add_argument("--test", type=int, default=8)
    ap.add_argument("--hold", type=int, default=6)
    ap.add_argument("--buildings", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    for split, n in (("train", a.train), ("test", a.test), ("hold", a.hold)):
        d = a.out / "xview2" / split
        (d / "images").mkdir(parents=True, exist_ok=True)
        (d / "labels").mkdir(parents=True, exist_ok=True)
        for k in range(n):
            ev = EVENTS[k % len(EVENTS)]
            image_id = f"{ev}_{k:08d}"
            pre, post, feats = make_pair(rng, a.buildings, black_strip=(split == "train" and k == 1))
            pre.save(d / "images" / f"{image_id}_pre_disaster.png")
            post.save(d / "images" / f"{image_id}_post_disaster.png")
            meta = {"off_nadir_angle": float(rng.integers(0, 30)), "gsd": 0.5,
                    "sun_elevation": 40.0, "capture_date": "2018-10-01"}
            with open(d / "labels" / f"{image_id}_post_disaster.json", "w") as f:
                json.dump({"features": {"xy": feats}, "metadata": meta}, f)
    print("faux xBD écrit dans", a.out)


if __name__ == "__main__":
    main()
