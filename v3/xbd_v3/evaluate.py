"""Ensemble de modèles, rapport d'évaluation complet, comparaison avec un autre modèle (par uid).

  # moyenne des probabilités de plusieurs runs (ex. ViT + U-Net), mêmes lignes dans le même ordre
  python -m xbd_v3.evaluate ensemble --runs runs/v3_vit:v3_vit runs/v3_unet:v3_unet --parts val test --out runs/ens --name ens

  # rapport : macro-F1, F1 par classe, matrice de confusion, par événement, intervalle de confiance (bootstrap par image)
  python -m xbd_v3.evaluate report --dir runs/ens --name ens --part test --config runs/v3_vit/config.json

  # comparaison avec le modèle d'un coéquipier (jointure par uid, différence appariée avec IC)
  python -m xbd_v3.evaluate compare --a runs/ens/preds_ens_test.csv --b-pred autre/test_pred.npy --b-meta autre/meta.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASSES, read_table
from .engine import apply_prior


def macro_f1_from_conf(C):
    """C : (..., 4, 4) matrices de confusion (lignes = vrai). Retourne le macro-F1."""
    tp = np.diagonal(C, axis1=-2, axis2=-1).astype(float)
    fp, fn = C.sum(-2) - tp, C.sum(-1) - tp
    return (2 * tp / np.maximum(2 * tp + fp + fn, 1)).mean(-1)


def image_confusions(y, pred, groups):
    """Matrices de confusion par image : (n_images, 4, 4) + liste des images."""
    ids, inv = np.unique(groups, return_inverse=True)
    C = np.zeros((len(ids), 4, 4), np.int64)
    np.add.at(C, (inv, y, pred), 1)
    return C


def bootstrap_ci(C_img, n=1000, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(C_img), size=(n, len(C_img)))
    vals = macro_f1_from_conf(C_img[idx].sum(1))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def load_run(d, name, part):
    P = np.load(Path(d) / f"probs_{name}_{part}.npy")
    meta = read_table(Path(d) / f"preds_{name}_{part}.csv")
    return P, meta


def cmd_ensemble(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for part in a.parts:
        Ps, ref = [], None
        for item in a.runs:
            d, name = item.split(":")
            P, meta = load_run(d, name, part)
            if ref is None:
                ref = meta
            assert (meta.uid.values == ref.uid.values).all(), f"lignes différentes entre runs pour {part}"
            Ps.append(P)
        P = np.mean(Ps, axis=0)
        np.save(out / f"probs_{a.name}_{part}.npy", P.astype(np.float32))
        ref = ref.copy(); ref["pred"] = P.argmax(1)
        ref.to_csv(out / f"preds_{a.name}_{part}.csv", index=False)
        print(f"[{part}] ensemble de {len(Ps)} modèles -> {out}")


def cmd_report(a):
    P, meta = load_run(a.dir, a.name, a.part)
    y = meta.label_id.to_numpy()
    res = {"n": int(len(y))}
    variants = {"raw": P}
    if a.config:
        ratio = np.array(json.load(open(a.config))["ratio"])
        variants["prior_corrected"] = apply_prior(P, ratio)
    for key, Q in variants.items():
        pred = Q.argmax(1)
        C = np.zeros((4, 4), np.int64); np.add.at(C, (y, pred), 1)
        lo, hi = bootstrap_ci(image_confusions(y, pred, meta.image_id.to_numpy()))
        per_event = {ev: float(macro_f1_from_conf(_conf(y[m], pred[m]))) for ev, m in
                     ((e, (meta.event == e).to_numpy()) for e in sorted(meta.event.unique()))}
        res[key] = {"macro_f1": float(macro_f1_from_conf(C)), "ci95": [lo, hi],
                    "f1": [float(v) for v in _f1s(C)], "confusion": C.tolist(), "per_event_macro_f1": per_event,
                    "accuracy": float((pred == y).mean())}
        if "off_nadir" in meta.columns and meta.off_nadir.notna().any():
            bins = pd.cut(pd.to_numeric(meta.off_nadir, errors="coerce"), [-1, 10, 20, 30, 100],
                          labels=["<10°", "10-20°", "20-30°", ">30°"])
            res[key]["by_off_nadir"] = {str(b): {"n": int((bins == b).sum()),
                                                 "macro_f1": float(macro_f1_from_conf(_conf(y[(bins == b).to_numpy()], pred[(bins == b).to_numpy()])))}
                                        for b in bins.cat.categories if (bins == b).sum() >= 30}
            print("   macro-F1 selon l'angle hors-nadir (post) :",
                  {k: (v["n"], round(v["macro_f1"], 3)) for k, v in res[key]["by_off_nadir"].items()})
        print(f"[{a.part}] {key}: macro-F1 {res[key]['macro_f1']:.4f}  IC95% [{lo:.4f}, {hi:.4f}]  "
              f"F1/classe {np.round(res[key]['f1'], 3).tolist()}")
    out = Path(a.dir)
    with open(out / f"report_{a.name}_{a.part}.json", "w") as f:
        json.dump(res, f, indent=1)
    _plot_confusion(np.array(res[list(res)[-1]]["confusion"]), out / f"confusion_{a.name}_{a.part}.png",
                    f"{a.name} / {a.part}")


def _conf(y, pred):
    C = np.zeros((4, 4), np.int64); np.add.at(C, (y, pred), 1); return C


def _f1s(C):
    tp = np.diag(C).astype(float)
    return 2 * tp / np.maximum(2 * tp + (C.sum(0) - tp) + (C.sum(1) - tp), 1)


def _plot_confusion(C, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Cn = C / np.maximum(C.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.imshow(Cn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{C[i, j]}\n{Cn[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if Cn[i, j] > 0.5 else "black")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels([c.split("-")[0] for c in CLASSES], rotation=30); ax.set_yticklabels([c.split("-")[0] for c in CLASSES])
    ax.set_xlabel("prédit"); ax.set_ylabel("vrai"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def cmd_compare(a):
    A = read_table(a.a)
    if "pred" not in A:
        A["pred"] = np.load(a.a_pred).argmax(1)
    if a.b_pred:
        bp = np.load(a.b_pred)
        bp = bp.argmax(1) if bp.ndim == 2 else bp
        B = read_table(a.b_meta)[[a.uid_col]].rename(columns={a.uid_col: "uid"})
        B["pred_b"] = bp
    else:
        B = read_table(a.b)[["uid", "pred"]].rename(columns={"pred": "pred_b"})
    J = A.merge(B, on="uid", how="inner")
    print(f"lignes en commun : {len(J)}  (A : {len(A)}, B : {len(B)})")
    y, pa, pb, g = J.label_id.to_numpy(), J.pred.to_numpy(), J.pred_b.to_numpy(), J.image_id.to_numpy()
    Ca, Cb = image_confusions(y, pa, g), image_confusions(y, pb, g)
    fa, fb = float(macro_f1_from_conf(Ca.sum(0))), float(macro_f1_from_conf(Cb.sum(0)))
    rng = np.random.RandomState(0)
    idx = rng.randint(0, len(Ca), size=(1000, len(Ca)))
    d = macro_f1_from_conf(Ca[idx].sum(1)) - macro_f1_from_conf(Cb[idx].sum(1))
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"macro-F1  A = {fa:.4f}   B = {fb:.4f}   différence A-B = {fa - fb:+.4f}  IC95% [{lo:+.4f}, {hi:+.4f}]")
    print("=> différence NON établie (l'intervalle contient 0)" if lo <= 0 <= hi else "=> différence établie")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("ensemble")
    e.add_argument("--runs", nargs="+", required=True, help="DOSSIER:NOM pour chaque run")
    e.add_argument("--parts", nargs="+", default=["val", "test"])
    e.add_argument("--out", required=True); e.add_argument("--name", default="ens")
    r = sub.add_parser("report")
    r.add_argument("--dir", required=True); r.add_argument("--name", required=True)
    r.add_argument("--part", default="test"); r.add_argument("--config", default="")
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True, help="preds_*.csv de ton modèle")
    c.add_argument("--a-pred", default="")
    c.add_argument("--b", default="", help="CSV avec colonnes uid, pred")
    c.add_argument("--b-pred", default="", help="ou un .npy de prédictions (classes ou probas)")
    c.add_argument("--b-meta", default="", help="CSV du coéquipier, aligné avec le .npy")
    c.add_argument("--uid-col", default="uid")
    a = ap.parse_args()
    {"ensemble": cmd_ensemble, "report": cmd_report, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
