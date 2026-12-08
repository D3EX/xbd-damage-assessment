"""Étape 2 : exploiter les bâtiments VOISINS (les dégâts sont groupés dans l'espace).

Idée : un bâtiment dont tous les voisins sont prédits « détruit » a de bonnes chances d'être au moins « major ».
Pour chaque bâtiment on construit des variables à partir des PROBABILITÉS prédites (jamais des vrais labels) :
  - ses propres probabilités ;
  - la moyenne des probabilités des voisins dans 3 rayons (48, 96, 192 px), et leur nombre ;
  - les 5 plus proches voisins, la distance au plus proche ;
  - la moyenne de l'image entière, le nombre de bâtiments, la taille du bâtiment.
Un petit modèle (régression logistique ou XGBoost) est entraîné sur le bloc 'val' (images jamais vues par le
réseau), choisi par validation croisée groupée par image, puis appliqué UNE fois au test.

    python -m xbd_v4.context --dir runs/ens --name ens --config runs/v4_vitb/config.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from .engine import apply_prior
from .evaluate import _conf, _f1s, bootstrap_ci, image_confusions, load_run

RADII = (48, 96, 192)


def neighbor_features(meta, P, k=5):
    n = len(meta)
    X = np.zeros((n, 4 + 5 * len(RADII) + 4 + 1 + 4 + 1 + 1), np.float32)
    for _, idx in meta.groupby("image_id").indices.items():
        xy = meta.loc[idx, ["cx", "cy"]].to_numpy(float)
        p = P[idx]
        D = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(D, np.inf)
        cols = [np.log(np.clip(p, 1e-6, 1))]
        for r in RADII:
            M = (D <= r).astype(float)
            cnt = M.sum(1)
            cols += [(M @ p) / np.maximum(cnt, 1)[:, None], np.log1p(cnt)[:, None]]
        kk = min(k, len(idx) - 1)
        if kk > 0:
            order = np.argsort(D, axis=1)[:, :kk]
            cols += [p[order].mean(1), np.take_along_axis(D, order[:, :1], 1) / 100.0]
        else:
            cols += [np.zeros_like(p), np.full((len(idx), 1), 5.0)]
        cols += [np.tile(p.mean(0), (len(idx), 1)), np.full((len(idx), 1), np.log1p(len(idx)))]
        cols += [np.log1p(meta.loc[idx, "area"].to_numpy(float))[:, None]]
        X[idx] = np.hstack(cols)
    return X


def candidates():
    from xgboost import XGBClassifier
    return {
        "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0)),
        "logreg_balanced": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0,
                                                                                      class_weight="balanced")),
        "xgboost": lambda: XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.06, subsample=0.8,
                                         colsample_bytree=0.8, tree_method="hist", n_jobs=2, verbosity=0),
    }


def sqrt_weights(y):
    cnt = np.bincount(y, minlength=4).astype(float)
    return (cnt[y] ** -0.5) / (cnt[y] ** -0.5).mean()


def fit_predict(make, Xtr, ytr, Xte):
    m = make()
    if m.__class__.__name__ == "XGBClassifier":
        m.fit(Xtr, ytr, sample_weight=sqrt_weights(ytr))
    else:
        m.fit(Xtr, ytr)
    P = np.zeros((len(Xte), 4)); P[:, m.classes_ if hasattr(m, "classes_") else m[-1].classes_] = m.predict_proba(Xte)
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--name", required=True, help="nom des fichiers probs_<name>_val/test")
    ap.add_argument("--config", default="", help="config.json du run (pour le prior du modèle de base)")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    out = Path(a.dir)
    Pv, mv = load_run(out, a.name, "val")
    Pt, mt = load_run(out, a.name, "test")
    yv, yt = mv.label_id.to_numpy(), mt.label_id.to_numpy()
    Xv, Xt = neighbor_features(mv, Pv), neighbor_features(mt, Pt)

    ratio = np.array(json.load(open(a.config))["ratio"]) if a.config else np.ones(4)
    base_v = apply_prior(Pv, ratio).argmax(1)
    f1_base = float(_f1s(_conf(yv, base_v)).mean())
    groups = mv.image_id.to_numpy()
    n_splits = max(2, min(a.folds, len(np.unique(groups))))
    scores, oof = {}, {}
    for name, make in candidates().items():
        O = np.zeros((len(yv), 4))
        for tr, te in GroupKFold(n_splits).split(Xv, yv, groups):
            O[te] = fit_predict(make, Xv[tr], yv[tr], Xv[te])
        oof[name] = O
        scores[name] = float(_f1s(_conf(yv, O.argmax(1))).mean())
        print(f"validation croisée (par image) {name:16s} macro-F1 = {scores[name]:.4f}   (modèle de base : {f1_base:.4f})")
    best = max(scores, key=scores.get)
    Ptest = fit_predict(candidates()[best], Xv, yv, Xt)
    np.save(out / f"probs_{a.name}ctx_test.npy", Ptest.astype(np.float32))
    base_t = apply_prior(Pt, ratio).argmax(1)
    f_base, f_ctx = float(_f1s(_conf(yt, base_t)).mean()), float(_f1s(_conf(yt, Ptest.argmax(1))).mean())
    mt2 = mt.copy(); mt2["pred"] = Ptest.argmax(1)
    mt2.to_csv(out / f"preds_{a.name}ctx_test.csv", index=False)
    lo, hi = bootstrap_ci(image_confusions(yt, Ptest.argmax(1), mt.image_id.to_numpy()))
    res = {"best_model": best, "val_cv_macro_f1": scores, "val_base_macro_f1": f1_base,
           "test_base_macro_f1": f_base, "test_context_macro_f1": f_ctx, "test_context_ci95": [lo, hi],
           "test_f1_per_class": [float(v) for v in _f1s(_conf(yt, Ptest.argmax(1)))]}
    with open(out / f"context_{a.name}.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"\nTEST : sans contexte {f_base:.4f}  ->  avec contexte ({best}) {f_ctx:.4f}   IC95% [{lo:.4f}, {hi:.4f}]")
    print(f"fichiers : probs_{a.name}ctx_test.npy / preds_{a.name}ctx_test.csv (utilisables avec 'evaluate report/compare')")


if __name__ == "__main__":
    main()
