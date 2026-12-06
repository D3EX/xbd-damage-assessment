"""NOUVEAUTÉ v3 : géométrie de prise de vue comme entrée supplémentaire du modèle.

Pourquoi : entre l'image « avant » et l'image « après », le satellite ne regarde pas toujours sous le même angle
et le soleil n'a pas la même hauteur. Un bâtiment haut « bouge » alors dans l'image (parallaxe) et son ombre
change, SANS qu'il soit endommagé. Le README du projet cite ce problème (« viewing angle, slight misalignment »)
mais aucun modèle du groupe ne connaît ces angles. Ici on les donne au modèle, sous forme physique :

  parallaxe d'un point situé 1 m au-dessus du sol = tan(angle hors-nadir) dirigé selon l'azimut de visée.
  Le décalage apparent entre avant et après est donc la DIFFÉRENCE de ces deux vecteurs.

On n'utilise ni la date ni l'identifiant de capture (ils permettraient au modèle de reconnaître l'événement,
un raccourci qu'on veut éviter). Valeurs manquantes : remplacées par la médiane + un indicateur « absent ».
"""
import os

import numpy as np
import pandas as pd

AUX_NAMES = ["nadir_pre", "nadir_post", "d_nadir", "parallax_mag", "parallax_e", "parallax_n",
             "sun_elev_pre", "sun_elev_post", "d_sun_elev", "cos_d_sun_az", "meta_missing"]


def _col(df, name):
    return pd.to_numeric(df[name], errors="coerce").to_numpy(float) if name in df else np.full(len(df), np.nan)


def aux_matrix(df: pd.DataFrame) -> np.ndarray:
    """(N, 11) variables brutes (NaN autorisés) décrivant la géométrie avant/après de chaque bâtiment."""
    n_pre, n_post = _col(df, "off_nadir_pre"), _col(df, "off_nadir")
    a_pre, a_post = np.radians(_col(df, "tgt_az_pre")), np.radians(_col(df, "tgt_az"))
    t_pre, t_post = np.tan(np.radians(n_pre)), np.tan(np.radians(n_post))
    e = t_post * np.sin(a_post) - t_pre * np.sin(a_pre)           # décalage apparent par mètre de hauteur (est)
    nn = t_post * np.cos(a_post) - t_pre * np.cos(a_pre)          # (nord)
    s_pre, s_post = _col(df, "sun_elev_pre"), _col(df, "sun_elev")
    saz = np.radians(_col(df, "sun_az") - _col(df, "sun_az_pre"))
    X = np.stack([n_pre, n_post, n_post - n_pre, np.hypot(e, nn), e, nn,
                  s_pre, s_post, s_post - s_pre, np.cos(saz), np.zeros(len(df))], axis=1)
    X[:, -1] = np.isnan(X[:, :-1]).any(axis=1).astype(float)
    return X


def fit_standardizer(X: np.ndarray) -> dict:
    """Médiane (remplissage) et moyenne/écart-type, calculés sur le TRAIN uniquement."""
    med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xf = np.where(np.isfinite(X), X, med)
    return {"median": med.tolist(), "mean": Xf.mean(0).tolist(), "std": (Xf.std(0) + 1e-6).tolist()}


def apply_standardizer(X: np.ndarray, st: dict) -> np.ndarray:
    med, mean, std = (np.array(st[k]) for k in ("median", "mean", "std"))
    Xf = np.where(np.isfinite(X), X, med)
    return ((Xf - mean) / std).astype(np.float32)


def build_aux(df: pd.DataFrame, st: dict) -> np.ndarray:
    return apply_standardizer(aux_matrix(df), st)


NEEDED = ["off_nadir", "off_nadir_pre", "tgt_az", "tgt_az_pre", "sun_elev", "sun_elev_pre", "sun_az", "sun_az_pre"]


def ensure_cols(meta: pd.DataFrame, index_csv) -> pd.DataFrame:
    """Le cache peut avoir été construit avant v3 (sans les angles). On récupère alors les colonnes dans index.csv
    (même `uid`), ce qui évite de reconstruire le cache."""
    from .config import read_table
    missing = [c for c in NEEDED if c not in meta.columns]
    if not missing:
        return meta
    if not index_csv or not os.path.exists(str(index_csv)):
        raise FileNotFoundError(f"colonnes {missing} absentes du cache : donne --index vers un index.csv construit avec xbd_v3.index")
    idx = read_table(index_csv)
    still = [c for c in missing if c not in idx.columns]
    if still:
        raise ValueError(f"index.csv n'a pas les colonnes {still} : relance `python -m xbd_v3.index` (v3)")
    idx = idx[["uid"] + missing].drop_duplicates("uid")
    out = meta.merge(idx, on="uid", how="left")
    assert len(out) == len(meta), "fusion par uid : nombre de lignes modifié"
    return out
