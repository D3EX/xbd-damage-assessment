"""Chargement du cache, Dataset et échantillonneur pondéré."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .config import N_CLASSES, read_table


def load_meta(cache_dir, parts) -> pd.DataFrame:
    """Concatène les meta_<bloc>.csv ; 'row' = position de la ligne dans X_<bloc>.npy."""
    metas = []
    for p in parts:
        m = read_table(Path(cache_dir) / f"meta_{p}.csv")
        m["part"], m["row"] = p, np.arange(len(m))
        metas.append(m)
    return pd.concat(metas, ignore_index=True)


class CropDataset(Dataset):
    """Renvoie (crop uint8 (7,W,W), label, position). Les tableaux sont lus en memmap, à la demande."""

    def __init__(self, cache_dir, meta: pd.DataFrame):
        self.dir = Path(cache_dir)
        self.parts = meta["part"].to_numpy()
        self.rows = meta["row"].to_numpy()
        self.y = meta["label_id"].to_numpy().astype(np.int64)
        self._X = {}

    def __len__(self):
        return len(self.y)

    def _arr(self, part):
        if part not in self._X:
            self._X[part] = np.load(self.dir / f"X_{part}.npy", mmap_mode="r")
        return self._X[part]

    def __getitem__(self, i):
        return torch.from_numpy(np.array(self._arr(self.parts[i])[self.rows[i]])), int(self.y[i]), i


def sampling_weights(meta: pd.DataFrame, mode: str) -> np.ndarray:
    """Poids de tirage par bâtiment (somme = 1).
    class_sqrt : poids ~ 1/sqrt(effectif de la classe)           (compromis, comme le niveau 3 du groupe)
    class_balanced : poids ~ 1/effectif (classes à parts égales)
    cell_sqrt : poids ~ 1/sqrt(effectif de la case événement x classe) (limite le poids des gros événements)
    natural : distribution naturelle
    """
    y = meta["label_id"].to_numpy()
    cnt = np.bincount(y, minlength=N_CLASSES).astype(float)
    if mode == "class_sqrt":
        w = cnt[y] ** -0.5
    elif mode == "class_balanced":
        w = cnt[y] ** -1.0
    elif mode == "cell_sqrt":
        key = meta["event"].astype(str) + "|" + meta["label_id"].astype(str)
        w = key.map(key.value_counts()).to_numpy(float) ** -0.5
    elif mode == "natural":
        w = np.ones(len(y))
    else:
        raise ValueError(f"sampler inconnu : {mode}")
    return w / w.sum()


def effective_prior(meta: pd.DataFrame, w: np.ndarray) -> np.ndarray:
    """Répartition des classes telle que le modèle la voit réellement à l'entraînement."""
    return np.bincount(meta["label_id"].to_numpy(), weights=w, minlength=N_CLASSES) / w.sum()


def train_loader(ds, weights, batch_size, steps, workers, seed=0):
    g = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(torch.as_tensor(weights), num_samples=steps * batch_size,
                                    replacement=True, generator=g)
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=workers, drop_last=True,
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)


def eval_loader(ds, batch_size, workers):
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=False)
