"""Constantes partagées par tous les modules (une seule source de vérité)."""
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
LABEL_ID = {c: i for i, c in enumerate(CLASSES)}
N_CLASSES = 4

IMG = 1024              # taille des images xBD (pixels)
WINDOW = 128            # fenêtre de crop autour du bâtiment (pixels)
SEED = 42
VAL_FRACTION = 0.15     # part des images du split officiel "train" gardée pour la validation
BLACK_MAX = 0.05        # un crop avec plus de 5 % de pixels noirs (no-data) est écarté

# Le dossier du split peut s'appeler "hold" ou "holdout" selon la copie Kaggle.
SPLIT_ALIASES = {"train": "train", "test": "test", "hold": "hold", "holdout": "hold"}
# Nom du bloc de cache associé à chaque split officiel ("tr" = train moins la validation).
PART_OF_SPLIT = {"train": "tr", "test": "test", "hold": "hold"}

HURRICANES = ["hurricane-matthew", "hurricane-michael", "hurricane-harvey"]

# Effectifs annoncés dans ta fiche de thème (copie Kaggle vérifiée), pour contrôler le dataset.
EXPECTED_RAW = {
    "train": {"no-damage": 117426, "minor-damage": 14980, "major-damage": 14161,
              "destroyed": 13227, "un-classified": 2993},
    "test":  {"no-damage": 41427, "minor-damage": 4798, "major-damage": 3850,
              "destroyed": 3775, "un-classified": 1012},
    "hold":  {"no-damage": 37971, "minor-damage": 6338, "major-damage": 4605,
              "destroyed": 4223, "un-classified": 1255},
}


def read_table(path):
    """Lit un CSV d'index / meta en gardant uid et image_id en texte (sinon pandas les convertit en nombres)."""
    import pandas as pd
    return pd.read_csv(path, dtype={"uid": str, "image_id": str})
