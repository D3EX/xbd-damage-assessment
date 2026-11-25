"""Project-wide constants. Change them here only, and say why in docs/experiments_log.md."""
import os
from pathlib import Path

SEED = 42
IMG_SIZE = 1024                       # xBD images are 1024 x 1024
WINDOW = 128                          # crop window around each building (pixels)
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}   # "un-classified" is dropped
LOEO_EVENTS = ["hurricane-matthew", "hurricane-harvey", "hurricane-michael"]  # Protocol B
DATA_ROOT = Path(os.environ.get("XBD_ROOT", "/kaggle/input"))
INDEX_CSV = Path(os.environ.get("XBD_INDEX", "data/index.csv"))
