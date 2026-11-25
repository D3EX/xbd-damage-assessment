"""Crop a fixed window around a building from the before and after images."""
import numpy as np
from PIL import Image
from .config import WINDOW, IMG_SIZE


def window_box(x0, y0, x1, y1, size=WINDOW, img=IMG_SIZE):
    """Square window centred on the building, clamped to stay inside the image."""
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = int(round(min(max(cx - size / 2, 0), img - size)))
    top = int(round(min(max(cy - size / 2, 0), img - size)))
    return left, top, left + size, top + size


def crop_pair(pre_path, post_path, bbox, size=WINDOW):
    box = window_box(*bbox, size=size)
    pre = Image.open(pre_path).convert("RGB").crop(box)
    post = Image.open(post_path).convert("RGB").crop(box)
    return pre, post


def black_fraction(im, thr=5):
    """Share of (almost) pure-black pixels = no-data areas. Flag crops where pre/post differ."""
    return float((np.asarray(im).max(axis=2) <= thr).mean())
