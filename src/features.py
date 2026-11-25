"""Classical before/after descriptors: colour, LBP and HOG differences (building + margin, and context)."""
import numpy as np
from PIL import Image
from skimage.feature import local_binary_pattern, hog
from .config import WINDOW
from .crops import window_box

PATCH, MARGIN = 32, 0.25      # building region (box + 25% margin) is resized to 32 x 32 for LBP / HOG


def _fix(lo, hi, size=8, vmax=WINDOW):
    if hi - lo < size:
        c = (lo + hi) // 2
        lo = max(0, min(c - size // 2, vmax - size))
        hi = lo + size
    return lo, hi


def local_box(x0, y0, x1, y1):
    """Building box (+ margin) in the coordinates of its 128 px window."""
    left, top, _, _ = window_box(x0, y0, x1, y1)
    m = MARGIN * max(x1 - x0, y1 - y0)
    bx0, bx1 = _fix(int(np.floor(max(0, x0 - m - left))), int(np.ceil(min(WINDOW, x1 + m - left))))
    by0, by1 = _fix(int(np.floor(max(0, y0 - m - top))), int(np.ceil(min(WINDOW, y1 + m - top))))
    return bx0, by0, bx1, by1


def _stats(a):
    f = a.reshape(-1, 3).astype(np.float32)
    return f.mean(0), f.std(0)


def _gray_patch(a, box):
    x0, y0, x1, y1 = box
    return np.asarray(Image.fromarray(a[y0:y1, x0:x1]).convert("L").resize((PATCH, PATCH), Image.BILINEAR))


def _lbp_hist(g):
    h = np.bincount(local_binary_pattern(g, 8, 1, "uniform").astype(int).ravel(), minlength=10).astype(np.float32)
    return h / h.sum()


def feat_one(pre, post, box):
    x0, y0, x1, y1 = box
    mp, sp = _stats(pre[y0:y1, x0:x1]); mq, sq = _stats(post[y0:y1, x0:x1])
    cmp_, csp = _stats(pre); cmq, csq = _stats(post)                       # whole window = context
    gp, gq = _gray_patch(pre, box), _gray_patch(post, box)
    lp, lq = _lbp_hist(gp), _lbp_hist(gq)
    hp = hog(gp, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
    hq = hog(gq, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
    parts = [mp, mq, mq - mp, sp, sq, sq - sp, cmq - cmp_, csq - csp,       # colour: 24
             lp, lq, lq - lp,                                               # LBP: 30
             hq - hp, [np.linalg.norm(hq - hp)]]                            # HOG diff: 325
    return np.concatenate([np.ravel(p) for p in parts]).astype(np.float32)


def extract_batch(pre, post, boxes, sides=None):
    X = np.stack([feat_one(a, b, tuple(bx)) for a, b, bx in zip(pre, post, boxes)])
    if sides is not None:                                                    # optional shortcut feature
        X = np.hstack([X, np.log1p(np.asarray(sides, dtype=np.float32))[:, None]])
    return X
