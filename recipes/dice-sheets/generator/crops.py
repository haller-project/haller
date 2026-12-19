"""Digit crops for a classifier of the handwritten dice digits.

A crop is a square window of the camera still (or the clean scan) centred on one roll, of side CROP_SIDE times the
sheet's roll height, reduced to 32 x 32 (uint8 gray, ink dark). Classes: 0-9 the written digit (rolls are 1-6; 0, 7,
8, 9 are decoys written in place of some rolls, reject classes), 10 "not a digit" (labels, titles, the point between
two neighbouring rolls, empty paper, lines and boxes).

generate.py crops writes them (sheet_crops); normalise() gives the classifier input.

The training crops jitter the centre (+-12 % of the roll height) and the scale (x 0.85-1.2) around the truth, as the
detector kernels do; the roll height of a sheet is the median of its roll boxes (at reading time: the median of the
kernel heights).
"""
import cv2
import numpy as np


SIZE = 32
CROP_SIDE = 1.7
NONE = 10


def crop(gray, cx, cy, side):
    """Square window of `side` pixels centred on (cx, cy), edge pixels replicated, reduced to SIZE x SIZE."""
    s = max(4, int(round(side)))
    H, W = gray.shape
    cx, cy = float(np.clip(cx, 0, W - 1)), float(np.clip(cy, 0, H - 1))
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    pad = s
    g = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    w = g[y0 + pad:y0 + pad + s, x0 + pad:x0 + pad + s]
    return cv2.resize(w, (SIZE, SIZE), interpolation=cv2.INTER_AREA if s > SIZE else cv2.INTER_LINEAR)


def normalise(x):
    """Classifier input from uint8 crops (..., 32, 32): ink 0-1 relative to the crop's paper (90th percentile) and
    darkest ink (2nd percentile), contrast at least 30 gray levels."""
    x = x.astype(np.float32)
    flat = x.reshape(*x.shape[:-2], -1)
    bg = np.percentile(flat, 90, axis=-1)[..., None, None]
    ink = np.percentile(flat, 2, axis=-1)[..., None, None]
    return np.clip((bg - x) / np.maximum(bg - ink, 30), 0, 1)


def centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def sheet_crops(gray, rolls, values, labels, text, rng, jitter=True, per_roll=1, negatives=0.35):
    hs = [b[3] - b[1] for b in rolls]
    h = float(np.median(hs))
    xs, ys = [], []
    for b, v in zip(rolls, values):
        cx, cy = centre(b)
        for _ in range(per_roll):
            if jitter:
                side = CROP_SIDE * h * rng.uniform(0.85, 1.2)
                x, y = cx + rng.normal(0, 0.12) * h, cy + rng.normal(0, 0.12) * h
            else:
                side, x, y = CROP_SIDE * h, cx, cy
            xs.append(crop(gray, x, y, side))
            ys.append(v)
    if not jitter:
        return xs, ys, h
    n_neg = int(negatives * len(rolls) * per_roll)
    cs = np.array([centre(b) for b in rolls])
    negs = []
    # labels (tokens of two characters or more, or with a letter or punctuation) and titles
    for b in labels + text:
        bw, bh = b[2] - b[0], b[3] - b[1]
        if bw < 1.2 * bh and b in labels:
            continue   # a single-digit label is a digit: its position alone tells it from a roll
        for _ in range(2):
            negs.append((rng.uniform(b[0], b[2]), rng.uniform(b[1], b[3])))
    # between two neighbouring rolls of the reading order (halves of two digits, or the gap)
    for k in range(len(rolls) - 1):
        (ax, ay), (bx, by) = cs[k], cs[k + 1]
        if abs(by - ay) < 0.6 * h and 0 < bx - ax < 2.5 * h and rng.random() < 0.5:
            t = rng.uniform(0.4, 0.6)
            negs.append((ax + t * (bx - ax), ay + t * (by - ay)))
    # empty paper, lines, boxes: random points at least 0.75 h from every roll centre
    H, W = gray.shape
    tries = 0
    while len(negs) < n_neg and tries < 20 * n_neg:
        tries += 1
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        if len(cs) and np.min(np.hypot(cs[:, 0] - x, cs[:, 1] - y)) < 0.75 * h:
            continue
        negs.append((x, y))
    rng.shuffle(negs)
    for x, y in negs[:max(n_neg, len(negs) // 2)]:
        xs.append(crop(gray, x, y, CROP_SIDE * h * rng.uniform(0.85, 1.2)))
        ys.append(NONE)
    return xs, ys, h
