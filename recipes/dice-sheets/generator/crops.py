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


def ink_box(gray, cx, cy, h, thr=0.4):
    """Ink of the digit at (cx, cy): bounding box (x0, y0, x1, y1) of the ink components that make the digit nearest
    the centre, and the mask of the other ink of the analysis window (neighbours, marks), or None when the digit
    cannot be isolated. Window 4 h square; ink = darker than the paper (90th percentile) by more than thr of the
    window's range (at least 20 gray levels); straight runs over 55 % of the window (ruling, grid, slightly tilted) removed;
    strokes joined by a dilation of h / 16. The digit is the component with the most ink within 0.3 h of the centre,
    plus small components (less than 0.6 of its height) above or below it that share its columns, within 0.2 h (a
    detached bar of a 5, a broken pencil stroke). None when that component reaches the window's edge (ink tangled
    with lines or neighbours) or when its height is outside 0.35-2.6 h. A digit merged with a neighbour (box wider
    than 1.15 times its height and than 0.9 h) is cut to the centre +- 0.45 times its height."""
    H, W = gray.shape
    R = 2.0 * h
    x0, y0 = int(max(0, round(cx - R))), int(max(0, round(cy - R)))
    x1, y1 = int(min(W, round(cx + R))), int(min(H, round(cy + R)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    win = gray[y0:y1, x0:x1].astype(np.float32)
    bg, ink = np.percentile(win, 90), np.percentile(win, 1)
    if bg - ink < 20:
        return None
    m = ((bg - win) / (bg - ink) > thr).astype(np.uint8)
    L = int(0.55 * min(m.shape))   # straight runs over 0.55 of the window (2.2 h), tilted lines caught by a 3-px thickening
    lh = cv2.morphologyEx(cv2.dilate(m, np.ones((3, 1), np.uint8)), cv2.MORPH_OPEN, np.ones((1, L), np.uint8))
    lv = cv2.morphologyEx(cv2.dilate(m, np.ones((1, 3), np.uint8)), cv2.MORPH_OPEN, np.ones((L, 1), np.uint8))
    m = m & (1 - (lh | lv))
    k = max(1, int(round(h / 16)))
    md = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(md, connectivity=8)
    if n < 2:
        return None
    lx, ly = cx - x0, cy - y0
    yy, xx = np.mgrid[0:y1 - y0, 0:x1 - x0]
    near = (np.hypot(xx - lx, yy - ly) <= 0.3 * h) & (m > 0)
    if not near.any():
        return None
    main = int(np.bincount(lab[near], minlength=n)[1:].argmax()) + 1
    bx0, by0, bw, bh = (int(v) for v in st[main][:4])
    bx1, by1 = bx0 + bw, by0 + bh
    hh, ww = m.shape
    edge = (bx0 == 0 and x0 > 0) or (by0 == 0 and y0 > 0) or (bx1 == ww and x1 < W) or (by1 == hh and y1 < H)
    if edge:
        return None
    keep = {main}
    for j in range(1, n):
        if j == main:
            continue
        jx0, jy0, jw, jh = (int(v) for v in st[j][:4])
        ov = min(bx1, jx0 + jw) - max(bx0, jx0)
        gap = max(jy0 - by1, by0 - (jy0 + jh))
        if ov >= 0.5 * jw and gap < 0.2 * h and jh < 0.6 * bh:
            keep.add(j)
    sel = np.isin(lab, list(keep)) & (m > 0)
    ys, xs = np.nonzero(sel)
    if len(xs) == 0:
        return None
    a0, a1, b0, b1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    dh = b1 - b0
    if not 0.35 * h <= dh <= 2.6 * h:
        return None
    if (a1 - a0) > 1.15 * dh and (a1 - a0) > 0.9 * h:
        a0, a1 = max(a0, int(lx - 0.45 * dh)), min(a1, int(lx + 0.45 * dh) + 1)
    other = (md > 0) & ~np.isin(lab, list(keep))
    return (x0 + a0, y0 + b0, x0 + a1, y0 + b1), (other, (x0, y0), bg)


def crop_digit(gray, cx, cy, h, ratio=1.0, mask=True, lo=0.6, hi=3.0, ink=False):
    """Crop centred on the ink of one digit and scaled to its size: the window of crop() whose side is CROP_SIDE
    times the digit's height (ink box height / ratio, ratio = the usual ink height over roll height, clipped to
    lo..hi roll heights), so a large digit is not cut and a small one is not lost among its neighbours; with mask,
    the other ink of the window (neighbouring digits, marks) is painted with the paper's gray first. Falls back to
    crop() at the given centre and height when no ink is found. ink: also return the ink box (None when not
    found)."""
    r = ink_box(gray, cx, cy, h)
    if r is None:
        c = crop(gray, cx, cy, CROP_SIDE * h)
        return (c, None) if ink else c
    (a0, b0, a1, b1), (other, (ox, oy), bg) = r
    dh = float(np.clip((b1 - b0) / ratio, lo * h, hi * h))
    ncx, ncy = (a0 + a1) / 2, (b0 + b1) / 2
    if not (mask and other.any()):
        c = crop(gray, ncx, ncy, CROP_SIDE * dh)
        return (c, r[0]) if ink else c
    # the window of crop() cut from a local copy (same pixels: it covers the window within the still), masked
    H, W = gray.shape
    side = max(4, int(round(CROP_SIDE * dh)))
    cxc, cyc = float(np.clip(ncx, 0, W - 1)), float(np.clip(ncy, 0, H - 1))
    wx0, wy0 = int(round(cxc - side / 2)), int(round(cyc - side / 2))
    sx0, sy0 = max(0, min(wx0, ox)), max(0, min(wy0, oy))
    sx0, sy0 = sx0 - sx0 % 2, sy0 - sy0 % 2   # even offsets: round() of a .5 centre then gives the same window
    sx1 = min(W, max(wx0 + side, ox + other.shape[1]))
    sy1 = min(H, max(wy0 + side, oy + other.shape[0]))
    g = gray[sy0:sy1, sx0:sx1].copy()
    g[oy - sy0:oy - sy0 + other.shape[0], ox - sx0:ox - sx0 + other.shape[1]][other] = np.uint8(np.clip(bg, 0, 255))
    c = crop(g, cxc - sx0, cyc - sy0, side)
    return (c, r[0]) if ink else c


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


def sheet_crops(gray, rolls, values, labels, text, rng, jitter=True, per_roll=1, negatives=0.35, digit=False,
                ratio=1.0, marks=()):
    """Crops of one sheet. digit: cut with crop_digit (centred on the digit's ink and scaled to its height, other
    ink masked; ratio = ink height over roll height) instead of crop(); marks: centres of separators drawn between
    rolls (appearance.marks), each one a "not a digit" crop."""
    hs = [b[3] - b[1] for b in rolls]
    h = float(np.median(hs))
    xs, ys = [], []
    for b, v in zip(rolls, values):
        cx, cy = centre(b)
        for _ in range(per_roll):
            if jitter:
                f = rng.uniform(0.85, 1.2)
                x, y = cx + rng.normal(0, 0.12) * h, cy + rng.normal(0, 0.12) * h
            else:
                f, x, y = 1.0, cx, cy
            xs.append(crop_digit(gray, x, y, h, ratio=ratio * f) if digit else crop(gray, x, y, CROP_SIDE * h * f))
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
    negs = [tuple(m) for m in marks] + negs[:max(n_neg, len(negs) // 2)]
    for x, y in negs:
        f = rng.uniform(0.85, 1.2)
        if not digit:
            xs.append(crop(gray, x, y, CROP_SIDE * h * f))
        else:   # a negative whose crop snaps to the ink of a roll shows that digit: left out
            c, b = crop_digit(gray, x, y, h, ratio=ratio * f, ink=True)
            if b is not None and len(cs) and \
                    np.min(np.hypot(cs[:, 0] - (b[0] + b[2]) / 2, cs[:, 1] - (b[1] + b[3]) / 2)) < 0.4 * h:
                continue
            xs.append(c)
        ys.append(NONE)
    return xs, ys, h
