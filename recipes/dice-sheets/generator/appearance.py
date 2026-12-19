"""Roll appearances that the realism generator does not draw, added to a generated still before its digit crops are
cut (training data of the digit classifier only).

Each appearance is drawn on a share of the stills given by the configuration (config/appear.json); the shares were
set from real photos of dice-roll sheets:

  marks    commas, dashes or dots written between neighbouring rolls of a line (separators of rolls written as a
           list); their crops are "not a digit" negatives, and the digit crops beside them show the mark.
  struck   a few rolls struck through (one or two strokes, or a scribble) by the writer's pen; label "not a digit":
           a struck roll is not read as a digit (the count check then flags the sheet for review).
  marker   thick strokes (ink spread by a gray-level erosion of radius 0.03-0.06 roll heights).
  faint    faint gray pencil: ink contrast lowered to 45-70 % and slightly blurred.
  ghost    video frame: motion blur of 0.04-0.12 roll heights along a random direction, a ghost copy of the frame
           shifted by 0.06-0.18 roll heights (weight 0.15-0.3), JPEG quality 35-70.

    apply(gray, rolls, values, rng, cfg) -> gray, values, negatives, applied
gray: uint8 still; rolls: roll boxes (x0, y0, x1, y1) in still pixels; values: roll values; negatives: centres of
the marks drawn (for "not a digit" crops); applied: bit mask of the appearances drawn (KINDS order).
"""
import cv2
import numpy as np

NONE = 10
KINDS = ("marks", "struck", "marker", "faint", "ghost")


def _ink_level(gray, rolls):
    """Ink and paper gray levels of the still around its rolls."""
    vals = []
    for b in rolls[:: max(1, len(rolls) // 12)]:
        x0, y0, x1, y1 = (int(round(v)) for v in b)
        w = gray[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        if w.size:
            vals.append((np.percentile(w, 3), np.percentile(w, 90)))
    if not vals:
        return 60.0, 200.0
    v = np.array(vals)
    return float(np.median(v[:, 0])), float(np.median(v[:, 1]))


def _stroke(gray, pts, ink, width):
    """Anti-aliased polyline of the given ink gray and width, drawn as a darkening (ink never lighter than the
    page)."""
    H, W = gray.shape
    layer = np.zeros((H, W), np.uint8)
    p = np.round(np.asarray(pts, np.float64) * 16).astype(np.int32)
    cv2.polylines(layer, [p], False, 255, max(1, int(round(width))), cv2.LINE_AA, shift=4)
    a = layer.astype(np.float32) / 255
    out = gray.astype(np.float32) * (1 - a) + ink * a
    return np.minimum(gray, out.clip(0, 255).astype(np.uint8))


def neighbours(rolls, h):
    """Pairs (k, k + 1) of consecutive rolls on one line (reading order), less than 2.5 h apart."""
    out = []
    for k in range(len(rolls) - 1):
        a, b = rolls[k], rolls[k + 1]
        ax, ay, bx, by = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if abs(by - ay) < 0.5 * h and 0.3 * h < bx - ax < 2.5 * h:
            out.append((k, k + 1))
    return out


def marks(gray, rolls, h, rng, ink, width, kind):
    """Separators between neighbouring rolls; returns the gray and the centres of the marks."""
    cs = []
    for k, j in neighbours(rolls, h):
        a, b = rolls[k], rolls[j]
        gap0, gap1 = a[2], b[0]
        if gap1 - gap0 < 0.15 * h:   # no room between the two digits
            continue
        mx = (gap0 + gap1) / 2
        bot = max(a[3], b[3])
        cy = (a[1] + a[3] + b[1] + b[3]) / 4
        mx += rng.normal(0, 0.05) * h
        if kind == "comma":
            y0 = bot - rng.uniform(0.05, 0.15) * h
            t = rng.uniform(0.15, 0.25) * h
            pts = [(mx + 0.02 * h, y0), (mx + 0.03 * h, y0 + 0.4 * t), (mx - 0.04 * h, y0 + t)]
            centre = (mx, y0 + 0.5 * t)
        elif kind == "dash":
            L = min(rng.uniform(0.12, 0.25) * h, 0.8 * (gap1 - gap0))
            yy = cy + rng.normal(0, 0.08) * h
            pts = [(mx - L / 2, yy + rng.normal(0, 0.03) * h), (mx + L / 2, yy + rng.normal(0, 0.03) * h)]
            centre = (mx, yy)
        else:   # dot
            yy = bot - rng.uniform(0.0, 0.15) * h
            pts = [(mx, yy), (mx + 0.04 * h, yy + 0.02 * h)]
            centre = (mx, yy)
        gray = _stroke(gray, pts, ink, width * (rng.uniform(1.0, 1.3) if kind == "dot" else rng.uniform(0.6, 0.9)))
        cs.append(centre)
    return gray, cs


def struck(gray, rolls, values, h, rng, ink, width, share):
    values = list(values)
    for k, b in enumerate(rolls):
        if rng.random() >= share:
            continue
        x0, y0, x1, y1 = b
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w2, h2 = 0.5 * max(x1 - x0, 0.55 * h), 0.5 * (y1 - y0)
        style = rng.choice(["slash", "cross", "bar", "scribble"], p=[0.35, 0.3, 0.2, 0.15])
        if style == "slash":
            lines = [[(cx - w2 * 1.2, cy + h2), (cx + w2 * 1.2, cy - h2)]]
        elif style == "cross":
            lines = [[(cx - w2 * 1.2, cy + h2), (cx + w2 * 1.2, cy - h2)], [(cx - w2 * 1.2, cy - h2), (cx + w2 * 1.2, cy + h2)]]
        elif style == "bar":
            yy = cy + rng.normal(0, 0.1) * h
            lines = [[(cx - w2 * 1.4, yy), (cx + w2 * 1.4, yy + rng.normal(0, 0.08) * h)]]
        else:
            n = int(rng.integers(4, 8))
            xs = np.linspace(cx - w2, cx + w2, n)
            ys = cy + np.where(np.arange(n) % 2, -h2, h2) * rng.uniform(0.6, 1.0, n)
            lines = [list(zip(xs, ys))]
        for ln in lines:
            gray = _stroke(gray, ln, ink, width * rng.uniform(0.8, 1.3))
        values[k] = NONE
    return gray, values


def marker(gray, h, rng):
    r = int(round(rng.uniform(0.03, 0.06) * h))
    if r < 1:   # digits too small for a visibly thicker pen
        return gray
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.erode(gray, k)


def faint(gray, paper, h, rng):
    f = rng.uniform(0.45, 0.7)
    g = paper - (paper - gray.astype(np.float32)) * f
    g = np.where(gray.astype(np.float32) > paper, gray.astype(np.float32), g)
    s = rng.uniform(0.02, 0.06) * h
    if s > 0.4:
        g = cv2.GaussianBlur(g, (0, 0), s)
    g += rng.normal(0, rng.uniform(1, 4), g.shape)
    return g.clip(0, 255).astype(np.uint8)


def ghost(gray, h, rng):
    g = gray.astype(np.float32)
    L = max(1, int(round(rng.uniform(0.02, 0.06) * h)))
    ang = rng.uniform(0, np.pi)
    k = np.zeros((2 * L + 1, 2 * L + 1), np.float32)
    dx, dy = np.cos(ang) * L, np.sin(ang) * L
    cv2.line(k, (int(round(L - dx)), int(round(L - dy))), (int(round(L + dx)), int(round(L + dy))), 1.0, 1, cv2.LINE_AA)
    g = cv2.filter2D(g, -1, k / max(k.sum(), 1e-6))
    d = rng.uniform(0.06, 0.18) * h
    ang2 = rng.uniform(0, 2 * np.pi)
    M = np.float32([[1, 0, np.cos(ang2) * d], [0, 1, np.sin(ang2) * d]])
    sh = cv2.warpAffine(g, M, (g.shape[1], g.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    a = rng.uniform(0.15, 0.3)
    g = (1 - a) * g + a * sh
    ok, enc = cv2.imencode(".jpg", g.clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 70))])
    return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)


def apply(gray, rolls, values, rng, cfg):
    """Draws the configured appearances on one still. cfg: {"marks": p, "mark_kinds": {"comma": w, "dash": w,
    "dot": w}, "struck": p, "struck_share": [lo, hi], "marker": p, "faint": p, "ghost": p} (p: share of stills)."""
    if not rolls:
        return gray, list(values), [], 0
    h = float(np.median([b[3] - b[1] for b in rolls]))
    ink, paper = _ink_level(gray, rolls)
    width = max(1.0, 0.11 * h)
    negs = []
    values = list(values)
    done = 0
    if rng.random() < cfg.get("marks", 0):
        done |= 1
        kinds = cfg.get("mark_kinds", {"comma": 0.6, "dash": 0.25, "dot": 0.15})
        kind = rng.choice(list(kinds), p=np.array(list(kinds.values())) / sum(kinds.values()))
        gray, negs = marks(gray, rolls, h, rng, ink, width, kind)
    if rng.random() < cfg.get("struck", 0):
        done |= 2
        lo, hi = cfg.get("struck_share", [0.05, 0.2])
        gray, values = struck(gray, rolls, values, h, rng, ink, width, rng.uniform(lo, hi))
    if rng.random() < cfg.get("marker", 0):
        done |= 4
        gray = marker(gray, h, rng)
    if rng.random() < cfg.get("faint", 0):
        done |= 8
        gray = faint(gray, paper, h, rng)
    if rng.random() < cfg.get("ghost", 0):
        done |= 16
        gray = ghost(gray, h, rng)
    return gray, values, negs, done
