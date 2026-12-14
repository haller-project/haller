"""Composition "real backgrounds + simulated handwriting" on annotated photos of blank papers and cards.

One page = one seed phrase written the way people actually write it:
  - writing lines: printed lines detected in the photo (annotation `strokes`: polylines that follow the perspective
    and the curvature); Seyes ruling: main lines; grid paper: 1 or 2 squares per line; plain paper: virtual lines on
    the rectified page, with the drift of a hand (slope, waviness);
  - structure: 12, 18 or 24 words, 1 or 2 columns (filled column by column, sometimes row by row), consecutive
    lines (sometimes one line skipped), numbers (3 pages out of 4) aligned in their column, right or left aligned;
  - size: capital height = 45 to 75 % of the line spacing (Seyes 40 to 65 %), same hand over the whole page; a
    word too long for its column is written smaller;
  - position: baseline placed on the printed line; on a grid, numbers and words aligned on the vertical lines;
    drawn margins; no overlap; all text inside the page and inside the frame;
  - ink: composited by multiplication with the paper (it takes the light, shadow and tint of the photo), blurred to
    the measured blur of the photo, paper noise; the lighting augmentation (lighting.py) is applied AFTER the ink;
  - occluders: the ink goes under the hand (mask); hidden share -> hidden (>= 0.9) or partial (> 0.08);
  - real distributions (aggregated statistics of the real photos, widened x 1.5): crop around the text so that the
    word height relative to the short side follows the real data (median 0.056, data/real_photo_statistics.json),
    text rectified then orientation drawn (upright 80 %, quarter turns 14 %, upside down 6 %), white balance drawn
    towards cold (photographed supports are warmer than the real data), 50 % numbered lists, 12 / 24 words;
  - official cards (annotations with box zones): one word per box, left-aligned on a baseline parallel to the
    bottom of the box, labelled printed numbers, card corners; orientation and scale of the card photos are already
    varied; the evaluation cards (C36-C41) are excluded.
Supports whose printed lines were not detected cleanly (strokes.regular false) are excluded if they are ruled
(writing across the lines would be wrong), and treated as plain paper otherwise. Ground truth in benchmark format.

  python compose.py bench ANNOT WORKDIR OUTPUT N SEED [--codes sv_0001,...] [--sheet PATH.jpg]
  python compose.py shard ANNOT WORKDIR OUTPUT.npz N SEED [--codes ...]
ANNOT: directory of the annotations CODE.json and of the masks they name (`mask`); WORKDIR: photos CODE.jpg.
The annotations are read in the order of ANNOT/order.txt (one CODE.json per line) when that file exists, by file name
otherwise. The shards were drawn with the original codes of the photos in sorted order; the published inputs carry
public names (sv_NNNN, cv_NNNN) that do not sort in that order, and their order.txt restores it.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

os.environ.setdefault("PAGES_REAL_STATS", "1")   # handwriting: handwriting style weights tuned on the real photos
os.environ.setdefault("PAGES_RARE_FONTS", "1")   # handwriting: minority and thinner fonts
HERE = os.path.dirname(os.path.abspath(__file__))
import lighting as lighting  # noqa: E402
import place_writing as P  # noqa: E402
from place_writing import D, U, mnemonic  # noqa: E402
from handwriting import J, JR  # noqa: E402  (log of the drawn factors, without random draws)
import page_extras as V  # noqa: E402  (extra elements, inactive without PAGES_EXTRAS=1)

RULED_TYPES = {"ruled", "large_squares", "small_squares", "grid", "notebook"}
# decoration detected as lines (fans), crumpled paper with fanned lines: plain paper
IGNORED_LINE_CODES = {"P036", "P121", "sv_0130", "sv_0152"}   # original codes and public names of the same two photos
EVAL_CARDS = {f"C{k}" for k in range(36, 42)}   # official cards reserved for evaluation
# Distributions tuned on the real photos (aggregated measurements):
# support photos warmer than the real data (4,710 K versus 5,540 K) -> white balance drawn towards cold;
# orientation at the engine input: mostly upright text, quarter turns and upside-down pages in proportion
LIGHT_TEMPERATURE = dict(t_min=4300.0, t_max=8500.0)
P_ORIENTATION = [0.80, 0.07, 0.06, 0.07]   # 0, 90, 180, 270 degrees after rectification
if V.ORIENTATION == "none":   # rotation-sorting experiment: text always upright
    P_ORIENTATION = [1.0, 0.0, 0.0, 0.0]
elif V.ORIENTATION == "pi":     # Pi camera photos: no quarter turns observed; 180° kept at P_UPSIDE_DOWN_DEVICE
    P_ORIENTATION = [1.0 - V.P_UPSIDE_DOWN_DEVICE, 0.0, V.P_UPSIDE_DOWN_DEVICE, 0.0]
REAL_STATISTICS = os.path.join(HERE, "data", "real_photo_statistics.json")
# Composition on the photo downscaled to LONG_SIDE px on the long side (the network input is 384 px; the tightest crop
# keeps about 2.5 times that resolution), handwriting rendered at K times the resolution then projected
LONG_SIDE = 1024
K = 2.0
# Supports drawn by type, in proportion to the real data (real set: mostly white and ruled sheets, no coloured or
# illustrated paper): coloured papers, patterned papers and Post-its are a minority
TYPE_WEIGHTS = {"plain": 30, "ruled": 20, "notebook": 10, "large_squares": 6, "small_squares": 6, "grid": 4,
               "bristol": 5, "folded_crumpled": 8, "postit": 6, "coloured": 4, "other": 1}
INK_TINTS = {"blue": (0.16, 0.22, 0.55), "black": (0.10, 0.10, 0.12), "light_blue": (0.30, 0.40, 0.75),
            "grey": (0.40, 0.40, 0.42)}
# Order in which the support types are drawn from (an index into this order is drawn): the order of the original
# implementation; unknown types come last, sorted by name.
TYPE_ORDER = ("other", "plain", "bristol", "notebook", "card", "coloured", "large_squares", "ruled", "small_squares",
              "folded_crumpled", "postit", "grid")


def type_rank(t):
    return (TYPE_ORDER.index(t), "") if t in TYPE_ORDER else (len(TYPE_ORDER), t)


# ---------- line geometry ----------

def resample_line(pts, step=2.0):
    pts = np.asarray(pts, float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    if d[-1] < 2 * step:
        return None
    s = np.arange(0, d[-1], step)
    return np.c_[np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])]


def in_polygon(pts, poly):
    import cv2
    poly = np.float32(poly).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in pts])


def useful_region(a, w, h, margin):
    """Page polygon shrunk by `margin` px, clipped to the photo frame (minus the same margin)."""
    import cv2
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.int32(np.round(a["page"]))], 1)
    m[:int(margin)] = 0
    m[h - int(margin):] = 0
    m[:, :int(margin)] = 0
    m[:, w - int(margin):] = 0
    m = cv2.erode(m, np.ones((int(2 * margin) | 1, int(2 * margin) | 1), np.uint8))
    return m > 0


class WritingLine:
    """Baseline: points every 2 px (photo coordinates), writing direction, line spacing above."""

    def __init__(self, pts):
        self.p = pts
        t = np.gradient(pts, axis=0)
        t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-6)[:, None]
        self.t = t
        self.height = np.c_[t[:, 1], -t[:, 0]]   # "upward" normal if the writing goes from left to right
        self.H = None

    @property
    def length(self):
        return 2.0 * (len(self.p) - 1)

    def point(self, s):
        i = np.clip(s / 2.0, 0, len(self.p) - 1)
        i0 = int(np.floor(i))
        i1 = min(i0 + 1, len(self.p) - 1)
        f = i - i0
        return self.p[i0] * (1 - f) + self.p[i1] * f, self.t[i0], self.height[i0]


def cut(pts, region):
    """Longest run of polyline points inside the region."""
    h, w = region.shape
    xi, yi = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
    ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    ok[ok] = region[yi[ok], xi[ok]]
    best, cur, run_start = (0, 0), 0, 0
    for i, v in enumerate(np.r_[ok, False]):
        if v:
            if cur == 0:
                run_start = i
            cur += 1
        else:
            if cur > best[1] - best[0]:
                best = (run_start, run_start + cur)
            cur = 0
    return pts[best[0]:best[1]] if best[1] - best[0] > 10 else None


def line_spacing(wline, other):
    """Mean distance from `wline` to the polyline `other`, and sign (is `other` above according to wline.height?)."""
    from scipy.spatial import cKDTree
    tr = cKDTree(other.p)
    idx = np.linspace(0, len(wline.p) - 1, 15).astype(int)
    d, j = tr.query(wline.p[idx])
    v = other.p[j] - wline.p[idx]
    sign = np.sign(np.sum(v * wline.height[idx], 1))
    return float(np.median(d)), float(np.median(sign))


def printed_lines(a, region, rng, L):
    """Baselines on the printed lines (top -> bottom), each with its line spacing H; None if unusable."""
    fam = a["strokes"]["writing"]
    raw_lines = fam["lines"]
    line_pitch = fam["step"]
    typ = a.get("support")
    if typ == "large_squares":
        ph = fam.get("seyes_phase", 0)
        idx = list(range(ph, len(raw_lines), 4))
        step = 4
    else:
        options = [k for k in (1, 2, 3) if 0.022 * L <= k * line_pitch <= 0.075 * L]
        if typ in ("small_squares", "grid"):
            options = [k for k in options if k <= 2] or options
        else:
            options = [k for k in options if k == 1] or options[:1]
        step = int(rng.choice(options)) if options else (1 if line_pitch >= 0.022 * L else 2)
        idx = list(range(int(rng.integers(step)), len(raw_lines), step))
    # regular pairs: from line j to j + step, all intermediate pairs regular
    ok = [bool(l.get("next_ok")) for l in raw_lines]
    res = []
    for i in idx:
        if i - step < 0:
            continue   # no line above: the first printed line receives no writing
        if not all(ok[i - step:i]):
            res.append(None)
            continue
        q = resample_line(raw_lines[i]["pts"])
        q = cut(q, region) if q is not None else None
        if q is None:
            res.append(None)
            continue
        wline = WritingLine(q)
        above = WritingLine(np.asarray(raw_lines[i - step]["pts"], float))
        d, sg = line_spacing(wline, above)
        wline.H = d
        wline.sign = sg
        res.append(wline)
    vals = [l for l in res if l is not None]
    if not vals:
        return None, step
    sg = np.sign(np.median([l.sign for l in vals])) or 1.0
    if sg < 0:   # the line above is on the side opposite to the normal: write in the other direction
        for l in vals:
            H_ = l.H
            l.__init__(l.p[::-1].copy())
            l.H = H_
    return res, step


def free_writing_lines(a, region, rng, L):
    """Plain paper: virtual lines on the rectified page, drawn spacing, hand drift."""
    lib = a["lines"] if a["lines"].get("free") else dict(step_min=0.05, step_max=0.09)
    step = rng.uniform(lib["step_min"], lib["step_max"])
    Hm = P.homography([(0, 0), (1, 0), (1, 1), (0, 1)], a["page"])
    slope0 = rng.normal(0, 0.015)
    y = rng.uniform(1.0, 1.6) * step
    res = []
    while y < 0.97:
        xs = np.linspace(0.0, 1.0, 60)
        ys = y + (slope0 + rng.normal(0, 0.006)) * (xs - 0.5) + rng.normal(0, 0.002) * np.sin(
            xs * rng.uniform(2, 6) + rng.uniform(0, 6))
        q = resample_line(P.apply_homography(Hm, np.c_[xs, ys]))
        q = cut(q, region) if q is not None else None
        if q is not None:
            wline = WritingLine(q)
            top = P.apply_homography(Hm, np.c_[xs, ys - step])
            wline.H = float(np.median(np.hypot(*(top - P.apply_homography(Hm, np.c_[xs, ys])).T)))
            res.append(wline)
        else:
            res.append(None)
        y += step
    return res, 1


def crossings(wline, across):
    """Curvilinear abscissae where the vertical grid lines cross the baseline."""
    if not across:
        return None
    from scipy.spatial import cKDTree
    pts = np.concatenate([resample_line(l["pts"]) for l in across["lines"]
                          if resample_line(l["pts"]) is not None])
    d, _ = cKDTree(pts).query(wline.p)
    s = []
    for i in range(1, len(d) - 1):
        if d[i] < 2.5 and d[i] <= d[i - 1] and d[i] <= d[i + 1]:
            if not s or 2.0 * i - s[-1] > 6:
                s.append(2.0 * i)
    return np.array(s) if len(s) >= 3 else None


# ---------- ink ----------

def measure_photo(rgb, region):
    """Blur (sigma, px) and noise (standard deviation) of the paper, measured inside the page."""
    from scipy import ndimage
    g = rgb.mean(2)
    ys, xs = np.nonzero(region)
    if len(xs) < 1000:
        return 1.0, 2.0
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    c = g[y0:y1, x0:x1]
    blur = P.photo_blur(c)
    res = c - ndimage.median_filter(c, 3)
    noise = float(1.4826 * np.median(np.abs(res[region[y0:y1, x0:x1]])))
    return blur, noise


def render_text(hand, text, h, rng, k=None, height_min=None, maxw=None):
    """Word or number rendered at K times the photo resolution: (alpha, base, x_ink0, x_ink1, y0, y1).
    maxw (photo px): a word that is too long is written smaller (down to 0.6 of the height) then tighter (pages)."""
    k = k or K
    m, base = U.write_word(hand, text, h * k, rng, maxw=maxw * k if maxw else None)
    al = 1 - np.asarray(m, np.float32) / 255.0
    ys, xs = np.nonzero(al > 0.25)
    if len(xs) == 0:
        return None
    return al, base, xs.min(), xs.max() + 1, ys.min(), ys.max() + 1


def record_render(rendered):
    """Variety log: gap between the letters of the word actually placed."""
    if rendered is not None:
        JR.record_word(255 * (1 - rendered[0]))


def put_ink(rgb, wline, s0, rendered, ink, blur, noise, rng, k=None):
    """Places a rendered text on the baseline `wline` starting at abscissa s0 (start of the ink). Returns the ink
    quadrilateral in the photo, the working box and the alpha, without writing into rgb yet."""
    from scipy import ndimage
    k = k or K
    al, base, ex0, ex1, ey0, ey1 = rendered
    avail_w = (ex1 - ex0) / k
    (p0, t0, n0), (p1, t1, n1) = wline.point(s0), wline.point(s0 + avail_w)
    # ink rectangle -> quadrilateral that follows the baseline (local slope)
    hy0, hy1 = (base - ey0) / k, (ey1 - base) / k      # above and below the baseline
    q = np.array([p0 + n0 * hy0, p1 + n1 * hy0, p1 - n1 * hy1, p0 - n0 * hy1])
    src = [(ex0, ey0), (ex1, ey0), (ex1, ey1), (ex0, ey1)]
    Hm = P.homography(src, q)
    bx0, by0 = np.floor(q.min(0)).astype(int) - 3
    bx1, by1 = np.ceil(q.max(0)).astype(int) + 3
    H_, W_ = rgb.shape[:2]
    bx0, by0, bx1, by1 = max(0, bx0), max(0, by0), min(W_, bx1), min(H_, by1)
    if bx1 <= bx0 or by1 <= by0:
        return None
    gx, gy = np.meshgrid(np.arange(bx0, bx1) + 0.5, np.arange(by0, by1) + 0.5)
    uv = P.apply_homography(np.linalg.inv(Hm), np.c_[gx.ravel(), gy.ravel()])
    a_l = ndimage.uniform_filter(al, size=int(k))
    a = ndimage.map_coordinates(a_l, [uv[:, 1], uv[:, 0]], order=1, cval=0).reshape(gx.shape)
    if ink["kind"] == "pencil":
        a *= np.clip(rng.normal(0.8, 0.2, a.shape), 0.3, 1)
    a = ndimage.gaussian_filter(a, max(0.35, blur * rng.uniform(0.7, 1.0)))
    a = np.clip(a * ink["opacity"], 0, 1)
    return dict(quad=q.tolist(), box=(bx0, by0, bx1, by1), a=a)


def apply_ink(rgb, pose, ink, noise, rng):
    bx0, by0, bx1, by1 = pose["box"]
    a = pose["a"][..., None]
    T = np.asarray(ink["T"], np.float32)
    zone = rgb[by0:by1, bx0:bx1]
    out = zone * (1 - a + a * T)
    out += a * rng.normal(0, max(0.5, 0.7 * noise), out.shape[:2])[..., None]
    rgb[by0:by1, bx0:bx1] = out


def link(objects):
    """Number -> word links (indices in objects) for the link channel: same position k."""
    num = {o["k"]: i for i, o in enumerate(objects) if o.get("category") == "number" and "k" in o}
    return [(num[o["k"]], i) for i, o in enumerate(objects) if o.get("category") == "word" and o.get("k") in num]


def writing_axis(wlines):
    """Angle (degrees, photo coordinates, y downward) of the mean writing direction of the lines."""
    t = np.mean([l.t.mean(0) for l in wlines], 0)
    return round(float(np.degrees(np.arctan2(t[1], t[0]))), 1)


def turn_k(im, v, k):
    """Quarter turn(s) counter-clockwise (as P.turn), photo and ground truth."""
    for _ in range(k % 4):
        w, h = im.size
        im = im.transpose(Image.ROTATE_90)
        f = lambda pts: [[y, w - x] for x, y in pts]  # noqa: E731
        v = dict(v, objects=[dict(o, quad=f(o["quad"])) for o in v["objects"]],
                 cards=[dict(c, corners=f(c["corners"])) for c in v.get("cards", [])])
        if v.get("axis") is not None:
            v["axis"] = round(((v["axis"] - 90 + 180) % 360) - 180, 1)
    return im, v


def rectify_and_turn(im, v, rng):
    """Papers: text set upright (writing direction to the right), then orientation drawn from P_ORIENTATION."""
    if v.get("axis") is None:
        return im, v
    k = int(round(v["axis"] / 90.0)) % 4    # ROTATE_90 subtracts 90 degrees from the axis
    im, v = turn_k(im, v, k)
    kk = int(rng.choice(4, p=P_ORIENTATION))
    im, v = turn_k(im, v, kk)
    v["orientation"] = 90 * kk
    return im, v


def ink_present(rgb, mask):
    """Dark marks thicker than a printed line (printed text, logo, ink), excluding occluders."""
    import cv2
    g = rgb.mean(2).astype(np.uint8)
    kf = int(31 * max(g.shape) / 2048) | 1
    background = cv2.medianBlur(g, max(kf, 9)).astype(np.int16)
    d = background - g
    t = (d > np.maximum(18, 0.22 * background)).astype(np.uint8)   # relative threshold: also valid in low light
    ko = 5 if max(g.shape) > 1500 else 3
    t = cv2.morphologyEx(t, cv2.MORPH_OPEN, np.ones((ko, ko), np.uint8))
    return (t > 0) & (mask < 0.5)


# ---------- page ----------

def boxes_overlap(q, others, tol=0.04):
    b = np.array(q)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()
    for (u0, v0, u1, v1) in others:
        iw, ih = min(x1, u1) - max(x0, u0), min(y1, v1) - max(y0, v0)
        if iw > 0 and ih > 0 and iw * ih > tol * min((x1 - x0) * (y1 - y0), (u1 - u0) * (v1 - v0)):
            return True
    return False


def layout(lines, n, rng, L):
    """Choice of lines, columns and order: list of (word index, line, column) or None."""
    cols_opts = ([1, 2] if rng.random() < 0.6 else [2, 1]) if n <= 12 else ([2, 1] if rng.random() < 0.7 else [1, 2])
    skip = 2 if rng.random() < 0.12 else 1
    for cols in cols_opts:
        rows = -(-n // cols)
        cands = []
        for j0 in range(len(lines)):
            sel = [j0 + skip * r for r in range(rows)]
            if sel[-1] >= len(lines) or any(lines[j] is None for j in sel):
                continue
            Lmin = min(lines[j].length for j in sel)
            H = np.median([lines[j].H for j in sel])
            if Lmin < cols * 6.0 * H:
                continue
            cands.append(sel)
        if cands:
            sel = cands[int(rng.integers(len(cands)))]
            per_row = cols == 2 and rng.random() < 0.2
            places = []
            for k in range(n):
                r, c = (k // cols, k % cols) if per_row else (k % rows, k // rows)
                places.append((k, sel[r], c))
            return places, cols, rows, sel
    return None


def open_reduced(a, workdir):
    """Photo downscaled to LONG_SIDE px on the long side and annotation scaled accordingly."""
    im = Image.open(os.path.join(workdir, a["image"])).convert("RGB")
    f = LONG_SIDE / max(im.size)
    if f >= 1:
        return im, a
    im = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS)
    sc = lambda q: (np.asarray(q, float) * f).tolist() if q is not None else None  # noqa: E731
    b = dict(a)
    for key_ in ("page", "corners"):
        if b.get(key_) is not None:
            b[key_] = sc(b[key_])
    b["exclude"] = [sc(q) for q in a.get("exclude", [])]
    if a.get("zones") is not None:
        b["zones"] = [dict(z, quad=sc(z["quad"]), number_quad=sc(z.get("number_quad"))) for z in a["zones"]]
    if a.get("strokes"):
        t = dict(a["strokes"])
        for name in ("writing", "across"):
            if t.get(name):
                t[name] = dict(t[name], step=t[name]["step"] * f,
                              lines=[dict(l, pts=sc(l["pts"])) for l in t[name]["lines"]])
        b["strokes"] = t
    return im, b


def render(a, workdir, annot, rng, ex, par, fonts, attempts=6):
    im, a = open_reduced(a, workdir)
    w, h = im.size
    L = max(w, h)
    rgb0 = np.asarray(im, np.float32)
    mask = np.zeros((h, w), np.float32)
    if a.get("mask") and os.path.exists(os.path.join(annot, a["mask"])):
        mask = (np.asarray(Image.open(os.path.join(annot, a["mask"])).convert("L").resize((w, h)),
                             np.float32) > 127).astype(np.float32)
    region = useful_region(a, w, h, margin=0.012 * L)
    blur, noise = measure_photo(rgb0, region)
    code = a["image"][:-4]
    t = a.get("strokes") or {}
    printed = bool(t.get("regular")) and code not in IGNORED_LINE_CODES
    for attempt in range(attempts):
        J.reopen_page()
        if printed:
            lines, step = printed_lines(a, region, rng, L)
        else:
            lines, step = free_writing_lines(a, region, rng, L)
        if not lines:
            continue
        # real data: 12 words 74 %, 24 words 26 %; 24 is drawn more often (pages that are too small fall back to 12)
        n = int(rng.choice([12, 24, 18], p=[0.5, 0.42, 0.08]))
        mp = layout(lines, n, rng, L) or (layout(lines, 12, rng, L) if n != 12 else None)
        if mp is None:
            continue
        places, cols, rows, sel = mp
        n = len(places)
        out = compose_page(a, rgb0, mask, region, lines, places, cols, sel, blur, noise, rng, ex, par, fonts,
                            printed and a.get("support") in ("small_squares", "grid", "large_squares"), L)
        if out is not None:
            return out
    return None


def compose_page(a, rgb0, mask, region, lines, places, cols, sel, blur, noise, rng, ex, par, fonts, squares, L):
    h, w = mask.shape
    n = len(places)
    existing_ink = ink_present(rgb0, mask)
    style = D.STYLES[rng.choice(3, p=np.array(D.STYLE_WEIGHTS) / sum(D.STYLE_WEIGHTS))]
    hand = D.Hand(style, rng, ex, par, fonts)
    kind = str(rng.choice(["ballpoint", "felt_tip", "pencil"], p=[0.6, 0.25, 0.15]))
    colour_name = str(rng.choice(list(INK_TINTS), p=[0.5, 0.35, 0.1, 0.05])) if kind != "pencil" else "grey"
    T = np.clip(np.array(INK_TINTS[colour_name]) * rng.uniform(0.75, 1.2), 0.02, 0.9)
    ink = dict(kind=kind, T=T, opacity=rng.uniform(0.8, 1.0) if kind != "pencil" else rng.uniform(0.55, 0.85))
    words = list(mnemonic(rng.bytes(n * 4 // 3)))
    seyes = a.get("support") == "large_squares"
    f = rng.uniform(0.40, 0.65) if seyes else rng.uniform(0.45, 0.75)
    Hs = np.array([lines[j].H for j in sel])
    hcap = f * float(np.median(Hs))
    numbers = rng.random() < 0.5   # real data: 44 % numbered lists
    fmt = str(rng.choice(["", ".", ")"], p=[0.35, 0.4, 0.25])) if numbers else ""
    number_right = rng.random() < 0.5
    # columns aligned in the frame of the rectified page (parallel to the page edge, perspective included):
    # coordinate c(s) along each line = page axis closest to the writing direction
    Hinv = np.linalg.inv(P.homography([(0, 0), (1, 0), (1, 1), (0, 1)], a["page"]))
    cs = {}

    def coord(j):   # coordinate along line j (computed on demand: title or fingerprint lines)
        if j not in cs:
            uv = P.apply_homography(Hinv, lines[j].p)
            d = uv[-1] - uv[0]
            ax = int(abs(d[1]) > abs(d[0]))
            c_ = uv[:, ax] * (1 if d[ax] >= 0 else -1)
            cs[j] = np.maximum.accumulate(c_)
        return cs[j]
    for j in set(sel):
        coord(j)
    c_start = max(cs[j][0] for j in sel)
    c_end = min(cs[j][-1] for j in sel)
    if c_end - c_start <= 0:
        return None
    margin_c = c_start + rng.uniform(0.03, 0.12) * (c_end - c_start)
    col2_c = c_start + rng.uniform(0.47, 0.56) * (c_end - c_start)

    def s_of(j, c):
        return float(np.interp(c, coord(j), 2.0 * np.arange(len(coord(j)))))

    column_start_c = [margin_c] + ([col2_c] if cols == 2 else [])
    number_width = 0.0
    rendered_numbers = {}
    if numbers:
        for k, _, _ in places:
            r = render_text(hand, f"{k + 1}{fmt}", hcap * rng.uniform(0.9, 1.0), rng)
            if r is not None:
                rendered_numbers[k] = r
        number_width = max([(r[3] - r[2]) / K for r in rendered_numbers.values()] or [0])
    line_step = (rng.uniform(0.5, 1.2) if fmt else rng.uniform(0.8, 1.6)) * hcap
    rgb = rgb0.copy()
    poses, boxes_, objects = [], [], []

    def fit_line(wline, s, cr):
        if cr is None:
            return s
        j = np.searchsorted(cr, s - 1)
        if j >= len(cr):
            return s
        s2 = float(cr[j]) + rng.uniform(0.1, 0.3) * hcap
        return s2 if s2 - s < 0.8 * hcap else s   # nearby grid square: aligned; large mesh (Seyes): written straight after

    # grid: each column starts on the same printed vertical line, chosen on the first row
    verticals = None
    if squares and a["strokes"].get("across"):
        from scipy.spatial import cKDTree
        verticals = [resample_line(l["pts"]) for l in a["strokes"]["across"]["lines"]]
        verticals = [v for v in verticals if v is not None]

    def crosses(wline, v):
        d, i = cKDTree(wline.p).query(v)
        k = int(np.argmin(d))
        return 2.0 * i[k] if d[k] < 3 else None

    col_v = {}
    if verticals:
        j0 = sel[0]
        for c, cc in enumerate(column_start_c):
            s_target = s_of(j0, cc)
            best = None
            for vi, v in enumerate(verticals):
                sx = crosses(lines[j0], v)
                if sx is not None and sx >= s_target - 1 and (best is None or sx < best[0]):
                    best = (sx, vi)
            if best:
                col_v[c] = best[1]
        offset = rng.uniform(0.1, 0.3) * hcap

    for k, j, c in places:
        wline = lines[j]
        cr = crossings(wline, a["strokes"].get("across")) if squares else None
        s_col = fit_line(wline, s_of(j, column_start_c[c]), cr)
        if c in col_v:
            sx = crosses(wline, verticals[col_v[c]])
            if sx is not None:
                s_col = sx + offset
        column_end = (s_of(j, column_start_c[1]) - 0.4 * hcap) if (cols == 2 and c == 0) else wline.length - 0.02 * L
        if numbers and k in rendered_numbers:
            rn = rendered_numbers[k]
            wn = (rn[3] - rn[2]) / K
            sn = s_col + (number_width - wn if number_right else 0) + rng.normal(0, 0.03 * hcap)
            s_word = fit_line(wline, s_col + number_width + line_step, cr)
            pn = put_ink(rgb, wline, max(0.0, sn), rn, ink, blur, noise, rng)
            if pn is None:
                return None
            pn["object"] = dict(category="number", k=k, value=k + 1)
            poses.append(pn)
        else:
            s_word = s_col
        hm = hcap * rng.uniform(0.94, 1.06)
        rm = render_text(hand, words[k], hm, rng)
        if rm is None:
            return None
        avail_w = (rm[3] - rm[2]) / K
        available = column_end - s_word
        if available < 3 * hcap:
            return None
        if avail_w > available:   # word too long for the column: the hand writes smaller and tighter
            rm = render_text(hand, words[k], hm, rng, maxw=available * 0.97)
            if rm is None or (rm[3] - rm[2]) / K > available:
                return None
        record_render(rm)
        pm = put_ink(rgb, wline, s_word + rng.normal(0, 0.05 * hcap), rm, ink, blur, noise, rng)
        if pm is None:
            return None
        pm["object"] = dict(category="word", k=k, word=words[k], col=c)
        poses.append(pm)
    extras = texts_extra(hand, rgb, lines, sel, s_of, c_start, c_end, margin_c, hcap, ink, blur, noise, rng) \
        if V.EXTRAS else []
    # checks: everything inside the page and the frame, no overlap, nothing on text already printed or written
    for p_ in poses:
        bx0, by0, bx1, by1 = p_["box"]
        if existing_ink[by0:by1, bx0:bx1].mean() > 0.004:
            return None
        q = np.array(p_["quad"])
        if q[:, 0].min() < 0 or q[:, 1].min() < 0 or q[:, 0].max() >= w or q[:, 1].max() >= h:
            return None
        if not in_polygon(q, a["page"]).all():
            return None
        if boxes_overlap(q, boxes_):
            return None
        boxes_.append((q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()))
    for p_ in extras:   # title, label, fingerprint: dropped if they go outside, overlap or fall on ink
        bx0, by0, bx1, by1 = p_["box"]
        q = np.array(p_["quad"])
        if existing_ink[by0:by1, bx0:bx1].mean() > 0.004 or q[:, 0].min() < 0 or q[:, 1].min() < 0 or \
                q[:, 0].max() >= w or q[:, 1].max() >= h or not in_polygon(q, a["page"]).all() or \
                boxes_overlap(q, boxes_):
            continue
        boxes_.append((q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()))
        poses.append(p_)
    for p_ in poses:
        bx0, by0, bx1, by1 = p_["box"]
        before = rgb[by0:by1, bx0:bx1].copy()
        apply_ink(rgb, p_, p_.get("ink", ink), noise, rng)
        m = mask[by0:by1, bx0:bx1]
        d = np.abs(rgb[by0:by1, bx0:bx1] - before).sum(2)
        tot = d.sum()
        hid = float((d * m).sum() / tot) if tot > 0 else 0.0
        rgb[by0:by1, bx0:bx1] = rgb[by0:by1, bx0:bx1] * (1 - m[..., None]) + before * m[..., None]
        o = dict(p_["object"], quad=p_["quad"], hidden_share=round(hid, 3))
        if hid >= 0.9:
            o["hidden"] = True
        elif hid > 0.08:
            o["partial"] = True
        objects.append(o)
        for qm in p_.get("fragments", []):   # pieces of a fingerprint or a label: occlusion state of the text
            objects.append(dict(category="fragment", of_category=o["category"], quad=qm,
                               **{k_: o[k_] for k_ in ("hidden", "partial") if k_ in o}))
    for qx in a.get("exclude", []):
        objects.append(dict(category="word", hidden=True, quad=qx))
    rgb, aug = lighting.augment(rgb, rng, **LIGHT_TEMPERATURE)   # lighting after the ink: paper and ink together
    out = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    v = dict(objects=objects, cards=[], links=link(objects), words=words, style=style, defect="real_support", n=n, type="list",
             format="list", support=a.get("support", "real"), ink=kind, colour=colour_name, blur=round(blur, 2),
             noise=round(noise, 2), source=a["image"], ambiguous=False, lighting=aug, occlusion=bool(mask.any()),
             columns=cols, numbers=numbers, lines="printed" if a.get("strokes", {}).get("regular") else "free_lines",
             relative_height=round(f, 2), axis=writing_axis([lines[j] for j in sel]))
    return out, v


def render_line(hand, text, h, rng):
    """Multi-word text (title, fingerprint) rendered like render_text, with real spaces (page_extras.write_line)."""
    spans = []
    m, base = V.write_line(hand, text, h * K, rng, spans=spans)
    if m is None:
        return None
    al = 1 - np.asarray(m, np.float32) / 255.0
    ys, xs = np.nonzero(al > 0.25)
    if len(xs) == 0:
        return None
    render_line.fragments = V.fragment_boxes(m, spans, threshold=255 * 0.75)   # boxes of the pieces (alpha > 0.25)
    return al, base, xs.min(), xs.max() + 1, ys.min(), ys.max() + 1


def fragment_quads(rendered, pose, boxes_):
    """Quadrilaterals in the photo of the pieces `boxes_` (render coordinates) of a text placed by poser(): same
    homography as the whole text (ink rectangle of the render to the placed quadrilateral)."""
    _, _, ex0, ex1, ey0, ey1 = rendered
    Hm = P.homography([(ex0, ey0), (ex1, ey0), (ex1, ey1), (ex0, ey1)], np.array(pose["quad"]))
    return [P.apply_homography(Hm, np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)).tolist()
            for x0, y0, x1, y1 in boxes_]


def place_on(rgb, wline, s0, r, ink, blur, noise, rng):
    """put_ink() for an extra text; None if the placement is degenerate (line too short: singular homography)."""
    if r is None:
        return None
    try:
        return put_ink(rgb, wline, s0, r, ink, blur, noise, rng)
    except np.linalg.LinAlgError:
        return None


def texts_extra(hand, rgb, lines, sel, s_of, c_start, c_end, margin_c, hcap, ink, blur, noise, rng):
    """Extra elements: title on a free line above the list, fingerprint (with optional label) below."""
    out = []
    emnist = hand.font is None
    step = sel[1] - sel[0] if len(sel) > 1 else 1
    if rng.random() < V.P_TITLE:
        j = sel[0] - step * int(rng.choice([1, 2], p=[0.6, 0.4]))
        if 0 <= j < len(lines) and lines[j] is not None:
            t = V.letter_case(V.title_text(rng, U.bip39(), emnist), hand, rng)
            r = render_line(hand, t, hcap * rng.uniform(1.0, 1.3), rng)
            c0 = margin_c if rng.random() < 0.5 else c_start + rng.uniform(0.1, 0.35) * (c_end - c_start)
            p_ = place_on(rgb, lines[j], max(0.0, s_of(j, c0)), r, ink, blur, noise, rng)
            if p_:
                p_["object"] = dict(category="title")
                out.append(p_)
    if rng.random() < V.P_FINGERPRINT:
        j = sel[-1] + step * int(rng.choice([1, 2], p=[0.6, 0.4]))
        label = rng.random() < V.P_LABEL
        prefix_, hx = V.fingerprint_text(rng, emnist)
        if not emnist and rng.random() < 0.6:
            hx = hx.lower()
        lines_e = [("label", V.letter_case(V.clean_text(str(rng.choice(V.LABELS)), emnist), hand, rng))] if label \
            else []
        lines_e.append(("fingerprint", (V.letter_case(prefix_, hand, rng) if prefix_ and not label else "") + hx))
        ink_ = dict(ink, kind="pencil", T=np.array(INK_TINTS["grey"]), opacity=rng.uniform(0.55, 0.85)) \
            if rng.random() < V.P_FINGERPRINT_PENCIL else ink
        c0 = margin_c if rng.random() < 0.7 else c_start + rng.uniform(0.3, 0.5) * (c_end - c_start)
        for category, t in lines_e:
            if not (0 <= j < len(lines)) or lines[j] is None:
                break
            r = render_line(hand, t, hcap * rng.uniform(0.75, 1.0), rng)
            boxes_ = render_line.fragments if r is not None else []
            p_ = place_on(rgb, lines[j], max(0.0, s_of(j, c0)), r, ink_, blur, noise, rng)
            if p_:
                p_["object"] = dict(category=category)
                p_["ink"] = ink_
                p_["fragments"] = fragment_quads(r, p_, boxes_)   # targets of the "word" output (WORD_TEXT_CATEGORIES)
                out.append(p_)
            j += step
    return out


def split_texts(v):
    """Titles, labels, fingerprints moved out of `objects` (first-detector targets and benchmarks unchanged)."""
    if not V.EXTRAS:
        return v
    t = [o for o in v["objects"] if o.get("category") in V.TEXT_CATEGORIES and not o.get("hidden")]
    mo = [o for o in v["objects"] if o.get("category") == "fragment"]   # words of fingerprints and labels (targets only)
    ob = [o for o in v["objects"] if o.get("category") not in V.TEXT_CATEGORIES and o.get("category") != "fragment"]
    for c_ in V.TEXT_CATEGORIES:
        J.record("texts_" + c_, sum(1 for o in t if o["category"] == c_))
    return dict(v, objects=ob, texts=t, fragments=mo, links=link(ob))


def outside_frame(q, w, h):
    import cv2
    q = np.float32(q)
    a = abs(cv2.contourArea(q))
    if a <= 0:
        return 1.0
    r, _ = cv2.intersectConvexConvex(q, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return float(max(0.0, 1 - r / a))


def render_card(a, workdir, annot, rng, ex, par, fonts):
    """Printed official card (cards.py): one word per box in the order of the printed numbers, placed on a baseline
    parallel to the bottom of the box, left-aligned; height 45 to 70 % of the box, same hand over the card."""
    im, a = open_reduced(a, workdir)
    w, h = im.size
    rgb0 = np.asarray(im, np.float32)
    region = np.ones((h, w), bool)
    if a.get("corners"):
        import cv2
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.int32(np.round(a["corners"]))], 1)
        region = m > 0
    blur, noise = measure_photo(rgb0, region)
    boxes = sorted([z for z in a["zones"] if z.get("number")], key=lambda z: z["number"])
    if not boxes:
        return None
    nmax = len(boxes)
    n = nmax if nmax in (12, 18, 24) else max([k for k in (12, 18, 24) if k <= nmax] or [nmax])
    if nmax == 24 and rng.random() < 0.15:
        n = 12
    style = D.STYLES[rng.choice(3, p=np.array(D.STYLE_WEIGHTS) / sum(D.STYLE_WEIGHTS))]
    hand = D.Hand(style, rng, ex, par, fonts)
    kind = str(rng.choice(["ballpoint", "felt_tip", "pencil"], p=[0.6, 0.25, 0.15]))
    colour_name = str(rng.choice(list(INK_TINTS), p=[0.5, 0.35, 0.1, 0.05])) if kind != "pencil" else "grey"
    ink = dict(kind=kind, T=np.clip(np.array(INK_TINTS[colour_name]) * rng.uniform(0.75, 1.2), 0.02, 0.9),
                 opacity=rng.uniform(0.8, 1.0) if kind != "pencil" else rng.uniform(0.55, 0.85))
    words = list(mnemonic(rng.bytes(n * 4 // 3)))
    f = rng.uniform(0.45, 0.7)
    raised = rng.uniform(0.08, 0.2)
    start_pos = rng.uniform(0.03, 0.1)
    rgb = rgb0.copy()
    poses = []
    for k, z in enumerate(boxes[:n]):
        q = np.array(z["quad"], float)
        hz = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
        bottom = np.array([q[3] + (q[0] - q[3]) * raised, q[2] + (q[1] - q[2]) * raised])
        pts = resample_line(bottom)
        if pts is None:
            return None
        wline = WritingLine(pts)
        if np.dot(wline.height[0], q[0] - q[3]) < 0:
            return None
        hc = f * hz * rng.uniform(0.95, 1.05)
        rm = render_text(hand, words[k], hc, rng)
        if rm is None:
            return None
        available = wline.length * (0.97 - start_pos)
        avail_w = (rm[3] - rm[2]) / K
        if avail_w > available:   # word too long for the box: smaller and tighter
            rm = render_text(hand, words[k], hc, rng, maxw=available * 0.97)
            if rm is None or (rm[3] - rm[2]) / K > available:
                return None
        record_render(rm)
        pm = put_ink(rgb, wline, start_pos * wline.length, rm, ink, blur, noise, rng)
        if pm is None:
            return None
        pm["object"] = dict(category="word", k=k, word=words[k])
        poses.append(pm)
    objects = []
    for p_ in poses:
        apply_ink(rgb, p_, ink, noise, rng)
        outside = outside_frame(p_["quad"], w, h)
        o = dict(p_["object"], quad=p_["quad"], hidden_share=round(outside, 3))
        if outside >= 0.9:
            o["hidden"] = True
        elif outside > 0.08:
            o["partial"] = True
        objects.append(o)
    for z in boxes:
        if z.get("number_quad"):
            objects.append(dict(category="number", k=z["number"] - 1, value=z["number"], printed=True,
                               quad=z["number_quad"]))
    rgb, aug = lighting.augment(rgb, rng, **LIGHT_TEMPERATURE)
    out = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    cards = [dict(corners=a["corners"], target=True, n=n)] if a.get("corners") else []
    v = dict(objects=objects, cards=cards, links=link(objects), words=words, style=style, defect="real_card", n=n, type="card",
             format="card", support="card_" + str(a.get("card", a.get("template", "?"))), ink=kind, colour=colour_name,
             blur=round(blur, 2), noise=round(noise, 2), source=a["image"], ambiguous=False, lighting=aug,
             occlusion=False, columns=0, numbers=True, lines="boxes", relative_height=round(f, 2))
    return out, v


def draw_from_quantiles(q, rng, widen=1.5, log=True):
    """Draw from a distribution given by its quantiles {5, 25, 50, 75, 95} (piecewise linear cumulative distribution
    function, tails extended to 0 and 100), widened around the median by a factor `widen` (in log space if
    log=True): same shape, wider ranges."""
    ps = np.array([0, 5, 25, 50, 75, 95, 100], float)
    v = np.array([q["q05"], q["q05"], q["q25"], q["q50"], q["q75"], q["q95"], q["q95"]], float)
    v[0] = v[1] - (v[2] - v[1]) * 0.5
    v[-1] = v[-2] + (v[-2] - v[-3]) * 0.5
    if log:
        v = np.log(np.maximum(v, 1e-6))
    x = np.interp(rng.uniform(0, 100), ps, v)
    x = v[3] + (x - v[3]) * widen
    return float(np.exp(x)) if log else float(x)


REAL_WORD_HEIGHT_MIN = 0.019    # minimum median word height in the real photos (short side)
CARD_WORD_HEIGHT_MIN = 0.022   # median word height of a card / short side, below which the photo is zoomed in


def words_height(im, v):
    hs = [np.linalg.norm(np.array(o["quad"][3]) - np.array(o["quad"][0])) for o in v["objects"]
          if o.get("category") == "word" and "k" in o and not o.get("hidden")]
    return float(np.median(hs)) / min(im.size) if hs else 1.0


def crop_around(im, v, target, rng, keep_card=False):
    """Crops the photo so that the median word height relative to the image height approaches `target` (zoom in only:
    the field of view is never enlarged). The frame keeps the aspect ratio of the photo and contains all the text
    with a margin; ground truth mapped to the frame."""
    w, h = im.size
    hs = [np.linalg.norm(np.array(o["quad"][3]) - np.array(o["quad"][0])) for o in v["objects"]
          if o.get("category") == "word" and "k" in o and not o.get("hidden")]
    if not hs:
        return im, v
    r = float(np.median(hs)) / min(w, h)
    if r >= target:
        return im, v
    f = r / target                       # frame side / photo side
    pts = [p for o in v["objects"] if "k" in o for p in o["quad"]]
    if keep_card:   # whole card inside the frame (a real card is not cropped around its words)
        pts += [p for c in v.get("cards", []) for p in c["corners"]]
    pts = np.array(pts, float)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    mg = rng.uniform(0.03, 0.12)
    bw, bh = (x1 - x0) * (1 + 2 * mg), (y1 - y0) * (1 + 2 * mg)
    f = max(f, bw / w, bh / h, 0.5)   # frame of at least half the photo (>= 512 px): no blurry upscaling
    if f >= 0.97:
        return im, v
    cw, ch = f * w, f * h
    def draw_position(lo, hi):
        return rng.uniform(lo, hi) if hi > lo else 0.5 * (lo + hi)

    cx = draw_position(max(0, x1 + mg * (x1 - x0) - cw), min(w - cw, x0 - mg * (x1 - x0)))
    cy = draw_position(max(0, y1 + mg * (y1 - y0) - ch), min(h - ch, y0 - mg * (y1 - y0)))
    cx, cy = float(np.clip(cx, 0, w - cw)), float(np.clip(cy, 0, h - ch))
    out = im.crop((int(cx), int(cy), int(cx + cw), int(cy + ch)))
    dx, dy = int(cx), int(cy)
    v = dict(v, objects=[dict(o, quad=[(px - dx, py - dy) for px, py in o["quad"]]) for o in v["objects"]],
             cards=[dict(c, corners=[(px - dx, py - dy) for px, py in c["corners"]]) for c in v.get("cards", [])],
             crop=round(f, 3))
    return out, v


def to_targets(im, v):
    """Like place_writing.to_targets, without det_engine (which requires the seedsigner package): grayscale photo fitted
    into the network input (288 x 384, median-gray padding, as det_engine.reduce_photo), targets 192 x 144 x 12."""
    W, H = D.NET_SIZE
    g = im.convert("L")
    s = min(W / g.width, H / g.height)
    w, h = max(1, round(g.width * s)), max(1, round(g.height * s))
    small = g.resize((w, h), Image.BOX)
    canvas = Image.new("L", (W, H), int(np.median(np.asarray(small))))
    ox, oy = (W - w) // 2, (H - h) // 2
    canvas.paste(small, (ox, oy))
    v2 = dict(v, objects=[dict(o, quad=[(px * s + ox, py * s + oy) for px, py in o["quad"]]) for o in v["objects"]],
              cards=[dict(c, corners=[(px * s + ox, py * s + oy) for px, py in c["corners"]]) for c in v["cards"]],
              texts=[dict(o, quad=[(px * s + ox, py * s + oy) for px, py in o["quad"]]) for o in v.get("texts", [])],
              fragments=[dict(o, quad=[(px * s + ox, py * s + oy) for px, py in o["quad"]])
                        for o in v.get("fragments", [])])
    if U.REASSIGNED_TARGETS:   # reassigned channels: yc targets in addition to the 12 Haller-1 channels
        return np.asarray(canvas), U.page_targets(v2, D.OUT_SIZE[0] / W), U.reassigned_targets(v2, D.OUT_SIZE[0] / W, off_list_unknown=True)
    if V.EXTRAS:   # extra targets (page_extras.Y2_CHANNELS) in addition to the 12 Haller-1 channels
        return np.asarray(canvas), U.page_targets(v2, D.OUT_SIZE[0] / W), \
            V.y2_targets(v2, D.OUT_SIZE[0] / W, D.OUT_SIZE, D.core)
    return np.asarray(canvas), U.page_targets(v2, D.OUT_SIZE[0] / W)


MAX_TILT = 18.0   # maximum tilt of a retained card variant, degrees


def usable(a):
    """Support retained for composition: training card, ruled paper whose lines have been detected, or plain paper.
    Evaluation cards (eval set, C36-C41) are never used here."""
    if a.get("zones") is not None or a.get("card"):
        # variants tilted by more than 18° (earlier versions of cards.py: up to 25°) are excluded
        r = (a.get("geometry") or {}).get("rotation")
        if r is not None and abs(((float(r) + 45) % 90) - 45) > MAX_TILT:
            return False
        return a.get("split", "train") == "train" and str(a.get("card", "")) not in EVAL_CARDS
    t = a.get("strokes") or {}
    if a.get("support") in RULED_TYPES:
        return bool(t.get("regular"))
    return True


def sheet(paths, truth, output, cols=4, cell=520):
    from PIL import ImageDraw
    rows = (len(paths) + cols - 1) // cols
    sh = Image.new("RGB", (cols * cell, rows * cell), "white")
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        im.thumbnail((cell - 6, cell - 24))
        r, c = divmod(i, cols)
        sh.paste(im, (c * cell + 3, r * cell + 3))
        v = truth[os.path.basename(p)]
        aug = "raw" if v["lighting"].get("raw") else ",".join(k for k in v["lighting"])
        npart = sum(1 for o in v["objects"] if o.get("partial"))
        ImageDraw.Draw(sh).text((c * cell + 5, r * cell + cell - 20),
                                f"{v['source'][:-4]} {v['support']} n={v['n']} col={v['columns']} "
                                f"{v['lines']} {aug} partial={npart}", fill="black")
    sh.save(output, quality=85)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["bench", "shard"])
    ap.add_argument("annot")
    ap.add_argument("workdir")
    ap.add_argument("output")
    ap.add_argument("count", type=int)
    ap.add_argument("rng_seed", type=int)
    ap.add_argument("--codes")
    ap.add_argument("--sheet")
    ap.add_argument("--eval", action="store_true",
                    help="evaluation set cards only (end-to-end benchmark, never training)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.rng_seed)
    ex, par = D.G.load_emnist(train=True) if hasattr(D, "G") else P.G.load_emnist(train=True)
    fonts = D.font_lists(False)
    fs = sorted(f for f in glob.glob(os.path.join(a.annot, "*.json")))
    order = os.path.join(a.annot, "order.txt")
    if os.path.exists(order):   # files not listed in order.txt are not read
        rank = {n: i for i, n in enumerate(open(order).read().split())}
        fs = sorted((f for f in fs if os.path.basename(f) in rank), key=lambda f: rank[os.path.basename(f)])
    if a.codes:
        kept = set(a.codes.split(","))
        fs = [f for f in fs if os.path.basename(f)[:-5] in kept]
    if a.eval:
        if a.mode != "bench":
            sys.exit("--eval: bench mode only")
        supports = [s for s in (json.load(open(f)) for f in fs)
                    if s.get("zones") and (s.get("split") == "eval" or str(s.get("card", "")) in EVAL_CARDS)]
    else:
        supports = [s for s in (json.load(open(f)) for f in fs) if usable(s)]

    q_words = json.load(open(REAL_STATISTICS))["word_height"]

    by_type = {}
    for x in supports:
        by_type.setdefault(x.get("support", "other") if x.get("zones") is None else "card", []).append(x)
    types = sorted(by_type, key=type_rank)
    pt = np.array([TYPE_WEIGHTS.get(t, 5) for t in types], float)
    pt /= pt.sum()

    def draw():
        while True:
            J.reopen_page()
            shard = by_type[types[rng.choice(len(types), p=pt)]]
            s = shard[rng.integers(len(shard))]
            if s.get("zones") is not None:   # cards: orientation and scale of the card photos already varied
                r = render_card(s, a.workdir, a.annot, rng, ex, par, fonts)
                if r is not None:
                    # words smaller than in the real data (small card in the image or narrow boxes): photo zoomed in,
                    # word height drawn from the real distribution (real minimum 0.019)
                    im, v = r
                    if words_height(im, v) < CARD_WORD_HEIGHT_MIN:
                        im, v = crop_around(im, v, draw_from_quantiles(q_words, rng), rng, keep_card=True)
                    # illegible words (real data: median height >= 0.019 of the short side, no word below 0.48 of the
                    # median of its page): page dropped (narrow boxes, under a printed logo)
                    q = [o["quad"] for o in v["objects"] if o.get("category") == "word" and "k" in o and not o.get("hidden")]
                    if words_height(im, v) < REAL_WORD_HEIGHT_MIN or min(JR.relative_sizes(q) or [1.0]) < 0.5:
                        continue
                    return im, v
                continue
            r = render(s, a.workdir, a.annot, rng, ex, par, fonts)
            if r is not None:
                im, v = r
                im, v = crop_around(im, v, draw_from_quantiles(q_words, rng), rng)
                return rectify_and_turn(im, v, rng)

    if a.mode == "bench":
        os.makedirs(a.output, exist_ok=True)
        truth, paths_ = {}, []
        jw = J.LogWriter(a.output, log_config(a))
        for i in range(a.count):
            J.open_page("compose", i)
            im, v = draw()
            v = split_texts(v)
            name = f"c{a.rng_seed:05d}_{i:04d}.jpg"
            q = int(rng.integers(80, 95))
            J.record("jpeg_quality", q)
            J.record("image", name)
            jw.write(JR.finish_page(v, im.size))
            im.save(os.path.join(a.output, name), quality=q)
            truth[name] = v
            paths_.append(os.path.join(a.output, name))
        jw.close()
        json.dump(truth, open(os.path.join(a.output, "ground_truth.json"), "w"), ensure_ascii=False,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
        if a.sheet:
            sheet(paths_[:16], truth, a.sheet)
    else:
        X = np.zeros((a.count, 384, 288), np.uint8)
        Y = np.zeros((a.count, 192, 144, 12), np.uint8)
        Y2 = np.zeros((a.count, 192, 144, len(U.YC_CHANNELS) if U.REASSIGNED_TARGETS else len(V.Y2_CHANNELS)), np.uint8) \
            if V.EXTRAS or U.REASSIGNED_TARGETS else None
        meta = []
        jw = J.LogWriter(a.output, log_config(a))
        for i in range(a.count):
            J.open_page("compose", i)
            im, v = draw()
            v = split_texts(v)
            jw.write(JR.finish_page(v, im.size))
            if Y2 is None:
                X[i], Y[i] = to_targets(im, v)
            else:
                X[i], Y[i], Y2[i] = to_targets(im, v)
            meta.append(dict(style=v["style"], defect=v["defect"], format=v["format"], support=v["support"], n=v["n"],
                             source=v["source"], lighting=v["lighting"], columns=v["columns"], lines=v["lines"]))
        jw.close()
        if U.REASSIGNED_TARGETS:   # reassigned channels: y (Haller-1) + yc (pages.YC_CHANNELS)
            np.savez_compressed(a.output, x=X, y=Y, yc=Y2, meta=json.dumps(meta), yc_channels=json.dumps(U.YC_CHANNELS))
        elif Y2 is None:
            np.savez_compressed(a.output, x=X, y=Y, meta=json.dumps(meta))
        else:
            np.savez_compressed(a.output, x=X, y=Y, y2=Y2, meta=json.dumps(meta),
                                y2_channels=json.dumps(V.Y2_CHANNELS), dist_scale=V.DIST_SCALE)


def log_config(a):
    srcs = [os.path.join(HERE, "compose.py"), os.path.join(HERE, "lighting.py"), P.__file__,
            os.path.join(HERE, "handwriting.py"), os.path.join(HERE, "pages.py"), D.G.__file__]
    if V.EXTRAS:
        srcs.append(os.path.join(HERE, "page_extras.py"))
    c = J.shard_config("compose", srcs, D.ENV_VARIABLES + tuple(k for k in os.environ if k.startswith("PAGES_")))
    c.update(rng_seed=a.rng_seed, count=a.count, annot=os.path.abspath(a.annot), codes=a.codes, argv=sys.argv[1:])
    return c


if __name__ == "__main__":
    main()
