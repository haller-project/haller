"""Base generator of handwritten dice-roll sheets (digits 1-6): writers, paper, layouts, camera, truth.

Every sheet depends only on (seed, index), so a set is reproducible and can be regenerated in slices. model.py adds
the scene, the slips and the other changes of the configuration on top of this module; generate.py is the command
line.

Layouts (truth field `layout`):
- card: a printed card with 10 columns of boxes (card.py, my own design), rolls written in the boxes row by row;
- hand_grid: a grid drawn by hand with a pen (fine, wobbly lines), 5, 6 or 10 columns; optional handwritten row
  labels (1, 11, 21... or 1, 2, 3...) and a title;
- squared: squared paper (4-6 mm), one roll per square or every other square, rows of 10, 20 or groups of 5;
- plain_spaced / plain_tight: plain or ruled paper, rolls written in rows, spaced or almost touching (groups of 5 or
  10 sometimes), optional row labels and title;
- columns: rolls written top to bottom in columns (reading order `columns`).

Writers: handwriting fonts, EMNIST digits or NIST SD19 writers. One writer per sheet.
GEN holds the switches of the layout variants: "v2" (more label styles, tight and overlapping digits) and "v3" (rows
rich in 1 or in 5 and 6, thin and bold pens, labels touching the grid), both on in the realism model.
"""
import hashlib
import io
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = (1240, 1754)          # A4 at 150 dpi
FRAME = (960, 1280)           # camera still (portrait)
DET = (288, 384)              # detector input
LAYOUTS = ("card", "hand_grid", "squared", "plain_spaced", "plain_tight", "columns")
TITLES = ["DICE ROLLS", "Dice rolls", "dice", "ROLLS", "Dice 1-99", "D6"]
# generator v4 (train only): a printed grid layout with large cells and large digits, tall single-stroke 1s
LAYOUTS_V4 = LAYOUTS + ("printed_grid",)
PROBS_V4 = [0.08, 0.2, 0.1, 0.08, 0.22, 0.1, 0.22]

GEN = {"v2": False, "v3": False, "v4": False, "fill": False, "tight_gap": None, "layout": None,
       "commas": 0.0, "dotgrid": 0.0, "true_count": False, "layout_p": None, "kind_p": None, "rare": None, "legacy_rolls": False, "incomplete": 0.0, "row_cap": None, "irregular": None}   # set by sheet() from res; tight_gap: (lo, hi)
# of the plain_tight gap as a share of the digit height, set by model.py (None keeps the generator's own range)
_font_cache = {}
_glyph_cache = {}


# ---------------------------------------------------------------- glyphs and writers

def font_glyph(path, ch):
    """Ink mask (float 0-1) of character `ch` in font `path`, cropped to its ink (cached)."""
    key = (path, ch)
    if key in _glyph_cache:
        return _glyph_cache[key]
    if path not in _font_cache:
        _font_cache[path] = ImageFont.truetype(path, 120)
    im = Image.new("L", (360, 300), 0)
    ImageDraw.Draw(im).text((90, 60), ch, fill=255, font=_font_cache[path])
    a = np.asarray(im, np.float32) / 255
    ys, xs = np.nonzero(a > 0.1)
    g = None if len(ys) == 0 else a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    _glyph_cache[key] = g
    return g


def emnist_glyph(x, y, digit, rng, last=None):
    """Ink mask of a random EMNIST digit (byclass labels 0-9)."""
    idx = np.flatnonzero(y == digit)
    k = int(rng.choice(idx))
    if last is not None:
        last[0] = k   # truth: source image of the roll (Writer.source)
    g = x[k].astype(np.float32) / 255
    g = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((112, 112), Image.BICUBIC), np.float32) / 255
    g = np.clip((g - 0.25) / 0.5, 0, 1)
    ys, xs = np.nonzero(g > 0.1)
    return g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def nist_glyph(nist, writer, digit, rng):
    """Ink mask of a NIST SD19 digit of one writer (any writer of the allowed set when this one lacks it)."""
    idx = nist["by_writer"].get((writer, str(digit)))
    if idx is None or len(idx) == 0:
        idx = nist["by_char"][str(digit)]
    nist["last_scan"] = int(idx[int(rng.integers(len(idx)))])   # truth: source scan of the roll (Writer.scan)
    return nist_mask(nist, nist["last_scan"])


def nist_mask(nist, k):
    """Ink mask of NIST SD19 sample k, scaled so its longer side is about 112 pixels, cropped to its ink."""
    g = nist["glyphs"][k, :nist["heights"][k], :nist["widths"][k]].astype(np.float32) / 255
    s = 112 / max(g.shape)
    g = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize(
        (max(2, int(g.shape[1] * s)), max(2, int(g.shape[0] * s))), Image.BICUBIC), np.float32) / 255
    g = np.clip((g - 0.2) / 0.5, 0, 1)
    ys, xs = np.nonzero(g > 0.1)
    return g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def style(mask, height, slant, angle, stroke):
    """The glyph brought to `height` pixels, sheared, rotated, its stroke widened (stroke > 0) or thinned (< 0)."""
    im = Image.fromarray((mask * 255).astype(np.uint8))
    h0, w0 = mask.shape
    pad = int(0.6 * h0) + 2
    big = Image.new("L", (w0 + 2 * pad, h0 + 2 * pad), 0)
    big.paste(im, (pad, pad))
    big = big.transform(big.size, Image.AFFINE, (1, slant, -slant * big.height / 2, 0, 1, 0), Image.BICUBIC)
    big = big.rotate(angle, Image.BICUBIC)
    a = np.asarray(big, np.float32) / 255
    ys, xs = np.nonzero(a > 0.1)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = height / a.shape[0]
    out = Image.fromarray((a * 255).astype(np.uint8)).resize((max(2, int(a.shape[1] * s)), max(2, int(height))),
                                                              Image.LANCZOS)
    if stroke == 3:   # very bold pen: loops filled, unless the digit turns into a solid block (then as stroke 2)
        fat = out.filter(ImageFilter.MaxFilter(7))
        out = fat if (np.asarray(fat) > 127).mean() < 0.78 else out.filter(ImageFilter.MaxFilter(5))
    elif stroke > 0:
        out = out.filter(ImageFilter.MaxFilter(3 if stroke == 1 else 5))
    elif stroke < 0:
        out = out.filter(ImageFilter.MinFilter(3))
    out = out.filter(ImageFilter.GaussianBlur(0.5))
    return np.asarray(out, np.float32) / 255


def put(canvas, ink, x, y, darkness, color):
    """Multiplies the ink into the RGB canvas (float 0-1) with its top-left corner at (x, y)."""
    h, w = ink.shape
    H, W = canvas.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    a = ink[y0 - y:y1 - y, x0 - x:x1 - x, None] * darkness
    region = canvas[y0:y1, x0:x1]
    canvas[y0:y1, x0:x1] = region * (1 - a) + region * np.array(color)[None, None] * a


class Writer:
    """One hand: a font or EMNIST digits, with its own size factor, slant, stroke, darkness and pen color."""

    def __init__(self, rng, fonts, emnist, nist=None):
        self.emnist = emnist
        self.nist, self.nist_writer = nist, None
        self.scan = None   # NIST scan (index in glyphs.npy) of the last digit drawn, None for another source
        self.emnist_last = [None]   # the same for EMNIST: index in the emnist file
        if nist is not None and rng.random() < 0.3:   # generator v2 (training): NIST SD19 writers
            self.kind, self.font = "nist", None
            self.nist_writer = int(nist["writers"][int(rng.integers(len(nist["writers"])))])
        elif rng.random() < 0.3:
            self.kind, self.font = "emnist", None
        else:
            self.kind = "font"
            for _ in range(50):
                f = fonts[int(rng.integers(len(fonts)))]
                try:
                    ok = all(font_glyph(f, d) is not None and font_glyph(f, d).shape[0] > 30 for d in "0123456789")
                except OSError:
                    ok = False
                if ok:
                    break
            self.font = f
        self.slant = float(rng.uniform(-0.12, 0.3))
        self.stroke = int(rng.choice([0, 0, 1, 1, 2]) if not GEN["v3"] else rng.choice([-1, -1, 0, 0, 1, 1, 2, 2]))
        if GEN["fill"] and rng.random() < 0.3:   # very bold pens that fill the small loops (6, 9, 0, 8)
            self.stroke = 3
        self.darkness = float(rng.uniform(0.7, 0.97))
        self.color = [[0.05, 0.05, 0.08], [0.1, 0.15, 0.55], [0.15, 0.15, 0.15], [0.35, 0.35, 0.38]][
            int(rng.choice(4, p=[0.45, 0.35, 0.12, 0.08]))]   # black, blue, dark grey, pencil
        self.size = float(rng.uniform(0.9, 1.1))
        # v4: some writers draw "1" as one tall stroke, taller than their other digits and set lower
        self.tall_one = bool(GEN["v4"] and rng.random() < 0.35)
        self.one_h = float(rng.uniform(1.1, 1.5)) if self.tall_one else 1.0
        self.one_flag = float(rng.uniform(0.0, 0.25)) if self.tall_one and rng.random() < 0.3 else 0.0

    def one_stroke(self, height, rng):
        """Ink mask of a "1" written as one stroke (v4): a slightly bent line, optionally with a short flag at the
        top, self.one_h times the digit height."""
        h = height * self.size * self.one_h * rng.uniform(0.92, 1.08)
        th = max(1.5, h * rng.uniform(0.045, 0.085) * (1.4 if self.stroke >= 2 else 1.0))
        lean = (self.slant * 0.6 + rng.normal(0, 0.05)) * h
        bend = rng.normal(0, 0.025) * h
        f = 3
        W = int((abs(lean) + abs(bend) + self.one_flag * h + 4 * th) * f) + 4
        H = int((h + 4 * th) * f) + 4
        im = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(im)
        x_bot = (2 * th + self.one_flag * h + max(0.0, -lean)) * f
        pts = []
        for t in np.linspace(0, 1, 12):
            x = x_bot + (lean * t + bend * np.sin(np.pi * t)) * f
            y = (2 * th + h * (1 - t)) * f
            pts.append((x, y))
        d.line(pts, fill=255, width=max(1, int(round(th * f))), joint="curve")
        if self.one_flag:
            x0, y0 = pts[-1]
            d.line([(x0, y0), (x0 - self.one_flag * h * f, y0 + self.one_flag * h * 0.8 * f)], fill=255,
                   width=max(1, int(round(th * f * 0.9))))
        im = im.resize((max(2, W // f), max(2, H // f)), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.5))
        a = np.asarray(im, np.float32) / 255
        ys, xs = np.nonzero(a > 0.1)
        return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(ys) else None

    def source(self):
        """Truth fields of the last digit drawn: scan (NIST), and emnist for an EMNIST digit."""
        k = self.emnist_last[0]
        return dict(scan=self.scan) if k is None else dict(scan=self.scan, emnist=k)

    def ink(self, ch, height, rng):
        if ch == " ":
            return None
        self.scan, self.emnist_last[0] = None, None
        if self.kind == "font":
            g = font_glyph(self.font, ch)
        elif self.kind == "nist" and ch.isdigit():
            g = nist_glyph(self.nist, self.nist_writer, int(ch), rng)
            self.scan = self.nist["last_scan"]
        elif ch.isdigit():
            g = emnist_glyph(self.emnist[0], self.emnist[1], int(ch), rng, self.emnist_last)
        else:   # EMNIST writers: letters from EMNIST byclass (10-35 capitals, 36-61 lowercase)
            k = (ord(ch.upper()) - 65 + 10) if ch.isupper() else (ord(ch) - 97 + 36) if ch.isalpha() else None
            if k is None:
                return None
            g = emnist_glyph(self.emnist[0], self.emnist[1], k, rng)
        if g is None:
            return None
        h = height * self.size * rng.uniform(0.9, 1.1)
        if ch in "acegmnorsuvwxz":   # x-height letters
            h *= 0.7
        return style(g, h, self.slant + rng.normal(0, 0.05), rng.normal(0, 3.5), self.stroke)

    def write(self, canvas, ch, cx, cy, height, rng, boxes=None, fit=None):
        """Writes one character centred on (cx, cy); returns its ink box (x0, y0, x1, y1) or None."""
        if ch == "1" and self.tall_one:   # v4: one tall stroke, set lower than the other digits
            g = self.one_stroke(height, rng)
            self.scan, self.emnist_last[0] = None, None
            cy += 0.5 * (self.one_h - 1.0) * height * rng.uniform(0.3, 1.0)
            fit = None if fit is None else fit * self.one_h
        else:
            g = self.ink(ch, height, rng)
        if g is None:
            return None
        if fit is not None and (g.shape[1] > fit or g.shape[0] > fit):   # keep inside a box of side `fit`
            f = min(fit / g.shape[1], fit / g.shape[0])
            g = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize(
                (max(2, int(g.shape[1] * f)), max(2, int(g.shape[0] * f))), Image.LANCZOS), np.float32) / 255
        gh, gw = g.shape
        x, y = int(round(cx - gw / 2)), int(round(cy - gh / 2))
        put(canvas, g, x, y, self.darkness * rng.uniform(0.85, 1.0), self.color)
        return [x, y, x + gw, y + gh]

    def text(self, canvas, s, x, cy, height, rng, spacing=0.15):
        """A word or number written left to right from x, centred on cy; returns its box and the right end."""
        box = None
        for ch in s:
            if ch == " ":
                x += height * 0.5
                continue
            if ch in "-.:":
                g = np.zeros((max(2, int(height * (0.12 if ch == "-" else 0.16))),
                              max(2, int(height * (0.45 if ch == "-" else 0.16)))), np.float32) + 1
                g = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6)),
                               np.float32) / 255
                if ch == ":":
                    g = np.concatenate([g, np.zeros((int(height * 0.3), g.shape[1]), np.float32), g])
                gh, gw = g.shape
                yy = int(round(cy - gh / 2 + (height * 0.3 if ch == "." else 0)))
                put(canvas, g, int(x) + 2, yy, self.darkness, self.color)
                x += gw + height * spacing * 2
                continue
            if ch == ")" and self.kind != "font" and not GEN["legacy_rolls"]:   # no such glyph in the NIST and EMNIST writers: an arc
                gh, gw = max(6, int(1.15 * height)), max(3, int(0.3 * height))
                arc = Image.new("L", (3 * gw, 3 * gh), 0)
                ImageDraw.Draw(arc).arc([-3 * gw, 0, 3 * gw - 4, 3 * gh - 1], -62, 62, fill=255, width=max(3, int(0.24 * height)))
                g = np.asarray(arc.resize((gw, gh), Image.LANCZOS), np.float32) / 255
            else:
                g = self.ink(ch, height, rng)
            if g is None:
                x += height * 0.4
                continue
            gh, gw = g.shape
            yy = int(round(cy - gh / 2 + (height * 0.15 if ch in "acegmnorsuvwxz" else 0) + rng.normal(0, 0.8)))
            put(canvas, g, int(x), yy, self.darkness, self.color)
            b = [int(x), yy, int(x) + gw, yy + gh]
            box = b if box is None else [min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3])]
            x += gw + height * spacing * rng.uniform(0.6, 1.4)
        return box, x


# ---------------------------------------------------------------- paper and lines

def paper(rng, size=PAPER):
    W, H = size
    tone = np.array([1.0, rng.uniform(0.97, 1.0), rng.uniform(0.9, 0.99)]) * rng.uniform(0.93, 1.0)
    a = np.ones((H, W, 3), np.float32) * tone
    noise = np.asarray(Image.fromarray((rng.normal(128, 30, (H // 8, W // 8))).clip(0, 255).astype(np.uint8))
                       .resize((W, H), Image.BICUBIC), np.float32) / 255 - 0.5
    return a * (1 + 0.025 * noise[..., None])


def ruled(canvas, rng, step, color, width, x0=0, margin=None):
    H, W = canvas.shape[:2]
    im = Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    c = tuple(int(v * 255) for v in color)
    y = rng.uniform(0.06, 0.1) * H
    while y < H:
        d.line([(x0, y), (W, y)], fill=c, width=width)
        y += step
    if margin:
        d.line([(margin, 0), (margin, H)], fill=(220, 120, 120), width=2)
    canvas[:] = np.asarray(im, np.float32) / 255


def squared_paper(canvas, rng, step, color, width):
    H, W = canvas.shape[:2]
    im = Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    c = tuple(int(v * 255) for v in color)
    ox, oy = rng.uniform(0, step), rng.uniform(0, step)
    x = ox
    while x < W:
        d.line([(x, 0), (x, H)], fill=c, width=width)
        x += step
    y = oy
    while y < H:
        d.line([(0, y), (W, y)], fill=c, width=width)
        y += step
    canvas[:] = np.asarray(im, np.float32) / 255
    return ox, oy


def dot_paper(canvas, rng, step, color):
    """Dot-grid paper (notebook): a small dot at every grid crossing; returns the offset of the grid."""
    H, W = canvas.shape[:2]
    im = Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    c = tuple(int(v * 255) for v in color)
    ox, oy = rng.uniform(0, step), rng.uniform(0, step)
    r = rng.uniform(0.9, 1.6)
    y = oy
    while y < H:
        x = ox
        while x < W:
            d.ellipse([x - r, y - r, x + r, y + r], fill=c)
            x += step
        y += step
    canvas[:] = np.asarray(im, np.float32) / 255
    return ox, oy


def pen_line(canvas, p0, p1, rng, width, color, darkness):
    """A line drawn by hand: slight bow and tremor, uneven pressure. Drawn and blurred inside the bounding box of the
    line plus a margin that covers the pen width and the blur kernel: the same pixels as drawing on a page-sized
    mask (pen_line_reference), without blurring the whole page."""
    n = max(8, int(np.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 12))
    t = np.linspace(0, 1, n)
    L = np.hypot(p1[0] - p0[0], p1[1] - p0[1])
    nx, ny = -(p1[1] - p0[1]) / L, (p1[0] - p0[0]) / L
    bow = rng.normal(0, 0.006) * L * np.sin(np.pi * t) + np.cumsum(rng.normal(0, 0.35, n))
    xs = p0[0] + (p1[0] - p0[0]) * t + nx * bow
    ys = p0[1] + (p1[1] - p0[1]) * t + ny * bow
    fills = [int(255 * rng.uniform(0.75, 1.0)) for _ in range(n - 1)]
    H, W = canvas.shape[:2]
    mg = int(width) + 8   # half the pen width and the support of GaussianBlur(0.6) (3 box passes, 1 pixel each)
    bx0, by0 = max(0, int(np.floor(xs.min())) - mg), max(0, int(np.floor(ys.min())) - mg)
    bx1, by1 = min(W, int(np.ceil(xs.max())) + mg + 1), min(H, int(np.ceil(ys.max())) + mg + 1)
    if bx1 <= bx0 or by1 <= by0:
        return
    m = Image.new("L", (bx1 - bx0, by1 - by0), 0)
    d = ImageDraw.Draw(m)
    for i in range(n - 1):
        d.line([(xs[i] - bx0, ys[i] - by0), (xs[i + 1] - bx0, ys[i + 1] - by0)], fill=fills[i], width=width)
    a = np.asarray(m.filter(ImageFilter.GaussianBlur(0.6)), np.float32) / 255
    ys_, xs_ = np.nonzero(a > 0)
    if len(ys_) == 0:
        return
    y0, y1, x0, x1 = ys_.min(), ys_.max() + 1, xs_.min(), xs_.max() + 1
    put(canvas, a[y0:y1, x0:x1], int(x0 + bx0), int(y0 + by0), darkness, color)


# ---------------------------------------------------------------- layouts

def roll_cells(n, cols):
    return [divmod(i, cols) for i in range(n)]


def layout_card(rng, w, rolls, emnist, words_list, out):
    """The card layout, drawn by card.py (a printed card of my own design)."""
    import card
    return card.layout_card(rng, w, rolls, emnist, words_list, out)


def layout_hand_grid(rng, w, rolls, emnist, out):
    canvas = paper(rng)
    H, W = canvas.shape[:2]
    if rng.random() < 0.3:
        ruled(canvas, rng, rng.uniform(40, 55), (0.72, 0.8, 0.92), 1)
    cols = int(rng.choice([5, 6, 10], p=[0.2, 0.2, 0.6]))
    if len(rolls) == 99 and cols == 6:
        cols = 10
    rows = (len(rolls) + cols - 1) // cols
    cell = rng.uniform(55, 90) if cols == 10 else rng.uniform(70, 110)
    cell = min(cell, (H * 0.8) / rows, (W * 0.75) / cols)
    gx0 = rng.uniform(0.12, 0.2) * W
    gy0 = rng.uniform(0.1, 0.16) * H
    ink_line = [0.1, 0.1, 0.12] if rng.random() < 0.6 else w.color
    lw = int(rng.choice([1, 2, 2, 3]))
    dk = rng.uniform(0.6, 0.95)
    for c in range(cols + 1):
        pen_line(canvas, (gx0 + c * cell, gy0 - 2), (gx0 + c * cell, gy0 + rows * cell + 2), rng, lw, ink_line, dk)
    for r in range(rows + 1):
        pen_line(canvas, (gx0 - 2, gy0 + r * cell), (gx0 + cols * cell + 2, gy0 + r * cell), rng, lw, ink_line, dk)
    hf = rng.uniform(0.4, 0.68) if not GEN["v2"] else rng.uniform(0.4, 0.9)
    if GEN["v4"]:   # large digits that fill their cell, written low in it
        hf, dy = rng.uniform(0.45, 0.95), rng.uniform(0.0, 0.1)
    else:
        dy = 0.02
    for i, (r, c) in enumerate(roll_cells(len(rolls), cols)):
        cx = gx0 + (c + 0.5) * cell + rng.normal(0, 0.06) * cell
        cy = gy0 + (r + 0.5) * cell + rng.normal(dy, 0.06) * cell
        b = w.write(canvas, str(rolls[i]), cx, cy, cell * hf, rng, fit=0.85 * cell)
        out["rolls"].append(dict(v=rolls[i], box=b, **w.source()))
    out["empty_boxes"] = rows * cols - len(rolls)
    if GEN["v3"]:   # labels in the same hand right next to the grid, touching or crossing its left line
        off, lh = cell * rng.uniform(-0.08, 0.2), cell * hf * rng.uniform(0.8, 1.05)
        labels(canvas, rng, w, rows, cols, lambda r: (gx0 - off, gy0 + (r + 0.5) * cell), lh, out)
    else:
        labels(canvas, rng, w, rows, cols, lambda r: (gx0 - cell * 0.2, gy0 + (r + 0.5) * cell), cell * hf * 0.85, out)
    title(canvas, rng, w, gx0, gy0 - cell * 0.9, cell * 0.55, out)
    return canvas


def printed_text(canvas, s, x, y, height, rng, color=(0.15, 0.15, 0.17), anchor="ls"):
    """Printed text (Pillow's built-in font) of cap height about `height` pixels; returns its box."""
    font = ImageFont.load_default(size=max(8, int(round(height * 1.4))))
    im = Image.new("L", (canvas.shape[1], canvas.shape[0]), 0)
    d = ImageDraw.Draw(im)
    d.text((x, y), s, fill=255, font=font, anchor=anchor)
    a = np.asarray(im, np.float32) / 255
    ys, xs = np.nonzero(a > 0.1)
    if len(ys) == 0:
        return None
    b = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    put(canvas, a[b[1]:b[3], b[0]:b[2]], b[0], b[1], rng.uniform(0.75, 0.95), color)
    return b


def check_mark(canvas, rng, w, cx, cy, size):
    """A hand-drawn check mark (two strokes) centred on (cx, cy); returns its box."""
    p0 = (cx - 0.45 * size, cy)
    p1 = (cx - 0.1 * size + rng.normal(0, 0.05) * size, cy + 0.4 * size)
    p2 = (cx + 0.5 * size, cy - 0.6 * size + rng.normal(0, 0.08) * size)
    lw = int(max(1, round(size * 0.08)))
    pen_line(canvas, p0, p1, rng, lw, w.color, w.darkness)
    pen_line(canvas, p1, p2, rng, lw, w.color, w.darkness)
    return [int(p0[0]), int(p2[1]), int(p2[0]) + 1, int(p1[1]) + 1]


def layout_printed_grid(rng, w, rolls, emnist, out):
    """v4: a printed grid (straight lines) of 10 x 10, 10 x 5 or 5 x 10 cells, large cells with large handwritten
    digits, often written low in the cell and touching its lines; printed title, printed row labels outside the
    grid, optional printed column numbers, a column of hand-drawn check marks at the right and a thick bar after
    the last roll."""
    canvas = paper(rng)
    H, W = canvas.shape[:2]
    cols = 10 if len(rolls) > 50 else int(rng.choice([10, 5]))
    rows = (len(rolls) + cols - 1) // cols
    if len(rolls) > 50 and rng.random() < 0.6:
        rows = 10   # 99 rolls in a 10 x 10 grid: one cell left
    cell = min(rng.uniform(80, 150), (H * 0.82) / (rows + 1.5), (W * 0.78) / (cols + 1.2))
    gx0 = (W - cols * cell) / 2 + rng.uniform(-0.05, 0.05) * W
    gy0 = rng.uniform(0.08, 0.15) * H
    lw = int(rng.choice([1, 2, 2, 3, 4]))
    shade = rng.uniform(0.05, 0.45)
    lc = (shade, shade, shade + 0.02)
    im = Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    c = tuple(int(v * 255) for v in lc)
    for k in range(cols + 1):
        x = gx0 + k * cell
        d.line([(x, gy0), (x, gy0 + rows * cell)], fill=c, width=lw)
    for k in range(rows + 1):
        y = gy0 + k * cell
        d.line([(gx0, y), (gx0 + cols * cell, y)], fill=c, width=lw)
    canvas[:] = np.asarray(im, np.float32) / 255
    hf = rng.uniform(0.5, 0.95)
    dy = rng.uniform(-0.02, 0.12)
    for i, (r, cc) in enumerate(roll_cells(len(rolls), cols)):
        cx = gx0 + (cc + 0.5) * cell + rng.normal(0, 0.07) * cell
        cy = gy0 + (r + 0.5) * cell + rng.normal(dy, 0.07) * cell
        b = w.write(canvas, str(rolls[i]), cx, cy, cell * hf, rng, fit=1.05 * cell)
        out["rolls"].append(dict(v=rolls[i], box=b, **w.source()))
    out["empty_boxes"] = rows * cols - len(rolls)
    out["grid_cells"] = [rows, cols]
    if rng.random() < 0.75:   # printed row labels outside the grid: 1, 11, 21... or 1, 2, 3...
        idx = rng.random() < 0.7
        lh = cell * rng.uniform(0.3, 0.5)
        for r in range(rows):
            s = str(r * cols + 1) if idx else str(r + 1)
            b = printed_text(canvas, s, gx0 - cell * rng.uniform(0.15, 0.3), gy0 + (r + 0.5) * cell + lh / 2, lh,
                             rng, anchor="rs")
            if b:
                out["labels"].append(b)
    if rng.random() < 0.3:   # printed column numbers above the grid
        for k in range(cols):
            b = printed_text(canvas, str(k + 1), gx0 + (k + 0.5) * cell, gy0 - cell * 0.15, cell * 0.25, rng,
                             anchor="ms")
            if b:
                out["text"].append(b)
    if rng.random() < 0.7:
        b = printed_text(canvas, str(rng.choice(["DICE ROLLS", "Dice Rolls", "ROLLS", "DICE"])), gx0 + cols * cell / 2,
                         gy0 - cell * rng.uniform(0.5, 0.9), cell * rng.uniform(0.3, 0.5), rng, anchor="ms")
        if b:
            out["text"].append(b)
    if rng.random() < 0.4:   # check marks in the margin, one per row
        for r in range(rows):
            b = check_mark(canvas, rng, w, gx0 + cols * cell + cell * rng.uniform(0.3, 0.6),
                           gy0 + (r + 0.5) * cell + rng.normal(0, 0.1) * cell, cell * rng.uniform(0.25, 0.45))
            out["text"].append(b)
    if out["empty_boxes"] and rng.random() < 0.5:   # a thick bar after the last roll
        r, cc = divmod(len(rolls), cols)
        x = gx0 + cc * cell + rng.uniform(0.1, 0.3) * cell
        pen_line(canvas, (x, gy0 + r * cell + 0.1 * cell), (x + rng.normal(0, 0.03) * cell, gy0 + (r + 0.9) * cell),
                 rng, int(max(3, cell * 0.07)), w.color, w.darkness)
        out["text"].append([int(x - cell * 0.05), int(gy0 + r * cell), int(x + cell * 0.05), int(gy0 + (r + 1) * cell)])
    return canvas


def labels(canvas, rng, w, rows, per_row, pos, height, out, p=0.6):
    """Optional row labels at the left of each row: first roll index (1, 11, 21...) or row number."""
    if GEN["v2"]:
        p = min(0.8, p + 0.2)
    if rng.random() > p:
        return
    if not GEN["v2"]:
        style_ = rng.choice(["index", "row", "row_dot", "row_colon"])
    else:
        style_ = rng.choice(["index", "row", "row_dot", "row_colon", "row_paren", "range", "letter", "hash", "r",
                             "index_colon", "index_dash"])
    for r in range(rows):
        if style_ in ("index", "row", "row_dot", "row_colon"):
            s = str(r * per_row + 1) if style_ == "index" else str(r + 1) + \
                {"row_dot": ".", "row_colon": ":"}.get(style_, "")
        else:
            s = {"row_paren": f"{r + 1})", "range": f"{r * per_row + 1}-{(r + 1) * per_row}",
                 "letter": chr(65 + r % 26), "hash": f"#{r + 1}", "r": f"R{r + 1}",
                 "index_colon": f"{r * per_row + 1}:", "index_dash": f"{r * per_row + 1}-"}[style_]
        x, y = pos(r)
        ww = len(s) * height * 0.7
        b, _ = w.text(canvas, s, x - ww, y, height, rng, spacing=0.1)
        if b:
            out["labels"].append(b)


def title(canvas, rng, w, x, y, height, out, p=0.5):
    if rng.random() > p:
        return
    t = TITLES[int(rng.integers(len(TITLES)))]
    if GEN["true_count"]:   # a count in the title is the sheet's own number of rolls (model.py: on unless legacy_defects)
        t = t.replace("1-99", f"1-{out['n']}")
    b, _ = w.text(canvas, t, x, y, height, rng)
    if b:
        out["text"].append(b)


def layout_squared(rng, w, rolls, emnist, out):
    canvas = paper(rng)
    H, W = canvas.shape[:2]
    step = rng.uniform(24, 36)   # 4-6 mm at 150 dpi
    col = [(0.55, 0.7, 0.88), (0.7, 0.7, 0.72), (0.6, 0.8, 0.7)][int(rng.integers(3))]
    if GEN["dotgrid"] and rng.random() < GEN["dotgrid"]:   # model key dotgrid: dot-grid paper instead of squares
        ox, oy = dot_paper(canvas, rng, step, tuple(0.55 * v for v in col))
    else:
        ox, oy = squared_paper(canvas, rng, step, col, 1)
    every = int(rng.choice([1, 2], p=[0.6, 0.4]))
    per_row = int(rng.choice([10, 20] if every == 1 else [10]))
    group = 5 if rng.random() < 0.3 else 0
    sx = ox + step * int(rng.integers(3, 6))
    sy = oy + step * int(rng.integers(3, 6))
    row_gap = int(rng.choice([1, 2])) + (every - 1)
    hf = rng.uniform(0.6, 0.95) if not GEN["v2"] else rng.uniform(0.6, 1.15 if every == 1 else 1.6)
    for i, r in enumerate(rolls):
        row, c = divmod(i, per_row)
        k = c * every + (c // group if group else 0)
        cx = sx + (k + 0.5) * step + rng.normal(0, 0.06) * step
        cy = sy + (row * (row_gap + 1) + 0.5) * step + rng.normal(0, 0.06) * step
        b = w.write(canvas, str(r), cx, cy, step * hf, rng)
        out["rolls"].append(dict(v=r, box=b, **w.source()))
    rows = (len(rolls) + per_row - 1) // per_row
    lo = 0.8 if not GEN["v3"] else rng.uniform(0.1, 0.8)   # v3: labels close to the first roll
    labels(canvas, rng, w, rows, per_row,
           lambda r: (sx - lo * step, sy + (r * (row_gap + 1) + 0.5) * step), step * hf * 0.9, out, p=0.4)
    title(canvas, rng, w, sx, sy - 1.8 * step, step * 0.8, out, p=0.4)
    out["empty_boxes"] = 0
    return canvas


def layout_plain(rng, w, rolls, emnist, out, tight):
    canvas = paper(rng)
    H, W = canvas.shape[:2]
    lined = rng.random() < 0.5
    h = rng.uniform(26, 46)
    line_step = h * rng.uniform(1.5, 2.4)
    if lined:
        line_step = rng.uniform(42, 60)
        h = min(h, line_step * 0.62)
        ruled(canvas, rng, line_step, (0.62, 0.72, 0.9), 1, margin=rng.uniform(140, 200) if rng.random() < 0.5 else None)
    dotted = None
    if not lined and GEN["dotgrid"] and rng.random() < GEN["dotgrid"]:   # model key dotgrid: rows follow the dots
        dstep = rng.uniform(26, 38)
        dotted = (dstep,) + tuple(dot_paper(canvas, rng, dstep, (0.5, 0.5, 0.55)))
        line_step = dstep * int(rng.choice([1, 2]))
        h = min(h, line_step * 0.62)
    use_commas = bool(GEN["commas"]) and not tight and rng.random() < GEN["commas"]   # model key commas
    per_row = int(rng.choice([10, 20, 25] if not tight else [10, 20, 33]))
    group = int(rng.choice([0, 5, 10], p=[0.5, 0.3, 0.2])) if per_row > 10 else int(rng.choice([0, 5], p=[0.6, 0.4]))
    if GEN["row_cap"]:   # sheet(): the rows ran past the edge of the paper, shorter rows
        per_row = min(per_row, GEN["row_cap"])
    if tight and GEN["v3"]:   # touching and overlapping digits, more often than v2
        g0 = rng.uniform(-0.22, 0.04)
        if GEN["tight_gap"]:
            g0 = GEN["tight_gap"][0] + (g0 + 0.22) / 0.26 * (GEN["tight_gap"][1] - GEN["tight_gap"][0])
        gap = lambda: h * (g0 + rng.uniform(-0.06, 0.08))
    elif tight and GEN["v2"]:   # touching and slightly overlapping digits
        g0 = rng.uniform(-0.2, 0.05)
        gap = lambda: h * (g0 + rng.uniform(-0.06, 0.08))
    elif tight:
        gap = lambda: h * rng.uniform(-0.05, 0.12)
    else:
        g0 = rng.uniform(0.3, 1.2)
        gap = lambda: h * g0 * rng.uniform(0.7, 1.3)
        if GEN["irregular"]:   # model key irregular: uneven spacing, own draws
            irr = np.random.default_rng([int(h * 1e6), 7806])
            gap = lambda: h * g0 * rng.uniform(0.7, 1.3) * float(np.exp(irr.normal(0, GEN["irregular"]["pitch"])))
    x0 = rng.uniform(0.12, 0.22) * W
    y = rng.uniform(0.1, 0.18) * H
    if lined:
        y = (int(y / line_step) + 0.6) * line_step
    if dotted:   # rows on a row of dots
        y = dotted[2] + round((y - dotted[2]) / dotted[0]) * dotted[0]
    rows = (len(rolls) + per_row - 1) // per_row
    if y + rows * line_step > 0.95 * H:
        line_step = (0.95 * H - y) / rows
        h = min(h, line_step * 0.7)
    title(canvas, rng, w, x0, y - line_step, h * 0.9, out, p=0.4)
    label_x = x0 - h * (rng.uniform(1.0, 1.8) if not GEN["v3"] else rng.uniform(0.15, 1.8))
    for r in range(rows):
        x = x0
        cy = y + r * line_step + rng.normal(0, 1)
        drift = rng.normal(0, 0.01)
        for c in range(per_row):
            i = r * per_row + c
            if i >= len(rolls):
                break
            if group and c and c % group == 0:
                x += h * rng.uniform(0.6, 1.2)
            g = w.ink(str(rolls[i]), h * (float(np.exp(irr.normal(0, GEN["irregular"]["size"]))) if GEN["irregular"] and not tight else 1.0), rng)
            gh, gw = g.shape
            yy = int(round(cy + drift * (x - x0) - gh / 2 + rng.normal(0, 0.06 * h)))
            put(canvas, g, int(x), yy, w.darkness * rng.uniform(0.85, 1.0), w.color)
            out["rolls"].append(dict(v=rolls[i], box=[int(x), yy, int(x) + gw, yy + gh], **w.source()))
            cm = 0.0
            if use_commas and c + 1 < per_row and i + 1 < len(rolls):   # a comma after the roll
                xc, yb = x + gw + 0.12 * h, yy + gh
                pen_line(canvas, (xc, yb - 0.08 * h), (xc - 0.1 * h, yb + 0.22 * h), rng, 1 if h < 34 else 2, w.color,
                         w.darkness)
                cm = 0.3 * h
            x += gw + gap() + cm
            if x > 0.96 * W:
                break
    labels(canvas, rng, w, rows, per_row, lambda r: (label_x, y + r * line_step), h * 0.85, out, p=0.4)
    out["empty_boxes"] = 0
    return canvas


def layout_columns(rng, w, rolls, emnist, out):
    canvas = paper(rng)
    H, W = canvas.shape[:2]
    per_col = int(rng.choice([10, 20]))
    cols = (len(rolls) + per_col - 1) // per_col
    h = rng.uniform(26, 42)
    dy = h * rng.uniform(1.25, 1.7)
    if per_col * dy > 0.8 * H:
        dy = 0.8 * H / per_col
        h = min(h, dy * 0.75)
    dx = min(h * rng.uniform(2.5, 4.0), 0.8 * W / cols)
    x0 = rng.uniform(0.1, 0.18) * W
    y0 = rng.uniform(0.1, 0.16) * H
    title(canvas, rng, w, x0, y0 - 1.5 * dy, h * 0.9, out, p=0.4)
    for i, r in enumerate(rolls):
        c, k = divmod(i, per_col)
        b = w.write(canvas, str(r), x0 + c * dx + rng.normal(0, 0.1 * h), y0 + k * dy + rng.normal(0, 0.06 * h), h, rng)
        out["rolls"].append(dict(v=r, box=b, **w.source()))
    out["order"] = "columns"
    out["empty_boxes"] = 0
    return canvas


# ---------------------------------------------------------------- camera

def homography(src, dst):
    a = []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    h = np.linalg.solve(np.array(a, float), np.array(dst, float).ravel())
    return np.append(h, 1).reshape(3, 3)


def photograph(img, rng, hard=False):
    """The sheet seen by the camera (960 x 1280 portrait): perspective, light gradient and soft shadow, tint, blur,
    noise, JPEG. Returns the photo (PIL), its JPEG bytes, the homography sheet -> photo and the settings."""
    W, H = FRAME
    fill = rng.uniform(0.8, 0.97) if not hard else rng.uniform(0.62, 0.85)
    s = min(W * fill / img.width, H * fill / img.height)
    wp, hp = img.width * s, img.height * s
    persp = rng.uniform(0.0, 0.05) if not hard else rng.uniform(0.03, 0.08)
    cx, cy = W / 2 + rng.uniform(-0.04, 0.04) * W, H / 2 + rng.uniform(-0.03, 0.03) * H
    ang = np.deg2rad(rng.normal(0, 2.0 if not hard else 3.5))
    j = lambda: rng.uniform(-persp, persp) * hp
    corners = [(-wp / 2, -hp / 2), (wp / 2, -hp / 2), (wp / 2, hp / 2), (-wp / 2, hp / 2)]
    dst = [(cx + x * np.cos(ang) - y * np.sin(ang) + j(), cy + x * np.sin(ang) + y * np.cos(ang) + j())
           for x, y in corners]
    src = [(0, 0), (img.width, 0), (img.width, img.height), (0, img.height)]
    hm = homography(src, dst)
    inv = np.linalg.inv(hm)
    coef = (inv / inv[2, 2]).ravel()[:8]
    bg = tuple(int(v) for v in rng.integers(30, 120, 3))
    out = img.transform((W, H), Image.PERSPECTIVE, tuple(coef), Image.BICUBIC, fillcolor=bg)
    a = np.asarray(out, np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    l0, l1 = (rng.uniform(0.65, 0.9), rng.uniform(0.1, 0.35)) if not hard else (rng.uniform(0.45, 0.65),
                                                                              rng.uniform(0.25, 0.45))
    g = l0 + l1 * (xx / W * rng.uniform(0.3, 1) + yy / H * rng.uniform(0, 0.6))
    sx, sy, sr = rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.8) * H, rng.uniform(0.25, 0.5) * W
    g = g * (1 - rng.uniform(0.1, 0.3) * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * sr ** 2)))
    tint = np.array([1.0, rng.uniform(0.95, 1.0), rng.uniform(0.84, 0.97)])
    a = a * g[..., None] * tint
    blur = rng.uniform(0.5, 1.1) if not hard else rng.uniform(1.1, 1.7)
    noise = rng.uniform(2, 4) if not hard else rng.uniform(4, 7)
    quality = int(rng.integers(80, 93)) if not hard else int(rng.integers(65, 80))
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(out, np.float32) + rng.normal(0, noise, (H, W, 1))
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=quality)
    settings = dict(fill=round(float(fill), 3), perspective=round(float(persp), 3), blur=round(float(blur), 2),
                    noise=round(float(noise), 1), quality=quality, hard=hard)
    return Image.open(io.BytesIO(buf.getvalue())), buf.getvalue(), hm, settings


def map_box(hm, b):
    """Axis-aligned box in the photo of a sheet box (its 4 corners through the homography)."""
    pts = np.array([[b[0], b[1], 1], [b[2], b[1], 1], [b[2], b[3], 1], [b[0], b[3], 1]], float) @ hm.T
    pts = pts[:, :2] / pts[:, 2:]
    return [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]


def detector_input(gray):
    """The detector input as the engine builds it (approximation with Pillow): fitted into 288 x 384, aspect kept,
    centred, padded with the median gray. Returns the canvas, the scale and the offsets."""
    pw, ph = gray.size
    s = min(DET[0] / pw, DET[1] / ph)
    w, h = max(1, int(round(pw * s))), max(1, int(round(ph * s)))
    sm = np.asarray(gray.resize((w, h), Image.BILINEAR, reducing_gap=2.0), np.uint8)
    canvas = np.full((DET[1], DET[0]), int(np.median(sm)), np.uint8)
    ox, oy = (DET[0] - w) // 2, (DET[1] - h) // 2
    canvas[oy:oy + h, ox:ox + w] = sm
    return canvas, s, ox, oy


def kernel_map(boxes, s, ox, oy, narrow=False, fine=False):
    """Target of the roll channel at 144 x 192: central 50 % of each roll box (at least one output cell).
    narrow: the cells whose centre lies in the central 30 % of the width and 50 % of the height of the roll box, and
    at least the cell of its centre, so that touching rolls keep separate kernels.
    fine: the narrow rule on a target at the detector input's resolution (288 x 384)."""
    f = 1 if fine else 2
    t = np.zeros((DET[1] // f, DET[0] // f), np.uint8)
    if narrow or fine:
        H, W = t.shape
        for b in boxes:
            x0, y0, x1, y1 = [(v * s + o) / f for v, o in zip(b, (ox, oy, ox, oy))]
            cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 0.15, (y1 - y0) * 0.25
            xa, xb = int(np.ceil(cx - hw - 0.5)), int(np.floor(cx + hw - 0.5))
            ya, yb = int(np.ceil(cy - hh - 0.5)), int(np.floor(cy + hh - 0.5))
            ci, cj = int(np.floor(cy)), int(np.floor(cx))
            xa, xb, ya, yb = min(xa, cj), max(xb, cj), min(ya, ci), max(yb, ci)
            t[max(0, ya):max(0, min(H, yb + 1)), max(0, xa):max(0, min(W, xb + 1))] = 255
        return t
    for b in boxes:
        x0, y0, x1, y1 = [(v * s + o) / 2 for v, o in zip(b, (ox, oy, ox, oy))]
        cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, max(0.5, (x1 - x0) * 0.25), max(0.5, (y1 - y0) * 0.25)
        xa, xb = int(np.floor(cx - hw)), int(np.ceil(cx + hw))
        ya, yb = int(np.floor(cy - hh)), int(np.ceil(cy + hh))
        t[max(0, ya):max(0, yb), max(0, xa):max(0, xb)] = 255
    return t


# ---------------------------------------------------------------- sheets

def mnemonic_from_dice(rolls_text, wordlist):
    """SeedSigner's generate_mnemonic_from_dice: SHA-256 of the roll string; 50 rolls -> 12 words (128 bits),
    99 rolls -> 24 words (256 bits)."""
    entropy = hashlib.sha256(rolls_text.encode()).digest()
    n_words = 24 if len(rolls_text) >= 99 else 12
    nbits = 256 if n_words == 24 else 128
    entropy = entropy[:nbits // 8]
    cs = hashlib.sha256(entropy).digest()
    bits = bin(int.from_bytes(entropy, "big"))[2:].zfill(nbits) + bin(cs[0])[2:].zfill(8)[:nbits // 32]
    return [wordlist[int(bits[i:i + 11], 2)] for i in range(0, len(bits), 11)]


def fingerprint(words):
    from embit import bip32, bip39
    return bip32.HDKey.from_seed(bip39.mnemonic_to_seed(" ".join(words))).my_fingerprint.hex()


def sheet(seed, i, split, res):
    """Draws sheet i: layout, rolls, writer; returns the clean RGB array (0-1) and the truth."""
    rng = np.random.default_rng([seed, i])
    GEN["v2"] = bool(res.get("v2"))
    GEN["v3"] = bool(res.get("v3")) and split == "train"
    GEN["fill"] = bool(res.get("fill")) and split == "train"
    GEN["v4"] = bool(res.get("v4")) and split == "train"
    probs = [0.2, 0.2, 0.15, 0.15, 0.15, 0.15] if not GEN["v2"] else [0.15, 0.2, 0.15, 0.12, 0.25, 0.13]
    if GEN["v3"]:
        probs = [0.1, 0.25, 0.13, 0.1, 0.3, 0.12]
    if GEN["v4"]:
        layout = LAYOUTS_V4[int(rng.choice(len(LAYOUTS_V4), p=GEN["layout_p"] or PROBS_V4))]
    else:
        layout = LAYOUTS[i % len(LAYOUTS)] if split == "test" else LAYOUTS[int(rng.choice(len(LAYOUTS), p=probs))]
    if GEN["layout"]:   # layout fixed by the caller (stratified test sets); the draw above keeps the random stream
        layout = GEN["layout"]
    n = (50, 99)[(i // len(LAYOUTS)) % 2] if split == "test" else int(rng.choice([50, 99]))
    rolls = [int(v) for v in rng.integers(1, 7, n)]
    if GEN["v3"]:   # v3: some sheets rich in "1" (thin strokes, the most missed roll) or in "5" and "6"
        kind = rng.choice(3, p=GEN["kind_p"] or ([0.5, 0.3, 0.2] if GEN["legacy_rolls"] else [1.0, 0.0, 0.0]))   # kind_p: model key roll_mix; a fair die without it
        if kind:
            p = [0.35, 0.13, 0.13, 0.13, 0.13, 0.13] if kind == 1 else [0.1, 0.1, 0.1, 0.1, 0.3, 0.3]
            rolls = [int(v) for v in rng.choice(np.arange(1, 7), n, p=p)]
    if GEN["rare"]:   # model key rare_value: one value written lo to hi times only, own draws
        g = np.random.default_rng([seed, i, 7802])
        v = int(g.integers(1, 7))
        rolls = [int(x) for x in g.choice([x for x in range(1, 7) if x != v], n)]
        for k in g.choice(n, int(g.integers(GEN["rare"][0], GEN["rare"][1] + 1)), replace=False):
            rolls[k] = v
    missing = 0
    if GEN["incomplete"]:   # model key incomplete: the last rolls are not written, own draws
        g = np.random.default_rng([seed, i, 7804])
        if g.random() < GEN["incomplete"]:
            missing = int(g.integers(1, 5))
            rolls = rolls[:-missing]
    if res.get("decoys"):   # digit crops (step 2): some rolls replaced by 0, 7, 8 or 9 (reject classes)
        rolls = [int(rng.choice([0, 7, 8, 9])) if rng.random() < res["decoys"] else v for v in rolls]
    w = Writer(rng, res["fonts"], res["emnist"], res.get("nist"))
    out = dict(seed=seed, index=i, split=split, layout=layout, n=n, order="rows", rolls=[], labels=[], text=[],
               writer=dict(kind=w.kind, font=os.path.basename(w.font) if w.font else None, slant=w.slant,
                           stroke=w.stroke, color=w.color, nist_writer=w.nist_writer))
    if not GEN["legacy_rolls"]:   # truth: how the rolls were drawn, and how many of the n are not written
        out["dice"] = "rare_value" if GEN["rare"] else ("fair", "rich_1", "rich_56")[int(kind) if GEN["v3"] else 0]
        out["incomplete"] = missing
    if layout == "card":
        canvas = layout_card(rng, w, rolls, res["emnist"], res["words"], out)
    elif layout == "hand_grid":
        canvas = layout_hand_grid(rng, w, rolls, res["emnist"], out)
    elif layout == "squared":
        canvas = layout_squared(rng, w, rolls, res["emnist"], out)
    elif layout == "columns":
        canvas = layout_columns(rng, w, rolls, res["emnist"], out)
    elif layout == "printed_grid":
        canvas = layout_printed_grid(rng, w, rolls, res["emnist"], out)
    else:
        state = rng.bit_generator.state
        for cap in (None, 20, 10, 5):   # a row that runs past the edge of the paper: the same sheet with shorter rows
            GEN["row_cap"], rng.bit_generator.state = cap, state
            out.update(rolls=[], labels=[], text=[])
            canvas = layout_plain(rng, w, rolls, res["emnist"], out, tight=layout == "plain_tight")
            if len(out["rolls"]) == min(len(rolls), out["n"]) or GEN["legacy_rolls"]:
                break
        GEN["row_cap"] = None
    out["rolls"] = [r for r in out["rolls"] if r["box"] is not None]
    if len(out["rolls"]) != min(len(rolls), out["n"]) and not GEN["legacy_rolls"]:
        raise RuntimeError(f"sheet {seed} {i}: {len(out['rolls'])} rolls written of {len(rolls)}")
    if not GEN["legacy_rolls"]:   # every roll on the paper
        H, W = canvas.shape[:2]
        off = [k for k, r in enumerate(out["rolls"]) if min(r["box"][:2]) < -2 or r["box"][2] > W + 2 or r["box"][3] > H + 2]
        if off:
            raise RuntimeError(f"sheet {seed} {i}: rolls {off} beyond the edge of the paper")
    seq = "".join(str(r["v"]) for r in out["rolls"])
    words = mnemonic_from_dice(seq, res["words"])
    if res.get("decoys"):
        words = []
    out.update(sequence=seq, mnemonic=words, fingerprint=fingerprint(words) if res.get("fp", True) else None)
    img = Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8))
    img = frame_content(img, out, rng)
    return img, out, rng


def frame_content(img, out, rng):
    """What the user points the camera at: the written area with a margin, widened to the 3:4 portrait frame
    (the whole card half of the time for the card layout). Shifts the boxes of the truth."""
    if out["layout"] == "card" and rng.random() < 0.5:
        out["crop"] = [0, 0, img.width, img.height]
        return img
    boxes = [r["box"] for r in out["rolls"]] + out["labels"] + out["text"]
    if out["layout"] == "card":
        boxes = [r["box"] for r in out["rolls"]] + [out["grid_box"]]   # grid_box: set by card.py
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    m = rng.uniform(0.05, 0.2) * max(x1 - x0, y1 - y0)
    x0, y0, x1, y1 = x0 - m, y0 - m, x1 + m, y1 + m
    w, h = x1 - x0, y1 - y0
    if w / h < 0.75:
        x0, x1 = (x0 + x1) / 2 - 0.375 * h, (x0 + x1) / 2 + 0.375 * h
    else:
        y0, y1 = (y0 + y1) / 2 - w / 1.5, (y0 + y1) / 2 + w / 1.5
    W, H = img.size
    w, h = min(x1 - x0, W), min(y1 - y0, H)
    x0 = min(max(0, x0), W - w)
    y0 = min(max(0, y0), H - h)
    c = [int(x0), int(y0), int(x0 + w), int(y0 + h)]
    out["crop"] = c
    sh = lambda b: [b[0] - c[0], b[1] - c[1], b[2] - c[0], b[3] - c[1]]
    for r in out["rolls"]:
        r["box"] = sh(r["box"])
    out["labels"] = [sh(b) for b in out["labels"]]
    out["text"] = [sh(b) for b in out["text"]]
    return img.crop(c)


def load_nist(directory, writers_file):
    """NIST SD19 digits (prepare_nist.py: glyphs.npy memory-mapped, chars, writer numbers), restricted to the
    writers listed in writers_file (one number per line)."""
    allowed = set(int(v) for v in open(writers_file).read().split())
    g = np.load(os.path.join(directory, "glyphs.npy"), mmap_mode="r")
    m = np.load(os.path.join(directory, "meta.npz"))
    chars, writer = m["chars"], m["writer_num"]
    keep = np.flatnonzero(np.isin(writer, sorted(allowed)))
    by_writer, by_char = {}, {}
    for k in keep:
        by_writer.setdefault((int(writer[k]), str(chars[k])), []).append(k)
    for c in "0123456789":
        by_char[c] = keep[chars[keep] == c]
    by_writer = {k: np.array(v) for k, v in by_writer.items()}
    ws = sorted(set(int(writer[k]) for k in keep))
    return dict(glyphs=g, widths=m["widths"], heights=m["heights"], by_writer=by_writer, by_char=by_char,
                writers=np.array(ws))
