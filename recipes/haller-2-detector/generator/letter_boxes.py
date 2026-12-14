"""Pages "letters in boxes and spaced capitals".

Each page carries a valid BIP39 seed written in capitals, one letter per box or with a wide gap between the
letters, using the real isolated letters of the hands of a subset: "train" for the training batches, "tuning" and
"test" for the held-out writers (output of a letter isolation step, field `isolated`). One main hand per page; a
letter it lacks is taken from another hand of the same subset, scaled to the same height and the same darkness
(contrast rule: all the letters of a word have the same contrast).

Families (`FAMILIES`):
- `closed`: rows of separate or adjacent rectangular boxes (8 or 9 boxes, 4 for the "4 letters" templates),
  printed number in front; 12 words in one column or 24 in two;
- `strokes`: rounded word frame divided by vertical strokes (commercial cards such as Coldcard);
- `comb`: baseline with short vertical strokes going up;
- `squares`: grid paper (5 mm), one letter per square, no numbers;
- `box_template`: printed template with letter boxes (LETTER_BOXES_TEMPLATES, cells from `index.json`); tuning:
  coldcard_backup_v3 and coldcard_ultimate_recovery, test: trezor_seed20_inside and keybackup_seedwords (none of
  the four is used for the training batches);
- `spaced`: white or ruled sheet, capitals separated by a gap drawn from 0.3 to 0.75 of the height (measured on the
  page: about 0.35-0.9, real data outside boxes going up to 0.7-0.8), 1 or 2 columns; written numbers (digits of
  one NIST SD19 writer) only with LETTER_BOXES_NIST_NUMBERS=1 (NIST digits were found illegible on review).
Rows of 4 boxes: only the first 4 letters are written (abbreviated form read by the engine).
Variable LETTER_BOXES_CONTROL=1: control page, same draws and same letters, box strokes (closed, strokes, comb,
squares) not printed; numbers, sheet lines and templates unchanged. Used to measure, by pairing, what the strokes
cost the reader and the detector.

Capture: support placed on a background, rotation, perspective, gradient lighting, blur, noise, JPEG; the
transformation is known and the ground truth is projected.

Ground truth (benchmark format): `objects` = `word` (k, word, written text, ink quad of the whole word, all boxes
included; `letters`: quads of each letter), `number` (k, value, quad); `style` "capitals", `family`, `boxes`
(shape, count), `gap` (median gap between letters / height), `seed`, `words`, `n`, `hand`, `size`, `rotation` 0.

    python3 letter_boxes.py DIRECTORY SUBSET N SEED [--families a,b] [--proc P]
SUBSET: train, tuning or test. Data (environment variables): LETTER_BOXES_HANDS_TRAIN, LETTER_BOXES_HANDS_TUNING,
LETTER_BOXES_HANDS_TEST (isolated letters, <hand>.pkl.gz), LETTER_BOXES_EXCLUDED_GLYPHS (glyphs rejected at visual
review, <subset>_excluded.json), LETTER_BOXES_NIST (nist.npz), LETTER_BOXES_TEMPLATES, HALLER_CARD_TEMPLATES,
HALLER_PRINT_FONTS. Pages written with held-out hands are measurement data: keep them out of training.
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import pickle
from multiprocessing import get_context

import cv2
import numpy as np
from PIL import Image, ImageDraw

from fonts import load_font, print_font  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# Data (environment variables): isolated letters of the hands of each part (directories of <hand>.pkl.gz),
# glyphs rejected at visual review (directory of <part>_excluded.json), digits of NIST SD19 (nist.npz), templates
# with letter boxes (directory: index.json and <template>_gray.png), card templates (HALLER_CARD_TEMPLATES:
# cases.json and printed.json).
HANDS = {"tuning": os.environ.get("LETTER_BOXES_HANDS_TUNING", ""),
         "test": os.environ.get("LETTER_BOXES_HANDS_TEST", ""),
         "train": os.environ.get("LETTER_BOXES_HANDS_TRAIN", "")}
BOX_TEMPLATES = {"train": ["coldcard_backup_v2", "trezor_seed12_inside@r", "trezor_multishare5@part",
                      "penlock_worksheet24_front"],
            "tuning": ["coldcard_backup_v3", "coldcard_ultimate_recovery"],
            "test": ["trezor_seed20_inside", "keybackup_seedwords"]}
BOX_TEMPLATE_DIR = os.environ.get("LETTER_BOXES_TEMPLATES", "")
TEMPLATES = os.environ.get("HALLER_CARD_TEMPLATES", "")
PRINTED_LINES = json.load(open(os.path.join(TEMPLATES, "printed.json")))
CARD_TEMPLATES = {e["id"]: e for e in json.load(open(os.path.join(TEMPLATES, "cases.json")))}
EXCLUDED_GLYPHS = {p: os.path.join(os.environ.get("LETTER_BOXES_EXCLUDED_GLYPHS", ""), f)
                  for p, f in (("tuning", "tuning_excluded.json"), ("test", "test_excluded.json"),
                               ("train", "train_excluded.json"))}
NIST = os.environ.get("LETTER_BOXES_NIST", "")
BOLD_FONT = print_font("dejavu/DejaVuSans-Bold.ttf")
REGULAR_FONT = print_font("dejavu/DejaVuSans.ttf")
FAMILIES = {"closed": 0.25, "strokes": 0.25, "comb": 0.1, "squares": 0.1, "box_template": 0.15, "spaced": 0.15}
FRAME = (1200, 1600)   # portrait photo (width, height)
CAP_HEIGHT = 44.0              # capital height on the flat page (pixels)

WORDS = open(os.path.join(HERE, "data", "bip39_english.txt")).read().split()


# ---------------------------------------------------------------- seed

def seed(rng, n):
    ent = rng.integers(0, 256, 16 if n == 12 else 32, dtype=np.uint8).tobytes()
    h = hashlib.sha256(ent).digest()
    bits = "".join(f"{b:08b}" for b in ent) + f"{h[0]:08b}"[: len(ent) * 8 // 32]
    return [WORDS[int(bits[i:i + 11], 2)] for i in range(0, len(bits), 11)]


def writable_seed(rng, n, bank):
    """Seed whose letters all exist in the bank of the part (J, Q missing from the val hands)."""
    available = set().union(*[set(g) for g in bank.hands.values()])
    while True:
        m = seed(rng, n)
        if all(c.upper() in available for w in m for c in w):
            return m


# ---------------------------------------------------------------- letters

class LetterBank:
    """Isolated capitals of the hands of a part: {hand: {letter: [glyph]}}, glyph = alpha 0-1 cropped to the ink."""

    hmin = 26   # minimum ink height of a glyph (pixels of the original crop)

    def __init__(self, subset, selector=True, strict_case=None):
        """selector: glyphs rejected at visual review are removed (EXCLUDED_GLYPHS, identifiers <hand>/<isolated word>/<letter rank>);
        strict_case: letters only from isolated words transcribed entirely in capitals (at least 2 letters; the
        initial of a "mixed" word is often an enlarged lowercase letter); enabled by default (LETTER_BOXES_STRICT_CASE=0
        to disable it)."""
        if strict_case is None:
            strict_case = os.environ.get("LETTER_BOXES_STRICT_CASE", "1") == "1"
        excluded = set()
        if selector and os.path.exists(EXCLUDED_GLYPHS[subset]):
            excluded = set(json.load(open(EXCLUDED_GLYPHS[subset])))
        self.hands, self.ids = {}, {}
        for f in sorted(glob.glob(os.path.join(HANDS[subset], "*.pkl.gz"))):
            d = pickle.load(gzip.open(f))
            key_ = os.path.basename(f).split(".")[0]
            g, gi = {}, {}
            for xi, x in enumerate(d["isolated"]):
                for li, L in enumerate(x["letters"]):
                    if not ("A" <= L["c"] <= "Z"):
                        continue
                    gid = f"{key_}/{xi}/{li}"      # stable identifier: hand, isolated word, letter rank
                    if gid in excluded:
                        continue
                    if strict_case and not (len(x["letters"]) >= 2 and all(y["c"].isupper() for y in x["letters"])):
                        continue
                    a = np.asarray(L["alpha"], np.float32)
                    m = cv2.dilate(L["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    a = a * m
                    if not m.any() or a.max() <= 0:
                        continue
                    a = np.clip(a / max(1.0, np.percentile(a[a > 0], 90)), 0, 1)
                    ys, xs = np.nonzero(a > 0.2)
                    if len(ys) < 10 or ys.max() - ys.min() < self.hmin:
                        continue
                    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                    g.setdefault(L["c"], []).append(a)
                    gi.setdefault(L["c"], []).append(gid)
            if g:
                self.hands[key_] = g
                self.ids[key_] = gi
        self.keys_ = sorted(self.hands)
        self.weights = np.array([sum(len(v) for v in self.hands[k].values()) for k in self.keys_], float)

    def draw_hand(self, rng):
        """Main hand (drawn in proportion to its capitals, at least 8 distinct letters if possible)."""
        ok = [i for i, k in enumerate(self.keys_) if len(self.hands[k]) >= 8]
        idx = ok if ok else list(range(len(self.keys_)))
        p = self.weights[idx] / self.weights[idx].sum()
        return self.keys_[idx[rng.choice(len(idx), p=p)]]

    def glyph(self, c, main_hand, rng, usage):
        if c in self.hands[main_hand]:
            lst = self.hands[main_hand][c]
            i = min(range(len(lst)), key=lambda j: (usage.get((main_hand, c, j), 0), rng.random()))
            usage[(main_hand, c, i)] = usage.get((main_hand, c, i), 0) + 1
            return lst[i], main_hand
        others = [k for k in self.keys_ if c in self.hands[k]]
        k = others[rng.integers(len(others))]
        lst = self.hands[k][c]
        return lst[rng.integers(len(lst))], k


def thickness(g):
    """Mean stroke thickness (pixels): 2 x mean distance to the edge along the stroke axis (local maxima of the
    distance transform)."""
    b = (g > 0.4).astype(np.uint8)
    if b.sum() < 5:
        return 0.0
    d = cv2.distanceTransform(b, cv2.DIST_L2, 3)
    axis = (d >= cv2.dilate(d, np.ones((3, 3), np.uint8))) & (b > 0)
    return float(2 * d[axis].mean()) if axis.any() else 0.0


def scale_to_height(a, h, rng, thick):
    """Glyph scaled to height h (pixels), slight rotation; stroke thickness brought towards that of the page
    (at most four one-pixel dilations or erosions); darkness renormalised (95th percentile of the ink = 1), so that all
    the letters of a word keep the same contrast."""
    f = h / a.shape[0]
    w = max(2, int(round(a.shape[1] * f * rng.uniform(0.92, 1.08))))
    g = cv2.resize(a, (w, max(2, int(round(h)))), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    g = np.clip(g, 0, 1)
    core = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for _ in range(4):
        ep = thickness(g)
        if ep < thick * 0.8:
            g = cv2.dilate(g, core)
        elif ep > thick * 1.3 and ep > 2.5:
            g = cv2.erode(g, core)
        else:
            break
    v = g[g > 0.15]
    if len(v):
        g = np.clip(g / max(0.3, np.percentile(v, 95)), 0, 1)
    ang = rng.normal(0, 2.5)
    pad = 4
    g = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    g = cv2.warpAffine(g, cv2.getRotationMatrix2D((g.shape[1] / 2, g.shape[0] / 2), ang, 1.0), (g.shape[1], g.shape[0]))
    return np.clip(g, 0, 1)


class Page:
    def __init__(self, w, h, rng, background=None):
        self.rng = rng
        if background is None:
            t = rng.uniform(228, 250)
            n = cv2.GaussianBlur(rng.normal(0, 1, (h // 8 + 1, w // 8 + 1)).astype(np.float32), (0, 0), 2)
            n = cv2.resize(n, (w, h)) * rng.uniform(1, 4)
            self.a = np.full((h, w), t, np.float32) + n
        else:
            self.a = background.astype(np.float32)
        self.ink_level = rng.uniform(20, 75)          # ink gray level (black or blue pen)
        self.texts = []                          # rectangles of the printed texts (flat page pixels)
        self.printed_known = True                 # all printed texts recorded (otherwise the out-of-list channel is unknown)
        self.ink = np.zeros(self.a.shape, np.float32)

    def put_ink(self, g, x, yb):
        """Glyph g (alpha) placed with its bottom on line yb, left edge x; returns its ink rectangle."""
        h, w = g.shape
        x0, y0 = int(round(x)), int(round(yb - h + 4))
        H, W = self.ink.shape
        xa, ya, xb, yb2 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
        if xb <= xa or yb2 <= ya:
            return None
        sub = g[ya - y0:yb2 - y0, xa - x0:xb - x0]
        self.ink[ya:yb2, xa:xb] = np.maximum(self.ink[ya:yb2, xa:xb], sub)
        ys, xs = np.nonzero(sub > 0.25)
        if not len(xs):
            return None
        return (xa + xs.min(), ya + ys.min(), xa + xs.max() + 1, ya + ys.max() + 1)

    def finish(self):
        a = self.ink * self.rng.uniform(0.85, 1.0)
        return self.a * (1 - a) + a * self.ink_level


def write_word(page, bank, main_hand, text, cells_, hl, rng, usage, base, thick):
    """Places the letters of text: cells_ = list of (x0, x1) (one letter per cell, centred); base = baseline.
    Returns (ink rectangle of the word, letter rectangles, hands used)."""
    rects, hands = [], set()
    for c, (x0, x1) in zip(text.upper(), cells_):
        g, k = bank.glyph(c, main_hand, rng, usage)
        hands.add(k)
        g = scale_to_height(g, hl * rng.uniform(0.94, 1.05), rng, max(2.0, thick * hl))
        wcell = x1 - x0
        if g.shape[1] > 0.85 * wcell:
            f = 0.85 * wcell / g.shape[1]
            g = cv2.resize(g, (max(2, int(g.shape[1] * f)), g.shape[0]), interpolation=cv2.INTER_AREA)
        x = x0 + (wcell - g.shape[1]) / 2 + rng.normal(0, 0.04) * wcell
        r = page.put_ink(g, x, base + rng.normal(0, 0.03) * hl)
        if r:
            rects.append(r)
    if not rects:
        return None, [], hands
    r = np.array(rects)
    return (r[:, 0].min(), r[:, 1].min(), r[:, 2].max(), r[:, 3].max()), rects, hands


def written_text(word, n_boxes):
    """Row of 4 boxes, or word longer than its row (Penlock 24: 6 boxes): first 4 letters (BIP39: unique
    prefix)."""
    return word[:4] if n_boxes == 4 or (n_boxes and len(word) > n_boxes) else word


# ---------------------------------------------------------------- impression

TITLES = ["RECOVERY SEED", "SEED WORDS", "BIP39 RECOVERY PHRASE", "WALLET BACKUP", "Write one letter per box",
          "MNEMONIC", "Seed phrase - keep offline", "BACKUP CARD", "Recovery words", "DO NOT SHARE"]
CONTROL_PAGE = os.environ.get("LETTER_BOXES_CONTROL") == "1"   # control page: same draws, box strokes not printed


def stroke(d, pts, grey, ep, box=True):
    if not (CONTROL_PAGE and box):
        d.line(pts, fill=int(grey), width=int(ep))


def printed_number(d, k, x, y, h, style, grey, rng):
    t = str(k + 1)
    f = load_font(_B.get("train_font") or (BOLD_FONT if style != "thin" else REGULAR_FONT), int(h * 0.62))
    if style == "badge":
        d.rounded_rectangle([x, y, x + h, y + h], radius=int(h * 0.2), fill=int(grey * 0.4))
        bb = d.textbbox((0, 0), t, font=f)
        d.text((x + (h - (bb[2] - bb[0])) / 2 - bb[0], y + (h - (bb[3] - bb[1])) / 2 - bb[1]), t, font=f, fill=235)
        return [x, y, x + h, y + h]
    bb = d.textbbox((0, 0), t, font=f)
    d.text((x + h - (bb[2] - bb[0]) - bb[0], y + (h - (bb[3] - bb[1])) / 2 - bb[1]), t, font=f, fill=int(grey * 0.5))
    return [x + h - (bb[2] - bb[0]), y + (h - (bb[3] - bb[1])) / 2, x + h, y + (h + (bb[3] - bb[1])) / 2]


def boxes_page(fam, words, bank, rng, n_boxes, n_rows=None):
    """Printed card or sheet: rows of letter boxes, printed numbers in front; `n_rows`: number of printed rows
    (24 for a 24-row card filled with 12 words: rows 13-24 empty), len(words) by default."""
    n = n_rows or len(words)
    ncol = 2 if n == 24 else 1
    lines = n // ncol
    cw = CAP_HEIGHT * rng.uniform(0.95, 1.35)
    ch = CAP_HEIGHT * rng.uniform(1.3, 1.65)
    gap = cw * rng.uniform(0.08, 0.3) if (fam == "closed" and rng.random() < 0.5) else 0.0
    step = ch * rng.uniform(1.25, 1.7)
    numw = ch * rng.uniform(0.9, 1.1)
    roww = numw * 1.4 + n_boxes * cw + (n_boxes - 1) * gap
    margin = CAP_HEIGHT * rng.uniform(0.8, 1.5)
    W = int(2 * margin + ncol * roww + (ncol - 1) * CAP_HEIGHT * rng.uniform(1.0, 2.0))
    H = int(2 * margin + lines * step)
    title = None
    if _B.get("subset") == "train" and rng.random() < 0.6:   # printed heading (training batches)
        title = str(rng.choice(TITLES))
        H += int(CAP_HEIGHT * 1.6)
    pg = Page(W, H, rng)
    im = Image.fromarray(np.clip(pg.a, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    grey = rng.uniform(80, 190)
    ep = int(rng.choice([1, 2, 2, 3]))
    num_style = str(rng.choice(["badge", "text", "thin"]))
    if title:
        f = load_font(_B.get("train_font") or (BOLD_FONT if rng.random() < 0.6 else REGULAR_FONT),
                               int(CAP_HEIGHT * rng.uniform(0.6, 0.9)))
        x, y = margin, margin * 0.6
        bb = d.textbbox((x, y), title, font=f)
        d.text((x, y), title, font=f, fill=int(grey * 0.5))
        pg.texts.append(list(bb))
        top_margin = CAP_HEIGHT * 1.6
    else:
        top_margin = 0.0
    corner_radius = int(ch * rng.uniform(0.1, 0.3))
    places = []
    for k in range(n):
        col, row = divmod(k, lines)
        x0 = margin + col * (roww + CAP_HEIGHT * 1.5)
        y0 = margin + top_margin + row * step
        nb = printed_number(d, k, x0, y0 + (ch - numw) / 2, numw, num_style, grey, rng)
        cx0 = x0 + numw * 1.4
        cells = [(cx0 + i * (cw + gap), cx0 + i * (cw + gap) + cw) for i in range(n_boxes)]
        if fam == "closed":
            for a, b in cells:
                if not CONTROL_PAGE:
                    d.rectangle([a, y0, b, y0 + ch], outline=int(grey), width=ep)
        elif fam == "strokes":
            if not CONTROL_PAGE:
                d.rounded_rectangle([cells[0][0], y0, cells[-1][1], y0 + ch], radius=corner_radius, outline=int(grey), width=ep)
            for a, _ in cells[1:]:
                stroke(d, [(a, y0), (a, y0 + ch)], grey, max(1, ep - 1))
        elif fam == "comb":
            yb = y0 + ch
            stroke(d, [(cells[0][0], yb), (cells[-1][1], yb)], grey, ep)
            th = ch * rng.uniform(0.2, 0.5)
            for a, _ in cells + [(cells[-1][1], 0)]:
                stroke(d, [(a, yb), (a, yb - th)], grey, ep)
        places.append(dict(k=k, num=nb, cells=cells, base=y0 + ch * rng.uniform(0.78, 0.88), hl=ch * rng.uniform(0.5, 0.72)))
    for p in places:
        p["empty"] = p["k"] >= len(words)   # printed row without a word: only its number is an object
    pg.a = np.asarray(im, np.float32).copy()
    return pg, places, dict(shape_=fam, n_boxes=n_boxes, box_gap=round(gap / cw, 2))


def squares_page(words, bank, rng):
    """5 mm grid paper (square about 1.2 CAP_HEIGHT), one letter per square, no numbers."""
    n = len(words)
    c = CAP_HEIGHT * rng.uniform(1.1, 1.4)
    ncol = 2 if n == 24 else int(rng.choice([1, 1, 2]))
    lines = -(-n // ncol)
    skips = int(rng.choice([1, 2, 2, 2]))
    colc = 10
    W = int(c * (2 + ncol * colc + (ncol - 1) * 2))
    H = int(c * (3 + lines * skips))
    pg = Page(W, H, rng)
    im = Image.fromarray(np.clip(pg.a, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    grey = rng.uniform(150, 215)
    off = rng.uniform(0, c)
    for x in np.arange(off, W, c):
        stroke(d, [(x, 0), (x, H)], grey, 1)
    for y in np.arange(off, H, c):
        stroke(d, [(0, y), (W, y)], grey, 1)
    pg.a = np.asarray(im, np.float32).copy()
    places = []
    for k in range(n):
        col, row = divmod(k, lines)
        x0 = off + c * (1 + col * (colc + 2))
        y0 = off + c * (1 + row * skips)
        cells = [(x0 + i * c, x0 + (i + 1) * c) for i in range(8)]
        places.append(dict(k=k, num=None, cells=cells, base=y0 + c * rng.uniform(0.82, 0.92), hl=c * rng.uniform(0.6, 0.8)))
    return pg, places, dict(shape_="squares", n_boxes=None, square_cap_height=round(c / CAP_HEIGHT, 2))


def template_page(name, words, rng):
    idx = json.load(open(os.path.join(BOX_TEMPLATE_DIR, "index.json")))[name]
    g = np.asarray(Image.open(os.path.join(BOX_TEMPLATE_DIR, name.replace("@", "_") + "_gray.png")).convert("L"), np.float32)
    mmpx = idx["mm_per_px"]
    zones = [z for z in idx["zones"] if z.get("cells_mm")]
    zones.sort(key=lambda z: z["number"])
    # page scaled so that the box height is about 1.45 CAP_HEIGHT
    box_h = np.median([(z["mm"][3] - z["mm"][1]) for z in zones]) / mmpx
    f = 1.45 * CAP_HEIGHT / box_h
    g = cv2.resize(g, (int(g.shape[1] * f), int(g.shape[0] * f)), interpolation=cv2.INTER_AREA)
    tint = rng.uniform(0.92, 1.0)
    pg = Page(g.shape[1], g.shape[0], rng, background=np.clip(g * tint + rng.normal(0, 1.5, g.shape), 0, 255))
    s = f / mmpx
    pg.card = [c * s for c in idx["card_mm"]]   # card rectangle (without the white crop margin)
    print_grey = PRINTED_LINES.get(name)
    if print_grey is None:
        pg.printed_known = False
    else:
        # annotated PNG -> prepared image: crop offset (card minus the white margin of the prepared template)
        cx0, cy0 = CARD_TEMPLATES[name]["card"][:2]
        ox, oy = cx0 - idx["card_mm"][0] / mmpx, cy0 - idx["card_mm"][1] / mmpx
        pg.texts = [[(x0 - ox) * f, (y0 - oy) * f, (x1 - ox) * f, (y1 - oy) * f] for x0, y0, x1, y1 in print_grey]
    places = []
    # training batches: all printed rows, empty rows carry only their number ("number" target)
    nz = len(zones) if _B.get("subset") == "train" else min(len(words), len(zones))
    for k in range(nz):
        z = zones[k]
        y0, y1 = z["mm"][1] * s, z["mm"][3] * s
        cells = [(a * s, b * s) for a, b in z["cells_mm"]]
        places.append(dict(k=k, num=[v * s for v in z["number_mm"]] if z.get("number_mm") else None, cells=cells,
                           base=y0 + (y1 - y0) * rng.uniform(0.8, 0.9), hl=(y1 - y0) * rng.uniform(0.5, 0.75),
                           empty=k >= len(words)))
    return pg, places, dict(shape_="box_template", box_template=name, n_boxes=len(zones[0]["cells_mm"]))


def spaced_page(words, bank, main_hand, rng, usage, nist):
    """White or ruled sheet, spaced capitals, written numbers (digits of one NIST writer)."""
    n = len(words)
    ncol = 2 if (n == 24 or rng.random() < 0.4) else 1
    lines = -(-n // ncol)
    hl = CAP_HEIGHT * rng.uniform(0.9, 1.1)
    gap = rng.uniform(0.3, 0.75)
    step = hl * rng.uniform(1.8, 2.4)
    max_w = max(len(m) for m in words) * hl * (0.75 + gap) + 3 * hl
    margin = hl * rng.uniform(1.0, 2.0)
    W = int(2 * margin + ncol * max_w + (ncol - 1) * hl)
    H = int(2 * margin + lines * step)
    pg = Page(W, H, rng)
    if rng.random() < 0.4:
        im = Image.fromarray(np.clip(pg.a, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        grey = rng.uniform(140, 200)
        for y in np.arange(margin + step * 0.9, H, step):
            stroke(d, [(0, y), (W, y)], grey, 1, box=False)
        pg.a = np.asarray(im, np.float32).copy()
        ruled = True
    else:
        ruled = False
    numbers = rng.random() < 0.75 and os.environ.get("LETTER_BOXES_NIST_NUMBERS") == "1"   # NIST digits found illegible
    # on review: spaced pages without numbers by default (without numbers: about 25 % of the real data)
    scr = nist["writers"][rng.integers(len(nist["writers"]))] if nist is not None else None
    places = []
    for k in range(n):
        col, row = divmod(k, lines)
        x = margin + col * (max_w + hl)
        base = margin + row * step + step * 0.9 - (0 if ruled else rng.normal(0, 0.05) * hl)
        num = None
        if numbers:
            num = []
            for ch in str(k + 1):
                gl = digit(nist, scr, ch, rng)
                gl = scale_to_height(gl, hl * 0.8, rng, 3)
                r = pg.put_ink(gl, x, base)
                x += gl.shape[1] * 0.8
                if r:
                    num.append(r)
            x += hl * rng.uniform(0.6, 1.0)
            if num:
                num = [min(r[0] for r in num), min(r[1] for r in num), max(r[2] for r in num), max(r[3] for r in num)]
        cells = []
        for c in words[k]:
            w = hl * rng.uniform(0.55, 0.65)   # cell barely wider than the letter: measured gap close to the drawn gap
            cells.append((x, x + w))
            x += w + hl * gap * rng.uniform(0.85, 1.15)
        places.append(dict(k=k, num=num, cells=cells, base=base, hl=hl, free=True))
    return pg, places, dict(shape_="spaced", n_boxes=None, drawn_gap=round(gap, 2), ruled=ruled)


def digit(nist, scr, ch, rng):
    i = nist["index"].get((int(scr), ch)) or nist["index_c"][ch]
    j = i[rng.integers(len(i))]
    a = 1 - nist["g"][j].astype(np.float32) / 255 if nist["g"][j].mean() > 127 else nist["g"][j].astype(np.float32) / 255
    ys, xs = np.nonzero(a > 0.3)
    if len(xs):
        a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    # NIST glyphs stored at 40 x 40: original proportions (gw x gh) restored
    r = float(nist["gw"][j]) / max(1.0, float(nist["gh"][j]))
    return cv2.resize(a, (max(2, int(round(a.shape[0] * r))), a.shape[0]), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- dense print (training batches)

# Training batches: varied dense print as negatives ("out of list" target, background for "word") on a share of
# the training pages: instruction block from pages.dense_form (non-reserved fonts and vocabulary:
# PRINT_FONT_FILES[0::2], FORM_VOCABULARY[0::2]) above the boxes, and a row of printed capitals, one per box (PIN code,
# instruction words).
P_FORM = float(os.environ.get("LETTER_BOXES_FORM_SHARE", "0.6"))
P_PRINTED_CAPITALS = 0.5


def _pages_module():
    if "pages" not in _B:
        os.environ.pop("PAGES_PRINTED_FORMS_HELD_OUT", None)
        import pages as pages
        _B["pages"] = pages
    return _B["pages"]


def capitals_in_boxes(a, x0, y0, W, rng, font, grey):
    """Row of printed capitals, one per box (printed label or PIN code); returns the ink rectangle."""
    U = _pages_module()
    text = str(rng.choice(U.FORM_VOCABULARY[0::2])).upper() if rng.random() < 0.6 else \
        "".join(str(int(c)) for c in rng.integers(0, 10, int(rng.integers(4, 9))))
    cw = CAP_HEIGHT * rng.uniform(0.9, 1.3)
    ch = CAP_HEIGHT * rng.uniform(1.2, 1.5)
    n = min(len(text) + int(rng.integers(0, 4)), int((W - 2 * x0) / cw))
    text = text[:n]
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    f = load_font(font, int(ch * rng.uniform(0.5, 0.7)))
    for i in range(n):
        d.rectangle([x0 + i * cw, y0, x0 + (i + 1) * cw, y0 + ch], outline=int(grey), width=int(rng.choice([1, 2])))
    x_ink = []
    for i, c in enumerate(text):
        bb = d.textbbox((0, 0), c, font=f)
        x = x0 + i * cw + (cw - (bb[2] - bb[0])) / 2 - bb[0]
        y = y0 + (ch - (bb[3] - bb[1])) / 2 - bb[1]
        d.text((x, y), c, font=f, fill=int(rng.uniform(20, 70)))
        x_ink.append(d.textbbox((x, y), c, font=f))
    a[:] = np.asarray(im, np.float32)
    if not x_ink:
        return None, y0 + ch
    r = np.array(x_ink)
    return [float(r[:, 0].min()), float(r[:, 1].min()), float(r[:, 2].max()), float(r[:, 3].max())], y0 + ch


def add_form(pg, places, rng):
    """Dense printed block (pages.dense_form) and, one time in two, a row of printed capitals in boxes, added
    above the page content; content, numbers, texts and card shifted accordingly; printed lines added to pg.texts
    ("out of list" target)."""
    U = _pages_module()
    h, w = pg.a.shape
    mm = CAP_HEIGHT / rng.uniform(4.0, 6.0)          # pixels per mm: handwritten capitals of 4 to 6 mm
    bloc = np.full((int(1.6 * w), w), float(np.median(pg.a)), np.float32)
    info = {}
    y = U.dense_form(bloc, rng, w, bloc.shape[0], mm, info)
    rects = [[min(p[0] for p in q), min(p[1] for p in q), max(p[0] for p in q), max(p[1] for p in q)]
             for q in info.get("printed_lines", [])]
    if rng.random() < P_PRINTED_CAPITALS:
        r, y = capitals_in_boxes(bloc, w * 0.06, y, w, rng, _B["train_font"], rng.uniform(80, 170))
        if r:
            rects.append(r)
        y += CAP_HEIGHT * rng.uniform(0.6, 1.2)
    yb = int(min(y, bloc.shape[0]))
    pg.a = np.vstack([bloc[:yb], pg.a])
    pg.ink = np.vstack([np.zeros((yb, w), np.float32), pg.ink])
    pg.texts = [[x0, y0 + yb, x1, y1 + yb] for x0, y0, x1, y1 in pg.texts] + [[float(v) for v in r] for r in rects]
    if getattr(pg, "card", None):
        pg.card = [pg.card[0], pg.card[1] + yb, pg.card[2], pg.card[3] + yb]
    for p in places:
        p["base"] += yb
        if p.get("num") is not None and len(p["num"]) == 4:
            p["num"] = [p["num"][0], p["num"][1] + yb, p["num"][2], p["num"][3] + yb]
    pg.form = True


# ---------------------------------------------------------------- capture

def photograph(a, rng, hl):
    """Flat page (gray) -> FRAME photo: homography M (page -> photo). Scale: letter height (hl, page pixels) = 2.5 to
    5.5 % of the short side of the photo (real data: median 5.6 % for the word height), reduced if the page does
    not fit in 86 % of the frame."""
    W, H = FRAME
    h0, w0 = a.shape
    s = rng.uniform(0.025, 0.055) * min(W, H) / hl
    s = min(s, 0.86 * W / w0, 0.86 * H / h0)
    ang = np.radians(rng.normal(0, 3))
    cx, cy = W / 2 + rng.normal(0, 0.015 * W), H / 2 + rng.normal(0, 0.015 * H)
    wp, hp = w0 * s, h0 * s
    corners = np.array([(-wp / 2, -hp / 2), (wp / 2, -hp / 2), (wp / 2, hp / 2), (-wp / 2, hp / 2)])
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    persp = rng.uniform(-1, 1, (4, 2)) * min(wp, hp) * 0.04
    dst = (corners @ rot.T + (cx, cy) + persp).astype(np.float32)
    src = np.float32([(0, 0), (w0, 0), (w0, h0), (0, h0)])
    M = cv2.getPerspectiveTransform(src, dst)
    # background: textured table
    background = rng.uniform(40, 170)
    tex = cv2.resize(cv2.GaussianBlur(rng.normal(0, 1, (H // 16, W // 16)).astype(np.float32), (0, 0), 1.5), (W, H))
    if rng.random() < 0.5:   # wood grain
        yy = np.mgrid[0:H, 0:W][0].astype(np.float32)
        tex = tex + np.sin(yy / rng.uniform(6, 20) + tex * 3) * 0.8
    bg = background + tex * rng.uniform(5, 20)
    page_blur = cv2.GaussianBlur(a, (0, 0), max(0.3, 0.6 / s)) if s < 1 else a
    out = cv2.warpPerspective(page_blur, M, (W, H), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    m = cv2.warpPerspective(np.ones_like(a), M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    out = np.where(m > 0.5, out, bg)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gx, gy = rng.uniform(-0.45, 0.45, 2)
    out = out * np.clip(1 + gx * (xx / W - 0.5) + gy * (yy / H - 0.5), 0.3, 1.6) * rng.uniform(0.6, 1.0)
    out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.4, 1.4))
    out = out + rng.normal(0, rng.uniform(2, 5), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8), M


def letter_contrast(img, q):
    """Contrast of a letter in the photo: background (80th percentile around it) - ink (5th percentile inside its quad)."""
    q = np.asarray(q)
    x0, y0 = np.floor(q.min(0)).astype(int)
    x1, y1 = np.ceil(q.max(0)).astype(int)
    m = 3
    zone = img[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m].astype(np.float32)
    if zone.size < 9:
        return 0.0
    return float(np.percentile(zone, 80) - np.percentile(zone, 5))


def project(M, r):
    x0, y0, x1, y1 = r
    q = np.float32([[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]])
    return [[round(float(u), 2), round(float(v), 2)] for u, v in cv2.perspectiveTransform(q, M)[0]]


# ---------------------------------------------------------------- page

_B = {}


def init(subset):
    _B["bank"] = LetterBank(subset)
    if subset == "train" and os.environ.get("LETTER_BOXES_NIST_NUMBERS") != "1":   # batches: no NIST written numbers
        _B["nist"] = None
        _B["subset"] = subset
        return
    z = np.load(NIST)
    idx, idc = {}, {}
    for i, (c, s) in enumerate(zip(z["c"], z["s"])):
        if c.isdigit():
            idx.setdefault((int(s), c), []).append(i)
            idc.setdefault(c, []).append(i)
    scr = sorted(s_ for s_ in {k[0] for k in idx} if all((s_, c) in idx for c in "0123456789"))
    _B["nist"] = dict(g=z["g"], gw=z["gw"], gh=z["gh"], index={(scr_, c): v for (scr_, c), v in idx.items()}, index_c=idc,
                      writers=np.array(scr))
    _B["subset"] = subset


def one_page(args):
    """Page for the job (name, family, seed); up to 8 draws if the contrast rule fails or space is lacking."""
    name, fam, rng_seed = args
    for t in range(8):
        out = _one_page(name, fam, rng_seed + 1_000_003 * t)
        if out is not None:
            out[2]["draw_index"] = t
            return out
    return None


def _one_page(name, fam, rng_seed):
    rng = np.random.default_rng(rng_seed)
    bank, subset = _B["bank"], _B["subset"]
    if subset == "train":   # print of the training batches: fonts not reserved for the "fiches" set
        _B["train_font"] = str(rng.choice(_pages_module().PRINT_FONT_FILES[0::2]))
    main_hand = bank.draw_hand(rng)
    usage = {}
    n = 24 if rng.random() < 0.35 else 12
    words = writable_seed(rng, n, bank)
    if fam in ("closed", "strokes", "comb"):
        n_boxes = int(rng.choice([8, 8, 9, 4], p=[0.4, 0.2, 0.3, 0.1]))
        n_rows = 24 if (subset == "train" and n == 12 and rng.random() < 0.3) else None   # empty rows (training batches)
        pg, places, boxes = boxes_page(fam, words, bank, rng, n_boxes, n_rows)
        boxes["n_rows"] = n_rows or n
    elif fam == "squares":
        pg, places, boxes = squares_page(words, bank, rng)
        n_boxes = 8
    elif fam == "box_template":
        tpl = BOX_TEMPLATES[subset][rng.integers(len(BOX_TEMPLATES[subset]))]
        pg, places, boxes = template_page(tpl, words, rng)
        n_boxes = boxes["n_boxes"]
        if len(places) < 24 and n == 24 or len(places) < 12:
            n = 12
            words = writable_seed(rng, 12, bank)
            pg, places, boxes = template_page(tpl, words, rng)
    else:
        pg, places, boxes = spaced_page(words, bank, main_hand, rng, usage, _B["nist"])
        n_boxes = None
    if subset == "train" and fam != "box_template" and rng.random() < P_FORM:
        add_form(pg, places, rng)
    thick = rng.uniform(0.07, 0.12)   # stroke thickness / letter height, common to the page
    objects, gaps, hands = [], [], set()
    for p in places:
        k = p["k"]
        if p.get("empty"):
            if p.get("num") is not None and len(p["num"]) == 4:
                objects.append(dict(category="number", k=k, value=k + 1, rect=p["num"]))
            continue
        text = written_text(words[k], n_boxes) if n_boxes else words[k]
        cells = p["cells"][:len(text)]
        if len(cells) < len(text):
            return None
        r, letters, ms = write_word(pg, bank, main_hand, text, cells, p["hl"], rng, usage, p["base"], thick)
        hands |= ms
        if r is None:
            return None
        letters = sorted(letters)
        if len(letters) >= 2:
            h = np.median([b[3] - b[1] for b in letters])
            gaps.append(float(np.median([max(0, letters[i + 1][0] - letters[i][2]) / h for i in range(len(letters) - 1)])))
        objects.append(dict(category="word", k=k, word=words[k], text=text, rect=r, letters=letters))
        if p.get("num") is not None and len(p["num"]) == 4:
            objects.append(dict(category="number", k=k, value=k + 1, rect=p["num"]))
    a = pg.finish()
    img, M = photograph(a, rng, float(np.median([p["hl"] for p in places if not p.get("empty")])))
    card = fam in ("closed", "strokes", "comb", "box_template")
    for o in objects:
        if o["category"] == "number":
            o["printed"] = fam != "spaced"
    texts = [dict(category="printed", quad=project(M, r)) for r in pg.texts]
    h0, w0 = pg.a.shape
    cards = [dict(corners=project(M, getattr(pg, "card", None) or (0, 0, w0, h0)))] if card else []
    for o in objects:
        o["quad"] = project(M, o.pop("rect"))
        if "letters" in o:
            o["letters"] = [project(M, b) for b in o["letters"]]
            c = [letter_contrast(img, q) for q in o["letters"]]
            o["contrasts"] = [round(x / max(c), 3) for x in c] if max(c) > 0 else []
            # contrast rule: satisfied by construction
            # (same ink factor for all letters, darkness of each glyph renormalised); the image measurement
            # (background - 5th percentile inside the quad of each letter, relative to the most contrasted one) is
            # only recorded; word rejected if it has almost no visible ink
            if not c or max(c) < 25:
                return None
    v = dict(words=words, n=n, seed=True, style="capitals", family=f"letter_boxes_{fam}", boxes=boxes,
             gap=round(float(np.median(gaps)), 3) if gaps else None, hand=main_hand, hands=len(hands),
             subset=subset, size=[FRAME[0], FRAME[1]], rotation=0, objects=objects, rng_seed=int(rng_seed),
             texts=texts, cards=cards, printed_known=pg.printed_known, form=bool(getattr(pg, "form", False)))
    num = {o["k"]: i for i, o in enumerate(objects) if o["category"] == "number"}
    v["links"] = [(num[o["k"]], i) for i, o in enumerate(objects) if o["category"] == "word" and o["k"] in num]
    return name, img, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory")
    ap.add_argument("subset", choices=["tuning", "test", "train"])
    ap.add_argument("n", type=int)
    ap.add_argument("rng_seed", type=int)
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--proc", type=int, default=2)
    ap.add_argument("--only", default="", help="families to (re)generate, the other pages of the draw are skipped")
    a = ap.parse_args()
    fams = a.families.split(",")
    p = np.array([FAMILIES[f] for f in fams])
    rng = np.random.default_rng(a.rng_seed)
    jobs = []
    for i in range(a.n):
        fam = fams[rng.choice(len(fams), p=p / p.sum())]
        jobs.append((f"{dict(tuning='r', test='t', train='e')[a.subset]}{i:04d}_{fam}.jpg", fam,
                       int(rng.integers(2 ** 31))))
    if a.only:
        jobs = [t for t in jobs if t[1] in a.only.split(",")]
    os.makedirs(os.path.join(a.directory, "pages"), exist_ok=True)
    vpath = os.path.join(a.directory, "ground_truth.json")
    truth = json.load(open(vpath)) if a.only and os.path.exists(vpath) else {}
    with get_context("fork").Pool(a.proc, initializer=init, initargs=(a.subset,)) as pool:
        for out in pool.imap_unordered(one_page, jobs, chunksize=2):
            if out is None:
                continue
            name, img, v = out
            Image.fromarray(img).save(os.path.join(a.directory, "pages", name), quality=int(np.random.default_rng(v["rng_seed"]).integers(80, 95)))
            truth[name] = v
    json.dump(dict(sorted(truth.items())), open(os.path.join(a.directory, "ground_truth.json"), "w"))
    print(len(truth), "pages")


if __name__ == "__main__":
    main()
