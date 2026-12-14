"""Annotated simulated pages for the word detector: handwriting of a page (EMNIST capitals or fonts), list and
SeedSigner card layouts, framing and camera simulation, targets.

The number and the word are rendered separately and the exact position of each element is recorded: ink box of
words and numbers (quadrilateral in the photo), corners of the light area of each official card, row and column of
the word.

Simulated framing defects (`defect`): normal, cut_top, cut_bottom, cut_side, close, far, perspective, rotation,
upside_down (180 degrees), sheet (several cards from a printed sheet), shadow (shadows and objects lying on the page),
lighting_defect (very uneven lighting).

Two outputs:
  train: .npz batches for training (input 288x384, targets 144x192, see targets())
      python3 handwriting.py train OUTPUT.npz COUNT SEED [--test]
  bench: 1944x2592 JPEG photos + ground_truth.json (benchmark format, plus the boxes)
      python3 handwriting.py bench DIRECTORY COUNT SEED [--defect D] [--style S] [--test]
--test: EMNIST test split and fonts reserved for evaluation (never seen in training).
Data: HALLER_EMNIST (EMNIST export), HALLER_FONTS (handwriting fonts), HALLER_TEST_FONTS (fonts reserved for --test).
"""
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
import emnist_text as G  # noqa: E402
import cards as C  # noqa: E402
from fonts import load_font  # noqa: E402
from variety import journal as J  # noqa: E402  (log of the sampled factors, draws no random numbers)
from variety import summary as JR  # noqa: E402
from seed_words import mnemonic  # noqa: E402

FRAME = G.FRAME                  # portrait photo 1944 x 2592
FIT_WIDTH = False          # set by pages.py (PAGES_OTHER_ASPECT) while generating a photo of another aspect ratio
NET_SIZE = (288, 384)            # detector input (width, height)
OUT_SIZE = (144, 192)            # detector outputs (1/2)
DEFECTS = ["normal", "cut_top", "cut_bottom", "cut_side", "close", "far", "perspective", "rotation",
           "upside_down", "sheet", "shadow", "lighting_defect"]
DEFECT_WEIGHTS = [26, 9, 7, 7, 7, 7, 8, 9, 4, 6, 5, 5]
STYLES = ["capitals", "lowercase", "cursive"]
STYLE_WEIGHTS = [5, 2, 3]
# PAGES_REAL_STATS=1: distributions fitted to real photos (aggregate statistics only),
# widened by a factor of 1.5
REAL_STATS = bool(os.environ.get("PAGES_REAL_STATS"))
# PAGES_CARD_HEIGHT_CAP=f: ink height of the SeedSigner card words above the baseline capped at f line spacings,
# one scale factor per card; without the variable, pages are unchanged.
CARD_HEIGHT_CAP = float(os.environ.get("PAGES_CARD_HEIGHT_CAP", 0))
# Rotation-sorting experiment, set by pages.py with the extra elements: "" (first detector), "none" or "pi"; share of upside-down pages
# kept among the pages drawn as "upside_down" (P_UPSIDE_DOWN_KEPT, set by pages)
ORIENTATION = ""
P_UPSIDE_DOWN_KEPT = 1.0
UPSIDE_DOWN_CANCELLED = False   # last "upside_down" framing reduced to an ordinary tilt (ORIENTATION variants)
if REAL_STATS:
    STYLE_WEIGHTS = [5.5, 2.5, 1.5]   # real: capitals 54 %, lowercase 24 %, cursive 9 %

# Corners of the light area of the cards (page.py, CARD_CORNERS) in the 1004 x 1401 template
CARD_CORNERS = {
    12: [(52.5, 82.96), (937.5, 77.05), (937.5, 1337.5), (52.5, 1337.5)],
    24: [(33.22, 57.67), (1002.5, 49.89), (1002.5, 1369.85), (32.04, 1373.89)],
}

# Fonts: training = HALLER_FONTS (handwriting fonts); test = fonts reserved for evaluation (HALLER_TEST_FONTS)
TRAIN_FONT_DIR = os.environ.get("HALLER_FONTS", "")
TEST_FONT_DIR = os.environ.get("HALLER_TEST_FONTS", "")
TEST_FONTS = [
    "playwritefrtrad/PlaywriteFRTrad[wght].ttf", "playwritegbj/PlaywriteGBJ[wght].ttf",
    "playwritedesas/PlaywriteDESAS[wght].ttf", "playwriteitmoderna/PlaywriteITModerna[wght].ttf",
    "playwriteusmodern/PlaywriteUSModern[wght].ttf", "playwritees/PlaywriteES[wght].ttf",
    "leaguescript/LeagueScript-Regular.ttf", "meddon/Meddon.ttf", "fleurdeleah/FleurDeLeah-Regular.ttf",
]
CURSIVE_FONTS = set(open(os.path.join(HERE, "data", "cursive_fonts.txt")).read().split())


def font_lists(test):
    if test:
        rep = TEST_FONT_DIR
        ps = [os.path.join(rep, p) for p in TEST_FONTS if os.path.exists(os.path.join(rep, p))]
        if not ps:  # fallback when the reserved fonts are absent: every .ttf of the directory
            ps = [os.path.join(rep, f, g) for f in sorted(os.listdir(rep)) if os.path.isdir(os.path.join(rep, f))
                  for g in os.listdir(os.path.join(rep, f)) if g.endswith(".ttf")]
        return {"cursive": ps, "lowercase": ps}
    fs = sorted(f for f in os.listdir(TRAIN_FONT_DIR) if f.lower().endswith((".ttf", ".otf")))
    # fonts with very small lowercase letters (x < 0.25 em: ascenders and loops 3 to 4 times the x-height, words of
    # 10 to 120 px depending on their letters) are excluded: no real handwriting has these proportions (7 of 287 fonts)
    fs = [f for f in fs if x_height(os.path.join(TRAIN_FONT_DIR, f)) >= MIN_FONT_X_HEIGHT]
    cur = [os.path.join(TRAIN_FONT_DIR, f) for f in fs if f in CURSIVE_FONTS]
    others = [os.path.join(TRAIN_FONT_DIR, f) for f in fs if f not in CURSIVE_FONTS]
    return {"cursive": cur or others, "lowercase": others}


def x_height(path, cache={}):
    if path not in cache:
        try:
            bb = load_font(path, 100).getbbox("x", anchor="ls")
            cache[path] = max(0.2, -bb[1] / 100)
        except Exception:
            cache[path] = 0.5
    return cache[path]


# Variety control: realistic bounds applied without additional random draws.
MAX_GAP = 0.7      # largest gap between letters of a word, in heights of its ink box (real: p99 0.66-0.71)
MIN_FONT_X_HEIGHT = 0.25  # x-height of a training font, at least 0.25 em
MIN_THINNED_HEIGHT = 48      # height (px) below which the EMNIST stroke is not thinned (otherwise letters break apart)


def limit_gaps(m, cap=MAX_GAP):
    """Reduces every inner gap of a word to `cap` heights of its ink box (columns removed from the middle of the
    gap). m: word image, 255 = paper. Ink: darker than halfway between the darkest stroke and the paper."""
    m = np.asarray(m)
    if m.ndim != 2 or m.size == 0:
        return m
    black = float(m.min())
    if black > 245:
        return m
    ink = m < 255 - 0.5 * (255 - black)
    rows = np.nonzero(ink.any(1))[0]
    cols = np.nonzero(ink.any(0))[0]
    if len(rows) < 2 or len(cols) < 2:
        return m
    lim = max(1, int(cap * (rows[-1] - rows[0] + 1)))
    c = ink.any(0)
    keep = np.ones(m.shape[1], bool)
    x, x1 = cols[0], cols[-1]
    while x <= x1:
        if not c[x]:
            d = x
            while x <= x1 and not c[x]:
                x += 1
            n = x - d
            if n > lim:
                k = n - lim
                a = d + (n - k) // 2
                keep[a:a + k] = False
        else:
            x += 1
    return m if keep.all() else np.ascontiguousarray(m[:, keep])


class Hand:
    """Handwriting of a page: style, font, slant, thickness, ink."""
    def __init__(self, style, rng, ex, par, fonts):
        self.style, self.ex, self.par = style, ex, par
        self.thick = int(rng.choice([-1, 0, 0, 0, 1, 1]))
        self.slope = rng.normal(0, 5)
        self.spacing = rng.uniform(0.1, 0.25)
        # PAGES_WIDE_SPACING=p: on a share p of the pages, letters spaced by 0.3 to 0.5 word heights (separate capitals
        # written in boxes, "F U E L"); drawn only when the variable is set, so other batches are unchanged
        if os.environ.get("PAGES_WIDE_SPACING") and rng.random() < float(os.environ["PAGES_WIDE_SPACING"]):
            self.spacing = rng.uniform(0.3, 0.5)  # at most ~0.5 letter height (as in real handwriting)
        self.ink = rng.uniform(15, 55) if rng.random() < 0.8 else rng.uniform(55, 110)
        J.record("letter_spacing_h", self.spacing)
        J.record("writing_slant_deg", self.slope)
        J.record("stroke_thickness", self.thick)
        J.record("ink_level", self.ink)
        self.font = None
        # PAGES_RARE_FONTS=1: real handwriting is mostly irregular ballpoint capitals; font-rendered capitals
        # 15 % instead of 30 %, thinner font strokes
        rare = bool(os.environ.get("PAGES_RARE_FONTS"))
        if style != "capitals" or rng.random() < (0.15 if rare else 0.3):
            self.font = fonts[style if style != "capitals" else "lowercase"][
                rng.integers(len(fonts[style if style != "capitals" else "lowercase"]))]
            self.x = rng.uniform(0.5, 0.65)
            self.stroke = rng.uniform(0.03, 0.06) if rare else rng.uniform(0.05, 0.09)
            self.letter_case = "upper" if style == "capitals" else ("title" if rng.random() < 0.15 else "lower")
            J.record("font_stroke", self.stroke)
        J.record("font", os.path.basename(self.font) if self.font else "emnist")

    def compose(self, text, height, rng, slope=None):
        slope = self.slope if slope is None else slope
        if self.font is None:
            # EMNIST stroke thinned only for large enough handwriting (otherwise letters break apart)
            thick = self.thick if self.thick >= 0 or height >= MIN_THINNED_HEIGHT else 0
            m, base = G.compose(text, height, self.ex, self.par, rng, thick, slope, self.spacing)
            return limit_gaps(m), base
        if self.letter_case == "upper":
            text = text.upper()
            size = max(8, int(height / 0.72))
        else:
            text = text.lower() if self.letter_case == "lower" else text.capitalize()
            size = max(8, int(self.x * height / x_height(self.font)))
        f = load_font(self.font, size)
        W = int(size * (0.9 * len(text) + 3))
        H = int(size * 2.4)
        base = int(size * 1.5)
        im = Image.new("L", (W, H), 255)
        ImageDraw.Draw(im).text((int(size * 0.4), base), text, font=f, fill=0, anchor="ls")
        bb = Image.eval(im, lambda v: 255 - v).getbbox()
        if bb:
            im = im.crop((0, 0, min(W, bb[2] + int(size * 0.3)), H))
        stroke = int(round(self.stroke * height * (self.x if self.letter_case != "upper" else 0.7) / 2)) + max(0, self.thick)
        if stroke > 0:
            im = im.filter(ImageFilter.MinFilter(2 * stroke + 1))
        s = math.tan(math.radians(slope))
        if abs(s) > 1e-3:
            margin = int(abs(s) * H) + 2
            im2 = Image.new("L", (im.width + 2 * margin, H), 255)
            im2.paste(im, (margin, 0))
            im = im2.transform(im2.size, Image.AFFINE, (1, s, -s * base, 0, 1, 0), Image.BILINEAR, fillcolor=255)
        return limit_gaps(np.asarray(im)), base


def put_ink(page, m, x, y, ink, objects, info):
    """Inks m (255 = paper) at (x, y) and records the ink box in objects."""
    G.apply_ink(page, m, x, y, ink)
    ys, xs = np.nonzero(np.asarray(m) < 128)
    if info.get("category") == "word" and len(ys):
        JR.record_word(m)
    if len(xs) == 0:
        return
    x0, x1, y0, y1 = x + xs.min(), x + xs.max() + 1, y + ys.min(), y + ys.max() + 1
    objects.append(dict(info, quad=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))


def list_page(words, hand, rng, opts):
    W, H = G.PAGE
    background = rng.uniform(205, 245)
    page = np.full((H, W), background, np.float32)
    n, ncol = len(words), opts["columns"]
    per_column = -(-n // ncol)
    height = rng.uniform(50, 80) if ncol == 1 else rng.uniform(45, 65)
    step = height * rng.uniform(1.45, 2.1)
    ytop = rng.uniform(0.06, 0.18) * H
    J.record("line_spacing_h", step / height)
    if per_column * step + ytop > 0.95 * H:
        f = 0.95 * H / (per_column * step + ytop)
        height, step = height * f, step * f
    if opts["paper"] == "ruled":
        im = Image.fromarray(page.astype(np.uint8))
        d = ImageDraw.Draw(im)
        grey = int(rng.uniform(140, 200))
        for yy in np.arange((ytop + height * 1.2) % step, H, step):
            d.line([(0, yy), (W, yy)], fill=grey, width=int(rng.integers(1, 4)))
        if rng.random() < 0.5:
            xm = int(rng.uniform(0.08, 0.14) * W)
            d.line([(xm, 0), (xm, H)], fill=grey, width=2)
        page = np.asarray(im, np.float32).copy()
    fmt = rng.choice(["{}.", "{})", "{}"])
    xg = rng.uniform(0.07, 0.15) * W
    column_width = (W - xg) / ncol
    objects = []
    for k, word in enumerate(words):
        col, row = divmod(k, per_column)
        slope = hand.slope + rng.normal(0, 1)
        yb = ytop + height * 1.2 + row * step + rng.normal(0, height * 0.03)
        if opts["paper"] == "ruled":
            yb -= rng.uniform(0, 0.12) * height
        x = int(xg + col * column_width + rng.normal(0, height * 0.06))
        if opts["numbers"]:
            mn, bn = hand.compose(fmt.format(k + 1), height, rng, slope)
            put_ink(page, mn, x, int(yb - bn), hand.ink, objects, dict(category="number", k=k, row=row, col=col))
            e = rng.uniform(0.25, 0.7)
            J.append_value("number_word_gap_h", e)
            x += mn.shape[1] + int(height * e)
        m, base = hand.compose(word.upper() if hand.font is None else word, height, rng, slope)
        if m.shape[1] > 0.95 * column_width:
            f = 0.95 * column_width / m.shape[1]
            m = np.asarray(Image.fromarray(m).resize((int(m.shape[1] * f), max(5, int(m.shape[0] * f)))))
            base = int(base * f)
        m = np.asarray(Image.fromarray(m).rotate(rng.normal(0, 0.8), expand=False, fillcolor=255))
        put_ink(page, m, x, int(yb - base), hand.ink, objects, dict(category="word", k=k, row=row, col=col, word=word))
    return Image.fromarray(np.clip(page, 0, 255).astype(np.uint8)), objects, None


_number_boxes_cache = {}


def printed_numbers(n):
    """Ink boxes of the numbers printed on the blank card template."""
    if n not in _number_boxes_cache:
        sup = C.card_template("card12" if n == 12 else "card24")
        a = np.asarray(sup["img"])
        boxes_ = []
        # PAGES_FIXED_NUMBER_BOXES=1: the search area starts after the vertical black border of the card (otherwise
        # numbers 1 to 9, further from the box, include the border in their box: x 40 instead of 114 on the 12-word card)
        border = 0
        if os.environ.get("PAGES_FIXED_NUMBER_BOXES"):
            col = (a[300:1200] < 128).mean(0)
            border = int(np.nonzero(col[:120] > 0.5)[0].max()) + 12
        for x0, x1, y in sup["lines"]:
            X0 = max(border, x0 - 140)
            z = a[y - 50:y + 6, X0:x0 - 4] < 128
            ys, xs = np.nonzero(z)
            boxes_.append((X0 + xs.min(), y - 50 + ys.min(), X0 + xs.max() + 1,
                           y - 50 + ys.max() + 1) if len(xs) else None)
        _number_boxes_cache[n] = boxes_
    return _number_boxes_cache[n]


def card_front(words, hand, rng, n):
    """Card front (1004 x 1401 template with black border), objects in its coordinates."""
    sup = C.card_template("card12" if n == 12 else "card24")
    a = np.asarray(sup["img"], np.float32).copy()
    objects = []
    # real: words fill ~90 % of the card line spacing (word height 0.053 of the short side)
    height0 = sup["line_step"] * (rng.uniform(0.75, 1.0) if REAL_STATS else rng.uniform(0.45, 0.85))
    if CARD_HEIGHT_CAP and words is not None:
        # ink height above the baseline (ascenders included, descenders excluded) capped at
        # CARD_HEIGHT_CAP line spacings, by one factor for the whole card (words keep their relative
        # proportions; descenders go below the line as on a real card)
        compos = []
        for k, (x0, x1, yl) in enumerate(sup["lines"]):
            height = height0 * rng.uniform(0.96, 1.04)
            m, base = hand.compose(words[k].upper() if hand.font is None else words[k], height, rng)
            if m.shape[1] > x1 - x0 + 10:
                f = (x1 - x0 + 10) / m.shape[1]
                m = np.asarray(Image.fromarray(m).resize((int(m.shape[1] * f), m.shape[0])))
            ys = np.nonzero((m < 128).any(1))[0]
            compos.append((m, base, height, max(0, base - int(ys.min())) if len(ys) else 0))
        above = max(c[3] for c in compos)
        fc = min(1.0, CARD_HEIGHT_CAP * sup["line_step"] / above) if above else 1.0
        for k, ((x0, x1, yl), (m, base, height, _)) in enumerate(zip(sup["lines"], compos)):
            if fc < 1.0:
                m = np.asarray(Image.fromarray(m).resize((max(4, int(m.shape[1] * fc)), max(4, int(m.shape[0] * fc)))))
                base, height = int(base * fc), height * fc
            x = x0 + int(rng.uniform(-0.25, 0.1) * height)
            put_ink(a, m, x, int(yl - rng.uniform(0, 0.15) * height - base), hand.ink, objects,
                  dict(category="word", k=k, row=k % 12, col=k // 12, word=words[k]))
    for k, (x0, x1, yl) in enumerate(sup["lines"]):
        if words is None or CARD_HEIGHT_CAP:
            break
        height = height0 * rng.uniform(0.96, 1.04)
        m, base = hand.compose(words[k].upper() if hand.font is None else words[k], height, rng)
        if m.shape[1] > x1 - x0 + 10:
            f = (x1 - x0 + 10) / m.shape[1]
            m = np.asarray(Image.fromarray(m).resize((int(m.shape[1] * f), m.shape[0])))
        x = x0 + int(rng.uniform(-0.25, 0.1) * height)
        put_ink(a, m, x, int(yl - rng.uniform(0, 0.15) * height - base), hand.ink, objects,
              dict(category="word", k=k, row=k % 12, col=k // 12, word=words[k]))
    for k, b in enumerate(printed_numbers(n)):
        if b:
            objects.append(dict(category="number", k=k, row=k % 12, col=k // 12, printed=True,
                               quad=[(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]))
    w, h = sup["img"].size
    border = int(0.07 * w)
    card = np.full((h + 2 * border, w + 2 * border), rng.uniform(20, 45), np.float32)
    card[border:border + h, border:border + w] = a
    offset = lambda q: [(x + border, y + border) for x, y in q]  # noqa: E731
    for o in objects:
        o["quad"] = offset(o["quad"])
    return card, objects, offset(CARD_CORNERS[n])


def card_page(words, hand, rng, sheet=False):
    n = len(words)
    card, objects, corners = card_front(words, hand, rng, n)
    cards = [dict(corners=corners, target=True, n=n)]
    if not sheet:
        return Image.fromarray(np.clip(card, 0, 255).astype(np.uint8)), objects, cards
    # printed sheet: grid of adjacent cards on a sheet, the target at a random position
    h, w = card.shape
    nx, ny = int(rng.integers(2, 4)), int(rng.integers(1, 3))
    ix, iy = int(rng.integers(nx)), int(rng.integers(ny))
    gap = int(rng.uniform(0, 0.08) * w)
    margin = int(rng.uniform(0.03, 0.1) * w)
    sheet_ = np.full((ny * h + (ny - 1) * gap + 2 * margin, nx * w + (nx - 1) * gap + 2 * margin),
                      rng.uniform(215, 245), np.float32)
    all_objects, cards = [], []
    for j in range(ny):
        for i in range(nx):
            ox, oy = margin + i * (w + gap), margin + j * (h + gap)
            if (i, j) == (ix, iy):
                c, ob, co, target = card, objects, corners, True
            else:
                others = list(mnemonic(rng.bytes(n * 4 // 3))) if rng.random() < 0.25 else None
                c, ob, co = card_front(others, hand, rng, n)
                target = False
            sheet_[oy:oy + h, ox:ox + w] = c
            for o in ob:
                all_objects.append(dict(o, quad=[(x + ox, y + oy) for x, y in o["quad"]], other=not target))
            cards.append(dict(corners=[(x + ox, y + oy) for x, y in co], target=target, n=n))
    return Image.fromarray(np.clip(sheet_, 0, 255).astype(np.uint8)), all_objects, cards


def dlt(src, dst):
    """3x3 homography src -> dst (4 points)."""
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.array(A, float))
    Hm = vt[-1].reshape(3, 3)
    return Hm / Hm[2, 2]


def apply_homography(Hm, pts):
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ Hm.T
    return p[:, :2] / p[:, 2:3]


def framing(page, defect, rng, card):
    """Homography page -> photo (coordinates of the full 1944 x 2592 photo) for the given defect."""
    W, H = FRAME
    fill = (not card) and rng.random() < 0.25
    if card:
        hp = H * rng.uniform(0.42, 0.62) if page.height < 2000 else H * rng.uniform(0.75, 0.95)
        if REAL_STATS and page.height < 2000:   # real: card = 0.43 of the image [0.19-0.95] (previously generated: 0.24)
            hp = H * float(np.clip(rng.normal(0.72, 0.13), 0.42, 0.98))
    else:
        if REAL_STATS:
            fill = rng.random() < 0.35   # real: sheet = 0.77 of the image (previously generated: 0.67)
        hp = H * (rng.uniform(1.0, 1.25) if fill else rng.uniform(0.7, 0.95) if not REAL_STATS else rng.uniform(0.8, 1.0))
    ang = rng.normal(0, 1.5 if REAL_STATS else 4)   # real: tilt 0.8° [0-5.9]
    persp = 0.035
    cx, cy = W / 2 + rng.normal(0, 0.04 * W), H / 2 + rng.normal(0, 0.03 * H)
    if defect == "close":
        hp *= rng.uniform(1.3, 1.9)
        # close-up: at most 1.3 frame heights for a card (~70 % visible), 1.5 for a sheet or a scene with
        # several documents (at 2.1 heights only 1/3 of a card is visible, which is implausible)
        hp = min(hp, (1.3 if card else 1.5) * H)
        cx += rng.normal(0, 0.1 * W)
        cy += rng.normal(0, 0.1 * H)
    elif defect == "far":
        hp *= rng.uniform(0.35, 0.55)
        cx, cy = W * rng.uniform(0.3, 0.7), H * rng.uniform(0.3, 0.7)
    elif defect == "perspective":
        persp = rng.uniform(0.08, 0.16)
    elif defect == "rotation":
        # strong rotation, rare case: 6-18° (real: max 10.9°, blank media 17°; never 30-45°)
        ang = rng.choice([-1, 1]) * rng.uniform(6, 18)
    elif defect == "upside_down":
        ang = 180 + rng.normal(0, 6)
        if ORIENTATION:   # extra elements (page_extras.ORIENTATION): variants of the rotation-sorting experiment, paired pages
            # tilt capped at ±18° (bound: 20° at most; N(0, 6°) exceeds it on 0.1 % of the pages)
            ang = 180 + float(np.clip(ang - 180, -18, 18))
            u = rng.random()   # drawn in every variant: paired pages
            keep = ORIENTATION == "pi" and u < P_UPSIDE_DOWN_KEPT
            if not keep:
                ang -= 180   # ordinary tilt (±6°) instead of the upside-down page
            global UPSIDE_DOWN_CANCELLED
            UPSIDE_DOWN_CANCELLED = not keep
    J.record("rotation_deg", ang)
    J.record("perspective_amp", persp)
    J.record("fill", fill)
    wp = hp * page.width / page.height
    if (FIT_WIDTH or card) and defect not in ("close", "cut_side") and wp > 0.95 * W:
        # frame narrower than 3:4 (PAGES_OTHER_ASPECT of pages.py), or landscape card: the document is framed to fit
        # the width (a card is cut on both sides only in close-ups)
        hp, wp = hp * 0.95 * W / wp, 0.95 * W
    if defect in ("rotation", "upside_down"):  # the rotated page must fit in the frame
        a = math.radians(ang)
        ext_w = abs(wp * math.cos(a)) + abs(hp * math.sin(a))
        ext_h = abs(wp * math.sin(a)) + abs(hp * math.cos(a))
        f = min(1.0, 0.95 * W / ext_w, 0.95 * H / ext_h) if not fill else 1.0
        wp, hp = wp * f, hp * f
    cut_frac = rng.uniform(0.08, 0.35)
    if defect == "cut_top":
        cy = hp / 2 - cut_frac * hp
    elif defect == "cut_bottom":
        cy = H - hp / 2 + cut_frac * hp
    elif defect == "cut_side":
        c = rng.uniform(0.06, 0.25)
        J.record("cut_share", c)
        cx = (wp / 2 - c * wp) if rng.random() < 0.5 else (W - wp / 2 + c * wp)
    J.record("doc_frame_height", hp / H)
    if defect in ("cut_top", "cut_bottom"):
        J.record("cut_share", cut_frac)
    a = math.radians(ang)
    corners = np.array([(-wp / 2, -hp / 2), (wp / 2, -hp / 2), (wp / 2, hp / 2), (-wp / 2, hp / 2)])
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    dst = corners @ rot.T + (cx, cy) + rng.uniform(-persp, persp, (4, 2)) * hp
    return dlt([(0, 0), (page.width, 0), (page.width, page.height), (0, page.height)], dst)


def photograph(page, Hm, defect, rng, scale):
    """Photo (size FRAME * scale) of the page through the homography Hm (page -> full photo)."""
    W, H = int(round(FRAME[0] * scale)), int(round(FRAME[1] * scale))
    S = np.diag([scale, scale, 1.0]) @ Hm
    inv = np.linalg.inv(S)
    inv = inv / inv[2, 2]
    table = rng.uniform(15, 110)
    if defect == "sheet" or rng.random() < 0.15:
        table = rng.uniform(110, 200)  # light table
    J.record("table_grey", table)
    out = page.transform((W, H), Image.PERSPECTIVE, tuple(inv.ravel()[:8]), Image.BILINEAR, fillcolor=int(table))
    a = np.asarray(out, np.float32).copy()
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xx /= W
    yy /= H
    g = 0.5 if defect != "lighting_defect" else rng.uniform(0.9, 1.6)
    gx, gy = rng.uniform(-g, g, 2)
    light = 1 + gx * (xx - 0.5) + gy * (yy - 0.5)
    if defect == "lighting_defect":
        cx, cy, r = rng.uniform(0, 1, 2).tolist() + [rng.uniform(0.2, 0.6)]
        light = light * (1 - rng.uniform(0.3, 0.6) * np.clip(((xx - cx) ** 2 + (yy - cy) ** 2) / r ** 2, 0, 1))
        if rng.random() < 0.5:  # glare
            hx, hy = rng.uniform(0.2, 0.8, 2)
            a += rng.uniform(40, 120) * np.exp(-((xx - hx) ** 2 + (yy - hy) ** 2) / (2 * rng.uniform(0.03, 0.1) ** 2))
    gain = rng.uniform(0.55, 1.0)
    J.record("lighting_gradient", max(abs(gx), abs(gy)))
    J.record("exposure_gain", gain)
    a = a * np.clip(light, 0.15, 2.0) * gain
    mask = None
    if defect == "shadow":
        a, mask = shadows_and_objects(a, rng, W, H)
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if REAL_STATS:   # real: blur 1.1 px at 1024 [0.4-3.4], long tail; less noise than the simulated pages
        sig = rng.uniform(2.5, 4.0) if rng.random() < 0.1 else float(np.clip(np.exp(rng.normal(np.log(1.15), 0.4)),
                                                                            0.35, 2.5))
        noise = rng.uniform(1, 4)
    else:
        sig, noise = rng.uniform(0.4, 1.6), rng.uniform(2, 5)
    J.record("blur_sigma_1024", sig * 1024 / FRAME[1])   # blur standard deviation, px at a long side of 1024
    J.record("noise_sigma", noise)
    out = out.filter(ImageFilter.GaussianBlur(sig * scale))
    a = np.asarray(out, np.float32) + rng.normal(0, noise * min(1.0, math.sqrt(scale * 2)), (H, W))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), mask


def shadows_and_objects(a, rng, W, H):
    """Cast shadows (blurred darkening) and opaque objects; returns the object mask."""
    mask = Image.new("L", (W, H), 0)
    for _ in range(int(rng.integers(1, 3))):
        om = Image.new("L", (W, H), 0)
        pts = [(rng.uniform(-0.2, 1.2) * W, rng.uniform(-0.2, 1.2) * H) for _ in range(int(rng.integers(3, 6)))]
        ImageDraw.Draw(om).polygon(pts, fill=255)
        om = np.asarray(om.filter(ImageFilter.GaussianBlur(rng.uniform(0.01, 0.05) * W)), np.float32) / 255
        a = a * (1 - rng.uniform(0.3, 0.65) * om)
    if rng.random() < 0.7:
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        d, dmask = ImageDraw.Draw(im), ImageDraw.Draw(mask)
        for _ in range(int(rng.integers(1, 3))):
            if rng.random() < 0.5:  # pen: elongated strip
                cx, cy, L, e, t = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0.3, 0.7) * W, \
                    rng.uniform(0.02, 0.04) * W, rng.uniform(0, math.pi)
                dx, dy, nx, ny = math.cos(t) * L / 2, math.sin(t) * L / 2, -math.sin(t) * e / 2, math.cos(t) * e / 2
                pts = [(cx - dx + nx, cy - dy + ny), (cx + dx + nx, cy + dy + ny), (cx + dx - nx, cy + dy - ny),
                       (cx - dx - nx, cy - dy - ny)]
            else:  # finger or object at the frame edge
                border = int(rng.integers(4))
                r = rng.uniform(0.05, 0.12) * W
                t = rng.uniform(0.1, 0.9)
                cx, cy = [(t * W, 0), (W, t * H), (t * W, H), (0, t * H)][border]
                pts = [(cx + r * math.cos(u), cy + 1.6 * r * math.sin(u)) for u in np.linspace(0, 2 * math.pi, 16)]
            grey = int(rng.uniform(30, 200))
            d.polygon(pts, fill=grey)
            dmask.polygon(pts, fill=255)
        a = np.asarray(im, np.float32)
    return a, np.asarray(mask) > 127


def generate(rng, ex, par, fonts, defect=None, style=None, scale=1.0, type_=None):
    """One annotated photo: (image, ground truth). Quadrilaterals are in full-photo coordinates."""
    defect = defect or DEFECTS[rng.choice(len(DEFECTS), p=np.array(DEFECT_WEIGHTS) / sum(DEFECT_WEIGHTS))]
    style = style or STYLES[rng.choice(3, p=np.array(STYLE_WEIGHTS) / sum(STYLE_WEIGHTS))]
    hand = Hand(style, rng, ex, par, fonts)
    if type_ is None:
        type_ = "card" if defect == "sheet" else rng.choice(["card12", "card24", "list1", "list2"],
                                                               p=[0.27, 0.13, 0.38, 0.22])
        if type_ == "card":
            type_ = "card12" if rng.random() < 0.65 else "card24"
    if type_.startswith("card"):
        n = 12 if type_ == "card12" else 24
        words = list(mnemonic(rng.bytes(n * 4 // 3)))
        page, objects, cards = card_page(words, hand, rng, sheet=defect == "sheet")
        info = dict(type="card", columns=1 if n == 12 else 2, numbers=True, paper="card")
    else:
        ncol = 1 if type_ == "list1" else 2
        n = int(rng.choice([12, 15, 18, 21, 24])) if ncol == 1 else int(rng.choice([24, 12, 18]))
        if ncol == 1 and rng.random() < 0.5:
            n = 12
        words = list(mnemonic(rng.bytes(n * 4 // 3)))
        opts = dict(columns=ncol, numbers=bool(rng.random() < 0.5), paper=str(rng.choice(["plain", "ruled"])))
        page, objects, cards = list_page(words, hand, rng, opts)
        info = dict(type="list", **opts)
    Hm = framing(page, defect, rng, type_.startswith("card") and defect != "sheet")
    img, mask = photograph(page, Hm, defect, rng, scale)
    for o in objects:
        o["quad"] = [tuple(map(float, p)) for p in apply_homography(Hm, o["quad"])]
    for c in cards or []:
        c["corners"] = [tuple(map(float, p)) for p in apply_homography(Hm, c["corners"])]
    if mask is not None:  # objects on the page: words more than 25 % hidden are marked
        for o in objects:
            q = np.array(o["quad"]) * scale
            x0, y0 = np.floor(q.min(0)).astype(int)
            x1, y1 = np.ceil(q.max(0)).astype(int)
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, mask.shape[1]), min(y1, mask.shape[0])
            if x1 > x0 and y1 > y0 and mask[y0:y1, x0:x1].mean() > 0.25:
                o["hidden"] = True
    v = dict(info, words=words, n=n, rotation=0, style=style, defect=defect, objects=objects, cards=cards,
             font=os.path.basename(hand.font) if hand.font else "emnist")
    return img, v


# ---------- training targets ----------

def visible_part(q, W, H):
    q = np.asarray(q)
    return not (q[:, 0].max() < 0 or q[:, 0].min() > W or q[:, 1].max() < 0 or q[:, 1].min() > H)


def core(q, f_h=0.4, f_w=0.25):
    """Shrunk quadrilateral: central band (f_h of the height), ends pulled in by f_w heights."""
    q = np.asarray(q, float)
    a, b, c, d = q
    h = (np.linalg.norm(d - a) + np.linalg.norm(c - b)) / 2
    w = (np.linalg.norm(b - a) + np.linalg.norm(c - d)) / 2
    ux = ((b - a) + (c - d)) / 2
    ux /= max(1e-6, np.linalg.norm(ux))
    uy = ((d - a) + (c - b)) / 2
    uy /= max(1e-6, np.linalg.norm(uy))
    centre = q.mean(0)
    hw = max(w / 2 - f_w * h, min(w / 2, 0.15 * h))
    hh = f_h * h / 2
    return [centre - ux * hw - uy * hh, centre + ux * hw - uy * hh, centre + ux * hw + uy * hh,
            centre - ux * hw + uy * hh], h


def targets(v, scale_out, ignore_cut=True):
    """Target maps at the output resolution (OUT_SIZE):
    0 word core, 1 number core, 2 card light area, 3-6 corners (TL, TR, BR, BL, Gaussians),
    7 box height (output pixels x 8), 8 exclusion mask (255: not scored)."""
    W, H = OUT_SIZE
    ims = [Image.new("L", (W, H), 0) for _ in range(9)]
    dr = [ImageDraw.Draw(i) for i in ims]
    for o in v["objects"]:
        q = np.array(o["quad"]) * scale_out
        if not visible_part(q, W, H):
            continue
        k, h = core(q)
        pts = [tuple(p) for p in k]
        channel = 0 if o["category"] == "word" else 1
        if o.get("hidden"):
            dr[8].polygon([tuple(p) for p in q], fill=255)
            continue
        dr[channel].polygon(pts, fill=255)
        c = np.mean(k, 0)
        dr[channel].point(tuple(c), fill=255)
        dr[7].polygon(pts, fill=int(min(255, h * 8)))
        dr[7].point(tuple(c), fill=int(min(255, h * 8)))
    for c in v["cards"] or []:
        q = np.array(c["corners"]) * scale_out
        dr[2].polygon([tuple(p) for p in q], fill=255)
    y = np.stack([np.asarray(i) for i in ims], -1).copy()
    yy, xx = np.mgrid[0:H, 0:W]
    for c in v["cards"] or []:
        q = np.array(c["corners"]) * scale_out
        s = max(1.0, 0.012 * np.linalg.norm(q[2] - q[0]))
        for j in range(4):
            g = np.exp(-((xx - q[j, 0]) ** 2 + (yy - q[j, 1]) ** 2) / (2 * s * s))
            y[..., 3 + j] = np.maximum(y[..., 3 + j], (g * 255).astype(np.uint8))
    return y


ENV_VARIABLES = ("PAGES_REAL_STATS", "PAGES_WIDE_SPACING", "PAGES_RARE_FONTS", "PAGES_FIXED_NUMBER_BOXES", "PAGES_MORE_ROTATIONS", "PAGES_ALTERED_WORDS",
                 "PAGES_SHOW_THROUGH", "PAGES_MULTI_COLUMNS", "PAGES_OTHER_ASPECT", "PAGES_NO_RULED", "HALLER_CARD_TEMPLATES",
                 "HALLER_TEXT_LAYOUT")


def log_config(rng_seed, count, test, generator="handwriting"):
    srcs = [os.path.join(HERE, "handwriting.py"), G.__file__]
    if generator == "pages":
        srcs.append(os.path.join(HERE, "pages.py"))
        if os.environ.get("PAGES_EXTRAS"):   # signature of the first configuration unchanged without PAGES_EXTRAS
            srcs.append(os.path.join(HERE, "page_extras.py"))
    c = J.shard_config(generator, srcs, ENV_VARIABLES + tuple(k for k in os.environ if k.startswith("PAGES_")))
    c.update(rng_seed=rng_seed, count=count, test=bool(test), argv=sys.argv[1:])
    return c


def main():
    mode, output, count, rng_seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    test = "--test" in sys.argv
    opt = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None  # noqa: E731
    rng = np.random.default_rng(rng_seed)
    ex, par = G.load_emnist(train=not test)
    fonts = font_lists(test)
    if mode == "train":
        scale = 2 * NET_SIZE[0] / FRAME[0]
        X = np.zeros((count, NET_SIZE[1], NET_SIZE[0]), np.uint8)
        Y = np.zeros((count, OUT_SIZE[1], OUT_SIZE[0], 9), np.uint8)
        meta = []
        jw = J.LogWriter(output, log_config(rng_seed, count, test))
        for i in range(count):
            J.open_page("handwriting", i)
            img, v = generate(rng, ex, par, fonts, scale=scale)
            jw.write(JR.finish_page(v, FRAME))
            X[i] = np.asarray(img.reduce(2))
            Y[i] = targets(v, OUT_SIZE[0] / FRAME[0])
            meta.append(dict(style=v["style"], defect=v["defect"], type=v["type"], n=v["n"]))
        jw.close()
        np.savez_compressed(output, x=X, y=Y, meta=json.dumps(meta))
    else:
        os.makedirs(output, exist_ok=True)
        truth = {}
        jw = J.LogWriter(output, log_config(rng_seed, count, test))
        for i in range(count):
            J.open_page("handwriting", i)
            img, v = generate(rng, ex, par, fonts, defect=opt("--defect"), style=opt("--style"), type_=opt("--type"))
            name = f"det{rng_seed:03d}_{i:04d}.jpg"
            q = int(rng.integers(70, 95))
            J.record("jpeg_quality", q)
            J.record("image", name)
            jw.write(JR.finish_page(v, FRAME))
            img.save(os.path.join(output, name), quality=q)
            truth[name] = v
        jw.close()
        json.dump(truth, open(os.path.join(output, "ground_truth.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
