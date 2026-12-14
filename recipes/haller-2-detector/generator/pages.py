"""Annotated synthetic pages for the universal detector (cards of all kinds, lists on all supports).

Complements handwriting.py (reuses its handwriting, framing and camera simulation):
  - procedural cards: 12/18/20/24/25/33 slots, 1 to 3 columns, numbering by column or by
    row, printed numbers in various styles (1. 01 #1 1) circled, boxed, superscript), slots drawn as
    solid line, dotted line, dashed line, rectangle, grey background or no slot; dummy title and logo; white,
    cream, coloured, plastic or engraved metal material; partly filled card (12 words on 24 slots);
  - commercial card templates (HALLER_CARD_TEMPLATES, slots annotated in cases.json);
  - the SeedSigner card (template from emnist_text);
  - lists on various supports: plain, ruled, ruled with margin, Seyes, small squares, grid,
    millimetre, dot grid, notebook, Post-it, envelope, receipt, coloured or recycled paper,
    folded or crumpled paper, punched metal plate; 1 to 3 columns, written by column or by
    row, with or without numbers;
  - inks: ballpoint, felt-tip, pencil;
  - several documents in the field of view (another blank or filled card, another sheet).

Ground truth (in addition to that of handwriting): format (seedsigner, card, list), support, ink, template,
order (column, row), "number" objects with their value, number -> word links, cards with their
core; `ambiguous` if another document filled with a seed is in the field of view (no reliable reading expected).

Targets (page_targets): 0 word, 1 number, 2 card area, 3-6 corners, 7 height, 8 card core
(shrunk area, separates adjacent cards), 9 number-word link (band between the number and its word),
10 cut or hidden word (partly outside the frame, or covered by a finger, a pen, a glare, a hard shadow),
11 exclusion mask (word hidden at 90 % or more).

    python3 pages.py train OUTPUT.npz COUNT SEED [--test]
    python3 pages.py bench DIRECTORY COUNT SEED [--test] [--format F] [--support S] [--style S] [--defect D]
--test: handwriting, fonts, card templates and support families reserved for evaluation.
"""
import copy
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
import page_mix as HM  # noqa: E402  (Haller-2 page mix, inactive without PAGES_HALLER2=1; imported before handwriting and page_extras)
import handwriting as D  # noqa: E402
from handwriting import G, mnemonic  # noqa: E402
from handwriting import J, JR  # noqa: E402  (log of the drawn factors, without random draws)
import page_extras as V  # noqa: E402  (extra elements, inactive without PAGES_EXTRAS=1)
from fonts import load_font, print_font  # noqa: E402

DEFECTS = D.DEFECTS
DEFECT_WEIGHTS = list(D.DEFECT_WEIGHTS)
if os.environ.get("PAGES_MORE_ROTATIONS"):  # more flipped cards and strong rotations
    DEFECT_WEIGHTS[DEFECTS.index("rotation")] = 14
    DEFECT_WEIGHTS[DEFECTS.index("upside_down")] = 10
REAL_STATS = D.REAL_STATS   # PAGES_REAL_STATS=1: distributions measured on real photos
if REAL_STATS:   # real photos: tilt 0.8° [0-5.9]; a few strong and upside-down cases, in proportion
    DEFECT_WEIGHTS[DEFECTS.index("rotation")] = 4
    DEFECT_WEIGHTS[DEFECTS.index("upside_down")] = 5
    DEFECT_WEIGHTS[DEFECTS.index("far")] = 4
# Share of scenes with several documents. PAGES_OTHER_DOCUMENTS: other documents outside the "sheet" defect
# (0.08 by default); PAGES_CARD_SHEET: weight of the "sheet" defect (adjacent cards). Same random draws.
P_OTHER_DOCUMENTS = float(os.environ.get("PAGES_OTHER_DOCUMENTS", 0.08))
if os.environ.get("PAGES_CARD_SHEET"):
    DEFECT_WEIGHTS[DEFECTS.index("sheet")] = float(os.environ["PAGES_CARD_SHEET"])
if V.ORIENTATION:   # rotation sorting test: upside-down pages kept at P_UPSIDE_DOWN_DEVICE of the pages ("pi" variant)
    D.ORIENTATION = V.ORIENTATION
    D.P_UPSIDE_DOWN_KEPT = min(1.0, V.P_UPSIDE_DOWN_DEVICE * sum(DEFECT_WEIGHTS) / DEFECT_WEIGHTS[DEFECTS.index("upside_down")])
STYLES = D.STYLES
SEED_LENGTHS = (12, 15, 18, 21, 24)

# List supports. Families reserved for evaluation (never generated for training): dot grid,
# millimetre, envelope.
TRAIN_SUPPORTS = ["plain", "ruled", "ruled_margin", "seyes", "small_squares", "grid", "notebook", "postit",
                  "ticket", "coloured", "recycled", "folded", "crumpled", "metal"]
TRAIN_SUPPORT_WEIGHTS = [14, 10, 7, 9, 9, 5, 6, 5, 3, 4, 4, 5, 5, 2]
TEST_SUPPORTS = TRAIN_SUPPORTS + ["dotted", "millimetre", "envelope"]
TEST_SUPPORT_WEIGHTS = TRAIN_SUPPORT_WEIGHTS + [8, 5, 4]
# Comparable runs: ruled and squared supports removed from training (PAGES_NO_RULED=1)
RULED_SUPPORTS = ("ruled", "ruled_margin", "seyes", "small_squares", "grid", "notebook")
if os.environ.get("PAGES_NO_RULED"):
    TRAIN_SUPPORT_WEIGHTS = [0 if s in RULED_SUPPORTS else w for s, w in zip(TRAIN_SUPPORTS, TRAIN_SUPPORT_WEIGHTS)]
SUPPORT_CATEGORY = {"plain": "plain", "coloured": "plain", "recycled": "plain", "folded": "plain", "crumpled": "plain",
                     "ruled": "ruled", "ruled_margin": "ruled", "notebook": "ruled", "ticket": "other",
                     "seyes": "large squares", "small_squares": "small squares", "grid": "small squares",
                     "millimetre": "other", "dotted": "dotted", "postit": "other", "envelope": "other",
                     "metal": "other", "card": "card", "kraft": "other"}
INKS = ["ballpoint", "felt_tip", "pencil"]

PRINT_FONT_FILES = [f for f in map(print_font, (
    "dejavu/DejaVuSans.ttf", "dejavu/DejaVuSans-Bold.ttf", "dejavu/DejaVuSerif.ttf", "dejavu/DejaVuSerifCondensed.ttf",
    "liberation/LiberationSans-Bold.ttf", "liberation/LiberationSerif-Regular.ttf",
    "liberation/LiberationMono-Regular.ttf", "liberation/LiberationSansNarrow-Bold.ttf",
    "noto/NotoMono-Regular.ttf")) if os.path.exists(f)]
TITLE_WORDS = ["RECOVERY", "SEED", "PHRASE", "BACKUP", "WALLET", "WORDS", "SECRET", "MNEMONIC", "KEEP", "SAFE", "CARD",
              "SHEET", "BITCOIN", "VAULT", "COLD", "STORAGE", "NO", "DATE", "NAME", "PASSPHRASE", "FINGERPRINT"]

TEMPLATES = os.environ.get("HALLER_CARD_TEMPLATES", "")   # card templates: cases.json, printed.json, png/


def lum(rgb):
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


LINE_COLOURS = [(80, 120, 220), (150, 180, 230), (120, 120, 120), (170, 170, 170), (100, 180, 100),
                   (240, 150, 60), (150, 110, 200), (60, 60, 60), (110, 160, 210)]


def line_grey(rng, light_=False):
    c = LINE_COLOURS[rng.integers(len(LINE_COLOURS))]
    g = lum(c)
    return float(np.clip(g + (rng.uniform(10, 50) if light_ else rng.uniform(-20, 20)), 40, 225))


# ---------- ink ----------

class Ink:
    """Ink of a page: level, added thickness, texture (pencil), skips (ballpoint)."""
    def __init__(self, rng, kind=None):
        self.kind = kind or str(rng.choice(INKS, p=[0.6, 0.25, 0.15]))
        pale = kind is None and V.P_PALE and rng.random() < V.P_PALE
        if self.kind == "ballpoint":
            self.level, self.thick = rng.uniform(15, 75), int(rng.choice([-1, 0, 0, 0, 1]))
        elif self.kind == "felt_tip":
            self.level, self.thick = rng.uniform(5, 40), int(rng.choice([1, 1, 2]))
        else:
            self.level, self.thick = rng.uniform(85, 150), int(rng.choice([-1, 0, 0]))
        if pale:   # extra elements: very pale ink (light pencil, ballpoint running dry), contrast of 25 to 45 % of the paper
            self.level, self.thick = rng.uniform(130, 170), int(rng.choice([-1, 0]))
        if V.EXTRAS:
            J.record("pale_ink", bool(pale))
        J.record("ink_type", self.kind)
        J.record("page_ink_level", self.level)

    def put_ink(self, page, m, x, y, rng):
        m = np.asarray(m, np.float32) / 255
        h, w = m.shape
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(page.shape[1], x + w), min(page.shape[0], y + h)
        if x1 <= x0 or y1 <= y0:
            return
        sub = m[y0 - y:y1 - y, x0 - x:x1 - x]
        cover = 1 - sub
        if self.kind == "pencil":
            cover = cover * np.clip(rng.normal(0.85, 0.25, sub.shape), 0.2, 1)
        elif self.kind == "ballpoint" and rng.random() < 0.3:
            cover = cover * np.clip(rng.normal(1, 0.25, sub.shape), 0.4, 1)
        zone = page[y0:y1, x0:x1]
        page[y0:y1, x0:x1] = np.minimum(zone, zone * (1 - cover) + self.level * cover)


# PAGES_RELIABLE_TARGETS=1 (visual checks: about 3 % of pages had legible words without a target, about 1 % had pale
# real words without a target): (1) a word under a hard shadow remains a target (reduced contrast, not erased); under
# a glare, only a brightening that erases the ink hides it; (2) the box of a placed object follows its ink at a relative
# threshold (half of its contrast): a pale real word with no pixel below 128 is no longer placed without a target.
# Random draws unchanged: identical pages, only the targets change.
RELIABLE_TARGETS = bool(os.environ.get("PAGES_RELIABLE_TARGETS"))


def put_ink(page, m, x, y, ink, rng, objects, info):
    ink.put_ink(page, m, x, y, rng)
    threshold = 128
    if RELIABLE_TARGETS:
        mn = float(np.asarray(m).min())
        threshold = min(128.0, 255 - 0.5 * (255 - mn)) if mn < 230 else 128
    ys, xs = np.nonzero(np.asarray(m) < threshold)
    if len(xs) == 0:
        return None
    if info.get("category") == "word":
        JR.record_word(m)
    x0, x1, y0, y1 = x + xs.min(), x + xs.max() + 1, y + ys.min(), y + ys.max() + 1
    o = dict(info, quad=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    objects.append(o)
    return o


MIN_WORD_SHRINK = 0.6   # maximum reduction of the height of a word that is too long
MAX_LINE_STEP = 4.0   # step between written lines, at most 4 word heights


def write_word(hand, text, height, rng, maxw=None):
    m, base = hand.compose(text.upper() if hand.font is None else text, height, rng, hand.slope + rng.normal(0, 1))
    if maxw and m.shape[1] > maxw:
        # word too long for its space: written smaller, at most 0.6 times the height (real photos: relative word size
        # within a page >= 0.48, 0.7 % below 0.6), then narrower (narrower letters)
        f = maxw / m.shape[1]
        fh = max(f, MIN_WORD_SHRINK)
        m = np.asarray(Image.fromarray(m).resize((max(4, int(m.shape[1] * f)), max(5, int(m.shape[0] * fh)))))
        base = int(base * fh)
    return m, base


# ---------- word alterations ----------
# Partly pale words, skipping pen, large gap inside the word (the target box covers the whole word), word crossed out
# then rewritten to the right or above (only the rewritten word is a word; the crossed-out word is background). Draws
# specific to the generator: no red-team or test set is read.
# Letter contrast within a word: no letter below 70 % of the contrast of the darkest letter of its word. "pale"
# and "skip" multiply the ink of part of the word by a factor of at least MIN_CONTRAST (previously 0.15-0.4 for
# "pale", 0.3 for "skip").
MIN_CONTRAST = 0.7
ALTERATIONS = ["pale", "skip", "gap", "crossed_right", "crossed_above"]
ALTERATION_WEIGHTS = [3, 2, 2, 2, 2]
if V.P_REWRITES:   # extra elements: misspelt word crossed out then rewritten, scribble then rewritten, tick after the word
    ALTERATIONS += ["rewritten_typo", "scribble", "tick"]
    ALTERATION_WEIGHTS = [3, 2, 2, 1, 1, 2, 1, 1]
P_ALTERED = float(os.environ.get("PAGES_ALTERED_WORDS", 0))   # share of pages with 1 to 3 altered words
P_SHOW_THROUGH = float(os.environ.get("PAGES_SHOW_THROUGH", 0))     # share of lists with the back-side text visible through the paper
P_MULTI = float(os.environ.get("PAGES_MULTI_COLUMNS", 0))     # share of lists written in 3 to 6 columns
_bip39 = []


def bip39():
    if not _bip39:
        _bip39.extend(open(os.path.join(HERE, "data", "bip39_english.txt")).read().split())
    return _bip39


def draw_alterations(rng, n):
    """{position: alteration} of a page (empty for most pages)."""
    if n <= 0 or rng.random() >= P_ALTERED:
        return {}
    ks = rng.choice(n, int(rng.integers(1, 4)), replace=False)
    p = np.array(ALTERATION_WEIGHTS, float)
    return {int(k): str(rng.choice(ALTERATIONS, p=p / p.sum())) for k in ks}


def cross_out(m, rng, dense=False):
    """Crossed-out word: one or two lines, a zigzag scribble or a cross; dense: tight scribble that
    covers the word (illegible ink mass)."""
    im = Image.fromarray(np.asarray(m, np.uint8).copy())
    d = ImageDraw.Draw(im)
    h, w = m.shape
    ep = max(2, int(h * rng.uniform(0.06, 0.13)))
    kind = rng.choice(["stroke", "stroke", "zigzag", "cross"]) if not dense else "mass"
    if kind == "stroke":
        for _ in range(int(rng.integers(1, 3))):
            ya = h * rng.uniform(0.35, 0.7)
            d.line([(0, ya + rng.normal(0, h * 0.06)), (w, ya + rng.normal(0, h * 0.06))], fill=0, width=ep)
    elif kind == "zigzag":
        pts, x = [], 0.0
        while x < w:
            pts.append((x, h * rng.uniform(0.2, 0.8)))
            x += h * rng.uniform(0.15, 0.4)
        d.line(pts, fill=0, width=ep)
    elif kind == "cross":
        d.line([(0, h * 0.2), (w, h * 0.85)], fill=0, width=ep)
        d.line([(0, h * 0.85), (w, h * 0.2)], fill=0, width=ep)
    else:   # mass: tight loops over the whole word height
        pts, x = [], 0.0
        while x < w:
            pts.append((x, h * rng.uniform(0.15, 0.35)))
            x += h * rng.uniform(0.08, 0.18)
            pts.append((x, h * rng.uniform(0.65, 0.85)))
            x += h * rng.uniform(0.08, 0.18)
        d.line(pts, fill=0, width=max(1, int(ep * 0.7)))
    return np.asarray(im)


def misspelt(word, rng):
    """Misspelt word (one letter replaced, omitted or doubled), before being crossed out and rewritten correctly."""
    i = int(rng.integers(len(word)))
    k = rng.random()
    if k < 0.4 or len(word) < 4:
        f = word[:i] + "abcdefghijklmnopqrstuvwxyz"[int(rng.integers(26))] + word[i + 1:]
    elif k < 0.7:
        f = word[:i] + word[i + 1:]
    else:
        f = word[:i] + word[i] + word[i:]
    return f if f != word else word[::-1]


def tick(height, rng, ep):
    """Handwritten tick mark (✓), image with paper at 255."""
    h = int(height * rng.uniform(0.6, 0.9))
    w = int(h * rng.uniform(0.7, 1.0))
    im = Image.new("L", (w + 2 * ep, h + 2 * ep), 255)
    ImageDraw.Draw(im).line([(ep, h * 0.55), (w * 0.38, h), (w, ep)], fill=0, width=ep, joint="curve")
    return np.asarray(im)


def alter(m, kind, height, rng, separated=True):
    """(drawn image, box image) of a partly pale word, a skipping pen or spaced letters."""
    m = np.asarray(m, np.float32)
    h, w = m.shape
    if kind == "gap":
        ink = (255 - m).sum(0)
        lo, hi = int(0.3 * w), max(int(0.3 * w) + 1, int(0.7 * w))
        cut = lo + int(np.argmin(ink[lo:hi]))
        # realistic gap inside a word, never wider than between two words: separated capitals up to
        # ~0.5 letter height; joined handwriting or lowercase, a simple pen lift (0.05-0.15)
        # (former range 1.0-2.2: word split in two, unrealistic)
        e = rng.uniform(0.25, 0.5) if separated else rng.uniform(0.05, 0.15)
        J.append_value("altered_gap_h", e)
        gap = np.full((h, max(1, int(height * e))), 255, np.float32)
        m = np.concatenate([m[:, :cut], gap, m[:, cut:]], 1)
        # the inserted gap adds to the natural spacing: total capped at 0.75 height
        m = D.limit_gaps(m, 0.75 if separated else D.MAX_GAP).astype(np.float32)
        return m, m
    box = m.copy()
    if kind == "pale":
        span = int(w * rng.uniform(0.25, 0.5))
        side = rng.choice(["start", "end", "end", "both"])
        g = rng.uniform(MIN_CONTRAST, 0.9)
        alter.min_contrast = float(g)   # stored in the word ground truth (min_contrast), read by the letter-contrast audit
        zones = {"start": [(0, span)], "end": [(w - span, w)], "both": [(0, span // 2), (w - span // 2, w)]}[side]
        for a, b in zones:
            m[:, a:b] = 255 - (255 - m[:, a:b]) * g
    else:  # skip: bands without ink, uneven ink
        for _ in range(int(rng.integers(2, 5))):
            x = int(rng.uniform(0, w))
            m[:, x:x + max(2, int(height * rng.uniform(0.04, 0.12)))] = 255
        m = 255 - (255 - m) * np.clip(rng.normal(0.8, 0.2, (1, w)), MIN_CONTRAST, 1)
    return m, box


def place_word(a, hand, word, height, x, yb, ink, rng, objects, info, maxw=None, alt=None, rot=0.0):
    """Writes `word` on baseline yb starting at x (altered according to `alt`); returns the legible word object or None."""
    m, base = write_word(hand, word, height, rng, maxw=maxw)
    if rot:
        m = np.asarray(Image.fromarray(m).rotate(rot, expand=False, fillcolor=255))
    if alt in ("pale", "skip", "gap"):
        m, box = alter(m, alt, height, rng, separated=getattr(hand, "style", "") == "capitals")
        ink.put_ink(a, m, x, int(yb - base), rng)
        ys, xs = np.nonzero(box < 128)
        if len(xs) == 0:
            return None
        JR.record_word(m)
        y = int(yb - base)
        o = dict(info, alteration=alt, quad=[(x + xs.min(), y + ys.min()), (x + xs.max() + 1, y + ys.min()),
                                              (x + xs.max() + 1, y + ys.max() + 1), (x + xs.min(), y + ys.max() + 1)])
        if alt == "pale":
            o["min_contrast"] = round(alter.min_contrast, 3)
        objects.append(o)
        return o
    if alt == "tick":
        o = put_ink(a, m, x, int(yb - base), ink, rng, objects, dict(info, alteration=alt))
        mc = tick(height, rng, max(2, int(height * rng.uniform(0.06, 0.1))))
        xc = x + m.shape[1] + int(height * rng.uniform(0.2, 0.6))
        ink.put_ink(a, mc, xc, int(yb - mc.shape[0] + height * 0.05), rng)
        return o
    if alt in ("crossed_right", "crossed_above", "rewritten_typo", "scribble"):
        wrong = word
        if alt == "rewritten_typo":
            wrong = misspelt(word, rng)
        while wrong == word:
            wrong = bip39()[int(rng.integers(2048))]
        mf, bf = write_word(hand, wrong, height * rng.uniform(0.85, 1.0), rng)
        mf = cross_out(mf, rng, dense=alt == "scribble")
        if alt in ("rewritten_typo", "scribble"):   # same placement as crossed_right (rewritten to the right)
            alt_extra, alt = alt, "crossed_right"
        else:
            alt_extra = alt
        if alt == "crossed_right":
            g = rng.uniform(0.3, 0.9)
            J.append_value("crossed_word_gap_h", g)
            gap = int(height * g)
            if maxw and 1.3 * maxw / (mf.shape[1] + gap + m.shape[1]) < MIN_WORD_SHRINK:
                alt = "crossed_above"   # no room on the right without writing tiny: rewritten above
        if alt == "crossed_right":
            if maxw and mf.shape[1] + gap + m.shape[1] > 1.3 * maxw:
                f = 1.3 * maxw / (mf.shape[1] + gap + m.shape[1])
                mf = np.asarray(Image.fromarray(mf).resize((max(4, int(mf.shape[1] * f)), max(5, int(mf.shape[0] * f)))))
                m = np.asarray(Image.fromarray(m).resize((max(4, int(m.shape[1] * f)), max(5, int(m.shape[0] * f)))))
                bf, base, gap = int(bf * f), int(base * f), int(gap * f)
            ink.put_ink(a, mf, x, int(yb - bf), rng)
            record_crossed(objects, mf, x, int(yb - bf), info)
            return put_ink(a, m, x + mf.shape[1] + gap, int(yb - base), ink, rng, objects,
                         dict(info, alteration=alt_extra if alt_extra != "crossed_above" else alt))
        ink.put_ink(a, mf, x, int(yb - bf), rng)
        record_crossed(objects, mf, x, int(yb - bf), info)
        s = rng.uniform(0.6, 0.85)
        m = np.asarray(Image.fromarray(m).resize((max(4, int(m.shape[1] * s)), max(5, int(m.shape[0] * s)))))
        y2 = yb - height * rng.uniform(0.85, 1.15)
        x2 = x + int(rng.uniform(0, 0.3) * mf.shape[1])
        return put_ink(a, m, x2, int(y2 - base * s), ink, rng, objects, dict(info, alteration=alt))
    return put_ink(a, m, x, int(yb - base), ink, rng, objects, info)


def record_crossed(objects, mf, x, y, info):
    """Extra elements: box of the crossed-out word (strokes included), class crossed (target of the "crossed" channel)."""
    if not V.EXTRAS:
        return
    q = V.ink_box(mf, x, y)
    if q:
        objects.append(dict(category="crossed", k=info.get("k"), quad=q))


def show_through(a, hand, rng):
    """Back-side text seen through the paper: words written on the back (mirrored, sometimes flipped), pale, blurred."""
    H, W = a.shape
    back_side = np.full((H, W), 255, np.float32)
    height = rng.uniform(0.03, 0.06) * W
    ncol = int(rng.integers(1, 3))
    y = rng.uniform(0.05, 0.5) * H
    while y < H - height:
        for c in range(ncol):
            if rng.random() < 0.85:
                m, base = write_word(hand, bip39()[int(rng.integers(2048))], height, rng)
                x = int(rng.uniform(0.05, 0.1) * W + c * W / ncol)
                Ink(rng, "ballpoint").put_ink(back_side, m, x, int(y - base), rng)
        y += height * rng.uniform(1.5, 2.2)
    back_side = back_side[:, ::-1] if rng.random() < 0.6 else back_side[::-1]
    im = Image.fromarray(back_side.astype(np.uint8)).filter(ImageFilter.GaussianBlur(rng.uniform(0.8, 3.0)))
    cover = (255 - np.asarray(im, np.float32)) / 255 * rng.uniform(0.12, 0.35)
    return a * (1 - cover)


# ---------- printed text ----------

# PAGES_PRINTED_FORMS=p: share of lists written below a dense printed form (header, instruction paragraphs, table), each
# printed line recorded (target "text outside the list", background for "word"). PAGES_PRINTED_FORMS_HELD_OUT=1: fonts and
# vocabulary reserved for the held-out tuning set of printed forms (never seen in training, which uses the other
# half).
P_FORM = float(os.environ.get("PAGES_PRINTED_FORMS", 0))
FORM_HELD_OUT = bool(os.environ.get("PAGES_PRINTED_FORMS_HELD_OUT"))
FORM_VOCABULARY = ("wallet seed phrase recovery backup words never share store safe place write down order each "
               "word device hardware passphrase optional account number date signature keep copy fire water "
               "proof location trusted person instructions step check verify fingerprint master key index "
               "derivation path bitcoin network private public address sheet card print fill complete below "
               "above column row total share threshold secret dice roll result table notes important warning "
               "anyone who has access can steal your funds do not photograph type into computer phone").split()


def dense_form(a, rng, W, H, mm, info):
    """Dense printed block at the top of the page: bold title, 2 to 6 paragraphs of 1 to 4 lines, optional table;
    printed lines recorded in info['printed_lines']; returns the y where the list may start."""
    from variety import journal as J
    fonts = PRINT_FONT_FILES[1::2] if FORM_HELD_OUT else PRINT_FONT_FILES[0::2]
    vocab = FORM_VOCABULARY[1::2] if FORM_HELD_OUT else FORM_VOCABULARY[0::2]
    bip = bip39()
    print_level = rng.uniform(25, 120)
    x0 = rng.uniform(0.04, 0.1) * W
    y = rng.uniform(0.03, 0.06) * H

    def text_of_line(n):
        return " ".join(str(rng.choice(vocab)) if rng.random() < 0.85 else bip[int(rng.integers(2048))]
                        for _ in range(n)).capitalize()

    def place_line(t, size, font, bold=False, x=None):
        m, _ = printed_text(t, size, font, bold)
        if m.shape[1] > 0.9 * W:
            m = m[:, : int(0.9 * W)]
        q = print_text(a, m, int(x if x is not None else x0), int(y), print_level)
        if q:
            info.setdefault("printed_lines", []).append(q)
        return m.shape[0]
    font = str(rng.choice(fonts))
    y += place_line(text_of_line(int(rng.integers(2, 5))).upper(), rng.uniform(4.5, 7) * mm, font, bold=True) + 2 * mm
    size = rng.uniform(2.2, 3.4) * mm
    for _ in range(int(rng.integers(2, 7))):
        for _ in range(int(rng.integers(1, 5))):
            if y > 0.5 * H:
                break
            y += place_line(text_of_line(int(0.85 * W / (size * 2.8))), size, font) * 0.85
        y += rng.uniform(1, 3) * mm
    if rng.random() < 0.4 and y < 0.45 * H:   # table with printed headers
        nc, nr = int(rng.integers(2, 5)), int(rng.integers(2, 5))
        cw, rh = 0.85 * W / nc, rng.uniform(6, 9) * mm
        for r in range(nr + 1):
            stroke(a, (x0, y + r * rh), (x0 + nc * cw, y + r * rh), print_level + 60, 1)
        for c in range(nc + 1):
            stroke(a, (x0 + c * cw, y), (x0 + c * cw, y + nr * rh), print_level + 60, 1)
        for c in range(nc):
            yy = y
            y = yy + 1.5 * mm
            place_line(str(rng.choice(vocab)).upper(), size, font, x=x0 + c * cw + 1.5 * mm)
            y = yy
        y += nr * rh
    J.record("dense_form", 1)
    return y + rng.uniform(4, 8) * mm


def printed_text(txt, size, font=None, bold=False):
    f = load_font(font or PRINT_FONT_FILES[0], max(6, int(size)))
    bb = f.getbbox(txt, anchor="ls")
    W, H = bb[2] - bb[0] + 4, int(size * 1.6)
    im = Image.new("L", (W, H), 255)
    ImageDraw.Draw(im).text((2 - bb[0], int(size * 1.2)), txt, font=f, fill=0, anchor="ls")
    if bold:
        im = im.filter(ImageFilter.MinFilter(3))
    return np.asarray(im), int(size * 1.2)


def print_text(page, m, x, y, level=30.0):
    G.apply_ink(page, m, x, y, level)
    ys, xs = np.nonzero(np.asarray(m) < 128)
    if len(xs) == 0:
        return None
    return [(x + xs.min(), y + ys.min()), (x + xs.max() + 1, y + ys.min()), (x + xs.max() + 1, y + ys.max() + 1),
            (x + xs.min(), y + ys.max() + 1)]


def stroke(page, p0, p1, grey, ep=2, style="solid", period=10):
    im = Image.fromarray(np.clip(page, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    if style == "solid":
        d.line([p0, p1], fill=int(grey), width=max(1, int(ep)))
    else:
        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        n = max(1, int(L / period))
        on = 0.25 if style == "dotted" else 0.6
        for i in range(n):
            a, b = i / n, (i + on) / n
            q0 = (p0[0] + a * (p1[0] - p0[0]), p0[1] + a * (p1[1] - p0[1]))
            q1 = (p0[0] + b * (p1[0] - p0[0]), p0[1] + b * (p1[1] - p0[1]))
            if style == "dotted":
                r = max(1, ep * 0.7)
                d.ellipse([q0[0] - r, q0[1] - r, q0[0] + r, q0[1] + r], fill=int(grey))
            else:
                d.line([q0, q1], fill=int(grey), width=max(1, int(ep)))
    page[:] = np.asarray(im, np.float32)


def rect(page, box, grey, ep=2, background=None, corner_radius=0):
    im = Image.fromarray(np.clip(page, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    if corner_radius:
        d.rounded_rectangle(box, radius=corner_radius, outline=int(grey), width=max(1, int(ep)),
                            fill=None if background is None else int(background))
    else:
        d.rectangle(box, outline=int(grey), width=max(1, int(ep)), fill=None if background is None else int(background))
    page[:] = np.asarray(im, np.float32)


def logo(page, rng, cx, cy, r, grey):
    im = Image.fromarray(np.clip(page, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    k = int(rng.integers(4))
    if k == 0:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=int(grey), width=max(2, int(r / 6)))
    elif k == 1:
        d.regular_polygon((cx, cy, r), int(rng.integers(3, 8)), rotation=float(rng.uniform(0, 60)), fill=int(grey))
    elif k == 2:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=int(grey))
        d.ellipse([cx - r / 2, cy - r / 2, cx + r / 2, cy + r / 2], fill=255)
    else:
        for i in range(3):
            d.rectangle([cx - r + i * r * 0.7, cy - r, cx - r + i * r * 0.7 + r * 0.45, cy + r], fill=int(grey))
    page[:] = np.asarray(im, np.float32)


# ---------- paper ----------

def paper(rng, W, H, kind):
    """Page background: (float array, paper tone)."""
    if kind == "coloured":
        tone = rng.uniform(150, 225)
    elif kind in ("recycled", "envelope"):
        tone = rng.uniform(170, 215)
    elif kind == "kraft":   # page mix: kraft paper (brown, darker than recycled paper)
        tone = rng.uniform(115, 175)
    elif kind == "postit":
        tone = lum((250, 240, 120)) + rng.uniform(-25, 5)
    elif kind == "metal":
        tone = rng.uniform(120, 190)
    elif kind == "ticket":
        tone = rng.uniform(215, 245)
    else:
        tone = rng.uniform(200, 245)
    a = np.full((H, W), tone, np.float32)
    if kind in ("recycled", "envelope", "kraft"):  # fibres and grain
        a += rng.normal(0, rng.uniform(3, 8), (H, W))
        for _ in range(int(rng.integers(50, 300))):
            x, y = rng.uniform(0, W), rng.uniform(0, H)
            a[int(y) % H, int(x) % W] -= rng.uniform(20, 80)
    if kind == "metal":  # brushed
        a += np.repeat(rng.normal(0, rng.uniform(4, 12), (H, 1)), W, 1)
        a += rng.normal(0, 4, (H, W))
    return a, tone


def fold_or_crumple(a, rng, kind):
    H, W = a.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if kind == "folded":
        for _ in range(int(rng.integers(1, 3))):
            t = rng.uniform(0, math.pi)
            c = (rng.uniform(0.3, 0.7) * W, rng.uniform(0.3, 0.7) * H)
            dist = (xx - c[0]) * math.cos(t) + (yy - c[1]) * math.sin(t)
            a *= np.where(dist > 0, rng.uniform(0.82, 0.97), 1.0)
            a -= rng.uniform(15, 50) * np.exp(-dist ** 2 / (2 * rng.uniform(1.5, 4) ** 2))
    else:  # crumpled: shading from a smooth field
        cell = rng.uniform(60, 140)
        f = rng.normal(0, 1, (int(H / cell) + 2, int(W / cell) + 2))
        f = np.asarray(Image.fromarray(((f - f.min()) / (np.ptp(f) + 1e-6) * 255).astype(np.uint8))
                       .resize((W, H), Image.BICUBIC), np.float32) / 255
        gy, gx = np.gradient(f)
        a *= 1 + np.clip(rng.uniform(0.15, 0.4) * cell * (gx + gy), -0.3, 0.2)
    return a


# ---------- list supports ----------

def list_support(rng, kind):
    """Blank page of a support: (array, dict(line spacing in px or None, y of the first line, left margin,
    page size))."""
    mm = G.PAGE[0] / 148
    W, H = G.PAGE
    if kind == "postit":
        W = H = int(76 * mm * rng.uniform(0.9, 1.3))
    elif kind == "ticket":
        W, H = int(rng.uniform(58, 80) * mm), int(rng.uniform(150, 260) * mm)
    elif kind in ("envelope", "kraft"):
        W, H = int(rng.uniform(160, 230) * mm), int(rng.uniform(110, 160) * mm)
        if kind == "kraft":   # page mix: kraft sheet in portrait (the framing assumes a portrait page)
            W, H = H, W
    elif kind == "notebook":
        W, H = int(rng.uniform(90, 148) * mm), int(rng.uniform(140, 210) * mm)
    elif kind == "metal":
        W, H = int(rng.uniform(60, 100) * mm), int(rng.uniform(80, 180) * mm)
    a, tone = paper(rng, W, H, kind if kind in ("coloured", "recycled", "postit", "envelope", "ticket", "metal", "kraft")
                    else "")
    info = dict(step=None, y0=rng.uniform(0.06, 0.16) * H, margin=None, W=W, H=H, tone=tone)
    gl = line_grey(rng)
    ep = int(rng.choice([1, 1, 2, 2, 3]))
    if kind in ("ruled", "ruled_margin", "notebook"):
        step = rng.uniform(7, 10) * mm if kind != "notebook" else rng.uniform(5.5, 8) * mm
        y0 = rng.uniform(0.04, 0.12) * H
        for y in np.arange(y0, H, step):
            stroke(a, (0, y), (W, y), gl, ep)
        info.update(step=step, y0=y0)
        if kind == "ruled_margin" or (kind == "notebook" and rng.random() < 0.4):
            xm = rng.uniform(0.08, 0.16) * W
            stroke(a, (xm, 0), (xm, H), lum((220, 70, 70)) + rng.uniform(-20, 30), ep + 1)
            info["margin"] = xm
        if kind == "notebook":  # spiral or holes
            side_ = rng.random() < 0.5
            for t in np.arange(rng.uniform(5, 10) * mm, (H if side_ else W), rng.uniform(6, 9) * mm):
                r = rng.uniform(1.5, 2.5) * mm
                cx, cy = (rng.uniform(4, 7) * mm, t) if side_ else (t, rng.uniform(4, 7) * mm)
                rect(a, [cx - r, cy - r, cx + r, cy + r], rng.uniform(10, 60), 1, background=rng.uniform(10, 80), corner_radius=int(r))
    elif kind == "seyes":
        step = 8 * mm * rng.uniform(0.9, 1.1)
        y0 = rng.uniform(0.04, 0.1) * H
        fine_grey = line_grey(rng, light_=True)
        for y in np.arange(y0, H, step / 4):
            major = abs(((y - y0) / step) - round((y - y0) / step)) < 1e-3
            stroke(a, (0, y), (W, y), gl if major else fine_grey, ep if major else 1)
        xm = rng.uniform(0.12, 0.2) * W
        for x in np.arange(xm, W, step):
            stroke(a, (x, 0), (x, H), gl, 1)
        stroke(a, (xm, 0), (xm, H), lum((220, 70, 70)) + rng.uniform(-20, 30), ep + 1)
        info.update(step=step, y0=y0, margin=xm)
    elif kind in ("small_squares", "grid", "millimetre"):
        step = {"small_squares": 5, "grid": rng.uniform(4, 10), "millimetre": 1}[kind] * mm * rng.uniform(0.95, 1.05)
        if kind == "millimetre":
            gl = lum([(240, 150, 60), (100, 180, 100), (80, 120, 220)][rng.integers(3)])
        x0, y0 = rng.uniform(0, step), rng.uniform(0, step)
        for i, y in enumerate(np.arange(y0, H, step)):
            strong_line = kind == "millimetre" and i % 5 == 0
            stroke(a, (0, y), (W, y), gl - (30 if strong_line else 0) + (25 if kind == "millimetre" and not strong_line else 0),
                  2 if strong_line else 1)
        for i, x in enumerate(np.arange(x0, W, step)):
            strong_line = kind == "millimetre" and i % 5 == 0
            stroke(a, (x, 0), (x, H), gl - (30 if strong_line else 0) + (25 if kind == "millimetre" and not strong_line else 0),
                  2 if strong_line else 1)
        info.update(step=step * (1 if kind != "millimetre" else 5) * (2 if kind == "small_squares" else 1), y0=y0)
        if kind == "grid" and step < 6 * mm:
            info["step"] = 2 * step
    elif kind == "dotted":
        step = rng.uniform(4, 6) * mm
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        r = rng.uniform(0.6, 1.4) * mm / 2
        for y in np.arange(rng.uniform(0, step), H, step):
            for x in np.arange(rng.uniform(0, step), W, step):
                d.ellipse([x - r, y - r, x + r, y + r], fill=int(gl))
        a = np.asarray(im, np.float32).copy()
        info.update(step=2 * step, y0=step)
    elif kind == "ticket":  # printed receipt text at the top
        y = 5 * mm
        for _ in range(int(rng.integers(3, 8))):
            t = " ".join(str(rng.choice(TITLE_WORDS)) for _ in range(int(rng.integers(1, 4))))
            m, _ = printed_text(t, rng.uniform(2.2, 3.2) * mm, PRINT_FONT_FILES[-1])
            q = print_text(a, m, int(rng.uniform(2, 8) * mm), int(y), rng.uniform(80, 150))
            if V.EXTRAS and q:
                info.setdefault("printed_lines", []).append(q)
            y += rng.uniform(4, 5) * mm
        info["y0"] = y + 5 * mm
    elif kind == "envelope":  # diagonal flap
        g = tone - rng.uniform(15, 35)
        stroke(a, (0, 0), (W / 2, H * rng.uniform(0.35, 0.5)), g, 2)
        stroke(a, (W, 0), (W / 2, H * rng.uniform(0.35, 0.5)), g, 2)
        info["y0"] = rng.uniform(0.15, 0.4) * H
    if kind not in ("metal", "postit", "ticket", "envelope", "notebook") and P_FORM and rng.random() < P_FORM:
        info["y0"] = max(info["y0"], dense_form(a, rng, W, H, mm, info))   # dense printed form above the list
        if info.get("step"):   # ruled page: the list resumes on the line following the block
            info["y0"] = info["y0"] + (-(info["y0"]) % info["step"])
    if kind in ("folded", "crumpled"):
        a = fold_or_crumple(a, rng, kind)
    return a, info


# ---------- traced handwritten numbers ----------
# Digits traced as strokes, with shape variants common on real lists: "1" with a short or long flag
# (continental), with or without a foot; "7" crossed or not; "4" open or closed; "9" with a straight or curved
# tail (like a g); "2" with a loop; control points randomly perturbed. Coordinates (x, y) in a cell of
# width ~0.6 and height 1, y pointing up.
P_TRACED_NUMBERS = float(os.environ.get("PAGES_TRACED_NUMBERS", 0))   # share of numbered lists whose numbers are traced
P_TIGHT = float(os.environ.get("PAGES_TIGHT_LISTS", 0))     # share of multi-column lists written tightly


def _arc(cx, cy, rx, ry, a0, a1, n=10):
    return [(cx + rx * math.cos(math.radians(a)), cy + ry * math.sin(math.radians(a)))
            for a in np.linspace(a0, a1, n)]


def digit_strokes(c, rng):
    """Strokes (lists of points) of digit c, random variant."""
    v = rng.random()
    if c == "0":
        return [_arc(0.3, 0.5, 0.28, 0.5, 90, 450, 18)]
    if c == "1":
        strokes = [[(0.32, 1.0), (0.32, 0.0)]]
        if v < 0.35:
            strokes.append([(0.32, 1.0), (0.05, 0.62)])            # long flag (continental)
        elif v < 0.8:
            strokes.append([(0.32, 1.0), (0.12, 0.82)])            # short flag
        if rng.random() < 0.25:
            strokes.append([(0.12, 0.0), (0.52, 0.0)])             # foot
        return strokes
    if c == "2":
        height = _arc(0.3, 0.72, 0.27, 0.28, 160, -20, 10)
        bottom = [height[-1], (0.02, 0.0), (0.58, 0.02)]
        if v < 0.3:  # loop at the bottom left
            bottom = [height[-1], (0.08, 0.05)] + _arc(0.12, 0.08, 0.08, 0.08, 270, 90, 6) + [(0.58, 0.02)]
        return [height + bottom[1:]]
    if c == "3":
        return [_arc(0.28, 0.75, 0.26, 0.25, 150, -90, 10) + _arc(0.28, 0.25, 0.3, 0.25, 90, -150, 10)]
    if c == "4":
        if v < 0.5:  # closed
            return [[(0.42, 0.0), (0.42, 1.0), (0.0, 0.32), (0.6, 0.32)]]
        return [[(0.12, 1.0), (0.05, 0.38), (0.6, 0.38)], [(0.45, 0.75), (0.45, 0.0)]]
    if c == "5":
        return [[(0.55, 1.0), (0.1, 1.0), (0.06, 0.58)] + _arc(0.28, 0.3, 0.3, 0.3, 120, -150, 12)]
    if c == "6":
        return [[(0.5, 1.0), (0.18, 0.6)] + _arc(0.3, 0.28, 0.27, 0.28, 180, 540, 16)]
    if c == "7":
        strokes = [[(0.0, 0.95), (0.6, 1.0), (0.2, 0.0)]]
        if v < 0.45:
            strokes.append([(0.15, 0.5), (0.55, 0.52)])            # bar
        return strokes
    if c == "8":
        return [_arc(0.3, 0.75, 0.22, 0.25, -90, 270, 14), _arc(0.3, 0.25, 0.28, 0.25, 90, 450, 14)]
    if c == "9":
        loop = _arc(0.3, 0.7, 0.26, 0.3, 0, 360, 14)
        if v < 0.45:  # curved tail (like a g)
            queue = [(0.56, 0.7), (0.52, 0.2)] + _arc(0.32, 0.15, 0.22, 0.17, 0, -160, 8)
        else:
            queue = [(0.56, 0.7), (0.46, 0.0)]
        return [loop, queue]
    return []


def trace_number(text, height, rng, thick=0, slope=0.0):
    """Image (paper 255) and baseline of the traced number `text` (digits, ".", ")", ":", "-", "#")."""
    hc = height * rng.uniform(0.85, 1.3)
    avail_w = rng.uniform(0.75, 1.1)
    stroke = max(1, int(round(hc * rng.uniform(0.06, 0.11)))) + max(0, thick)
    step = hc * rng.uniform(0.55, 0.85) * avail_w
    W, H = int(step * (len(text) + 1) + 2 * stroke + 4), int(hc * 1.5 + 2 * stroke)
    base = int(hc * 1.2 + stroke)
    im = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(im)
    x = stroke + 2
    jit = 0.06
    for ch in text:
        if ch.isdigit():
            for t in digit_strokes(ch, rng):
                pts = [(x + (px + rng.normal(0, jit) * 0.5) * hc * avail_w, base - (py + rng.normal(0, jit) * 0.5) * hc)
                       for px, py in t]
                d.line(pts, fill=0, width=stroke, joint="curve")
            x += step + rng.uniform(-0.05, 0.12) * hc
        elif ch in ".:":
            r = max(1, stroke // 2 + 1)
            for yy in ([0.05] if ch == "." else [0.05, 0.5]):
                d.ellipse((x, base - yy * hc - r, x + 2 * r, base - yy * hc + r), fill=0)
            x += 0.35 * hc
        elif ch == ")":
            d.line(_arc(x, base - 0.5 * hc, 0.18 * hc, 0.55 * hc, -80, 80, 8), fill=0, width=stroke)
            x += 0.35 * hc
        elif ch == "-":
            d.line([(x, base - 0.45 * hc), (x + 0.35 * hc, base - 0.45 * hc)], fill=0, width=stroke)
            x += 0.5 * hc
        elif ch == "#":
            for k in (0.2, 0.45):
                d.line([(x + k * hc, base), (x + (k + 0.1) * hc, base - hc)], fill=0, width=stroke)
            for k in (0.3, 0.7):
                d.line([(x, base - k * hc), (x + 0.65 * hc, base - k * hc)], fill=0, width=stroke)
            x += 0.8 * hc
        else:
            x += 0.4 * hc
    bb = Image.eval(im, lambda v: 255 - v).getbbox()
    if bb:
        im = im.crop((0, 0, min(W, bb[2] + stroke), H))
    sl = math.tan(math.radians(slope))
    if abs(sl) > 1e-3:
        margin = int(abs(sl) * H) + 2
        im2 = Image.new("L", (im.width + 2 * margin, H), 255)
        im2.paste(im, (margin, 0))
        im = im2.transform(im2.size, Image.AFFINE, (1, sl, -sl * base, 0, 1, 0), Image.BILINEAR, fillcolor=255)
    return np.asarray(im), base


def write_list(words, hand, ink, rng, kind, order=None, ncol=None, numbers=None):
    a, inf = list_support(rng, kind)
    W, H = inf["W"], inf["H"]
    n = len(words)
    if ncol is None:
        if rng.random() < P_MULTI:  # grid of 3 to 6 columns
            ncol = int(rng.choice([3, 4, 6], p=[0.5, 0.35, 0.15]))
            if ncol == 6 and n % 6:
                ncol = 4
        else:
            ncol = int(rng.choice([1, 2, 3], p=[0.55, 0.38, 0.07]))
        if W < 0.75 * H and n >= 18 and ncol == 1 and kind in ("postit", "ticket"):
            ncol = 2
    if os.environ.get("PAGES_COLUMNS"):            # benches: imposed number of columns
        ncol = int(os.environ["PAGES_COLUMNS"])
    ncol = min(ncol, 6)
    if numbers is None:
        numbers = bool(rng.random() < (0.5 if REAL_STATS else 0.6)) if not os.environ.get("PAGES_ALWAYS_NUMBERED") else True
    if order is None:
        p_row = (0.6 if numbers else 0.45) if ncol >= 3 else (0.45 if numbers else 0.2)
        order = "row" if ncol > 1 and rng.random() < p_row else "column"
    alts = draw_alterations(rng, n)
    if rng.random() < P_SHOW_THROUGH:
        a = show_through(a, hand, rng)
    rows = -(-n // ncol)
    ytop = inf["y0"]
    step = inf["step"]
    avail = 0.96 * H - ytop
    if step:
        mult = max(1, int(round(rng.uniform(1.0, 1.6) * 9 * (G.PAGE[0] / 148) / step)))
        write_step = step * mult
        if rows * write_step > avail:
            mult = max(1, int(avail / rows / step))
            write_step = step * mult
        if rows * write_step > avail:
            write_step = avail / rows
        height = min(write_step * rng.uniform(0.5, 0.78), step * mult * 0.85)
    else:
        height = rng.uniform(45, 80) * W / G.PAGE[0] * (1 if ncol == 1 else 0.85)
        write_step = height * rng.uniform(1.45, 2.1)
        if rows * write_step > avail:
            f = avail / (rows * write_step)
            height, write_step = height * f, write_step * f
    if REAL_STATS and rng.random() < 0.75:
        # real photos: words = 0.056 of the short image side [0.036-0.096] (previously generated: 0.024); the list most
        # often fills the sheet height: line spacing = share F of the available height, F drawn in [0.75, 1]
        F = rng.uniform(0.75, 1.0)
        target = F * avail / rows
        if step:
            mult = max(1, int(round(target / step)))
            write_step = step * mult
            if rows * write_step > avail:
                mult = max(1, int(avail / rows / step))
                write_step = step * mult
            height = min(write_step * rng.uniform(0.6, 0.85), write_step * 0.85)
        else:
            write_step = target
            height = write_step * rng.uniform(0.6, 0.85)
        height = min(height, 0.92 * (W - 0.1 * W) / (ncol * 4.8))   # the average word fits in its column
    height = max(height, 14)
    if write_step > MAX_LINE_STEP * height:   # few rows stretched over the page: lines tightened
        write_step = step * max(1, int(MAX_LINE_STEP * height / step)) if step else MAX_LINE_STEP * height
    o2 = None
    if V.EXTRAS:   # extra elements: tight line spacing, title, fingerprint, offset columns, bands (page_extras)
        o2 = plan_list_extra(rng, n, ncol, rows, order, step, write_step, height, avail, W)
        write_step, height, order = o2["write_step"], o2["top"], o2["order"]
        ytop += o2["top_rows"] * write_step
    J.record("line_spacing_h", write_step / height)
    J.record("drawn_columns", ncol)
    xg = (inf["margin"] + rng.uniform(0.01, 0.04) * W) if inf["margin"] else rng.uniform(0.05, 0.14) * W
    column_width = (W - xg - 0.02 * W) / ncol
    fmt = str(rng.choice(["{}.", "{})", "{}", "{} -", "#{}", "{}:"], p=[0.35, 0.15, 0.25, 0.08, 0.07, 0.1]))
    if hand.font is None:  # EMNIST tracing: digits, "." and ")" only
        fmt = fmt if fmt in ("{}.", "{})", "{}") else "{}."
    objects, links = [], []
    objects += [dict(category="printed", quad=q) for q in inf.get("printed_lines", [])]
    trace = numbers and rng.random() < P_TRACED_NUMBERS
    if trace:
        fmt = str(rng.choice(["{}", "{}.", "{})", "{}:", "{} -", "#{}"], p=[0.5, 0.25, 0.1, 0.05, 0.05, 0.05]))
    glued = numbers and rng.random() < (0.35 if trace else 0.1)    # number attached to the word
    tight = ncol > 1 and rng.random() < P_TIGHT                     # next column against the longest word
    if tight:  # columns just wide enough: the page must contain them (average word ~6.5 heights with its number)
        height = min(height * rng.uniform(1.0, 1.25), 0.92 * (W - xg) / (ncol * 6.5))
    column_start, column_end = {}, {}
    places = [((k // ncol, k % ncol) if order == "row" else (k % rows, k // rows)) + (k,) for k in range(n)]
    if o2 and o2["bands"]:   # bands of b rows: 1-3 / 4-6 then 7-9 / 10-12
        b_ = o2["bands"]
        places = [((k // (b_ * ncol)) * b_ + (k % (b_ * ncol)) % b_, (k % (b_ * ncol)) // b_, k) for k in range(n)]
    if tight:
        places.sort(key=lambda t: (t[1], t[0]))
    for row, col, k in places:
        word = words[k]
        re_ = row
        if o2:   # title in the middle: one free row; offset columns: vertical offset of the column
            re_ = row + (1 if o2["middle"] is not None and row >= o2["middle"] else 0) + o2["offset"][col] / write_step
        yb = ytop + (re_ + 1) * write_step - rng.uniform(0.05, 0.2) * height if step else \
            ytop + height * 1.2 + re_ * write_step + rng.normal(0, height * 0.03)
        if tight:
            if col not in column_start:
                column_start[col] = xg if col == 0 else column_end.get(col - 1, xg) + height * rng.uniform(0.05, 0.6)
            x = int(column_start[col] + rng.normal(0, height * 0.05))
        else:
            x = int(xg + col * column_width + rng.normal(0, height * 0.06))
        on = None
        if numbers:
            if trace:
                mn, bn = trace_number(fmt.format(k + 1), height, rng, hand.thick, hand.slope)
            else:
                mn, bn = hand.compose(fmt.format(k + 1), height, rng, hand.slope)
            if V.EXTRAS:   # font digits much taller than the words: scaled down to 1.3 word heights
                ys_ = np.nonzero(np.asarray(mn) < 128)[0]
                hn_ = (ys_.max() - ys_.min() + 1) if len(ys_) else 0
                if hn_ > 1.3 * height:
                    f_ = 1.3 * height / hn_
                    mn = np.asarray(Image.fromarray(np.asarray(mn)).resize((max(3, int(mn.shape[1] * f_)),
                                                                           max(3, int(mn.shape[0] * f_)))))
                    bn = int(bn * f_)
            on = put_ink(a, mn, x, int(yb - bn), ink, rng, objects, dict(category="number", k=k, value=k + 1,
                                                                         row=row, col=col))
            e = rng.uniform(-0.08, 0.12) if glued else rng.uniform(0.25, 0.7)
            J.append_value("number_word_gap_h", e)
            x += mn.shape[1] + int(height * e)
        if tight:
            maxw_word = max(0.98 * W - x, 2.5 * height)
        else:
            maxw_word = 0.95 * column_width - (x - xg - col * column_width)
            if V.EXTRAS:   # never a word squashed into a vertical bar: at least 2.5 heights of space
                maxw_word = max(maxw_word, 2.5 * height)
        om = place_word(a, hand, word, height, x, yb, ink, rng, objects, dict(category="word", k=k, row=row, col=col, word=word),
                       maxw=maxw_word, alt=alts.get(k), rot=rng.normal(0, 0.8))
        if om is not None:
            column_end[col] = max(column_end.get(col, 0), max(p[0] for p in om["quad"]))
        if on is not None and om is not None:
            links.append((on, om))
    if o2:
        list_texts_extra(a, hand, ink, rng, objects, o2, ytop, write_step, height, xg, column_end, W, rows, bool(step))
    if kind == "metal":  # punched: relief
        a = emboss(a, inf["tone"])
    info = dict(columns=ncol, numbers=numbers, order=order, paper=kind, traced_numbers=bool(trace),
                tight=bool(tight), glued=bool(glued))
    if o2:
        info.update(title=o2["title"] or "", fingerprint=o2["fingerprint_at"] or "", tight_line_spacing=o2["tight_lines"],
                    offset=bool(max(o2["offset"].values(), default=0) > 0))
    for k_, v_ in info.items():
        if k_ != "paper":
            J.record("list_" + k_, v_)
    return a, objects, links, info


def plan_list_extra(rng, n, ncol, rows, order, step, write_step, height, avail, W):
    """Draws of the extra elements of a list and space reserved (in writing rows) for the title and the fingerprint."""
    o = dict(tight_lines=bool(rng.random() < V.P_TIGHT_LINES), title=None, fingerprint_at=None, label=False, middle=None,
             bands=0, offset={c: 0.0 for c in range(ncol)}, order=order)
    if o["tight_lines"]:   # tight line spacing: 1.0 to 1.3 word heights (real photos: 23 % of lists below 1.3)
        if step:
            write_step = step
            height = max(14, step * rng.uniform(0.77, 0.98))
        else:
            write_step = height * rng.uniform(1.0, 1.3)
    if rng.random() < V.P_TITLE:
        if ncol == 1 and rows >= 8 and rng.random() < V.P_TITLE_MIDDLE:
            o["title"], o["middle"] = "middle", rows // 2
        else:
            o["title"] = "top2" if rng.random() < V.P_TITLE_2_ROWS else "top"
    if rng.random() < V.P_FINGERPRINT:
        o["fingerprint_at"] = str(rng.choice(["head", "foot"], p=[0.45, 0.55]))
        o["label"] = bool(rng.random() < V.P_LABEL)
    if ncol > 1 and order == "column" and rng.random() < V.P_OFFSET:
        cum = 0.0
        for c in range(1, ncol):
            d = rng.uniform(0.3, 0.9)
            cum += round(d) if step else d
            o["offset"][c] = cum * write_step
    elif ncol in (2, 3) and order == "column" and rng.random() < V.P_BANDS:
        bs = [b for b in (2, 3, 4) if n % (b * ncol) == 0 and b < rows]
        if bs:
            o["bands"] = int(rng.choice(bs))
            o["order"] = "bands"
    top_rows = (2 if o["title"] == "top2" else 1 if o["title"] == "top" else 0) + \
        ((2 if o["label"] else 1) if o["fingerprint_at"] == "head" else 0)
    bottom_rows = ((2 if o["label"] else 1) if o["fingerprint_at"] == "foot" else 0) + (1 if o["middle"] is not None else 0) + \
        math.ceil(max(o["offset"].values()) / write_step - 1e-6)
    needed = rows + top_rows + bottom_rows
    if needed * write_step > avail:
        if step:
            write_step = step * max(1, int(avail / needed / step))
            height = min(height, write_step * 0.98)
        else:
            f = avail / (needed * write_step)
            write_step, height = write_step * f, max(14, height * f)
            for c in o["offset"]:
                o["offset"][c] *= f
    if needed * write_step > avail * 1.02:   # not enough room on the ruled sheet: no title and no fingerprint
        o.update(title=None, fingerprint_at=None, label=False, middle=None)
        top_rows = 0
    o.update(write_step=write_step, height=height, top_rows=top_rows)
    return o


def write_text_line(a, hand, text, height, xg, avail_w, yb, ink, rng, objects, category, W, align=None):
    """Writes a one-line text (title, label, fingerprint) aligned with the list; object of class `category`.
    Fingerprint and label (page_extras.WORD_TEXT_CATEGORIES): each chunk is also placed as a "fragment" object
    (target of the "word" output), without extra random draws."""
    spans = []
    m, base = V.write_line(hand, text, height, rng, spans=spans)
    if m is None:
        return None
    place = 0.96 * W - 0.02 * W
    f = 1.0
    if m.shape[1] > place:
        f = place / m.shape[1]
        if f < 0.55:
            return None
        m = np.asarray(Image.fromarray(m).resize((max(4, int(m.shape[1] * f)), max(5, int(m.shape[0] * f)))))
        base = int(base * f)
    align = align or str(rng.choice(["left", "centre", "right"], p=[0.45, 0.4, 0.15]))
    x = {"left": xg, "centre": xg + (avail_w - m.shape[1]) / 2, "right": xg + avail_w - m.shape[1]}[align]
    x = int(np.clip(x + rng.normal(0, 0.1 * height), 0.02 * W, 0.98 * W - m.shape[1]))
    if category == "title" and rng.random() < 0.25:   # underlined title (the stroke is part of the title)
        m = np.asarray(m).copy()
        ys_ = np.nonzero((m < 128).any(1))[0]
        if len(ys_):
            yl = ys_.max() + max(2, int(0.12 * height))
            im_ = Image.fromarray(m)
            if yl + 3 >= m.shape[0]:   # room below the title for the stroke
                im_ = Image.new("L", (m.shape[1], yl + 4), 255)
                im_.paste(Image.fromarray(m), (0, 0))
            ImageDraw.Draw(im_).line([(2, yl), (m.shape[1] - 2, yl + rng.normal(0, 1.5))], fill=0,
                                     width=max(1, int(0.07 * height)))
            m = np.asarray(im_)
    o = put_ink(a, m, x, int(yb - base), ink, rng, objects, dict(category=category))
    if o is not None and category in V.WORD_TEXT_CATEGORIES:
        y = int(yb - base)
        for x0, y0, x1, y1 in V.fragment_boxes(m, spans, f):
            objects.append(dict(category="fragment", of_category=category,
                               quad=[(x + x0, y + y0), (x + x1, y + y0), (x + x1, y + y1), (x + x0, y + y1)]))
    return o


def list_texts_extra(a, hand, ink, rng, objects, o2, ytop, write_step, height, xg, column_end, W, rows, ruled):
    """Title (at the top, on two rows or in the middle) and fingerprint (at the top or bottom, optional label)."""
    avail_w = max(column_end.values(), default=xg + 0.5 * W) - xg
    emnist = hand.font is None
    y0 = ytop - o2["top_rows"] * write_step

    def row_baseline(r):   # baseline of row r (rows counted from y0)
        return y0 + (r + 1) * write_step - 0.12 * height if ruled else y0 + height * 1.2 + r * write_step
    r = 0
    if o2["title"] in ("top", "top2"):
        ht = height * rng.uniform(1.0, 1.35)
        al = str(rng.choice(["left", "centre", "right"], p=[0.45, 0.45, 0.1]))
        nl = 2 if o2["title"] == "top2" else 1
        for j in range(nl):
            t = V.letter_case(V.title_text(rng, bip39(), emnist), hand, rng)
            write_text_line(a, hand, t, ht if j == 0 else ht * 0.85, xg, avail_w, row_baseline(r), ink, rng, objects, "title", W,
                     align=al)
            r += 1
    elif o2["title"] == "middle":
        t = V.letter_case(V.clean_text(str(rng.choice(V.MIDDLE_TITLES)), emnist), hand, rng)
        write_text_line(a, hand, t, height, xg, avail_w, ytop + (o2["middle"] + 1) * write_step - 0.12 * height if ruled else
                 ytop + height * 1.2 + o2["middle"] * write_step, ink, rng, objects, "title", W, align="left")
    if o2["fingerprint_at"]:
        if o2["fingerprint_at"] == "foot":
            r = o2["top_rows"] + rows + (1 if o2["middle"] is not None else 0) + \
                math.ceil(max(o2["offset"].values()) / write_step - 1e-6)
        write_fingerprint(a, hand, ink, rng, objects, o2["label"], height, xg, avail_w, row_baseline(r),
                         row_baseline(r + 1) if o2["label"] else None, W)


def write_fingerprint(a, hand, ink, rng, objects, label, height, xg, avail_w, yb, yb2, W):
    """Handwritten fingerprint (8 hex digits, optional prefix), in pencil for a share; label alone above if label."""
    emnist = hand.font is None
    ink_ = Ink(rng, "pencil") if rng.random() < V.P_FINGERPRINT_PENCIL else ink
    he = height * rng.uniform(0.7, 1.0)
    al = str(rng.choice(["left", "centre", "right"], p=[0.6, 0.15, 0.25]))
    prefix_, hx = V.fingerprint_text(rng, emnist)
    if not emnist and rng.random() < 0.6:
        hx = hx.lower()
    if label:
        e = V.letter_case(V.clean_text(str(rng.choice(V.LABELS)), emnist), hand, rng)
        write_text_line(a, hand, e, he, xg, avail_w, yb, ink_, rng, objects, "label", W, align=al)
        yb, prefix_ = yb2, ""
    prefix_ = V.letter_case(prefix_, hand, rng) if prefix_ else ""
    return write_text_line(a, hand, prefix_ + hx, he, xg, avail_w, yb, ink_, rng, objects, "fingerprint", W, align=al)


def emboss(a, tone):
    """Ink turned into punched recesses (light/dark relief)."""
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    ink_ = np.asarray(im, np.float32) < tone - 40
    relief = np.asarray(Image.fromarray((ink_ * 255).astype(np.uint8)).filter(ImageFilter.EMBOSS), np.float32) - 128
    out = a.copy()
    out[ink_] = tone - 45
    return np.clip(out + relief * 0.6, 0, 255)


# ---------- procedural cards ----------

def card_spec(rng):
    slots = int(rng.choice([12, 18, 20, 24, 25, 33], p=[0.3, 0.08, 0.06, 0.4, 0.08, 0.08]))
    if slots == 12:
        cols = int(rng.choice([1, 2, 3], p=[0.45, 0.35, 0.2]))
    elif slots in (18, 33):
        cols = 3
    elif slots == 25:
        cols = int(rng.choice([1, 5], p=[0.2, 0.8]))
        cols = 5 if cols == 5 else 1
    else:
        cols = int(rng.choice([2, 3, 4], p=[0.6, 0.3, 0.1]))
    order = "row" if cols > 1 and rng.random() < (0.55 if cols >= 3 else 0.25) else "column"
    return dict(slots=slots, cols=cols, order=order,
                box=str(rng.choice(["line", "dotted", "dashes", "rect", "rounded", "background", "no_slot", "underscore"],
                                    p=[0.25, 0.12, 0.08, 0.2, 0.1, 0.1, 0.05, 0.1])),
                num=str(rng.choice(["{}.", "{}", "{:02d}", "#{}", "{})", "circle", "box", "superscript", "{}:"],
                                   p=[0.2, 0.18, 0.15, 0.08, 0.08, 0.08, 0.1, 0.08, 0.05])),
                landscape=bool(rng.random() < 0.4),
                # PAGES_NUMBER_BADGES=p: numbers as light digits on a dark badge (filled square or circle, as on Trezor
                # or blockdyor cards) on a share p of the cards; drawn only if set
                badge=bool(os.environ.get("PAGES_NUMBER_BADGES") and rng.random() < float(os.environ["PAGES_NUMBER_BADGES"])),
                material=str(rng.choice(["paper", "cream", "coloured", "plastic", "metal"], p=[0.5, 0.15, 0.12, 0.13, 0.1])),
                **spec_extra(rng))


def spec_extra(rng, form=False):
    """Options of the extra elements of a procedural card: one box per letter, small handwriting, fingerprint (printed field or margin)."""
    if not V.EXTRAS:
        return {}
    letters = 0 if form else int(rng.random() < V.P_LETTER_BOXES) * int(rng.choice([4, 8], p=[0.3, 0.7]))
    return dict(letters=letters, small_writing=bool(rng.random() < V.P_SMALL), form=form,
                fingerprint=bool(rng.random() < V.P_FINGERPRINT), title=bool(form and rng.random() < V.P_TITLE))


def form_spec(rng):
    """Printed form with numbers and dotted lines (sheet, no frame or logo): 12 or 24 lines, 1 or 2 columns."""
    slots = int(rng.choice([12, 24], p=[0.6, 0.4]))
    cols = 1 if slots == 12 and rng.random() < 0.7 else 2
    return dict(slots=slots, cols=cols, order="column",
                box=str(rng.choice(["dotted", "underscore", "line", "dashes"], p=[0.5, 0.25, 0.15, 0.1])),
                num=str(rng.choice(["{}.", "{}", "{})", "{:02d}"], p=[0.5, 0.2, 0.15, 0.15])), landscape=False,
                badge=False, material=str(rng.choice(["paper", "cream"], p=[0.8, 0.2])), **spec_extra(rng, form=True))


def procedural_card(words, hand, ink, rng, spec=None):
    """Procedural card: (array, objects, links, card corners, spec)."""
    spec = spec or card_spec(rng)
    slots, cols = spec["slots"], spec["cols"]
    alts = draw_alterations(rng, len(words) if words else 0)
    rows = -(-slots // cols)
    form = spec.get("form", False)
    if form:   # printed A5 or A4 sheet
        W = int(rng.uniform(1250, 1500))
        H = int(W * rng.uniform(1.38, 1.45))
    elif spec["landscape"] and cols >= 2:
        W = int(rng.uniform(1300, 1700))
        H = int(W / rng.uniform(1.3, 1.65))
    else:
        W = int(rng.uniform(900, 1300))
        H = int(W * rng.uniform(1.2, 1.55))
        if rows > 13:
            H = int(W * rng.uniform(1.5, 1.9))
    mat = spec["material"]
    a, tone = paper(rng, W, H, {"paper": "", "cream": "coloured", "coloured": "coloured", "plastic": "",
                                "metal": "metal"}[mat])
    if mat == "cream":
        a += 225 - tone
        tone = 225
    print_grey = rng.uniform(10, 90) if mat != "metal" else tone - 60
    font = PRINT_FONT_FILES[rng.integers(len(PRINT_FONT_FILES))]
    objects, links = [], []
    extras = V.EXTRAS and "letters" in spec
    if not form and rng.random() < 0.7:
        rect(a, [6, 6, W - 7, H - 7], print_grey, int(rng.integers(2, 6)), corner_radius=int(rng.choice([0, 20, 40])))
    # header
    top = int(rng.uniform(0.08, 0.2) * H)
    if rng.random() < 0.85:
        t = " ".join(str(rng.choice(TITLE_WORDS)) for _ in range(int(rng.integers(1, 4))))
        m, b = printed_text(t, rng.uniform(0.025, 0.05) * H, font, bold=rng.random() < 0.5)
        if m.shape[1] < 0.8 * W:
            q = print_text(a, m, int(rng.uniform(0.08, 0.5) * (W - m.shape[1])), int(top * 0.25), print_grey)
            if extras and q:
                objects.append(dict(category="printed", quad=q))
        if not form and rng.random() < 0.6:
            logo(a, rng, W * rng.choice([0.12, 0.88]), top * 0.5, top * 0.3, print_grey)
    bot = H - int(rng.uniform(0.04, 0.14) * H)
    fp_field = None
    if rng.random() < 0.4 or (extras and spec["fingerprint"] and rng.random() < 0.5):  # footer: date, fingerprint
        t = str(rng.choice(["DATE: ________", "FINGERPRINT ________", "PASSPHRASE? Y / N", "NAME ______"]))
        if extras and spec["fingerprint"]:
            t = str(rng.choice(["FINGERPRINT: ", "FINGERPRINT ________", "XFP: ________", "MASTER FINGERPRINT"]))
        m, b = printed_text(t, rng.uniform(0.015, 0.025) * H, font)
        if m.shape[1] < 0.8 * W:
            q = print_text(a, m, int(0.08 * W), bot + 4, print_grey)
            if extras and q:
                objects.append(dict(category="printed", quad=q))
                if "FINGERPRINT" in t or "XFP" in t:
                    lab = printed_text(t.rstrip("_ "), rng.uniform(0.015, 0.025) * H, font)[0]
                    fp_field = (int(0.08 * W) + lab.shape[1] + 0.01 * W, bot + 4 + b)
    spacing0 = getattr(hand, "spacing", None)
    if form and hand.font is None and rng.random() < 0.3:   # spaced capitals on dotted lines
        hand.spacing = rng.uniform(0.3, 0.5)
    mx = rng.uniform(0.05, 0.1) * W
    cw = (W - 2 * mx) / cols
    rh = min((bot - top) / rows, cw * rng.uniform(0.25, 0.45))
    top += ((bot - top) - rows * rh) * rng.uniform(0.2, 0.5)
    num_w = 0 if spec["num"] in ("superscript",) else min(0.3 * cw, rh * rng.uniform(0.45, 0.8)
                                                         * (1.1 if "02" in spec["num"] else 0.9))
    gl = print_grey if rng.random() < 0.5 else line_grey(rng)
    n_words = len(words) if words is not None else 0
    hn = min(rh * rng.uniform(0.28, 0.45), max(num_w, 0.3 * rh) * 0.55)
    for s in range(slots):
        r, c = (s // cols, s % cols) if spec["order"] == "row" else (s % rows, s // rows)
        x0, y0 = mx + c * cw, top + r * rh
        xs0, xs1 = x0 + num_w + rh * 0.12, x0 + cw - rh * 0.25
        ybase = y0 + rh * 0.78
        slot_style = spec["box"] if not (extras and spec["letters"]) else "no_slot"
        if slot_style in ("line", "dotted", "dashes"):
            stroke(a, (xs0, ybase), (xs1, ybase), gl, int(rng.choice([1, 2, 3])) if s == 0 else 2,
                  {"line": "solid", "dotted": "dotted", "dashes": "dashes"}[slot_style], period=rh * 0.15)
        elif slot_style in ("rect", "rounded", "background"):
            box = [xs0 - rh * 0.05, y0 + rh * 0.12, xs1, y0 + rh * 0.92]
            rect(a, box, gl, 2, background=(tone - rng.uniform(15, 35)) if slot_style == "background" else None,
                 corner_radius=int(rh * 0.15) if slot_style == "rounded" else 0)
        elif slot_style == "underscore":
            m, b = printed_text("_" * int((xs1 - xs0) / (rh * 0.3)), rh * 0.5, PRINT_FONT_FILES[-1])
            print_text(a, m[:, : int(xs1 - xs0)], int(xs0), int(ybase - b + 2), print_grey + 40)
        # printed number
        f = spec["num"]
        txt = str(s + 1) if f in ("circle", "box", "superscript") else f.format(s + 1)
        size = hn if f != "superscript" else hn * 0.6
        m, b = printed_text(txt, size, font)
        nx = x0 + (num_w - m.shape[1]) / 2 if f != "superscript" else xs0 + rh * 0.02
        ny = ybase - b if f != "superscript" else y0 + rh * 0.14
        if f == "circle":
            rr = size * 0.75
            cxn, cyn = x0 + num_w / 2, ybase - size * 0.4
            rect(a, [cxn - rr, cyn - rr, cxn + rr, cyn + rr], print_grey, 2, corner_radius=int(rr))
        elif f == "box":
            rr = size * 0.75
            cxn, cyn = x0 + num_w / 2, ybase - size * 0.4
            rect(a, [cxn - rr * 1.1, cyn - rr, cxn + rr * 1.1, cyn + rr], print_grey, 2, background=tone - 25)
        if spec.get("badge"):
            # filled dark badge, digits in the paper colour; the number box is the badge
            rr = max(m.shape) * 0.5 + size * 0.25
            cxn, cyn = nx + m.shape[1] / 2, ny + b - size * 0.4
            pb = [cxn - rr, cyn - rr, cxn + rr, cyn + rr]
            rect(a, pb, print_grey, 1, background=print_grey, corner_radius=int(rr) if spec["box"] == "rounded" else int(rr * 0.15))
            y_, x_ = int(ny), int(nx)
            zone = a[y_:y_ + m.shape[0], x_:x_ + m.shape[1]]
            mm = np.asarray(m)[: zone.shape[0], : zone.shape[1]] < 128
            zone[mm] = tone - 10
            q = [(pb[0], pb[1]), (pb[2], pb[1]), (pb[2], pb[3]), (pb[0], pb[3])]
        else:
            q = print_text(a, m, int(nx), int(ny), print_grey)
        on = None
        if q:
            on = dict(category="number", k=s, value=s + 1, row=r, col=c, printed=True, quad=q)
            objects.append(on)
        # written word
        if s < n_words and extras and spec["letters"]:   # one letter per printed box
            om = word_in_boxes(a, hand, words[s], spec["letters"], xs0, xs1, y0, rh, gl, ink, rng, objects,
                              dict(category="word", k=s, row=r, col=c, word=words[s]), spec)
        elif s < n_words:
            height = rh * (rng.uniform(0.5, 0.8) if REAL_STATS else rng.uniform(0.38, 0.6))
            if extras and spec["small_writing"]:   # small handwriting in the box
                height = rh * rng.uniform(0.28, 0.45)
            maxw = xs1 - xs0 - (rh * 0.4 if f == "superscript" else 0)
            xw = int(xs0 + rng.uniform(0, 0.15) * rh + (rh * 0.35 if f == "superscript" else 0))
            om = place_word(a, hand, words[s], height, xw, ybase - rng.uniform(0.04, 0.15) * rh, ink, rng, objects,
                           dict(category="word", k=s, row=r, col=c, word=words[s]), maxw=maxw, alt=alts.get(s))
            if on is not None and om is not None:
                links.append((on, om))
    if spacing0 is not None:
        hand.spacing = spacing0
    if extras and spec["fingerprint"]:   # handwritten fingerprint: in the printed field, otherwise at the bottom or top
        hh = rh * rng.uniform(0.35, 0.55)
        if fp_field:
            write_fingerprint(a, hand, ink, rng, objects, False, hh, fp_field[0], 0.9 * W - fp_field[0],
                             fp_field[1], None, W)
        else:
            yb = (bot + 0.6 * (H - bot)) if rng.random() < 0.7 else top - 0.15 * rh
            if hh * 1.2 < (H - bot if yb > bot else top):
                write_fingerprint(a, hand, ink, rng, objects, False, hh, mx, W - 2 * mx, yb, None, W)
    if extras and spec.get("title"):   # form: handwritten title at the top, above the printed header
        ht = rh * rng.uniform(0.45, 0.7)
        if ht * 1.3 < top:
            write_text_line(a, hand, V.letter_case(V.title_text(rng, bip39(), hand.font is None), hand, rng), ht, mx, W - 2 * mx,
                     top * rng.uniform(0.75, 0.95), ink, rng, objects, "title", W)
    if mat == "metal":
        a = emboss(a, tone)
    elif mat == "plastic":  # glare
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        t = rng.uniform(0, math.pi)
        d = (xx / W - 0.5) * math.cos(t) + (yy / H - 0.5) * math.sin(t) - rng.uniform(-0.3, 0.3)
        a += rng.uniform(20, 60) * np.exp(-d ** 2 / (2 * rng.uniform(0.02, 0.08) ** 2))
    corners = [(0, 0), (W, 0), (W, H), (0, H)]
    return a, objects, links, corners, spec


def word_in_boxes(a, hand, word, n_boxes, xs0, xs1, y0, rh, gl, ink, rng, objects, info, spec):
    """Card with one box per letter (Wallet Backup Card): n_boxes printed boxes; one capital per box (the first 4
    letters if 4 boxes)."""
    written = word[:n_boxes]
    if "_boxes" not in spec:   # boxes of the same size across the whole card
        bh = rh * rng.uniform(0.65, 0.8)
        height = bh * rng.uniform(0.6, 0.8)
        # box of 0.8 to 1.05 letter height: gap between narrow letters (I, L) below 1.0 (real photos: 0.8-0.9 at
        # most; 1.3 gave 0.3 % of words above 1.0 on a batch of 1,000 pages)
        bw = min((xs1 - xs0) / n_boxes, height * rng.uniform(0.8, 1.05))
        bh = min(bh, bw * 1.6)
        spec["_boxes"] = (bw, bh, min(height, bh * 0.85))
    bw, bh, height = spec["_boxes"]
    height *= rng.uniform(0.95, 1.05)
    yb0 = y0 + rh * 0.12
    for i in range(n_boxes):
        rect(a, [xs0 + i * bw, yb0, xs0 + (i + 1) * bw - 1, yb0 + bh], gl, int(rng.choice([1, 2])))
    width_ = int(bw * n_boxes)
    letter_canvas = np.full((int(bh), width_), 255, np.uint8)
    letter_case0 = getattr(hand, "letter_case", None)
    if hand.font is not None:   # one capital per box, even for a lowercase hand (lowercase letters: gaps > 1)
        hand.letter_case = "upper"
    for i, ch in enumerate(written):
        m, base = hand.compose(ch.upper(), height, rng, hand.slope + rng.normal(0, 2))
        m = np.asarray(m)
        if m.shape[1] > bw * 0.9:
            m = np.asarray(Image.fromarray(m).resize((max(3, int(bw * 0.85)), m.shape[0])))
        xi = int(i * bw + (bw - m.shape[1]) / 2 + rng.normal(0, bw * 0.05))
        yi = int(bh * 0.88 - base + rng.normal(0, bh * 0.03))
        xa, ya = max(0, xi), max(0, yi)
        xb, yb = min(width_, xi + m.shape[1]), min(int(bh), yi + m.shape[0])
        if xb > xa and yb > ya:
            letter_canvas[ya:yb, xa:xb] = np.minimum(letter_canvas[ya:yb, xa:xb], m[ya - yi:yb - yi, xa - xi:xb - xi])
    if hand.font is not None:
        hand.letter_case = letter_case0
    return put_ink(a, letter_canvas, int(xs0), int(yb0), ink, rng, objects, dict(info, written=written, letter_boxes=n_boxes))


# ---------- commercial templates ----------

_templates = {}


def templates(test):
    """Annotated templates (cases.json): reserved for evaluation if their `split` field is test."""
    if test not in _templates:
        f = os.path.join(TEMPLATES, "cases.json")
        lst = []
        if TEMPLATES and os.path.exists(f) and not os.environ.get("PAGES_NO_TEMPLATES"):  # comparable runs: no template
            for m in json.load(open(f)):
                if REASSIGNED_TARGETS and not test and m["id"] in RESERVED_BOX_TEMPLATES:
                    continue
                # PAGES_TRAIN_TEMPLATES=1: training templates (reserved ones excluded) even in test mode (held-out tuning set of
                # printed forms: never the test templates)
                if os.environ.get("PAGES_TRAIN_TEMPLATES"):
                    if m.get("split") != "test" and m["id"] not in RESERVED_BOX_TEMPLATES and \
                            os.path.exists(os.path.join(TEMPLATES, m["png"])):
                        lst.append(m)
                    continue
                if (m.get("split") == "test") == test and os.path.exists(os.path.join(TEMPLATES, m["png"])):
                    lst.append(m)
        _templates[test] = lst
    return _templates[test]


_printed = {}
# templates reserved for the measurements of letters in boxes: excluded from the batches with reassigned
# channels
RESERVED_BOX_TEMPLATES = ("coldcard_backup_v3", "coldcard_ultimate_recovery", "trezor_seed20_inside", "keybackup_seedwords")


def template_printed_lines(ident):
    """Printed text lines of a template (printed.json of HALLER_CARD_TEMPLATES, printed_templates.py)."""
    if not _printed:
        f = os.path.join(TEMPLATES, "printed.json")
        _printed.update(json.load(open(f)) if TEMPLATES and os.path.exists(f) else {"_": []})
    return _printed.get(ident, [])


def template_card(words, hand, ink, rng, m):
    """Card from an annotated template: cases = list of [x0, y0, x1, y1, number] (writing rectangle, baseline at
    the bottom), numbers = boxes [x0, y0, x1, y1, number] of the printed numbers, card = [x0, y0, x1, y1]."""
    im = Image.open(os.path.join(TEMPLATES, m["png"])).convert("L")
    a = np.asarray(im, np.float32).copy()
    objects, links = [], []
    alts = draw_alterations(rng, len(words) if words else 0)
    nums = {int(b[4]): b for b in m.get("numbers", [])}
    if REASSIGNED_TARGETS:   # printed text of the template (printed_templates.py): target "text outside the list", no random draw
        for b in template_printed_lines(m["id"]):
            objects.append(dict(category="printed", quad=[(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]))
    for b in m.get("numbers", []):
        objects.append(dict(category="number", k=int(b[4]) - 1, value=int(b[4]), printed=True,
                           quad=[(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]))
    boxes = sorted(m["boxes"], key=lambda c: c[4])
    for c in boxes:
        k = int(c[4]) - 1
        if words is None or k >= len(words):
            continue
        x0, y0, x1, y1 = c[:4]
        rh = y1 - y0
        height = rh * (rng.uniform(0.65, 0.95) if REAL_STATS else rng.uniform(0.55, 0.85))
        om = place_word(a, hand, words[k], height, int(x0 + rng.uniform(0.02, 0.1) * (x1 - x0)),
                       y1 - rng.uniform(0.04, 0.15) * rh, ink, rng, objects, dict(category="word", k=k, word=words[k]),
                       maxw=(x1 - x0) * 0.95, alt=alts.get(k))
        on = [o for o in objects if o["category"] == "number" and o["value"] == k + 1]
        if on and om is not None:
            links.append((on[0], om))
    x0, y0, x1, y1 = m.get("card", [0, 0, im.width, im.height])
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if V.EXTRAS:   # box columns (templates without annotated order), for the "column" target
        V.columns_by_x(objects, 0.15 * (x1 - x0))
    if rng.random() < 0.8:  # the card alone, with a page or table margin
        mg = int(rng.uniform(0.0, 0.06) * max(x1 - x0, y1 - y0))
        cx0, cy0 = max(0, x0 - mg), max(0, y0 - mg)
        cx1, cy1 = min(a.shape[1], x1 + mg), min(a.shape[0], y1 + mg)
        a = a[cy0:cy1, cx0:cx1].copy()
        if CROPPED_PRINTED_TEXT:   # printed lines outside the crop: absent from the image, removed from the targets
            objects = [o for o in objects if o["category"] != "printed" or share_inside(o["quad"], cx0, cy0, cx1, cy1) >= 0.5]
            for o in objects:
                if o["category"] == "printed":
                    o["quad"] = [(min(max(x, cx0), cx1), min(max(y, cy0), cy1)) for x, y in o["quad"]]
        for o in objects:
            o["quad"] = [(x - cx0, y - cy0) for x, y in o["quad"]]
        corners = [(x - cx0, y - cy0) for x, y in corners]
    return a, objects, links, corners


# PAGES_CROPPED_PRINTED_TEXT=1: when template_card crops the card alone, the surveyed printed lines (printed.json) that
# fall outside the crop (9 templates out of 25 have text outside the card rectangle: page headers, second card on
# the sheet) are no longer "outside the list" targets placed on the background; lines cut by the edge are clipped.
# No random draw: identical pages, only the targets change.
CROPPED_PRINTED_TEXT = bool(os.environ.get("PAGES_CROPPED_PRINTED_TEXT"))


def share_inside(quad, x0, y0, x1, y1):
    """Share of the area of the bounding rectangle of quad inside [x0, x1] x [y0, y1]."""
    xs, ys = [p[0] for p in quad], [p[1] for p in quad]
    a = max(1e-6, (max(xs) - min(xs)) * (max(ys) - min(ys)))
    w = max(0.0, min(max(xs), x1) - max(min(xs), x0))
    h = max(0.0, min(max(ys), y1) - max(min(ys), y0))
    return w * h / a


_seedsigner_printed = {}


def seedsigner_printed_lines(n):
    """Printed lines on the front of the official SeedSigner cards (logo, "SEED WORDS", instruction), in the
    coordinates of D.card_front (border included): extracted with printed_templates, excluding the writing lines and
    the numbers."""
    if n not in _seedsigner_printed:
        import printed_templates as IM
        sup = D.C.card_template("card12" if n == 12 else "card24")
        a = np.asarray(sup["img"], np.float32)
        e = sup["line_step"]
        boxes_ = [(x0 - 10, yl - 1.1 * e, x1 + 10, yl + 0.3 * e) for x0, x1, yl in sup["lines"]]
        boxes_ += [tuple(b[:4]) for b in D.printed_numbers(n) if b]
        border = int(0.07 * sup["img"].size[0])
        q = sorted(IM.extract_from_array(a, boxes_), key=lambda b: b[1])
        if q:   # logo: "SIGNER" in white on the grey badge, right of "SEED" (fixed template)
            x0, y0, x1, y1 = q[0]
            q[0] = [x0, y0, int(x1 + 1.25 * (x1 - x0)), y1]
        _seedsigner_printed[n] = [[x0 + border, y0 + border, x1 + border, y1 + border] for x0, y0, x1, y1 in q]
    return _seedsigner_printed[n]


def seedsigner_card(words, hand, ink, rng):
    n = 24 if words is not None and len(words) > 12 else (24 if words is None and rng.random() < 0.4 else 12)
    card, objects, corners = D.card_front(words, hand, rng, n)
    for o in objects:
        if o["category"] == "number":
            o["value"] = o["k"] + 1
    links = []
    by = {}
    for o in objects:
        by.setdefault(o["k"], {})[o["category"]] = o
    for k, d in by.items():
        if "number" in d and "word" in d:
            links.append((d["number"], d["word"]))
    if REASSIGNED_TARGETS:   # printed text of the front: target "text outside the list", no random draw
        objects += [dict(category="printed", quad=[(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])])
                   for b in seedsigner_printed_lines(n)]
    return card, objects, links, corners


# ---------- occlusions ----------

OCCLUSION_KEEPS_LEGIBLE = RELIABLE_TARGETS   # PAGES_RELIABLE_TARGETS (see poser)


def occlude(a, rng, kinds=None):
    """Realistic occlusions on the photo (float array H x W): finger at the edge, pen across, glare, hard
    shadow. Returns (photo, 0-1 mask of the ink made illegible)."""
    H, W = a.shape
    hidden = np.zeros((H, W), np.float32)
    kinds = kinds or [str(rng.choice(["finger", "pen", "glare", "hard_shadow"], p=[0.35, 0.25, 0.25, 0.15]))
                      for _ in range(int(rng.integers(1, 3)))]
    for k in kinds:
        im = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(im)
        if k == "finger":
            border = int(rng.integers(4))
            r = rng.uniform(0.05, 0.12) * W
            t = rng.uniform(0.1, 0.9)
            cx, cy = [(t * W, 0), (W, t * H), (t * W, H), (0, t * H)][border]
            depth = rng.uniform(0.6, 2.2) * r
            ang = [math.pi / 2, math.pi, -math.pi / 2, 0][border] + rng.normal(0, 0.3)
            ex, ey = cx + math.cos(ang) * depth, cy + math.sin(ang) * depth
            d.line([(cx, cy), (ex, ey)], fill=255, width=int(2 * r))
            d.ellipse([ex - r, ey - r, ex + r, ey + r], fill=255)
            m = np.asarray(im.filter(ImageFilter.GaussianBlur(r * 0.08)), np.float32) / 255
            skin = rng.uniform(110, 200) + 25 * np.asarray(im.filter(ImageFilter.GaussianBlur(r * 0.5)),
                                                           np.float32) / 255
            a = a * (1 - m) + skin * m
            hidden = np.maximum(hidden, (m > 0.5).astype(np.float32))
        elif k == "pen":
            cx, cy = rng.uniform(0.15, 0.85) * W, rng.uniform(0.15, 0.85) * H
            L, e, t = rng.uniform(0.35, 0.8) * W, rng.uniform(0.015, 0.04) * W, rng.uniform(0, math.pi)
            p0 = (cx - math.cos(t) * L / 2, cy - math.sin(t) * L / 2)
            p1 = (cx + math.cos(t) * L / 2, cy + math.sin(t) * L / 2)
            d.line([p0, p1], fill=255, width=int(e))
            m = np.asarray(im.filter(ImageFilter.GaussianBlur(1.5)), np.float32) / 255
            g = rng.uniform(20, 220)
            hl = Image.new("L", (W, H), 0)
            ImageDraw.Draw(hl).line([p0, p1], fill=255, width=max(1, int(e * 0.2)))
            a = a * (1 - m) + g * m + 60 * np.asarray(hl, np.float32) / 255 * m
            hidden = np.maximum(hidden, (m > 0.5).astype(np.float32))
            if rng.random() < 0.6:  # drop shadow of the pen
                sh = np.roll(np.roll(m, int(e * 0.6), 0), int(e * 0.4), 1)
                a = a * (1 - 0.35 * sh * (1 - m))
        elif k == "glare":
            cx, cy = rng.uniform(0.1, 0.9) * W, rng.uniform(0.1, 0.9) * H
            rx, ry = rng.uniform(0.04, 0.18) * W, rng.uniform(0.02, 0.1) * H
            d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
            m = np.asarray(im.filter(ImageFilter.GaussianBlur(min(rx, ry) * 0.5)), np.float32) / 255
            b = rng.uniform(150, 260)
            a = a + m * b
            if not OCCLUSION_KEEPS_LEGIBLE or b >= 210:   # ink erased (>= 210 levels added); otherwise still legible
                hidden = np.maximum(hidden, (m > 0.6).astype(np.float32))
        else:  # hard shadow
            pts = [(rng.uniform(-0.2, 1.2) * W, rng.uniform(-0.2, 1.2) * H) for _ in range(int(rng.integers(3, 6)))]
            d.polygon(pts, fill=255)
            m = np.asarray(im.filter(ImageFilter.GaussianBlur(2)), np.float32) / 255
            f = rng.uniform(0.12, 0.4)
            a = a * (1 - (1 - f) * m)
            if f < 0.2 and not OCCLUSION_KEEPS_LEGIBLE:   # hard shadow: reduced contrast, word still legible (PAGES_RELIABLE_TARGETS)
                hidden = np.maximum(hidden, (m > 0.5).astype(np.float32))
    return np.clip(a, 0, 255), hidden


def out_of_frame_share(q, W, H):
    """Share of the box (quadrilateral) outside the W x H frame, estimated by sampling."""
    q = np.asarray(q, float)
    u, v = np.meshgrid(np.linspace(0.05, 0.95, 9), np.linspace(0.1, 0.9, 5))
    u, v = u.ravel()[:, None], v.ravel()[:, None]
    pts = (1 - u) * (1 - v) * q[0] + u * (1 - v) * q[1] + u * v * q[2] + (1 - u) * v * q[3]
    out = (pts[:, 0] < 0) | (pts[:, 0] > W) | (pts[:, 1] < 0) | (pts[:, 1] > H)
    return float(out.mean())


# ---------- scene ----------

def paste_rotated(scene, item, ox, oy, angle, rng):
    """Places image `item` (array) rotated by `angle` degrees, top-left corner of its rotated frame at (ox, oy);
    returns the transform from item points to scene points."""
    h, w = item.shape
    im = Image.fromarray(np.clip(item, 0, 255).astype(np.uint8))
    mask = Image.new("L", (w, h), 255)
    rot = im.rotate(angle, expand=True, resample=Image.BILINEAR, fillcolor=0)
    mrot = mask.rotate(angle, expand=True, fillcolor=0)
    R = np.asarray(rot, np.float32)
    M = np.asarray(mrot, np.float32) / 255
    H, W = scene.shape
    x0, y0 = int(ox), int(oy)
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(W, x0 + R.shape[1]), min(H, y0 + R.shape[0])
    if xb > xa and yb > ya:
        sub = scene[ya:yb, xa:xb]
        r = R[ya - y0:yb - y0, xa - x0:xb - x0]
        mm = M[ya - y0:yb - y0, xa - x0:xb - x0]
        scene[ya:yb, xa:xb] = sub * (1 - mm) + r * mm
    t = math.radians(-angle)
    cx, cy = w / 2, h / 2
    ncx, ncy = R.shape[1] / 2 + x0, R.shape[0] / 2 + y0

    def f(pts):
        out = []
        for x, y in pts:
            dx, dy = x - cx, y - cy
            out.append((ncx + dx * math.cos(t) - dy * math.sin(t), ncy + dx * math.sin(t) + dy * math.cos(t)))
        return out
    return f


def document(rng, fmt, words, hand, ink, test, support=None):
    """One document: (array, objects, links, cards, info)."""
    if fmt == "seedsigner":
        a, ob, li, co = seedsigner_card(words, hand, ink, rng)
        return a, ob, li, [dict(corners=co, n=len(words) if words else 0)], dict(type="card", template="seedsigner",
                                                                               paper="card")
    if fmt == "template":
        ms = templates(test)
        m = ms[rng.integers(len(ms))]
        a, ob, li, co = template_card(words, hand, ink, rng, m)
        return a, ob, li, [dict(corners=co, n=len(words) if words else 0)], dict(type="card", template=m["id"],
                                                                               paper="card")
    if fmt == "form":   # extra elements: printed form with numbers and dotted lines
        spec = form_spec(rng)
        if words is not None and len(words) > spec["slots"]:
            spec["slots"], spec["cols"] = 24, 2
        a, ob, li, co, spec = procedural_card(words, hand, ink, rng, spec)
        return a, ob, li, [dict(corners=co, n=len(words) if words else 0)], dict(
            type="card", template="form:{slots}x{cols}:{box}:{num}".format(**spec), paper="card", form=True,
            order=spec["order"], columns=spec["cols"], boxes=spec["slots"])
    if fmt == "card":
        spec = card_spec(rng)
        if words is not None and len(words) > spec["slots"]:
            spec["slots"] = 24 if len(words) <= 24 else 33
            spec["cols"] = max(spec["cols"], 2)
        a, ob, li, co, spec = procedural_card(words, hand, ink, rng, spec)
        return a, ob, li, [dict(corners=co, n=len(words) if words else 0)], dict(
            type="card", template="proc:{slots}x{cols}:{order}:{box}:{num}:{material}".format(**spec), paper="card",
            order=spec["order"], columns=spec["cols"], boxes=spec["slots"])
    if HM.HALLER2:
        a, ob, li, info = HM.write_mix_list(sys.modules[__name__], words, hand, ink, rng, support)
    else:
        a, ob, li, info = write_list(words, hand, ink, rng, support)
    return a, ob, li, [], dict(type="list", **info)


def generate(rng, ex, par, fonts, test, defect=None, style=None, fmt=None, support=None, scale=1.0):
    if HM.HALLER2:
        return generate_mix(rng, ex, par, fonts, test, defect, style, fmt, support, scale)
    defect = defect or DEFECTS[rng.choice(len(DEFECTS), p=np.array(DEFECT_WEIGHTS) / sum(DEFECT_WEIGHTS))]
    style = style or STYLES[rng.choice(3, p=np.array(D.STYLE_WEIGHTS) / sum(D.STYLE_WEIGHTS))]
    hand = D.Hand(style, rng, ex, par, fonts)
    ink = Ink(rng)
    hand.thick = int(np.clip(hand.thick + ink.thick, -1, 2))
    if fmt is None:
        has_templates = bool(templates(test))
        p = np.array([0.2, 0.25 if has_templates else 0, 0.2, 0.35])
        if REAL_STATS:   # real photos: SeedSigner cards 32 %, other cards 12 %, lists 57 %
            p = np.array([0.3, 0.1 if has_templates else 0, 0.08, 0.52])
        fmt = str(rng.choice(["seedsigner", "template", "card", "list"], p=p / p.sum()))
        if V.EXTRAS and fmt == "list" and rng.random() < V.P_FORM / (p[3] / p.sum()):
            fmt = "form"
    if fmt == "list" and support is None:
        sup, weights = (TEST_SUPPORTS, TEST_SUPPORT_WEIGHTS) if test else (TRAIN_SUPPORTS, TRAIN_SUPPORT_WEIGHTS)
        support = sup[rng.choice(len(sup), p=np.array(weights) / sum(weights))]
    if fmt == "seedsigner":
        n = 12 if rng.random() < (0.7 if REAL_STATS else 0.6) else 24
    elif fmt == "template":
        ms = templates(test)
        m = ms[rng.integers(len(ms))]
        cap = max(int(c[4]) for c in m["boxes"])
        n = max([s for s in SEED_LENGTHS if s <= cap] or [12])
        if n == 24 and rng.random() < 0.3:
            n = 12
        rng_m = m
    else:
        pn = [0.68, 0.02, 0.03, 0.02, 0.25] if REAL_STATS else [0.45, 0.07, 0.1, 0.06, 0.32]
        if V.EXTRAS:   # extra elements: 24 words with probability P_24 (real photos: 26 seeds of 24 words out of 75)
            pn = [0.93 - V.P_24, 0.02, 0.03, 0.02, V.P_24]
        n = int(rng.choice(SEED_LENGTHS, p=pn))
    words = list(mnemonic(rng.bytes(n * 4 // 3)))
    if fmt == "template":
        a, ob, li, co = template_card(words, hand, ink, rng, rng_m)
        cards = [dict(corners=co, n=n)]
        info = dict(type="card", template=rng_m["id"], paper="card")
    else:
        a, ob, li, cards, info = document(rng, fmt, words, hand, ink, test, support)
    for c in cards:
        c["target"] = True
    # scene: document alone, or with other documents (sheet of cards, another card, another sheet)
    others = defect == "sheet" or rng.random() < P_OTHER_DOCUMENTS
    ambiguous = False
    if others:
        pieces = [(a, ob, li, cards, True)]
        for _ in range(int(rng.integers(1, 4 if info["type"] == "card" else 2))):
            filled = rng.random() < 0.3
            fm = info.get("template", "") if info["type"] == "card" and rng.random() < 0.6 else \
                str(rng.choice(["seedsigner", "card", "list"]))
            fm = {"seedsigner": "seedsigner"}.get(fm, "card" if fm.startswith("proc") else
                                                  ("template" if fm and fm not in ("list",) and templates(test) else fm))
            if fm not in ("seedsigner", "card", "template", "list"):
                fm = "card"
            if fm == "list" and not filled:
                continue
            m2 = list(mnemonic(rng.bytes(16))) if filled else None
            if fm == "list":
                b = document(rng, "list", m2, hand, ink, test, str(rng.choice([k for k, w in zip(TRAIN_SUPPORTS, TRAIN_SUPPORT_WEIGHTS) if w])))
            else:
                b = document(rng, fm, m2, hand, ink, test)
            ambiguous |= filled
            pieces.append((b[0], b[1], b[2], b[3], False))
        adjacent = defect == "sheet" and info["type"] == "card"
        a, ob, li, cards = compose_scene(pieces, rng, adjacent)
        a, ob, cards = crop_to_target(a, ob, cards, rng)
        # ambiguous only if at least 6 words of another filled document remain in the scene
        H_, W_ = a.shape
        seen = sum(1 for o in ob if o.get("other") and o["category"] == "word"
                  and 0 <= np.mean([p[0] for p in o["quad"]]) < W_ and 0 <= np.mean([p[1] for p in o["quad"]]) < H_)
        ambiguous = seen >= 6
    page = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    is_card = info["type"] == "card"
    D.UPSIDE_DOWN_CANCELLED = False
    Hm = D.framing(page, defect, rng, is_card and not others)
    if V.EXTRAS:   # draw within the register range (perspective <= 0.6, card share 0.02-3), instead of filtering
        Hm = framing_in_range(Hm, page, defect, rng, is_card and not others, cards)
    if defect == "upside_down" and D.UPSIDE_DOWN_CANCELLED:   # orientation variants: page stayed upright
        defect = "upside_down_cancelled"
    img, mask = D.photograph(page, Hm, defect, rng, scale)
    hidden = None if mask is None else mask.astype(np.float32)
    occ = []
    if defect == "shadow" or rng.random() < 0.3:
        arr, c2 = occlude(np.asarray(img, np.float32), rng)
        img = Image.fromarray(arr.astype(np.uint8))
        hidden = c2 if hidden is None else np.maximum(hidden, c2)
        occ = True
    for o in ob:
        o["quad"] = [tuple(map(float, p)) for p in D.apply_homography(Hm, o["quad"])]
    for c in cards:
        c["corners"] = [tuple(map(float, p)) for p in D.apply_homography(Hm, c["corners"])]
    for o in ob:  # words cut by the frame or hidden: "partial" (dedicated channel); fully hidden: excluded
        outside = out_of_frame_share(o["quad"], *D.FRAME)
        hid = 0.0
        if hidden is not None:
            q = np.array(o["quad"]) * scale
            x0, y0 = np.floor(q.min(0)).astype(int)
            x1, y1 = np.ceil(q.max(0)).astype(int)
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, hidden.shape[1]), min(y1, hidden.shape[0])
            if x1 > x0 and y1 > y0:
                hid = float(hidden[y0:y1, x0:x1].mean()) * (1 - outside)
        o["out_of_frame"], o["hidden_share"] = round(outside, 3), round(hid, 3)
        if outside + hid >= 0.9:
            o["hidden"] = True
        elif outside > 0.05 or hid > 0.08:
            o["partial"] = True
    texts, fragments = [], []
    if V.EXTRAS:   # text outside the list and crossed-out words: kept out of `objects` (Haller-1 targets and benches unchanged)
        texts = [o for o in ob if o["category"] in V.TEXT_CATEGORIES and not o.get("hidden")]
        fragments = [o for o in ob if o["category"] == "fragment"]   # words of fingerprints and labels (targets only)
        ob = [o for o in ob if o["category"] not in V.TEXT_CATEGORIES and o["category"] != "fragment"]
    idx = {id(o): i for i, o in enumerate(ob)}
    v = dict(info, words=words, n=n, rotation=0, style=style, defect=defect, objects=ob, cards=cards,
             links=[(idx[id(p)], idx[id(q)]) for p, q in li if id(p) in idx and id(q) in idx],
             format="seedsigner" if info.get("template") == "seedsigner" else info["type"],
             support=info.get("paper", "card"), ink=ink.kind, ambiguous=ambiguous, occlusion=bool(occ),
             font=os.path.basename(hand.font) if hand.font else "emnist")
    v["support_category"] = SUPPORT_CATEGORY.get(v["support"], "other")
    if V.EXTRAS:
        v["texts"] = texts
        v["fragments"] = fragments
        for c_ in V.TEXT_CATEGORIES:
            J.record("texts_" + c_, sum(1 for o in texts if o["category"] == c_ and not o.get("other")))
    return img, v


def generate_mix(rng, ex, par, fonts, test, defect=None, style=None, fmt=None, support=None, scale=1.0):
    """generate() with the draws of the page mix (page_mix): format, support, length, defect, ink, real handwriting."""
    alt = HM.draw_alterations(rng)
    defect = defect or HM.draw_defect(rng, alt)
    style = style or HM.draw_style(rng)
    if "spaced" in HM.MODES:   # synthetic capitals
        style = "capitals"
    hand = D.Hand(style, rng, ex, par, fonts)
    ink = Ink(rng, HM.draw_ink(rng))
    hand.thick = int(np.clip(hand.thick + ink.thick, -1, 2))
    if HM.WORD_BANK and rng.random() < HM.part("real_handwriting") and "spaced" not in HM.MODES:
        hand = HM.RealHand(rng, hand)
        J.record("mix_hand", "real:" + hand.source)
    else:
        J.record("mix_hand", "synth:" + style)
    HM.SHOW_THROUGH = alt.get("show_through", False)
    J.record("mix_alterations", ",".join(k for k, v in alt.items() if v))
    if fmt is None:
        fmt = HM.draw_format(rng, bool(templates(test)))
    if fmt == "list" and support is None:
        support = HM.draw_support(rng, alt.get("fold", False))
    J.record("mix_format", fmt)
    if fmt == "seedsigner":
        n = 12 if rng.random() < (0.7 if REAL_STATS else 0.6) else 24
    elif fmt == "template":
        ms = templates(test)
        m = ms[rng.integers(len(ms))]
        cap = max(int(c[4]) for c in m["boxes"])
        n = max([s for s in SEED_LENGTHS if s <= cap] or [12])
        if n == 24 and rng.random() < 0.3:
            n = 12
        rng_m = m
    else:
        n = HM.draw_length(rng)
    words = list(mnemonic(rng.bytes(n * 4 // 3)))
    if fmt == "template":
        a, ob, li, co = template_card(words, hand, ink, rng, rng_m)
        cards = [dict(corners=co, n=n)]
        info = dict(type="card", template=rng_m["id"], paper="card")
    else:
        a, ob, li, cards, info = document(rng, fmt, words, hand, ink, test, support)
    for c in cards:
        c["target"] = True
    # scene: document alone, or with other documents (sheet of cards, another card, another sheet)
    others = defect == "sheet" or rng.random() < P_OTHER_DOCUMENTS
    ambiguous = False
    if others:
        pieces = [(a, ob, li, cards, True)]
        for _ in range(int(rng.integers(1, 4 if info["type"] == "card" else 2))):
            filled = rng.random() < 0.3
            fm = info.get("template", "") if info["type"] == "card" and rng.random() < 0.6 else \
                str(rng.choice(["seedsigner", "card", "list"]))
            fm = {"seedsigner": "seedsigner"}.get(fm, "card" if fm.startswith("proc") else
                                                  ("template" if fm and fm not in ("list",) and templates(test) else fm))
            if fm not in ("seedsigner", "card", "template", "list"):
                fm = "card"
            if fm == "list" and not filled:
                continue
            m2 = list(mnemonic(rng.bytes(16))) if filled else None
            if fm == "list":
                b = document(rng, "list", m2, hand, ink, test, str(rng.choice([k for k, w in zip(TRAIN_SUPPORTS, TRAIN_SUPPORT_WEIGHTS) if w])))
            else:
                b = document(rng, fm, m2, hand, ink, test)
            ambiguous |= filled
            pieces.append((b[0], b[1], b[2], b[3], False))
        adjacent = defect == "sheet" and info["type"] == "card"
        a, ob, li, cards = compose_scene(pieces, rng, adjacent)
        a, ob, cards = crop_to_target(a, ob, cards, rng)
        # ambiguous only if at least 6 words of another filled document remain in the scene
        H_, W_ = a.shape
        seen = sum(1 for o in ob if o.get("other") and o["category"] == "word"
                  and 0 <= np.mean([p[0] for p in o["quad"]]) < W_ and 0 <= np.mean([p[1] for p in o["quad"]]) < H_)
        ambiguous = seen >= 6
    page = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    is_card = info["type"] == "card"
    D.UPSIDE_DOWN_CANCELLED = False
    Hm = D.framing(page, defect, rng, is_card and not others)
    if V.EXTRAS:   # draw within the register range (perspective <= 0.6, card share 0.02-3), instead of filtering
        Hm = framing_in_range(Hm, page, defect, rng, is_card and not others, cards)
    if defect == "upside_down" and D.UPSIDE_DOWN_CANCELLED:   # orientation variants: page stayed upright
        defect = "upside_down_cancelled"
    if "zoom" in HM.MODES and info["type"] == "list" and not others:   # enlarged text
        Hm = HM.enlarge(Hm, ob, rng)
    img, mask = D.photograph(page, Hm, defect, rng, scale)
    hidden = None if mask is None else mask.astype(np.float32)
    occ = []
    if alt.get("blur"):   # page mix: light blur on top of the blur of the photo
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(1.5, 4.0) * scale))
    if alt.get("hand") or defect == "shadow" or rng.random() < 0.3:
        arr, c2 = occlude(np.asarray(img, np.float32), rng, ["finger"] if alt.get("hand") else None)
        img = Image.fromarray(arr.astype(np.uint8))
        hidden = c2 if hidden is None else np.maximum(hidden, c2)
        occ = True
    for o in ob:
        o["quad"] = [tuple(map(float, p)) for p in D.apply_homography(Hm, o["quad"])]
    for c in cards:
        c["corners"] = [tuple(map(float, p)) for p in D.apply_homography(Hm, c["corners"])]
    for o in ob:  # words cut by the frame or hidden: "partial" (dedicated channel); fully hidden: excluded
        outside = out_of_frame_share(o["quad"], *D.FRAME)
        hid = 0.0
        if hidden is not None:
            q = np.array(o["quad"]) * scale
            x0, y0 = np.floor(q.min(0)).astype(int)
            x1, y1 = np.ceil(q.max(0)).astype(int)
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, hidden.shape[1]), min(y1, hidden.shape[0])
            if x1 > x0 and y1 > y0:
                hid = float(hidden[y0:y1, x0:x1].mean()) * (1 - outside)
        o["out_of_frame"], o["hidden_share"] = round(outside, 3), round(hid, 3)
        if outside + hid >= 0.9:
            o["hidden"] = True
        elif outside > 0.05 or hid > 0.08:
            o["partial"] = True
    texts, fragments = [], []
    if V.EXTRAS:   # text outside the list and crossed-out words: kept out of `objects` (Haller-1 targets and benches unchanged)
        texts = [o for o in ob if o["category"] in V.TEXT_CATEGORIES and not o.get("hidden")]
        fragments = [o for o in ob if o["category"] == "fragment"]   # words of fingerprints and labels (targets only)
        ob = [o for o in ob if o["category"] not in V.TEXT_CATEGORIES and o["category"] != "fragment"]
    idx = {id(o): i for i, o in enumerate(ob)}
    v = dict(info, words=words, n=n, rotation=0, style=style, defect=defect, objects=ob, cards=cards,
             links=[(idx[id(p)], idx[id(q)]) for p, q in li if id(p) in idx and id(q) in idx],
             format="seedsigner" if info.get("template") == "seedsigner" else info["type"],
             support=info.get("paper", "card"), ink=ink.kind, ambiguous=ambiguous, occlusion=bool(occ),
             font=os.path.basename(hand.font) if hand.font else "emnist")
    v["real_hand"] = getattr(hand, "source", "") if getattr(hand, "font", None) == "real" else ""
    if HM.MODES_ACTIVE:
        v["modes"] = ",".join(sorted(HM.MODES))
    v["alterations"] = ",".join(k for k, x in alt.items() if x)
    v["support_category"] = SUPPORT_CATEGORY.get(v["support"], "other")
    if V.EXTRAS:
        v["texts"] = texts
        v["fragments"] = fragments
        for c_ in V.TEXT_CATEGORIES:
            J.record("texts_" + c_, sum(1 for o in texts if o["category"] == c_ and not o.get("other")))
    return img, v


def framing_in_range(Hm, page, defect, rng, card, cards, attempts=10):
    """Redraws the framing while the target card is outside the register range (perspective > 0.6, image share
    outside 0.02-3; about 0.16 % of the pages of an earlier generator version)."""
    tgt = [c for c in cards if c.get("target", True) and c.get("corners")]
    if not tgt:
        return Hm
    W, H = D.FRAME
    for k in range(2 * attempts):
        q = D.apply_homography(Hm, tgt[0]["corners"])
        part = JR.quad_area(q) / (W * H)
        if JR.perspective(q) <= V.PERSPECTIVE_MAX and 0.02 <= part <= V.MAX_CARD_SHARE:
            return Hm
        # after `attempts` draws of the same defect (close-up of a very wide card: always more than 3 times the image),
        # ordinary framing
        Hm = D.framing(page, defect if k < attempts - 1 else "normal", rng, card)
    return Hm


def crop_to_target(a, ob, cards, rng):
    """Scene cropped around the target document (the user aims at it): margin of 10 to 60 % of its size."""
    pts = [p for o in ob if not o.get("other") for p in o["quad"]] + \
        [p for c in cards if c.get("target") for p in c["corners"]]
    if not pts:
        return a, ob, cards
    q = np.array(pts)
    x0, y0 = q.min(0)
    x1, y1 = q.max(0)
    w, h = x1 - x0, y1 - y0
    cx0 = int(max(0, x0 - rng.uniform(0.1, 0.6) * w))
    cy0 = int(max(0, y0 - rng.uniform(0.1, 0.6) * h))
    cx1 = int(min(a.shape[1], x1 + rng.uniform(0.1, 0.6) * w))
    cy1 = int(min(a.shape[0], y1 + rng.uniform(0.1, 0.6) * h))
    a = a[cy0:cy1, cx0:cx1].copy()
    for o in ob:
        o["quad"] = [(x - cx0, y - cy0) for x, y in o["quad"]]
    for c in cards:
        c["corners"] = [(x - cx0, y - cy0) for x, y in c["corners"]]
    return a, ob, cards


def compose_scene(pieces, rng, adjacent):
    """Several documents on a table (or adjacent cards of a sheet of cards)."""
    hs = [p[0].shape for p in pieces]
    if adjacent:
        h = max(s[0] for s in hs)
        w = max(s[1] for s in hs)
        nx = min(3, len(pieces))
        ny = -(-len(pieces) // nx)
        gap = int(rng.uniform(0, 0.06) * w)
        margin = int(rng.uniform(0.03, 0.08) * w)
        scene = np.full((ny * h + (ny - 1) * gap + 2 * margin, nx * w + (nx - 1) * gap + 2 * margin),
                        rng.uniform(215, 245), np.float32)
        order = rng.permutation(len(pieces))
        pos = [(margin + (j % nx) * (w + gap), margin + (j // nx) * (h + gap)) for j in order]
        angs = [0.0] * len(pieces)
    else:
        sh = max(s[0] for s in hs)
        sw = sum(s[1] for s in hs)
        W, H = int(sw * rng.uniform(1.05, 1.3)), int(sh * rng.uniform(1.1, 1.4))
        scene = np.full((H, W), rng.uniform(30, 160), np.float32)
        pos, x = [], rng.uniform(0, 0.03) * W
        for s in hs:
            pos.append((x, rng.uniform(0, H - s[0] * 1.05)))
            x += s[1] * rng.uniform(1.0, 1.08)
        angs = [float(rng.normal(0, 4)) for _ in pieces]
    ob, li, cards = [], [], []
    polys, target_objects = [], []
    for (a, o, l_, c, target), (ox, oy), ang in zip(pieces, pos, angs):
        f = paste_rotated(scene, a, ox, oy, ang, rng)
        ha, wa = a.shape
        polys.append(f([(0, 0), (wa, 0), (wa, ha), (0, ha)]))
        for x in o:
            x["quad"] = f(x["quad"])
            x["other"] = not target
        if target:
            ob += o
            li += l_
            target_objects.append((len(polys) - 1, o))
        else:
            ob += [dict(x, ignored=True) for x in o]
        for cc in c:
            cards.append(dict(cc, corners=f(cc["corners"]), target=target))
    if not adjacent:
        mark_covered(scene.shape, polys, target_objects)
    return scene, ob, li, cards


def mark_covered(shape_, polys, target_objects, red=4):
    """Words of the target document covered by a document placed after it: hidden (>= 90 %) or partial (> 8 %)
    (the ground truth previously marked words under another sheet as visible). No random draw."""
    H, W = shape_[0] // red + 1, shape_[1] // red + 1
    for k, objects in target_objects:
        above = polys[k + 1:]
        if not above:
            continue
        m = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(m)
        for p in above:
            d.polygon([(x / red, y / red) for x, y in p], fill=255)
        m = np.asarray(m) > 0
        for o in objects:
            q = Image.new("L", (W, H), 0)
            ImageDraw.Draw(q).polygon([(x / red, y / red) for x, y in o["quad"]], fill=255)
            q = np.asarray(q) > 0
            n = q.sum()
            if n == 0:
                continue
            part = float((q & m).sum() / n)
            if part >= 0.9:
                o["hidden"] = True
            elif part > 0.08:
                o["partial"] = True


# ---------- targets ----------

def shrink(q, f):
    q = np.asarray(q, float)
    c = q.mean(0)
    return c + (q - c) * f


def page_targets(v, scale_out):
    W, H = D.OUT_SIZE
    v2 = dict(v, objects=V.word_objects(v))   # words, then chunks of fingerprints and labels (v2)
    y9 = D.targets(v2, scale_out)  # 0-7 + exclusion in 8
    ims = [Image.new("L", (W, H), 0) for _ in range(3)]
    dr = [ImageDraw.Draw(i) for i in ims]
    for c in v["cards"] or []:
        q = shrink(np.array(c["corners"]) * scale_out, 0.88)
        dr[0].polygon([tuple(p) for p in q], fill=255)
    for i, j in v.get("links", []):
        a, b = v["objects"][i], v["objects"][j]
        if a.get("hidden") or b.get("hidden"):
            continue
        qa, qb = np.array(a["quad"]) * scale_out, np.array(b["quad"]) * scale_out
        ka, ha = D.core(qa)
        kb, hb = D.core(qb)
        ca, cb = np.mean(ka, 0), np.mean(kb, 0)
        # band from the centre of the number to the start of the word
        start_b = (np.asarray(kb[0]) + np.asarray(kb[3])) / 2
        e = max(1, int(round(0.25 * min(ha, hb))))
        dr[1].line([tuple(ca), tuple(start_b)], fill=255, width=e)
    for o in v2["objects"]:
        if o.get("partial") and o["category"] == "word":
            q = np.array(o["quad"]) * scale_out
            if D.visible_part(q, W, H):
                k, _ = D.core(q)
                dr[2].polygon([tuple(p) for p in k], fill=255)
                dr[2].point(tuple(np.mean(k, 0)), fill=255)
    y = np.concatenate([y9[..., :8], np.stack([np.asarray(i) for i in ims], -1), y9[..., 8:9]], -1)
    return y


# PAGES_REASSIGNED_TARGETS=1: additional targets `yc` in the batches, for the detector with reassigned channels, without
# changing `y` (Haller-1 targets): the same batch trains both assignments.
REASSIGNED_TARGETS = bool(os.environ.get("PAGES_REASSIGNED_TARGETS"))
YC_CHANNELS = ("word_only", "fingerprint", "code", "off_list", "crossed", "height_ext")


def reassigned_targets(v, scale_out, off_list_unknown=False):
    """Targets yc (H x W x len(YC_CHANNELS), uint8) of a page:
    0 word_only    cores of the seed words only (no fingerprint chunks or labels, unlike y[0]);
    1 fingerprint   core of each fingerprint line and of its label (prefix included, whole line);
    2 code        core of the line of the 6-letter check code;
    3 off_list  cores of titles, stray text, security words, hints, headers and printed text (templates,
                  instructions, logos); unknown channel (value 1, excluded from the loss) on pages whose
                  printed text is not surveyed (`off_list_unknown`, compositor);
    4 crossed      whole quad of each crossed-out word;
    5 height_ext box height x 8 (output pixels) on the cores of words, numbers, fingerprints, codes and
                  text outside the list (the boxes of these outputs are decoded like word boxes).
    Hidden objects or objects outside the frame: absent (their exclusion is in y[11])."""
    W, H = D.OUT_SIZE
    ims = [Image.new("L", (W, H), 0) for _ in YC_CHANNELS]
    dr = [ImageDraw.Draw(i) for i in ims]

    def core_in(q, channel):
        q = np.array(q, float) * scale_out
        if not D.visible_part(q, W, H):
            return
        k, h = D.core(q)
        pts = [tuple(p) for p in k]
        c = tuple(np.mean(k, 0))
        dr[channel].polygon(pts, fill=255)
        dr[channel].point(c, fill=255)
        dr[5].polygon(pts, fill=int(min(255, h * 8)))
        dr[5].point(c, fill=int(min(255, h * 8)))
    for o in v["objects"]:
        if o.get("hidden") or o["category"] not in ("word", "number"):
            continue
        if o["category"] == "word":
            core_in(o["quad"], 0)
        else:   # number: height only
            q = np.array(o["quad"], float) * scale_out
            if D.visible_part(q, W, H):
                k, h = D.core(q)
                dr[5].polygon([tuple(p) for p in k], fill=int(min(255, h * 8)))
                dr[5].point(tuple(np.mean(k, 0)), fill=int(min(255, h * 8)))
    for t in v.get("texts") or []:
        if t.get("hidden"):
            continue
        c = t["category"]
        if c in ("fingerprint", "label"):
            core_in(t["quad"], 1)
        elif c == "code":
            core_in(t["quad"], 2)
        elif c in ("title", "printed"):
            core_in(t["quad"], 3)
        elif c == "crossed":
            q = np.array(t["quad"], float) * scale_out
            if D.visible_part(q, W, H):
                dr[4].polygon([tuple(p) for p in q], fill=255)
    y = np.stack([np.asarray(i) for i in ims], -1)
    if off_list_unknown:
        y[..., 3] = 1
    return y


# PAGES_OTHER_ASPECT=p: share p of the pages taken with a camera of an aspect ratio other than 3:4, then reduced at the
# network input like detector.reduce_photo (ratio kept, bands of median grey). Width / height ratios drawn from
# the 36 photos that are not 3:4 portrait in a sample of 68 real photos (EXIF orientation applied): 3:4 portrait 32,
# longer portrait 13, nearly square 6, landscape 17.
P_OTHER_ASPECT = float(os.environ.get("PAGES_OTHER_ASPECT", 0))
ASPECT_RATIOS = (0.46, 0.47, 0.5, 0.56, 0.59, 0.61, 0.65, 0.65, 0.67, 0.67, 0.67, 0.67, 0.69, 0.81, 0.86, 0.89,
                  0.9, 1.0, 1.01, 1.04, 1.07, 1.07, 1.19, 1.27, 1.3, 1.36, 1.41, 1.5, 1.5, 1.5, 1.5, 1.56, 1.8, 2.06,
                  2.09, 2.17)


def generate_other_aspect(rng, rng_c, ex, par, fonts, test, scale):
    """Page photographed in a frame of ratio r (ASPECT_RATIOS, height 2592), fitted into the 3:4 frame
    (factor k, centred, bands of median grey); boxes and corners mapped into the 3:4 frame."""
    r = float(rng_c.choice(ASPECT_RATIOS))
    W, H = D.FRAME
    Wf, Hf = r * H, float(H)
    k = min(W / Wf, H / Hf)
    D.FRAME, D.FIT_WIDTH = (Wf, Hf), True
    try:
        img, v = generate(rng, ex, par, fonts, test, scale=scale * k)
    finally:
        D.FRAME, D.FIT_WIDTH = (W, H), False
    cw, ch = int(round(W * scale)), int(round(H * scale))
    ox, oy = (cw - img.width) // 2, (ch - img.height) // 2
    canvas_ = Image.new("L", (cw, ch), int(np.median(np.asarray(img))))
    canvas_.paste(img, (ox, oy))
    f = lambda pts: [(float(x * k + ox / scale), float(y * k + oy / scale)) for x, y in pts]  # noqa: E731
    for o in v["objects"] + v.get("texts", []) + v.get("fragments", []):
        o["quad"] = f(o["quad"])
    for c in v["cards"] or []:
        c["corners"] = f(c["corners"])
    v["frame_ratio"] = round(r, 3)
    return canvas_, v


def main():
    mode, output, count, rng_seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    test = "--test" in sys.argv
    opt = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None  # noqa: E731
    rng = np.random.default_rng(rng_seed)
    ex, par = G.load_emnist(train=not test)
    fonts = D.font_lists(test)
    if mode == "train":
        scale = 2 * D.NET_SIZE[0] / D.FRAME[0]
        X = np.zeros((count, D.NET_SIZE[1], D.NET_SIZE[0]), np.uint8)
        Y = np.zeros((count, D.OUT_SIZE[1], D.OUT_SIZE[0], 12), np.uint8)
        Y2 = np.zeros((count, D.OUT_SIZE[1], D.OUT_SIZE[0], len(V.Y2_CHANNELS)), np.uint8) \
            if V.EXTRAS and not HM.HALLER2 else None   # page mix: first-detector targets only
        YC = np.zeros((count, D.OUT_SIZE[1], D.OUT_SIZE[0], len(YC_CHANNELS)), np.uint8) if REASSIGNED_TARGETS else None
        meta = []
        rng_c = np.random.default_rng(rng_seed + 7_000_000)
        rng_m = np.random.default_rng(rng_seed + 9_000_000)   # layout modes (page_mix.draw_modes)
        jw = J.LogWriter(output, D.log_config(rng_seed, count, test, "pages"))
        for i in range(count):
            J.open_page("pages", i)
            if P_OTHER_ASPECT and rng_c.random() < P_OTHER_ASPECT:
                img, v = generate_other_aspect(rng, rng_c, ex, par, fonts, test, scale)
            elif HM.MODES_ACTIVE and HM.HALLER2:
                modes = HM.draw_modes(rng_m)
                if modes:   # page from the state before the page; main generator advanced as without a mode
                    state_ = copy.deepcopy(rng.bit_generator.state)
                    generate(rng, ex, par, fonts, test, scale=scale)
                    J.reopen_page()
                    r2 = np.random.default_rng(0)
                    r2.bit_generator.state = state_
                    HM.MODES = modes
                    try:
                        img, v = generate(r2, ex, par, fonts, test, scale=scale)
                    finally:
                        HM.MODES = set()
                else:
                    img, v = generate(rng, ex, par, fonts, test, scale=scale)
                J.record("mix_modes", ",".join(sorted(modes)))
            else:
                img, v = generate(rng, ex, par, fonts, test, scale=scale)
            jw.write(JR.finish_page(v, D.FRAME))
            X[i] = np.asarray(img.reduce(2))
            Y[i] = page_targets(v, D.OUT_SIZE[0] / D.FRAME[0])
            if Y2 is not None:
                Y2[i] = V.y2_targets(v, D.OUT_SIZE[0] / D.FRAME[0], D.OUT_SIZE, D.core)
            if YC is not None:
                YC[i] = reassigned_targets(v, D.OUT_SIZE[0] / D.FRAME[0])
            meta.append(dict(style=v["style"], defect=v["defect"], format=v["format"], support=v["support"],
                             n=v["n"], **({"frame_ratio": v["frame_ratio"]} if "frame_ratio" in v else {}),
                             **({k: v.get(k) for k in HM.META_KEYS} if HM.HALLER2 else {}),
                             **({"modes": v.get("modes", "")} if HM.MODES_ACTIVE else {})))
        jw.close()
        if YC is not None:   # reassigned channels: y (Haller-1, unchanged) + yc (YC_CHANNELS)
            np.savez_compressed(output, x=X, y=Y, yc=YC, meta=json.dumps(meta), yc_channels=json.dumps(YC_CHANNELS))
        elif Y2 is None:
            np.savez_compressed(output, x=X, y=Y, meta=json.dumps(meta))
        else:   # extra elements: y (12 channels, unchanged) + y2 (extra targets, page_extras.Y2_CHANNELS)
            np.savez_compressed(output, x=X, y=Y, y2=Y2, meta=json.dumps(meta), y2_channels=json.dumps(V.Y2_CHANNELS),
                                dist_scale=V.DIST_SCALE)
    else:
        os.makedirs(output, exist_ok=True)
        truth = {}
        jw = J.LogWriter(output, D.log_config(rng_seed, count, test, "pages"))
        for i in range(count):
            J.open_page("pages", i)
            img, v = generate(rng, ex, par, fonts, test, defect=opt("--defect"), style=opt("--style"),
                             fmt=opt("--format"), support=opt("--support"))
            name = f"u{rng_seed:03d}_{i:04d}.jpg"
            q = int(rng.integers(70, 95))
            J.record("jpeg_quality", q)
            J.record("image", name)
            jw.write(JR.finish_page(v, D.FRAME))
            img.save(os.path.join(output, name), quality=q)
            truth[name] = v
        jw.close()
        json.dump(truth, open(os.path.join(output, "ground_truth.json"), "w"), ensure_ascii=False,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))


if __name__ == "__main__":
    main()
