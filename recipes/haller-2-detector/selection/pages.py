"""
Pages of the selection bench: simulated color photos of handwritten seed backups, with their truth.

The bench picks one detector among the students trained with different seeds (see the README of this recipe).
Each page holds a fresh BIP39 seed written by hand on plain, lined or squared paper (one, two or three columns, or
two or three columns read by rows), on SeedSigner's printed backup card, or on the Haller printable card, with or
without the BIP32 fingerprint and the Word Check Code. Some pages carry a deliberate error (wrong word, missing word,
misspelled word, swapped words, invalid checksum, wrong fingerprint, wrong Word Check Code).

    # one plan: 572 pages, fully determined by its seed
    python pages.py generate OUT_DIR --seed 101 --emnist EMNIST_TEST.npz --fonts FONTS_DIR [--start I --end J]
    python pages.py plan PLAN.json --seed 101          # the list of pages and their criteria only
    python pages.py digest OUT_DIR --seed 101          # SHA-256 of a generated plan (images and truth)

Inputs (no file of this bench is distributed; everything is rebuilt from public sources):
- EMNIST_TEST.npz: the test split of EMNIST "byclass", converted by `python -m haller.emnist EMNIST_TEST.npz
  --download DIR --split test`. Capitals are drawn with EMNIST test letters, never seen in training.
- FONTS_DIR: the 49 handwriting fonts listed in fonts.sha256 (google/fonts), downloaded by
  `python -m haller.fonts FONTS_DIR --list recipes/haller-2-detector/selection/fonts.sha256`: 17 fonts for the
  lowercase pages, 32 for the cursive pages.
- The SeedSigner card template of this repository (data/cards) and the Haller printable card, drawn here (its
  12- and 24-word fronts as published on hallerseed.org).
- The Word Check Code of each seed comes from the published engine: a checkout of the SeedSigner fork
  (https://github.com/haller-project/seedsigner-haller) given by HALLER_SEEDSIGNER, as for tests/conftest.py.

The digest is the SHA-256 of the lines "<SHA-256 of the file>  <file name>" of every image and truth file of the
plan, sorted by name: two runs that give the same digest wrote the same files.

Output: OUT_DIR/<id>.jpg (1200 x 1600, JPEG of at most 250 kB), OUT_DIR/truth/<id>.json, and truth.json (all pages)
after the last page of the plan. Pages already written are skipped, so a plan can be generated in slices, in
parallel, and resumed.

Environment: Python 3.12, numpy 2.5.5, Pillow 13.0.0, scipy 1.18.1, pymupdf 2.2, embit (the digests of the recipe
depend on these versions).
"""
import argparse
import glob
import io
import itertools
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from haller.pages import card_template, compose, load_emnist  # noqa: E402

LOWERCASE_FONTS = ["PlaywriteAUNSW", "PlaywriteAUQLD", "PlaywriteAUSA", "PlaywriteAUTAS", "PlaywriteAUVIC",
                   "PlaywriteDEGrund", "PlaywriteDKUloopet", "PlaywriteFRModerne", "PlaywriteGBJ",
                   "PlaywriteGBS", "PlaywriteGBS-Italic", "PlaywriteITModerna", "PlaywriteNGModern",
                   "PlaywriteNZ", "PlaywriteNZBasic", "PlaywriteUSModern", "PlaywriteIS"]
CURSIVE_FONTS = ["PlaywriteAR", "PlaywriteAT", "PlaywriteBEVLG", "PlaywriteBEWAL", "PlaywriteBR", "PlaywriteCA",
                 "PlaywriteCL", "PlaywriteCO", "PlaywriteCU", "PlaywriteCZ", "PlaywriteDELA", "PlaywriteDESAS",
                 "PlaywriteDEVA", "PlaywriteDKLoopet", "PlaywriteES", "PlaywriteESDeco", "PlaywriteFRTrad",
                 "PlaywriteHR", "PlaywriteIE", "PlaywriteIN", "PlaywriteMX", "PlaywriteNL", "PlaywritePE",
                 "PlaywritePT", "PlaywriteRO", "PlaywriteSK", "PlaywriteTZ", "PlaywriteUSTrad", "PlaywriteVN",
                 "PlaywriteZA", "Meddon", "FleurDeLeah-Regular"]

OUT = (1200, 1600)          # the photo: portrait 3:4
PAGE = (1400, 1980)         # a sheet of paper (A5 at about 190 dpi)
HEX = "0123456789abcdef"
CODE_ALPHABET = "GHJKMNPQRSTUWXYZ"
WORDS = (ROOT / "data" / "bip39_english.txt").read_text().split()
INDEX = {w: i for i, w in enumerate(WORDS)}


# ---------------------------------------------------------------- plan

def plan(seed):
    """The pages of a plan (572): cells of criteria, each repeated in a few variants. The secondary criteria (line
    numbers, fingerprint, code, paper) are spread over the variants so that every value is covered."""
    pages = []

    def add(variants, **c):
        for v in range(variants):
            pages.append(dict(c, variant=v))

    # A. plain paper, no error: layout x words x writing x difficulty
    for layout, n, writing, diff in itertools.product(["1col", "2col", "3col", "rows"], [12, 24],
                                                      ["capitals", "lowercase", "cursive"], ["easy", "hard"]):
        add(3 if writing == "cursive" else 5, support="paper", layout=layout, words=n, writing=writing,
            difficulty=diff, error="none", group="A")
    # B. fingerprint x code on plain paper (one and two columns), easy
    for fp, code, n, writing in itertools.product([True, False], [True, False], [12, 24], ["capitals", "lowercase"]):
        add(3, support="paper", layout="1col" if n == 12 else "2col", words=n, writing=writing,
            difficulty="easy", error="none", fp=fp, code=code, group="B")
    # C. SeedSigner card (printed numbers, neither fingerprint nor code)
    for n, writing, diff in itertools.product([12, 24], ["capitals", "lowercase", "cursive"], ["easy", "hard"]):
        add(3 if writing == "cursive" else 4, support="seedsigner-card", layout="card", words=n, writing=writing,
            difficulty=diff, error="none", numbers=True, fp=False, code=False, group="C")
    # D. Haller card, filled in (fingerprint and code)
    for n, writing, diff in itertools.product([12, 24], ["capitals", "lowercase", "cursive"], ["easy", "hard"]):
        add(3 if writing == "cursive" else 4, support="haller-card", layout="card", words=n, writing=writing,
            difficulty=diff, error="none", numbers=True, fp=True, code=True, group="D")
    # E. Haller card, partly filled in (fingerprint only, code only, neither)
    for n, (fp, code), writing in itertools.product([12, 24], [(True, False), (False, True), (False, False)],
                                                    ["capitals", "lowercase"]):
        add(2, support="haller-card", layout="card", words=n, writing=writing, difficulty="easy",
            error="none", numbers=True, fp=fp, code=code, group="E")
    # F. errors: kind x support x words x writing (cursive on one-column paper only)
    errors = ["wrong-code", "wrong-fingerprint", "wrong-word", "missing-word", "unknown-word", "swapped-words",
              "bad-checksum"]
    for err in errors:
        for (support, layout), n, writing in itertools.product(
                [("paper", "1col"), ("paper", "2col"), ("haller-card", "card")], [12, 24],
                ["capitals", "lowercase", "cursive"]):
            if writing == "cursive" and layout != "1col":
                continue
            fp = code = None
            if err == "wrong-code":
                code = True
            if err == "wrong-fingerprint":
                fp = True
            if err == "bad-checksum":
                fp, code = False, False
            if support == "haller-card":
                fp = True if fp is None else fp
                code = True if code is None else code
            add(2, support=support, layout=layout, words=n, writing=writing, difficulty=None, error=err,
                fp=fp, code=code, group="F")
    # G. errors on the SeedSigner card (wrong word, missing word)
    for err, n, writing in itertools.product(["wrong-word", "missing-word"], [12, 24], ["capitals", "lowercase"]):
        add(1, support="seedsigner-card", layout="card", words=n, writing=writing, difficulty="easy", error=err,
            numbers=True, fp=False, code=False, group="G")

    rng = np.random.default_rng([seed, 1])
    for i, p in enumerate(pages):
        v = p["variant"]
        if p.get("difficulty") is None:
            p["difficulty"] = "hard" if (v + i) % 3 == 2 else "easy"
        if p.get("numbers") is None:
            p["numbers"] = bool((v + i) % 2) if p["support"] == "paper" else True
        if p.get("fp") is None:
            p["fp"] = [True, True, False][(v + i // 2) % 3]
        if p.get("code") is None:
            p["code"] = [True, False][(v + i // 3) % 2]
        if p["support"] == "paper":
            kinds = ["plain", "lined"] if p["difficulty"] == "easy" else ["plain", "lined", "squared", "squared"]
            p["paper"] = str(rng.choice(kinds))
        p["id"] = f"p{i + 1:04d}"
        p["seed"] = seed
    order = list(rng.permutation(len(pages)))     # generation order: any slice mixes all groups
    return [pages[j] for j in order]


# ---------------------------------------------------------------- seeds

def checksum_ok(words):
    cs = len(words) // 3
    v = 0
    for w in words:
        v = v << 11 | INDEX[w]
    import hashlib
    ent = (v >> cs).to_bytes(len(words) * 11 // 33 * 4, "big")
    return v & ((1 << cs) - 1) == hashlib.sha256(ent).digest()[0] >> (8 - cs)


def random_seed(n, rng):
    """A valid seed of n words: n random words, then the last one replaced by the first of 400 random words that
    makes the checksum valid."""
    while True:
        words = [WORDS[rng.integers(2048)] for _ in range(n)]
        for j in rng.permutation(2048)[:400]:
            words[-1] = WORDS[j]
            if checksum_ok(words):
                return words


def seed_fingerprint(words):
    """BIP32 fingerprint (8 hexadecimal digits) of the master key of the seed, without passphrase."""
    from embit import bip32, bip39
    return bip32.HDKey.from_seed(bip39.mnemonic_to_seed(" ".join(words))).my_fingerprint.hex()


def check_code(words):
    """Word Check Code of the seed (6 capitals), computed by the published engine."""
    checkout = os.environ.get("HALLER_SEEDSIGNER")
    if checkout:
        src = os.path.join(os.path.abspath(checkout), "src")
        if src not in sys.path:
            sys.path.insert(0, src)
    from seedsigner.helpers import haller
    return haller.check_code(list(words)).replace(" ", "")


def words_and_error(spec, rng):
    """(true seed, words written, detail of the error). bad-checksum: random words whose checksum is wrong (no true
    seed: the truth keeps the words written)."""
    n, err = spec["words"], spec["error"]
    words = random_seed(n, rng)
    written = list(words)
    detail = {}
    if err == "wrong-word":
        j = int(rng.integers(n))
        while written[j] == words[j]:
            written[j] = WORDS[int(rng.integers(2048))]
        detail = dict(position=j + 1, written=written[j], true=words[j])
    elif err == "missing-word":
        j = int(rng.integers(1, n - 1))
        detail = dict(position=j + 1, true=words[j])
        written = words[:j] + words[j + 1:]
    elif err == "unknown-word":
        candidates = [k for k, w in enumerate(words) if len(w) >= 5]
        j = int(rng.choice(candidates))
        w = words[j]
        for _ in range(100):
            mode = rng.integers(3)
            p = int(rng.integers(1, len(w) - 1))
            if mode == 0:     # two neighboring letters swapped
                f = w[:p] + w[p + 1] + w[p] + w[p + 2:]
            elif mode == 1:   # one letter replaced
                f = w[:p] + str(rng.choice([c for c in "abcdefghijklmnoprstuvwy" if c != w[p]])) + w[p + 1:]
            else:             # one letter left out
                f = w[:p] + w[p + 1:]
            if f not in INDEX and f != w:
                break
        written[j] = f
        detail = dict(position=j + 1, written=f, true=w)
    elif err == "swapped-words":
        j = int(rng.integers(n - 1))
        while words[j] == words[j + 1]:
            j = int(rng.integers(n - 1))
        written[j], written[j + 1] = words[j + 1], words[j]
        detail = dict(positions=[j + 1, j + 2])
    elif err == "bad-checksum":
        while True:
            written = [WORDS[int(rng.integers(2048))] for _ in range(n)]
            if not checksum_ok(written):
                break
        words = list(written)
    return words, written, detail


# ---------------------------------------------------------------- handwriting

class Sources:
    """EMNIST test digits and capitals, and the directory of the fonts."""

    def __init__(self, emnist, fonts):
        self.images, self.by_class = load_emnist(emnist)
        self.fonts = fonts
        self.files = {}
        for f in glob.glob(os.path.join(fonts, "*.ttf")):
            self.files[os.path.basename(f).split("[")[0].removesuffix(".ttf")] = f

    def font(self, name):
        if name not in self.files:
            raise SystemExit(f"font {name} missing from {self.fonts} (see fonts.sha256)")
        return self.files[name]


def emnist_glyph(src, idx, height, weight):
    """One EMNIST character (index idx) as dark ink on white, scaled to the height, stroke thickened or thinned."""
    a = src.images[idx]
    g = Image.fromarray(255 - a).crop(Image.fromarray(a).getbbox())
    g = g.resize((max(3, int(g.width * height / g.height)), max(5, int(height))), Image.BILINEAR)
    if weight > 0:
        g = g.filter(ImageFilter.MinFilter(2 * weight + 1))
    elif weight < 0:
        g = g.filter(ImageFilter.MaxFilter(3))
    return np.asarray(g.rotate(0, expand=True, fillcolor=255))


def shear(im, slant, base):
    s = math.tan(math.radians(slant))
    m = int(abs(s) * im.height) + 2
    im2 = Image.new("L", (im.width + 2 * m, im.height), 255)
    im2.paste(im, (m, 0))
    return im2.transform(im2.size, Image.AFFINE, (1, s, -s * base, 0, 1, 0), Image.BILINEAR, fillcolor=255)


def render_capitals(src, text, ids, height, weight, slant, spacing):
    """(image, baseline row) of a text in EMNIST capitals: ids[k] = EMNIST index of the glyph of letter k (None for
    a space)."""
    elems = [None if ch == " " else emnist_glyph(src, ids[k], height, weight) for k, ch in enumerate(text)]
    widths = [e.shape[1] if e is not None else int(height * 0.6) for e in elems]
    gaps = [int(height * spacing) for _ in elems]
    w = sum(widths) + sum(gaps) + int(height * 1.6)
    base = int(height * 1.4)
    h = base + int(height * 0.6)
    out = np.full((h, w), 255, np.uint8)
    x = int(height * 0.5)
    for k, (e, ew) in enumerate(zip(elems, widths)):
        if k:
            x += gaps[k]
        if e is not None:
            y = max(0, min(h - e.shape[0], base - e.shape[0]))
            xx = max(0, x)
            cw = min(e.shape[1], w - xx)
            out[y:y + e.shape[0], xx:xx + cw] = np.minimum(out[y:y + e.shape[0], xx:xx + cw], e[:, :cw])
        x += ew
    im = Image.fromarray(out)
    if slant:
        im = shear(im, slant, base)
    return im, base


def render_font(path, text, height, stroke, slant, lower=True):
    """(image, baseline row) of a text in a handwriting font (capital height about `height`)."""
    size = int(height * 1.25)
    f = ImageFont.truetype(path, size)
    t = text.lower() if lower else text
    w, h = int(size * (0.9 * len(t) + 3)), int(size * 2.4)
    base = int(size * 1.5)
    im = Image.new("L", (w, h), 255)
    ImageDraw.Draw(im).text((int(size * 0.4), base), t, font=f, fill=0, anchor="ls")
    bb = Image.eval(im, lambda v: 255 - v).getbbox()
    if bb:
        im = im.crop((0, 0, min(w, bb[2] + int(size * 0.4)), h))
    if stroke > 0:
        im = im.filter(ImageFilter.MinFilter(2 * stroke + 1))
    if slant:
        im = shear(im, slant, base)
    return im, base


def trim(a):
    cols = np.nonzero(a.min(0) < 200)[0]
    if len(cols) == 0:
        return a
    return a[:, max(0, cols[0] - 2):cols[-1] + 3]


def concat(pieces, height):
    """[(array, baseline, gap before)] -> (image, baseline): pieces trimmed and aligned on the baseline."""
    pieces = [(trim(a), b, g) for a, b, g in pieces]
    up = max(b for _, b, _ in pieces)
    down = max(a.shape[0] - b for a, b, _ in pieces)
    w = sum(a.shape[1] for a, _, _ in pieces) + sum(int(g * height) for _, _, g in pieces) + int(height)
    out = np.full((up + down, w), 255, np.float32)
    x = int(height * 0.4)
    for a, b, g in pieces:
        x += int(g * height)
        y = up - b
        out[y:y + a.shape[0], x:x + a.shape[1]] = np.minimum(out[y:y + a.shape[0], x:x + a.shape[1]], a)
        x += a.shape[1]
    return Image.fromarray(out.clip(0, 255).astype(np.uint8)), up


class Writer:
    """The hand of a page: EMNIST capitals or a handwriting font, constant over the page (stroke weight, slant,
    letter spacing), careful (easy pages) or quick (hard pages)."""

    def __init__(self, src, rng, writing, careful):
        self.src, self.rng = src, rng
        self.caps = writing == "capitals"
        self.weight = int(rng.choice([-1, 0, 0, 0, 1, 1]))
        self.slant = rng.normal(0, 5)
        self.spacing = rng.uniform(0.1, 0.25)
        rng.integers(9)                      # draw kept from the original generator (an unused default font)
        self.stroke = int(rng.choice([0, 1, 1, 2]))
        self.font = None
        if writing == "lowercase":
            self.font = src.font(str(rng.choice(LOWERCASE_FONTS)))
        elif writing == "cursive":
            self.font = src.font(str(rng.choice(CURSIVE_FONTS)))
        if not self.caps:
            self.stroke = int(rng.choice([0, 1, 1, 2]))
        self.careful = careful

    def _word(self, text, height):
        rng, src = self.rng, self.src
        slant = self.slant + rng.normal(0, 1)
        if self.caps and not text.isalpha():     # a line number before the word ("3.", "10)")
            num, _, w = text.rpartition(" ")
            if not w.isalpha():
                num, w = text, ""
            mn, bn = compose(num.upper(), height, src.images, src.by_class, rng, self.weight, slant, self.spacing)
            if not w:
                return Image.fromarray(mn), bn
            mw, bw = self._word(w, height)
            return concat([(np.asarray(mn, np.float32), bn, 0), (np.asarray(mw, np.float32), bw, 0.35)], height)
        if self.caps:
            t = text.upper()
            ids = [None if ch == " " else int(rng.choice(src.by_class[int(ch) if ch.isdigit()
                                                                       else 10 + ord(ch.upper()) - 65]))
                   for ch in t]
            return render_capitals(src, t, ids, height, self.weight, slant, self.spacing)
        return render_font(self.font, text, height, self.stroke, slant)

    def word(self, text, height):
        rng = self.rng
        h = height * (1 + rng.normal(0, 0.03 if self.careful else 0.08))
        m, base = self._word(text, h)
        m = np.asarray(m)
        if not self.caps:
            m = elastic(m, rng, 0.012 if self.careful else 0.025)
        return m, base

    def line(self, text, height, rng):
        """A fingerprint or code line, case kept; its random draws come from `rng`."""
        src = self.src
        if self.caps:
            m, base = compose(text.upper(), height, src.images, src.by_class, rng, self.weight,
                              self.slant + rng.normal(0, 1), self.spacing)
        else:
            m, base = render_font(self.font, text, height, self.stroke, self.slant + rng.normal(0, 1), lower=False)
        m = np.asarray(m)
        if not self.caps:
            m = elastic(m, rng, 0.01 if self.careful else 0.02)
        return m, base


def elastic(m, rng, amp):
    """Smooth random warp of a rendered word (a hand is less regular than a font); amplitude `amp` as a fraction of
    the image height."""
    if amp <= 0:
        return m
    from scipy.ndimage import gaussian_filter, map_coordinates
    a = np.asarray(m, np.float32)
    h, w = a.shape
    s = max(3.0, h * 0.18)
    dx = gaussian_filter(rng.normal(0, 1, (h, w)), s)
    dy = gaussian_filter(rng.normal(0, 1, (h, w)), s)
    dx *= amp * h / (np.abs(dx).max() + 1e-6)
    dy *= amp * h / (np.abs(dy).max() + 1e-6)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = map_coordinates(a, [yy + dy, xx + dx], order=1, mode="constant", cval=255)
    return out.astype(np.uint8)


def lay(alpha, m, base, x, yb, angle):
    """Ink of the text m (255 = paper) added to the alpha layer, baseline at yb, rotated by `angle` degrees."""
    im = Image.fromarray(np.asarray(m, np.uint8)).rotate(float(angle), expand=False, fillcolor=255,
                                                         resample=Image.BILINEAR)
    a = 1 - np.asarray(im, np.float32) / 255
    x, y = int(round(x)), int(round(yb - base))
    h, w = a.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(alpha.shape[1], x + w), min(alpha.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    alpha[y0:y1, x0:x1] = np.maximum(alpha[y0:y1, x0:x1], a[y0 - y:y1 - y, x0 - x:x1 - x])


def shrink(m, base, width):
    if m.shape[1] <= width:
        return m, base
    f = width / m.shape[1]
    m = np.asarray(Image.fromarray(m).resize((max(5, int(m.shape[1] * f)), max(5, int(m.shape[0] * f)))))
    return m, int(base * f)


# ---------------------------------------------------------------- supports

def paper_rgb(rng, h, w, kind, step, y0):
    """Paper in color (float 0-255): slightly tinted white, blue-gray lines (lined, sometimes a red margin) or
    squares."""
    tint = np.array([rng.uniform(238, 252), rng.uniform(236, 250), rng.uniform(226, 246)])
    im = Image.new("RGB", (w, h), tuple(int(t) for t in tint))
    d = ImageDraw.Draw(im)
    blue = (int(rng.uniform(120, 170)), int(rng.uniform(150, 190)), int(rng.uniform(195, 225)))
    if kind == "lined":
        lw = int(rng.integers(1, 3))
        for yy in np.arange(y0 % step, h, step):
            d.line([(0, yy), (w, yy)], fill=blue, width=lw)
        if rng.random() < 0.4:
            xm = int(w * rng.uniform(0.05, 0.08))
            d.line([(xm, 0), (xm, h)], fill=(220, 120, 130), width=2)
    elif kind == "squared":
        c = step / int(rng.choice([2, 4]))
        light = tuple(int(v + (255 - v) * 0.35) for v in blue)
        for yy in np.arange(y0 % c, h, c):
            d.line([(0, yy), (w, yy)], fill=light, width=1)
        for xx in np.arange(0, w, c):
            d.line([(xx, 0), (xx, h)], fill=light, width=1)
    a = np.asarray(im, np.float32)
    a += rng.normal(0, 1.5, (h, w, 1))     # grain of the paper
    return a


def paper_page(spec, hand, written, rng, fp, code):
    """Handwritten list on a sheet: (paper RGB, ink alpha, layout). fp, code: texts written, or None. Layouts: 1, 2
    or 3 columns filled column by column, or `rows` (2 or 3 columns read row by row)."""
    W, H = PAGE
    n = len(written)
    numbers = spec["numbers"]
    layout = spec["layout"]
    ncol = {"1col": 1, "2col": 2, "3col": 3}.get(layout)
    if layout == "rows":
        ncol = 3 if (spec["words"] == 24 and rng.random() < 0.4) else 2
    rows = -(-spec["words"] // ncol)
    height = rng.uniform(52, 78) if ncol == 1 else (rng.uniform(44, 62) if ncol == 2 else rng.uniform(38, 52))
    step = height * rng.uniform(1.6, 2.0)
    ytop = rng.uniform(0.06, 0.12) * H
    extra = (1.4 if code else 0) + (1.5 if fp else 0)
    if (rows + extra) * step + ytop > 0.93 * H:
        f = 0.93 * H / ((rows + extra) * step + ytop)
        height, step = height * f, step * f
    careful = hand.careful
    y_lines = ytop + height * 1.2
    paper = paper_rgb(rng, H, W, spec.get("paper", "plain"), step, y_lines)
    alpha = np.zeros((H, W), np.float32)
    xg = rng.uniform(0.07, 0.12) * W
    colw = (W - xg - 0.03 * W) / ncol
    fmt = str(rng.choice(["{}.", "{})", "{}"])) if numbers else None
    drift = rng.normal(0, 0.4 if careful else 1.2)      # drift of the baseline (degrees)
    # a missing word shifts the following ones (continuous numbering, as a copy that skips a line)
    for slot, w in enumerate(written):
        if layout == "rows":
            row, col = divmod(slot, ncol)
        else:
            col, row = divmod(slot, rows)
        text = (fmt.format(slot + 1) + " " + w) if numbers else w
        m, base = hand.word(text, height)
        m, base = shrink(m, base, 0.95 * colw)
        x = xg + col * colw + rng.normal(0, height * (0.05 if careful else 0.15))
        yb = y_lines + row * step + rng.normal(0, height * (0.03 if careful else 0.08)) \
            + math.tan(math.radians(drift)) * (x - xg)
        lay(alpha, m, base, x, yb, rng.normal(0, 0.8 if careful else 2.2))
    last = n - 1
    if layout == "rows":
        last_row, last_col = divmod(last, ncol)
    else:
        last_col, last_row = divmod(last, rows)
    y_next = y_lines + last_row * step
    if layout != "rows" and ncol > 1:
        y_next = y_lines + (rows - 1) * step
    if code:
        rc = np.random.default_rng(rng.integers(1 << 32))
        m, base = hand.line(code, height * rc.uniform(0.8, 1.0), rc)
        x = xg + last_col * colw + rc.uniform(0, 0.12) * colw
        x = min(x, W - m.shape[1] - 10)
        y_next += step * rc.uniform(1.0, 1.4)
        lay(alpha, m, base, x, y_next, rc.normal(0, 0.8 if careful else 1.8))
    if fp:
        rf = np.random.default_rng(rng.integers(1 << 32))
        m, base = hand.line(fp, height * rf.uniform(0.8, 1.05), rf)
        m, base = shrink(m, base, 0.85 * W)
        x = min(xg + rf.uniform(0, 0.25) * W, W - m.shape[1] - 10)
        y_next += step * rf.uniform(1.1, 1.6)
        lay(alpha, m, base, x, y_next, rf.normal(0, 0.8 if careful else 1.8))
    return paper, alpha, dict(ncol=ncol, rows=rows, format=fmt)


# The Haller printable card (front, 12 or 24 words, two columns), in millimeters from its top left corner, as
# published on hallerseed.org: numbered writing lines, then the Word Check Code line and the fingerprint line.
CARD_DPI = 305
PX_MM = CARD_DPI / 25.4


def haller_card(n):
    W, step, margin, num_w, num_gap = 92.0, 7.2, 5.0, 7.5, 1.2
    rows = n // 2
    colw = (W - 2 * margin) / 2
    x_txt = margin + num_w + num_gap
    y1 = margin + 0.75 * step + 2.0
    words, numbers = [], []
    for k in range(n):
        c, r = divmod(k, rows)
        x = margin + c * colw
        yk = y1 + r * step
        numbers.append((x + num_w, yk, str(k + 1)))
        words.append((x + num_w + num_gap, x + colw - 2.5, yk))
    x0, x1, yd = words[-1]
    y_code = yd + 1.4 * step
    code = dict(x0=x0, x1=min(x0 + 34.0, x1), y=y_code, y_label=y_code + 4.2)
    y_fp = code["y_label"] + 2.0 + 6.0
    fp = dict(x0=x_txt, x1=x_txt + 38.0, y=y_fp, y_label=y_fp + 4.2)
    H = fp["y_label"] + 0.8 + margin
    return dict(size=(W, round(H, 1)), step=step, words=words, numbers=numbers, code=code, fp=fp)


def haller_card_svg(g):
    W, H = g["size"]

    def text(x, y, t, size, color, anchor="start", bold=False):
        weight = ' font-weight="bold"' if bold else ""
        return (f'<text x="{x:.2f}" y="{y:.2f}" font-family="Helvetica" font-size="{size / 0.72:.2f}"{weight} '
                f'fill="{color}" text-anchor="{anchor}">{t}</text>')

    def rule(x0, x1, y):
        return f'<line x1="{x0:.2f}" y1="{y:.2f}" x2="{x1:.2f}" y2="{y:.2f}" stroke="#b4b4b4" stroke-width="0.2"/>'

    e = [f'<rect x="0.15" y="0.15" width="{W - 0.3:.2f}" height="{H - 0.3:.2f}" rx="3" ry="3" fill="white" '
         f'stroke="#9c9c9c" stroke-width="0.25"/>']
    fp, code = g["fp"], g["code"]
    e.append(rule(fp["x0"], fp["x1"], fp["y"]))
    e.append(text(fp["x0"], fp["y_label"], "FINGERPRINT", 1.4, "#a6a6a6"))
    for (xn, yn, t), (a, b, yl) in zip(g["numbers"], g["words"]):
        e.append(text(xn, yn, t + ".", 3.4, "#1e1e1e", anchor="end", bold=True))
        e.append(rule(a, b, yl))
    e.append(rule(code["x0"], code["x1"], code["y"]))
    e.append(text(code["x0"], code["y_label"], "WORD CHECK", 1.4, "#a6a6a6"))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}mm" height="{H}mm" viewBox="0 0 {W} {H}">\n'
            + "\n".join(e) + "\n</svg>\n")


_card_raster = {}


def haller_card_raster(n):
    """The printed card in gray (float array, 255 = paper)."""
    if n not in _card_raster:
        import pymupdf
        doc = pymupdf.open(stream=haller_card_svg(haller_card(n)).encode(), filetype="svg")
        pix = doc[0].get_pixmap(dpi=CARD_DPI, colorspace=pymupdf.csGRAY, alpha=False)
        _card_raster[n] = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).astype(np.float32)
    return _card_raster[n].copy()


def writing_height_mm(rng, step):
    """Height of the capitals (or ascenders) written on a line of spacing `step`: about 4.6 mm (3.2 to 6.2), at most
    60 to 85 % of the spacing."""
    h = float(np.clip(rng.normal(4.6, 0.7), 3.2, 6.2))
    return min(h, step * rng.uniform(0.6, 0.85))


def haller_card_page(spec, hand, written, rng, fp, code):
    """The Haller printable card filled in by hand."""
    g = haller_card(spec["words"])
    printed = haller_card_raster(spec["words"])
    alpha = np.zeros(printed.shape, np.float32)
    h = writing_height_mm(rng, g["step"]) * PX_MM
    careful = hand.careful
    for k, w in enumerate(written):
        x0, x1, yl = g["words"][k]
        m, base = hand.word(w, h * rng.uniform(0.95, 1.05))
        m, base = shrink(m, base, (x1 - x0 + 3.0) * PX_MM)
        x = (x0 + rng.uniform(-0.5, 2.0 if careful else 3.5)) * PX_MM
        yb = (yl - rng.uniform(0.15, 0.9 if careful else 1.4)) * PX_MM
        lay(alpha, m, base, x, yb, rng.normal(0, 0.8 if careful else 2.0))
    for field, text in (("code", code), ("fp", fp)):
        if not text:
            continue
        x0, x1, yl = g[field]["x0"], g[field]["x1"], g[field]["y"]
        r2 = np.random.default_rng(rng.integers(1 << 32))
        m, base = hand.line(text, h * r2.uniform(0.85, 1.0), r2)
        m, base = shrink(m, base, (x1 - x0 + 4.0) * PX_MM)
        lay(alpha, m, base, (x0 + r2.uniform(-0.5, 2.0)) * PX_MM, (yl - r2.uniform(0.15, 0.9)) * PX_MM,
            r2.normal(0, 0.8 if careful else 1.6))
    tint = np.array([rng.uniform(240, 253), rng.uniform(238, 251), rng.uniform(230, 247)])
    paper = (printed[..., None] / 255.0) * tint + rng.normal(0, 1.2, printed.shape + (1,))
    return paper, alpha, dict()


def seedsigner_card_page(spec, hand, written, rng):
    """SeedSigner's printed backup card (12 or 24 words, haller.pages.card_template)."""
    t = card_template(spec["words"])
    printed = np.asarray(t["img"], np.float32)
    alpha = np.zeros(printed.shape, np.float32)
    h0 = t["spacing"] * rng.uniform(0.5, 0.75)
    careful = hand.careful
    for k, w in enumerate(written):
        x0, x1, yl = t["lines"][k]
        m, base = hand.word(w, h0 * rng.uniform(0.96, 1.04))
        m, base = shrink(m, base, x1 - x0 + 10)
        x = x0 + rng.uniform(-0.25, 0.1 if careful else 0.3) * h0
        yb = yl - rng.uniform(0, 0.15 if careful else 0.3) * h0
        lay(alpha, m, base, x, yb, rng.normal(0, 0.8 if careful else 2.0))
    tint = np.array([rng.uniform(240, 253), rng.uniform(238, 251), rng.uniform(232, 248)])
    paper = (printed[..., None] / 255.0) * tint + rng.normal(0, 1.2, printed.shape + (1,))
    return paper, alpha, dict()


INKS = {  # color (RGB) and opacity range
    "blue-ballpoint": ((28, 42, 128), (0.85, 1.0)),
    "black-ballpoint": ((22, 22, 28), (0.85, 1.0)),
    "black-gel": ((12, 12, 14), (0.92, 1.0)),
    "blue-felt-tip": ((20, 50, 150), (0.9, 1.0)),
    "pencil": ((70, 70, 76), (0.75, 0.9)),
}


def ink_rgb(paper, alpha, rng, hard):
    names = list(INKS)
    p = np.array([0.38, 0.3, 0.14, 0.1, 0.08 if hard else 0.0])
    name = str(rng.choice(names, p=p / p.sum()))
    color, (o0, o1) = INKS[name]
    a = (alpha * rng.uniform(o0, o1))[..., None]
    out = paper * (1 - a) + np.array(color, np.float32) * a
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), name


# ---------------------------------------------------------------- the shot

def table(rng, w, h):
    from scipy.ndimage import gaussian_filter
    colors = [(118, 84, 56), (150, 112, 76), (62, 62, 66), (96, 98, 102), (172, 170, 164), (206, 202, 194),
              (40, 44, 58), (88, 70, 60)]
    c = np.array(colors[int(rng.integers(len(colors)))], np.float32)
    low = gaussian_filter(rng.normal(0, 1, (h // 8, w // 8)), 6)
    low = np.kron(low / (np.abs(low).max() + 1e-6), np.ones((8, 8)))[:h, :w]
    a = c[None, None, :] * (1 + 0.08 * low[..., None])
    if rng.random() < 0.35:   # wood grain
        yy = np.arange(h)[:, None]
        v = np.sin(yy / rng.uniform(6, 14) + 3 * gaussian_filter(rng.normal(0, 1, (h, 1)), 20))
        a *= (1 + 0.05 * v)[..., None]
    return a


def homography(src, dst):
    a, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        a.append([u, v, 1, 0, 0, 0, -x * u, -x * v])
        a.append([0, 0, 0, u, v, 1, -y * u, -y * v])
        b += [x, y]
    return np.linalg.solve(np.array(a, float), np.array(b, float))


def shoot(page, rng, hard, card):
    """Color photo (OUT) of the page lying on a table: framing, rotation, perspective, shadow of the page,
    lighting gradient, exposure, white balance, vignetting, a cast shadow on hard pages, blur, noise."""
    from scipy.ndimage import gaussian_filter
    W, H = OUT
    if card:
        hp = H * rng.uniform(0.55 if hard else 0.6, 0.82)
    else:
        hp = H * rng.uniform(0.7 if hard else 0.78, 0.95)
    wp = hp * page.width / page.height
    if wp > 0.94 * W:
        hp *= 0.94 * W / wp
        wp = hp * page.width / page.height
    ang = math.radians(float(np.clip(rng.normal(0, 4.5 if hard else 2.0), -9, 9)))
    cx = W / 2 + rng.normal(0, 0.025 * W)
    cy = H / 2 + rng.normal(0, 0.02 * H)
    corners = np.array([(-wp / 2, -hp / 2), (wp / 2, -hp / 2), (wp / 2, hp / 2), (-wp / 2, hp / 2)])
    rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    persp = rng.uniform(-1, 1, (4, 2)) * hp * (0.06 if hard else 0.022)
    dst = corners @ rot.T + (cx, cy) + persp
    for _ in range(20):      # the page stays in the frame (1 % margin)
        if dst[:, 0].min() > 0.01 * W and dst[:, 0].max() < 0.99 * W and dst[:, 1].min() > 0.01 * H \
                and dst[:, 1].max() < 0.99 * H:
            break
        dst = (dst - (W / 2, H / 2)) * 0.97 + (W / 2, H / 2)
    src = [(0, 0), (page.width, 0), (page.width, page.height), (0, page.height)]
    s2 = 2                   # drawn at twice the size, then reduced (antialiasing)
    coef2 = homography(src, [tuple(p * s2) for p in dst])
    big = page.transform((W * s2, H * s2), Image.PERSPECTIVE, tuple(coef2), Image.BILINEAR)
    mask = Image.new("L", page.size, 255).transform((W * s2, H * s2), Image.PERSPECTIVE, tuple(coef2),
                                                    Image.BILINEAR, fillcolor=0)
    big = big.resize((W, H), Image.LANCZOS)
    mask = np.asarray(mask.resize((W, H), Image.BILINEAR), np.float32)[..., None] / 255
    ground = table(rng, W, H)
    shadow = gaussian_filter(mask[..., 0], 6)
    shadow = np.roll(np.roll(shadow, int(rng.integers(2, 8)), 0), int(rng.integers(-5, 6)), 1)
    ground *= (1 - 0.35 * shadow)[..., None]
    a = np.asarray(big, np.float32) * mask + ground * (1 - mask)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = 0.7 if hard else 0.3
    gx, gy = rng.uniform(-g, g, 2)
    light = np.clip(1 + gx * (xx / W - 0.5) + gy * (yy / H - 0.5), 0.35, 1.4)
    light *= rng.uniform(0.62 if hard else 0.8, 1.0)
    r = (xx / W - 0.5) ** 2 + (yy / H - 0.5) ** 2
    light *= 1 - rng.uniform(0.05, 0.25) * r / 0.5
    t = rng.uniform(-1, 1) * (0.09 if hard else 0.05)   # warm (t > 0) or cold
    balance = np.array([1 + t, 1.0, 1 - 1.2 * t], np.float32)
    a = a * light[..., None] * balance
    if hard and rng.random() < 0.5:
        x0 = rng.uniform(0.1, 0.9) * W
        th = rng.uniform(-0.6, 0.6)
        edge = (xx - W / 2) * math.cos(th) + (yy - H / 2) * math.sin(th) + W / 2 - x0
        s = 1 / (1 + np.exp(-edge / rng.uniform(15, 50)))
        a *= (1 - rng.uniform(0.25, 0.45) * s)[..., None]
    a = np.clip(a, 0, 255)
    im = Image.fromarray(a.astype(np.uint8))
    blur = rng.uniform(0.9, 1.7) if hard else rng.uniform(0.3, 0.8)
    im = im.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(im, np.float32)
    s = rng.uniform(2.5, 4.5) if hard else rng.uniform(1.5, 3.0)
    a += rng.normal(0, s, (H, W, 1)) + rng.normal(0, s * 0.35, (H, W, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), dict(
        angle=round(math.degrees(ang), 2), blur=round(float(blur), 2), noise=round(float(s), 2),
        height=round(float(hp / H), 3))


def jpeg(im, target=150_000, cap=250_000):
    """JPEG of at most `cap` bytes, as close as possible to `target` (quality 88 to 58)."""
    for q in (88, 85, 82, 79, 76, 73, 70, 66, 62):
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=q, optimize=True, progressive=True, subsampling=2)
        if buf.tell() <= target:
            return buf.getvalue(), q
        last = (buf.getvalue(), q)
    if len(last[0]) > cap:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=58, optimize=True, progressive=True, subsampling=2)
        return buf.getvalue(), 58
    return last


# ---------------------------------------------------------------- one page

def generate_page(spec, src, out):
    rng = np.random.default_rng([spec["seed"], int(spec["id"][1:])])
    hard = spec["difficulty"] == "hard"
    words, written, detail = words_and_error(spec, rng)
    valid = checksum_ok(words)
    fp_true = seed_fingerprint(words) if valid else None
    code_true = check_code(words) if valid else None
    hand = Writer(src, rng, spec["writing"], careful=not hard)
    fp_written = code_written = fp_text = code_text = None
    card = spec["support"] != "paper"
    if spec["fp"] and fp_true:
        fp_written = fp_true
        if spec["error"] == "wrong-fingerprint":
            j = int(rng.integers(8))
            fp_written = fp_true[:j] + str(rng.choice([c for c in HEX if c != fp_true[j]])) + fp_true[j + 1:]
        caps = spec["writing"] == "capitals" or rng.random() < 0.3
        fp_text = fp_written.upper() if caps else fp_written
        if not card:
            prefix = str(rng.choice(["", "", "", "fp ", "fingerprint ", "xfp "]))
            fp_text = (prefix.upper() if caps else prefix) + fp_text
    if spec["code"] and code_true:
        code_written = code_true
        if spec["error"] == "wrong-code":
            j = int(rng.integers(6))
            code_written = code_true[:j] + str(rng.choice([c for c in CODE_ALPHABET if c != code_true[j]])) \
                + code_true[j + 1:]
        code_text = code_written[:3] + " " + code_written[3:] if rng.random() < 0.8 else code_written
        if spec["writing"] != "capitals" and rng.random() < 0.15:
            code_text = code_text.lower()
    if spec["support"] == "paper":
        paper, alpha, layout = paper_page(spec, hand, written, rng, fp_text, code_text)
    elif spec["support"] == "haller-card":
        paper, alpha, layout = haller_card_page(spec, hand, written, rng, fp_text, code_text)
    else:
        paper, alpha, layout = seedsigner_card_page(spec, hand, written, rng)
    page, ink = ink_rgb(paper, alpha, rng, hard)
    photo, shot = shoot(page, rng, hard, card)
    data, q = jpeg(photo)
    pid = spec["id"]
    with open(os.path.join(out, pid + ".jpg"), "wb") as f:
        f.write(data)
    truth = {k: spec[k] for k in ("id", "seed", "group", "variant", "support", "layout", "words", "writing",
                                  "difficulty", "error", "numbers")}
    truth.update(paper=spec.get("paper"), fingerprint=bool(fp_text), code=bool(code_text), rotation=0,
                 true_seed=list(words), seed_valid=valid, words_written=list(written), error_detail=detail or None,
                 fingerprint_true=fp_true, fingerprint_written=fp_written, fingerprint_text=fp_text,
                 code_true=code_true, code_written=code_written, code_text=code_text, ink=ink,
                 font=os.path.basename(hand.font) if hand.font else None, shot=shot, layout_detail=layout,
                 bytes=len(data), jpeg_quality=q)
    with open(os.path.join(out, "truth", pid + ".json"), "w") as f:
        json.dump(truth, f, indent=1)
    return truth


def collect(out, pages):
    """truth.json of the plan once every page is written."""
    files = [os.path.join(out, "truth", p["id"] + ".json") for p in pages]
    if all(os.path.exists(f) for f in files):
        truth = {}
        for f in files:
            with open(f) as fh:
                t = json.load(fh)
            truth[t["id"] + ".jpg"] = t
        with open(os.path.join(out, "truth.json"), "w") as fh:
            json.dump(truth, fh)
        return len(truth)
    return 0


def digest(out, pages):
    import hashlib
    lines = []
    for spec in pages:
        for name in (spec["id"] + ".jpg", os.path.join("truth", spec["id"] + ".json")):
            with open(os.path.join(out, name), "rb") as f:
                lines.append(f"{hashlib.sha256(f.read()).hexdigest()}  {name}")
    return hashlib.sha256("\n".join(sorted(lines, key=lambda x: x.split("  ")[1])).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("plan", "generate", "digest"))
    p.add_argument("out")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--emnist")
    p.add_argument("--fonts")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    a = p.parse_args()
    pages = plan(a.seed)
    if a.command == "plan":
        with open(a.out, "w") as f:
            json.dump(pages, f, indent=0)
        print(len(pages), "pages")
        return
    if a.command == "digest":
        print(f"{digest(a.out, pages)}  seed {a.seed}, {len(pages)} pages")
        return
    if not (a.emnist and a.fonts):
        p.error("generate needs --emnist and --fonts")
    os.makedirs(os.path.join(a.out, "truth"), exist_ok=True)
    src = Sources(a.emnist, a.fonts)
    for spec in pages[a.start:a.end]:
        if os.path.exists(os.path.join(a.out, "truth", spec["id"] + ".json")):
            continue
        t = generate_page(spec, src, a.out)
        print(spec["id"], t["bytes"], flush=True)
    n = collect(a.out, pages)
    if n:
        print(f"truth.json: {n} pages")


if __name__ == "__main__":
    main()
