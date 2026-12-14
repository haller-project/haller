"""
Composed-font hand of the synthetic strips (haller.strips --hand composed).

A word is written with a handwriting font, but letter by letter: every letter
gets its own size, baseline offset and rotation, and is placed after the ink
of the previous one at the font's natural gap plus noise, or touching it. The
word is then deformed by a smooth displacement field, re-traced around its
skeleton with a pen (ballpoint, gel, felt-tip or pencil: width, pressure,
density, skips), and enlarged, so that two occurrences of a letter are never
identical and the strokes look drawn rather than printed.

The writing parameters of a hand come from the page generator that produced
these hands in the first place: a full page (paper, layout, words, pen,
camera...) is drawn, and only its writing part is kept. The page draw is
reproduced here call for call, including the values this module does not use,
so that the same seed gives the same hands. Its tables (card templates, the
coverage of a reserve of pre-generated words, fonts of the stroke-based
writing source) are in data/composed_page_draws.json; pages drawn with another
writing source than a font are drawn again, as in the original generator.

Fonts: the handwriting fonts of haller.fonts (google/fonts), laid out with
Pillow's basic layout engine (see haller.strips.basic_text_layout).
"""
import json
import math
import os
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
TABLES = os.path.join(DATA, "composed_page_draws.json")

PAGE_PX_MM = 12.0          # resolution of the page textures of the page generator
SCALE = 0.5                # words composed at half that resolution, then enlarged (faster, same parameters)
OVERSAMPLING = 2.0         # composition and re-tracing at twice the resolution, then reduction
CARD_MM = (63.8, 89.0)
SHEET_FORMATS = {"a5": (148, 210), "a6": (105, 148), "notebook": (90, 140), "index-card": (127, 203)}
PEN_WIDTH_FACTOR = 1.25
DEFAULT_STYLES = (("upper", 0.55), ("lower", 0.30), ("cursive", 0.15))

# Fonts. Calligraphic fonts with ornate capitals are not used for detached writing; cursive pages use legible
# cursives only (prefixes of file names). Fonts whose x-height is below 0.25 em are not used at all.
ORNATE = ("Allison", "AreYouSerious", "Arizonia", "Babylonica", "BilboSwashCaps", "Bonbon", "BonheurRoyale",
          "ButterflyKids", "Caramel", "Carattere", "Cherish", "Devonshire", "Estonia", "EuphoriaScript",
          "Explora", "Fuggles", "GreyQo", "HerrVonMuellerhoff", "HomemadeApple", "ImperialScript",
          "IngridDarling", "Inspiration", "IslandMoments", "Licorice", "LoveLight", "MeowScript", "MoonDance",
          "MrsSheppards", "MySoul", "Niconne", "Ole-", "Petemoss", "PrincessSofia", "PuppiesPlay", "Qwigley",
          "RougeScript", "RugeBoogie", "Ruthie", "SassyFrass", "Sevillana", "Shalimar", "Splash", "Stalemate",
          "Tangerine", "TheNautigal", "VujahdayScript", "Waterfall", "Whisper")
LEGIBLE_CURSIVES = ("Playwrite", "DancingScript", "Sofia-", "Satisfy", "Charmonman", "Felipa", "BetaniaPatmos",
                    "Montez", "Cookie", "Damion", "Rochester", "Ephesis")
MIN_X_HEIGHT = 0.25
MAX_LETTER_GAP = 0.7       # largest blank inside a word, in heights of its ink box

# Writing sources of the page generator other than fonts, and their shares: pages drawn with them are drawn again.
OTHER_SOURCES = ("reserve", "stroke")
SOURCE_SHARES = {"reserve": 0.25, "stroke": 0.25}
SOURCE_SHARES_LOWER = {"reserve": 0.55, "stroke": 0.35}
# Stroke-based writing source: names of its single-stroke fonts (only their number and order matter here).
STROKE_CURSIVES = ["HersheyScript1", "EMSAllure"]
STROKE_DETACHED = ["EMSReadability", "EMSReadabilityItalic", "EMSFelix"]
STROKE_DETACHED_STYLE = {"upper": ["EMSReadability", "EMSReadabilityItalic"],
                         "lower": ["EMSReadability", "EMSFelix"]}
# Written fingerprint of the page (only its presence and the rows it takes in a list matter here).
FINGERPRINT_SHARE = 0.5
FINGERPRINT_LABELS = {"Fingerprint:": 0.40, "fingerprint:": 0.14, "FINGERPRINT:": 0.08, "Fingerprint": 0.06,
                      "FP:": 0.08, "fp:": 0.06, "FP": 0.03, "Master fingerprint:": 0.05, "MFP:": 0.03, "XFP:": 0.04,
                      "xfp:": 0.03}
LIST_POSITIONS = {"top": 0.38, "bottom": 0.50, "word-line": 0.06, "margin": 0.06}
ALIGNMENTS = {"left": 0.5, "words": 0.3, "center": 0.2}
TEMPLATE_POSITIONS = ("empty-box", "bottom", "top", "margin")
CARD_TEMPLATE_SHARE = 0.9   # share of the cards drawn that are a printed template rather than the SeedSigner card


# ---------------------------------------------------------------------------------------------- fonts

_X_HEIGHTS = {}


def x_height(path: str) -> float:
    """Height of the "x" of a font, in em (0.5 when the font cannot be measured)."""
    if path not in _X_HEIGHTS:
        try:
            box = ImageFont.truetype(path, 100).getbbox("x", anchor="ls")
            _X_HEIGHTS[path] = max(0.2, -box[1] / 100)
        except Exception:
            _X_HEIGHTS[path] = 0.5
    return _X_HEIGHTS[path]


def font_lists(directory: str, cursive_names: set) -> dict:
    """{"cursive": paths, "detached": paths} of the fonts of a directory."""
    names = sorted(f for f in os.listdir(directory) if f.lower().endswith((".ttf", ".otf")))
    names = [f for f in names if x_height(os.path.join(directory, f)) >= MIN_X_HEIGHT]
    cursive = [os.path.join(directory, f) for f in names if f in cursive_names]
    detached = [os.path.join(directory, f) for f in names if f not in cursive_names]
    return {"cursive": cursive or detached,
            "detached": [p for p in detached if not os.path.basename(p).startswith(ORNATE)]}


def load_tables(path: str = TABLES) -> dict:
    with open(path) as f:
        t = json.load(f)
    for s in t["word_reserve"]:
        s["words"] = frozenset(s["words"])
        s["numbers"] = frozenset(s["numbers"])
        s["hex"] = frozenset(s["hex"])
    return t


# ---------------------------------------------------------------------------------------------- page draw

def _pick(rng, values, p=None):
    return values[rng.choice(len(values), p=p)]


def _pick_weighted(rng, table: dict):
    keys = list(table)
    p = np.array([table[k] for k in keys], float)
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


def mnemonic(entropy: bytes) -> list:
    """Indices in the BIP39 list of the words of an entropy (checksum: first bits of its SHA-256)."""
    import hashlib
    n = len(entropy) * 8
    bits = int.from_bytes(entropy, "big") << (n // 32)
    bits |= hashlib.sha256(entropy).digest()[0] >> (8 - n // 32)
    count = (n + n // 32) // 11
    return [(bits >> (11 * (count - 1 - i))) & 2047 for i in range(count)]


def bip32_fingerprint(words: list) -> str:
    """Fingerprint (8 hexadecimal digits) of the BIP32 master key of BIP39 words, without passphrase (embit)."""
    from embit import bip32, bip39
    root = bip32.HDKey.from_seed(bip39.mnemonic_to_seed(" ".join(words)))
    return root.my_fingerprint.hex()


def _template_draw(rng, seed, tables):
    """Paper of a printed card template: the template, its printing and cutting (draws of the page generator)."""
    groups = tables["card_templates"]
    p = np.array([g["share"] / 0.9 for g in groups], float)
    p /= p.sum()
    group = groups[int(rng.choice(len(groups), p=p))]["templates"]
    e = group[int(rng.integers(len(group)))]
    factory = e["factory"]
    colour = bool(e["colour"] and (factory or rng.random() < 0.3))
    cardboard = factory or rng.random() < 0.25
    cx0, cy0, cx1, cy1 = e["card_mm"]
    margins = [cx0, cy0, e["size_mm"][0] - cx1, e["size_mm"][1] - cy1]
    if factory:
        cut = [0.0, 0.0, 0.0, 0.0]
    else:
        whole_page = e["card_mm"][2] - e["card_mm"][0] > 180 or e["card_mm"][3] - e["card_mm"][1] > 250
        cut = [0.0] * 4 if whole_page else [float(min(m, rng.uniform(0.5, 4.0))) for m in margins]
    if factory:
        tint = [int(x) for x in rng.integers(238, 252, 3)]
    else:
        base = int(rng.integers(236, 252))
        tint = [base + int(rng.integers(-3, 3)), base + int(rng.integers(-3, 3)), base + int(rng.integers(-6, 2))]
    paper = dict(type="template", template=e, cut_mm=cut, format_mm=[cx1 - cx0 + cut[0] + cut[2], cy1 - cy0 + cut[1] + cut[3]],
                 tint=tint, colour=colour, cardboard=cardboard, seed=seed)
    paper["print_black"] = float(rng.uniform(0.02, 0.07)) if not factory else float(rng.uniform(0.01, 0.04))
    paper["grain"] = float(rng.uniform(0.01, 0.03))
    paper["crumple_mm"] = float(rng.choice([0, 0, 0, rng.uniform(0.1, 0.6)]))
    paper["corner_radius_mm"] = float(rng.choice([0, 2, 3])) if factory else 0.0
    paper["roughness"] = float(rng.uniform(0.35, 0.6)) if cardboard else float(rng.uniform(0.6, 0.9))
    paper["folds"] = []
    return paper


def _template_fingerprint_fits(paper, n_words, h, width, rfp):
    """Whether the page generator finds a place for the fingerprint on a template (it then writes it). Places are
    tried in the printed fingerprint field, in the box after the last word, and below, above or beside the word
    boxes; the original generator also checks on the template image that a place is free of print, which is not
    reproduced here (a place that exists is taken as free)."""
    e = paper["template"]
    if e["fingerprint_field"] and rfp.random() < 0.85:
        return True
    _pick_weighted(rfp, {"empty-box": 0.25, "bottom": 0.45, "top": 0.15, "margin": 0.15})
    zx0, zy0, zx1, zy1 = e["zone_box"]
    d = paper["cut_mm"]
    cx0, cy0, cx1, cy1 = e["card_mm"]
    fx0, fy0, fx1, fy1 = cx0 - d[0], cy0 - d[1], cx1 + d[2], cy1 + d[3]
    if e["mode"] == "word" and n_words < e["zones"] and n_words + 1 in e["zone_numbers"]:
        return True
    for f in (1.0, 0.8, 0.65, 0.5):
        if h * f < 2.2 and f < 1.0:
            break
        hh, w = 1.6 * h * f, width * f + 2.0
        xs = [zx0] + [x for x in np.arange(fx0 + 1.0, fx1 - 1.0 - w, 3.0) if abs(x - zx0) > 1.0]
        fits_x = any(x + w <= fx1 - 1.0 for x in xs)
        for dy in (1.0, 2.5, 4.0, 6.0):
            if fits_x and (zy1 + dy + hh <= fy1 - 1.0 or zy0 - dy - hh >= fy0 + 1.0):
                return True
        for x in (zx1 + 2.0, zx1 + 4.0):
            if x + w <= fx1 - 1.0 and len(np.arange(zy0, zy1 - hh, 3.0)):
                return True
    return False


def _fingerprint(rfp, kind, paper, n_words, style, source, hmm):
    """Written fingerprint of the page: None, or (rows taken in a list, value is drawn) ; draws of rfp."""
    if rfp.random() >= FINGERPRINT_SHARE:
        return None
    rfp.random()                                        # upper-case digits
    label = _pick_weighted(rfp, FINGERPRINT_LABELS) if rfp.random() < 0.30 else None
    size = float(rfp.uniform(0.8, 1.1))
    if kind == "card":
        return 0.0
    if kind == "template":
        h = hmm * size
        width = 0.62 * h * (8 + (len(label) + 1 if label else 0))
        return 0.0 if _template_fingerprint_fits(paper, n_words, h, width, rfp) else None
    position = _pick_weighted(rfp, LIST_POSITIONS)
    _pick_weighted(rfp, ALIGNMENTS)
    alone = bool(label and position in ("top", "bottom") and rfp.random() < 0.2)
    skip = float(rfp.uniform(1.0, 2.0) if position == "bottom" else rfp.uniform(1.2, 1.8))
    if position not in ("top", "bottom"):
        return 0.0
    return skip + (1.0 if alone else 0.0)


def _stroke_hand(rng, style):
    """Draws of a hand of the stroke-based writing source."""
    detached = STROKE_DETACHED_STYLE.get(style, STROKE_DETACHED)
    font = str(rng.choice(STROKE_CURSIVES if style == "cursive" else detached))
    if font not in detached:
        rng.choice(STROKE_DETACHED_STYLE["lower"])
    rng.integers(1, 2 ** 31)
    rng.normal(8 if style == "cursive" else 2, 6)
    rng.uniform(0.85, 1.2)
    rng.uniform(0.04, 0.09)
    rng.uniform(0.015, 0.035)
    rng.uniform(-0.05, 0.12)
    rng.uniform(0.04, 0.1)
    rng.uniform(0.02, 0.06) if style == "cursive" else rng.uniform(0.035, 0.07)
    rng.uniform(0.02, 0.06)
    rng.uniform(1, 4) if style == "cursive" else rng.uniform(1.8, 4.5)
    rng.uniform(0.35, 0.7)
    rng.uniform(0.2, 0.35)
    rng.uniform(0.002, 0.01)
    if style == "cursive":
        rng.uniform(0.0, 0.15)
    rng.uniform(0.0, 0.04)
    rng.uniform(1.7, 2.1)


def _other_source(rng, w, fonts, tables, words, wordlist, numbers, fingerprint_drawn):
    """Draws of the page generator for a page written by a source other than a font (the page is drawn again)."""
    src = w["source"]
    if src == "reserve" and w["style"] == "upper":
        src = "stroke"
    rng.integers(len(fonts["detached"]))           # fallback font
    if src == "reserve":
        cursive = True if w["style"] == "cursive" else False
        ws = set(words)
        cands = [s for s in tables["word_reserve"] if s["cursive"] == cursive and ws <= s["words"]] \
            or [s for s in tables["word_reserve"] if ws <= s["words"]]
        if not cands:
            src = "stroke"
        else:
            s = cands[rng.integers(len(cands))]
            rng.normal(0, 2)
            rng.uniform(0.05, 0.25)
            rng.uniform(0.3, 1.2)
            if not numbers <= s["numbers"] or not fingerprint_drawn \
                    or not set(bip32_fingerprint([wordlist[i] for i in words])) <= s["hex"]:
                _stroke_hand(rng, "lower")
    if src == "stroke":
        _stroke_hand(rng, w["style"])


def draw_writing(rng, fonts: dict, tables: dict, wordlist: list) -> dict:
    """Writing parameters of one page of the page generator (all the draws of a page are made)."""
    seed = lambda: int(rng.integers(1, 2 ** 31))   # noqa: E731
    # paper
    kind = _pick(rng, ["blank", "ruled", "squared", "seyes", "card"], [0.25, 0.2, 0.15, 0.1, 0.3])
    if kind == "card" and CARD_TEMPLATE_SHARE > 0 and rng.random() < CARD_TEMPLATE_SHARE:
        kind = "template"
    if kind == "template":
        paper = _template_draw(rng, seed(), tables)
        fmt = paper["format_mm"]
    elif kind == "card":
        fmt = list(CARD_MM)
        tint = [int(x) for x in rng.integers(238, 252, 3)]
    else:
        fmt = list(SHEET_FORMATS[_pick(rng, list(SHEET_FORMATS))])
        base = rng.integers(232, 252)
        tint = [int(base + rng.integers(-4, 5)), int(base + rng.integers(-3, 4)), int(base + rng.integers(-10, 3))]
    if kind != "template":
        paper = dict(type=kind, format_mm=fmt, tint=tint)
        paper["grain"] = float(rng.uniform(0.01, 0.04))
        paper["seed"] = seed()
        paper["crumple_mm"] = float(rng.choice([0, 0, rng.uniform(0.2, 1.2)]))
        paper["corner_radius_mm"] = 3.0 if kind == "card" else float(rng.choice([0, 0, 4]))
        paper["roughness"] = float(rng.uniform(0.35, 0.6)) if kind == "card" else float(rng.uniform(0.6, 0.9))
    if kind != "card" and rng.random() < 0.35:                  # a fold
        horizontal = rng.random() < 0.5
        rng.normal(0 if horizontal else 90, 2)
        rng.choice([-1, 1]) * rng.uniform(0.5, 3)
        rng.uniform(6, 20)
        rng.uniform(0.02, 0.1)
    if kind == "ruled":
        paper["line_pitch_mm"] = float(rng.choice([7, 8, 8, 9]))
        rng.uniform(15, 30)
        paper["margin_mm"] = float(rng.choice([0, 20, 25]))
    elif kind == "seyes":
        paper.update(line_pitch_mm=8.0, margin_mm=25.0)
    # writing
    style = _pick(rng, ["upper", "lower", "cursive"], [0.5, 0.25, 0.25])
    letters = kind == "template" and paper["template"]["mode"] == "letters"
    if letters:
        style = "upper"
    source = "emnist" if style == "upper" and rng.random() < 0.6 else "font"
    shares = SOURCE_SHARES_LOWER if style == "lower" else SOURCE_SHARES
    u = rng.random()
    for s in OTHER_SOURCES:
        if u < shares[s]:
            source = s
            break
        u -= shares[s]
    if letters and source == "reserve":
        source = "stroke"
    font = None
    if source == "font":
        lst = fonts["cursive" if style == "cursive" else "detached"]
        if style == "cursive":
            lst = [f for f in lst if os.path.basename(f).startswith(LEGIBLE_CURSIVES)] or lst
        font = lst[rng.integers(len(lst))]
    if kind == "template":
        n = 18 if paper["template"]["zones"] == 18 else 12 if paper["template"]["zones"] < 24 \
            else (12 if rng.random() < 0.3 else 24)
    else:
        n = 12 if kind == "card" else int(rng.choice([12, 12, 24]))
    words = mnemonic(rng.bytes(n * 4 // 3))
    pen = _pick(rng, ["ballpoint", "gel", "felt-tip", "pencil"], [0.6, 0.15, 0.12, 0.13])
    if pen != "pencil":
        _pick(rng, ["blue", "black"], [0.65, 0.35])
    widths = {"ballpoint": rng.uniform(0.4, 0.75), "gel": rng.uniform(0.5, 0.85), "felt-tip": rng.uniform(0.7, 1.3),
              "pencil": rng.uniform(0.35, 0.6)}
    pen_width = PEN_WIDTH_FACTOR * widths[pen]
    hmm = float(rng.uniform(3.5, 7.0)) if kind != "card" else float(rng.uniform(3.0, 4.2))
    rfp = np.random.default_rng(seed())
    rfp.integers(len(fonts["detached"]))
    fp = _fingerprint(rfp, "list" if kind not in ("card", "template") else kind, paper, n, style, source, hmm)
    numbers = set()
    if kind == "template":
        for _ in range(4):
            rng.uniform()
    elif kind == "card":
        rng.uniform(0.5, 4)
        rng.uniform(0.3, 1.0)
    else:
        columns = 2 if n == 24 or rng.random() < 0.3 else 1
        spacing = float(hmm * rng.uniform(1.5, 2.3))
        if kind in ("ruled", "seyes"):
            spacing = paper["line_pitch_mm"]
        elif kind == "squared":
            spacing = 5.0 * max(1, round(hmm * 1.8 / 5))
        top = float(rng.uniform(12, 30))
        numbered = bool(rng.random() < 0.7)
        number_format = _pick(rng, ["{}.", "{}.", "{})", "{}"])
        rng.uniform(8, 18)
        rng.uniform(55, 75)
        rng.normal(0, 0.3)
        margin = paper.get("margin_mm") or 0.0
        if kind in ("ruled", "seyes") and margin > 0:
            rng.uniform(1.0, 3.0)
            lo, hi = max(3.0, margin - 12), margin - 2.4 * hmm
            if numbered and rng.random() < 0.6 and hi > lo + 0.5:
                rng.uniform(lo, hi)
            else:
                rng.uniform(1.5, 4.0)
        if numbered:
            numbers = {number_format.format(k + 1) for k in range(n)}
        rows = math.ceil(n / columns) + (fp or 0.0)
        if top + rows * spacing > fmt[1] - 8:
            spacing = (fmt[1] - 8 - top) / rows
            hmm = min(hmm, spacing / 1.5)
    w = dict(seed=seed(), style=style, source=source, font=font, height_mm=hmm)
    w["slant_deg"] = float(rng.normal(0, 6))
    w["slant_jitter_deg"] = float(rng.uniform(0.5, 2.5))
    rng.uniform(0.08, 0.25)                                      # letter spacing of other sources
    rng.uniform(0.05, 0.25) if kind == "card" else rng.uniform(0.1, 0.7)
    rng.uniform(0.02, 0.08)
    w["x_height"] = float(rng.uniform(0.5, 0.62))
    w["pen"] = dict(type=pen, width_mm=float(max(0.3, min(pen_width, (0.18 if style == "upper" else 0.13) * hmm))))
    w["pen"]["pressure"] = float(rng.uniform(*{"ballpoint": (0.03, 0.08), "gel": (0.04, 0.1), "felt-tip": (0.05, 0.15),
                                               "pencil": (0.08, 0.2)}[pen]))
    w["pen"]["density"] = float(rng.uniform(0.05, 0.2))
    w["pen"]["skips"] = float(rng.uniform(0, 0.6)) if pen == "ballpoint" else 0.0
    w["pen"]["bleed"] = float(rng.uniform(0.2, 0.6))
    rng.uniform(0.95, 1.0)
    if source == "font":
        w["deformation"] = float(rng.uniform(0.03, 0.06))
        w["deformation_scale"] = 0.3
        if style == "cursive":
            w["stretch"] = float(rng.uniform(0.06, 0.14))
            w["baseline_drift"] = float(rng.uniform(0.01, 0.035))
        if style != "cursive":
            w["spacing_jitter"] = float(rng.uniform(0.02, 0.05))
            w["contact"] = float(rng.uniform(0.08, 0.25))
            w["letter_rotation_deg"] = float(rng.uniform(0.8, 2.0))
            w["letter_size_jitter"] = float(rng.uniform(0.015, 0.04))
            w["letter_baseline_jitter"] = float(rng.uniform(0.01, 0.03))
    elif source in OTHER_SOURCES:
        _other_source(rng, w, fonts, tables, words, wordlist, numbers, fp is not None)
    # scene, background, light, camera
    rng.uniform(0.6, 1.05)
    rng.normal(0, 4)
    rng.normal(0, 7)
    rng.normal(0, 7)
    rng.normal(0, fmt[0] * 0.06)
    rng.normal(0, fmt[1] * 0.06)
    rng.normal(0, 3)
    rng.choice([0, rng.uniform(0.5, 5)])
    rng.choice([0, 90])
    _pick(rng, ["wood", "desk", "cloth"], [0.45, 0.4, 0.15])
    rng.integers(110, 190), rng.integers(70, 130), rng.integers(40, 80)
    np.full(3, rng.integers(25, 235)) + rng.integers(-8, 9, 3)
    rng.integers(20, 120, 3)
    seed()
    for _ in range(3):
        rng.uniform()
    rng.uniform(400, 1800)
    rng.normal(0, 350)
    rng.normal(0, 350)
    for _ in range(3):
        rng.uniform()
    seed()
    rng.uniform(4000, 7000)
    rng.uniform(0.08, 0.35)
    if rng.random() < 0.4:                                      # shadow of an object
        _pick(rng, ["pi", "hand", "phone"], [0.7, 0.2, 0.1])
        rng.uniform(5, 40)
        rng.normal(0, 20)
        rng.normal(0, 20)
        rng.uniform(0, 360)
    rng.lognormal(math.log(3.0), 0.40)                          # camera blur
    rng.uniform(0.6, 0.9)
    for _ in range(16):
        rng.uniform()
    seed()
    return w


# ---------------------------------------------------------------------------------------------- rendering

def spline_matrix(n: int, coords: np.ndarray) -> np.ndarray:
    """(len(coords), n) matrix of the 1-D cubic spline interpolation (scipy.ndimage, mode "nearest") of a grid
    of n values at the given coordinates."""
    eye = np.eye(n, dtype=np.float32)
    return ndimage.map_coordinates(eye, [coords[:, None] * np.ones((1, n), np.float32),
                                         np.arange(n, dtype=np.float32)[None, :] * np.ones((len(coords), 1), np.float32)],
                                   order=3, mode="nearest")


def fractal_noise(shape, rng, octaves=5, base=0.5, persist=0.55):
    """Multi-scale value noise (bicubic interpolation of a random grid per octave), mean 0, standard deviation 1;
    base: number of cells along the longest side at the first octave."""
    h, w = shape
    out = np.zeros(shape, np.float32)
    amp = 1.0
    for o in range(octaves):
        s = max(1.0, base * 2 ** o)
        gh, gw = int(math.ceil(s * h / max(h, w))) + 3, int(math.ceil(s * w / max(h, w))) + 3
        g = rng.standard_normal((gh, gw)).astype(np.float32)
        ys = np.linspace(1, 1 + s * h / max(h, w), h, dtype=np.float32)
        xs = np.linspace(1, 1 + s * w / max(h, w), w, dtype=np.float32)
        col = ndimage.map_coordinates(g, [np.repeat(ys, 2)[::2][:, None].repeat(1, 1) * np.ones((1, gw), np.float32),
                                          np.arange(gw, dtype=np.float32)[None, :] * np.ones((h, 1), np.float32)],
                                      order=3, mode="nearest")
        out += amp * (col @ spline_matrix(gw, xs).T)
        amp *= persist
    out -= out.mean()
    return out / (out.std() + 1e-6)


def skeleton(binary):
    from skimage.morphology import skeletonize
    return skeletonize(binary)


def trace(mask, w, rng, px_mm):
    """Ink opacity (0-1) of a glyph mask (0 = ink, 255 = background) re-traced with the pen around its skeleton:
    width and pressure variations, density, skips of a ballpoint, bleeding of a felt-tip, grain of a pencil."""
    pen = w["pen"]
    b = mask < 128
    if not b.any():
        return np.zeros(mask.shape, np.float32)
    dist = ndimage.distance_transform_edt(~skeleton(b))
    h, wd = mask.shape
    r0 = 0.5 * pen["width_mm"] * px_mm
    radius = r0 * (1 + pen["pressure"] * fractal_noise((h, wd), rng, octaves=3, base=max(2, wd / (6 * px_mm))))
    aa = {"felt-tip": 1.2, "pencil": 0.9}.get(pen["type"], 0.7)
    a = np.clip((radius - dist) / aa + 0.5, 0, 1)
    dens = 1 + pen["density"] * fractal_noise((h, wd), rng, octaves=4, base=max(2, wd / (3 * px_mm)))
    a = np.clip(a * np.clip(dens, 0.3, 1.2), 0, 1)
    if pen["type"] in ("ballpoint", "gel") and pen["skips"] > 0:
        s = ndimage.gaussian_filter(rng.standard_normal((h, wd)).astype(np.float32), 0.15 * px_mm)
        s /= s.std() + 1e-6
        a = a * np.where(s > 2.6 - 1.5 * pen["skips"], 0.35, 1.0)
    if pen["type"] == "felt-tip":
        a = np.clip(ndimage.gaussian_filter(a, 0.25 * px_mm * pen["bleed"]) * 1.15, 0, 1)
    if pen["type"] == "pencil":
        g = ndimage.gaussian_filter(rng.random((h, wd)).astype(np.float32), 0.6)
        a = a * np.clip((g - 0.5) * 3 + 0.75, 0.15, 1)
    return np.clip(a, 0, 1).astype(np.float32)


def deform(m, w, rng, word_px):
    """Elastic deformation of a composed word (0 = ink, 255 = background): smooth displacement field drawn on a
    coarse grid and interpolated by cubic splines, of scale `deformation_scale` word heights and amplitude
    `deformation` word heights."""
    h, wd = m.shape
    step = 2.2 * max(2.0, w["deformation_scale"] * word_px)
    amp = w["deformation"] * word_px
    gh, gw = int(np.ceil(h / step)) + 4, int(np.ceil(wd / step)) + 4
    ys = np.linspace(2, 2 + h / step, h, dtype=np.float32)
    xs = np.linspace(2, 2 + wd / step, wd, dtype=np.float32)
    field = []
    for _ in range(2):
        g = rng.standard_normal((gh, gw)).astype(np.float32)
        col = ndimage.map_coordinates(g, np.meshgrid(ys, np.arange(gw, dtype=np.float32), indexing="ij"), order=3,
                                      mode="nearest")
        d = col @ spline_matrix(col.shape[1], xs).T
        field.append(d / (d.std() + 1e-6) * amp)
    yy, xx = np.mgrid[0:h, 0:wd].astype(np.float32)
    return ndimage.map_coordinates(m.astype(np.float32), [yy + field[0], xx + field[1]], order=1,
                                   cval=255).astype(np.uint8)


def deform_along(m, w, rng, word_px):
    """Irregularity along a cursive word (0 = ink, 255 = background): variable horizontal stretch (`stretch`) and
    baseline drift (`baseline_drift`, in word heights), smooth at the scale of one or two letters."""
    h, wd = m.shape
    st, drift = w.get("stretch", 0.0), w.get("baseline_drift", 0.0)
    if st <= 0 and drift <= 0:
        return m
    sig = max(2.0, 0.6 * word_px)
    n = ndimage.gaussian_filter1d(rng.standard_normal(wd).astype(np.float32), sig)
    n /= np.abs(np.diff(n)).std() * 1.25 + 1e-9
    dx = st * n
    dx -= np.linspace(dx[0], dx[-1], wd)
    v = ndimage.gaussian_filter1d(rng.standard_normal(wd).astype(np.float32), sig)
    dy = drift * word_px * v / (v.std() + 1e-9)
    yy, xx = np.mgrid[0:h, 0:wd].astype(np.float32)
    return ndimage.map_coordinates(m.astype(np.float32), [yy + dy[None, :], xx + dx[None, :]], order=1,
                                   cval=255).astype(np.uint8)


_GAPS = {}
_STROKES = {}


def font_stroke(font, size):
    """Median stroke width (px) of a font at a size (glyphs "l" and "o")."""
    k = (font, size)
    if k not in _STROKES:
        f = ImageFont.truetype(font, size)
        im = Image.new("L", (int(size * 2), int(size * 2.4)), 255)
        ImageDraw.Draw(im).text((int(size * 0.3), int(size * 1.5)), "lo", font=f, fill=0, anchor="ls")
        b = np.asarray(im) < 128
        d = ndimage.distance_transform_edt(b)[skeleton(b)]
        _STROKES[k] = float(2 * np.median(d)) if len(d) else 0.08 * size
    return _STROKES[k]


def natural_gap(font, size, a, b):
    """Smallest horizontal blank (px) between the inks of a and b when the font sets the pair "ab"; 0.08 size
    after a letter without ink."""
    if a is None:
        return 0.08 * size
    k = (font, size, a, b)
    if k not in _GAPS:
        f = ImageFont.truetype(font, size)
        H, base = int(size * 2.4), int(size * 1.5)
        im = Image.new("L", (int(size * 4), H), 255)
        ImageDraw.Draw(im).text((int(size * 0.4), base), a + b, font=f, fill=0, anchor="ls")
        ia = Image.new("L", im.size, 255)
        ImageDraw.Draw(ia).text((int(size * 0.4), base), a, font=f, fill=0, anchor="ls")
        both, ea = np.asarray(im) < 128, np.asarray(ia) < 128
        eb = both & ~ea
        ra = np.where(ea.any(1), ea.shape[1] - 1 - ea[:, ::-1].argmax(1), -1)
        ra = ndimage.maximum_filter1d(ra, 2 * max(1, int(0.12 * size)) + 1)
        lb = np.where(eb.any(1), eb.argmax(1), 10 ** 6)
        common = (lb < 10 ** 6) & (ra >= 0)
        _GAPS[k] = max(0.0, float(np.min(lb[common] - ra[common])) if common.any() else 0.08 * size)
    return _GAPS[k]


def limit_gaps(m, cap=MAX_LETTER_GAP):
    """Reduces to `cap` heights of the ink box every blank inside a word (columns removed in the middle of the
    blank). m: word image, 255 = paper; ink: darker than halfway between the darkest stroke and the paper."""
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


def compose_letters(w, text, height, rng, slant, pen_radius_px):
    """Word set letter by letter in a handwriting font (0 = ink, 255 = background) and its baseline: per-letter
    size, baseline offset and rotation; each letter placed after the ink of the previous one (measured row by row
    with a vertical margin) at the natural gap of the font plus noise, or touching it (share `contact`). The gaps
    aimed at are those of the final ink: the glyph is re-traced later around its skeleton."""
    font = w["font"]
    case = {"upper": "upper", "lower": "lower", "cursive": "lower"}[w["style"]]
    if case == "upper":
        text = text.upper()
        size = max(8, int(height / 0.72))
    else:
        text = text.lower()
        size = max(8, int(w["x_height"] * height / x_height(font)))
    H = int(size * 2.4)
    base = int(size * 1.5)
    W = int(size * (1.3 * len(text) + 3))
    canvas = np.full((H, W), 255, np.uint8)
    f0 = ImageFont.truetype(font, size)
    jit_s, jit_b = w.get("letter_size_jitter", 0.04), w.get("letter_baseline_jitter", 0.03)
    jit_r, jit_e = w.get("letter_rotation_deg", 2.0), w.get("spacing_jitter", 0.035)
    p_contact = w.get("contact", 0.2)
    corr = 2 * pen_radius_px - font_stroke(font, size)
    margin_v = max(1, int(0.12 * size))
    right = None           # right edge of the ink already set, per row (-1: no ink)
    x_pen = int(size * 0.4)
    prev = None
    for ch in text:
        ft = ImageFont.truetype(font, max(8, int(round(size * (1 + rng.normal(0, jit_s))))))
        gw = int(size * 2.2)
        g = Image.new("L", (gw, H), 255)
        dy = rng.normal(0, jit_b) * size * 0.72
        ox = int(size * 0.5)
        ImageDraw.Draw(g).text((ox, base + dy), ch, font=ft, fill=0, anchor="ls")
        if jit_r > 0:
            g = g.rotate(rng.normal(0, jit_r), resample=Image.BILINEAR, center=(ox + ft.getlength(ch) / 2, base),
                         fillcolor=255)
        a = np.asarray(g)
        ink = a < 128
        cols = np.nonzero(ink.any(0))[0]
        if not len(cols):
            x_pen += int(f0.getlength(ch) * (1 + rng.normal(0, jit_e)))
            prev = None
            continue
        left = np.where(ink.any(1), ink.argmax(1), 10 ** 6)
        if right is None:
            dx = x_pen - cols[0]
        else:
            nat = natural_gap(font, size, prev, ch)
            if rng.random() < p_contact:
                target = rng.uniform(-0.15, 0.1) * pen_radius_px + corr
            else:
                target = max(0.03 * size, nat + rng.normal(0, jit_e) * size) + corr
            dr = ndimage.maximum_filter1d(right, 2 * margin_v + 1)
            common = (left < 10 ** 6) & (dr >= 0)
            if common.any():
                dx = int(round(target - np.min(left[common] - dr[common])))
            else:
                dx = int(round(np.max(right) + target - cols[0]))
        x0, x1 = max(0, dx), min(W, dx + gw)
        if x1 > x0:
            canvas[:, x0:x1] = np.minimum(canvas[:, x0:x1], a[:, x0 - dx:x1 - dx])
        ink_all = canvas < 128
        right = np.where(ink_all.any(1), W - 1 - ink_all[:, ::-1].argmax(1), -1)
        x_pen = int(np.max(right))
        prev = ch
    im = Image.fromarray(canvas)
    bb = Image.eval(im, lambda v: 255 - v).getbbox()
    if bb:
        im = im.crop((0, 0, min(W, bb[2] + int(size * 0.3)), H))
    stroke = int(round(0.04 * height * (w["x_height"] if case != "upper" else 0.7) / 2))
    if stroke > 0:
        im = im.filter(ImageFilter.MinFilter(2 * stroke + 1))
    s = math.tan(math.radians(slant))
    if abs(s) > 1e-3:
        margin = int(abs(s) * H) + 2
        im2 = Image.new("L", (im.width + 2 * margin, H), 255)
        im2.paste(im, (margin, 0))
        im = im2.transform(im2.size, Image.AFFINE, (1, s, -s * base, 0, 1, 0), Image.BILINEAR, fillcolor=255)
    return limit_gaps(np.asarray(im)), base


def render_word(w, text, rng, height_mm):
    """Ink opacity (h, w) of a word written height_mm high on the page and its baseline, at the resolution of
    the page textures times SCALE: composed and re-traced at twice that resolution, then reduced."""
    px_mm = PAGE_PX_MM * SCALE
    height = height_mm * px_mm * OVERSAMPLING
    slant = w["slant_deg"] + rng.normal(0, w["slant_jitter_deg"])
    m, base = compose_letters(w, text, max(16, int(height)), rng, slant,
                              0.5 * w["pen"]["width_mm"] * px_mm * OVERSAMPLING)
    m = deform_along(np.asarray(m), w, rng, height)
    m = deform(m, w, rng, height)
    a = trace(m, w, rng, px_mm * OVERSAMPLING)
    im = Image.fromarray((a * 255).astype(np.uint8))
    im = im.resize((max(1, int(im.width / OVERSAMPLING)), max(1, int(im.height / OVERSAMPLING))), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255.0, base / OVERSAMPLING


class ComposedHand:
    """Hand of a page of the page generator written with a font, drawn once and reused for several strips."""
    slant = 0.0
    stroke_width = 0
    jitter = 0.0
    spacing = None

    def __init__(self, style, rng, fonts, tables, wordlist, attempts=40):
        for _ in range(attempts):
            w = draw_writing(rng, fonts, tables, wordlist)
            if w["source"] == "font" and w["style"] == style:
                break
        else:
            raise ValueError(f"no page written with a font in style {style}")
        self.w, self.style = w, style
        self.size = 60

    def render(self, text, rng):
        """Every piece of the text separated by spaces (line number, word) is written apart, then set on a common
        baseline with a blank of 0.3-0.6 size per written space."""
        t = text.upper() if self.style == "upper" else text.lower()
        pieces = []
        for m in t.split():
            # half resolution: the word, the pen width and every length of the rendering are halved, then the
            # result is enlarged twice
            a, base = render_word(self.w, m, rng, self.size / PAGE_PX_MM)
            im = Image.fromarray((a * 255).astype(np.uint8))
            im = im.resize((max(1, round(im.width / SCALE)), max(1, round(im.height / SCALE))), Image.BILINEAR)
            pieces.append((np.asarray(im, np.float32) / 255.0, base / SCALE))
        if not pieces:
            raise ValueError("empty text")
        gap = int(self.size * rng.uniform(0.3, 0.6))
        gaps = [max(1, len(e)) for e in re.findall(r"\s+", t.strip())] if len(pieces) > 1 else []
        top = max(int(b) for _, b in pieces)
        bottom = max(a.shape[0] - int(b) for a, b in pieces)
        W = sum(a.shape[1] for a, _ in pieces) + gap * max(sum(gaps), len(pieces) - 1) + self.size
        out = np.zeros((top + bottom + self.size, W), np.float32)
        x = self.size // 2
        for k, (a, b) in enumerate(pieces):
            y = self.size // 2 + top - int(b)
            out[y:y + a.shape[0], x:x + a.shape[1]] = np.maximum(out[y:y + a.shape[0], x:x + a.shape[1]], a)
            x += a.shape[1] + gap * (gaps[k] if k < len(gaps) else 1)
        return Image.fromarray(np.clip((1 - out) * 255, 0, 255).astype(np.uint8))
