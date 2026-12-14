"""Page mix of the Haller-2 detector shards: layouts, numbering, added texts, fingerprint and check code, supports,
capture alterations, inks, handwriting styles and real hands, drawn from a mix file.

Inactive without PAGES_HALLER2=1: pages.py then produces exactly the pages of its earlier configurations. With
PAGES_HALLER2=1 (which also enables the extra elements of page_extras.py: off-list texts, fingerprints, extra targets),
the pages follow the mix read from PAGES_MIX (default: data/mixes/general.json). Shares are percentages; each group is
normalised.

  layouts               layout family: col1, col2c (2 columns read by column), col2r (read by row), col3,
                        col4 (4 or 6 columns, 2 x 2 blocks), unequal (unequal columns, continuation at top right,
                        overflow at the bottom), running (running words: spaces, commas, dashes), cards (cards and
                        templates);
  offset_columns        share of 2-column lists read by column whose right column is offset;
  numbers               none, punctuated ("1.", "1)", "1-", "1 -", "1:", "#1"), bare ("1 word"), elsewhere (number
                        after the word or above it);
  length                m12, m24, others (15, 18 or 21 words);
  stray_texts           independent shares: title, text (date, wallet name, "1/2", "24 words", path),
                        crossed_words, security_words, hint (passphrase hint);
  fingerprint           share of pages with a written fingerprint;
  fingerprint_position  below (footer), title (header), end (at the end of the last word's row), margin (margin or
                        corner), header (on the line of a header "Seed 12 words xfp: ...");
  prefix                none, fingerprint, xfp, fp, mfp;
  supports              plain, ruled, notebook, cards, grid, colour, metal, kraft;
  alterations           independent shares: shadow, blur, show_through, perspective, lighting, fold, hand (hand over
                        the page), out_of_frame;
  instrument            pen, pencil, felt_tip;
  styles                synthetic handwriting: capitals, lowercase, cursive;
  real_handwriting      share of pages written by a real hand (word bank PAGES_WORD_BANK, see word_bank.py).

Targets: those of the first detector (page_targets, 12 channels); the pieces of the fingerprint and of its label are
words (page_extras.WORD_TEXT_CATEGORIES); titles, extra texts, security words, hints and crossed-out words remain
background (category "title", field `text_kind`). Variety log: family, numbering, added texts, fingerprint position
and prefix, support, instrument and, per word, the rendered style (`word_style`: "real:<source>:<letter_case>",
"emnist", "font:<style>").
"""
import gzip
import json
import math
import os
import pickle

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
HALLER2 = bool(os.environ.get("PAGES_HALLER2"))
if HALLER2:
    os.environ.setdefault("PAGES_EXTRAS", "1")   # read by page_extras at import (pages imports page_mix before page_extras)
    os.environ.setdefault("PAGES_ORIENTATION", "none")
    os.environ.setdefault("PAGES_CARD_SHEET", "0")
    os.environ.setdefault("PAGES_OTHER_DOCUMENTS", "0.01")
MIX = {}
if HALLER2:
    MIX = json.load(open(os.environ.get("PAGES_MIX", os.path.join(HERE, "data", "mixes", "general.json"))))
WORD_BANK = os.environ.get("PAGES_WORD_BANK", "")
SHOW_THROUGH = False
# page ground truth copied into the batch `meta` (page selection by factor during screening)
META_KEYS = ("family", "subfamily", "numbering", "fingerprint", "prefix", "title", "stray_text", "security",
             "hint", "crossed_words", "real_hand", "alterations")
# 6-letter check code line: share of lists that carry it, below the last word. No random draw when the share is
# zero: pages of earlier configurations stay identical.
P_CODE = float(os.environ.get("PAGES_CHECK_CODE", 0))
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ"   # code alphabet (24 letters, without I and O)
# code positions (all positions, with or without a label): below the last word or the list, page header, footer
# (after the other texts), at the end of the last word's row, in the left margin, in the top right corner, on the line
# of a header; label before the code 3 times out of 10
CODE_POSITIONS = ("below", "title", "foot", "end", "margin", "corner", "header")
CODE_WEIGHTS = (0.5, 0.12, 0.1, 0.1, 0.06, 0.06, 0.06)
# PAGES_CHECK_CODE_WEIGHTS: weights of the code positions, in the order of CODE_POSITIONS, comma-separated; without the
# variable, CODE_WEIGHTS above.
if os.environ.get("PAGES_CHECK_CODE_WEIGHTS"):
    CODE_WEIGHTS = tuple(float(v) for v in os.environ["PAGES_CHECK_CODE_WEIGHTS"].split(","))
    CODE_WEIGHTS = tuple(v / sum(CODE_WEIGHTS) for v in CODE_WEIGHTS)
CODE_LABELS = ("CODE", "Code:", "code", "Check:", "CHECK", "CC:", "cc", "chk:")
YLIM = 1e9   # show-through drawn by pages.generate_mix for the current page

# Layout modes added to fix detector failures.
# Each mode is drawn by pages.main on a separate generator (batch seed + 9 000 000), once per page; a page with a
# mode is written from the state of the main generator before the page, then the main generator is advanced as for
# the page without mode. Without the variables, no draw; with them, every page without a drawn mode is bit-identical
# to the page of the recipe without the variables (same seed).
#   PAGES_ROWS_MODE       share of lists written in rows of 3 to 6 words without numbers ("suite" without separator
#                      7 times out of 10, otherwise 3, 4 or 6 columns read by row); "suite" rows tilted by 3 to
#                      10 degrees one time out of two; fingerprint or code at the end of a row 3 times out of 10;
#   PAGES_TIGHT_COLUMNS_MODE   share of multi-column lists written tightly (next column at 0-0.3 height after the longest word
#                      of the previous one); 3 times out of 10, number touching the word of the previous column on
#                      the same row ("BRAND11ALTER"); fingerprint and code outside the columns;
#   PAGES_LINE_SPACING_MODE    share of lowercase or cursive lists (font or real hand) without the height cap of 0.62 line
#                      spacing: height 0.65-0.85 line spacing, ascenders and descenders reaching the adjacent line;
#   PAGES_ZOOM_MODE       share of list pages enlarged by the framing (text at 14-22 input px, whole list inside the
#                      frame), like the engine zoom;
#   PAGES_SPACED_MODE      share of lists written in synthetic capitals with a fingerprint or a code next to the first or
#                      last word, that word in spaced capitals (gap between letters 0.3-0.6 height).
P_ROWS = float(os.environ.get("PAGES_ROWS_MODE", 0))
P_TIGHT_COLUMNS = float(os.environ.get("PAGES_TIGHT_COLUMNS_MODE", 0))
P_LINE_SPACING = float(os.environ.get("PAGES_LINE_SPACING_MODE", 0))
P_ZOOM = float(os.environ.get("PAGES_ZOOM_MODE", 0))
P_SPACED = float(os.environ.get("PAGES_SPACED_MODE", 0))
# Additional mode settings; neutral defaults leave earlier pages unchanged.
#   PAGES_LINE_SPACING_MAX  upper bound of the drawn height, in line spacings (default 0.85);
#   PAGES_SPACED_FINGERPRINT    share of fingerprint pages (spaced-capitals mode) where the fingerprint (hexadecimal part) is
#                        also written in spaced characters (same spacing as the words: 0.3-0.6 height);
#   PAGES_SPACED_HEADER   share of fingerprint pages (spaced-capitals mode) where the fingerprint is placed in the
#                        header, above word 1, with a prefix (fp:, FP, fingerprint, Fingerprint:); the content
#                        (hexadecimal or BIP39 word) disambiguates.
LINE_SPACING_MAX = float(os.environ.get("PAGES_LINE_SPACING_MAX", 0.85))
P_SPACED_FINGERPRINT = float(os.environ.get("PAGES_SPACED_FINGERPRINT", 0))
P_SPACED_HEADER = float(os.environ.get("PAGES_SPACED_HEADER", 0))
HEADER_PREFIXES = ("fp: ", "FP ", "fingerprint ", "Fingerprint: ")
MODES_ACTIVE = bool(P_ROWS or P_TIGHT_COLUMNS or P_LINE_SPACING or P_ZOOM or P_SPACED)
MODES = set()   # modes of the current page (set by pages.main)


def draw_modes(rng_m):
    """Page modes: five draws per page on the separate generator, always in the same order."""
    u = rng_m.random(5)
    return {m for m, x, pm in zip(("rows", "tight_columns", "line_spacing", "zoom", "spaced"), u,
                                  (P_ROWS, P_TIGHT_COLUMNS, P_LINE_SPACING, P_ZOOM, P_SPACED)) if x < pm}


def _norm(d):
    ks = list(d)
    p = np.array([max(0.0, float(d[k])) for k in ks])
    return ks, p / p.sum()


def draw(rng, group, exclude=()):
    d = {k: v for k, v in MIX[group].items() if k not in exclude}
    ks, p = _norm(d)
    return ks[int(rng.choice(len(ks), p=p))]


def part(group, key_=None):
    v = MIX[group] if key_ is None else MIX[group].get(key_, 0)
    return float(v) / 100.0 if float(v) > 1 else float(v)


# ---------- page choices ----------

def draw_format(rng, has_templates):
    """seedsigner, template, card, fiche or list. Cards: "cards" share of the layouts."""
    p_cards = family_share("cards")
    if rng.random() >= p_cards:
        return "list"
    ks = ["seedsigner", "template", "card", "form"]
    p = np.array([0.5, 0.25 if has_templates else 0, 0.15, 0.1])
    return ks[int(rng.choice(4, p=p / p.sum()))]


def family_share(f):
    ks, p = _norm(MIX["layouts"])
    return float(p[ks.index(f)]) if f in ks else 0.0


SUPPORTS = {"plain": [("plain", 1.0)], "ruled": [("ruled", 0.65), ("ruled_margin", 0.35)],
            "notebook": [("notebook", 0.6), ("postit", 0.25), ("ticket", 0.15)],
            "grid": [("seyes", 0.35), ("small_squares", 0.3), ("grid", 0.2), ("dotted", 0.15)],
            "colour": [("coloured", 0.6), ("recycled", 0.4)], "metal": [("metal", 1.0)], "kraft": [("kraft", 1.0)]}


def draw_support(rng, fold):
    s = draw(rng, "supports", exclude=("cards",))
    ks = [k for k, _ in SUPPORTS[s]]
    p = np.array([w for _, w in SUPPORTS[s]])
    kind = ks[int(rng.choice(len(ks), p=p / p.sum()))]
    if fold and kind in ("plain", "coloured", "recycled"):
        kind = "folded" if rng.random() < 0.6 else "crumpled"
    return kind


def draw_length(rng):
    k = draw(rng, "length")
    if k == "m12":
        return 12
    if k == "m24":
        return 24
    return int(rng.choice([15, 18, 21]))


def draw_alterations(rng):
    """Capture alterations, drawn independently (shares from the mix)."""
    return {k: bool(rng.random() < part("alterations", k)) for k in MIX["alterations"]}


def draw_defect(rng, alt):
    """Framing defect of handwriting. Drawn alterations take precedence in the order out_of_frame, perspective, shadow,
    lighting (a single framing defect per page); otherwise normal, close, far or rotated framing."""
    if alt.get("out_of_frame"):
        return str(rng.choice(["cut_top", "cut_bottom", "cut_side"]))
    for k, d in (("perspective", "perspective"), ("shadow", "shadow"), ("lighting", "lighting_defect")):
        if alt.get(k):
            return d
    return str(rng.choice(["normal", "close", "far", "rotation"], p=[0.62, 0.2, 0.1, 0.08]))


def draw_ink(rng):
    return {"pen": "ballpoint", "pencil": "pencil", "felt_tip": "felt_tip"}[draw(rng, "instrument")]


def draw_style(rng):
    return draw(rng, "styles")


# ---------- real hand ----------

_index = None


def bank_index():
    global _index
    if _index is None:
        _index = json.load(open(os.path.join(WORD_BANK, "index.json"))) if WORD_BANK else {}
        _index = sorted(_index.items())
    return _index


class RealHand:
    """Real hand of a page: each word of the page is a word actually written by this hand (the requested text is
    ignored); numbers, fingerprints and texts with digits or punctuation are written by the synthetic hand `synth`
    (EMNIST or font)."""

    def __init__(self, rng, synth):
        ids = bank_index()
        cid, meta = ids[int(rng.integers(len(ids)))]
        h = pickle.load(gzip.open(os.path.join(WORD_BANK, "mains", cid + ".pkl.gz")))
        self.words = h["words"]
        self.source, self.id = h["source"], cid
        self.style = "capitals" if h["letter_case"] == "capitals" else "lowercase"
        self.synth = synth
        self.font = "real"
        self.letter_case = "upper" if self.style == "capitals" else "lower"
        self.thick, self.slope, self.spacing = synth.thick, 0.0, synth.spacing
        self.x = float(rng.uniform(0.5, 0.65))
        self.order = list(rng.permutation(len(self.words)))
        self.k = 0

    def __getattr__(self, k):   # other attributes (card ink, font...): those of the synthetic hand
        if k == "synth":
            raise AttributeError(k)
        return getattr(self.synth, k)

    def compose(self, text, height, rng, slope=None):
        t = text.strip()
        if not t.isalpha() or t.upper() in ("FP", "XFP", "MFP"):
            if self.synth.font is None:   # EMNIST hand: capitals, digits, "." and ")" only (page_extras.clean_text)
                text = "".join(c for c in text.upper() if c.isalnum() or c in ".)") or "1"
            return self.synth.compose(text, height, rng, slope)
        if self.k >= len(self.order):
            self.order, self.k = list(rng.permutation(len(self.words))), 0
        m = self.words[self.order[self.k]]
        self.k += 1
        ref = height if m["letter_case"] == "capitals" else self.x * height
        s = ref / (40.0 if m["letter_case"] == "capitals" else 24.0)
        a = m["alpha"].astype(np.float32)
        a *= 255.0 / max(float(np.percentile(a[a > 0], 99)) if (a > 0).any() else 255.0, 64.0)   # full ink: the box
        a = np.minimum(a, 255.0)                    # of a pale word no longer loses its strokes
        # ink height bounded (0.6 to 1.25 word height): the reference height of a real word is poorly estimated
        # when it has no x-height letter ("my", "JOB"); words of consistent size on the page
        hi = a.shape[0] * s
        s *= float(np.clip(hi, 0.6 * height, 1.25 * height) / max(hi, 1e-6))   # 0.55-1.35 was too wide
        w, h = max(2, int(round(a.shape[1] * s))), max(2, int(round(a.shape[0] * s)))
        a = np.asarray(Image.fromarray(a).resize((w, h), Image.BILINEAR))
        log_word_style("real:%s:%s" % (self.source, m["letter_case"]))
        return np.clip(255 - a, 0, 255).astype(np.uint8), int(round(m["base"] * s))


def log_word_style(s):
    from variety import journal as J
    J.append_value("word_style", s)


def style_synth(hand):
    if hand.font is None:
        return "emnist"
    if hand.font == "real":
        return None
    return "font:" + hand.style


# ---------- texts ----------

STRAY_TEXTS = ["Seed 1/2", "1/2", "2/2", "21/11/2026", "03/2024", "12.05.2025", "Wallet: Sparrow", "Nunchuk",
             "24 words", "12 words", "m/84'/0'/0'", "BIP39", "Trezor", "Ledger backup", "Coldcard", "copy 1",
             "SeedSigner", "2024-06-01", "Part A", "Bitkey", "Blue wallet", "Jade"]
SECURITY_LABELS = ["SECURITY WORDS:", "Security words", "Anti-phishing:", "ANTI PHISHING", "PIN words:"]
HINTS = ["PASSPHRASE: BLUE HOUSE", "PP: DOG NAME", "pass hint: first cat", "passphrase = home",
           "PP HINT: MAIN SAFE", "no passphrase", "hint: mom bday"]
PREFIXES = {"none": [""], "fingerprint": ["Fingerprint: ", "FINGERPRINT: ", "Fingerprint ", "FINGERPRINT "],
            "xfp": ["xfp: ", "XFP: ", "xfp ", "XFP "], "fp": ["fp: ", "FP: ", "fp ", "FP "],
            "mfp": ["mfp: ", "MFP: ", "mfp ", "MFP "]}
PUNCTUATED_FORMATS = ["{}.", "{})", "{}-", "{} -", "{}:", "#{}"]
PUNCTUATED_WEIGHTS = [0.5, 0.15, 0.12, 0.08, 0.08, 0.07]


# ---------- list plan ----------

def plan_list(rng, n):
    """Family, columns, order, numbering and added elements of a list."""
    fam = draw(rng, "layouts", exclude=("cards",))
    p = dict(family=fam, below="", ncol=1, order="column", offset=False, bands=0)
    if fam == "col2c":
        p.update(ncol=2, offset=bool(rng.random() < part("offset_columns")))
    elif fam == "col2r":
        p.update(ncol=2, order="row")
    elif fam == "col3":
        p.update(ncol=3, order=str(rng.choice(["column", "row"])))
    elif fam == "col4":
        s = str(rng.choice(["g4c", "g4r", "g6r", "blocks"], p=[0.3, 0.3, 0.15, 0.25]))
        if s == "g6r" and n % 6:
            s = "g4r"
        if s == "blocks" and n % 6:
            s = "g4c"
        p.update(below=s, ncol={"g4c": 4, "g4r": 4, "g6r": 6, "blocks": 2}[s],
                 order={"g4c": "column", "g4r": "row", "g6r": "row", "blocks": "bands"}[s],
                 bands=3 if s == "blocks" else 0)
    elif fam == "unequal":
        p["below"] = str(rng.choice(["unequal", "continue_right", "overflow_bottom"]))
        p["ncol"] = 1 if p["below"] == "overflow_bottom" else 2
    elif fam == "running":
        p["below"] = str(rng.choice(["spaces", "commas", "dashes"], p=[0.45, 0.35, 0.2]))
    num = draw(rng, "numbers")
    if fam == "running" and num == "elsewhere":
        num = "none"
    p["numbers"] = num
    p["fmt"] = "{}" if num in ("bare", "elsewhere") else str(rng.choice(PUNCTUATED_FORMATS, p=PUNCTUATED_WEIGHTS))
    p["number_at"] = str(rng.choice(["right", "above"])) if num == "elsewhere" else "before"
    p["title"] = bool(rng.random() < part("stray_texts", "title"))
    p["text"] = str(rng.choice(["head", "foot", "both"], p=[0.4, 0.4, 0.2])) \
        if rng.random() < part("stray_texts", "text") else ""
    p["security"] = str(rng.choice(["head", "foot"])) if rng.random() < part("stray_texts", "security_words") else ""
    p["hint"] = bool(rng.random() < part("stray_texts", "hint"))
    p["crossed_words"] = bool(rng.random() < part("stray_texts", "crossed_words"))
    p["fingerprint_at"] = ""
    if rng.random() < part("fingerprint"):
        pos = draw(rng, "fingerprint_position")
        if pos == "margin":
            pos = str(rng.choice(["margin", "corner"]))
        p["fingerprint_at"] = pos
        p["prefix"] = draw(rng, "prefix")
        p["label"] = bool(pos in ("below", "title") and rng.random() < 0.15)
    p["code"] = bool(P_CODE and rng.random() < P_CODE)
    if p["code"]:
        pos = str(rng.choice(CODE_POSITIONS, p=CODE_WEIGHTS))
        if pos == p["fingerprint_at"] or (pos in ("margin", "corner") and p["fingerprint_at"] in ("margin", "corner")) or \
                (pos == "header" and p["fingerprint_at"] in ("header", "title")):
            pos = "below"   # position already taken by the fingerprint
        if pos == "end" and p["ncol"] > 1:
            pos = "foot"   # at the end of a multi-column row it would fall on the next column
        p["code_position"] = pos
        p["code_label"] = str(rng.choice(CODE_LABELS)) if rng.random() < 0.3 else ""
    return p


def plan_modes(rng, p, n, hand):
    """Row, tight-column and spaced-capitals modes applied to the plan of a list (MODES of the page)."""
    if "rows" in MODES:   # rows without numbers
        if rng.random() < 0.7:
            p.update(family="running", below="spaces", ncol=1, order="column", offset=False, bands=0)
        else:
            s = str(rng.choice(["col3", "g4r", "g6r"]))
            if s == "g6r" and n % 6:
                s = "g4r"
            p.update(family="col3" if s == "col3" else "col4", below="" if s == "col3" else s, offset=False, bands=0,
                     ncol={"col3": 3, "g4r": 4, "g6r": 6}[s], order="row")
        p.update(numbers="none", fmt="{}", number_at="before")
        p["per_row"] = int(rng.integers(3, 7))
        p["slope"] = float(rng.choice([-1, 1]) * rng.uniform(3, 10)) if p["family"] == "running" and rng.random() < 0.5 \
            else 0.0
        if rng.random() < 0.3:   # off-list title on the page (counter-example: multi-word text in a row)
            p["title"] = True
        if rng.random() < 0.3:   # fingerprint or code at the end of a row: the content decides, not the position
            p["end_row"] = "last" if rng.random() < 0.6 else "other"
            if rng.random() < 0.6:
                p["fingerprint_at"], p["prefix"], p["label"] = "end", draw(rng, "prefix"), False
                if p.get("code_position") == "end":
                    p["code_position"] = "below"
            else:
                p["code"], p["code_position"] = True, "end"
                p["code_label"] = str(rng.choice(CODE_LABELS)) if rng.random() < 0.3 else ""
                if p["fingerprint_at"] == "end":
                    p["fingerprint_at"] = "below"
            if p["ncol"] > 1 and p.get("code_position") == "end":
                p["code_position"] = "foot"
    p["tight"] = p["glued"] = False
    if "tight_columns" in MODES and p["ncol"] > 1 and p["family"] in ("col2c", "col2r", "col3", "col4"):   # tight columns
        p["tight"] = True
        p["glued"] = bool(rng.random() < 0.3)
        if p["fingerprint_at"] in ("end", "margin", "corner"):   # fingerprint outside the tight columns: never on a word
            p["fingerprint_at"] = "below"
            p["label"] = False
        if p.get("code_position") in ("end", "margin", "corner"):
            p["code_position"] = "foot" if p["fingerprint_at"] == "below" else "below"
    p["spaced"] = ()
    if "spaced" in MODES and getattr(hand, "font", None) != "real" and \
            getattr(hand, "style", "") == "capitals":   # spaced capitals (synthetic capitals: forced by generate_mix)
        top_ = {"title", "header", "corner"}
        bottom_ = {"below", "end"}
        if not ({p["fingerprint_at"], p.get("code_position", "")} & (top_ | bottom_)):   # fingerprint or code next to the list
            if rng.random() < 0.65:
                p["fingerprint_at"] = str(rng.choice(["below", "title", "end", "header"], p=[0.35, 0.3, 0.25, 0.1]))
                p["prefix"], p["label"] = draw(rng, "prefix"), False
                if p["fingerprint_at"] == "end" and p["ncol"] > 1 and rng.random() < 0.5:
                    p["fingerprint_at"] = "below"
            else:
                p["code"] = True
                p["code_position"] = str(rng.choice(["below", "title", "end"], p=[0.4, 0.3, 0.3]))
                p["code_label"] = str(rng.choice(CODE_LABELS)) if rng.random() < 0.3 else ""
                if p["code_position"] == "end" and p["ncol"] > 1:
                    p["code_position"] = "below"
                if p["code_position"] in ("title",) and p["fingerprint_at"] in ("title", "header"):
                    p["code_position"] = "below"
                if p["code_position"] == "below" and p["fingerprint_at"] == "below":
                    pass
        if p["fingerprint_at"] and P_SPACED_HEADER and rng.random() < P_SPACED_HEADER:   # fingerprint in the header, prefixed, above word 1
            p["fingerprint_at"], p["label"] = "title", False
            p["prefix_text"] = str(rng.choice(HEADER_PREFIXES))
            p["prefix"] = "fp" if p["prefix_text"].lower().startswith("fp") else "fingerprint"   # journal, audit
            if p.get("code_position") in ("title", "header"):
                p["code_position"] = "below"
        if p["fingerprint_at"] and P_SPACED_FINGERPRINT and rng.random() < P_SPACED_FINGERPRINT:   # fingerprint in spaced characters
            p["fingerprint_spacing"] = float(rng.uniform(0.3, 0.6))
        side_ = set()
        if {p["fingerprint_at"], p.get("code_position", "")} & top_:
            side_.add(0)
        if {p["fingerprint_at"], p.get("code_position", "")} & bottom_:
            side_.add(n - 1)
        side_ = sorted(side_)
        if len(side_) == 2 and rng.random() < 0.6:
            side_ = [side_[int(rng.integers(2))]]
        p["spaced"] = tuple(side_)
        if rng.random() < 0.3:   # handwritten hint line below the list (off-list text)
            p["hint"] = True
    return p


def end_row(p, last, row_end, rng):
    """Row of the fingerprint or code placed "at the end": the row of the last word, or (rows mode, `end_row`
    "other") another row of words."""
    if p.get("end_row") != "other":
        return last
    others = sorted(r for r in row_end if r != last)
    return int(others[int(rng.integers(len(others)))]) if others else last


def enlarge(Hm, objects, rng, categories=("word", "number", "fingerprint", "code", "fragment", "label")):
    """Enlarged framing around the list (words, numbers, fingerprint, code), like the engine zoom: median word height
    drawn at 14-22 detector input px, whole list inside the frame (at most 0.92 of the frame)."""
    from variety import journal as J
    import handwriting as D
    qs = [D.apply_homography(Hm, o["quad"]) for o in objects if o.get("category") in categories and not o.get("other")]
    hs = [(np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
          for q, o in zip(qs, [o for o in objects if o.get("category") in categories and not o.get("other")])
          if o.get("category") == "word"]
    if not qs or not hs:
        return Hm
    W, H = D.FRAME
    px = D.NET_SIZE[0] / W   # input pixels per full-photo pixel
    h_in = float(np.median(hs)) * px
    target = rng.uniform(14, 22)
    pts = np.concatenate(qs)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    f_fit = min(0.92 * W / max(x1 - x0, 1), 0.92 * H / max(y1 - y0, 1))
    f = min(target / max(h_in, 1e-3), f_fit)
    J.record("mix_zoom_h_before", h_in)
    if f <= 1.02:
        J.record("mix_zoom", 1.0)
        return Hm
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    jx = (W - f * (x1 - x0)) / 2 * 0.8
    jy = (H - f * (y1 - y0)) / 2 * 0.8
    tx = W / 2 + rng.uniform(-jx, jx) - f * cx
    ty = H / 2 + rng.uniform(-jy, jy) - f * cy
    Z = np.array([[f, 0, tx], [0, f, ty], [0, 0, 1.0]])
    J.record("mix_zoom", f)
    J.record("mix_zoom_h_after", h_in * f)
    Hz = Z @ Hm
    return Hz / Hz[2, 2]


class SpacedHand:
    """Page hand that writes a word in spaced capitals (gap between letters of `esp` height): EMNIST through its
    spacing, font through a space between letters (about 0.35-0.5 capital height)."""

    def __init__(self, hand, spacing, selector=None):
        self.hand, self.word_spacing, self.selector = hand, spacing, selector

    def __getattr__(self, k):
        if k == "hand":
            raise AttributeError(k)
        return getattr(self.hand, k)

    def compose(self, text, height, rng, slope=None):
        if self.selector is not None and not self.selector(text):   # unspaced piece (fingerprint prefix)
            return self.hand.compose(text, height, rng, slope)
        if self.hand.font is None:
            e, self.hand.spacing = self.hand.spacing, self.word_spacing
            try:
                return self.hand.compose(text, height, rng, slope)
            finally:
                self.hand.spacing = e
        return self.hand.compose(" ".join(text.strip()), height, rng, slope)


def place_tilted_word(U, a, hand, word, height, x, yb, ink, rng, objects, info, maxw, slope):
    """Word written on a baseline tilted by `slope` degrees (positive: going down to the right), rotated around its
    starting point on the baseline; quad = ink box of the upright word, rotated (targets tilted like the word)."""
    m, base = U.write_word(hand, word, height, rng, maxw=maxw)
    m = np.asarray(m)
    ys, xs = np.nonzero(m < 128)
    if len(xs) == 0:
        return None
    U.JR.record_word(m)
    t = math.radians(slope)
    c, s_ = math.cos(t), math.sin(t)
    h, w = m.shape

    def rot(px, py):   # around (0, base), clockwise on screen (y down) for a positive slope
        dx, dy = px, py - base
        return dx * c - dy * s_, dx * s_ + dy * c + base

    corners = [rot(0, 0), rot(w, 0), rot(w, h), rot(0, h)]
    mx, my = min(p[0] for p in corners), min(p[1] for p in corners)
    W2 = int(math.ceil(max(p[0] for p in corners) - mx)) + 2
    H2 = int(math.ceil(max(p[1] for p in corners) - my)) + 2
    # inverse (PIL AFFINE: output point -> source point): source = R^T ((u, v) + (mx, my) - (0, base)) + (0, base)
    u0, v0 = mx, my
    coef = (c, s_, c * u0 + s_ * (v0 - base), -s_, c, -s_ * u0 + c * (v0 - base) + base)
    im = Image.fromarray(m).transform((W2, H2), Image.AFFINE, coef, Image.BILINEAR, fillcolor=255)
    X, Y = int(x + u0), int(yb - base + v0)
    ink.put_ink(a, np.asarray(im), X, Y, rng)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    q = [rot(x0, y0), rot(x1, y0), rot(x1, y1), rot(x0, y1)]
    o = dict(info, quad=[(float(x + px), float(yb - base + py)) for px, py in q], slope=round(slope, 2))
    objects.append(o)
    return o


# ---------- writing a list ----------

def write_mix_list(U, words, hand, ink, rng, kind):
    """List of the page mix on a pages.py support: (array, objects, links, info) like pages.write_list.
    U: pages module (placement, support and writing functions)."""
    from variety import journal as J
    V = U.V
    n = len(words)
    p = plan_list(rng, n)
    if MODES:
        p = plan_modes(rng, p, n, hand)
    a, inf = U.list_support(rng, kind)
    W, H = inf["W"], inf["H"]
    alts = U.draw_alterations(rng, n)
    if p["crossed_words"]:   # page with corrections: 1 or 2 words crossed out then rewritten
        for k in rng.choice(n, int(rng.integers(1, 3)), replace=False):
            alts[int(k)] = str(rng.choice(["crossed_right", "rewritten_typo", "scribble"]))
    for k, x in list(alts.items()):   # rewritten above: overlaps the row above
        if x == "crossed_above":
            alts[k] = "crossed_right"
    if p["ncol"] > 1 or p["family"] == "running":   # several columns: no corrections (the rewritten word
        for k, x in list(alts.items()):            # touched the next column or the row above)
            if x in ("crossed_right", "rewritten_typo", "scribble", "crossed_above", "tick"):
                del alts[k]
        p["crossed_words"] = False
    if SHOW_THROUGH and kind != "metal":   # back side paler than pages.show_through (which was almost as sharp as the front)
        a = a + (U.show_through(a, hand, rng) - a) * 0.6
    ncol = p["ncol"]
    fam, below = p["family"], p["below"]
    # rows occupied by the words
    if fam == "running":
        per_row = p["per_row"] if "per_row" in p else int(rng.integers(3, 6))
        rows = -(-n // per_row)
    elif below == "unequal":
        g = int(rng.integers(1, 4))
        n_g = n // 2 + g
        rows = n_g
    elif below == "continue_right":
        n_g = int(rng.integers(max(4, n // 2 + 1), max(5, n - 2)))
        rows = n_g
    elif below == "overflow_bottom":
        n_r = int(rng.integers(2, 4))
        rows = n - n_r + 1
    else:
        rows = -(-n // ncol)
    extra_top = (1 if p["title"] else 0) + (1 if p["text"] in ("head", "both") else 0) + \
        (1 if p["security"] == "head" else 0) + (1 if p["fingerprint_at"] in ("title", "header") else 0) + \
        (1 if p["fingerprint_at"] == "title" and p.get("label") else 0) + (1 if p["number_at"] == "above" else 0) * 0 + \
        (1 if p.get("code_position") in ("title", "header") else 0)
    extra_bottom = (1 if p["text"] in ("foot", "both") else 0) + (1 if p["security"] == "foot" else 0) + \
        (1 if p["hint"] else 0) + (1 if p["fingerprint_at"] == "below" else 0) + (1 if p["fingerprint_at"] == "below" and p.get("label") else 0) + \
        (1 if p["offset"] else 0) + (1 if p.get("code_position") in ("below", "foot") else 0)
    total = rows + extra_top + extra_bottom
    ytop, step = inf["y0"], inf["step"]
    avail = 0.96 * H - ytop
    above = p["number_at"] == "above"
    if step:
        mult = max(1, int(round(rng.uniform(0.75, 1.0) * avail / total / step)))
        write_step = step * mult
        if total * write_step > avail:
            write_step = step * max(1, int(avail / total / step))
        if total * write_step > avail:   # more rows than printed lines: written tightly, off the lines
            write_step = avail / total
        height = min(write_step * rng.uniform(0.6, 0.85), write_step * 0.85)
    else:
        write_step = rng.uniform(0.75, 1.0) * avail / total
        height = write_step * rng.uniform(0.6, 0.85)   # like pages (PAGES_REAL_STATS): words = 0.056 of the short side in real photos
    bound = 0.85 * write_step
    if getattr(hand, "style", "capitals") != "capitals" and getattr(hand, "font", None) is not None:
        if "line_spacing" in MODES:   # ascenders and descenders reaching the adjacent line
            height = bound = write_step * rng.uniform(0.65, LINE_SPACING_MAX)
            J.record("mix_line_spacing_raised", True)
        else:
            height = min(height, 0.62 * write_step)   # ascenders and descenders of lowercase and cursive: no overlap
            bound = 0.62 * write_step
    if above:   # number above the word: line spacing of at least 1.9 height
        height = min(height, write_step / 1.9)
    # column width in word heights: 7-letter word at ~0.8 h, plus number and gap (columns of 4.8 h were too narrow:
    # words cut by the sheet edge, numbers touching the previous word)
    word_width = 6.5 + (2.2 if p["numbers"] != "none" and p["number_at"] == "before" else 0) + \
        (1.8 if p["number_at"] == "right" else 0)
    # width of a running row: per word, ~0.8 height per letter (BIP39 words: 5.6 letters on average),
    # separator and number included
    running_words = per_row if fam == "running" else (n_r if below == "overflow_bottom" else 0)
    # fingerprint or code at the end of a row: the row stops at about 0.8 of the width (room for the line)
    row_limit = 0.8 if p.get("end_row") else 0.97
    if running_words:
        height = min(height, 0.9 * (row_limit / 0.97) * W / (running_words * (5.6 * 1.0 + 1.2 + (1.6 if p["numbers"] != "none" else 0))))
    height = min(height, 0.92 * 0.9 * W / (max(ncol, 1) * word_width))
    height = max(height, 14)
    if write_step > U.MAX_LINE_STEP * height:
        write_step = step * max(1, int(U.MAX_LINE_STEP * height / step)) if step else U.MAX_LINE_STEP * height
    left_margin = p["fingerprint_at"] == "margin" or p.get("code_position") == "margin"
    if inf["margin"]:
        xg = inf["margin"] + rng.uniform(0.01, 0.04) * W
    else:
        xg = rng.uniform(0.05, 0.14) * W
    if left_margin:   # fingerprint in the left margin: the list starts further right
        xg = max(xg, rng.uniform(0.34, 0.42) * W)
        height = min(height, 0.92 * (W - xg) / (max(ncol, 1) * word_width))
    column_width = ((0.8 if p.get("end_row") else 0.98) * W - xg) / max(ncol, 1)
    slope = p.get("slope", 0.0)   # tilted rows, bounded so as not to touch the adjacent straight lines
    xc = xg + 0.45 * (0.97 * W - xg)
    if slope:
        s_max = max(0.0, (write_step - 1.15 * height) / (0.5 * (0.97 * W - xg)))
        slope = math.copysign(min(abs(slope), math.degrees(math.atan(s_max))), slope)
        J.record("mix_row_slope", slope)
    t_slope = math.tan(math.radians(slope))

    def dy(x_):
        return t_slope * (x_ - xc)
    if MODES:
        J.record("mix_list_modes", ",".join(k for k, v in (("rows", "per_row" in p), ("tight", p.get("tight")),
                                                          ("glued", p.get("glued")),
                                                          ("spaced", bool(p.get("spaced")))) if v))
    J.record("mix_family", fam + (":" + below if below else ""))
    J.record("mix_numbering", p["numbers"] + ":" + p["fmt"] + ":" + p["number_at"])
    J.record("mix_fingerprint", p["fingerprint_at"] + (":" + p.get("prefix", "") if p["fingerprint_at"] else ""))
    J.record("mix_texts", ",".join(k for k in ("title", "text", "security", "hint", "crossed_words") if p[k]))
    J.record("line_spacing_h", write_step / height)
    # log fields of the extra elements (page_extras): same names as pages.write_list
    J.record("list_tight_line_spacing", bool(write_step < 1.3 * height))
    J.record("list_offset", bool(p["offset"]))
    J.record("list_title", "top" if p["title"] else "")
    J.record("list_fingerprint", {"title": "head", "below": "foot", "": ""}.get(p["fingerprint_at"], p["fingerprint_at"]))
    J.record("drawn_columns", ncol)
    objects, links = [], []
    objects += [dict(category="printed", quad=q) for q in inf.get("printed_lines", [])]
    r0 = extra_top   # first row of words

    global YLIM
    YLIM = 0.97 * H   # no added text below the bottom of the page

    def row_baseline(r):
        return ytop + (r + 1) * write_step - 0.12 * height if step else ytop + height * 1.2 + r * write_step

    # word positions: (row, starting x or None for "running", column)
    places = []
    if fam == "running":
        for k in range(n):
            places.append((k // per_row, None, 0, k))
    elif below == "unequal":
        for k in range(n):
            places.append((k, 0, 0, k) if k < n_g else (k - n_g, 1, 1, k))
    elif below == "continue_right":
        for k in range(n):
            places.append((k, 0, 0, k) if k < n_g else (k - n_g, 1, 1, k))
    elif below == "overflow_bottom":
        for k in range(n):
            places.append((k, 0, 0, k) if k < n - n_r else (n - n_r, None, 0, k))
    elif p["order"] == "bands":
        b_ = p["bands"]
        for k in range(n):
            places.append(((k // (b_ * ncol)) * b_ + (k % (b_ * ncol)) % b_, (k % (b_ * ncol)) // b_, (k % (b_ * ncol)) // b_, k))
    else:
        for k in range(n):
            rw, cl = (k // ncol, k % ncol) if p["order"] == "row" else (k % rows, k // rows)
            places.append((rw, cl, cl, k))
    # columns placed in order: a column starts after the longest word of the previous one
    places.sort(key=lambda t: (t[0], t[3]) if t[1] is None else (t[2], t[0], t[3]))
    cursor = {}
    column_end, row_end = {}, {}
    cell_end = {}   # ink end of the word of each (row, column): touching tight columns
    sep = {"commas": ",", "dashes": "-"}.get(below, "")
    numbered = p["numbers"] != "none"
    skip = 0   # rows added by line wraps of running rows
    for rw, cx, cl, k in places:
        rw += skip
        if cx is None and cursor.get(rw, xg) > xg and \
                cursor[rw] + height * (0.7 * len(words[k]) + (1.6 if p["numbers"] != "none" else 0)) > row_limit * W:
            skip += 1   # line wrap: this word and the following ones move to the next row
            rw += 1
        offset = (0.5 * write_step if (p["offset"] and cl == 1) else 0.0)
        yb = row_baseline(r0 + rw) + offset + (rng.normal(0, height * 0.03) if not step else 0)
        if cx is None:
            x = cursor.get(rw, xg)
        else:
            x0c = xg + cx * column_width
            if p.get("tight") and cx > 0 and (cx - 1) in column_end:   # tight columns: next to the longest word, or touching
                if p.get("glued") and (rw, cx - 1) in cell_end and rng.random() < 0.6:
                    x0c = cell_end[(rw, cx - 1)] + height * rng.uniform(-0.05, 0.12)
                else:
                    x0c = column_end[cx - 1] + height * rng.uniform(0.0, 0.3)
                x = int(x0c + rng.normal(0, height * 0.03))
            elif cx > 0 and (cx - 1) in column_end:
                x0c = max(x0c, column_end[cx - 1] + height * rng.uniform(0.8, 1.5))
                x = int(x0c + rng.normal(0, height * 0.06))
            else:
                x = int(x0c + rng.normal(0, height * 0.06))
            if below == "continue_right" and cx == 1:
                x = int(xg + 0.5 * (W - xg) + rng.normal(0, height * 0.06))
        on = None
        txt_num = p["fmt"].format(k + 1)
        if numbered and p["number_at"] == "before":
            mn, bn = compose_number(U, hand, txt_num, height, rng)
            on = U.put_ink(a, mn, int(x), int(yb - bn), ink, rng, objects,
                         dict(category="number", k=k, value=k + 1, row=rw, col=cl))
            e = rng.uniform(0.25, 0.7) if p["numbers"] == "punctuated" else rng.uniform(0.15, 0.5)
            if p.get("glued"):   # "6ABANDON": number touching its word
                e = rng.uniform(-0.05, 0.1)
            x += mn.shape[1] + int(height * e)
        if cx is None:
            maxw = max(0.97 * W - x, 2.5 * height)
        elif p.get("tight"):
            maxw = max(0.98 * W - x, 2.5 * height)
        else:
            maxw = max(0.95 * column_width - (x - xg - cx * column_width), 2.5 * height)
            maxw = max(min(maxw, 0.98 * W - x), 1.5 * height)   # never beyond the sheet edge
        st = style_synth(hand)
        if st:
            log_word_style(st)
        if slope:   # tilted row (without alteration)
            om = place_tilted_word(U, a, hand, words[k], height, int(x), yb + dy(x), ink, rng, objects,
                                  dict(category="word", k=k, row=rw, col=cl, word=words[k]), maxw,
                                  slope + rng.normal(0, 0.8))
        else:
            m_ = hand
            if k in p.get("spaced", ()):   # spaced capitals, gap between letters 0.3-0.6 height
                m_ = SpacedHand(hand, rng.uniform(0.3, 0.6))
                J.append_value("mix_spaced_word", k)
            om = U.place_word(a, m_, words[k], height, int(x), yb, ink, rng, objects,
                             dict(category="word", k=k, row=rw, col=cl, word=words[k]), maxw=maxw, alt=alts.get(k),
                             rot=rng.normal(0, 0.8))
        xd = int(x)
        if k == n - 1:
            last_row = rw
        if om is not None:
            xd = int(max(q[0] for q in om["quad"]))
            cell_end[(rw, cl)] = xd
            column_end[cl] = max(column_end.get(cl, 0), xd)
            row_end[rw] = max(row_end.get(rw, 0), xd)
        if numbered and p["number_at"] == "right" and om is not None:
            mn, bn = compose_number(U, hand, txt_num, height * 0.9, rng)
            on = U.put_ink(a, mn, xd + int(height * rng.uniform(0.3, 0.8)), int(yb - bn), ink, rng, objects,
                         dict(category="number", k=k, value=k + 1, row=rw, col=cl))
        elif numbered and p["number_at"] == "above" and om is not None:
            mn, bn = compose_number(U, hand, txt_num, height * 0.7, rng)
            y_top = min(q[1] for q in om["quad"])
            on = U.put_ink(a, mn, int(x), int(y_top - mn.shape[0] - 0.1 * height), ink, rng, objects,
                         dict(category="number", k=k, value=k + 1, row=rw, col=cl))
        if on is not None and om is not None:
            links.append((on, om))
        if cx is None:
            nx = xd + int(height * rng.uniform(0.15, 0.3))
            if sep:   # separator: background for the "word" output
                ms, bs = separator(sep, height, rng)
                ink.put_ink(a, ms, nx, int(yb + dy(nx) - bs), rng)
                nx += ms.shape[1]
            cursor[rw] = nx + int(height * rng.uniform(0.5, 1.1))
    # added elements
    avail_w = max(column_end.values(), default=xg + 0.5 * W) - xg
    r_t = 0
    if p["text"] in ("head", "both"):
        text_line(U, a, hand, str(rng.choice(STRAY_TEXTS)), height * 0.9, xg, avail_w, row_baseline(r_t), ink, rng, objects,
              "title", W, "text")
        r_t += 1
    if p["title"]:
        t = V.letter_case(V.title_text(rng, U.bip39(), hand.font is None), hand, rng)
        text_line(U, a, hand, t, height * rng.uniform(1.0, 1.3), xg, avail_w, row_baseline(r_t), ink, rng, objects, "title", W,
              "title")
        r_t += 1
    if p["security"] == "head":
        write_security_words(U, a, hand, rng, height, xg, avail_w, row_baseline(r_t), ink, objects, W)
        r_t += 1
    if p["fingerprint_at"] == "header":
        t = V.letter_case("Seed %d words" % n if rng.random() < 0.6 else str(rng.choice(["Wallet", "BTC", "Backup 1"])),
                    hand, rng)
        o = text_line(U, a, hand, t, height * 0.95, xg, avail_w, row_baseline(r_t), ink, rng, objects, "title", W, "header",
                  align="left")
        x_e = (max(q[0] for q in o["quad"]) + height * rng.uniform(0.9, 1.6)) if o else xg
        write_fingerprint_line(U, a, hand, ink, rng, objects, p, height, x_e, W - x_e, row_baseline(r_t), None, W, align="left")
        r_t += 1
    if p["fingerprint_at"] == "title":
        write_fingerprint_line(U, a, hand, ink, rng, objects, p, height, xg, avail_w, row_baseline(r_t),
                   row_baseline(r_t + 1) if p.get("label") else None, W)
        r_t += 2 if p.get("label") else 1
    if p.get("code_position") == "title":
        write_code(U, a, hand, ink, rng, objects, height, xg, avail_w, row_baseline(r_t), W, p["code_label"])
        r_t += 1
    elif p.get("code_position") == "header":
        t = V.letter_case("Seed %d words" % n if rng.random() < 0.6 else str(rng.choice(["Wallet", "BTC", "Backup 1"])),
                    hand, rng)
        o = text_line(U, a, hand, t, height * 0.95, xg, avail_w, row_baseline(r_t), ink, rng, objects, "title", W, "header",
                  align="left")
        x_e = (max(q[0] for q in o["quad"]) + height * rng.uniform(0.9, 1.6)) if o else xg
        write_code(U, a, hand, ink, rng, objects, height, x_e, W - x_e, row_baseline(r_t), W, p["code_label"])
        r_t += 1
    rows += skip
    r_b = r0 + rows + (1 if p["offset"] else 0)
    if p.get("code_position") == "below":   # below the start of the last word (8 times out of 10) or of the list
        last_word = [o for o in objects if o["category"] == "word" and o.get("k") == n - 1]
        x0 = min(q[0] for q in last_word[0]["quad"]) if last_word and rng.random() < 0.8 else xg
        if write_code(U, a, hand, ink, rng, objects, height, x0, 0.98 * W - x0, row_baseline(r_b), W, p["code_label"]):
            r_b += 1
    if p["fingerprint_at"] == "below":
        write_fingerprint_line(U, a, hand, ink, rng, objects, p, height, xg, avail_w, row_baseline(r_b),
                   row_baseline(r_b + 1) if p.get("label") else None, W)
        r_b += 2 if p.get("label") else 1
    if p["security"] == "foot":
        write_security_words(U, a, hand, rng, height, xg, avail_w, row_baseline(r_b), ink, objects, W)
        r_b += 1
    if p["hint"]:
        text_line(U, a, hand, str(rng.choice(HINTS)), height * 0.9, xg, avail_w, row_baseline(r_b), ink, rng, objects,
              "title", W, "hint", align="left")
        r_b += 1
    if p["text"] in ("foot", "both"):
        text_line(U, a, hand, str(rng.choice(STRAY_TEXTS)), height * 0.85, xg, avail_w, row_baseline(r_b), ink, rng, objects,
              "title", W, "text")
        r_b += 1
    if p.get("code_position") == "foot":
        write_code(U, a, hand, ink, rng, objects, height, xg, avail_w, row_baseline(r_b), W, p["code_label"])
    elif p.get("code_position") == "end":   # at the end of the last word (after the end of its ink)
        rw = end_row(p, last_row, row_end, rng)
        cl = [t for t in places if t[3] == n - 1][0][2]
        last_word = [o for o in objects if o["category"] == "word" and o.get("k") == n - 1]
        end = max(q[0] for q in last_word[0]["quad"]) if last_word and rw == last_row else row_end.get(rw, xg + 0.5 * W)
        x_e = max(end, row_end.get(rw, 0)) + height * rng.uniform(1.0, 2.5)
        yb = row_baseline(r0 + rw) + (0.5 * write_step if (p["offset"] and cl == 1) else 0.0) + dy(x_e)
        # mode pages: no 3-height minimum (a line that does not fit would be pushed back onto the last word)
        write_code(U, a, hand, ink, rng, objects, height, x_e, 0.98 * W - x_e if MODES else max(0.98 * W - x_e, 3 * height),
                    yb, W, p["code_label"], limited=True)
    elif p.get("code_position") == "margin":
        rw = int(rng.integers(max(1, rows // 3), max(2, 2 * rows // 3 + 1)))
        write_code(U, a, hand, ink, rng, objects, height * 0.8, 0.03 * W, xg - 0.06 * W, row_baseline(r0 + rw), W,
                    p["code_label"], limited=True)
    elif p.get("code_position") == "corner":
        x_e = max(row_end.get(0, xg), 0.55 * W) + height * rng.uniform(1.0, 2.0)
        write_code(U, a, hand, ink, rng, objects, height * 0.85, x_e,
                    0.98 * W - x_e if MODES else max(0.98 * W - x_e, 3 * height), row_baseline(r0), W, p["code_label"],
                    limited=True)
    if p["fingerprint_at"] == "end":   # at the end of the last word's row, 1 to 2.5 heights away
        rw = end_row(p, last_row, row_end, rng)
        cl = [t for t in places if t[3] == n - 1][0][2]
        x_e = row_end.get(rw, xg + 0.5 * W) + height * rng.uniform(1.0, 2.5)
        yb = row_baseline(r0 + rw) + (0.5 * write_step if (p["offset"] and cl == 1) else 0.0) + dy(x_e)
        write_fingerprint_line(U, a, hand, ink, rng, objects, p, height, x_e, 0.98 * W - x_e if MODES else max(0.98 * W - x_e, 3 * height),
                   yb, None, W, align="left")
    elif p["fingerprint_at"] == "margin":   # left margin, level with a middle word
        rw = int(rng.integers(max(1, rows // 3), max(2, 2 * rows // 3 + 1)))
        write_fingerprint_line(U, a, hand, ink, rng, objects, p, height * 0.8, 0.03 * W, xg - 0.06 * W, row_baseline(r0 + rw), None,
                   W, align="left")
    elif p["fingerprint_at"] == "corner":   # top right corner, level with the first word
        x_e = max(row_end.get(0, xg), 0.55 * W) + height * rng.uniform(1.0, 2.0)
        write_fingerprint_line(U, a, hand, ink, rng, objects, p, height * 0.85, x_e,
                   0.98 * W - x_e if MODES else max(0.98 * W - x_e, 3 * height), row_baseline(r0), None, W, align="left")
    # objects whose ink leaves the sheet (cut by the paper edge): excluded from the targets (mask), like a hidden word
    for o in objects:
        q = np.array(o["quad"], float)
        if q[:, 0].min() < 0 or q[:, 1].min() < 0 or q[:, 0].max() > W or q[:, 1].max() > H:
            o["hidden"] = True
    if kind == "metal":
        a = U.emboss(a, inf["tone"])
    if p["fingerprint_at"] and not any(o["category"] == "fingerprint" for o in objects):   # no room: fingerprint not written
        p["fingerprint_at"] = ""
        J.record("mix_fingerprint", "")
        J.record("list_fingerprint", "")
    info = dict(columns=ncol, numbers=numbered, order=p["order"], paper=kind, family=fam, subfamily=below,
                numbering=p["numbers"], number_format=p["fmt"], number_at=p["number_at"], title=p["title"],
                stray_text=p["text"], security=p["security"], hint=p["hint"], crossed_words=p["crossed_words"],
                fingerprint=p["fingerprint_at"], prefix=p.get("prefix", ""), offset=p["offset"],
                **({"code": any(o["category"] == "code" for o in objects),
                    "code_position": p.get("code_position", "") if any(o["category"] == "code" for o in objects) else ""}
                   if P_CODE else {}))
    return a, objects, links, info


def separator(sep, height, rng):
    """Handwritten comma or dash between two running words: (image with paper = 255, baseline)."""
    ep = max(2, int(height * rng.uniform(0.06, 0.1)))
    if sep == ",":
        w, h = int(0.3 * height) + 2 * ep, int(0.55 * height) + 2 * ep
        im = Image.new("L", (w, h), 255)
        ImageDraw.Draw(im).line([(w * 0.6, ep), (w * 0.55, h * 0.45), (w * 0.25, h - ep)], fill=0, width=ep)
        return np.asarray(im), int(h * 0.45)
    w, h = int(height * rng.uniform(0.35, 0.6)) + 2 * ep, 2 * ep + 2
    im = Image.new("L", (w, h), 255)
    ImageDraw.Draw(im).line([(ep, ep + 1), (w - ep, ep + 1 + rng.normal(0, 1))], fill=0, width=ep)
    return np.asarray(im), int(h + 0.4 * height)


def compose_number(U, hand, txt, height, rng):
    """Written number: synthetic hand; punctuation the EMNIST hand lacks ("-", ":", "#"): drawn."""
    m = getattr(hand, "synth", hand)
    if m.font is None and any(c in txt for c in "-:# "):
        return U.trace_number(txt.replace(" ", ""), height, rng, m.thick, m.slope)
    mn, bn = m.compose(txt, height, rng, m.slope)
    ys_ = np.nonzero(np.asarray(mn) < 128)[0]
    hn_ = (ys_.max() - ys_.min() + 1) if len(ys_) else 0
    if hn_ > 1.3 * height:
        f_ = 1.3 * height / hn_
        mn = np.asarray(Image.fromarray(np.asarray(mn)).resize((max(3, int(mn.shape[1] * f_)),
                                                                max(3, int(mn.shape[0] * f_)))))
        bn = int(bn * f_)
    return mn, bn


def text_line(U, a, hand, text, height, xg, avail_w, yb, ink, rng, objects, category, W, text_kind, align=None):
    """Text line (class title = background for the "word" output); kind stored in the object."""
    V = U.V
    if yb > YLIM:
        return None
    text = V.clean_text(text, getattr(hand, "synth", hand).font is None and hand.font is None)
    n0 = len(objects)
    o = U.write_text_line(a, hand, text, height, xg, max(avail_w, 4 * height), yb, ink, rng, objects, category, W, align=align)
    for ob in objects[n0:]:
        ob["text_kind"] = text_kind
    return o


def write_security_words(U, a, hand, rng, height, xg, avail_w, yb, ink, objects, W):
    b = U.bip39()
    t = str(rng.choice(SECURITY_LABELS)) + " " + " ".join(b[int(rng.integers(2048))].upper() for _ in range(2))
    return text_line(U, a, hand, t, height * 0.9, xg, avail_w, yb, ink, rng, objects, "title", W, "security", align="left")


def write_code(U, a, hand, ink, rng, objects, height, x0, avail_w, yb, W, label_text="", limited=False):
    """Check code line at x0 (left-aligned): optional label then 6 letters of CODE_ALPHABET (space in the middle
    3 times out of 10), case of the hand (lowercase one time out of two for lowercase fonts), height of a word
    times 0.8-1.05; limited room (`limited`: end of row, margin, corner): written smaller, or not at all.
    Object of class "code" (text outside the "word" output, label included)."""
    from variety import journal as J
    if yb > YLIM:
        return None
    t = "".join(CODE_ALPHABET[int(i)] for i in rng.integers(len(CODE_ALPHABET), size=6))
    if rng.random() < 0.3:
        t = t[:3] + " " + t[3:]
    # synthetic hand of the page, like the fingerprint: a real hand would write words from its bank
    synth = getattr(hand, "synth", hand)
    emnist = synth.font is None
    if not emnist and getattr(synth, "letter_case", "upper") != "upper" and rng.random() < 0.5:
        t = t.lower()
    if label_text:
        t = label_text + " " + t
    he = height * rng.uniform(0.8, 1.05)
    if limited:
        est = he * 0.9 * len(t)
        if est > avail_w:
            if avail_w / est * he < 0.5 * height:
                return None
            he *= avail_w / est
    J.record("mix_code", t)
    return U.write_text_line(a, synth, t, he, x0, max(avail_w, 4 * he), yb, ink, rng, objects, "code", W, align="left")


def write_fingerprint_line(U, a, hand, ink, rng, objects, p, height, xg, avail_w, yb, yb2, W, align=None):
    """Fingerprint of the page (prefix drawn from the mix); label alone above it if yb2."""
    V = U.V
    if yb > YLIM or (yb2 is not None and yb2 > YLIM):
        return None
    synth = getattr(hand, "synth", hand)
    emnist = synth.font is None
    ink_ = U.Ink(rng, "pencil") if rng.random() < V.P_FINGERPRINT_PENCIL else ink
    he = height * rng.uniform(0.7, 1.0)
    _, hx = V.fingerprint_text(rng, emnist)
    prefix_ = str(rng.choice(PREFIXES[p.get("prefix", "none")]))
    if p.get("prefix_text"):   # imposed prefix (fingerprint in the header, spaced-capitals pages)
        prefix_ = p["prefix_text"]
    if not emnist and rng.random() < 0.6:
        hx = hx.lower()
    if emnist:
        prefix_ = prefix_.replace(":", "").upper()
    spacing = p.get("fingerprint_spacing", 0.0)
    al = align or str(rng.choice(["left", "centre", "right"], p=[0.6, 0.15, 0.25]))
    if align == "left":   # limited room (end of row, margin, corner): written smaller, or not at all
        est = he * 1.1 * len(prefix_) + he * (1.1 + spacing) * len(hx)
        if est > avail_w:
            if avail_w / est * he < 0.5 * height:
                return None
            he *= avail_w / est
    if he < 10:   # fingerprint of a few pixels: the EMNIST hand does not compose below ~10 px (emnist_text.compose)
        return None
    if yb2 is not None and prefix_:
        U.write_text_line(a, synth, prefix_.strip(), he, xg, avail_w, yb, ink_, rng, objects, "label", W, align=al)
        yb, prefix_ = yb2, ""
    log_word_style("fingerprint:" + ("emnist" if emnist else "font"))
    if spacing:   # hexadecimal part in spaced characters, prefix written normally
        from variety import journal as J
        J.record("mix_spaced_fingerprint", spacing)
        synth = SpacedHand(synth, spacing, selector=lambda t: bool(t.strip()) and
                            all(c in "0123456789abcdefABCDEF" for c in t.strip()))
    if p.get("prefix_text"):
        from variety import journal as J
        J.record("mix_header_fingerprint", prefix_.strip())
    return U.write_text_line(a, synth, (prefix_ + hx).strip(), he, xg, max(avail_w, 6 * he), yb, ink_, rng, objects, "fingerprint", W,
                      align=al)
