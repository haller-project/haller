"""Extra elements of the detector pages: off-list texts, fingerprints, crossed-out words, columns, and the targets of
the corresponding outputs.

Everything is inactive without PAGES_EXTRAS=1: pages.py then produces exactly the pages and targets of the first
detector (same random draws). With PAGES_EXTRAS=1, the shares below apply; each can be changed through its environment
variable. The shares are those measured on real photos, widened.

Ground truth added to each page (key `texts`, outside `objects` so that the targets of the first detector do not
change):
  category title        handwritten title (1 to 4 words, BIP39 or not);
  category label        handwritten label ("fingerprint", "XFP", "fp"...) alone on its line;
  category fingerprint  fingerprint line, prefix included (8 hexadecimal characters);
  category printed      printed text (header, card footer, receipt);
  category crossed      crossed-out, scribbled or struck word (strokes included).
`word` objects carry `row`, `col` and the list order (page `order`: column, row, bands).

Extra targets (`y2_targets`, H x W x len(Y2_CHANNELS) uint8 array), stored under the batch key `y2` next to `y`
(12 channels, unchanged):
  0 dist_left    distance from the word-core pixel to the left edge of the word box, in box heights x DIST_SCALE;
                 0 outside the core (the loss is masked by the core);
  1 dist_right   same, right edge;
  2 dist_top     same, top edge;
  3 dist_bottom  same, bottom edge;
  4 extent       whole word box (binary extent map);
  5 off_list     titles, labels, fingerprints, printed texts (whole box);
  6 fingerprint  fingerprint line, prefix included;
  7 crossed      crossed-out or scribbled word (whole box, strokes included);
  8 column       shrunk vertical band of each list column (hull of its word cores); UNKNOWN (1) over the whole page
                 when the columns are unknown (template without order);
  9 word_core    word core of the first detector (copy of channel 0, so that y2 can be read alone).
The fragments of fingerprints and labels (`v["fragments"]`, one per run of non-space characters) are words for
channel 0 of `y` and channels 0-4 and 9 of `y2` (WORD_TEXT_CATEGORIES); they also remain in off_list and fingerprint.
Titles, printed texts and crossed-out words remain background for the "word" output.
The exclusion mask remains channel 11 of `y`.
"""
import math
import os

import numpy as np
from PIL import Image, ImageDraw

EXTRAS = bool(os.environ.get("PAGES_EXTRAS"))


def _share(name, defect):
    """Share read from an environment variable; default of the extra elements if PAGES_EXTRAS=1, 0 otherwise."""
    v = os.environ.get(name)
    if v is not None:
        return float(v)
    return defect if EXTRAS else 0.0


# shares of the extra elements (measured on real photos, then widened)
P_TITLE = _share("PAGES_TITLE", 0.15)          # lists and forms with a handwritten title
P_TITLE_MIDDLE = 0.15                       # among titles: placed in the middle of the list (between two blocks)
P_TITLE_2_ROWS = 0.2                            # among titles: on two rows
P_FINGERPRINT = _share("PAGES_FINGERPRINT", 0.40)  # lists, procedural cards and forms with a fingerprint (about 22 % of pages)
P_LABEL = 0.2                           # among fingerprints: label alone on the line above
P_FINGERPRINT_PENCIL = 0.3                          # among fingerprints: written in pencil (separate ink)
P_TIGHT_LINES = _share("PAGES_TIGHT_LINE_SPACING", 0.12)   # lists with tight line spacing (1.0 to 1.3 height)
P_OFFSET = _share("PAGES_OFFSET_COLUMNS", 0.04)        # multi-column lists with vertically offset columns
P_BANDS = _share("PAGES_BANDS", 0.03)        # multi-column lists written in bands (1-3 / 4-6)
P_FORM = _share("PAGES_PRINTED_FORMS", 0.07)          # pages: printed form with numbers and dotted lines (taken from the lists share)
P_LETTER_BOXES = _share("PAGES_LETTER_BOXES", 0.25)   # procedural cards with one box per letter (about 4 % of cards)
P_SMALL = _share("PAGES_SMALL_WRITING", 0.06)        # cards and forms: small handwriting in the box
P_PALE = _share("PAGES_PALE_INK", 0.06)            # pages with very pale ink (light pencil, ballpoint running dry)
P_24 = _share("PAGES_24_WORDS", 0.33)               # 24-word lists (instead of 25 % previously)
P_REWRITES = _share("PAGES_REWRITES", 1.0)   # extra alterations (rewritten after a mistake, scribble) in the draw
# Orientation: "none" replaces the 180-degree flip with an ordinary tilt (same number of draws: pages paired
# across variants); "pi" keeps the measured share.
ORIENTATION = os.environ.get("PAGES_ORIENTATION", "pi" if EXTRAS else "")
P_UPSIDE_DOWN_DEVICE = 0.03   # "pi": 0 quarter turns and 0 flipped pages on 66 device photos; 180 degrees kept at 3 % (rule of three)
PERSPECTIVE_MAX = 0.6                       # journal: card perspective at most 0.6 (drawn within the range)
MAX_CARD_SHARE = 3.0

Y2_CHANNELS = ["dist_left", "dist_right", "dist_top", "dist_bottom", "extent", "off_list", "fingerprint", "crossed",
             "column", "word_core"]
DIST_SCALE = 24     # distances in box heights x 24 (uint8: up to 10.6 heights, step 0.04)
UNKNOWN = 1           # value of a channel without ground truth on the page (like haller.train_detector.UNKNOWN)
TEXT_CATEGORIES = ("title", "label", "fingerprint", "printed", "crossed", "code")
# Texts whose every piece (run of non-space characters) is also a target of the "word" output (channel 0 of `y`,
# distances and extent of `y2`), as the Haller-1 detector sees them on real photos: the harness reads the fingerprint
# among the word lines. Titles remain background.
WORD_TEXT_CATEGORIES = ("fingerprint", "label")

# ---------- texts ----------

ENGLISH_TITLES = ["MY SEED", "SEED", "SEED PHRASE", "RECOVERY PHRASE", "RECOVERY", "BACKUP", "WALLET BACKUP",
                  "SEED WORDS", "MNEMONIC", "BITCOIN", "BTC", "COLD WALLET", "KEEP SAFE", "DO NOT LOSE",
                  "MY WALLET", "MAIN WALLET", "SAVINGS", "BACKUP 1", "COPY 2", "PART 1", "PART 2", "WORDS",
                  "12 WORDS", "24 WORDS", "SECRET WORDS", "HARDWARE WALLET", "PASSPHRASE", "NO PASSPHRASE",
                  "PRIVATE", "DO NOT SHARE", "WALLET 2", "VAULT", "STACK", "FAMILY WALLET", "SPENDING",
                  "RECOVERY SEED", "KEYS", "BIP39"]
TITLE_TAILS = ["WALLET", "SEED", "BACKUP", "COPY", "WORDS", "KEYS", "PHRASE", "LIST", "ONLY", "NEW", "OLD"]
LABELS = ["FINGERPRINT", "FINGERPRINT:", "XFP", "XFP:", "FP", "FP:", "MFP", "MASTER FP", "FINGER PRINT"]
FINGERPRINT_PREFIXES = ["", "", "", "FP ", "FP: ", "XFP ", "XFP: ", "MFP ", "FINGERPRINT ", "FINGERPRINT: "]
HEX = "0123456789ABCDEF"
MIDDLE_TITLES = ["PART 2", "13-24", "CONTINUED", "WORDS 13-24", "SECOND HALF", "PAGE 2"]


TITLE_HEADS = ["MY", "MY", "OLD", "NEW", "MAIN", "SUPER", "TOP", "", "", ""]


def title_text(rng, bip39, emnist):
    """Title of 1 to 4 words: common English phrase (60 %), or a title pattern containing one or two BIP39 words
    ("MY TIGER WALLET", "SUPER SECRET SEED", "FAMILY BACKUP"): 40 %. BIP39 words drawn alone in sequence do not look
    like a title ("BELIEVE VOID" imitates a row of the list)."""
    if rng.random() < 0.6:
        t = str(rng.choice(ENGLISH_TITLES))
    else:
        ws = [str(rng.choice(TITLE_HEADS))]
        ws += [bip39[int(rng.integers(len(bip39)))].upper() for _ in range(int(rng.choice([1, 2], p=[0.75, 0.25])))]
        ws.append(str(rng.choice(TITLE_TAILS)))
        t = " ".join(w for w in ws if w)
    return clean_text(t, emnist)


def fingerprint_text(rng, emnist):
    """(prefix, 8 hexadecimal digits); a quarter start with 0, with an increased share of 9 and 0."""
    d = [HEX[int(i)] for i in rng.integers(16, size=8)]
    if rng.random() < 0.25:
        d[0] = "0"
    for j in range(8):
        if rng.random() < 0.06:
            d[j] = str(rng.choice(["9", "0"]))
    h = "".join(d)
    if rng.random() < 0.1:
        h = h[:4] + " " + h[4:]
    prefix_ = str(rng.choice(FINGERPRINT_PREFIXES))
    return clean_text(prefix_, emnist), h


def clean_text(t, emnist):
    """EMNIST hand: capitals, digits, space, "." and ")" only."""
    if not emnist:
        return t
    return "".join(c for c in t.upper() if c.isalnum() or c in " .)").strip()


def letter_case(t, hand, rng):
    """Text case according to the hand (lowercase or cursive font: lowercase or title case)."""
    if hand.font is None or getattr(hand, "letter_case", "upper") == "upper":
        return t.upper()
    return t.lower() if rng.random() < 0.6 else t.title()


def write_line(hand, text, height, rng, spans=None):
    """Image (paper = 255) and baseline of a multi-word text written word by word (real spaces, not reduced by
    limit_gaps). `spans` (list) receives the x interval (x0, x1) of each piece; no effect on the random draws."""
    fragments = [w for w in text.split(" ") if w]
    ims = []
    for w in fragments:
        m, b = hand.compose(w if hand.font is not None else w.upper(), height, rng, hand.slope + rng.normal(0, 1))
        ims.append((np.asarray(m), int(b)))
    if not ims:
        return None, 0
    base = max(b for _, b in ims)
    bottom = max(m.shape[0] - b for m, b in ims)
    gaps = [int(height * rng.uniform(0.45, 0.9)) for _ in ims[1:]]
    W = sum(m.shape[1] for m, _ in ims) + sum(gaps)
    out = np.full((base + bottom, W), 255, np.uint8)
    x = 0
    for k, (m, b) in enumerate(ims):
        y = base - b
        out[y:y + m.shape[0], x:x + m.shape[1]] = np.minimum(out[y:y + m.shape[0], x:x + m.shape[1]], m)
        if spans is not None:
            spans.append((x, x + m.shape[1]))
        x += m.shape[1] + (gaps[k] if k < len(gaps) else 0)
    return out, base


def fragment_boxes(m, spans, f=1.0, threshold=128):
    """Ink boxes (x0, y0, x1, y1) of the pieces of a line written by write_line, in image m (possibly scaled down by
    a factor f); `threshold`: ink if the value is below the threshold (paper = 255)."""
    m = np.asarray(m)
    out = []
    for x0, x1 in spans:
        a, b = int(math.floor(x0 * f)), int(math.ceil(x1 * f))
        sub = m[:, max(0, a):min(m.shape[1], b)]
        ys, xs = np.nonzero(sub < threshold)
        if len(xs) == 0:
            continue
        out.append((max(0, a) + xs.min(), ys.min(), max(0, a) + xs.max() + 1, ys.max() + 1))
    return out


def word_objects(v):
    """Objects treated as words for the targets: the words of the page, then the pieces of fingerprints and labels
    (`v["fragments"]`, class "word", flagged `fragment`). Number-word links keep their indices."""
    return list(v["objects"]) + [dict(o, category="word", fragment=True) for o in v.get("fragments") or []]


def ink_box(m, x, y):
    ys, xs = np.nonzero(np.asarray(m) < 128)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = x + xs.min(), x + xs.max() + 1, y + ys.min(), y + ys.max() + 1
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


# ---------- columns of template cards ----------

def columns_by_x(objects, tol):
    """Column index of the words from the x coordinate of their start (commercial templates without annotated order)."""
    words = [o for o in objects if o["category"] == "word"]
    if not words:
        return
    xs = sorted({round(min(p[0] for p in o["quad"])) for o in words})
    groups = []
    for x in xs:
        if groups and x - groups[-1][-1] < tol:
            groups[-1].append(x)
        else:
            groups.append([x])
    for o in words:
        x = min(p[0] for p in o["quad"])
        o["col"] = int(np.argmin([abs(x - np.mean(g)) for g in groups]))


# ---------- targets ----------

def _line_distance(px, py, p0, p1):
    """Distance of points (px, py) to the line (p0, p1)."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    n = math.hypot(dx, dy) or 1e-6
    return np.abs((px - p0[0]) * dy - (py - p0[1]) * dx) / n


def y2_targets(v, scale_out, out_size, core):
    """Extra targets (H x W x len(Y2_CHANNELS), uint8) of a ground-truth page v (quadrilaterals in full-photo coordinates,
    `scale_out` to the output). `core`: handwriting.core (same core as channel 0)."""
    W, H = out_size
    y = np.zeros((H, W, len(Y2_CHANNELS)), np.uint8)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
    ims = {k: Image.new("L", (W, H), 0) for k in ("extent", "off_list", "fingerprint", "crossed", "column", "core")}
    dr = {k: ImageDraw.Draw(i) for k, i in ims.items()}
    dist = np.zeros((H, W, 4), np.float32)
    cols = {}
    known_columns = True
    for o in word_objects(v):
        if o["category"] != "word" or o.get("hidden"):
            continue
        q = np.array(o["quad"], float) * scale_out
        if q[:, 0].max() < 0 or q[:, 0].min() > W or q[:, 1].max() < 0 or q[:, 1].min() > H:
            continue
        k, h = core(q)
        if h <= 0:
            continue
        m = Image.new("L", (W, H), 0)
        pts = [tuple(p) for p in k]
        ImageDraw.Draw(m).polygon(pts, fill=255)
        ImageDraw.Draw(m).point(tuple(np.mean(k, 0)), fill=255)
        dr["core"].polygon(pts, fill=255)
        dr["core"].point(tuple(np.mean(k, 0)), fill=255)
        sel = np.asarray(m) > 0
        a, b, c, d = q
        px, py = xx[sel], yy[sel]
        for j, (p0, p1) in enumerate(((a, d), (b, c), (a, b), (d, c))):   # left, right, top, bottom
            dist[..., j][sel] = np.maximum(dist[..., j][sel], _line_distance(px, py, p0, p1) / h)
        dr["extent"].polygon([tuple(p) for p in q], fill=255)
        if o.get("partial") or o.get("ignored") or o.get("fragment"):
            continue
        if "col" in o and o["col"] is not None:
            cols.setdefault(o["col"], []).extend([tuple(p) for p in k])
        else:
            known_columns = False
    for o in v.get("texts") or []:
        q = np.array(o["quad"], float) * scale_out
        pts = [tuple(p) for p in q]
        if o["category"] == "crossed":
            dr["crossed"].polygon(pts, fill=255)
            continue
        dr["off_list"].polygon(pts, fill=255)
        if o["category"] == "fingerprint":
            dr["fingerprint"].polygon(pts, fill=255)
    if known_columns and cols:
        for c, pts in cols.items():
            p = np.array(pts)
            dr["column"].polygon([tuple(x) for x in envelope(p)], fill=255)
    for j in range(4):
        y[..., j] = np.clip(np.round(dist[..., j] * DIST_SCALE), 0, 255).astype(np.uint8)
    y[..., 4] = np.asarray(ims["extent"])
    y[..., 5] = np.asarray(ims["off_list"])
    y[..., 6] = np.asarray(ims["fingerprint"])
    y[..., 7] = np.asarray(ims["crossed"])
    y[..., 8] = np.asarray(ims["column"]) if known_columns else UNKNOWN
    y[..., 9] = np.asarray(ims["core"])
    return y


def envelope(p):
    """Convex hull (monotone chain) of points (N x 2)."""
    p = sorted(map(tuple, np.round(p, 2)))
    if len(p) < 3:
        return p
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    bottom, height = [], []
    for x in p:
        while len(bottom) >= 2 and cross(bottom[-2], bottom[-1], x) <= 0:
            bottom.pop()
        bottom.append(x)
    for x in reversed(p):
        while len(height) >= 2 and cross(height[-2], height[-1], x) <= 0:
            height.pop()
        height.append(x)
    return bottom[:-1] + height[:-1]

