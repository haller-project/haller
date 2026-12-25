"""Procedural model of a hand-stamped metal seed-backup plate (CPU, numpy).

Produces, for one plate:
  - a random valid BIP39 test seed (os.urandom entropy + checksum), written in full or as 4-letter prefixes;
  - a layout of letter-punch impressions (per-letter jitter of position, rotation, depth, tilt; double strikes);
  - mesh.npy  : float32 height field in mm (top surface, MESH_PPM px/mm), NaN outside the plate outline;
  - maps.npy  : float16 RGBA detail maps at MAP_PPM px/mm:
                R = fine height in mm (scratches, punch-face texture) for shader bump,
                G = roughness offset, B = marker (paint) coverage, A = groove mask (dirt);
  - plate.json: plate size, thickness, seed, words, per-letter boxes (ground truth), parameters.

Physical model of a punch impression (letter i, punch face = glyph mask):
  depth d_i(p) = D_i * (1 + t_i . (p - c_i) / H), clipped at 0 (tilted punch: one side deeper, the other faint);
  impression(p) = clip(d_i(p) - dist_out(p) * cot(theta_i), 0, d_i(p)) (flat bottom, tapered walls);
  raised burr just outside the rim, broad shallow dent around each strike (the plate yields under the hammer).

Usage: python plate_gen.py OUT_DIR --fonts DIR [--seed-int N] [--variant full|short4] [--words 12|24] [--font F]
       [--model CONFIG.json] [--entropy-hex HEX] [--marker X] [--text WORD]

Draws: every optional feature of the model draws from its own random stream, so two model files that differ by one
key give twin plates (same seed, same layout, same defects) that differ only by that key.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.morphology import skeletonize

import layouts

HERE = Path(__file__).resolve().parent
WORDLIST = (HERE.parent.parent / "data" / "bip39_english.txt").read_text().split()   # repository data/
MESH_PPM = 20.0   # mesh vertices per mm
MAP_PPM = 40.0    # detail-map pixels per mm
TEXT_OVERRIDE = None
MODEL = {}        # model parameters (config/default.json, key "model"); {} = the defaults of this file
FONT_DIR = Path(os.environ.get("MP_FONTS", "fonts"))   # set by --fonts (fetch_assets.py fonts)
# Punch-like faces (weights per font); osifont is closest to generic letter-punch sets.
FONTS = [("osifont/osifont-lgpl3fe.ttf", 3), ("SairaCondensed/SairaCondensed-Regular.ttf", 2),
         ("ShareTechMono/ShareTechMono-Regular.ttf", 1), ("BarlowCondensed/BarlowCondensed-Regular.ttf", 2)]


def random_seed(n_words, rng_bytes):
    """Valid BIP39 mnemonic from given entropy bytes (16 for 12 words, 32 for 24)."""
    ent = rng_bytes
    h = hashlib.sha256(ent).digest()
    cs_bits = len(ent) * 8 // 32
    bits = int.from_bytes(ent, "big") << cs_bits | (h[0] >> (8 - cs_bits))
    total = len(ent) * 8 + cs_bits
    return [WORDLIST[(bits >> (total - 11 * (i + 1))) & 0x7FF] for i in range(n_words)]


def glyph_mask(font, ch, ppm, cap_mm):
    """Binary-ish glyph mask (float 0..1) at ppm px/mm, cap height cap_mm; returns mask and baseline-left anchor."""
    size = int(round(cap_mm * ppm * 1.45))
    f = ImageFont.truetype(str(font), size)
    # Scale so that the cap height of 'H' equals cap_mm.
    bb = f.getbbox("H")
    cap_px = bb[3] - bb[1]
    size2 = max(4, int(round(size * cap_mm * ppm / cap_px)))
    f = ImageFont.truetype(str(font), size2)
    bb = f.getbbox(ch)
    w, h = bb[2] - bb[0] + 8, bb[3] - bb[1] + 8
    im = Image.new("L", (w * 2, h * 2), 0)
    d = ImageDraw.Draw(im)
    d.text((4 * 2 - bb[0] * 2, 4 * 2 - bb[1] * 2), ch, fill=255, font=ImageFont.truetype(str(font), size2 * 2))
    im = im.resize((w, h), Image.LANCZOS)
    hb = f.getbbox("H")
    # Offset of the glyph image top-left relative to (left of advance box, cap top).
    off = (bb[0] - 4, bb[1] - hb[1] - 4)
    return np.asarray(im, np.float32) / 255.0, off


def glyph_advance(font, ch, H):
    """Ink width of a glyph in mm at cap height H."""
    f = ImageFont.truetype(str(font), 200)
    hb = f.getbbox("H")
    bb = f.getbbox(ch)
    return (bb[2] - bb[0]) * H / (hb[3] - hb[1])


def die_distort(g, ppm, H, seed):
    """Shape of one physical punch: smooth random warp, slight stroke-width change and a worn nick, fixed per
    character for the whole plate (the same die strikes every occurrence of that letter)."""
    r = np.random.default_rng(seed)
    h, w = g.shape
    amp = r.uniform(0.005, 0.013) * H * ppm
    def field():
        n = r.standard_normal((3, 3)).astype(np.float32)
        return ndimage.zoom(n, (h / 3, w / 3), order=3)[:h, :w] * amp
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = ndimage.map_coordinates(g, [yy + field(), xx + field()], order=1, mode="constant")
    k = r.normal(0, 0.008) * H * ppm          # die wear: stroke slightly thicker or thinner
    if abs(k) >= 0.5:
        st = np.ones((3, 3), bool)
        it = int(round(abs(k)))
        out = (ndimage.binary_dilation(out > 0.5, st, it) if k > 0 else
               ndimage.binary_erosion(out > 0.5, st, it)).astype(np.float32)
    if r.random() < 0.4:                       # chipped corner of the die face
        ys, xs = np.nonzero(out > 0.5)
        if len(ys):
            i = r.integers(len(ys))
            rad = r.uniform(0.03, 0.07) * H * ppm
            out[(yy - ys[i]) ** 2 + (xx - xs[i]) ** 2 < rad ** 2] = 0
    return out


CELL_PITCH = None   # set for box templates: letters stamped at a fixed pitch (mm) into the template's cells
LETTER_GAP = None   # repeated test word (--text): letter gap in mm, drawn once per plate (model key hodl_gap)


def generic_label(lr, font):
    """A generic maker's label for template plates (no brand name): 1-3 parts among material, product, word range
    and code; returns (text, font path relative to FONT_DIR)."""
    mat = ["TITANIUM", "TI GR.2", "GR1 TITANIUM", "AISI 316", "316L", "304 STAINLESS", "INOX 316", "STAINLESS",
           "SS316", "Ti-6Al-4V"]
    prod = ["SEED BACKUP", "RECOVERY PHRASE", "MNEMONIC", "WALLET BACKUP", "SEED PLATE", "COLD STORAGE", "BIP-39",
            "12 WORDS", "24 WORDS", "FIREPROOF", "KEEP SAFE", "SEED WORDS", "PRIVATE"]
    rng_ = ["WORDS 1-12", "WORDS 13-24", "1-12", "13-24", "PLATE A", "PLATE B", "SHEET 1/2", "SHEET 2/2",
            "PART 1", "PART 2"]
    n = int(lr.integers(1, 4))
    groups = [mat, prod, rng_]
    order = lr.permutation(3)[:n]
    parts = [str(lr.choice(groups[g])) for g in order]
    if lr.random() < 0.25:
        parts.append(str(lr.choice([f"LOT {int(lr.integers(10, 99))}-{int(lr.integers(100, 999))}",
                                    f"REV {str(lr.choice(list('ABCD')))}", f"{float(lr.choice([1.0, 1.5, 2.0, 3.0]))}MM"])))
    if lr.random() < 0.2:
        parts = [p.title() if not any(c.isdigit() for c in p) else p for p in parts]
    sep = str(lr.choice(["  ", " - ", " | ", "   "]))
    if lr.random() < 0.6:
        font = str(lr.choice(["BarlowCondensed/BarlowCondensed-Medium.ttf", "SairaCondensed/SairaCondensed-Regular.ttf",
                              "RobotoCondensed/RobotoCondensed[wght].ttf", "OverpassMono/OverpassMono[wght].ttf",
                              "ShareTechMono/ShareTechMono-Regular.ttf"]))
    return sep.join(dict.fromkeys(parts)), font


def build_layout(words, variant, rng, H, n_cols, font):
    """Character list (char, x_mm, y_mm, word index, kind) with hand spacing; letters never overlap.

    Each stamp is placed by eye after the previous one: gap = base gap * jitter, base gap 0.25-0.6 H.
    Columns are as wide as their longest line plus a gutter, so text never runs off the plate.
    """
    toks = [w.upper() if variant == "full" else w[:4].upper() for w in words]
    if TEXT_OVERRIDE:   # test plates stamped with one repeated word (e.g. HODL in published stress tests)
        toks = [TEXT_OVERRIDE] * len(toks)
    n = len(toks)
    rows = math.ceil(n / n_cols)
    u_gap = rng.uniform(0.25, 0.6)
    gap = H * u_gap
    # word_gap {gap: [lo, hi], jitter_mul}: letter gap of seed words (cap heights), mapped from the same draw, and
    # scale of its per-letter jitter (no extra draw; twins stay matched). Real stamped words are set tighter than the
    # default 0.25-0.6 H. Numbers, template cells and test-word gaps are unchanged.
    wg = MODEL.get("word_gap")
    gap_w = H * (wg["gap"][0] + (wg["gap"][1] - wg["gap"][0]) * (u_gap - 0.25) / 0.35) if wg else gap
    # Gap between the word number and the word; same single draw whatever the model range (twins stay matched).
    # Real plates often stamp the number almost against the word ("8SURFACE").
    num_gap = H * float(np.interp(rng.uniform(0, 1), [0, 1], MODEL.get("num_gap", [0.5, 1.4])))
    # line_pitch [lo, hi]: row pitch in cap heights, mapped from the same single draw (matched twins). Real reader
    # cuts often hold the rule or the row above or below; the default keeps 1.7-2.4.
    u_line = rng.uniform(1.7, 2.4)
    lp = MODEL.get("line_pitch")
    line = H * (lp[0] + (lp[1] - lp[0]) * (u_line - 1.7) / 0.7 if lp else u_line)
    right_align = rng.random() < 0.6
    digit_w = max(glyph_advance(font, d, H) for d in "0123456789")
    lines = []
    for i, t in enumerate(toks):
        num = str(i + 1)
        items = []
        x = (2 - len(num)) * (digit_w + gap) if right_align else 0.0
        for ch in num:
            items.append((ch, x, "num"))
            x += glyph_advance(font, ch, H) + gap * float(np.clip(rng.normal(1.0, 0.35), 0.4, 1.9))
        x = 2 * (digit_w + gap) + num_gap if right_align else x + num_gap
        for ch in t:
            z = float(np.clip(rng.normal(1.0, 0.45), 0.3, 2.2))      # drawn in both cases (twins stay matched)
            g_ = gap * z
            if CELL_PITCH:
                # Template cell: the letter is centred on its cell (the per-letter jitter added later moves it).
                cw = glyph_advance(font, ch, H)
                items.append((ch, x + (CELL_PITCH - cw) / 2, "word"))
                x += CELL_PITCH
            else:
                items.append((ch, x, "word"))
                # hodl_gap: the plate's wider letter gap with half the relative jitter of g_ (no extra draw;
                # letters spread over a template field are spaced more evenly than the full jitter at that gap).
                x += glyph_advance(font, ch, H) + (LETTER_GAP * (1 + 0.5 * (g_ / gap - 1)) if LETTER_GAP else
                                                   gap_w * (1 + wg.get("jitter_mul", 1.0) * (z - 1)) if wg else g_)
        lines.append((items, x - gap))
    gutter = H * rng.uniform(1.2, 3.0)
    chars = []
    x0 = 0.0
    for c in range(n_cols):
        idx = list(range(c * rows, min(n, (c + 1) * rows)))
        if not idx:
            break
        for r, i in enumerate(idx):
            for (ch, x, kind) in lines[i][0]:
                chars.append((ch, x0 + x, r * line, i, kind))
        x0 += max(lines[i][1] for i in idx) + gutter
    width = x0 - gutter
    height = (rows - 1) * line + H
    return toks, chars, width, height


def plate_outline(Wmm, Hmm, ppm, radius, holes):
    """Mask of the plate outline (1 inside) and signed distance to the edge in mm (positive inside)."""
    ny, nx = int(round(Hmm * ppm)), int(round(Wmm * ppm))
    y, x = (np.mgrid[0:ny, 0:nx] + 0.5) / ppm
    # Rounded rectangle.
    qx = np.maximum(np.abs(x - Wmm / 2) - (Wmm / 2 - radius), 0)
    qy = np.maximum(np.abs(y - Hmm / 2) - (Hmm / 2 - radius), 0)
    inside_rect = np.maximum(np.abs(x - Wmm / 2) - Wmm / 2, np.abs(y - Hmm / 2) - Hmm / 2)
    d_rr = np.where((qx > 0) | (qy > 0), np.hypot(qx, qy) - radius, inside_rect)
    sd = -d_rr
    for (hx, hy, hr) in holes:
        sd = np.minimum(sd, np.hypot(x - hx, y - hy) - hr)
    return sd


def scratches(shape, ppm, rng, n_fine, n_coarse, clusters, n_micro=0, zones=None):
    """Scratch field 0..1 (depth weight) of random line segments, anti-aliased by supersampling.

    zones: optional (generator, n_zones, share). A share of the fine scratches is moved into a few wear zones with a
    dominant direction and less curvature (evenly spread curved hairlines look procedural). The main generator
    draws exactly as without zones, so twins stay matched."""
    ny, nx = shape
    im = Image.new("F", (nx, ny), 0.0)
    d = ImageDraw.Draw(im)
    Wmm, Hmm = nx / ppm, ny / ppm

    def seg(x0, y0, ang, L, wmm, val, curve=0.0):
        pts = []
        wob, wobble = 0.0, rng.uniform(0.0, 0.01)    # hand-made scratches wander, never ruler-straight
        steps = max(2, int(L * 2))
        for s in range(steps + 1):
            t = s / steps
            wob += rng.normal(0, wobble)
            a = ang + curve * (t - 0.5) + wob
            pts.append(((x0 + math.cos(a) * L * t) * ppm, (y0 + math.sin(a) * L * t) * ppm))
        wpx = wmm * ppm
        # Lines thinner than a pixel: draw 1 px with reduced value.
        d.line(pts, fill=float(val * min(1.0, wpx)), width=max(1, int(round(wpx))))

    zl = []
    if zones:
        zrng, nz, zshare = zones
        zl = [(zrng.uniform(0, Wmm), zrng.uniform(0, Hmm), zrng.uniform(0, math.pi),
               zrng.uniform(0.08, 0.3) * min(Wmm, Hmm)) for _ in range(nz)]
    for _ in range(n_fine):
        x0, y0, ang = rng.uniform(-5, Wmm), rng.uniform(-5, Hmm), rng.uniform(0, 2 * math.pi)
        L, w, v, cu = rng.lognormal(0.8, 0.9), rng.uniform(0.006, 0.04), rng.uniform(0.15, 1.0), rng.normal(0, 0.3)
        if zl and zrng.random() < zshare:
            cx, cy, za, zr = zl[int(zrng.integers(len(zl)))]
            x0, y0 = cx + zrng.normal(0, zr), cy + zrng.normal(0, zr)
            ang, cu = za + zrng.normal(0, 0.2) + (math.pi if zrng.random() < 0.5 else 0.0), cu * 0.3
        seg(x0, y0, ang, L, w, v, cu)
    for _ in range(n_micro):     # handling wear: many short shallow scratches in all directions
        seg(rng.uniform(-1, Wmm), rng.uniform(-1, Hmm), rng.uniform(0, 2 * math.pi), rng.lognormal(-0.2, 0.6),
            rng.uniform(0.008, 0.025), rng.uniform(0.15, 0.6), rng.normal(0, 0.3))
    for _ in range(n_coarse):
        seg(rng.uniform(0, Wmm), rng.uniform(0, Hmm), rng.uniform(0, 2 * math.pi), rng.uniform(3, 25),
            rng.uniform(0.01, 0.04), rng.uniform(0.3, 0.7), rng.normal(0, 0.1))
    for _ in range(clusters):    # wiping marks: bundles of near-parallel hairlines
        cx, cy, ang = rng.uniform(0, Wmm), rng.uniform(0, Hmm), rng.uniform(0, math.pi)
        for _ in range(rng.integers(8, 40)):
            off = rng.normal(0, 2.5)
            seg(cx - math.sin(ang) * off + rng.normal(0, 3), cy + math.cos(ang) * off + rng.normal(0, 3),
                ang + rng.normal(0, 0.03), rng.uniform(2, 18), rng.uniform(0.004, 0.012), rng.uniform(0.2, 0.7),
                rng.normal(0, 0.05))
    return np.asarray(im, np.float32).clip(0, 1)


def fbm(shape, rng, scales, amps):
    """Sum of upsampled Gaussian noise octaves (smooth fractal field), mean 0."""
    out = np.zeros(shape, np.float32)
    for s, a in zip(scales, amps):
        sm = (max(2, int(shape[0] / s)), max(2, int(shape[1] / s)))
        n = rng.standard_normal(sm).astype(np.float32)
        out += a * ndimage.zoom(n, (shape[0] / sm[0], shape[1] / sm[1]), order=3)[:shape[0], :shape[1]]
    return out


def fingerprints(shape, ppm, rng, n):
    """Oily fingerprint smudges: ridge pattern inside elliptical patches (0..1)."""
    ny, nx = shape
    out = np.zeros(shape, np.float32)
    for _ in range(n):
        cx, cy = rng.uniform(0, nx / ppm), rng.uniform(0, ny / ppm)
        a, b = rng.uniform(6, 9), rng.uniform(8, 12)
        ang = rng.uniform(0, math.pi)
        r = int((b + 2) * ppm)
        x0, y0 = int(cx * ppm) - r, int(cy * ppm) - r
        yy, xx = np.mgrid[y0:y0 + 2 * r, x0:x0 + 2 * r]
        ok = (yy >= 0) & (yy < ny) & (xx >= 0) & (xx < nx)
        X, Y = xx / ppm - cx, yy / ppm - cy
        u = X * math.cos(ang) + Y * math.sin(ang)
        v = -X * math.sin(ang) + Y * math.cos(ang)
        # Envelope with a ragged edge; the pad is often only partly pressed (half print).
        edge = fbm(u.shape, rng, [u.shape[0] / 6, u.shape[0] / 20], [0.15, 0.06])
        rr = np.sqrt((u / a) ** 2 + (v / b) ** 2) + edge
        env = np.clip((1 - rr) * 3, 0, 1)
        if rng.random() < 0.5:
            cut = rng.uniform(-0.5, 0.5) * b
            env *= np.clip((v - cut) / 1.5, 0, 1) if rng.random() < 0.5 else np.clip((cut - v) / 1.5, 0, 1)
        # Ridge flow: loop-like phase field strongly warped at the scale of a few millimetres, so the ridges
        # are curved and irregular, never concentric circles.
        w1 = fbm(u.shape, rng, [u.shape[0] / 4, u.shape[0] / 12], [1.2, 0.4])
        phase = 0.55 * v + 0.45 * np.hypot(u, v - rng.uniform(-2, 2)) + w1
        ridge = 0.5 + 0.5 * np.sin(2 * math.pi * phase / rng.uniform(0.42, 0.55))
        # Most of the print is smeared: ridges show only in patches.
        clear = np.clip(fbm(u.shape, rng, [u.shape[0] / 5], [1.0]) + rng.uniform(-0.6, 0.2), 0, 1)
        val = env * (0.5 + 0.5 * (clear * ridge + (1 - clear) * 0.5)) * rng.uniform(0.25, 0.7)
        out[yy[ok], xx[ok]] = np.maximum(out[yy[ok], xx[ok]], val[ok])
    return out


def extra_stamps(lines, font, H, rng, width, height):
    """Lines stamped under the seed block, given by the caller (model key extra_lines = [{"text", "kind"}]): the
    fingerprint, a check code. Same punches and cap height as the words. Returns the character list (word index -1, -2,
    ...), and the width and height of the block with these lines."""
    gap = H * rng.uniform(0.25, 0.6)
    pitch = H * rng.uniform(2.3, 3.2)
    at = rng.uniform(0.0, 1.0)              # horizontal place under the block: left to right
    out, y = [], height - H
    for n, line in enumerate(lines):
        x, row = 0.0, []
        for ch in line["text"]:
            if ch == " ":
                x += 2 * gap
                continue
            row.append((ch, x))
            x += glyph_advance(font, ch, H) + gap * float(np.clip(rng.normal(1.0, 0.3), 0.4, 1.8))
        x0 = max(0.0, width - (x - gap)) * at
        y += pitch
        out += [(ch, x0 + u, y, -1 - n, line["kind"]) for ch, u in row]
        width = max(width, x - gap)
    return out, width, y + H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seed-int", type=int, default=None, help="RNG seed for layout/defects (not the mnemonic)")
    ap.add_argument("--variant", choices=["full", "short4"], default=None)
    ap.add_argument("--words", type=int, choices=[12, 24], default=None)
    ap.add_argument("--font", default=None)
    ap.add_argument("--fonts", default=None, help="font folder written by fetch_assets.py fonts (default: $MP_FONTS)")
    ap.add_argument("--marker", type=float, default=None, help="probability-free override: marker fill 0..1")
    ap.add_argument("--text", default=None, help="stamp this word in every slot instead of the seed words")
    ap.add_argument("--entropy-hex", default=None,
                    help="seed entropy (hex); default: os.urandom. Twin plates share it")
    ap.add_argument("--model", default=None, help="JSON file or string of model parameters")
    a = ap.parse_args()
    global TEXT_OVERRIDE
    TEXT_OVERRIDE = a.text.upper() if a.text else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed_int)
    variant = a.variant or ("full" if rng.random() < 0.5 else "short4")
    n_words = a.words or (24 if rng.random() < 0.45 else 12)
    global MODEL, FONT_DIR
    if a.fonts:
        FONT_DIR = Path(a.fonts)
    if a.model:
        MODEL = json.loads(Path(a.model).read_text() if Path(a.model).exists() else a.model)
    ent = bytes.fromhex(a.entropy_hex) if a.entropy_hex else b""
    while True:   # test seed, fresh entropy; seeds with a repeated word are redrawn (they look artificial)
        e = ent[:16 if n_words == 12 else 32] if len(ent) >= (16 if n_words == 12 else 32) else None
        words = random_seed(n_words, e or os.urandom(16 if n_words == 12 else 32))
        if len(set(words)) == n_words:
            break
        ent = hashlib.sha256(ent).digest() * 2 if ent else b""
    wts = np.array([w for _, w in FONTS], float)
    font = Path(a.font) if a.font else FONT_DIR / FONTS[rng.choice(len(FONTS), p=wts / wts.sum())][0]

    H = float(rng.choice([2.5, 3.0, 3.0, 3.0, 4.0, 5.0]) * rng.uniform(0.97, 1.03))   # 3 mm = 1/8" stamp set
    if n_words == 24:
        n_cols = int(rng.choice([2, 3, 3, 4])) if variant == "short4" else int(rng.choice([2, 3]))
    else:
        n_cols = int(rng.choice([2, 2, 3]))
    global CELL_PITCH
    crng = np.random.default_rng(int(a.seed_int or 0) + 4721)     # own stream: twins stay matched
    # Optional cell_boxes_p_words: separate probability for seed-word plates (test plates keep cell_boxes_p); the
    # same single draw is compared, so streams are unchanged and absent = unchanged.
    cb_p = MODEL.get("cell_boxes_p", 0.0)
    if not TEXT_OVERRIDE and "cell_boxes_p_words" in MODEL:
        cb_p = MODEL["cell_boxes_p_words"]
    cells_flag = crng.random() < cb_p
    if cells_flag:
        CELL_PITCH = max(glyph_advance(font, c, H) for c in "MWHOD") * crng.uniform(1.15, 1.6)
    global LETTER_GAP
    hg = MODEL.get("hodl_gap")
    if hg and TEXT_OVERRIDE:
        # Test plates stamped with one repeated short word (HODL) spread its letters over a field made for
        # longer words: on published stress-test plates the word box is about 1.3x wider for its height than
        # with seed-word spacing. Gap in cap heights, own stream: twins stay matched.
        LETTER_GAP = H * float(np.random.default_rng(int(a.seed_int or 0) + 5387).uniform(*hg))
        if cells_flag:
            CELL_PITCH = max(glyph_advance(font, c, H) for c in "MWHOD") + LETTER_GAP
    toks, chars, tw, th = build_layout(words, variant, rng, H, n_cols, font)
    extra = []
    if MODEL.get("extra_lines") and not MODEL.get("layout"):     # own stream: the words are those of the twin
        extra, tw, th = extra_stamps(MODEL["extra_lines"], font, H,
                                     np.random.default_rng([int(a.seed_int or 0), 6553]), tw, th)
    margin = rng.uniform(4, 9)
    hole = rng.random() < 0.45
    # Uneven margins: text block placed by eye, not centred.
    mx = (margin * rng.uniform(0.75, 1.25), margin * rng.uniform(0.75, 1.25))
    my = (margin * rng.uniform(0.75, 1.25), margin * rng.uniform(0.75, 1.25))
    Wmm = tw + mx[0] + mx[1]
    Hmm = th + my[0] + my[1] + (6 if hole else 0)
    # tall_p: blank plate area below the text (commercial and cut blanks are taller than the text block; real
    # captures show plates that fill the portrait frame). Own stream.
    trng = np.random.default_rng(int(a.seed_int or 0) + 9133)
    if trng.random() < MODEL.get("tall_p", 0.0) and Wmm < 120:
        Hmm = max(Hmm, Wmm * trng.uniform(*MODEL.get("tall_aspect", [0.95, 1.5])))
    radius = float(rng.choice([0.0, 1.0, 3.0, 5.0, 5.0])) * rng.uniform(0.8, 1.2)
    holes = [(Wmm / 2 if rng.random() < 0.5 else margin * 0.8, 4.0, rng.uniform(1.8, 3.0))] if hole else []
    if hole and holes[0][0] < Wmm / 3:
        holes.append((Wmm - holes[0][0], 4.0, holes[0][2]))
    thickness = float(rng.choice([0.8, 1.0, 1.0, 1.5, 1.5, 2.0]))
    ox, oy = mx[0], my[0] + (6 if hole else 0)
    # layout {"kind": "sticks" | "tags" | "pair"} (layouts.py): pieces with their own outline replace the plate. Own
    # stream; absent key: draws and output unchanged.
    lay, pieces = MODEL.get("layout"), None
    if lay:
        qrng = np.random.default_rng([int(a.seed_int or 0), 8231])
        width = lambda ch, cap: glyph_advance(font, ch, cap)
        upper = [w.upper() if variant == "full" else w[:4].upper() for w in words]
        if lay["kind"] == "pair":
            CELL_PITCH = None
            stamps, pieces, Wmm, Hmm, lay_info = layouts.pair_layout(upper, variant, qrng, H, font, build_layout)
        else:
            stamps, pieces, Wmm, Hmm, lay_info = layouts.pieces_layout(upper, lay["kind"], qrng, H, width)
        toks, holes, hole, ox, oy, CELL_PITCH = upper, [], True, 0.0, 0.0, None
        chars = [(t["ch"], t["x"], t["y"], t["wi"], t["kind"]) for t in stamps]
        # Cap height in pixels of the 288 x 384 detector input that the camera should give (generate.py).
        lay_info["cap_det_target"] = float(qrng.uniform(4, 9)) if lay["kind"] != "pair" else None

    # ---- impressions at mesh resolution, detail at map resolution (computed at map res, then resampled)
    # Resolution capped for large plates (memory of the Blender job): <= 12 Mpx maps, <= 3.5 M mesh vertices.
    ppm = min(MAP_PPM, math.sqrt(12e6 / (Wmm * Hmm)))
    mesh_ppm = min(MESH_PPM, math.sqrt(3.5e6 / (Wmm * Hmm)))
    ny, nx = int(round(Hmm * ppm)), int(round(Wmm * ppm))
    imp = np.zeros((ny, nx), np.float32)       # impression depth (mm, positive = into the plate)
    burr = np.zeros((ny, nx), np.float32)
    dent = np.zeros((ny, nx), np.float32)
    face = np.zeros((ny, nx), np.float32)      # punch-face texture weight
    halo = np.zeros((ny, nx), np.float32)      # flattened, glossier grain around each strike
    # Same single draw whatever the model range, so that twins stay matched (quantile mapping).
    u_depth = rng.uniform(0.0, 1.0)
    d_lo, d_hi = MODEL.get("depth_range_mm", [0.04, 0.16])
    base_depth = (d_lo * (d_hi / d_lo) ** u_depth if MODEL.get("depth_log") else d_lo + (d_hi - d_lo) * u_depth)
    base_depth *= (H / 3.0) ** 0.5 * (1.3 if thickness <= 1.0 else 1.0)
    theta = math.radians(rng.uniform(18, 32))       # wall angle from vertical
    face_half_p = rng.uniform(0.05, 0.11)       # half width of the flat punch face
    cot = 1 / math.tan(theta)
    groove_w = float(np.interp(rng.uniform(0, 1), [0, 1], MODEL.get("groove_w", [1.1, 1.6])))          # groove half width / glyph half stroke width
    prof_p = rng.uniform(1.0, 2.0)             # groove profile exponent (1: V, 2: rounded U)
    burr_amp = rng.uniform(0.02, 0.12)         # raised lip height / local depth
    burr_w = rng.uniform(0.12, 0.3)            # lip width (mm)
    # Per-word drift (people re-align after each word) and per-line baseline wander.
    boxes = []
    word_drift = {}
    hammer_bias = rng.normal(0, 0.15, 2)       # consistent tilt bias of this person's strikes
    unev = rng.uniform(0.5, 1.5) * MODEL.get("unev_mul", 1.0)   # how uneven this person's stamping is
    die_seed = int(rng.integers(1 << 30)) if rng.random() < 0.85 else None
    commercial = rng.random() < (0.7 if variant == "short4" else 0.1)   # 4-letter words: mostly on grid plates
    # commercial_p {"full": p, "short4": p}: share of laser-marked template plates (most published seed-word plates
    # are printed templates). It can only raise the base share. Own stream, and the numbers it prints still make
    # their stamp draws (discarded), so twins stay matched.
    cp = MODEL.get("commercial_p")
    print_nums = False
    if cp and not commercial:
        p0 = 0.7 if variant == "short4" else 0.1
        p1 = float(cp.get(variant, p0))
        print_nums = p1 > p0 and np.random.default_rng(int(a.seed_int or 0) + 6211).random() < (p1 - p0) / (1 - p0)
    printed = []
    if lay:     # nothing printed: every mark of a layout is in its stamps
        commercial = print_nums = False
    raised = np.zeros((ny, nx), np.float32) if lay else None
    for ci, (ch, x, y, wi, kind) in enumerate(chars + extra):
        piece = stamps[ci] if lay else None
        Hc = piece["cap"] if piece else H
        if wi not in word_drift:
            word_drift[wi] = (rng.normal(0, 0.07 * H), rng.normal(0, 0.05 * H), rng.normal(0, 0.8))
        dx, dy, drot = word_drift[wi]
        jx, jy = rng.normal(0, 0.08 * H * unev), rng.normal(0, 0.12 * H * unev) * MODEL.get("jy_mul", 1.0)
        rot = drot + rng.normal(0, 3.0 * unev) + (rng.choice([-1, 1]) * rng.uniform(4, 9) if rng.random() < 0.05 else 0)
        D = base_depth * float(np.clip(rng.lognormal(0, 0.22 * unev * MODEL.get("depth_sd_mul", 1.0)), 0.45, 1.7))   # per-letter strike depth
        if rng.random() < 0.06 * unev * MODEL.get("light_strike_mul", 1.0):   # light strike
            D *= rng.uniform(0.3, 0.55)
        tilt = hammer_bias + rng.normal(0, 0.45 * unev * MODEL.get("tilt_sd_mul", 1.0), 2)
        g, off = glyph_mask(font, ch, ppm, Hc)
        if die_seed is not None:
            g = die_distort(g, ppm, Hc, die_seed + ord(ch))
        if piece:
            D *= piece["depth"]
            if piece["mirror"]:
                g = g[:, ::-1]
            rot -= math.degrees(piece["ang"])     # ndimage.rotate turns counter-clockwise, piece angles clockwise
        if commercial and kind == "num":
            # Commercial plate: numbers are laser-printed, not stamped.
            if not printed or printed[-1][0] != wi:
                printed.append((wi, str(wi + 1), ox + x, oy + y))
            continue
        skip = print_nums and kind == "num"      # printed instead of stamped; draws kept
        if skip and (not printed or printed[-1][0] != wi):
            printed.append((wi, str(wi + 1), ox + x, oy + y))
        ccx = ox + x + dx + jx + (off[0] + g.shape[1] / 2) / ppm     # glyph centre before rotation
        ccy = oy + y + dy + jy + (off[1] + g.shape[0] / 2) / ppm
        if piece:     # x, y of a layout stamp are the glyph centre (pair: the left edge of the letter box)
            ccx = x + jx + (g.shape[1] / 2 / ppm + off[0] / ppm if piece.get("left") else 0.0)
            ccy = y + jy
        g = ndimage.rotate(g, rot, reshape=True, order=1)
        gx, gy = ccx - g.shape[1] / 2 / ppm, ccy - g.shape[0] / 2 / ppm
        strikes = [(0.0, 0.0, 1.0)]
        if rng.random() < 0.05 * unev * MODEL.get("double_strike_mul", 1.0):   # double strike / bounce
            strikes.append((rng.normal(0, 0.12), rng.normal(0, 0.12), rng.uniform(0.3, 0.8)))
        for (sx, sy, sf) in strikes:
            pad = int(1.2 * ppm) + 2
            bin_ = g > 0.5
            if not bin_.any():
                continue
            gp = np.pad(bin_, pad)
            # Rounded V/U groove around the punch-face centreline (the glyph skeleton): depth falls from the
            # centreline to the groove edge as 1 - (r / hw)^p, so the walls are gentle and shade over the whole
            # stroke width, stroke ends are rounded, and there is no flat floor nor sharp rim (real punch faces are
            # rounded ridges, not flat-topped).
            din = ndimage.distance_transform_edt(gp) / ppm
            skel = skeletonize(gp)
            half = float(np.median(din[skel])) if skel.any() else 0.0
            # Distance to the stroke centreline from the signed distance to the glyph outline (no skeleton
            # spurs at stroke ends and corners, which made hooks on L and E).
            dout = ndimage.distance_transform_edt(~gp) / ppm
            r_sk = np.clip(half - np.where(gp, din, -dout), 0, None)
            hw = max(half, 0.05) * groove_w * rng.uniform(0.92, 1.08)
            hh, ww = gp.shape
            yy, xx = np.mgrid[0:hh, 0:ww]
            cy_, cx_ = hh / 2, ww / 2
            d_loc = D * sf * (1 + (tilt[0] * (xx - cx_) + tilt[1] * (yy - cy_)) / (H * ppm))
            # Depth also varies along the strokes (uneven punch face, plate yielding unevenly).
            d_loc = d_loc * np.clip(1 + 0.35 * unev * fbm((hh, ww), rng, [0.6 * ppm, 0.25 * ppm], [1.0, 0.5]), 0.3, 1.8)
            d_loc = np.clip(d_loc, 0.06 * D * sf, None)    # a tilted strike can fade out on one side
            prof = np.clip(1 - (r_sk / hw) ** prof_p, 0, None)
            im_l = d_loc * prof
            ridge = prof > 0.6
            u = r_sk - hw                              # distance outside the groove edge
            w = burr_w * rng.uniform(0.85, 1.15)
            br = np.where(u > 0, (u / w) * np.exp(1 - u / w), 0) * d_loc * burr_amp * rng.uniform(0.4, 1.6)
            X0 = int(round((gx + sx) * ppm)) - pad
            Y0 = int(round((gy + sy) * ppm)) - pad
            y0c, x0c = max(0, Y0), max(0, X0)
            y1c, x1c = min(ny, Y0 + hh), min(nx, X0 + ww)
            if y1c <= y0c or x1c <= x0c:
                continue
            if skip:
                rng.uniform(0.4, 0.9)        # the halo draw below
                continue
            sl = (slice(y0c, y1c), slice(x0c, x1c))
            ls = (slice(y0c - Y0, y1c - Y0), slice(x0c - X0, x1c - X0))
            if piece and piece["raised"]:     # struck from the other side: a raised mark on this face
                raised[sl] = np.maximum(raised[sl], im_l[ls])
                continue
            imp[sl] = np.maximum(imp[sl], im_l[ls])
            burr[sl] = np.maximum(burr[sl], br[ls])
            face[sl] = np.maximum(face[sl], (ridge[ls] * (d_loc[ls] > 0.01)).astype(np.float32))
            halo[sl] = np.maximum(halo[sl], np.clip(1 - np.maximum(u[ls], 0) / rng.uniform(0.4, 0.9), 0, 1))
        # Broad dent: the plate yields around each strike.
        cxm, cym = gx + g.shape[1] / 2 / ppm, gy + g.shape[0] / 2 / ppm
        if not skip:
            boxes.append({"char": ch, "word": wi, "kind": kind,
                          "bbox_mm": [gx, gy, gx + g.shape[1] / ppm, gy + g.shape[0] / ppm], "depth_mm": D})
        dent_amp = D * rng.uniform(0.02, 0.08) * (2.0 if thickness <= 1.5 else 1.0)
        r = int(4 * H * ppm)
        Y0, X0 = int(cym * ppm) - r, int(cxm * ppm) - r
        yy, xx = np.mgrid[Y0:Y0 + 2 * r, X0:X0 + 2 * r]
        ok = (yy >= 0) & (yy < ny) & (xx >= 0) & (xx < nx)
        sig = H * rng.uniform(0.6, 1.1)
        val = dent_amp * np.exp(-(((xx - cxm * ppm) ** 2 + (yy - cym * ppm) ** 2) / (sig * ppm) ** 2))
        if not skip:
            dent[yy[ok], xx[ok]] += val[ok]

    imp = ndimage.gaussian_filter(imp, 0.02 * ppm)    # rounded groove edge (~0.02 mm)
    burr = np.where(imp > 0.002, 0, burr)
    sd = layouts.outline(pieces, Wmm, Hmm, ppm) if lay else plate_outline(Wmm, Hmm, ppm, radius, holes)
    sd = sd[:ny, :nx]
    # Cut edges are not perfect: low-amplitude waviness and a few nicks.
    sd = sd + fbm((ny, nx), rng, [ny / 20, ny / 80], [0.03, 0.012])
    for _ in range(int(rng.integers(0, 4))):
        cx_, cy_ = rng.uniform(0, Wmm), rng.choice([0.0, Hmm])
        if rng.random() < 0.5:
            cx_, cy_ = rng.choice([0.0, Wmm]), rng.uniform(0, Hmm)
        yy_, xx_ = np.ogrid[0:ny, 0:nx]
        nick = rng.uniform(0.15, 0.5) - np.hypot(xx_ / ppm - cx_, yy_ / ppm - cy_)
        sd = np.minimum(sd, np.where(nick > 0, -nick, np.inf))
    warp = fbm((ny, nx), rng, [ny / 1.5, ny / 4], [rng.uniform(0.02, 0.12), 0.01])
    # Bow of thin plates after stamping (0.3-2 mm over 100 mm), as a tilted cylinder plus a little twist.
    if thickness <= 1.5 and rng.random() < 0.7:
        yy_, xx_ = np.mgrid[0:ny, 0:nx].astype(np.float32) / ppm
        ang = rng.uniform(0, math.pi)
        u_ = (xx_ - Wmm / 2) * math.cos(ang) + (yy_ - Hmm / 2) * math.sin(ang)
        sag = rng.uniform(0.1, 0.6) * (1.0 if thickness <= 1.0 else 0.5)
        warp += sag * (u_ / 50.0) ** 2 * rng.choice([-1, 1])
        warp += rng.normal(0, 0.15) * (xx_ - Wmm / 2) * (yy_ - Hmm / 2) / 2500.0
        warp -= warp.min()
    if lay:     # loose pieces lie flat on the table: no common bow
        warp = np.zeros((ny, nx), np.float32)
    edge_r = rng.uniform(0.03, 0.12)
    t = np.clip(1 - sd / edge_r, 0, 1)
    edge_drop = edge_r * (1 - np.sqrt(np.clip(1 - t ** 2, 0, 1)))
    # No rounding of the top edge: on the vertex grid it produced a dashed highlight along the outline.
    height = warp - dent + burr - imp
    if lay:
        height = height + ndimage.gaussian_filter(raised, 0.08 * ppm)
    rv = np.random.default_rng(int(a.seed_int or 0) + 6143)    # own stream: twins stay matched
    rivet_ring = np.zeros((ny, nx), np.float32)
    if not hole and rv.random() < MODEL.get("rivet_p", 0.0):
        # Rivets or screw heads at the corners (commercial plates screwed together):
        # a dome on the plate with a dark seam around it.
        R = rv.uniform(1.6, 3.0)
        inset = max(R + 1.0, min(mx[0], my[0]) * rv.uniform(0.4, 0.6))
        corners = [(inset, inset), (Wmm - inset, inset), (inset, Hmm - inset), (Wmm - inset, Hmm - inset)]
        if rv.random() < 0.5:
            corners = corners[:2] if rv.random() < 0.5 else [corners[0], corners[3]]
        yy_, xx_ = np.mgrid[0:ny, 0:nx].astype(np.float32) / ppm
        hd = rv.uniform(0.3, 0.9)
        for (cx_, cy_) in corners:
            rr = np.hypot(xx_ - cx_, yy_ - cy_) / R
            height += np.where(rr < 1, hd * np.sqrt(np.clip(1 - rr ** 2, 0, 1)), 0).astype(np.float32)
            rivet_ring = np.maximum(rivet_ring, np.clip(1 - np.abs(rr - 1.0) / 0.12, 0, 1))
    # Mesh field at MESH_PPM.
    f = mesh_ppm / ppm
    mesh = ndimage.zoom(height, f, order=1).astype(np.float32)
    sdm = ndimage.zoom(sd, f, order=1)
    mesh[sdm < 0] = np.nan
    np.save(out / "sd.npy", sdm.astype(np.float32))

    # ---- detail maps
    wear = rng.uniform(0, 1) ** 1.5     # 0: new plate, 1: well handled
    sz = MODEL.get("scratch_zones")      # [min zones, max zones, share of fine scratches in zones]
    zarg = None
    if sz:
        zr_ = np.random.default_rng(int(a.seed_int or 0) + 8807)     # own stream: twins stay matched
        zarg = (zr_, int(zr_.integers(sz[0], sz[1] + 1)), float(sz[2]))
    scr = scratches((ny, nx), ppm, rng, int(rng.integers(60, 400)), int(rng.integers(0, 2)), int(rng.integers(1, 6)),
                    n_micro=int(wear * Wmm * Hmm * rng.uniform(0.1, 0.5)), zones=zarg)
    fp = fingerprints((ny, nx), ppm, rng, int(rng.choice([0, 0, 0, 1, 1, 2])))
    # fp_mul scales the fingerprint smudges (0 removes them) without changing any draw: at low resolution they can
    # look like pale cloud-shaped blotches.
    fp = fp * float(MODEL.get("fp_mul", 1.0))
    se = MODEL.get("scratch_extra")
    if se:
        # Long, visible handling scratches at plate scale (real surfaces are worn and scratched). Own stream.
        xrng = np.random.default_rng(int(a.seed_int or 0) + 5521)
        n_x = int(xrng.integers(se[0], se[1] + 1) * Wmm * Hmm / 4000)
        ex = scratches((ny, nx), ppm, xrng, 0, n_x, int(xrng.integers(0, 4)))
        scr = np.maximum(scr, ex * xrng.uniform(0.5, 1.0))
    # Oily haze / wipe smears (broad low-frequency patches) and dust specks.
    # No broad haze: low-frequency blotches look like procedural noise.
    haze = np.zeros((ny, nx), np.float32)
    dust = np.zeros((ny, nx), np.float32)
    nd = int(rng.integers(0, 25))         # few dust specks: many isolated white dots look synthetic
    dy_, dx_ = rng.integers(0, ny, nd), rng.integers(0, nx, nd)
    dust[dy_, dx_] = rng.uniform(0.5, 1.0, nd)
    dust = np.clip(ndimage.gaussian_filter(dust, rng.uniform(0.6, 1.5)) * 6, 0, 1)
    # Lint fibres: a few thin curved threads.
    for _ in range(int(rng.random() < 0.1)):     # lint fibre, rare
        t_ = np.linspace(0, 1, 200)
        cx_, cy_ = rng.uniform(0, nx), rng.uniform(0, ny)
        L_ = rng.uniform(2, 8) * ppm
        a0, a1 = rng.uniform(0, 2 * math.pi), rng.normal(0, 2)
        px = (cx_ + np.cumsum(np.cos(a0 + a1 * t_ ** 2)) * L_ / 200).astype(int)
        py = (cy_ + np.cumsum(np.sin(a0 + a1 * t_ ** 2)) * L_ / 200).astype(int)
        ok_ = (px >= 0) & (px < nx) & (py >= 0) & (py < ny)
        dust[py[ok_], px[ok_]] = 0.8

    # Grime: millimetre-scale darker patches caught in the surface texture (handling, oxide, residue), stronger
    # in scratched areas (real surfaces are mottled at 0.5-3 mm, not clean gradients).
    gs = MODEL.get("grime_scale", 1.0)       # < 1: finer grime
    grng = np.random.default_rng(int(rng.integers(1 << 31)))   # own stream: twins stay matched after it
    gf = fbm((ny, nx), grng, [ppm * 3 * gs, ppm * 1.2 * gs, ppm * 0.5 * gs], [1.0, 0.6, 0.35])
    gf = gf / (gf.std() + 1e-6) + scr * 1.5
    grime_amt = rng.uniform(0, 1) ** 1.3 * MODEL.get("grime_mul", 1.0)
    grime = np.clip((gf - rng.uniform(0.3, 1.5)) * rng.uniform(0.4, 1.0), 0, 1) * grime_amt
    facetex = fbm((ny, nx), rng, [ny / 400, ny / 120], [0.004, 0.003]) * face
    fine_h = (-scr * rng.uniform(0.004, 0.012) + facetex).astype(np.float32)
    groove = np.maximum(np.clip(imp / 0.03, 0, 1), rivet_ring)
    rough = (scr * 0.25 + fp * rng.uniform(0.2, 0.45) + haze * rng.uniform(0.02, 0.06) + face * rng.uniform(0.08, 0.3) - halo * 0.06
             + fbm((ny, nx), rng, [ny / 8, ny / 40], [0.02, 0.015]) * MODEL.get("rough_lf_mul", 1.0))
    # rough_lf_mul < 1: weaker plate-scale roughness patches (they reflect the environment as clouds)
    marker_p = a.marker if a.marker is not None else (rng.uniform(0.6, 1.0) if rng.random() < 0.15 else 0.0)
    # Paired marker study (MODEL "marker_study": {"on": bool, "modes": {"full"|"partial"|"overfilled": weight},
    # "strength": [lo, hi]}): the same plate with and without blackening. The study draws from its own stream, so the
    # two sides of a pair keep every other draw; absent key: behaviour and draws unchanged.
    ms = MODEL.get("marker_study")
    mrng, mmode = rng, None
    if ms is not None:
        mrng = np.random.default_rng([int(a.seed_int or 0), 6151])
        marker_p = 0.0
        if ms.get("on"):
            names = sorted(ms["modes"])
            w = np.array([ms["modes"][n] for n in names], float)
            mmode = names[int(mrng.choice(len(names), p=w / w.sum()))]
            marker_p = float(mrng.uniform(*ms.get("strength", [0.85, 1.0])))
    marker = np.zeros((ny, nx), np.float32)
    if marker_p > 0:
        # Marker fills grooves; most of the top surface wiped clean, leaving faint streaks and patches.
        streak = np.clip(fbm((ny, nx), mrng, [ny / 30, ny / 6], [0.6, 0.6]) + 0.2, 0, 1)
        # Ink is applied with a felt tip over the letters and wiped: it fills each groove completely and stays
        # in a ragged band 0.05-0.25 mm beyond its edge (wiping does not reach into the burr and dent).
        # Study modes: full (clean wipe, few dropouts), partial (many dropouts), overfilled (wide band, grey haze).
        over = mrng.uniform(*{"full": (0.0, 0.06), "partial": (0.0, 0.08), "overfilled": (0.15, 0.35)}.get(
            mmode, (0.0, 0.12))) * ppm
        gdist = ndimage.distance_transform_edt(imp < 0.004)
        rag = fbm((ny, nx), mrng, [ny / 300, ny / 80], [0.5, 0.3]) * over * 0.6
        fill = np.clip((over + rag - gdist) / max(1.0, 0.3 * over), 0, 1)
        # Ink left in the groove is patchy: dropouts where the wipe dragged it out or it did not reach.
        drop = np.clip(fbm((ny, nx), mrng, [ppm * 0.6, ppm * 0.2], [1.0, 0.5]) * 1.5 + mrng.uniform(
            *{"full": (3.5, 4.5), "partial": (-0.2, 0.8), "overfilled": (2.5, 4.0)}.get(mmode, (0.3, 1.5))), 0, 1)
        marker = np.clip(fill * marker_p * drop * (0.85 + 0.15 * streak), 0, 1)
        marker = np.maximum(marker, np.clip(streak - 0.75, 0, 1) * mrng.uniform(0, 0.4))
        if mmode == "overfilled":
            # Grey haze: a thin film of ink smeared by the wipe around the letters (1-3 mm) and in streaks.
            reach = mrng.uniform(1.0, 3.0) * ppm
            film = np.clip(1 - gdist / reach, 0, 1) ** 1.5 * mrng.uniform(0.12, 0.3)
            film = film * np.clip(0.6 + 0.8 * streak, 0, 1.2)
            marker = np.maximum(marker, np.clip(film + np.clip(streak - 0.55, 0, 1) * mrng.uniform(0.1, 0.35), 0, 1))
    commercial = (commercial or print_nums) and not lay
    if commercial:
        # Laser marking: thin dark rules between rows and columns, printed numbers.
        lm = Image.new("L", (nx, ny), 0)
        dr = ImageDraw.Draw(lm)
        u_lw = rng.uniform(0.12, 0.3)
        # template_print {num_size, num_gap, num_dot_p, rule_w}: printed numbers and rules of real templates
        # (reader error analysis: real grid strips hold the number against the word, "2. YOUR", "7.TITANIUM", and
        # dark rules; rendered numbers were small, pale and far from the word). rule_w [lo, hi] mm maps the same
        # single draw; the number draws come from their own stream. Absent: unchanged.
        tp = MODEL.get("template_print")
        if tp and tp.get("rule_w"):
            u_lw = float(np.interp(u_lw, [0.12, 0.3], tp["rule_w"]))
        lw = max(1, int(round(u_lw * ppm)))
        rows_y = sorted({round(c[2], 3) for c in chars})
        step = rows_y[1] - rows_y[0] if len(rows_y) > 1 else 2 * H
        cells = cells_flag
        rules = not cells or crng.random() < 0.4       # box templates usually have no full-width rules
        for k in range(len(rows_y) + 1 if rules else 0):
            yl = oy + (rows_y[0] if rows_y else 0) - (step - H) / 2 + k * step
            dr.line([(2 * ppm, yl * ppm), ((Wmm - 2) * ppm, yl * ppm)], fill=230, width=lw)
        n_rows = len(rows_y)
        col_x = sorted({min(c[1] for c in chars if c[3] // max(1, n_rows) == col)
                        for col in range(math.ceil(len(toks) / max(1, n_rows)))})
        for xc in (col_x[1:] if rules else []):
            xl = ox + xc - H * 0.6
            dr.line([(xl * ppm, (oy - (step - H) / 2) * ppm), (xl * ppm, (oy + n_rows * step - (step - H) / 2) * ppm)],
                    fill=230, width=lw)
        if cells:
            # Templates with boxes (as on several commercial plates): a regular frame per word or per letter cell at
            # the template's fixed pitch, laser-marked like the rules; letters are stamped into the cells by hand
            # (their own jitter), so the reader's word cut keeps the frame edges and the letters sit off-centre.
            rad = crng.choice([0.0, 0.15, 0.35]) * H
            pady = crng.uniform(0.25, 0.5) * H
            per_letter = crng.random() < 0.35
            words_x = {}
            for (ch, x, y, wi, kind) in chars:
                if kind == "word":
                    words_x.setdefault(wi, []).append((x, y))
            for wi, xs in words_x.items():
                y = xs[0][1]
                starts = [x - (CELL_PITCH - glyph_advance(font, ch_, H)) / 2
                          for (x, _), ch_ in zip(xs, [c[0] for c in chars if c[3] == wi and c[4] == "word"])]
                n_cells = max(len(starts), max(len(t) for t in toks) if variant == "short4" else 0)
                starts = starts + [starts[-1] + CELL_PITCH * (j + 1) for j in range(n_cells - len(starts))]
                cells_x = [(s0, s0 + CELL_PITCH) for s0 in starts] if per_letter else [(starts[0], starts[-1] + CELL_PITCH)]
                cj = MODEL.get("cell_jitter", 0.0)
                jrng = np.random.default_rng([int(a.seed_int or 0) + 7741, wi]) if cj else None
                for (c0, c1) in cells_x:
                    # cell_jitter: sd of each frame edge in cap heights (laser frames placed by hand on cheap
                    # templates; identical boxes look artificial). Own stream per word, only when set.
                    e = jrng.normal(0, cj * H, 4) if cj else np.zeros(4)
                    dr.rounded_rectangle([(ox + c0 + e[0]) * ppm, (oy + y - pady + e[1]) * ppm, (ox + c1 + e[2]) * ppm,
                                          (oy + y + H + pady + e[3]) * ppm], radius=rad * ppm, outline=230, width=lw)
        if tp:
            prng = np.random.default_rng(int(a.seed_int or 0) + 5113)     # own stream: twins stay matched
            ns = float(prng.uniform(*tp.get("num_size", [0.75, 0.75])))
            ng = tp.get("num_gap")
            dot = prng.random() < tp.get("num_dot_p", 0.0)
            pf = ImageFont.truetype(str(FONT_DIR / "BarlowCondensed/BarlowCondensed-SemiBold.ttf"), int(H * ns * ppm * 1.4))
            wx0 = {}
            for (ch, x, y, wi, kind) in chars:
                if kind == "word":
                    wx0[wi] = min(wx0.get(wi, x), x)
            for (wi, ch, px_, py_) in printed:
                txt = ch + ("." if dot else "")
                bb = pf.getbbox(txt)
                if ng and wi in wx0:
                    # Right edge of the number at num_gap cap heights before the word's first letter.
                    px_ = ox + wx0[wi] - float(prng.uniform(*ng)) * H - (bb[2] - bb[0]) / ppm
                dr.text((px_ * ppm - bb[0], (py_ + H * (1 - ns)) * ppm - pf.getbbox("1")[1]), txt, fill=240, font=pf)
        else:
            pf = ImageFont.truetype(str(FONT_DIR / "BarlowCondensed/BarlowCondensed-SemiBold.ttf"), int(H * 0.75 * ppm * 1.4))
            for (_, ch, px_, py_) in printed:
                dr.text((px_ * ppm, (py_ + H * 0.25) * ppm - pf.getbbox("1")[1]), ch, fill=240, font=pf)
        bp = MODEL.get("brand_p", 0.0)
        brng = np.random.default_rng(int(a.seed_int or 0) + 9173)     # own stream: twins stay matched
        if brng.random() < bp:
            # Maker's marking laser-printed in a margin (real commercial plates: brand, metal, model code, batch).
            letters = "ABCDEFGHIJKLMNOPRSTUVWXYZ"
            # Pronounceable invented brand (random letter strings look like gibberish) with a
            # product word, never a real brand.
            cons, vow = list("BCDFGKLMNPRSTVZ"), list("AEIOU")
            name = "".join(str(brng.choice(cons)) + str(brng.choice(vow)) for _ in range(int(brng.integers(2, 4))))
            name += str(brng.choice(["", "X", "N", "R"])) + str(brng.choice([" SEED", " STEEL", " VAULT", " PLATE",
                                                                            " KEY", " GUARD", "", " BACKUP"]))
            extra = [str(brng.choice(["TITANIUM", "STAINLESS STEEL", "SS 316L", "GRADE 5 TI", "304"])),
                     f"{''.join(brng.choice(list(letters), 2))}-{int(brng.integers(100, 999))}/{int(brng.integers(10, 30))}",
                     f"V{int(brng.integers(1, 4))}.{int(brng.integers(0, 9))}", ""]
            text = name + ("  " + extra[int(brng.integers(len(extra)))] if brng.random() < 0.7 else "")
            if MODEL.get("brand_generic"):
                # Generic markings only (invented brand names look fake): material grade, product words, standard,
                # batch or size codes, as on unbranded blanks.
                gen = ["STAINLESS STEEL", "SS 304", "SS 316L", "TITANIUM", "TITANIUM GR 2", "GRADE 5 TI", "BIP39",
                       "SEED PHRASE", "RECOVERY SEED", "BACKUP", "BIP39 SEED BACKUP", "1/8\"", "3MM", "MADE IN CHINA"]
                # brand_generic_drop: words removed from the list; brand_serial_p: share of marks with a serial number.
                gen = [w for w in gen if w not in MODEL.get("brand_generic_drop", [])]
                parts = [str(brng.choice(gen)) for _ in range(int(brng.integers(1, 3)))]
                if brng.random() < MODEL.get("brand_serial_p", 0.3):
                    parts.append(f"NO. {int(brng.integers(1, 9999)):04d}")
                text = "  ".join(dict.fromkeys(parts))
            hb = H * brng.uniform(0.6, 1.1)
            bfont = str(brng.choice(["BarlowCondensed/BarlowCondensed-SemiBold.ttf",
                                     "SairaCondensed/SairaCondensed-Medium.ttf"]))
            if MODEL.get("brand_label_mix"):
                # Varied generic labels (the same short label on many plates looks artificial): material,
                # product, range and code words combined, several fonts. Own
                # stream, so the draws of brng (size, margin, position) stay those of the twin.
                text, bfont = generic_label(np.random.default_rng(int(a.seed_int or 0) + 9181), bfont)
            bf = ImageFont.truetype(str(FONT_DIR / bfont), max(6, int(hb * ppm * 1.35)))
            top = brng.random() < 0.6
            gap_r = max(0.5 * H, (step - H) / 2)      # rule lines or cells reach this far above and below the rows
            ty_top, ty_bot = oy - gap_r - hb * 1.5, oy + th + gap_r + hb * 0.4
            fits_top, fits_bot = ty_top >= 0.8, ty_bot <= Hmm - hb * 1.7
            # Never over the text block (a header printed over the first row is impossible on a real plate):
            # take the other margin when the chosen one is too narrow, drop the mark when neither fits.
            ty = ty_top if (top and fits_top) or (fits_top and not fits_bot) else (ty_bot if fits_bot else None)
            tx = float(np.clip(ox + brng.uniform(-0.5, 0.3) * H, 1.5, Wmm * 0.5))
            if ty is not None:
                dr.text((tx * ppm, ty * ppm), text, fill=235, font=bf)
        marker = np.maximum(marker, np.asarray(lm, np.float32) / 255.0)
    maps = np.stack([fine_h, rough, marker, groove], -1).astype(np.float16)
    maps2 = np.stack([halo, np.clip(np.maximum(fp * 0.3, grime) + haze * 0.3, 0, 1), scr, dust], -1).astype(np.float16)
    np.save(out / "mesh.npy", mesh)
    np.save(out / "maps.npy", maps)
    np.save(out / "maps2.npy", maps2)
    meta = {"words": words, "tokens": toks, "variant": variant, "n_words": n_words, "font": str(font),
            "cap_height_mm": H, "plate_mm": [Wmm, Hmm], "thickness_mm": thickness, "radius_mm": radius,
            "holes": holes, "base_depth_mm": base_depth, "wall_angle_deg": math.degrees(theta),
            "marker": marker_p, **({"marker_mode": mmode} if ms is not None else {}), "commercial": commercial, "die_seed": die_seed, "mesh_ppm": mesh.shape[1] / Wmm, "map_ppm": ppm, "letters": boxes,
            "fingerprints": int(fp.max() > 0), "groove_w": groove_w, "prof_p": prof_p, "burr_amp": burr_amp,
            "burr_w": burr_w, "wear": wear, "unevenness": unev, "grime": grime_amt}
    if lay:
        meta["layout"] = lay_info
    (out / "plate.json").write_text(json.dumps(meta, indent=1))
    print("plate", out, variant, n_words, f"{Wmm:.1f}x{Hmm:.1f}mm", "H", round(H, 2), "font", font.name,
          "mesh", mesh.shape, "maps", maps.shape)


if __name__ == "__main__":
    main()
