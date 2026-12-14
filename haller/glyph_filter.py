"""
Filter of doubtful letter glyphs for the check-code strips.

Every letter glyph (EMNIST byclass, NIST SD19, real capitals of
haller.real_capitals) is read alone by the base reader (int16 weights, read by
SeedSigner's C library as two 37-class networks, see haller.space): the glyph
is set on a white strip, normalized as a word (word_ink: the normalization of
the Haller-2 engine, below), and the CTC
likelihood of each of the 26 letters (without case) gives a posterior over
the 26. The glyph is left out when the letter of its label has a posterior
below P_TRUE while another letter reaches P_OTHER (the reader reads another
letter with confidence: P written like F, Y like V), or when no letter reaches
P_LEGIBLE (illegible). Digits and punctuation are kept.

    python -m haller.glyph_filter emnist READER.npz EMNIST.npz OUT.npz [--processes N]
    python -m haller.glyph_filter nist READER.npz nist.npz OUT.npz [--processes N]
    python -m haller.glyph_filter real-capitals READER.npz REAL_CAPITALS.npz OUT.json [--processes N]

emnist, nist: a file of the same format without the letters left out, and
OUT.npz.filter.json (counts per letter); real-capitals: the list of the glyphs
left out ({"excluded": [[hand, letter, rank], ...]}), read by haller.strips
--excluded-glyphs.

The base reader used for the published check-code lots is the base reader of
Haller-2 (trained from scratch, int16), before its check-code fine-tuning.
"""
import argparse
import json
import os
import string
from multiprocessing import get_context

import numpy as np
from PIL import Image

P_TRUE = 0.1
P_OTHER = 0.6
P_LEGIBLE = 0.2
LETTERS = string.ascii_lowercase
NUM_CLASSES = 37          # blank, a-z, 0-9: the classes of SeedSigner's C library
SPACE_CLASS = 37          # 38th output of the multitask reader
EMNIST_CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_STATE = {}


# ---------------------------------------------------------------------------------------------- word normalization
# Normalization of a word line into the ink map of the reader, as the Haller-2 engine computes it (Python version of
# SeedSigner's preprocess with the rule of the Haller-2 engine for ruled lines: horizontal runs longer than
# RULE_TEXT_HEIGHTS text heights, the text height taken as the crop height over RULE_CROP_HEIGHTS; resize of a
# grayscale image as Pillow up to 12.2 computes it). It differs from the preprocessing of the SeedSigner commit used
# by haller.synth, which removes runs longer than a quarter of the line width, and thereby the long strokes of a
# letter set alone on a strip.

INPUT_HEIGHT = 32
MAX_INPUT_WIDTH = 256
WORKING_HEIGHT = 64
RULE_TEXT_HEIGHTS = 3.0
RULE_CROP_HEIGHTS = 1.6
_PRECISION_BITS = 32 - 8 - 2


def _coefficients(in_size, out_size, bilinear):
    """Integer weights and bounds of Pillow 12.2 (precompute_coeffs, normalize_coeffs_8bpc), box (0, in_size)."""
    scale = filterscale = float(np.float32(in_size)) / out_size
    filterscale = max(filterscale, 1.0)
    support = (1.0 if bilinear else 0.5) * filterscale
    ksize = int(np.ceil(support)) * 2 + 1
    kk = np.zeros((out_size, ksize))
    bounds = np.zeros((out_size, 2), int)
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        xmin = max(0, int(center - support + 0.5))
        xmax = min(in_size, int(center + support + 0.5)) - xmin
        x = (np.arange(xmax) + xmin - center + 0.5) * (1.0 / filterscale)
        w = np.where(np.abs(x) < 1.0, 1.0 - np.abs(x), 0.0) if bilinear else ((x > -0.5) & (x <= 0.5)).astype(float)
        ww = 0.0
        for v in w:                      # sum in index order, as the C loop
            ww += v
        if ww != 0.0:
            w = w / ww
        kk[xx, :xmax] = w
        bounds[xx] = xmin, xmax
    k = kk * (1 << _PRECISION_BITS)
    ik = np.where(kk < 0, np.trunc(-0.5 + k), np.trunc(0.5 + k)).astype(np.int64)
    return ik, bounds


def _pass(a, ik, bounds):
    """One resampling pass along the last axis of a (rows, width) uint8 array."""
    out = np.empty((a.shape[0], len(bounds)), np.uint8)
    for xx, (xmin, xmax) in enumerate(bounds):
        s = (1 << (_PRECISION_BITS - 1)) + a[:, xmin:xmin + xmax].astype(np.int64) @ ik[xx, :xmax]
        out[:, xx] = np.clip(s >> _PRECISION_BITS, 0, 255)
    return out


def resize_l(image: Image.Image, size, bilinear=True) -> Image.Image:
    """Grayscale resize with the bilinear (or box) filter as Pillow 12.2 computes it: horizontal pass first, over
    the rows the vertical pass reads, then the vertical pass (Pillow 13 may take the passes in the other order)."""
    a = np.asarray(image, np.uint8)
    h, w = a.shape
    ow, oh = size
    if (ow, oh) == (w, h):
        return image.copy()
    ikh, bh = _coefficients(w, ow, bilinear)
    ikv, bv = _coefficients(h, oh, bilinear)
    if ow != w:
        first, last = bv[0, 0], bv[-1, 0] + bv[-1, 1]
        bv = bv.copy()
        bv[:, 0] -= first
        a = _pass(a[first:last], ikh, bh)
        if oh == h:
            return Image.fromarray(a)
    return Image.fromarray(np.ascontiguousarray(_pass(np.ascontiguousarray(a.T), ikv, bv).T))


def _box_mean(a, radius):
    k = 2 * radius + 1
    p = np.pad(a, radius + 1, mode="edge").astype(np.float64)
    s = p.cumsum(0).cumsum(1)
    total = s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]
    return (total / (k * k))[:a.shape[0], :a.shape[1]].astype(np.float32)


def _remove_long_runs(mask, min_length):
    starts = mask.copy()
    starts[:, 1:] &= ~mask[:, :-1]
    run_ids = np.cumsum(starts.ravel()).reshape(mask.shape) * mask
    lengths = np.bincount(run_ids.ravel())
    lengths[0] = 0
    return mask & ~(lengths >= min_length)[run_ids]


def _text_rows(mask):
    profile = mask.sum(1)
    if profile.max() == 0:
        return None
    active = np.append(profile > max(2, 0.08 * profile.max()), False)
    blocks, start = [], None
    for y, on in enumerate(active):
        if on and start is None:
            start = y
        elif not on and start is not None:
            if blocks and start - blocks[-1][1] <= 2:
                blocks[-1][1] = y
            else:
                blocks.append([start, y])
            start = None
    if not blocks:
        return None
    y0, y1 = max(blocks, key=lambda b: profile[b[0]:b[1]].sum())
    while y0 > 0 and profile[y0 - 1] > 0:
        y0 -= 1
    while y1 < len(profile) and profile[y1] > 0:
        y1 += 1
    return y0, y1


def _word_columns(mask, height):
    per_column = mask.sum(0)
    columns = np.nonzero(per_column)[0]
    if columns.size == 0:
        return None
    groups = np.split(columns, np.nonzero(np.diff(columns) > height)[0] + 1)
    total = per_column.sum()
    kept = [g for g in groups if per_column[g].sum() >= 0.03 * total]
    return np.concatenate(kept) if kept else None


def word_ink(line: Image.Image):
    """Ink map (uint8, INPUT_HEIGHT x width) of the word written on a grayscale line, or None."""
    line = line.convert("L")
    if line.height > WORKING_HEIGHT:
        line = line.reduce(-(-line.height // WORKING_HEIGHT))
    a = np.asarray(line, np.float32)
    background = _box_mean(a, max(4, line.height // 4))
    ink = np.clip((background - a) / np.maximum(0.5 * background, 1), 0, 1)
    strongest = np.percentile(ink, 99.5)
    if strongest < 0.08:
        return None
    threshold = max(0.06, 0.35 * strongest)
    mask = ink > threshold
    faint = ink > 0.5 * threshold
    long_runs = faint & ~_remove_long_runs(faint, max(24, int(RULE_TEXT_HEIGHTS * line.height / RULE_CROP_HEIGHTS)))
    long_runs[1:] |= long_runs[:-1]
    long_runs[:-1] |= long_runs[1:]
    mask &= ~long_runs
    rows = _text_rows(mask)
    if rows is None:
        return None
    y0, y1 = rows
    height = y1 - y0
    columns = _word_columns(mask[y0:y1], height)
    if columns is None:
        return None
    margin_y, margin_x = int(0.15 * height), int(0.2 * height)
    y0, y1 = max(0, y0 - margin_y), min(a.shape[0], y1 + margin_y + 1)
    x0, x1 = max(0, columns[0] - margin_x), min(a.shape[1], columns[-1] + margin_x + 1)
    word = (ink * mask)[y0:y1, x0:x1]
    width = min(max(int(round(word.shape[1] * INPUT_HEIGHT / word.shape[0])), 8), MAX_INPUT_WIDTH)
    return np.asarray(resize_l(Image.fromarray((word * 255).astype(np.uint8)), (width, INPUT_HEIGHT)))


def log_softmax(z: np.ndarray) -> np.ndarray:
    """(classes, frames) float32 log-softmax over the classes, in the order of operations of SeedSigner's C
    library (maximum, sum of the exponentials in class order, logarithm)."""
    z = np.asarray(z, np.float32)
    m = z.max(0)
    s = np.zeros(z.shape[1], np.float32)
    for k in range(z.shape[0]):
        s += np.exp(z[k] - m)
    return z - (m + np.log(s))


def log_probs(ink: np.ndarray) -> np.ndarray:
    """(37, frames) log-probabilities of the base reader, the space merged into the blank."""
    a, b = _STATE["model"]
    lp = log_softmax(np.concatenate([a.logits(ink), b.logits(ink)[:1]], 0))
    out = np.array(lp[:NUM_CLASSES])
    out[0] = np.logaddexp(lp[0], lp[SPACE_CLASS])
    return out


def text_log_likelihood(lp: np.ndarray, text: str) -> float:
    """log P(text | frames) by the CTC forward algorithm (blank = class 0, letters 1-26)."""
    lp = lp.T
    labels = [1 + LETTERS.index(c) for c in text]
    ext = np.zeros(2 * len(labels) + 1, int)
    ext[1::2] = labels
    n = len(ext)
    skip = np.zeros(n, bool)
    skip[3::2] = [labels[i] != labels[i - 1] for i in range(1, len(labels))]
    a = np.full(n, -np.inf)
    a[0], a[1] = lp[0, 0], lp[0, ext[1]]
    for t in range(1, lp.shape[0]):
        previous = a
        a = previous.copy()
        a[1:] = np.logaddexp(a[1:], previous[:-1])
        a[2:] = np.where(skip[2:], np.logaddexp(a[2:], previous[:-2]), a[2:])
        a = a + lp[t][ext]
    return float(np.logaddexp(a[-1], a[-2]))


def posteriors(ink01: np.ndarray):
    """Posteriors of the 26 letters for a glyph (array 0-1, 1 = ink), or None (nothing legible)."""
    h, w = ink01.shape
    s = 64 / max(h, 1)
    g = Image.fromarray((255 - np.clip(ink01, 0, 1) * 255).astype(np.uint8)).resize((max(2, int(w * s)), 64),
                                                                                     Image.BILINEAR)
    canvas = Image.new("L", (g.width + 64, 112), 255)
    canvas.paste(g, (32, 24))
    ink = word_ink(canvas)
    if ink is None:
        return None
    lp = log_probs(ink)
    ll = np.array([text_log_likelihood(lp, c) for c in LETTERS])
    p = np.exp(ll - ll.max())
    return p / p.sum()


def doubtful(ink01: np.ndarray, letter: str) -> bool:
    p = posteriors(ink01)
    if p is None:
        return True
    k = LETTERS.index(letter.lower())
    return bool((p[k] < P_TRUE and np.max(np.delete(p, k)) >= P_OTHER) or p.max() < P_LEGIBLE)


def _start(reader):
    """The 38-class reader as two 37-class networks of the C library (rows 0-36, and the space row in place of
    the blank row; see haller.space): their logits are the 38 logits of the reader."""
    from .native import word_model
    with np.load(reader) as d:
        q = {k: d[k] for k in d.files}
    rows = {"a": np.arange(NUM_CLASSES), "b": np.concatenate([[SPACE_CLASS], np.arange(1, NUM_CLASSES)])}
    nets = []
    for r in rows.values():
        w = dict(q)
        for k in ("out.weight", "out.scale", "out.bias"):
            w[k] = np.ascontiguousarray(np.asarray(q[k])[r])
        nets.append(word_model(w))
    _STATE["model"] = tuple(nets)


def _emnist(args):
    path, indices = args
    z = np.load(path)
    x, y = z["x"], z["y"]
    return [(int(i), doubtful(x[i].astype(np.float32) / 255.0, EMNIST_CLASSES[y[i]])) for i in indices]


def _nist(args):
    path, indices = args
    z = np.load(path)
    g, gw, gh, c = z["glyphs"], z["widths"], z["heights"], z["chars"]
    return [(int(i), doubtful(g[i][:gh[i], :gw[i]].astype(np.float32) / 255.0, str(c[i]))) for i in indices]


def _hands(args):
    b, keys = _STATE["bank"], args
    out = []
    for k in keys:
        for c, glyphs in b.hands[k].items():
            out += [(k, c, i, doubtful(a, c)) for i, a in enumerate(glyphs)]
    return out


def run(function, tasks, reader, processes):
    with get_context("fork").Pool(processes, initializer=_start, initargs=(reader,)) as pool:
        return [r for part in pool.map(function, tasks) for r in part]


def main():
    ap = argparse.ArgumentParser(description="filter of doubtful letter glyphs")
    ap.add_argument("source", choices=("emnist", "nist", "real-capitals"))
    ap.add_argument("reader", help="int16 weights of the base reader")
    ap.add_argument("input")
    ap.add_argument("out")
    ap.add_argument("--processes", type=int, default=8)
    a = ap.parse_args()
    if a.source == "real-capitals":
        from .real_capitals import Bank
        _STATE["bank"] = Bank(a.input)          # built before the processes are forked
        keys = _STATE["bank"].keys
        res = run(_hands, [keys[i::a.processes] for i in range(a.processes)], a.reader, a.processes)
        excluded = [[k, c, i] for k, c, i, e in res if e]
        json.dump(dict(glyphs=len(res), excluded=excluded), open(a.out, "w"))
        print(f"real capitals: {len(excluded)} glyphs left out of {len(res)}")
        return
    z = np.load(a.input)
    if a.source == "emnist":
        labels = np.array([EMNIST_CLASSES[k] for k in z["y"]])
        function = _emnist
    else:
        labels = np.array([str(c) for c in z["chars"]])
        function = _nist
    letters = np.array([c.isalpha() for c in labels])
    idx = np.nonzero(letters)[0]
    res = run(function, [(a.input, m) for m in np.array_split(idx, a.processes * 8)], a.reader, a.processes)
    left_out = np.zeros(len(letters), bool)
    for i, e in res:
        left_out[i] = e
    n = len(letters)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **{k: (z[k][~left_out] if z[k].ndim and len(z[k]) == n else z[k]) for k in z.files})
    counts = {}
    for i in idx:
        t = counts.setdefault(str(labels[i]), [0, 0])
        t[0] += 1
        t[1] += int(left_out[i])
    json.dump(dict(source=a.source, letters=int(len(idx)), left_out=int(left_out.sum()), by_letter=counts,
                   p_true=P_TRUE, p_other=P_OTHER, p_legible=P_LEGIBLE), open(a.out + ".filter.json", "w"))
    print(f"{a.source}: {int(left_out.sum())} letter glyphs left out of {len(idx)}")


if __name__ == "__main__":
    main()
