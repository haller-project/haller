"""
Real-capitals hand of the check-code strips (haller.strips --hand real-capitals).

Capital letters isolated from photos of real handwriting (words written all
in capitals, at least two letters), one file per hand: the letters of a strip
come from one main hand (at least 8 distinct capitals when possible); the
letters it lacks are borrowed from other hands. All letters are brought to the
same height, to the stroke width of the main hand (at most 4 dilations or
erosions of one pixel) and to the same black (95th percentile of the ink = 1:
no letter is paler than 70 % of the darkest one). Gap between letters of the
hand: 0-0.22 height between the inks; written space: 0.5-1.2 height.
Characters other than A-Z are left out: the hand only writes check-code lines
and their capital neighbors. Rare letters (fewer than 60 glyphs over all
hands: Q, J, K, V, X, Z) are completed by up to 300 NIST SD19 capitals.

Input: real-capitals.npz, the isolated letters of the hands, made by

    python -m haller.real_capitals build recipes/haller-2-reader/real-words/real-capitals.jsonl.gz SOURCES/ OUT.npz
        [--mirror M] [--offline] [--workers K]

from the published list of the words (one line per word: its crop in its source, as in the real-word manifests of
haller.realwords, its text in capitals and its hand): every word is cut out again (haller.realwords) and split into
letters by isolate_word, which keeps for each letter its opacity (distance of the grey to the local paper,
float16) and its mask. Letters are kept in the order of the list: the draws of the strips and the ranks of the
excluded glyphs depend on it.
"""

import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage

MIN_HEIGHT = 26
NIST_MIN = 60
NIST_COMPLEMENT = 300
NIST_SEED = 5454


def _glyph(L):
    a = np.asarray(L["alpha"], np.float32)
    m = ndimage.binary_dilation(L["mask"], np.ones((3, 3), bool))
    a = a * m
    if not m.any() or a.max() <= 0:
        return None
    a = np.clip(a / max(1.0, np.percentile(a[a > 0], 90)), 0, 1)
    ys, xs = np.nonzero(a > 0.2)
    if len(ys) < 10 or ys.max() - ys.min() < MIN_HEIGHT:
        return None
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


class Bank:
    """Isolated capitals {hand: {letter: [opacity 0-1]}}, the NIST complement of the rare letters.

    directory: real-capitals.npz (or the directory that holds it).
    excluded: JSON file {"excluded": [[hand, letter, rank], ...]} of glyphs left out (haller.glyph_filter)."""

    def __init__(self, directory, nist_path=None, excluded=None):
        self.hands = {}
        for key, words in read_letters(directory).items():
            g = {}
            for word in words:
                if not (len(word) >= 2 and all(L["c"].isupper() for L in word)):
                    continue
                for L in word:
                    if not ("A" <= L["c"] <= "Z"):
                        continue
                    a = _glyph(L)
                    if a is not None:
                        g.setdefault(L["c"], []).append(a)
            if g:
                self.hands[key] = g
        if excluded:
            removed = {}
            for k, c, i in json.load(open(excluded))["excluded"]:
                removed.setdefault((k, c), set()).add(i)
            for (k, c), ranks in removed.items():
                if k in self.hands and c in self.hands[k]:
                    self.hands[k][c] = [g for i, g in enumerate(self.hands[k][c]) if i not in ranks]
                    if not self.hands[k][c]:
                        del self.hands[k][c]
            self.hands = {k: v for k, v in self.hands.items() if v}
        self.keys = sorted(self.hands)
        self.complement = self._nist_complement(nist_path)
        self.weights = np.array([sum(len(v) for v in self.hands[k].values()) for k in self.keys], float)
        self.by_letter = {}
        for k in self.keys:
            for c in self.hands[k]:
                self.by_letter.setdefault(c, []).append(k)

    def _nist_complement(self, path):
        """{letter: [opacity]} of NIST capitals for the letters A-Z with fewer than NIST_MIN glyphs."""
        count = {}
        for k in self.keys:
            for c, v in self.hands[k].items():
                count[c] = count.get(c, 0) + len(v)
        rare = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if count.get(c, 0) < NIST_MIN]
        if not rare or not path:
            return {}
        z = np.load(path)
        z = {k: z[k] for k in ("glyphs", "widths", "heights", "chars")}
        rng = np.random.default_rng(NIST_SEED)
        out = {}
        for c in rare:
            idx = np.nonzero(z["chars"] == c)[0]
            for k in rng.choice(idx, size=min(NIST_COMPLEMENT, len(idx)), replace=False):
                a = z["glyphs"][k][:z["heights"][k], :z["widths"][k]].astype(np.float32) / 255.0
                a = np.clip(a / max(0.3, np.percentile(a[a > 0.1], 90) if (a > 0.1).any() else 1), 0, 1)
                ys, xs = np.nonzero(a > 0.2)
                if len(ys) >= 10:
                    out.setdefault(c, []).append(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
        return out

    def main_hand(self, rng):
        ok = [i for i, k in enumerate(self.keys) if len(self.hands[k]) >= 8]
        idx = ok or list(range(len(self.keys)))
        p = self.weights[idx] / self.weights[idx].sum()
        return self.keys[idx[int(rng.choice(len(idx), p=p))]]

    def glyph(self, c, main, rng):
        if c in self.hands[main]:
            lst = self.hands[main][c]
        else:
            others = self.by_letter.get(c, [])
            n_nist = len(self.complement.get(c, []))
            if not others and not n_nist:
                return None
            if n_nist and rng.random() < n_nist / (n_nist + sum(len(self.hands[k][c]) for k in others)):
                lst = self.complement[c]
            else:
                lst = self.hands[others[int(rng.integers(len(others)))]][c]
        return lst[int(rng.integers(len(lst)))]


def stroke_width(g):
    b = g > 0.4
    if b.sum() < 5:
        return 0.0
    d = ndimage.distance_transform_edt(b)
    axis = (d >= ndimage.maximum_filter(d, 3)) & b
    return float(2 * d[axis].mean()) if axis.any() else 0.0


def at_height(a, h, rng, width):
    f = h / a.shape[0]
    w = max(2, int(round(a.shape[1] * f * rng.uniform(0.92, 1.08))))
    g = np.clip(np.asarray(Image.fromarray(a, mode="F").resize((w, max(2, int(round(h)))), Image.BILINEAR),
                           np.float32), 0, 1)
    if width > 0:
        cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
        for _ in range(4):
            sw = stroke_width(g)
            if sw < width * 0.8:
                g = ndimage.grey_dilation(g, footprint=cross)
            elif sw > width * 1.3 and sw > 2.5:
                g = ndimage.grey_erosion(g, footprint=cross)
            else:
                break
    v = g[g > 0.15]
    if len(v):
        g = np.clip(g / max(0.3, np.percentile(v, 95)), 0, 1)
    g = ndimage.rotate(np.pad(g, 4), rng.normal(0, 2.5), reshape=False, order=1)
    return np.clip(g, 0, 1)


class RealCapitalsHand:
    """Hand drawn once (main hand, gaps, ink); writes a text in capitals."""
    slant = 0.0
    jitter = 0.0

    def __init__(self, bank, size, rng):
        self.b = bank
        self.main = bank.main_hand(rng)
        self.size = size
        self.gap = rng.uniform(0.0, 0.22)
        self.space = rng.uniform(0.5, 1.2)
        self.ink = rng.uniform(0.75, 1.0)
        ex = [g for v in bank.hands[self.main].values() for g in v[:2]]
        h0 = np.median([g.shape[0] for g in ex])
        self.width = float(np.median([stroke_width(g) for g in ex[:8]])) * size / h0
        self.stroke_width = int(round(self.width))
        self.spacing = self.gap

    def render(self, text, rng):
        h = float(self.size)
        pieces, x = [], 0.0
        for c in text.upper():
            if c == " ":
                x += self.space * h
                continue
            if not ("A" <= c <= "Z"):
                continue
            g = self.b.glyph(c, self.main, rng)
            if g is None:
                raise ValueError(f"letter {c} missing from the bank")
            g = at_height(g, h * rng.uniform(0.95, 1.05), rng, self.width)
            pieces.append((g, x, rng.normal(0, 0.03) * h))
            x += g.shape[1] - 8 + self.gap * h * rng.uniform(0.7, 1.3)     # 8: padding of at_height
        if not pieces:
            raise ValueError("empty text")
        H = int(h * 1.6) + 16
        W = int(x + h) + 16
        canvas = np.zeros((H, W), np.float32)
        for g, x0, dy in pieces:
            xi = int(round(x0)) + 8
            yi = max(0, min(H - g.shape[0], int(round(H - 8 - g.shape[0] - h * 0.2 + dy))))
            z = canvas[yi:yi + g.shape[0], xi:xi + g.shape[1]]
            canvas[yi:yi + g.shape[0], xi:xi + g.shape[1]] = np.maximum(z, g[:z.shape[0], :z.shape[1]])
        return Image.fromarray(np.clip((1 - canvas * self.ink) * 255, 0, 255).astype(np.uint8))


# ------------------------------------------------------------------ isolation of the letters of a word

CRUMB = 0.04    # columns groups with less than this share of the ink of the line are dropped
SMALL = 0.15    # a group with less ink than this share of the median group joins its nearest neighbor


def ink_map(a: np.ndarray):
    """(ink 0-1, mask of the strokes, local paper) of a grey crop, as the word normalization computes them at full
    resolution; horizontal strokes longer than 0.6 times the width of the crop (ruling, underline) are left out of
    the mask, the bars of T and E are kept."""
    from .wordstrip import box_mean, remove_long_runs
    h, w = a.shape
    paper = box_mean(a, max(4, h // 4))
    ink = np.clip((paper - a) / np.maximum(0.5 * paper, 1), 0, 1)
    strongest = np.percentile(ink, 99.5)
    if strongest < 0.08:
        return None, None, None
    threshold = max(0.06, 0.35 * strongest)
    mask = ink > threshold
    faint = ink > 0.5 * threshold
    long_runs = faint & ~remove_long_runs(faint, max(24, int(0.6 * w)))
    long_runs[1:] |= long_runs[:-1]
    long_runs[:-1] |= long_runs[1:]
    mask &= ~long_runs
    return ink, mask, paper


def dilate(m: np.ndarray, r: int) -> np.ndarray:
    """Binary dilation by a (2r+1) x (2r+1) square."""
    out = m.copy()
    h, w = m.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            ys, yd = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
            xs, xd = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
            out[yd, xd] |= m[ys, xs]
    return out


def isolate_word(crop: Image.Image, text: str):
    """Letters of a word written with detached letters: [dict(c, alpha float16, mask)] or None. The inked columns
    of the main text line form groups (crumbs dropped, small pieces joined to their nearest neighbor); the word is
    kept when there are as many groups as letters. alpha: paper minus grey in the mask of the letter dilated by
    2 px (pale and thin strokes kept whole)."""
    from .wordstrip import remove_long_runs, text_rows
    a = np.asarray(crop.convert("L"), np.float32)
    ink, mask, paper = ink_map(a)
    if ink is None:
        return None
    rows = text_rows(mask)
    if rows is None:
        return None
    y0, y1 = rows
    H = y1 - y0
    if H < 8:
        return None
    # vertical box edges: columns inked without a break over more than 1.4 H around the line
    ya, yb = max(0, y0 - int(0.5 * H)), min(a.shape[0], y1 + int(0.5 * H))
    if yb - ya > 1.4 * H:
        mask[ya:yb] = remove_long_runs(np.ascontiguousarray(mask[ya:yb].T), int(1.4 * H)).T
    m = mask[y0:y1]
    col = m.sum(0)
    xs = np.nonzero(col)[0]
    if len(xs) == 0:
        return None
    groups = [list(g) for g in np.split(xs, np.nonzero(np.diff(xs) > 1)[0] + 1)]
    total = col.sum()
    groups = [g for g in groups if col[g].sum() >= CRUMB * total]
    changed = True
    while changed and len(groups) > 1:
        changed = False
        inks = [col[g].sum() for g in groups]
        med = float(np.median(inks))
        for i, g in enumerate(groups):
            if inks[i] < SMALL * med:
                dl = g[0] - groups[i - 1][-1] if i > 0 else 1e9
                dr = groups[i + 1][0] - g[-1] if i + 1 < len(groups) else 1e9
                j = i - 1 if dl <= dr else i + 1
                if min(dl, dr) <= 0.25 * H:
                    lo, hi = sorted((i, j))
                    groups[lo:hi + 1] = [groups[lo] + groups[hi]]
                    changed = True
                    break
    if len(groups) != len(text):
        return None
    letters = []
    for g, c in zip(groups, text):
        c0, c1 = g[0], g[-1] + 1
        r = np.nonzero(m[:, c0:c1].sum(1))[0]
        r0, r1 = max(0, y0 + r[0] - 2), min(a.shape[0], y0 + r[-1] + 1 + 2)
        g0, g1 = max(0, c0 - 2), min(a.shape[1], c1 + 2)
        own = np.zeros((r1 - r0, g1 - g0), bool)
        own[:, c0 - g0:c1 - g0] = mask[r0:r1, c0:c1]
        alpha = np.where(dilate(own, 2), np.maximum(paper[r0:r1, g0:g1] - a[r0:r1, g0:g1], 0), 0)
        letters.append(dict(c=c, alpha=alpha.astype(np.float32).astype(np.float16), mask=own))
    return letters


# ------------------------------------------------------------------ file of the isolated letters

def write_letters(path: str, hands: dict):
    """hands: {hand: [[letter dict, ...] per word]} -> npz: per letter hand, word (rank in the hand), char, shape
    and offset into the flat arrays alpha (float16) and mask (bool)."""
    hand, word, char, hh, ww, off, alphas, masks = [], [], [], [], [], [], [], []
    n = 0
    for k in sorted(hands):
        for j, letters in enumerate(hands[k]):
            for L in letters:
                hand.append(k); word.append(j); char.append(L["c"])
                hh.append(L["alpha"].shape[0]); ww.append(L["alpha"].shape[1]); off.append(n)
                n += L["alpha"].size
                alphas.append(np.asarray(L["alpha"], np.float16).ravel()); masks.append(L["mask"].ravel())
    np.savez_compressed(path, hand=np.array(hand), word=np.array(word, np.int32), char=np.array(char),
                        height=np.array(hh, np.int32), width=np.array(ww, np.int32), offset=np.array(off, np.int64),
                        alpha=np.concatenate(alphas) if alphas else np.zeros(0, np.float16),
                        mask=np.concatenate(masks) if masks else np.zeros(0, bool))


def read_letters(path: str) -> dict:
    """{hand: [[dict(c, alpha, mask) per letter] per word]} of a file of write_letters (or of the
    real-capitals.npz of a directory)."""
    if os.path.isdir(path):
        path = os.path.join(path, "real-capitals.npz")
    z = np.load(path)
    alpha, mask = z["alpha"], z["mask"]
    out = {}
    for k, j, c, h, w, o in zip(z["hand"], z["word"], z["char"], z["height"], z["width"], z["offset"]):
        words = out.setdefault(str(k), [])
        while len(words) <= j:
            words.append([])
        words[j].append(dict(c=str(c), alpha=alpha[o:o + h * w].reshape(h, w), mask=mask[o:o + h * w].reshape(h, w)))
    return out


# ------------------------------------------------------------------ build

def _isolate(item):
    from . import realwords as RW
    k, line = item
    try:
        image = RW._WORKER["files"][line.get("source", "openverse")].open(line.get("archive"), line["file"])
        crop = RW.make_crop(image, line["crop"])
    except Exception as e:  # noqa: BLE001
        return k, None, f"{line['file']}: {e!r}"
    letters = isolate_word(crop, line["text"])
    return k, letters, None if letters else f"{line['file']}: {line['text']} not isolated"


def build(manifest: str, directory: str, out: str, mirror=None, offline=False, workers=1):
    """Letters of the words of the manifest (real-capitals.jsonl.gz), from the sources fetched into directory."""
    from multiprocessing import Pool
    from . import realwords as RW
    lines = list(RW.read_jsonl(manifest))
    sources = RW.load_sources()
    needed = {}
    for l in lines:
        needed.setdefault(l.get("source", "openverse"), set()).add(l.get("archive") or l["file"])
    specs = {s: sources[s] for s in needed}
    for s, names in needed.items():
        RW.fetch_source(s, directory, mirror, offline, names=names)
    items = list(enumerate(lines))
    if workers > 1:
        with Pool(workers, RW._init, (directory, specs)) as p:
            results = list(p.imap(_isolate, items, chunksize=16))
    else:
        RW._init(directory, specs)
        results = [_isolate(it) for it in items]
    hands, failed = {}, []
    for (k, letters, err), line in zip(results, lines):
        if letters is None:
            failed.append(err)
            letters = []
        hands.setdefault(line["hand"], []).append(letters)
    write_letters(out, hands)
    print(f"{len(lines) - len(failed)} words of {len(lines)} isolated, "
          f"{sum(len(w) for v in hands.values() for w in v)} letters", flush=True)
    for e in failed[:20]:
        print("  ", e)
    return len(failed)


def main():
    import argparse
    import sys
    from .sources import add_mirror_argument
    p = argparse.ArgumentParser(description="isolated real capitals of the real-capitals hand")
    sp = p.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("manifest")
    b.add_argument("directory")
    b.add_argument("out")
    b.add_argument("--workers", type=int, default=1)
    add_mirror_argument(b)
    a = p.parse_args()
    sys.exit(1 if build(a.manifest, a.directory, a.out, a.mirror, a.offline, a.workers) else 0)


if __name__ == "__main__":
    main()
