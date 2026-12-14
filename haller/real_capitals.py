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

Input: a directory of hand files NAME.pkl.gz (pickle of a dict: "isoles" =
words, each with "letters" = letters, each with "c" (character), "alpha"
(opacity 0-1 of the cut-out) and "mask" (mask of the letter in it)). These
photos are not distributed with this repository, so this hand cannot be
regenerated from public data.
"""
import glob
import gzip
import json
import os
import pickle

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

    excluded: JSON file {"excluded": [[hand, letter, rank], ...]} of glyphs left out (haller.glyph_filter)."""

    def __init__(self, directory, nist_path=None, excluded=None):
        self.hands = {}
        for f in sorted(glob.glob(os.path.join(directory, "*.pkl.gz"))):
            d = pickle.load(gzip.open(f))
            key = os.path.basename(f).split(".")[0]
            g = {}
            for word in d["isoles"]:
                if not (len(word["letters"]) >= 2 and all(y["c"].isupper() for y in word["letters"])):
                    continue
                for L in word["letters"]:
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
