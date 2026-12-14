"""Handwritten text from EMNIST letters and digits (careful capitals: size, spacing and slant nearly constant).

EMNIST byclass is read from a numpy export (HALLER_EMNIST); classes 0-9 are digits, 10-35 capitals. "." and ")"
are drawn; a space is a gap.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PAGE = (1400, 1980)  # A5 sheet at about 190 dpi
FRAME = (1944, 2592)  # portrait photo


def load_emnist(train):
    """EMNIST byclass, digits and capitals (classes 0-35), from a numpy export {x: (N, 28, 28) uint8, y: (N,)}:
    HALLER_EMNIST (training split); test split: HALLER_EMNIST_TEST, by default emnist_test.npz next to it."""
    path_ = os.environ.get("HALLER_EMNIST", "")
    if not train:
        path_ = os.environ.get("HALLER_EMNIST_TEST", os.path.join(os.path.dirname(path_), "emnist_test.npz"))
    if not path_ or not os.path.exists(path_):
        sys.exit(f"EMNIST export not found: {path_ or '(HALLER_EMNIST is not set)'}")
    d = np.load(path_)
    x, y = d["x"], d["y"]
    return x, {k: np.nonzero(y == k)[0] for k in range(36)}


def glyph(ex, par, cls, height, rng, thick):
    i = rng.choice(par[cls])
    g = Image.fromarray(255 - ex[i]).crop(Image.fromarray(ex[i]).getbbox())
    hh = max(5, int(height * rng.uniform(0.95, 1.04)))
    g = g.resize((max(3, int(g.width * hh / g.height)), hh), Image.BILINEAR)
    if thick > 0:  # thicker stroke (dark ink on light background: minimum)
        g = g.filter(ImageFilter.MinFilter(2 * thick + 1))
    elif thick < 0:  # thinner stroke
        g = g.filter(ImageFilter.MaxFilter(3))
    return np.asarray(g.rotate(rng.uniform(-3, 3), expand=True, fillcolor=255))


def compose(text, height, ex, par, rng, thick, slope, mean_spacing):
    """Image of a text in capitals and digits (background 255) and baseline row.
    "." and ")" are drawn; " " (space) is a gap."""
    elems = []
    for ch in text:
        if ch == " ":
            elems.append(("spacing", None))
        elif ch == ".":
            r = max(2, int(height * rng.uniform(0.06, 0.1)))
            a = np.full((2 * r + 2, 2 * r + 2), 255, np.uint8)
            Image.fromarray(a).copy()
            im = Image.fromarray(a); ImageDraw.Draw(im).ellipse([1, 1, 2 * r, 2 * r], fill=0)
            elems.append(("point", np.asarray(im)))
        elif ch == ")":
            im = Image.new("L", (max(6, int(height * 0.3)), int(height)), 255)
            ImageDraw.Draw(im).arc([-int(height * 0.3), 0, int(height * 0.25), int(height) - 1], -70, 70, fill=0, width=max(2, int(height * 0.07)))
            elems.append(("letter", np.asarray(im)))
        else:
            cls = int(ch) if ch.isdigit() else 10 + ord(ch.upper()) - 65
            elems.append(("letter", glyph(ex, par, cls, height, rng, thick)))
    widths = [e.shape[1] if e is not None else int(height * 0.6) for _, e in elems]
    spacing = [int(height * max(0.0, rng.normal(mean_spacing, 0.035))) for _ in elems]
    W = sum(widths) + sum(spacing) + int(height)
    base = int(height * 1.2)
    H = base + int(height * 0.4)
    out = np.full((H, W), 255, np.uint8)
    x = int(height * 0.3)
    for k, ((t, e), w) in enumerate(zip(elems, widths)):
        if k:
            x += spacing[k]
        if e is not None:
            y = base - e.shape[0] + int(rng.integers(-1, 2))
            y = max(0, min(H - e.shape[0], y))
            ww = min(e.shape[1], W - x)
            out[y:y + e.shape[0], x:x + ww] = np.minimum(out[y:y + e.shape[0], x:x + ww], e[:, :ww])
        x += w
    im = Image.fromarray(out)
    if slope:  # shear: top of the letters shifted right for slant > 0
        s = np.tan(np.radians(slope))
        margin = int(abs(s) * H) + 2
        im2 = Image.new("L", (W + 2 * margin, H), 255)
        im2.paste(im, (margin, 0))
        im = im2.transform(im2.size, Image.AFFINE, (1, s, -s * base, 0, 1, 0), Image.BILINEAR, fillcolor=255)
    return np.asarray(im), base


def apply_ink(page, m, x, y, ink):
    """Places the text m (255 = paper) on the page at (x, y), with ink level `ink`."""
    m = np.asarray(m, np.float32) / 255
    h, w = m.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(page.shape[1], x + w), min(page.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sub = m[y0 - y:y1 - y, x0 - x:x1 - x]
    zone = page[y0:y1, x0:x1]
    page[y0:y1, x0:x1] = np.minimum(zone, zone * sub + ink * (1 - sub))
