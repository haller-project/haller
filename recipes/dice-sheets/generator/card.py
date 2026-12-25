"""A dice card of my own design for the `card` layout of the dice generator.

A printed grid of 10 columns by 10 or 11 rows on white or cream paper, with printed row labels (1, 11, 21, ... or
1, 2, 3, ...), sometimes a small printed index in the corner of every box, a printed title, and sometimes printed
numbered word lines on the right; the rolls are written by hand in the boxes, row by row.

The printed text uses four DejaVu fonts (PRINT_FONT_FILES, relative to a print font directory); generate.py sets
PRINT_FONTS from its --print-fonts option.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sheets

PRINT_FONT_FILES = ["dejavu/DejaVuSans.ttf", "dejavu/DejaVuSans-Bold.ttf", "dejavu/DejaVuSerif.ttf",
                    "dejavu/DejaVuSansMono.ttf"]
PRINT_FONTS = []   # absolute paths of PRINT_FONT_FILES, in this order (set by generate.py)
TITLES = ["DICE ROLLS", "Dice entropy", "DICE SEED", "Rolls", "D6 ROLLS 1-99", "Entropy worksheet"]


def layout_card(rng, w, rolls, emnist, words_list, out):
    if not PRINT_FONTS:
        raise SystemExit("card.PRINT_FONTS is empty: give the print font directory (generate.py --print-fonts)")
    canvas = sheets.paper(rng)
    H, W = canvas.shape[:2]
    im = Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    nrows = 10 if len(rolls) <= 100 and rng.random() < 0.5 else 11
    cell = rng.uniform(62, 84)
    x0, y0 = rng.uniform(0.1, 0.2) * W, rng.uniform(0.12, 0.2) * H
    ink = tuple(int(v) for v in rng.choice([[30, 30, 30], [60, 60, 60], [40, 60, 120], [110, 110, 110]]))
    lw = int(rng.choice([1, 1, 2, 2, 3]))
    font = PRINT_FONTS[int(rng.integers(len(PRINT_FONTS)))]
    fsmall = ImageFont.truetype(font, int(cell * rng.uniform(0.24, 0.34)))
    for c in range(11):
        d.line([(x0 + c * cell, y0), (x0 + c * cell, y0 + nrows * cell)], fill=ink, width=lw)
    for r in range(nrows + 1):
        d.line([(x0, y0 + r * cell), (x0 + 10 * cell, y0 + r * cell)], fill=ink, width=lw)
    labels = []
    step10 = rng.random() < 0.7
    for r in range(nrows):
        t = str(r * 10 + 1) if step10 else str(r + 1)
        bb = d.textbbox((0, 0), t, font=fsmall)
        tx, ty = x0 - (bb[2] - bb[0]) - cell * 0.2, y0 + r * cell + cell / 2 - (bb[3] - bb[1]) / 2 - bb[1]
        d.text((tx, ty), t, fill=ink, font=fsmall)
        labels.append([int(tx), int(ty + bb[1]), int(tx + bb[2] - bb[0]), int(ty + bb[3])])
    if rng.random() < 0.3:   # small printed index in the corner of every box
        ftiny = ImageFont.truetype(font, max(9, int(cell * 0.16)))
        for k in range(10 * nrows):
            r, c = divmod(k, 10)
            d.text((x0 + c * cell + 3, y0 + r * cell + 2), str(k + 1), fill=tuple(min(255, v + 80) for v in ink),
                   font=ftiny)
    ftitle = ImageFont.truetype(font, int(cell * rng.uniform(0.4, 0.6)))
    t = TITLES[int(rng.integers(len(TITLES)))]
    d.text((x0, y0 - cell * rng.uniform(0.9, 1.4)), t, fill=ink, font=ftitle)
    words = rng.random() < 0.4 and x0 + 10 * cell + 260 < W
    if words:   # printed numbered word lines on the right
        lx = x0 + 10 * cell + rng.uniform(30, 60)
        for k in range(24):
            yy = y0 + k * (nrows * cell / 24) + nrows * cell / 24 * 0.8
            d.text((lx, yy - 18), f"{k + 1}.", fill=ink, font=fsmall)
            d.line([(lx + 40, yy), (min(W - 20, lx + 260), yy)], fill=ink, width=1)
    canvas[:] = np.asarray(im, np.float32) / 255
    hf = rng.uniform(0.38, 0.8)
    touch = set(rng.choice(len(rolls), max(1, len(rolls) // 20), replace=False).tolist())
    for i, rv in enumerate(rolls):
        row, col = divmod(i, 10)
        bx0, by0 = x0 + col * cell, y0 + row * cell
        bx1, by1 = bx0 + cell, by0 + cell
        cx = (bx0 + bx1) / 2 + rng.normal(0, 0.07) * cell
        cy = (by0 + by1) / 2 + rng.normal(0.03, 0.07) * cell
        if i in touch:
            side = int(rng.integers(4))
            off = cell * hf * 0.45
            cx, cy = [(cx, by1 - off), (cx, by0 + off), (bx0 + off * 0.8, cy), (bx1 - off * 0.8, cy)][side]
        b = w.write(canvas, str(rv), cx, cy, cell * hf, rng, fit=0.8 * cell)
        out["rolls"].append(dict(v=rv, box=b, **w.source()))
    out["labels"] = labels
    out["empty_boxes"] = 10 * nrows - len(rolls)
    out["card"] = dict(own=True, cell=round(float(cell), 1), rows=nrows)
    out["grid_box"] = [int(x0 - cell), int(y0 - 10), int(x0 + 10 * cell + 5), int(y0 + nrows * cell + 5)]
    return canvas
