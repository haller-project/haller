"""Printed text of commercial card templates (HALLER_CARD_TEMPLATES), for the "off-list text" target of the detector
with reassigned channels: the file cases.json only records the writing boxes and the numbers.

Extraction on the blank page: ink pixels (< THRESHOLD) outside the writing boxes and numbers (enlarged by 15 %),
connected components; strokes (length / thickness ratio > 12, or frame whose ink fills less than 12 % of the box)
discarded; components grouped into text lines by a horizontal closing (half a character height); lines 6 to 160
pixels high kept. Output: printed.json {id: [[x0, y0, x1, y1], ...]} in the template directory, and check sheets.

    python3 printed_templates.py [--sheets DIRECTORY]
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

TEMPLATES = os.environ.get("HALLER_CARD_TEMPLATES", "")
THRESHOLD = 160


def extract(m):
    a = np.asarray(Image.open(os.path.join(TEMPLATES, m["png"])).convert("L"))
    return extract_from_array(a, list(m["boxes"]) + list(m.get("numbers", [])))


def extract_from_array(a, boxes_):
    """Printed text lines of a blank page (grayscale array), outside the given boxes [x0, y0, x1, y1, ...].
    Ink: darker than the background (median) by at least 25 levels, or below THRESHOLD (light gray template text
    included)."""
    background = float(np.median(a))
    ink = (a < THRESHOLD) | (a < background - 25)
    H, W = a.shape
    for b in boxes_:
        x0, y0, x1, y1 = b[:4]
        dx, dy = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
        ink[max(0, int(y0 - dy)):int(y1 + dy) + 1, max(0, int(x0 - dx)):int(x1 + dx) + 1] = False
    lab, n = ndimage.label(ink, np.ones((3, 3)))
    comps = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        px = int((lab[sl] == i).sum())
        if px < 4 or max(h, w) / max(1, min(h, w)) > 12 or (h * w > 2500 and px / (h * w) < 0.12) or h > 200:
            continue
        comps.append((i, sl, h, w, px))
    if not comps:
        return []
    hc = max(4, int(np.median([c[2] for c in comps])))
    kept = np.zeros_like(ink)
    for i, sl, h, w, px in comps:
        # empty field frame, table rule: hollow component much larger than a character
        if (w > 5 * hc or h > 2.5 * hc) and px / (h * w) < 0.3:
            continue
        kept[sl] |= lab[sl] == i
    closed_ = ndimage.binary_closing(kept, np.ones((max(1, hc // 3), max(2, hc))), iterations=1)
    closed_ |= kept
    lab2, _ = ndimage.label(closed_, np.ones((3, 3)))
    out = []
    for sl in ndimage.find_objects(lab2):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if 6 <= h <= 160 and w >= 6:
            out.append([int(sl[1].start), int(sl[0].start), int(sl[1].stop), int(sl[0].stop)])
    return out


def main():
    boxes = json.load(open(os.path.join(TEMPLATES, "cases.json")))
    res = {m["id"]: extract(m) for m in boxes}
    json.dump(res, open(os.path.join(TEMPLATES, "printed.json"), "w"), indent=0)
    if "--sheets" in sys.argv:
        d = sys.argv[sys.argv.index("--sheets") + 1]
        os.makedirs(d, exist_ok=True)
        for m in boxes:
            im = Image.open(os.path.join(TEMPLATES, m["png"])).convert("RGB")
            dr = ImageDraw.Draw(im)
            for b in res[m["id"]]:
                dr.rectangle(b, outline=(255, 120, 0), width=3)
            for b in m["boxes"]:
                dr.rectangle(b[:4], outline=(0, 180, 0), width=2)
            im.thumbnail((1100, 1100))
            im.save(os.path.join(d, m["id"] + ".png"))
    print(sum(len(v) for v in res.values()), "printed lines on", len(res), "templates")


if __name__ == "__main__":
    main()
