"""Quality-control montage: one tile per die (render crop around its box, truth value and cocked flag written
under it), to check the ground truth by eye.

    python qa_montage.py OUT.jpg SCENE_PREFIX [...] [--jpg]   (--jpg: read PREFIX.jpg instead of the EXR)
"""
import argparse
import json

import numpy as np
from PIL import Image, ImageDraw

import exr_io


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--tile", type=int, default=112)
    ap.add_argument("--cols", type=int, default=12)
    ap.add_argument("--jpg", action="store_true")
    a = ap.parse_args()
    tiles = []
    for p in a.scenes:
        t = json.load(open(p + ".json"))
        if a.jpg:
            im = Image.open(p + ".jpg").convert("RGB")
        else:
            rgb, _ = exr_io.read(p)
            x = np.clip(rgb / max(np.percentile(rgb, 99.5), 1e-6), 0, 1) ** (1 / 2.2)
            im = Image.fromarray((x * 255).astype(np.uint8))
        sx = im.width / t["res"][0]
        for i, d in enumerate(t["dice"]):
            x0, y0, x1, y1 = [v * sx for v in d["box"]]
            s = max(x1 - x0, y1 - y0) * 0.6
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            c = im.crop((int(cx - s), int(cy - s), int(cx + s), int(cy + s))).resize((a.tile, a.tile), Image.LANCZOS)
            tile = Image.new("RGB", (a.tile, a.tile + 16), (0, 0, 0))
            tile.paste(c, (0, 0))
            dr = ImageDraw.Draw(tile)
            dr.text((3, a.tile + 2), f"{d['value']}{' C' if d['cocked'] else ''} {t['id'][-4:]}.{i}",
                    fill=(255, 80, 80) if d["cocked"] else (255, 255, 255))
            tiles.append(tile)
    cols = min(a.cols, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (cols * a.tile, rows * (a.tile + 16)))
    for k, tile in enumerate(tiles):
        out.paste(tile, ((k % cols) * a.tile, (k // cols) * (a.tile + 16)))
    out.save(a.out, quality=90)
    print(len(tiles), "tiles ->", a.out)


if __name__ == "__main__":
    main()
