"""Detector training batches for "letters in boxes" pages, in the batch format of the compositor (compose.py shard)
with the reassigned channels:
x (N, 384, 288) uint8, y (N, 192, 144, 12) = pages.page_targets, yc (N, 192, 144, 6) = pages.reassigned_targets
(off-list channel unknown on pages whose printed text is not recorded), in the .npz; meta (style, family, template,
boxes, n, gap, hand) and yc_channels in OUTPUT.meta.json.

Pages are first produced by letter_boxes.py (subset "train": isolated letters from the training hands, training
templates, printed labels in v['texts'], cards, links), checked, then converted here.

    python3 letter_boxes_shard.py PAGES_DIR OUTPUT.npz
"""
import json
import os
import sys

import numpy as np
from PIL import Image

os.environ.setdefault("PAGES_REASSIGNED_TARGETS", "1")
from compose import D, U  # noqa: E402


def to_targets(im, v):
    """Photo fitted into the network input (288 x 384, median-gray padding), targets 192 x 144 (like
    compose.to_targets, with the off-list channel known when the printed text of the page is recorded)."""
    W, H = D.NET_SIZE
    g = im.convert("L")
    s = min(W / g.width, H / g.height)
    w, h = max(1, round(g.width * s)), max(1, round(g.height * s))
    small = g.resize((w, h), Image.BOX)
    canvas = Image.new("L", (W, H), int(np.median(np.asarray(small))))
    ox, oy = (W - w) // 2, (H - h) // 2
    canvas.paste(small, (ox, oy))

    def tr(q):
        return [(px * s + ox, py * s + oy) for px, py in q]
    objects = [dict(o, quad=tr(o["quad"])) for o in v["objects"]]
    for o in objects:
        o.pop("letters", None)
    v2 = dict(v, objects=objects, cards=[dict(c, corners=tr(c["corners"])) for c in v.get("cards", [])],
              texts=[dict(o, quad=tr(o["quad"])) for o in v.get("texts", [])], fragments=[])
    e = D.OUT_SIZE[0] / W
    return (np.asarray(canvas), U.page_targets(v2, e),
            U.reassigned_targets(v2, e, off_list_unknown=not v.get("printed_known", True)))


def main():
    directory, output = sys.argv[1:3]
    V = json.load(open(os.path.join(directory, "ground_truth.json")))
    removed = os.path.join(directory, "removed.json")   # pages removed by the sampled visual check
    if os.path.exists(removed):
        for name in json.load(open(removed)):
            V.pop(name, None)
    names = sorted(V)
    N = len(names)
    X = np.zeros((N, 384, 288), np.uint8)
    Y = np.zeros((N, 192, 144, 12), np.uint8)
    YC = np.zeros((N, 192, 144, len(U.YC_CHANNELS)), np.uint8)
    meta = []
    for i, name in enumerate(names):
        v = V[name]
        X[i], Y[i], YC[i] = to_targets(Image.open(os.path.join(directory, "pages", name)), v)
        c = v["boxes"]
        meta.append(dict(page=os.path.splitext(name)[0], style=v["style"], family=v["family"], box_template=c.get("box_template"),
                         n_boxes=c.get("n_boxes"), n=v["n"], gap=v.get("gap"), hand=v.get("hand"),
                         printed_known=v.get("printed_known", True), source="letter_boxes"))
    tmp = output + ".tmp.npz"
    # .npz fields limited to those accepted by the batch cache; meta stored alongside
    np.savez_compressed(tmp, x=X, y=Y, yc=YC)
    os.replace(tmp, output)
    json.dump(dict(meta=meta, yc_channels=list(U.YC_CHANNELS)), open(output[:-4] + ".meta.json", "w"))
    print(output, N)


if __name__ == "__main__":
    main()
