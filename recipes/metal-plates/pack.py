"""Pack the scenes of a generate.py run into one .npz (grayscale images and their labels).

    python pack.py RUN_DIR OUT.npz

Fields: image (N x H x W uint8, grayscale, the image named in each label.json: img_ss.png in mode "seedsigner",
1944 x 2592 portrait), label (N JSON strings, the label.json of each scene). Scenes without label.json (failed or
not rendered) are left out. All images of a pack must have the same size.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    rd, out = Path(sys.argv[1]), Path(sys.argv[2])
    imgs, labels = [], []
    for k in sorted(rd.glob("k*")):
        if not (k / "label.json").exists():
            continue
        lab = json.load(open(k / "label.json"))
        imgs.append(np.asarray(Image.open(k / lab["image"]).convert("L"), np.uint8))
        labels.append(json.dumps(dict(lab, name=k.name)))
    np.savez_compressed(out, image=np.stack(imgs), label=np.array(labels))
    print("packed", len(imgs), "scenes into", out)


if __name__ == "__main__":
    main()
