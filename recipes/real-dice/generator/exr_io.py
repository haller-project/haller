"""Read the EXR files written by scene_dice.py: PREFIX.exr (Combined RGB, linear) and PREFIX.idx.exr (object
index mask: 0 = surroundings, i + 1 = die i)."""
import numpy as np
import OpenEXR


def _rgb(path):
    with OpenEXR.File(str(path), separate_channels=True) as f:
        ch = f.channels()

        def get(c):
            for n in ch:
                if n == c or n.endswith("." + c):
                    return np.asarray(ch[n].pixels, np.float32)
            raise KeyError(f"{c} not in {list(ch)}")
        return np.stack([get("R"), get("G"), get("B")], -1)


def read(prefix):
    prefix = str(prefix)
    if prefix.endswith(".exr"):
        prefix = prefix[:-4]
    rgb = _rgb(prefix + ".exr")
    try:
        idx = np.rint(_rgb(prefix + ".idx.exr")[..., 0]).astype(np.int32)
    except FileNotFoundError:
        idx = None
    return rgb, idx
