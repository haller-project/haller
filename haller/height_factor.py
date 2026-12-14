"""
Height calibration factor of a quantized detector.

The harness of the SeedSigner engine reads the height channel (7) of the detector to size the word crops and to
separate lines; its thresholds were set on the outputs of an earlier detector. A new detector can learn the same
height target on another scale. The engine therefore multiplies channel 7 by `detector_height_factor` (weights
manifest) as soon as the network has run.

The factor is measured on simulated validation pages:

    r = median over pages of (median over the pixels with a height target of output[7] / target[7])
    factor = TARGET_RATIO / r, rounded to 3 decimals

`output` is the integer computation of the engine (haller.detector.integer_forward, head in float32), `target` the
height target of the page (channel 7 of `y`, the encoding of the shards); pages with fewer than 10 such pixels are
skipped. TARGET_RATIO = 0.014908 is the ratio of the earlier detector on which the thresholds of the harness were set,
measured the same way on the same validation shard (940 pages). The Haller-2 detector has r = 0.015585, hence the
factor 0.957 of its manifest.

    python -m haller.height_factor QUANTIZED.npz VALIDATION.npz [--pages N] [--json OUT.json]
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .detector import HEIGHT, integer_forward

TARGET_RATIO = 0.014908


def page_ratio(q, x, target):
    m = target > 0
    if m.sum() < 10:
        return None
    out = integer_forward(q, x)[HEIGHT]
    return float(np.median(out[m] / target[m].astype(np.float32)))


def _work(args):
    path, shard, lo, hi = args
    q = dict(np.load(path))
    d = np.load(shard)
    x, y = d["x"], d["y"]
    return [page_ratio(q, x[i], y[i][..., HEIGHT]) for i in range(lo, hi)]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("quantized")
    a.add_argument("validation")
    a.add_argument("--pages", type=int, default=0, help="first N pages only (0: all)")
    a.add_argument("--jobs", type=int, default=4)
    a.add_argument("--json")
    a = a.parse_args()
    n = len(np.load(a.validation)["x"])
    if a.pages:
        n = min(n, a.pages)
    step = max(1, n // (a.jobs * 4))
    parts = [(a.quantized, a.validation, lo, min(n, lo + step)) for lo in range(0, n, step)]
    with ProcessPoolExecutor(a.jobs) as ex:
        ratios = [r for part in ex.map(_work, parts) for r in part if r is not None]
    r = float(np.median(ratios))
    res = {"r": r, "pages": len(ratios), "p10": float(np.percentile(ratios, 10)),
           "p90": float(np.percentile(ratios, 90)), "target_ratio": TARGET_RATIO,
           "factor": round(TARGET_RATIO / r, 3)}
    print(json.dumps(res))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
