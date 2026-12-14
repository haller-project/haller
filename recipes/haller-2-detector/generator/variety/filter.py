"""Removes from an NPZ batch the pages where a factor falls outside a zero-tolerance plausible range of the
registry. The generator and its signature do not change: the filtered batch is a subset of the drawn pages, its log
keeps the configuration header (with the list of removed pages) and the lines of the kept pages, renumbered. The
original batch is kept alongside (<batch>.raw.npz and its log); the audit must be run again on the filtered batch.

    python -m variety.filter BATCH.npz [BATCH.npz ...]

Rationale: the zero-tolerance ranges (perspective <= 0.6, card share <= 3) are exceeded by about 0.2 % of the
pages of pages.py; a 360-page benchmark does not show it, 1,000-page batches do.
"""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from variety import audit as A  # noqa: E402
from variety import journal as J  # noqa: E402


def pages_out_of_range(config, lines, registry=A.REGISTRY):
    """{line index: [factors]} of the pages outside a zero-tolerance range."""
    reg = json.load(open(registry))["factors"]
    gen = (config or {}).get("generator")
    outside = {}
    for name, f in reg.items():
        if gen not in f.get("generators", [gen]) or f.get("max_out_of_range_share", 0.0) > 0 or "range" not in f:
            continue
        lo, hi = f["range"]
        for x, j in A.values(lines, name, f):
            if (lo is not None and x < lo) or (hi is not None and x > hi):
                outside.setdefault(j, []).append(name)
    return outside


def filter_shard(shard):
    config, lines = A.read_shard_log(shard)
    outside = pages_out_of_range(config, lines)
    if not outside:
        print(f"{shard}: no page out of range")
        return 0
    jr = J.log_path(shard)
    raw = shard[:-4] + ".raw.npz"
    if not os.path.exists(raw):
        shutil.copy2(shard, raw)
        shutil.copy2(jr, J.log_path(raw))
    d = np.load(raw)
    meta = json.loads(str(d["meta"]))
    removed = sorted(int(lines[j]["i"]) for j in outside)
    keep = [i for i in range(len(d["x"])) if i not in set(removed)]
    np.savez_compressed(shard[:-4] + ".tmp.npz", x=d["x"][keep], y=d["y"][keep],
                        meta=json.dumps([meta[i] for i in keep]),
                        **({"yc": d["yc"][keep]} if "yc" in d.files else {}))   # targets of the reassigned channels
    os.replace(shard[:-4] + ".tmp.npz", shard)
    config = dict(config, range_filter=dict(removed=removed, factors=sorted({n for v in outside.values() for n in v}),
                                             raw_pages=len(d["x"])))
    with open(jr, "w") as f:
        f.write(json.dumps({"config": config}, ensure_ascii=False) + "\n")
        k = 0
        for l in lines:
            if int(l["i"]) in set(removed):
                continue
            f.write(json.dumps(dict(l, i=k), ensure_ascii=False) + "\n")
            k += 1
    print(f"{shard}: {len(removed)} page(s) removed out of {len(d['x'])} ({', '.join(config['range_filter']['factors'])})")
    return len(removed)


if __name__ == "__main__":
    for shard in sys.argv[1:]:
        filter_shard(shard)
