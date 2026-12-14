"""
Variety journal of the synthetic strips, filter of the strips out of their
plausible ranges, and sub-lots by case.

Journal: haller.strips writes LOT.npz.variety.jsonl, one JSON line per strip
in the order of the lot (line i: the values drawn for strip i, as recorded by
haller.synth.TRACE: kind of line, case, size, hand, slant, spacing, gaps
measured on the rendered text, paper, ink, blur, noise, JPEG quality...).

Range filter: a factor that has a plausible range with zero tolerance removes
every strip whose value falls outside it (RANGES, measured on real photos of
seed backups). Among the published lots, only lines written with composed
fonts lose strips (a few per 100,000: the smallest blank of a written space,
`space_gap_min`, above 4 ink heights); the filter removes nothing from the
others.

    python -m haller.variety filter LOT.npz          # in place; the unfiltered lot is kept as LOT.raw.npz
    python -m haller.variety upper LOT.npz OUT.npz   # strips whose text is written all in capitals
"""
import argparse
import json
import os
import shutil

import numpy as np

# Plausible ranges with zero tolerance of the factors of haller.synth (None: no bound)
RANGES = {
    "space_gap_min": (0, 4.0),        # smallest blank of a written space, in ink heights
    "spacing": (0.0, 0.4),            # EMNIST hand: spacing between letters, in letter heights
    "nist_spacing": (-0.05, 0.4),     # NIST hand: spacing between letters of the writer (negative: contacts)
    "tracking_em": (-0.05, 0.2),      # font hand: added letter spacing, in em
    "ink_ratio": (0.03, 0.8),         # ink level / paper level
    "blur_rel": (0, 0.2),             # blur / size of the writing
    "noise_sigma": (0, 10),           # sensor noise, gray levels
    "jpeg_quality": (30, 100),
    "warp_rel": (0, 0.07),            # amplitude of the elastic deformation / size
    "card_ratio": (0.6, 1.3),
    "card_line_darkness": (0.15, 0.85),
    "crop_margin_top": (-0.15, 0.2),
    "crop_margin_bottom": (-0.25, 0.15),
}


def record(trace: dict, label: str, hand: str) -> dict:
    """Journal line of a strip from haller.synth.TRACE: values drawn (None left out), its label and its hand."""
    t = {k: v for k, v in trace.items() if v is not None}
    if hand != "fonts-emnist":
        t["hand"] = hand        # haller.synth names every hand other than a font "emnist"
        if hand == "nist" and "spacing" in t:
            t["nist_spacing"] = t.pop("spacing")
    return dict(label=label, **t)


def read_journal(path: str) -> list:
    lines = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if "config" not in d:
                lines.append(d)
    return lines


def out_of_range(lines: list) -> list:
    """Indices of the journal lines with a factor outside its range."""
    out = []
    for i, line in enumerate(lines):
        bad = False
        for name, (lo, hi) in RANGES.items():
            v = line.get(name)
            for x in (v if isinstance(v, list) else [v]):
                if x is None or isinstance(x, (str, dict)):
                    continue
                x = float(x)
                bad |= (lo is not None and x < lo) or (hi is not None and x > hi)
        if bad:
            out.append(i)
    return out


def filter_lot(path: str) -> int:
    """Removes the strips out of range from a lot and its journal; returns their number."""
    journal = path + ".variety.jsonl"
    lines = read_journal(journal)
    removed = out_of_range(lines)
    if not removed:
        return 0
    raw = path[:-4] + ".raw.npz"
    shutil.copy2(path, raw)
    shutil.copy2(journal, raw + ".variety.jsonl")
    with np.load(raw) as z:
        d = {k: z[k] for k in z.files}
    n = len(d["y"])
    assert len(lines) == n, (len(lines), n)
    keep = np.setdiff1d(np.arange(n), removed)
    np.savez(path[:-4] + ".tmp.npz", **{k: v[keep] if v.ndim and len(v) == n else v for k, v in d.items()})
    os.replace(path[:-4] + ".tmp.npz", path)
    gone = set(removed)
    with open(journal, "w") as f:
        for i, line in enumerate(lines):
            if i not in gone:
                f.write(json.dumps(line) + "\n")
    return len(removed)


def upper(path: str, out: str) -> int:
    """Writes the strips of a lot whose text is written all in capitals (journal field case = "upper")."""
    cases = np.array([str(line.get("case")) for line in read_journal(path + ".variety.jsonl")])
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    n = len(d["y"])
    assert len(cases) == n, (len(cases), n)
    m = cases == "upper"
    np.savez(out, **{k: v[m] if v.ndim and len(v) == n else v for k, v in d.items()})
    return int(m.sum())


def main():
    p = argparse.ArgumentParser(description="range filter and sub-lots by case of synthetic strip lots")
    sp = p.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("filter")
    f.add_argument("lots", nargs="+")
    u = sp.add_parser("upper")
    u.add_argument("lot")
    u.add_argument("out")
    a = p.parse_args()
    if a.cmd == "filter":
        for lot in a.lots:
            print(f"{lot}: {filter_lot(lot)} strip(s) out of range removed")
    else:
        print(f"{a.out}: {upper(a.lot, a.out)} strips")


if __name__ == "__main__":
    main()
