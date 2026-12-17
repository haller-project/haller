"""
Selection bench: reads the pages of pages.py with the published engine, once per candidate detector, and counts the
seeds read exactly and the wrong verified seeds of each.

    HALLER_SEEDSIGNER=../seedsigner python read.py OUT_DIR --pages PAGES_DIR [PAGES_DIR ...] \
        --detector seed1=export1/haller-2-detector.npz:0.892 --detector seed2=export2/haller-2-detector.npz:0.898 \
        --detector seed3=export3/haller-2-detector.npz:0.957 [--detector published] [--processes 8]

Each detector is given as NAME=WEIGHTS.npz:HEIGHT_FACTOR, where WEIGHTS.npz is the int16 detector written by
`python -m haller.detector_export --weights-only` and HEIGHT_FACTOR the value measured by `python -m
haller.height_factor` for that detector. The engine is the one of the SeedSigner fork checkout given by
HALLER_SEEDSIGNER (as for tests/conftest.py), built with `make -C src/seedsigner/helpers/haller/native tools`.
For each detector, the weights blob of the published package (src/seedsigner/resources/haller/haller-2.bin) is
copied with only its detector arrays and its height factor replaced: the reader, the word list and the settings of
the engine stay those of the release. NAME=published reads with the blob of the package as it is: a reference,
never a candidate.

Output: OUT_DIR/<NAME>/haller-2.bin (and its haller-weights.json), OUT_DIR/<NAME>/readings.jsonl (one line per page;
the words read are kept, the pages hold test seeds only), OUT_DIR/summary.md and OUT_DIR/summary.json. Readings
already in readings.jsonl are kept, so a run can be resumed.

A page counts as an exact seed when the words read are the true seed of the page, in order. A wrong verified seed is
a reading marked verified whose words are not the true seed: it must be 0 for every detector. The detector kept is
the one with the most exact seeds, among those with no wrong verified seed.
"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys
from collections import defaultdict
from multiprocessing import get_context

os.environ.setdefault("OMP_NUM_THREADS", "1")


def fork_src():
    checkout = os.environ.get("HALLER_SEEDSIGNER")
    if not checkout:
        sys.exit("HALLER_SEEDSIGNER: give the root of a checkout of the SeedSigner fork (see tests/conftest.py)")
    src = os.path.join(os.path.abspath(checkout), "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return src


def build_blob(name, weights, factor, out_dir):
    """The blob of the package with the detector arrays of `weights` and the height factor `factor`."""
    import numpy as np
    from seedsigner.helpers.haller import RESOURCES, WEIGHTS
    from seedsigner.helpers.haller.bench import pack, unpack
    with open(os.path.join(RESOURCES, WEIGHTS), "rb") as f:
        published = f.read()
    items = unpack(published)
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    if weights is not None:
        with np.load(weights) as w:
            new = []
            for key, value in items:
                if key.startswith("D."):
                    k = key[2:]
                    if k not in w.files:
                        sys.exit(f"{weights}: array {k} missing (expected the arrays of the published detector)")
                    b = np.ascontiguousarray(w[k]).tobytes()
                    if len(b) != len(value):
                        sys.exit(f"{weights}: array {k} has {len(b)} bytes, the published one {len(value)}")
                    value = b
                elif key == "height_factor":
                    value = struct.pack("<d", float(factor))
                new.append((key, value))
        blob = pack(new)
    else:
        blob = published
    path = os.path.join(d, WEIGHTS)
    with open(path, "wb") as f:
        f.write(blob)
    digest = hashlib.sha256(blob).hexdigest()
    with open(os.path.join(d, "haller-weights.json"), "w") as f:
        json.dump({"weights": {WEIGHTS: digest}}, f, indent=2)
    same = "identical to the published blob" if blob == published else "detector replaced"
    print(f"{name}: blob {digest[:16]}... ({same}), height factor {factor}", flush=True)
    return path


_bench = {}


def read_one(task):
    blob, path, name, truth = task
    from PIL import Image
    from seedsigner.helpers.haller.bench import Bench
    if blob not in _bench:
        _bench.clear()
        _bench[blob] = Bench(blob)
    photo = Image.open(path).convert("L")
    try:
        rec = _bench[blob].read_record(photo)
    except Exception as e:  # noqa: BLE001
        rec = dict(status="error", words=[], verified=False, error=repr(e)[:160])
    words = rec.get("words") or []
    true = truth["true_seed"]
    return dict(page=f"{name}/{os.path.basename(path)}", words=words, verified=bool(rec.get("verified")),
                status=rec.get("status"), seeds_compared=rec.get("seeds_compared"),
                exact=words == true, words_right=sum(a == b for a, b in zip(words, true)) if len(words) == len(true)
                else 0, group=truth["support"], writing=truth["writing"], error=truth["error"], n=len(true))


def load_pages(dirs):
    pages = []
    for d in dirs:
        with open(os.path.join(d, "truth.json")) as f:
            truth = json.load(f)
        name = os.path.basename(os.path.normpath(d))
        for image, t in sorted(truth.items()):
            pages.append((os.path.join(d, image), name, t))
    return pages


def summarize(results, out):
    """Totals per detector, by support and writing, and the paired comparison of each detector with the best."""
    names = list(results)
    rows, js = [], {}
    for n in names:
        r = results[n]
        js[n] = dict(pages=len(r), exact=sum(x["exact"] for x in r.values()),
                     words_right=sum(x["words_right"] for x in r.values()),
                     words=sum(x["n"] for x in r.values()),
                     verified=sum(x["verified"] for x in r.values()),
                     wrong_verified=sum(x["verified"] and not x["exact"] for x in r.values()),
                     max_seeds_compared=max((x["seeds_compared"] or 0) for x in r.values()),
                     by_support={}, by_writing={})
        for key, field in (("by_support", "group"), ("by_writing", "writing")):
            acc = defaultdict(lambda: [0, 0])
            for x in r.values():
                acc[x[field]][0] += x["exact"]
                acc[x[field]][1] += 1
            js[n][key] = {k: dict(exact=v[0], pages=v[1]) for k, v in sorted(acc.items())}
    safe = [n for n in names if js[n]["wrong_verified"] == 0 and n != "published"]
    best = max(safe, key=lambda n: js[n]["exact"]) if safe else None
    for n in names:
        s = js[n]
        if best and n != best:
            common = results[best].keys() & results[n].keys()
            gained = sum(results[n][p]["exact"] and not results[best][p]["exact"] for p in common)
            lost = sum(results[best][p]["exact"] and not results[n][p]["exact"] for p in common)
            m = gained + lost
            # exact two-sided McNemar test
            pv = min(1.0, 2 * sum(math.comb(m, k) for k in range(min(gained, lost) + 1)) / 2 ** m) if m else 1.0
            s["against_best"] = dict(gained=gained, lost=lost, p_value=pv)
        label = " (kept)" if n == best else " (reference)" if n == "published" else ""
        rows.append(f"| {n}{label} | {s['pages']} | {s['exact']} | "
                    f"{s['words_right']} / {s['words']} | {s['verified']} | {s['wrong_verified']} | "
                    + (f"+{s['against_best']['gained']} / -{s['against_best']['lost']} "
                       f"(p {s['against_best']['p_value']:.2g})" if "against_best" in s else "") + " |")
    md = ["| Detector | Pages | Exact seeds | Words right | Verified | Wrong verified | Against the kept one |",
          "|---|---:|---:|---:|---:|---:|---|"] + rows
    supports = sorted({k for s in js.values() for k in s["by_support"]})
    md += ["", "| Detector | " + " | ".join(supports) + " |", "|---|" + "---:|" * len(supports)]
    for n in names:
        md.append(f"| {n} | " + " | ".join(f"{js[n]['by_support'].get(k, {}).get('exact', 0)} / "
                                            f"{js[n]['by_support'].get(k, {}).get('pages', 0)}" for k in supports) + " |")
    writings = sorted({k for s in js.values() for k in s["by_writing"]})
    md += ["", "| Detector | " + " | ".join(writings) + " |", "|---|" + "---:|" * len(writings)]
    for n in names:
        md.append(f"| {n} | " + " | ".join(f"{js[n]['by_writing'].get(k, {}).get('exact', 0)} / "
                                            f"{js[n]['by_writing'].get(k, {}).get('pages', 0)}" for k in writings) + " |")
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(dict(kept=best, detectors=js), f, indent=1)
    print("\n".join(md))
    print(f"kept: {best}" if best else "no detector without a wrong verified seed")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--pages", nargs="+", required=True, help="directories written by pages.py (with truth.json)")
    p.add_argument("--detector", action="append", required=True, metavar="NAME=WEIGHTS.npz:FACTOR")
    p.add_argument("--processes", type=int, default=os.cpu_count())
    a = p.parse_args()
    fork_src()
    os.makedirs(a.out, exist_ok=True)
    pages = load_pages(a.pages)
    print(len(pages), "pages", flush=True)
    results = {}
    for spec in a.detector:
        name, _, rest = spec.partition("=")
        if name == "published" and not rest:
            blob = build_blob(name, None, "of the package", a.out)
        else:
            weights, _, factor = rest.rpartition(":")
            if not weights or not 0.5 < float(factor) < 1.5:
                sys.exit(f"--detector {spec}: expected NAME=WEIGHTS.npz:HEIGHT_FACTOR")
            blob = build_blob(name, weights, factor, a.out)
        log = os.path.join(a.out, name, "readings.jsonl")
        done = {}
        if os.path.exists(log):
            with open(log) as f:
                for line in f:
                    try:
                        x = json.loads(line)
                        done[x["page"]] = x
                    except ValueError:
                        pass
        tasks = [(blob, path, d, t) for path, d, t in pages if f"{d}/{os.path.basename(path)}" not in done]
        with open(log, "a") as f, get_context("fork").Pool(a.processes) as pool:
            for k, x in enumerate(pool.imap_unordered(read_one, tasks, chunksize=4), 1):
                done[x["page"]] = x
                f.write(json.dumps(x) + "\n")
                if k % 200 == 0:
                    f.flush()
                    print(f"{name}: {k} / {len(tasks)}", flush=True)
        results[name] = done
        print(f"{name}: {sum(x['exact'] for x in done.values())} exact seeds on {len(done)} pages, "
              f"{sum(x['verified'] and not x['exact'] for x in done.values())} wrong verified", flush=True)
    summarize(results, a.out)


if __name__ == "__main__":
    main()
