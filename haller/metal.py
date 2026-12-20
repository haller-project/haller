"""
Reader training strips from rendered metal plates (recipes/metal-plates), for
the metal fine-tuning of the Haller-2 reader (recipes/haller-2-reader-metal).

    python -m haller.metal strips PLATES OUT.npz [--seed 1] [--num-share 0.3] [--hodl-cap 0.2]
    python -m haller.metal filter STRIPS.npz [STRIPS.npz ...] OUT.npz [--ratio 0.5] [--min-signal 75]
    python -m haller.metal mix BASE_DIR BASE_NAME METAL.npz SHARE OUT_DIR NAME [--seed 7]

strips: PLATES is a run folder of generate.py (scenes kNN/ with label.json
and the image it names, read in the order of the scene index) or a
comma-separated list of packs of pack.py (fields image and label). For every stamped word, the box of its letters is
cut from the SeedSigner image as the engine cuts around a detector box (box
height 1.25 cap heights, crop 1.6 box heights tall, 0.6 box height of margin
on each side), with a random jitter of the box (detector boxes are not exact:
centre sd 0.08 box height, width x U(0.9, 1.1), height x U(0.9, 1.15)). The
crop becomes the 32-pixel ink strip of the reader by the engine of the
SeedSigner fork itself (Bench.word_ink, libhaller_tools.so). With probability
--num-share, when the word has a stamped number on its left, the box also
covers the number and the label is "<number> <word>"; a jittered cut that
holds 60 % or more of the number box also gets the number in its label, one
that holds 15-60 % of it (a cut digit) is left out. Labels are the stamped
tokens in lowercase (full word, 4-letter prefix or "hodl"). HODL strips
beyond --hodl-cap of the lot are dropped (seeded), so that one token that is
not a BIP39 word does not dominate.

filter: concatenates the strip files in the order given and drops the strips
with an illegible letter, measured on the ink strip itself: the inked columns
are grouped into as many characters as the label has; the signal of a
character is the 90th percentile of its ink less the ink of the bare surface.
A strip is dropped when its weakest character is under RATIO of its strongest
one, or when the signal of its weakest character is under MIN_SIGNAL (0-255).
The default thresholds were chosen on 300 strips checked by eye, blind (a
strip fails when one letter is clearly under about 70 % of the strongest, is
missing, or the strip is illegible): the filter agrees with that verdict on
79 % of them, and on 67 % of 300 other strips checked afterwards. It removes
the worst strips, not all of them.

mix: copies each shard BASE_DIR/BASE_NAME_train_KK.npz of a mixture of
haller.mix to OUT_DIR/NAME_train_KK.npz with a share SHARE of its strips
(chosen at random, seeded per shard) replaced by metal strips, drawn without
replacement from METAL.npz as long as the lot lasts, then from a new
permutation. The epoch size, the order of the strips and every other strip
stay those of the mixture. Writes OUT_DIR/NAME_mix.json and links
OUT_DIR/eval.npz to the evaluation set of BASE_DIR.

The SeedSigner fork must be importable (PYTHONPATH=SEEDSIGNER/src) with its
tools library built (make -C src/seedsigner/helpers/haller/native tools).
"""
import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

H, MAXW = 32, 256


# ---------------------------------------------------------------- strips

def words_of(label):
    """[(token, x0, y0, x1, y1 of the letters, cap height, number box or None)] in image pixels."""
    by = {}
    for L in label["letters"]:
        by.setdefault((L["word"], L["kind"]), []).append(L)
    out = []
    for wi, tok in enumerate(label["tokens"]):
        ls = by.get((wi, "word"))
        if not ls:
            continue
        xs = [p[0] for L in ls for p in L["quad"]]
        ys = [p[1] for L in ls for p in L["quad"]]
        cap = float(np.median([max(p[1] for p in L["quad"]) - min(p[1] for p in L["quad"]) for L in ls]))
        num = by.get((wi, "num"))
        nb = None
        if num:
            nxs = [p[0] for L in num for p in L["quad"]]
            nys = [p[1] for L in num for p in L["quad"]]
            if max(nxs) <= min(xs) + 0.2 * cap and abs(np.mean(nys) - np.mean(ys)) < 0.6 * cap:
                nb = (min(nxs), min(nys), max(nxs), max(nys), "".join(L["char"] for L in num))
        out.append((tok.lower(), min(xs), min(ys), max(xs), max(ys), cap, nb))
    return out


def plates_of(plates):
    """(name, label, gray image) of each scene of a run folder or of packs, in order."""
    if plates.endswith(".npz"):
        for f in plates.split(","):
            d = np.load(f)
            images = d["image"]
            for i, lab in enumerate(d["label"]):
                lab = json.loads(str(lab))
                yield f"{Path(f).stem}:{lab.get('name', i)}", lab, images[i]
        return
    scenes = [p for p in Path(plates).glob("k*") if p.name[1:].isdigit() and (p / "label.json").exists()]
    for k in sorted(scenes, key=lambda p: int(p.name[1:])):
        lab = json.load(open(k / "label.json"))
        yield k.name, lab, np.asarray(Image.open(k / lab["image"]).convert("L"), np.uint8)


def cut(img, cx, cy, hb, width):
    x0, x1 = cx - width / 2 - 0.6 * hb, cx + width / 2 + 0.6 * hb
    y0, y1 = cy - 0.8 * hb, cy + 0.8 * hb
    if x0 < 0 or y0 < 0 or x1 > img.shape[1] or y1 > img.shape[0]:
        return None
    return np.ascontiguousarray(img[int(y0):int(math.ceil(y1)), int(x0):int(math.ceil(x1))])


def strips(a):
    from seedsigner.helpers.haller.bench import Bench
    bench = Bench()
    rng = np.random.default_rng(a.seed)
    X, W, Y, PL, KIND = [], [], [], [], []
    n_plates = n_partial = 0
    for name, lab, img in plates_of(a.plates):
        n_plates += 1
        kind = "hodl" if all(t.upper() == "HODL" for t in lab["tokens"]) else lab["variant"]
        for tok, x0, y0, x1, y1, cap, nb in words_of(lab):
            label = tok
            if nb and rng.random() < a.num_share:
                x0 = min(x0, nb[0])
                label = f"{nb[4]} {tok}"
            hb = 1.25 * cap * rng.uniform(0.9, 1.15)
            width = (x1 - x0) * rng.uniform(0.9, 1.1)
            cx = (x0 + x1) / 2 + rng.normal(0, 0.08) * hb
            cy = (y0 + y1) / 2 + rng.normal(0, 0.08) * hb
            if nb and label == tok:
                # stamped number left of the word: decided by the share of its box inside the cut
                cx0 = cx - width / 2 - 0.6 * hb
                f = max(0.0, min(nb[2], cx + width / 2 + 0.6 * hb) - max(nb[0], cx0)) / max(nb[2] - nb[0], 1e-6)
                if f >= 0.6:
                    label = f"{nb[4]} {tok}"
                elif f > 0.15:
                    n_partial += 1
                    continue
            c = cut(img, cx, cy, hb, width)
            if c is None:
                continue
            ink = bench.word_ink(c)
            if ink is None:
                continue
            x = np.zeros((H, MAXW), np.uint8)
            w = min(ink.shape[1], MAXW)
            x[:, :w] = ink[:, :w]
            X.append(x); W.append(w); Y.append(label); PL.append(name); KIND.append(kind)
    n = len(Y)
    keep = np.ones(n, bool)
    hodl = np.flatnonzero(np.array(KIND) == "hodl")
    cap_n = int(a.hodl_cap * (n - len(hodl)) / (1 - a.hodl_cap))
    if len(hodl) > cap_n:
        keep[rng.choice(hodl, len(hodl) - cap_n, replace=False)] = False
    sel = np.flatnonzero(keep)
    Y = np.array(Y)[sel]; PL = np.array(PL)[sel]
    np.savez(a.out, x=np.stack(X)[sel], w=np.array(W, np.int16)[sel], y=Y, image=PL,
             keep=np.ones(len(Y), bool), alignment=np.array(["position"] * len(Y)), hand=PL,
             holdout=np.array("none"), plate=PL, kind=np.array(KIND)[sel])
    print(f"{n_plates} plates, {n} strips cut, {len(Y)} kept; kinds {dict(Counter(np.array(KIND)[sel]))}, "
          f"with number {sum(' ' in y for y in Y)}, left out with a cut number {n_partial}", flush=True)


# ---------------------------------------------------------------- filter

def letter_columns(prof, a, b, n, m):
    """Columns of each of the n characters: the runs of inked columns (profile >= 30 % of the maximum) when there
    are exactly n of them; otherwise the inked columns of the span split into n groups of equal count."""
    on = prof[a:b] >= 0.3 * m
    idx = np.flatnonzero(on) + a
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    runs = [r for r in runs if len(r)]
    if len(runs) == n:
        return runs
    return [g for g in np.array_split(idx, n) if len(g)] or [idx]


def contrast(x, w, label):
    """(weakest / strongest character signal, strongest signal, surface level) of one ink strip."""
    s = x[:, :max(int(w), 1)].astype(np.float32)
    prof = np.percentile(s, 95, axis=0)
    prof = np.convolve(prof, np.ones(3, np.float32) / 3, mode="same")
    m = float(prof.max())
    n = max(len(label.replace(" ", "")), 1)
    if m <= 0:
        return 0.0, 0.0, 0.0
    on = np.flatnonzero(prof >= 0.3 * m)
    a, b = int(on[0]), int(on[-1]) + 1
    out = np.concatenate([prof[:a], prof[b:]])
    noise = float(np.median(out)) if len(out) >= 4 else float(np.percentile(s, 20))
    sig = [max(float(np.percentile(s[:, c], 90)) - noise, 0.0) for c in letter_columns(prof, a, b, n, m)]
    peak = max(sig)
    return (min(sig) / peak if peak > 0 else 0.0), peak, noise


def filter_(a):
    parts = [np.load(f) for f in a.inputs]
    x = np.concatenate([p["x"] for p in parts])
    w = np.concatenate([p["w"] for p in parts])
    y = np.concatenate([p["y"] for p in parts])
    r = np.array([contrast(xi, wi, str(yi)) for xi, wi, yi in zip(x, w, y)], np.float32)
    keep = (r[:, 0] >= a.ratio) & (r[:, 0] * r[:, 1] >= a.min_signal)
    np.savez(a.out, x=x[keep], w=w[keep], y=y[keep], keep=keep, ratio=r[:, 0], peak=r[:, 1])
    print(f"FILTER_DONE kept {int(keep.sum())} of {len(keep)} ({keep.mean():.3f})", flush=True)


# ---------------------------------------------------------------- mix

def mix(a):
    os.makedirs(a.out_dir, exist_ok=True)
    base = json.load(open(os.path.join(a.base_dir, f"{a.base_name}_mix.json")))
    m = np.load(a.metal)
    mx, mw, my = m["x"], m["w"], m["y"]
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(my))
    pos = used = 0
    for k in range(base["shards"]):
        d = np.load(os.path.join(a.base_dir, f"{a.base_name}_train_{k:02d}.npz"))
        x, w = d["x"], d["w"].copy()
        y = d["y"].astype(f"<U{max(d['y'].dtype.itemsize // 4, my.dtype.itemsize // 4)}")
        n = len(y)
        r = np.random.default_rng([a.seed, k])
        sel = np.sort(r.choice(n, int(round(a.share * n)), replace=False)) if a.share > 0 else np.zeros(0, int)
        for i in sel:
            if pos == len(order):
                order = rng.permutation(len(my))
                pos = 0
            j = order[pos]
            pos += 1
            x[i], w[i], y[i] = mx[j], mw[j], my[j]
        used += len(sel)
        dst = os.path.join(a.out_dir, f"{a.name}_train_{k:02d}.npz")
        np.savez(dst + ".part.npz", x=x, w=w, y=y)
        os.replace(dst + ".part.npz", dst)
        print(f"shard {k}: {len(sel)} of {n} strips replaced by metal strips", flush=True)
        del d, x
    out = dict(base, name=a.name, metal=dict(lot=os.path.basename(a.metal), share=a.share, seed=a.seed,
                                            strips_used=used, metal_strips=int(len(my))))
    json.dump(out, open(os.path.join(a.out_dir, f"{a.name}_mix.json"), "w"), indent=1)
    ev = os.path.join(a.out_dir, "eval.npz")
    if not os.path.exists(ev):
        os.symlink(os.path.relpath(os.path.join(a.base_dir, "eval.npz"), a.out_dir), ev)
    print("MIX_DONE", a.name, used, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("strips", help="ink strips of the stamped words of rendered plates")
    s.add_argument("plates")
    s.add_argument("out")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--num-share", type=float, default=0.3)
    s.add_argument("--hodl-cap", type=float, default=0.2)
    f = sub.add_parser("filter", help="drop strips with an illegible letter")
    f.add_argument("inputs", nargs="+")
    f.add_argument("out")
    f.add_argument("--ratio", type=float, default=0.5)
    f.add_argument("--min-signal", type=float, default=75)
    m = sub.add_parser("mix", help="shards of a mixture with a share of metal strips")
    for k in ("base_dir", "base_name", "metal"):
        m.add_argument(k)
    m.add_argument("share", type=float)
    m.add_argument("out_dir")
    m.add_argument("name")
    m.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    {"strips": strips, "filter": filter_, "mix": mix}[a.command](a)


if __name__ == "__main__":
    main()
