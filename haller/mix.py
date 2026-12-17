"""
Training mixtures of the multitask reader: strips drawn from several lots in
fixed shares, written as training shards, then trained on by haller.train.

    python -m haller.mix prepare MIXTURE.txt --lots DIR --out D [--names A,B]
                                 [--shards K] [--group G] [--eval-from A,B,...]
        For every line of MIXTURE.txt, the strips of D/NAME_train_KK.npz
        (K shards, consecutive slices of one shuffled draw) and D/NAME_mix.json
        (strips drawn per lot). Also D/eval.npz, the simulated evaluation set
        (strips held out from the lots of --eval-from), if it does not exist.
    python -m haller.mix haller1 --cursive C1.npz ... C8.npz --emuru DIR --gnhk GNHK_F.npz --out LOTS
        The lots cursive, emuru and gnhk from the files of the Haller-1 recipe (cursive shards c1-c8,
        published Emuru strips, filtered GNHK crops): same strips, lot fields added; the held-out images are
        groups of 10 consecutive strips (cursive, Emuru training strips), Emuru styles, or GNHK pages.
    python -m haller.mix train NAME --out D [--val VAL.npz] -- OPTIONS
        haller.train on the shards of NAME (with --eval D/eval.npz), then the
        int16 weights NAME_q.npz (haller.quantize, calibration on 3 000 strips
        of the first shard, seed 1) and NAME.json with the curve per epoch.

Line of MIXTURE.txt (# starts a comment):

    NAME SEED EPOCHS N LOT:SHARE [LOT:SHARE ...] [-- OPTIONS]

LOT is the file DIR/LOT.npz; "A+B+C:SHARE" splits SHARE between the lots A, B
and C in proportion to their training strips. Shares are normalized to 1.
OPTIONS are options of haller.train for this line only (for instance
--schedule wsd, --init, --freeze-bn).

Lot files: x (N, 32, 256) uint8 ink maps, w widths, y labels, image (id of the
source image), keep (strip usable), optional alignment, and holdout:
- "image": a synthetic or generated lot. The strips of 20 % of the images
  (sha256 of "img:ID" modulo 10 below 2) are held out for the simulated
  evaluation; only strips whose alignment is "position" are used.
- "none": a lot of real words. Every kept strip goes to training (the real
  validation hands are removed from these lots beforehand).

Draw (fixed by SEED): a lot smaller than its share is taken whole as many
times as needed, the rest drawn without replacement; all drawn strips are
then shuffled. The draw only depends on the line and on the lot files, not on
--shards or --group: shards are consecutive slices of the same shuffled
strips. Memory: one lot and G shards at a time (G x N / K strips of 8 KiB);
lots are read again for every group of shards.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile

import numpy as np


def h10(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest(), 16) % 10


def read_mixture(path: str, names=None, without=()) -> list:
    """Lines of a mixture file; lots of `without` are left out and the other shares scaled up (suffix -without-LOT
    added to the names)."""
    lines = []
    for raw in open(path):
        t = raw.split("#", 1)[0].split()
        if not t:
            continue
        name, seed, epochs, n = t[0], int(t[1]), int(t[2]), int(t[3])
        if names and name not in names:
            continue
        shares, options = [], []
        for k, tok in enumerate(t[4:]):
            if tok == "--":
                options = t[4 + k + 1:]
                break
            lot, share = tok.rsplit(":", 1)
            shares.append((lot, float(share)))
        total = sum(s for _, s in shares)
        if abs(total - 1) > 1e-4:
            raise SystemExit(f"{name}: shares sum to {total}, not 1")
        dropped = [l for l in without if any(l in spec.split("+") for spec, _ in shares)]
        if dropped:
            for l in dropped:
                if any(l in spec.split("+") and spec != l for spec, _ in shares):
                    raise SystemExit(f"{name}: {l} shares its part with other lots")
            shares = [(l, s) for l, s in shares if l not in dropped]
            total = sum(s for _, s in shares)
            name += "".join(f"-without-{l}" for l in dropped)
        lines.append(dict(name=name, seed=seed, epochs=epochs, n=n, shares=[(l, s / total) for l, s in shares],
                          options=options))
    return lines


def lot_meta(directory: str, lot: str) -> dict:
    """Every field of a lot but the ink maps; `train` (indices of the training strips) and `held` (held-out
    strips, for the simulated evaluation)."""
    path = os.path.join(directory, lot + ".npz")
    with np.load(path) as z:
        d = {k: z[k] for k in z.files if k != "x"}
    keep = d["keep"].astype(bool)
    holdout = str(d["holdout"])
    if holdout == "image":
        if "alignment" in d:
            keep &= d["alignment"] == "position"
        held = np.array([h10("img:" + str(i)) < 2 for i in d["image"]])
        d["held"] = held & keep
        keep &= ~held
    elif holdout == "none":
        d["held"] = np.zeros(len(keep), bool)
    else:
        raise SystemExit(f"{path}: unknown holdout {holdout!r}")
    d["train"] = np.nonzero(keep)[0]
    d["path"] = path
    return d


def ink_maps(path: str) -> np.ndarray:
    """x of a lot file: a memory map when the member is stored, read whole when it is compressed."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo("x.npy")
        if info.compress_type == zipfile.ZIP_STORED:
            with open(path, "rb") as f:
                f.seek(info.header_offset)
                head = f.read(30)
                start = info.header_offset + 30 + int.from_bytes(head[26:28], "little") \
                    + int.from_bytes(head[28:30], "little")
                f.seek(start)
                version = np.lib.format.read_magic(f)
                read = np.lib.format.read_array_header_1_0 if version == (1, 0) \
                    else np.lib.format.read_array_header_2_0
                shape, fortran, dtype = read(f)
                offset = f.tell()
            return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape,
                             order="F" if fortran else "C")
    with np.load(path) as z:
        return z["x"]


def draw(line: dict, meta: dict) -> tuple:
    """(lot of each strip, index in its lot), in the shuffled order of the mixture, and the strips drawn per lot."""
    rng = np.random.default_rng(line["seed"])
    shares = []
    for spec, share in line["shares"]:      # A+B: share split in proportion to the training strips
        group = spec.split("+")
        total = sum(len(meta[b]["train"]) for b in group)
        shares += [(b, share * len(meta[b]["train"]) / total) for b in group]
    lots, idxs, info = [], [], {}
    for k, (lot, share) in enumerate(shares):
        tk = meta[lot]["train"]
        nk = int(round(line["n"] * share))
        times, rest = divmod(nk, len(tk))
        idx = np.sort(np.concatenate([tk] * times + [rng.choice(tk, rest, replace=False)]))
        lots.append(np.full(len(idx), k, np.int32))
        idxs.append(idx)
        info[lot] = dict(share=share, strips=int(nk), distinct=int(len(np.unique(idx))), available=int(len(tk)),
                         repeat=round(nk / max(len(tk), 1), 2))
    lots, idxs = np.concatenate(lots), np.concatenate(idxs)
    perm = rng.permutation(len(idxs))
    return [s for s, _ in shares], lots[perm], idxs[perm], info


def write_eval(out: str, directory: str, meta: dict, names: list, total: int = 4000):
    xs, ws, ys = [], [], []
    for lot in names:
        iv = np.nonzero(meta[lot]["held"])[0][:total // len(names)]
        xs.append(np.asarray(ink_maps(meta[lot]["path"])[iv])); ws.append(meta[lot]["w"][iv])
        ys.append(meta[lot]["y"][iv])
    np.savez(out, x=np.concatenate(xs), w=np.concatenate(ws), y=np.concatenate(ys))


def prepare(a):
    lines = read_mixture(a.mixture, set(a.names.split(",")) if a.names else None,
                         a.without.split(",") if a.without else ())
    needed = sorted({b for L in lines for s, _ in L["shares"] for b in s.split("+")})
    eval_from = a.eval_from.split(",") if a.eval_from else []
    meta = {lot: lot_meta(a.lots, lot) for lot in sorted(set(needed) | set(eval_from))}
    for lot in needed:
        print("lot", lot, len(meta[lot]["y"]), "strips,", len(meta[lot]["train"]), "for training", flush=True)
    os.makedirs(a.out, exist_ok=True)
    ev = os.path.join(a.out, "eval.npz")
    if eval_from and not os.path.exists(ev):
        write_eval(ev, a.lots, meta, eval_from)
    for L in lines:
        files = [os.path.join(a.out, f"{L['name']}_train_{k:02d}.npz") for k in range(a.shards)]
        if all(os.path.exists(f) for f in files):
            continue
        order, lot_of, idx_of, info = draw(L, meta)
        n = len(idx_of)
        bounds = [k * n // a.shards for k in range(a.shards + 1)]
        todo = [k for k in range(a.shards) if not os.path.exists(files[k])]
        for g in range(0, len(todo), a.group):
            ks = todo[g:g + a.group]
            lo, hi = bounds[ks[0]], bounds[ks[-1] + 1]
            assert ks == list(range(ks[0], ks[-1] + 1))
            x = np.empty((hi - lo, 32, 256), np.uint8)
            w = np.empty(hi - lo, np.int16)
            y = np.empty(hi - lo, object)
            for j, lot in enumerate(order):
                sel = np.nonzero(lot_of[lo:hi] == j)[0]
                if not len(sel):
                    continue
                src = idx_of[lo:hi][sel]
                o = np.argsort(src)       # ascending reads of the lot
                x[sel[o]] = ink_maps(meta[lot]["path"])[src[o]]
                w[sel] = meta[lot]["w"][src]
                y[sel] = meta[lot]["y"][src]
            for k in ks:
                s = slice(bounds[k] - lo, bounds[k + 1] - lo)
                np.savez(files[k] + ".tmp.npz", x=x[s], w=w[s], y=y[s].astype(str))
                os.replace(files[k] + ".tmp.npz", files[k])
                print("shard", files[k], bounds[k + 1] - bounds[k], "strips", flush=True)
            del x, w, y
        json.dump(dict(L, lots=info, shards=a.shards), open(os.path.join(a.out, L["name"] + "_mix.json"), "w"),
                  indent=1)
        print("prepared", L["name"], json.dumps(info), flush=True)


def write_lot(path: str, parts: list):
    d = {k: np.concatenate([p[k] for p in parts]) for k in ("x", "w", "y", "image")}
    n = len(d["y"])
    np.savez(path, **d, keep=np.ones(n, bool), alignment=np.full(n, "position"), holdout=np.array("image"))
    print(path, n, "strips,", len(np.unique(d["image"])), "images", flush=True)


def haller1(a):
    os.makedirs(a.out, exist_ok=True)
    parts = []
    for i, f in enumerate(a.cursive, 1):
        z = np.load(f)
        n = len(z["y"])
        parts.append(dict(x=z["x"], w=z["w"], y=z["y"].astype("U18"), image=np.array([f"c{i}-{j // 10}" for j in range(n)])))
    write_lot(os.path.join(a.out, "cursive.npz"), parts)
    z = np.load(os.path.join(a.emuru, "emuru_train.npz"))
    parts = [dict(x=z["x"], w=z["w"], y=z["y"].astype("U18"),
                  image=np.array([f"et-{j // 10}" for j in range(len(z["y"]))]))]
    for k in (31, 32, 33):
        z = np.load(os.path.join(a.emuru, f"emuru_c{k}.npz"))
        parts.append(dict(x=z["x"], w=z["w"], y=z["y"].astype("U18"), image=np.array([f"ec-{s}" for s in z["style"]])))
    write_lot(os.path.join(a.out, "emuru.npz"), parts)
    z = np.load(a.gnhk)
    write_lot(os.path.join(a.out, "gnhk.npz"), [dict(x=z["x"], w=z["w"], y=z["y"].astype("U18"),
                                                     image=np.array(["g-" + str(p) for p in z["page"]]))])


def train(a, extra):
    base = os.path.join(a.out, a.name)
    mix = json.load(open(base + "_mix.json"))
    shards = [os.path.join(a.out, f"{a.name}_train_{k:02d}.npz") for k in range(mix["shards"])]
    cmd = [sys.executable, "-m", "haller.train", base + ".npz", *shards, "--eval", os.path.join(a.out, "eval.npz"),
           "--epochs", str(mix["epochs"]), "--seed", str(mix["seed"]), "--eval-processes", str(a.eval_processes)] \
        + (["--val", a.val] if a.val else []) + extra + mix.get("options", [])
    with open(base + ".log", "w") as log:
        log.write(" ".join(cmd) + "\n")
        log.flush()
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"haller.train exited with {r.returncode}")
    from . import quantize
    w = dict(np.load(base + ".npz"))
    q = quantize.quantize(w, quantize.calibrate(w, quantize.calibration_inks(shards[0], 3000, 1)))
    np.savez(base + "_q.npz", **q)
    info = json.load(open(base + ".json")) if os.path.exists(base + ".json") else {}
    curve = []
    for l in open(base + ".log"):
        m = re.search(r"epoch (\d+)/\d+ .*simulated ([0-9.]+) %(?:.* val ([0-9.]+) %)?", l)
        if m:
            curve.append(dict(epoch=int(m.group(1)), simulated=float(m.group(2)),
                              val=float(m.group(3)) if m.group(3) else None))
    info.update(mixture=mix, curve=curve, options=extra)
    json.dump(info, open(base + ".json", "w"), indent=1)
    print(json.dumps(dict(name=a.name, curve=curve)))


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare")
    p.add_argument("mixture")
    p.add_argument("--lots", required=True, help="directory of the lot files")
    p.add_argument("--out", required=True)
    p.add_argument("--names", help="comma-separated names of the lines to prepare (default: all)")
    p.add_argument("--shards", type=int, default=12)
    p.add_argument("--group", type=int, default=3, help="shards built per pass over the lots (memory)")
    p.add_argument("--without", help="comma-separated lots left out of every line, the other shares scaled up; the "
                                     "names of the lines get the suffix -without-LOT")
    p.add_argument("--eval-from", help="comma-separated lots whose held-out strips make D/eval.npz")
    h = sp.add_parser("haller1")
    h.add_argument("--cursive", nargs=8, required=True, help="cursive shards c1.npz ... c8.npz, in this order")
    h.add_argument("--emuru", required=True, help="directory of emuru_train.npz and emuru_c31-33.npz")
    h.add_argument("--gnhk", required=True, help="filtered GNHK train crops (haller.filter gnhk)")
    h.add_argument("--out", required=True)
    t = sp.add_parser("train")
    t.add_argument("name")
    t.add_argument("--out", required=True)
    t.add_argument("--val", help="validation strips of real words (measurement, and trigger of the wsd decay)")
    t.add_argument("--eval-processes", type=int, default=1,
                   help="processes of the per-epoch evaluation (default 1); each one is a separate Python process "
                        "with its own copy of the evaluation strips and of the network, on top of the trainer's memory")
    a = ap.parse_args(argv)
    {"prepare": prepare, "haller1": haller1}.get(a.cmd, lambda a: train(a, extra))(a)


if __name__ == "__main__":
    main()
