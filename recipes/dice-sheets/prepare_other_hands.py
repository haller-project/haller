"""Handwritten digits of four public collections other than NIST, in the layout the generator reads (the one of
prepare_nist.py), so that the same pages, pen and camera can be written by other hands.

    python recipes/dice-sheets/prepare_other_hands.py fetch  RAW_DIR [--source NAME ...] [--mirror DIR] [--offline]
    python recipes/dice-sheets/prepare_other_hands.py import RAW_DIR OUT_DIR [--source NAME ...] [--processes 4]
    python recipes/dice-sheets/prepare_other_hands.py config OUT.json [--config config/default.json]

fetch downloads each collection from its original address and checks its SHA-256; nothing is redistributed here.
import writes OUT_DIR/nist/{glyphs.npy, meta.npz}: N x 112 x 112 uint8, white ink on black, top-left aligned; chars,
widths, heights, writer_num, source; and the writer lists writers_<source>_{train,held}.txt, writers_train.txt (training
writers of hwd, digilets and pendigits) and writers_heldout.txt. The folder is named nist because it takes the place of
that folder of the assets. A writer is held out when md5("source:writer") / 2^128 < 0.25; uji is held out whole, as a
collection never seen in training.
config writes a copy of a configuration without the keys that hold indices of the NIST samples (nist_screen,
nist_letters), with nist_only: every sheet is written by the writers of the list.

Sources (see NOTICE.md of the repository for the citations and terms):
  hwd        HWD+ (Beaulac and Rosenthal): 97 writers, 14 samples per digit, paper scans; 3.4 GB; no license stated
  digilets   DigiLeTs: pen strokes, the 77 complete writers, 5 samples per digit; no license stated
  pendigits  UCI 81: pen strokes, 44 writers, about 25 samples per digit; CC BY 4.0
  uji        UCI 177, UJI Pen Characters version 2: pen strokes, 60 writers, 2 samples per digit; CC BY 4.0
Pen strokes are smoothed and drawn with a round pen; the generator reduces every digit to its skeleton and draws it
again with its own pen, as it does for the NIST scans.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
SIZE = 112
PEN = 0.09     # stroke width over glyph height of the drawn strokes
BASE = dict(hwd=20000, digilets=30000, pendigits=40000, uji=50000)
TRAIN = ("hwd", "digilets", "pendigits")
DRIVE = "https://drive.usercontent.google.com/download?id=%s&export=download&confirm=t"
COMMIT = "477ca92bac3325eae420f54a8b3b1a2284a6484f"
FILES = dict(   # source -> [(file name, URL, SHA-256)]
    hwd=[("images500.npy", DRIVE % "1CInd1YOC0lsEq4_q089SVb7PkhxtrwyE", "89af56afaf9d2b642c25c839d8255bfd434a1a831aaedfa4bb73efd7b4c66c05"),
         ("WriterInfo.npy", DRIVE % "1xAy5eAdM0mRTjlrmo1PIMqTp4DUCJpY0", "9cfcc255ddbfd71a442fb1129355381ffa4b0102a94642c4c8bdd079a725cf00")],
    digilets=[(f"DigiLeTs-{COMMIT}.tar.gz", f"https://codeload.github.com/CognitiveModeling/DigiLeTs/tar.gz/{COMMIT}",
               "727dddcbe238f77c7420972e153573d7ad19001679a96ae74c6d4e8291b4f5bc")],
    pendigits=[("pendigits.zip", "https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip",
                "1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64")],
    uji=[("ujipenchars2.txt", "https://archive.ics.uci.edu/ml/machine-learning-databases/uji-penchars/version2/ujipenchars2.txt",
          "cc56f72f8477e763dd06a44746ba05a679e9232468aac93b3a7aad46a0300d61")])


def cmd_fetch(a):
    from haller import sources
    for s in a.source:
        d = os.path.join(a.raw, s)
        for name, url, sha in FILES[s]:
            print(s, sources.fetch(url, sha, os.path.join(d, name), s, "1", a.mirror, a.offline), flush=True)
        if s == "digilets" and not os.path.isdir(os.path.join(d, "repo")):
            with tarfile.open(os.path.join(d, FILES[s][0][0])) as t:
                top = f"DigiLeTs-{COMMIT}/"
                keep = [m for m in t.getmembers() if m.isfile() and m.name.startswith(top + "data/raw/complete/")]
                for m in keep:
                    m.name = m.name[len(top):]
                t.extractall(os.path.join(d, "repo"), members=keep, filter="data")
        if s == "pendigits" and not os.path.isdir(os.path.join(d, "x")):
            with zipfile.ZipFile(os.path.join(d, FILES[s][0][0])) as z:
                z.extractall(os.path.join(d, "x"), [n for n in z.namelist() if n.startswith("pendigits-orig.") and n.endswith(".Z")])
            for p in glob.glob(os.path.join(d, "x", "*.Z")):   # Unix compress format
                subprocess.run(["gzip", "-d", p], check=True)


def fit(mask):
    """Mask (uint8, white ink) cut to its ink, longer side SIZE."""
    import cv2
    ys, xs = np.nonzero(mask > 50)
    if len(ys) == 0:
        return None
    g = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = SIZE / max(g.shape)
    return cv2.resize(g, (max(2, min(SIZE, round(g.shape[1] * s))), max(2, min(SIZE, round(g.shape[0] * s)))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def clean(g):
    """Paper scan (white ink on black) without its specks: ink components smaller than 1.5 % of the largest one are erased (scan dust, printed
    cell lines at the border; the detached bar of a 5 is larger)."""
    import cv2
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate((g > 70).astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8)
    if n < 2:
        return g
    ar = st[1:, cv2.CC_STAT_AREA]
    H, W = g.shape
    ok = [False]
    for (x, y, w, h, a) in st[1:]:
        line = min(w, h) <= 12 and (x == 0 or y == 0 or x + w == W or y + h == H) and a < 0.5 * ar.max()
        ok.append(a >= 0.015 * ar.max() and not line)
    return np.where(np.array(ok)[lab], g, 0).astype(np.uint8)


def smooth(p):
    """Centripetal Catmull-Rom curve through the pen points (repeated points removed), 8 points per interval."""
    p = p[np.r_[True, np.abs(np.diff(p, axis=0)).sum(1) > 0]]
    if len(p) < 3:
        return p
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out, u = [], np.linspace(0, 1, 8, endpoint=False)[:, None]
    for a, b, c, d in zip(q[:-3], q[1:-2], q[2:-1], q[3:]):
        t1 = max(1e-6, np.hypot(*(b - a)) ** 0.5)
        t2 = t1 + max(1e-6, np.hypot(*(c - b)) ** 0.5)
        t3 = t2 + max(1e-6, np.hypot(*(d - c)) ** 0.5)
        t = t1 + u * (t2 - t1)
        e1, e2, e3 = a * (t1 - t) / t1 + b * t / t1, b * (t2 - t) / (t2 - t1) + c * (t - t1) / (t2 - t1), c * (t3 - t) / (t3 - t2) + d * (t - t2) / (t3 - t2)
        f1, f2 = e1 * (t2 - t) / t2 + e2 * t / t2, e2 * (t3 - t) / (t3 - t1) + e3 * (t - t1) / (t3 - t1)
        out.append(f1 * (t2 - t) / (t2 - t1) + f2 * (t - t1) / (t2 - t1))
    return np.vstack(out + [p[-1:]])


def draw(strokes, jitter=0.0):
    """Strokes (lists of points, y down) -> mask of longer side SIZE. jitter: tablet quantisation (units of the points) removed by a
    three-point mean of the inner points."""
    import cv2
    S = []
    for s in strokes:
        s = np.asarray(s, np.float64)
        if jitter and len(s) > 4:
            s = s.copy()
            s[1:-1] = (s[:-2] + 2 * s[1:-1] + s[2:]) / 4
        S.append(smooth(s))
    P = np.vstack(S)
    lo, ext = P.min(0), max(np.ptp(P, axis=0).max(), 1e-6)
    f, w = 4, PEN * SIZE
    k = (SIZE - w) / ext * f
    im = np.zeros((int(np.ptp(P[:, 1]) * k + 2 * w * f) + 8, int(np.ptp(P[:, 0]) * k + 2 * w * f) + 8), np.uint8)
    for s in S:
        q = np.round((s - lo) * k + w * f).astype(np.int32)
        cv2.polylines(im, [q.reshape(-1, 1, 2)], False, 255, max(1, int(round(w * f))))
        for x, y in (q[0], q[-1]):
            cv2.circle(im, (int(x), int(y)), int(round(w * f / 2)), 255, -1)
    return fit(im)


def read_hwd(d):
    X, info = np.load(os.path.join(d, "images500.npy"), mmap_mode="r"), np.load(os.path.join(d, "WriterInfo.npy"))
    for k in range(len(info)):
        yield int(info[k, 0]), int(info[k, 1]), 255 - np.asarray(X[k]).reshape(500, 500).astype(np.uint8), None


def read_digilets(d):
    for p in sorted(glob.glob(os.path.join(d, "repo/data/raw/complete/*"))):
        if p.endswith("_info"):
            continue
        L = open(p).read().split("\n")
        for a, b in zip(L[0::2], L[1::2]):
            c = np.flatnonzero(np.array(b.split(), float) > 0.5)
            if len(c) != 1 or c[0] > 9:
                continue
            v = np.array(a.split(), float).reshape(-1, 5)
            v = v[(v[:, 2] > 0) | (v[:, 3] > 0.5)]     # pressure 0 without a pen-down: pen button in the air (README of the source)
            cut = np.flatnonzero(v[:, 3] > 0.5)
            st = [s[:, :2] * [1, -1] for s in np.split(v, cut) if len(s)]     # y axis of the source points up
            yield int(c[0]), int(os.path.basename(p)[:3]), st, 1


def read_pendigits(d):
    for part, off in (("tra", 0), ("tes", 100)):
        for s in open(os.path.join(d, f"x/pendigits-orig.{part}"), errors="replace").read().split(".SEGMENT DIGIT")[1:]:
            dig, wr = int(re.search(r'"(\d)"', s).group(1)), int(re.search(r"\.COMMENT\s+\d+\s+(\d+)", s).group(1))
            st = [np.array(b.split(".PEN_UP")[0].split(), float).reshape(-1, 2) * [1, -1] for b in s.split(".PEN_DOWN")[1:]]
            st = [t for t in st if len(t)]
            yield dig, off + wr, st, 0


def read_uji(d):
    ids = {}
    for s in open(os.path.join(d, "ujipenchars2.txt"), encoding="utf-8").read().split("\nWORD ")[1:]:
        ch, name = s.split("\n", 1)[0].split()[:2]
        if ch not in "0123456789":
            continue
        w = ids.setdefault(name.rsplit("-", 1)[0], len(ids) + 1)
        st = [np.array(p.split(), float).reshape(-1, 2) for p in re.findall(r"POINTS\s+\d+\s+#\s+([-\d ]+)", s)]
        yield int(ch), w, st, 0


READ = dict(hwd=read_hwd, digilets=read_digilets, pendigits=read_pendigits, uji=read_uji)


def render(item):
    """(digit, writer, mask): item = digit, writer, scan or strokes, smoothing (None: scan)."""
    dig, wr, x, jitter = item
    return dig, wr, (fit(clean(x) if x.shape[0] > 100 else x) if jitter is None else draw(x, jitter)) if len(x) else None


def cmd_import(a):
    from multiprocessing import Pool
    G, C, W, H, N, SRC = [], [], [], [], [], []
    with Pool(a.processes) as pool:
        for name in a.source:
            for dig, wr, g in pool.imap(render, READ[name](os.path.join(a.raw, name)), chunksize=32):
                if g is None:
                    continue
                b = np.zeros((SIZE, SIZE), np.uint8)
                b[:g.shape[0], :g.shape[1]] = g
                G.append(b)
                C.append(str(dig))
                W.append(g.shape[1])
                H.append(g.shape[0])
                N.append(BASE[name] + wr)
                SRC.append(name)
            m = np.array(SRC) == name
            print(name, int(m.sum()), "digits,", len(set(np.array(N)[m])), "writers", flush=True)
    out = os.path.join(a.out, "nist")
    os.makedirs(out, exist_ok=True)
    G, N, SRC = np.stack(G), np.array(N, np.int64), np.array(SRC)
    np.save(os.path.join(out, "glyphs.npy"), G)
    np.savez(os.path.join(out, "meta.npz"), chars=np.array(C), widths=np.array(W), heights=np.array(H), writer_num=N, source=SRC)
    lists = {"writers_train.txt": [], "writers_heldout.txt": []}
    for s in a.source:
        ws = sorted(set(N[SRC == s].tolist()))
        held = [w for w in ws if s not in TRAIN or int(hashlib.md5(f"{s}:{w - BASE[s]}".encode()).hexdigest(), 16) / 2 ** 128 < 0.25]
        train = [w for w in ws if w not in held]
        lists[f"writers_{s}_train.txt"], lists[f"writers_{s}_held.txt"] = train, held
        lists["writers_train.txt"] += train
        lists["writers_heldout.txt"] += held
        print(s, "training writers", len(train), "held out", len(held))
    for name, v in lists.items():
        with open(os.path.join(out, name), "w") as f:
            f.write("\n".join(map(str, v)))
    print("SHA-256 of the glyph array", hashlib.sha256(G.tobytes()).hexdigest())


def cmd_config(a):
    m = json.load(open(a.config))
    base = os.path.dirname(os.path.abspath(a.config))
    for k in ("nist_screen", "nist_letters"):
        m.pop(k, None)
    m["nist_only"] = True
    for d, k in ((m, "font_blocklist"), (m.get("scene_bg") or {}, "dir")):   # relative to the configuration read: made absolute
        if d.get(k) and not d[k].startswith("{"):
            d[k] = os.path.normpath(os.path.join(base, d[k]))
    with open(a.out, "w") as f:
        json.dump(m, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    i = sub.add_parser("import")
    for p in (f, i):
        p.add_argument("raw")
    i.add_argument("out")
    i.add_argument("--processes", type=int, default=4)
    for p in (f, i):
        p.add_argument("--source", nargs="+", choices=list(BASE), default=list(BASE))
    f.add_argument("--mirror", default=os.environ.get("HALLER_SOURCES_MIRROR"))
    f.add_argument("--offline", action="store_true")
    c = sub.add_parser("config")
    c.add_argument("out")
    c.add_argument("--config", default=os.path.join(HERE, "config", "default.json"))
    a = ap.parse_args()
    {"fetch": cmd_fetch, "import": cmd_import, "config": cmd_config}[a.cmd](a)


if __name__ == "__main__":
    main()
