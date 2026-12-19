"""Synthetic camera stills of handwritten dice-roll sheets and slips, with exact labels.

    python recipes/dice-sheets/generate.py stills OUT_DIR --assets ASSETS --seed S --start A --end B
    python recipes/dice-sheets/generate.py pages  OUT_DIR --assets ASSETS --seed S --start A --end B [--chunk 50]
    python recipes/dice-sheets/generate.py crops  OUT_PREFIX --assets ASSETS --seed S --start A --end B [--decoys 0.08]
        [--appear config/appear.json] [--digit-crop 0.963]

Common options: --config (default config/default.json), --writers (NIST writer list in ASSETS/nist, default
writers_train.txt; writers_heldout.txt for writers kept out of training), --print-fonts (default ASSETS/print_fonts),
--wordlist (default: the BIP39 English list of this repository).

Every still depends only on (seed, index), so a set can be generated in slices and in parallel (one process per
slice) and gives the same result.

  stills  OUT_DIR/<index>.jpg (960 x 1280 JPEG, the camera still) and OUT_DIR/<index>.json (truth, README).
  pages   detector inputs: train_<seed>_<chunk start>.npz with x (N, 384, 288) uint8 gray (the still fitted into
          288 x 384, aspect kept, padded with the median gray), t (N, 384, 288) uint8 target (255 on the central part
          of every visible roll, 0 elsewhere), meta (JSON string: one record per still with i, layout, n, writer,
          boxes in detector pixels, labels, scene).
  crops   digit-classifier crops: OUT_PREFIX_<chunk start>.npz with x (N, 32, 32) uint8 gray, y (N,) int8 class (0-9
          the written digit: 1-6 are rolls, 0, 7, 8, 9 decoys written in place of some rolls; 10 "not a digit"),
          meta (N, 5) int32 (index, layout number, writer kind 0 font / 1 EMNIST / 2 NIST, hard photo, bit mask of the
          appearances drawn with --appear: 1 marks, 2 struck, 4 marker, 8 faint, 16 ghost).

Rolls hidden in the scene (under a thumb or an object) and rolls whose centre lies outside the still are left out of
the targets and the crops. A chunk file that already exists is skipped, so a killed run resumes.
"""
import argparse
import io
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "generator"))
import card     # noqa: E402
import appearance   # noqa: E402
import crops as cropmod   # noqa: E402
import model as rmodel    # noqa: E402
import sheets   # noqa: E402

PATH_KEYS = ("font_blocklist", "nist_screen", "nist_letters")


def load_config(path, assets):
    """The configuration with its file paths resolved: {assets} is replaced by the asset directory, and relative
    paths are taken from the directory of the configuration file."""
    m = json.load(open(path))
    base = os.path.dirname(os.path.abspath(path))

    def resolve(p):
        p = p.replace("{assets}", os.path.abspath(assets))
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))

    for k in PATH_KEYS:
        if isinstance(m.get(k), str):
            m[k] = resolve(m[k])
    if isinstance(m.get("scene_bg"), dict) and "dir" in m["scene_bg"]:
        m["scene_bg"] = dict(m["scene_bg"], dir=resolve(m["scene_bg"]["dir"]))
    return m


def visible(truth, size):
    """(box, value) of the rolls visible in the still."""
    W, H = size
    hidden = set(truth["photo"].get("hidden", []))
    out = []
    for k, (r, b) in enumerate(zip(truth["rolls"], truth["photo"]["rolls"])):
        if k in hidden or b is None:
            continue
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if 0 <= cx < W and 0 <= cy < H:
            out.append((b, r["v"]))
    return out


def chunks(a):
    for i0 in range(a.start, a.end, a.chunk):
        yield i0, min(i0 + a.chunk, a.end)


def made(a, res, m, i0, i1):
    for i in range(i0, i1):
        jpg, truth = rmodel.make(a.seed, i, res, m)
        if jpg is not None:
            yield i, jpg, truth


def stills(a, res, m):
    os.makedirs(a.out, exist_ok=True)
    for i, jpg, truth in made(a, res, m, a.start, a.end):
        with open(os.path.join(a.out, f"{i:05d}.jpg"), "wb") as f:
            f.write(jpg)
        with open(os.path.join(a.out, f"{i:05d}.json"), "w") as f:
            json.dump(truth, f, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))
        print(i, truth["layout"], truth["n"], flush=True)


def pages(a, res, m):
    os.makedirs(a.out, exist_ok=True)
    for i0, i1 in chunks(a):
        path = os.path.join(a.out, f"train_{a.seed}_{i0:05d}.npz")
        if os.path.exists(path):
            continue
        xs, ts, meta = [], [], []
        for i, jpg, truth in made(a, res, m, i0, i1):
            gray = Image.open(io.BytesIO(jpg)).convert("L")
            canvas, s, ox, oy = sheets.detector_input(gray)
            boxes = [b for b, _ in visible(truth, gray.size)]
            xs.append(canvas)
            ts.append(sheets.kernel_map(boxes, s, ox, oy, narrow=True, fine=True))
            det = [[round(v * s + o, 1) for v, o in zip(b, (ox, oy, ox, oy))] for b in boxes]
            meta.append(dict(i=i, layout=truth["layout"], n=truth["n"], writer=truth["writer"]["kind"], boxes=det,
                             labels=[], scene=truth["photo"].get("scene", "bg")))
        np.savez_compressed(path + ".tmp.npz", x=np.stack(xs), t=np.stack(ts), meta=np.array(json.dumps(meta)))
        os.replace(path + ".tmp.npz", path)
        print("wrote", path, len(xs), flush=True)


def crops(a, res, m):
    res = dict(res, decoys=a.decoys)
    app = json.load(open(a.appear)) if a.appear else None
    base = a.out[:-4] if a.out.endswith(".npz") else a.out
    os.makedirs(os.path.dirname(base) or ".", exist_ok=True)
    for i0, i1 in chunks(a):
        path = f"{base}_{i0:05d}.npz"
        if os.path.exists(path):
            continue
        X, Y, M = [], [], []
        for i, jpg, truth in made(a, res, m, i0, i1):
            gray = Image.open(io.BytesIO(jpg)).convert("L")
            rng = np.random.default_rng([a.seed, i, 7801])
            vis = visible(truth, gray.size)
            if not vis:
                continue
            g = np.asarray(gray, np.uint8)
            boxes, vals, marks, done = [b for b, _ in vis], [v for _, v in vis], [], 0
            if app:   # appearances added to the still (appearance.py), own random stream
                g, vals, marks, done = appearance.apply(g, boxes, vals, np.random.default_rng([a.seed, i, 7802]), app)
            xs, ys, _ = cropmod.sheet_crops(g, boxes, vals, [], [], rng, digit=a.digit_crop is not None,
                                            ratio=a.digit_crop or 1.0, marks=marks)
            X += xs
            Y += ys
            lay = sheets.LAYOUTS.index(truth["layout"]) if truth["layout"] in sheets.LAYOUTS else len(sheets.LAYOUTS)
            M += [[i, lay, ["font", "emnist", "nist"].index(truth["writer"]["kind"]),
                   int(bool(truth["photo"].get("hard"))), done]] * len(xs)
        np.savez_compressed(path + ".tmp.npz", x=np.stack(X), y=np.array(Y, np.int8), meta=np.array(M, np.int32))
        os.replace(path + ".tmp.npz", path)
        print("wrote", path, len(X), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("stills", "pages", "crops"))
    ap.add_argument("out")
    ap.add_argument("--assets", required=True, help="asset directory (README, step 1)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--config", default=os.path.join(HERE, "config", "default.json"))
    ap.add_argument("--writers", default="writers_train.txt", help="NIST writer list in ASSETS/nist")
    ap.add_argument("--print-fonts", help="print font directory of fetch_print_fonts.py (default ASSETS/print_fonts)")
    ap.add_argument("--wordlist", default=os.path.join(HERE, "..", "..", "data", "bip39_english.txt"))
    ap.add_argument("--decoys", type=float, default=0.08, help="crops: share of rolls written as 0, 7, 8 or 9")
    ap.add_argument("--chunk", type=int, default=50, help="pages, crops: stills per output file")
    ap.add_argument("--appear", help="crops: appearance configuration (config/appear.json): separators between "
                    "rolls, struck rolls, marker, faint pencil, video ghosting")
    ap.add_argument("--digit-crop", type=float, help="crops: cut centred on the digit's ink and scaled to its height "
                    "(value: ink height over roll height, 0.963 for config/default.json)")
    a = ap.parse_args()
    pf = a.print_fonts or os.path.join(a.assets, "print_fonts")
    card.PRINT_FONTS[:] = [os.path.join(pf, f) for f in card.PRINT_FONT_FILES]
    missing = [p for p in card.PRINT_FONTS if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"missing print fonts: {missing} (fetch_print_fonts.py)")
    m = load_config(a.config, a.assets)
    res = rmodel.resources(os.path.join(a.assets, "fonts"), os.path.join(a.assets, "EMNIST.npz"), a.wordlist,
                           os.path.join(a.assets, "nist"), a.writers)
    res["fp"] = a.cmd == "stills"   # BIP32 fingerprint of the mnemonic in the truth of the stills only
    {"stills": stills, "pages": pages, "crops": crops}[a.cmd](a, res, m)


if __name__ == "__main__":
    main()
