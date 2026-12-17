"""
Synthetic strips of the Haller-2 reader: lines of a seed backup (a word, a
numbered word, a fingerprint, a check code) written by a hand, photographed
and normalized by haller.synth.Synthesizer (vocabulary, case, neighbors above
and below, paper, ink, light, ruling, blur, noise, JPEG, SeedSigner's
normalization, legibility check). Only the hand that writes changes from one
lot to another:

  fonts-emnist   the hands of Haller-1: handwriting fonts (65 %) or EMNIST letters (35 %)
  nist           letters of one NIST SD19 writer per word (haller.nist)
  composed       handwriting fonts composed letter by letter and re-traced with a pen (haller.composed)
  real-capitals  capitals isolated from real handwritten words (haller.real_capitals build)

Grammars (haller.synth): multitask (a word alone, a word after its line
number, or a fingerprint), words (words alone), code (lines of the Word
Check Code: 6 letters, optional label).

    python -m haller.strips generate OUT.npz N SEED --hand HAND --grammar GRAMMAR --processes K
        --fonts FONTS --emnist EMNIST.npz [--nist nist.npz] [--lower-share P] [--styles upper:P,lower:P,cursive:P]
        [--real-capitals DIR --excluded-glyphs FILE]
    python -m haller.strips digest LOT.npz [...]      # content digest of the strips (x, w, y)

The N strips are split between K processes (the first N % K processes write
one more); process i draws from the seed SEED * 1000 + i and its strips follow
those of process i - 1. The same N, SEED and K give the same lot, other values
of K another one. At most W of the K processes run at the same time
(--workers W, default: the number of CPU cores); W does not change the lot. After generation, the strips out of their plausible ranges
are removed (haller.variety; --no-filter keeps them).

Output: x (N, 32, 256) uint8 ink maps, w widths, y labels, hand, image (id of a group
of 12 strips, for the held-out part of haller.mix), keep, alignment, holdout;
OUT.variety.jsonl: the values drawn for every strip (haller.variety).

Versions: the published lots were generated with Python 3.14.0, numpy 2.5.5,
scipy 1.18.1, scikit-image 0.26.0, Pillow 13.0.0, embit 0.8.0, and the
preprocessing of SeedSigner (seedsigner.helpers.handwriting.preprocess) of the
commit ee63ab3 of the SeedSigner fork.
"""
import argparse
import hashlib
import json
import os
import time
from multiprocessing import get_context

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from PIL import ImageFont

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
HANDS = ("fonts-emnist", "nist", "composed", "real-capitals")
GRAMMARS = ("multitask", "words", "code")
COMPOSED_HANDS = 300      # hands of the composed-font pool of a process (each one is a full page draw)
STRIP_WIDTH = 256

_STATE = {}


def basic_text_layout():
    """Sets Pillow's basic layout engine for every font loaded afterwards. The published lots were generated
    where Pillow had no Raqm layout (libfribidi absent), and the advance and placement of letters differ between
    the two engines."""
    ImageFont.core.HAVE_RAQM = False


def parse_styles(text):
    if not text:
        from .composed import DEFAULT_STYLES
        return DEFAULT_STYLES
    return tuple((p.split(":")[0], float(p.split(":")[1])) for p in text.split(","))


def _setup(a):
    """State shared by the processes, built before they are forked (no random draw)."""
    from .synth import EmnistLetters, Vocabulary, list_fonts
    basic_text_layout()
    voc = Vocabulary.load(os.path.join(DATA, "bip39_english.txt"), os.path.join(DATA, "other_words.txt"))
    _STATE.update(a=a, voc=voc, fonts=list_fonts(a.fonts), emnist=EmnistLetters(a.emnist), styles=parse_styles(a.styles))
    if a.hand == "composed":
        from .composed import font_lists, load_tables
        cursive = set(open(os.path.join(DATA, "cursive_fonts.txt")).read().split())
        _STATE.update(page_fonts=font_lists(a.fonts, cursive), tables=load_tables(), wordlist=voc.bip39)
    if a.hand == "nist":
        from . import nist
        nist._NIST[a.nist] = nist.Nist(a.nist)
    if a.hand == "real-capitals":
        from .real_capitals import Bank
        _STATE["bank"] = Bank(a.real_capitals, a.nist, a.excluded_glyphs)


class Hands:
    """Hands of one process (the composed-font pool grows as strips are written)."""

    def __init__(self, synth):
        self.synth = synth
        self.pool = []

    def __call__(self, size, rng):
        a = _STATE["a"]
        if a.hand == "fonts-emnist":
            from .synth import Synthesizer
            return Synthesizer.hand(self.synth, size, rng)
        if a.hand == "nist":
            from .nist import NistHand
            return NistHand.random(a.nist, size, rng)
        if a.hand == "real-capitals":
            from .real_capitals import RealCapitalsHand
            return RealCapitalsHand(_STATE["bank"], int(size), rng)
        from .composed import ComposedHand
        if len(self.pool) < COMPOSED_HANDS:
            styles = _STATE["styles"]
            p = np.array([s[1] for s in styles], float)
            style = styles[int(rng.choice(len(p), p=p / p.sum()))][0]
            self.pool.append(ComposedHand(style, rng, _STATE["page_fonts"], _STATE["tables"], _STATE["wordlist"]))
        h = self.pool[int(rng.integers(len(self.pool)))]
        h.size = int(size)
        return h


def work(args):
    n, seed = args
    from . import synth as S
    from .variety import record
    a = _STATE["a"]
    synth = S.Synthesizer(_STATE["voc"], _STATE["fonts"], _STATE["emnist"], lower_share=a.lower_share,
                          grammar=a.grammar)
    synth.hand = Hands(synth)
    rng = np.random.default_rng(seed)
    S.TRACE = {}
    xs, ws, ys, journal = [], [], [], []
    t0, attempts = time.time(), 0
    while len(ys) < n:
        attempts += 1
        try:
            rng.choice(1, p=np.array([1.0]))      # choice of the hand of the strip (a single hand per lot)
            s = synth.sample(rng)
        except (OSError, ValueError, IndexError):
            continue
        if s is None:
            continue
        x = np.zeros((32, STRIP_WIDTH), np.uint8)
        x[:, :s[0].shape[1]] = s[0][:, :STRIP_WIDTH]
        xs.append(x)
        ws.append(min(STRIP_WIDTH, s[0].shape[1]))
        ys.append(s[1])
        trace = dict(S.TRACE)
        trace.setdefault("glued_number", False)
        trace.setdefault("tight_crop", False)
        journal.append(record(trace, s[1], a.hand))
    return np.stack(xs), np.array(ws, np.int16), ys, journal, time.time() - t0, attempts


def generate(a):
    _setup(a)
    k = a.processes
    parts = [a.n // k + (1 if i < a.n % k else 0) for i in range(k)]
    t0 = time.time()
    # Each of the K random streams runs in a fresh process forked from this one (maxtasksperchild=1), so the lot does
    # not depend on how many streams run at the same time (--workers).
    workers = min(k, a.workers or os.cpu_count() or 1)
    with get_context("fork").Pool(workers, maxtasksperchild=1) as pool:
        res = pool.map(work, [(parts[i], a.seed * 1000 + i) for i in range(k)], chunksize=1)
    x = np.concatenate([r[0] for r in res])
    w = np.concatenate([r[1] for r in res])
    y = np.array([v for r in res for v in r[2]])
    n = len(y)
    np.savez(a.out, x=x, w=w, y=y, hand=np.array([a.hand] * n), image=np.array([f"{a.seed}-{i // 12}" for i in range(n)]),
             keep=np.ones(n, bool), alignment=np.array(["position"] * n), holdout=np.array("image"))
    with open(a.out + ".variety.jsonl", "w") as f:
        for r in res:
            for line in r[3]:
                f.write(json.dumps(line) + "\n")
    removed = 0
    if not a.no_filter:
        from .variety import filter_lot
        removed = filter_lot(a.out)
    took = time.time() - t0
    print(f"{n} strips, {took:.0f} s on {k} processes ({sum(r[4] for r in res) / n * 1000:.1f} ms CPU per strip, "
          f"{sum(r[5] for r in res)} attempts); {removed} out of range removed", flush=True)


def digest(path):
    """SHA-256 of the strips of a lot: for x, w and y, in this order, the name, dtype, shape and bytes (C order)."""
    h = hashlib.sha256()
    with np.load(path) as d:
        for name in ("w", "x", "y"):
            v = np.ascontiguousarray(d[name])
            h.update(f"{name}|{v.dtype.str}|{v.shape}|".encode())
            h.update(v.tobytes())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description="synthetic strips of the Haller-2 reader")
    sp = p.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("generate")
    g.add_argument("out")
    g.add_argument("n", type=int)
    g.add_argument("seed", type=int)
    g.add_argument("--hand", required=True, choices=HANDS)
    g.add_argument("--grammar", required=True, choices=GRAMMARS)
    g.add_argument("--processes", type=int, required=True,
                   help="number of random streams, one per process (part of the recipe of a lot)")
    g.add_argument("--workers", type=int,
                   help="processes running at the same time (default: the number of CPU cores, at most --processes); "
                        "does not change the lot, only the memory and the time")
    g.add_argument("--fonts", required=True, help="directory of the 287 fonts of haller.fonts")
    g.add_argument("--emnist", required=True, help="EMNIST.npz of haller.emnist")
    g.add_argument("--nist", help="nist.npz of haller.nist (hands nist and real-capitals)")
    g.add_argument("--lower-share", type=float, default=0.35, help="share of the texts written in lowercase")
    g.add_argument("--styles", help="composed hand: shares of the styles upper, lower, cursive")
    g.add_argument("--real-capitals", help="real-capitals.npz of haller.real_capitals build (or its directory)")
    g.add_argument("--excluded-glyphs", help="glyphs left out of the real capitals (haller.glyph_filter)")
    g.add_argument("--no-filter", action="store_true", help="keep the strips out of their plausible ranges")
    d = sp.add_parser("digest")
    d.add_argument("lots", nargs="+")
    a = p.parse_args()
    if a.cmd == "digest":
        for path in a.lots:
            print(f"{digest(path)}  {os.path.basename(path)}", flush=True)
        return
    if a.hand in ("nist",) and not a.nist:
        p.error("--nist is required for this hand")
    if a.hand == "real-capitals" and not a.real_capitals:
        p.error("--real-capitals is required for this hand")
    generate(a)


if __name__ == "__main__":
    main()
