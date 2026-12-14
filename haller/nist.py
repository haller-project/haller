"""
NIST Special Database 19 letters grouped by writer, for the hand "nist" of
the synthetic strips (haller.strips): all the letters of a word come from the
form of one writer.

NIST SD19, 2nd edition (Grother and Hanaoka, 2016; Standard Reference Data
distributed by NIST, not redistributed here): by_write.zip holds the
814,255 characters grouped by writer (3,597 forms, without labels);
by_class.zip holds the same images grouped by class. The label of every image
of by_write.zip is found by (CRC-32, size) in the central directories of both
archives; a key present in several classes is dropped.

    python -m haller.nist download DIR [--mirror M] [--offline]   # by_write.zip, by_class.zip (1.6 GB)
    python -m haller.nist prepare DIR [--processes 8]             # DIR/nist.npz (1.25 GB)

nist.npz: glyphs (N, 40, 40) uint8 (white ink on black, cropped and reduced
to fit 40 x 40, aspect kept), widths, heights (useful size), chars, writer
(index), writer_names (fXXXX_YY).
"""
import argparse
import io
import os
import zipfile
from multiprocessing import get_context

import numpy as np
from PIL import Image

from . import sources

SIZE = 40
VERSION = "2nd-edition"
FILES = {
    "by_write.zip": ("https://s3.amazonaws.com/nist-srd/SD19/by_write.zip",
                     "39958e28827eb0d7d54f7e4c31c6cc36689b38aa218a4fc1e810c5413e7a35b8"),
    "by_class.zip": ("https://s3.amazonaws.com/nist-srd/SD19/by_class.zip",
                     "b387d65249b2d0ed429cf81967d4c40a9d01ca2f7bb3931c6a36d825bc22d411"),
}


def download(directory, mirror=None, offline=False):
    for name, (url, digest) in FILES.items():
        sources.fetch(url, digest, os.path.join(directory, name), "nist-sd19", VERSION, mirror, offline)


def class_index(archive):
    key = {}
    for i in archive.infolist():
        p = i.filename.split("/")
        if len(p) >= 3 and i.filename.endswith(".png"):
            key.setdefault((i.CRC, i.file_size), set()).add(chr(int(p[1], 16)))
    return {k: next(iter(v)) for k, v in key.items() if len(v) == 1}


def _decode(args):
    path, names = args
    z = zipfile.ZipFile(path)
    out = []
    for n in names:
        a = 255 - np.asarray(Image.open(io.BytesIO(z.read(n))).convert("L"))     # white ink on black
        ys, xs = np.nonzero(a > 127)
        if len(xs) == 0:
            out.append(None)
            continue
        c = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        h, w = c.shape
        k = min(SIZE / h, SIZE / w, 1.0)
        g = Image.fromarray(c).resize((max(1, round(w * k)), max(1, round(h * k))), Image.BILINEAR)
        b = np.zeros((SIZE, SIZE), np.uint8)
        b[:g.height, :g.width] = np.asarray(g)
        out.append((b, g.width, g.height))
    return out


def prepare(directory, processes=8):
    by_write = zipfile.ZipFile(os.path.join(directory, "by_write.zip"))
    key = class_index(zipfile.ZipFile(os.path.join(directory, "by_class.zip")))
    names, chars, writer, writers = [], [], [], {}
    for i in by_write.infolist():
        if not i.filename.endswith(".png"):
            continue
        ch = key.get((i.CRC, i.file_size))
        if ch is None:
            continue
        names.append(i.filename)
        chars.append(ch)
        writer.append(writers.setdefault(i.filename.split("/")[2], len(writers)))
    print(f"{len(names)} labeled images, {len(writers)} writers", flush=True)
    batches = [names[k:k + 2000] for k in range(0, len(names), 2000)]
    with get_context("fork").Pool(processes) as pool:
        res = [r for p in pool.map(_decode, [(by_write.filename, b) for b in batches]) for r in p]
    ok = [k for k, r in enumerate(res) if r is not None]
    np.savez(os.path.join(directory, "nist.npz"), glyphs=np.stack([res[k][0] for k in ok]),
             widths=np.array([res[k][1] for k in ok], np.int16), heights=np.array([res[k][2] for k in ok], np.int16),
             chars=np.array([chars[k] for k in ok]), writer=np.array([writer[k] for k in ok], np.int32),
             writer_names=np.array(sorted(writers, key=writers.get)))
    print(f"{len(ok)} letters", flush=True)


class Nist:
    """Index writer -> character -> indices of a nist.npz file."""

    def __init__(self, path):
        d = np.load(path)
        self.g, self.gw, self.gh, self.c, self.s = d["glyphs"], d["widths"], d["heights"], d["chars"], d["writer"]
        self.by = {}
        for k, (s, c) in enumerate(zip(self.s.tolist(), self.c.tolist())):
            self.by.setdefault(s, {}).setdefault(c, []).append(k)
        # writers with almost the whole alphabet in both cases
        self.complete = [s for s, d in self.by.items()
                         if sum(ch in d for ch in "abcdefghijklmnopqrstuvwxyz") >= 22
                         and sum(ch in d for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ") >= 22]
        self.all = list(self.by)

    def glyph(self, s, ch, rng):
        """Ink (black on white, PIL) of the character `ch` of writer `s`; another writer's if missing; as a last
        resort the other case of a letter of the same shape (c, o, s, u, v, w, x, z, k, p)."""
        for cand in (ch, ch.swapcase() if ch.lower() in "cosuvwxzkp" else None):
            if cand is None:
                continue
            ks = self.by.get(s, {}).get(cand)
            if ks:
                k = ks[int(rng.integers(len(ks)))]
                return Image.fromarray(255 - self.g[k][:self.gh[k], :self.gw[k]])
        for _ in range(20):
            s2 = self.all[int(rng.integers(len(self.all)))]
            ks = self.by[s2].get(ch)
            if ks:
                k = ks[int(rng.integers(len(ks)))]
                return Image.fromarray(255 - self.g[k][:self.gh[k], :self.gw[k]])
        return None


_NIST = {}


class NistHand:
    """Hand of a NIST writer: every letter of a word (and of its line number) comes from the same form; height by
    letter class (x-height, ascender, descender) as haller.synth.EmnistHand; slant, stroke width and spacing of
    the hand, letters that touch now and then (negative spacing); a repeated letter is drawn among the writer's
    occurrences (often a single one)."""

    def __init__(self, nist, s, size, slant, stroke_width, spacing, jitter, x_ratio):
        self.nist, self.s, self.size, self.slant = nist, s, int(size), slant
        self.stroke_width, self.spacing, self.jitter, self.x_ratio = stroke_width, spacing, jitter, x_ratio

    @classmethod
    def random(cls, path, size, rng):
        from .synth import stroke_for
        if path not in _NIST:
            _NIST[path] = Nist(path)
        n = _NIST[path]
        s = n.complete[int(rng.integers(len(n.complete)))]
        return cls(n, s, size, float(rng.normal(0, 6)), stroke_for(size, rng), float(rng.uniform(-0.04, 0.22)),
                   float(rng.uniform(0.2, 1.0)), float(rng.uniform(0.5, 0.68)))

    def render(self, text, rng):
        from .synth import EmnistHand, shear, stroke
        s = self.size
        img = Image.new("L", (int(s * (1.4 * len(text) + 2)), int(2.4 * s)), 255)
        base = int(1.7 * s)
        x = s // 2
        for ch in text:
            if ch == " ":
                x += int(s * rng.uniform(0.4, 0.7))
                continue
            g = self.nist.glyph(self.s, ch, rng) if ch.isalnum() else None
            if g is None:
                g = Image.fromarray(EmnistHand._punctuation(ch))
                box = Image.eval(g, lambda v: 255 - v).getbbox()
                if box is None:
                    continue
                g = g.crop(box)
            low = ch.islower() and ch not in "bdfhklt"
            h = s * {".": 0.15, "-": 0.1, ")": 0.9, ":": 0.55}.get(ch, self.x_ratio if low else 1.0)
            h *= 1 + self.jitter * rng.normal(0, 0.05)
            if ch in "gjpqy":
                h *= 1.4
            if ch == "i" or ch == "j":
                h *= 1.25
            g = g.resize((max(2, int(g.width * h / max(g.height, 1))), max(2, int(h))), Image.BILINEAR)
            g = g.rotate(self.jitter * rng.normal(0, 2.5), resample=Image.BILINEAR, expand=True, fillcolor=255)
            top = base - g.height + int(self.jitter * rng.normal(0, 0.035) * s)
            if ch in "gjpqy":
                top += int(0.4 * s * self.x_ratio)
            if ch == ".":
                top = base - g.height
            img.paste(Image.new("L", g.size, 0), (x, max(0, top)), Image.eval(g, lambda v: 255 - v))
            x += g.width + int(s * (self.spacing + self.jitter * rng.normal(0, 0.035)))
        return stroke(shear(img, self.slant), self.stroke_width)


def main():
    p = argparse.ArgumentParser(description="NIST SD19 letters by writer")
    sp = p.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("download")
    d.add_argument("directory")
    sources.add_mirror_argument(d)
    r = sp.add_parser("prepare")
    r.add_argument("directory")
    r.add_argument("--processes", type=int, default=8)
    a = p.parse_args()
    if a.cmd == "download":
        download(a.directory, a.mirror, a.offline)
    else:
        prepare(a.directory, a.processes)


if __name__ == "__main__":
    main()
