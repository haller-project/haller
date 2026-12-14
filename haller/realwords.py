"""
Real handwritten words of the Haller-2 reader, rebuilt from their public sources.

The strips of real words (32 x 256 ink maps of words written by hand) are not
redistributed. This module downloads every source from its official location
(pinned version, SHA-256 checked) and rebuilds the strips from published
manifests: for every strip, the source file, the crop in that file and the
label.

    python -m haller.realwords fetch SOURCE DIR [--mirror M] [--offline] [--limit N]
        Downloads the files of SOURCE into DIR/SOURCE/ (archives are kept as
        published). SOURCE: openverse (photos of Flickr and Wikimedia Commons),
        ewcce, csafe, scads-german, banq, wielkopolska, cremma, kaggle-hwr, or
        all.
    python -m haller.realwords build LOT MANIFEST DIR OUT.npz [--mirror M] [--offline]
                                     [--first N] [--sample N --seed S] [--workers K]
        Rebuilds the strips of LOT (web, web-upper, csafe, scads-german, banq,
        wielkopolska, cremma, kaggle; web-confident for the real-word bank of
        the detector) listed in MANIFEST (a .jsonl.gz file of
        recipes/haller-2-reader/real-words) from the files fetched into DIR.
        Files missing from DIR are fetched first (from the mirror, else from
        the source).
    python -m haller.realwords compare A.npz B.npz
        Strips of A and B compared byte for byte (x, w, y).

Sources, versions and SHA-256: recipes/haller-2-reader/real-words/sources.json.
Per-file sources (photos of Openverse, page images of the BAnQ and CREMMA
repositories) list their files with SHA-256 in <source>-files.jsonl.gz.

Output (same layout as the other lots of the recipe): x (N, 32, 256) uint8,
w int16 (width of the ink), y (label), image (id of the source image or page),
keep (bool), alignment ("position"), hand (id of the writer: author of a
photo, writer or form of a dataset), holdout = "none".

Crops (field "crop" of a manifest line), then the strip:
- quad: perspective crop of a quadrilateral found by the word detector, on
  the image reduced to at most max_side pixels;
  the background fill is the median of the image reduced 16 times;
- box: plain rectangle;
- page-word: rectangle of the page widened around an annotated word box, ink
  strokes not connected to the word box erased (fragments of nearby lines);
- grid: page turned by a quarter turn and by a small angle (the scanned form
  straightened), then a rectangle;
- line: rectangle of a text line (polygon, outside blanked), columns of one
  word, printed ruling erased (field "ruling": rule 1 or 2 of erase_ruling);
- trim (optional, any kind): sub-rectangle of the crop (small marks at the
  left or right edge removed);
- exif and rotate (photos): the photo in its EXIF orientation, in grey, then
  turned clockwise by rotate degrees, before the crop.
A manifest line may name its own source (field "source", e.g. the EWCCE pages
of the web lots) and an archive member (field "archive"); the page image of a
PDF member is its embedded JPEG image, byte for byte.
The strip is the normalized ink map of the crop (haller.wordstrip, the word
normalization of the engine as it was when the lots were made), left-aligned
in 256 columns.

Bit-identical strips need the image library of the original crops: Python
3.14, numpy 2.5.5, Pillow 13.0.0 (other versions change a few strips).
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import random
import sys
import tarfile
import zipfile
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from haller.sources import add_mirror_argument, download, fetch
from haller.wordstrip import normalize_word, rectified_crop

HERE = os.path.dirname(os.path.abspath(__file__))
RECIPE = os.path.join(os.path.dirname(HERE), "recipes", "haller-2-reader", "real-words")

# lot -> source of its files
LOTS = {"web": "openverse", "web-upper": "openverse", "web-confident": "openverse", "csafe": "csafe",
        "scads-german": "scads-german", "banq": "banq", "wielkopolska": "wielkopolska", "cremma": "cremma",
        "kaggle": "kaggle-hwr"}
MAX_WIDTH = 256
HEIGHT = 32


def read_jsonl(path: str):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_sources(recipe: str = RECIPE) -> dict:
    return json.load(open(os.path.join(recipe, "sources.json")))


# ------------------------------------------------------------------ download

def file_list(source: str, spec: dict, recipe: str):
    """(url, sha256, name in DIR/source, SHA-256 of the decoded pixels or None) of every file of a source."""
    if "files" in spec:
        for f in spec["files"]:
            yield f["url"], f["sha256"], f["name"], None
        return
    # per-file source: one line per file in <source>-files.jsonl.gz
    for f in read_jsonl(os.path.join(recipe, spec["file_list"])):
        url = f.get("url") or spec["url_template"].format(path=f["path"])
        yield url, f["sha256"], f["name"], f.get("pixels_sha256")


def pixels_sha256(path: str) -> str:
    """SHA-256 of the decoded image (mode, size and pixel bytes): equal for two files that differ only in
    their metadata."""
    im = Image.open(path)
    im.load()
    return hashlib.sha256(f"{im.mode} {im.size}".encode() + im.tobytes()).hexdigest()


def fetch_photo(url, sha, pixels, target, source, version, mirror, offline):
    """A photo of a per-file source. Some hosts serve the same image with other metadata bytes: a download
    whose file SHA-256 differs is kept when the SHA-256 of its decoded pixels matches."""
    try:
        return fetch(url, sha, target, source, version, mirror, offline)
    except SystemExit as e:
        if offline or not pixels or "SHA-256" not in str(e):
            raise
    download(url, target)
    if pixels_sha256(target) != pixels:
        os.remove(target)
        raise SystemExit(f"{url}: neither the file nor its pixels have the expected SHA-256")
    return target


def fetch_source(source: str, directory: str, mirror=None, offline=False, recipe=RECIPE, limit=None, names=None):
    """Files of a source into DIR/source. Per-file sources: a file that cannot be had (removed by its host,
    changed) is reported and skipped; the strips cut from it are then missing from the output."""
    spec = load_sources(recipe)[source]
    done, missing = 0, []
    for url, sha, name, pixels in file_list(source, spec, recipe):
        if names is not None and name not in names:
            continue
        target = os.path.join(directory, source, name)
        if "files" in spec:
            fetch(url, sha, target, source, spec["version"], mirror, offline)
        else:
            try:
                fetch_photo(url, sha, pixels, target, source, spec["version"], mirror, offline)
            except SystemExit as e:
                missing.append(str(e))
                continue
        done += 1
        if limit and done >= limit:
            break
    if missing:
        print(f"{source}: {len(missing)} files not available", file=sys.stderr)
        for m in missing[:10]:
            print("  ", m, file=sys.stderr)
    return done


# ------------------------------------------------------------------ source files

class Files:
    """Access to the files of a source in DIR/source: plain files, or members of the published archives
    (zip read in place, tar extracted once to DIR/source/extracted)."""

    def __init__(self, source: str, directory: str, spec: dict):
        self.root = os.path.join(directory, source)
        self.spec = spec
        self.zips = {}

    def open(self, archive, member) -> Image.Image:
        if member.endswith(".pdf"):
            return Image.open(io.BytesIO(pdf_jpeg(self.read_bytes(archive, member))))
        if archive is None:
            return Image.open(os.path.join(self.root, member))
        path = os.path.join(self.root, archive)
        if archive.endswith(".zip"):
            if archive not in self.zips:
                self.zips[archive] = zipfile.ZipFile(path)
            return Image.open(io.BytesIO(self.zips[archive].read(member)))
        out = os.path.join(self.root, "extracted", member)
        if not os.path.exists(out):
            self.extract_tar(path)
        return Image.open(out)

    def extract_tar(self, path):
        dest = os.path.join(self.root, "extracted")
        with tarfile.open(path) as t:
            for m in t:
                if not m.isfile():
                    continue
                name = os.path.normpath(m.name)
                if name.startswith("..") or os.path.isabs(name):
                    continue
                out = os.path.join(dest, name)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with t.extractfile(m) as src, open(out, "wb") as dst:
                    dst.write(src.read())

    def read_bytes(self, archive, member) -> bytes:
        if archive is None:
            return open(os.path.join(self.root, member), "rb").read()
        if archive not in self.zips:
            self.zips[archive] = zipfile.ZipFile(os.path.join(self.root, archive))
        return self.zips[archive].read(member)

    def read_text(self, archive, member) -> str:
        if archive.endswith(".zip"):
            if archive not in self.zips:
                self.zips[archive] = zipfile.ZipFile(os.path.join(self.root, archive))
            return self.zips[archive].read(member).decode("utf-8")
        return open(os.path.join(self.root, "extracted", member), encoding="utf-8").read()


def pdf_jpeg(pdf: bytes) -> bytes:
    """The JPEG image embedded in a one-page PDF file, as pdfimages -j writes it: the DCTDecode data of the
    image object, after the FlateDecode filter when the stream is also compressed."""
    import re
    import zlib
    m = head = None
    for st in re.finditer(rb"stream\r?\n", pdf):
        head = pdf[pdf.rfind(b" obj", 0, st.start()):st.start()]
        if re.search(rb"/Subtype\s*/Image", head) and b"/DCTDecode" in head:
            m = st
            break
    if m is None:
        raise ValueError("no JPEG image in the PDF file")
    start = m.end()
    n = re.search(rb"/Length\s+(\d+)(\s+\d+\s+R)?", head)
    if n and not n.group(2):
        data = pdf[start:start + int(n.group(1))]
    else:
        data = pdf[start:pdf.index(b"endstream", start)].rstrip(b"\r\n")
    if b"/FlateDecode" in head:
        data = zlib.decompress(data)
    return data


# ------------------------------------------------------------------ crops

def scaled_photo(photo: Image.Image, max_side: int):
    s = min(1.0, max_side / max(photo.size))
    if s < 1:
        photo = photo.resize((int(photo.width * s), int(photo.height * s)), Image.LANCZOS)
    return photo


_SCALED = {}


def crop_quad(photo: Image.Image, c: dict) -> Image.Image:
    key = (id(photo), photo.size, c["max_side"])
    if key not in _SCALED:   # reduced photo and fill kept for the next strips of the same photo
        small = scaled_photo(photo, c["max_side"])
        _SCALED.clear()
        _SCALED[key] = (photo, small, int(np.median(np.asarray(small.reduce(16)))))
    _, small, fill = _SCALED[key]
    return rectified_crop(small, [tuple(p) for p in c["quad"]], fill)


def crop_page_word(page: Image.Image, c: dict) -> Image.Image:
    """Annotated word box (x, y, width, height) widened by 5 % of its height + 1 px on the sides and 12 % + 1 px
    above and below; dark pixels (< 128) not connected (8-connectivity) to the ink inside the word box are erased."""
    x, y, l, h = c["word_box"]
    mh, mv = 0.05 * h + 1, 0.12 * h + 1
    left, top = max(0, int(x - mh)), max(0, int(y - mv))
    right, bottom = min(page.width, int(np.ceil(x + l + mh))), min(page.height, int(np.ceil(y + h + mv)))
    a = np.asarray(page.crop((left, top, right, bottom))).copy()
    ink = a < 128
    keep = np.zeros_like(ink)
    y0, x0 = y - top, x - left
    keep[max(0, y0):y0 + h, max(0, x0):x0 + l] = True
    keep = ink & keep
    for _ in range(200):
        p = np.pad(keep, 1)
        grown = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | p[:-2, :-2] | p[:-2, 2:] \
            | p[2:, :-2] | p[2:, 2:]
        n = grown & ink
        if (n == keep).all():
            break
        keep = n
    a[ink & ~keep] = 255
    return Image.fromarray(a)


_STRAIGHT = {}


def crop_grid(page: Image.Image, c: dict) -> Image.Image:
    key = (id(page), page.size, c["turn"], c["angle"])
    if key not in _STRAIGHT:   # the straightened page is kept for the next strips of the same page
        im = page.rotate(c["turn"], expand=True).convert("RGB")
        im = im.rotate(c["angle"], Image.BILINEAR, fillcolor=(255, 255, 255))
        _STRAIGHT.clear()
        _STRAIGHT[key] = (page, np.asarray(im.convert("L")))
    g = _STRAIGHT[key][1]
    r0, r1, c0, c1 = c["rows_cols"]
    return Image.fromarray(g[r0:r1, c0:c1])


def erase_ruling(a: np.ndarray, m: np.ndarray, rule: int = 2) -> np.ndarray:
    """Printed ruling under the writing erased: thin rows whose coverage passes 60 % of the width, or 35 % and
    twice the median of the neighbouring rows (+-6); in these rows a pixel is kept only if the ink goes on just
    above or below it (a stroke crossing the ruling). Runs of ruled rows thinner than max(6, 15 % of the height).
    rule 1 (first version, used for one source): 35 % and twice the median only, runs of at most 6 rows."""
    cov = m.mean(1)
    n = len(cov)
    ruled = np.zeros(n, bool)
    for i in range(n):
        v = np.concatenate([cov[max(0, i - 6):max(0, i - 2)], cov[i + 3:i + 7]])
        if (rule != 1 and cov[i] > 0.6) or (cov[i] > 0.35 and (len(v) == 0 or cov[i] > 2 * np.median(v))):
            ruled[i] = True
    if not ruled.any():
        return a
    a = a.copy()
    background = int(np.percentile(a, 90))
    i = 0
    while i < n:
        if not ruled[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and ruled[j + 1]:
            j += 1
        if (j - i <= 5) if rule == 1 else (j - i < max(6, 0.15 * n)):
            above = m[max(0, i - 2)] if i >= 2 else np.zeros(m.shape[1], bool)
            below = m[min(n - 1, j + 2)] if j + 2 < n else np.zeros(m.shape[1], bool)
            keep = above | below
            for r in range(i, j + 1):
                a[r, m[r] & ~keep] = background
        i = j + 1
    return a


def crop_line(page: Image.Image, c: dict) -> Image.Image:
    poly = [tuple(p) for p in c["polygon"]]
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    left, top = max(0, min(xs)), max(0, min(ys))
    right, bottom = min(page.width, max(xs) + 1), min(page.height, max(ys) + 1)
    line = page.crop((left, top, right, bottom))
    mask = Image.new("L", line.size, 0)
    ImageDraw.Draw(mask).polygon([(x - left, y - top) for x, y in poly], fill=255)
    a = np.asarray(line).copy()
    a[np.asarray(mask) == 0] = 255
    c0, c1 = c["cols"]
    w = a[:, c0:c1]
    return Image.fromarray(erase_ruling(w, w < np.percentile(w, 90) - 25, c.get("ruling", 2)))


_ORIENTED = {}


def oriented(photo: Image.Image, c: dict) -> Image.Image:
    """Photo in its EXIF orientation, grey, turned clockwise by c["rotate"] degrees (kept for the next strips of
    the same photo)."""
    key = (id(photo), c.get("rotate", 0))
    if key not in _ORIENTED:
        out = ImageOps.exif_transpose(photo).convert("L")
        if c.get("rotate"):
            out = out.rotate(-c["rotate"], expand=True)
        _ORIENTED.clear()
        _ORIENTED[key] = (photo, out)
    return _ORIENTED[key][1]


def make_crop(image: Image.Image, c: dict) -> Image.Image:
    kind = c["kind"]
    if c.get("exif"):
        image = oriented(image, c)
    else:
        image = image if kind == "grid" else image.convert("L")
    if kind == "quad":
        crop = crop_quad(image, c)
    elif kind == "box":
        crop = image.crop(tuple(c["box"]))
    elif kind == "page-word":
        crop = crop_page_word(image, c)
    elif kind == "grid":
        crop = crop_grid(image, c)
    elif kind == "line":
        crop = crop_line(image, c)
    else:
        raise ValueError(f"unknown crop {kind!r}")
    if c.get("trim"):
        crop = crop.crop(tuple(c["trim"]))
    return crop


def strip(crop: Image.Image):
    """(32 x 256 uint8 strip, width) of a crop, or None when the engine finds no ink."""
    ink = normalize_word(crop)
    if ink is None:
        return None
    x = np.zeros((HEIGHT, MAX_WIDTH), np.uint8)
    w = min(ink.shape[1], MAX_WIDTH)
    x[:, :w] = ink[:, :w]
    return x, w


# ------------------------------------------------------------------ build

_WORKER = {}


def _init(directory, specs):
    _WORKER["files"] = {s: Files(s, directory, spec) for s, spec in specs.items()}
    _WORKER["last"] = (None, None)


def _one(item):
    k, line, source = item
    key = (source, line.get("archive"), line["file"])
    try:
        if _WORKER["last"][0] != key:   # consecutive strips of the same image: decoded once
            _WORKER["last"] = (key, _WORKER["files"][source].open(line.get("archive"), line["file"]))
        r = strip(make_crop(_WORKER["last"][1], line["crop"]))
    except Exception as e:  # noqa: BLE001
        return k, None, f"{line['file']}: {e!r}"
    if r is None:
        return k, None, f"{line['file']}: no ink"
    return k, r, None


def kaggle_labels(files: Files, spec: dict) -> dict:
    """Labels of the Kaggle forms, read from the CSV files of the archive: file name -> IDENTITY in lowercase."""
    labels = {}
    archive = spec["files"][0]["name"]
    for member in spec["label_files"]:
        for r in csv.DictReader(io.StringIO(files.read_text(archive, member))):
            labels[r["FILENAME"]] = (r["IDENTITY"] or "").strip().lower()
    return labels


def build(lot: str, manifest: str, directory: str, out: str, mirror=None, offline=False, recipe=RECIPE,
          first=None, sample=None, seed=0, workers=1):
    """Strips of the manifest lines (all, the first N, or a sample drawn with a seed), in manifest order. A line
    may name its own source (field "source"); otherwise the source of the lot."""
    sources = load_sources(recipe)
    lines = list(read_jsonl(manifest))
    order = list(range(len(lines)))
    if sample:
        order = sorted(random.Random(seed).sample(order, min(sample, len(order))))
    elif first:
        order = order[:first]
    sel = [lines[k] for k in order]
    src = [l.get("source", LOTS[lot]) for l in sel]
    needed = {}
    for l, s in zip(sel, src):
        needed.setdefault(s, set()).add(l.get("archive") or l["file"])
    specs = {s: sources[s] for s in needed}
    for s, names in needed.items():
        if s == "kaggle-hwr":
            names = None
        fetch_source(s, directory, mirror, offline, recipe, names=names)
    labels = None
    if "kaggle-hwr" in specs:
        labels = kaggle_labels(Files("kaggle-hwr", directory, specs["kaggle-hwr"]), specs["kaggle-hwr"])
    xs = np.zeros((len(sel), HEIGHT, MAX_WIDTH), np.uint8)
    ws = np.zeros(len(sel), np.int16)
    failed = []
    items = [(j, l, s) for j, (l, s) in enumerate(zip(sel, src))]
    if workers > 1:
        with Pool(workers, _init, (directory, specs)) as p:
            results = list(p.imap_unordered(_one, items, chunksize=64))
    else:
        _init(directory, specs)
        results = [_one(it) for it in items]
    for j, r, err in results:
        if r is None:
            failed.append(err)
        else:
            xs[j], ws[j] = r
    ys = [labels[os.path.basename(l["file"])] if s == "kaggle-hwr" else l["label"] for l, s in zip(sel, src)]
    keep = ws > 0
    np.savez(out, x=xs, w=ws, y=np.array(ys), image=np.array([l["image"] for l in sel]), keep=keep,
             alignment=np.array(["position"] * len(sel)), hand=np.array([l["hand"] for l in sel]),
             holdout=np.array("none"), index=np.array(order, np.int32))
    print(f"{lot}: {int(keep.sum())} strips of {len(sel)} rebuilt, {len(failed)} failed", flush=True)
    for e in failed[:20]:
        print("  ", e)
    return len(failed)


def compare(a: str, b: str):
    """Strips of A and B (same order) compared: identical x and w, identical labels. When A holds an index
    field (strips of a sample), B is indexed by it."""
    za, zb = np.load(a), np.load(b)
    idx = za["index"] if "index" in za.files else np.arange(len(za["w"]))
    xb, wb, yb = zb["x"][idx], zb["w"][idx], zb["y"][idx]
    same_x = (za["x"].reshape(len(idx), -1) == xb.reshape(len(idx), -1)).all(1) & (za["w"] == wb)
    same_y = za["y"] == yb
    print(f"{len(idx)} strips: {int(same_x.sum())} identical strips, {int(same_y.sum())} identical labels")
    for k in np.nonzero(~same_x)[0][:20]:
        d = np.abs(za["x"][k].astype(int) - xb[k].astype(int))
        print(f"  strip {idx[k]}: width {za['w'][k]} / {wb[k]}, {int((d > 0).sum())} pixels differ (max {d.max()})")
    return int((~same_x).sum() + (~same_y).sum())


def main():
    p = argparse.ArgumentParser(description="real handwritten words rebuilt from their public sources")
    sp = p.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fetch")
    f.add_argument("source", help="source name, or all")
    f.add_argument("directory")
    f.add_argument("--recipe", default=RECIPE)
    f.add_argument("--limit", type=int, help="first N files only (check of the download)")
    add_mirror_argument(f)
    b = sp.add_parser("build")
    b.add_argument("lot", choices=sorted(LOTS))
    b.add_argument("manifest")
    b.add_argument("directory")
    b.add_argument("out")
    b.add_argument("--recipe", default=RECIPE)
    b.add_argument("--first", type=int)
    b.add_argument("--sample", type=int)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--workers", type=int, default=1)
    add_mirror_argument(b)
    c = sp.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    a = p.parse_args()
    if a.cmd == "fetch":
        sources = sorted(load_sources(a.recipe)) if a.source == "all" else [a.source]
        for s in sources:
            print(s, fetch_source(s, a.directory, a.mirror, a.offline, a.recipe, a.limit), "files")
    elif a.cmd == "build":
        sys.exit(1 if build(a.lot, a.manifest, a.directory, a.out, a.mirror, a.offline, a.recipe, a.first,
                            a.sample, a.seed, a.workers) else 0)
    else:
        sys.exit(1 if compare(a.a, a.b) else 0)


if __name__ == "__main__":
    main()
