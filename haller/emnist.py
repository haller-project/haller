"""
EMNIST letters for the synthetic data (Cohen et al., 2017; NIST Special
Database 19).

Converts the "byclass" split of the official EMNIST release (IDX files, plain
or gzipped, from the "gzip" archive published by NIST) into the file expected
by haller.generate --emnist:

    python -m haller.emnist EMNIST.npz IDX_DIR [--split train]
    python -m haller.emnist EMNIST.npz --download DIR [--mirror M] [--offline]

--download fetches the official archive (gzip.zip, 562 MB, SHA-256 checked,
from a local mirror of the sources when given: see haller.sources) into DIR
and converts the split from it.

Output: x (N, 28, 28) uint8, white ink on black, upright (the IDX images are
stored transposed); y (N,) int16 class index in the order 0-9 A-Z a-z.
"""
import argparse
import gzip
import io
import os
import zipfile

import numpy as np

from . import sources

URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
ZIP_SHA256 = "fb9bb67e33772a9cc0b895e4ecf36d2cf35be8b709693c3564cea2a019fcda8e"
VERSION = "2017-gzip"



def read_idx(path, name: str = None) -> np.ndarray:
    """Array stored in an IDX file (unsigned bytes), gzipped or not; `path` may be an open zip archive, in which
    case `name` is the member."""
    if isinstance(path, zipfile.ZipFile):
        with gzip.open(io.BytesIO(path.read(name)), "rb") as f:
            data = f.read()
    else:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rb") as f:
            data = f.read()
    if data[:2] != b"\0\0" or data[2] != 8:
        raise ValueError(f"{path}: not an unsigned byte IDX file")
    dims = data[3]
    shape = tuple(int.from_bytes(data[4 + 4 * i:8 + 4 * i], "big") for i in range(dims))
    return np.frombuffer(data, np.uint8, offset=4 + 4 * dims).reshape(shape)



def find(idx_dir: str, name: str) -> str:
    for candidate in (name, name + ".gz"):
        path = os.path.join(idx_dir, candidate)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(os.path.join(idx_dir, name))



def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("idx_dir", nargs="?")
    p.add_argument("--split", choices=("train", "test"), default="train")
    p.add_argument("--download", metavar="DIR", help="fetch the official archive into DIR and convert from it")
    sources.add_mirror_argument(p)
    a = p.parse_args()
    if bool(a.idx_dir) == bool(a.download):
        p.error("give either IDX_DIR or --download DIR")

    names = [f"emnist-byclass-{a.split}-{k}-idx{d}-ubyte" for k, d in (("images", 3), ("labels", 1))]
    if a.download:
        archive = sources.fetch(URL, ZIP_SHA256, os.path.join(a.download, "gzip.zip"), "emnist", VERSION, a.mirror,
                                a.offline)
        with zipfile.ZipFile(archive) as z:
            images, labels = (read_idx(z, f"gzip/{n}.gz") for n in names)
    else:
        images, labels = (read_idx(find(a.idx_dir, n)) for n in names)
    np.savez_compressed(a.out, x=np.ascontiguousarray(images.transpose(0, 2, 1)), y=labels.astype(np.int16))
    print(len(labels), "images")



if __name__ == "__main__":
    main()
