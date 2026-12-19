"""NIST SD19 digits and letters in the layout read by the generator, from the nist.npz of `python -m haller.nist
prepare` (NIST Special Database 19, 2nd edition, not redistributed here).

    python recipes/dice-sheets/prepare_nist.py NIST_NPZ ASSETS_DIR

Writes:
  ASSETS_DIR/nist/glyphs.npy           every digit sample (N x 40 x 40 uint8, white ink on black, top-left aligned)
  ASSETS_DIR/nist/meta.npz             chars, widths, heights, writer_num (the form number XXXX of fXXXX_YY)
  ASSETS_DIR/nist/writers_train.txt    writers of the training sheets: all writers except f2100-f2599 and except
                                       the validation writers
  ASSETS_DIR/nist/writers_val.txt      validation writers (form number ending in 7)
  ASSETS_DIR/nist/writers_heldout.txt  writers f2100-f2599 (the hsf_4 partition), kept out of training
  ASSETS_DIR/nist_letters/glyphs.npy, meta.npz   every letter sample, same layout

The sample order follows nist.npz, so the indices of data/nist_screened_1to6.npy refer to nist/glyphs.npy. A
SHA-256 digest of every output is printed and checked against data/nist_assets.sha256 (for meta.npz, whose zip
headers carry a time stamp, the digest covers its arrays in key order).
"""
import argparse
import hashlib
import os

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(path):
    """SHA-256 of a file; for .npz files, of the bytes of its arrays in key order."""
    if not path.endswith(".npz"):
        return sha256(path)
    h = hashlib.sha256()
    with np.load(path) as z:
        for k in sorted(z.files):
            h.update(k.encode())
            h.update(np.ascontiguousarray(z[k]).tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nist_npz")
    ap.add_argument("assets")
    a = ap.parse_args()
    d = np.load(a.nist_npz)
    chars, glyphs = d["chars"], d["glyphs"]
    names = d["writer_names"]
    form = np.array([int(str(n)[1:5]) for n in names])
    written = []

    keep = np.flatnonzero(np.isin(chars, list("0123456789")))
    num = form[d["writer"][keep]]
    out = os.path.join(a.assets, "nist")
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "glyphs.npy"), glyphs[keep])
    np.savez(os.path.join(out, "meta.npz"), chars=chars[keep], widths=d["widths"][keep], heights=d["heights"][keep],
             writer_num=num)
    ws = sorted(set(num.tolist()))
    held = [w for w in ws if 2100 <= w < 2600]
    rest = [w for w in ws if not 2100 <= w < 2600]
    lists = {"writers_train.txt": [w for w in rest if w % 10 != 7], "writers_val.txt": [w for w in rest if w % 10 == 7],
             "writers_heldout.txt": held}
    for name, values in lists.items():
        with open(os.path.join(out, name), "w") as f:
            f.write("\n".join(map(str, values)))
    written += [os.path.join(out, n) for n in ["glyphs.npy", "meta.npz"] + list(lists)]
    print(len(keep), "digits;", {k: len(v) for k, v in lists.items()})

    keep = np.flatnonzero(np.char.isalpha(chars.astype(str)))
    num = form[d["writer"][keep]]
    out = os.path.join(a.assets, "nist_letters")
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "glyphs.npy"), glyphs[keep])
    np.savez(os.path.join(out, "meta.npz"), chars=chars[keep], widths=d["widths"][keep], heights=d["heights"][keep],
             writer_num=num)
    written += [os.path.join(out, n) for n in ("glyphs.npy", "meta.npz")]
    print(len(keep), "letters,", len(set(num.tolist())), "writers")
    expected = {}
    ref = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "nist_assets.sha256")
    if os.path.exists(ref):
        expected = {l.split()[1]: l.split()[0] for l in open(ref) if l.strip()}
    bad = 0
    for p in written:
        rel, h = os.path.relpath(p, a.assets), digest(p)
        ok = expected.get(rel) in (None, h)
        bad += not ok
        print(h, rel, "" if ok else "MISMATCH")
    if bad:
        raise SystemExit(f"{bad} files differ from data/nist_assets.sha256")


if __name__ == "__main__":
    main()
