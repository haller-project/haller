"""
System fonts of the printed text drawn by the page generator (titles, labels, printed card text, dense printed
sheets): the nine files read by `generator/pages.py` (PRINT_FONTS), taken from the Debian packages that held them
when the shards were made, as archived by snapshot.debian.org.

    python recipes/haller-2-detector/fetch_print_fonts.py OUT_DIR [--mirror DIR] [--offline]

OUT_DIR receives dejavu/, liberation/ and noto/ (the layout of /usr/share/fonts/truetype); point the generator to it
with HALLER_PRINT_FONTS=OUT_DIR. Each package and each extracted font is checked by SHA-256. Other versions of these
fonts change the drawn pages.
"""
import argparse
import io
import os
import sys
import tarfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from haller.sources import add_mirror_argument, fetch, sha256_file  # noqa: E402

SNAPSHOT = "https://snapshot.debian.org/archive/debian"
PACKAGES = [   # (snapshot timestamp, pool path, file name, SHA-256, version)
    ("20230811T092157Z", "pool/main/f/fonts-dejavu", "fonts-dejavu-core_2.37-8_all.deb",
     "86635b3d25b3655fc11cb3ecc3af59f0bf19643b02b94f2de48bd10253cdba12", "2.37-8"),
    ("20230811T092157Z", "pool/main/f/fonts-dejavu", "fonts-dejavu-extra_2.37-8_all.deb",
     "83128d00e5d7db412fe5a7a4e2ee32aebbf8d9ed560ad611202fb43078f80323", "2.37-8"),
    ("20230713T211109Z", "pool/main/f/fonts-liberation", "fonts-liberation_2.1.5-3_all.deb",
     "3d5c47480067b9615f6bf9b0eda6eefcab9d837af609827015445e8e759b5b8c", "2.1.5-3"),
    ("20230713T211109Z", "pool/main/f/fonts-liberation-sans-narrow", "fonts-liberation-sans-narrow_1.07.6-4_all.deb",
     "b1215729559f6ec9a5988f81995e6f92679fc05239cbf962e0bc1703a1412ab2", "1.07.6-4"),
    ("20230819T093249Z", "pool/main/f/fonts-noto", "fonts-noto-mono_20201225-2_all.deb",
     "7636f002caeb4a4082f69e2d9b8eb89da6c50b9c67f55db84e68638049b06006", "20201225-2"),
]
FONT_SHA256 = {}   # filled below from fonts.sha256 (next to this script)


def deb_data(path):
    """The data.tar member of a Debian package (ar archive), as a tarfile."""
    with open(path, "rb") as f:
        if f.read(8) != b"!<arch>\n":
            raise SystemExit(f"{path}: not a Debian package")
        while True:
            head = f.read(60)
            if len(head) < 60:
                raise SystemExit(f"{path}: no data.tar member")
            name, size = head[:16].decode().strip().rstrip("/"), int(head[48:58])
            body = f.read(size)
            if size % 2:
                f.read(1)
            if name.startswith("data.tar"):
                return tarfile.open(fileobj=io.BytesIO(body))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out_dir")
    a.add_argument("--work", default=None, help="directory of the downloaded packages (default: OUT_DIR/.packages)")
    add_mirror_argument(a)
    a = a.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    for line in open(os.path.join(here, "data", "print_fonts.sha256")):
        h, p = line.split()
        FONT_SHA256[p] = h
    work = a.work or os.path.join(a.out_dir, ".packages")
    found = {}
    for stamp, pool, name, sha, version in PACKAGES:
        deb = fetch(f"{SNAPSHOT}/{stamp}/{pool}/{name}", sha, os.path.join(work, name), "debian-fonts", version,
                    a.mirror, a.offline)
        with deb_data(deb) as t:
            for m in t.getmembers():
                p = m.name.split("usr/share/fonts/truetype/")[-1]
                if p in FONT_SHA256 and m.isfile():
                    dest = os.path.join(a.out_dir, p)
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    with t.extractfile(m) as src, open(dest, "wb") as out:
                        out.write(src.read())
                    found[p] = dest
    bad = 0
    for p, h in FONT_SHA256.items():
        if p not in found:
            print(f"missing {p}")
            bad += 1
        elif sha256_file(found[p]) != h:
            print(f"SHA-256 mismatch {p}")
            bad += 1
    print(f"{len(found)} fonts in {a.out_dir}" + (f", {bad} errors" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
