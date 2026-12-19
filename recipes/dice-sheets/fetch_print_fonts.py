"""DejaVu fonts of the printed text of the card layout (generator/card.py): the four files of PRINT_FONT_FILES,
taken from the Debian packages fonts-dejavu-core and fonts-dejavu-mono 2.37-8 as archived by snapshot.debian.org.

    python recipes/dice-sheets/fetch_print_fonts.py OUT_DIR [--mirror DIR] [--offline]

OUT_DIR receives dejavu/ (the layout of /usr/share/fonts/truetype); give it to generate.py with --print-fonts.
Each package and each extracted font is checked by SHA-256. Other versions of these fonts change the drawn cards.
The fonts are under the Bitstream Vera / DejaVu font licence (a permissive licence, copyright file of the package).
"""
import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from haller.sources import add_mirror_argument, fetch, sha256_file  # noqa: E402

_spec = importlib.util.spec_from_file_location(   # Debian package reader of the detector recipe
    "detector_print_fonts", os.path.join(HERE, "..", "haller-2-detector", "fetch_print_fonts.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
deb_data = _mod.deb_data

SNAPSHOT = "https://snapshot.debian.org/archive/debian/20230811T092157Z/pool/main/f/fonts-dejavu"
PACKAGES = [   # (file name, SHA-256)
    ("fonts-dejavu-core_2.37-8_all.deb", "86635b3d25b3655fc11cb3ecc3af59f0bf19643b02b94f2de48bd10253cdba12"),
    ("fonts-dejavu-mono_2.37-8_all.deb", "3003e98a5debfdeadc7040a7f715fe9fe6fb67f68deacf6049b54e30f07fc014"),
]
FONTS = {
    "dejavu/DejaVuSans.ttf": "57f73e11f51999432bf7ab22ce55b6f945d5eca1bf824404cfa9ec2e3718c84e",
    "dejavu/DejaVuSans-Bold.ttf": "a4c5bc453ca281d90ea079e596da7ae0dfeb5777497c29ec254e76d97ff6f890",
    "dejavu/DejaVuSerif.ttf": "8cb29f7db250ebb2551a6ce2c1e0bfd5a0eb520e9e233370db0493e82e1f36f7",
    "dejavu/DejaVuSansMono.ttf": "54bf827eb99404e8f430c330ad30f063334f637eba0109b6a18d4f566a8e9dd8",
}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out_dir")
    a.add_argument("--work", default=None, help="directory of the downloaded packages (default: OUT_DIR/.packages)")
    add_mirror_argument(a)
    a = a.parse_args()
    work = a.work or os.path.join(a.out_dir, ".packages")
    found = {}
    for name, sha in PACKAGES:
        deb = fetch(f"{SNAPSHOT}/{name}", sha, os.path.join(work, name), "debian-fonts", "2.37-8", a.mirror, a.offline)
        with deb_data(deb) as t:
            for m in t.getmembers():
                p = m.name.split("usr/share/fonts/truetype/")[-1]
                if p in FONTS and m.isfile():
                    dest = os.path.join(a.out_dir, p)
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    with t.extractfile(m) as src, open(dest, "wb") as out:
                        out.write(src.read())
                    found[p] = dest
    bad = 0
    for p, h in FONTS.items():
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
