"""External inputs of the metal-plate recipe, from their official sources, checked by SHA-256 (data/assets.json).

    python fetch_assets.py fonts    FONTS_DIR                  stamp fonts (osifont, Barlow, Saira, Share Tech Mono)
    python fetch_assets.py hdri     ASSETS_DIR                 15 indoor HDRIs, Poly Haven, 2k
    python fetch_assets.py textures ASSETS_DIR [--all]         table textures, Poly Haven (default: the 5 that the
                                                               default model renders; --all: the 27 of the sampler)
    python fetch_assets.py props    ASSETS_DIR                 34 tabletop models, Poly Haven glTF 1k (not used by
                                                               the default model)
    python fetch_assets.py blender  DIR                        Blender 5.2.3 for Linux x64, unpacked in DIR
    python fetch_assets.py all      ASSETS_DIR FONTS_DIR       fonts, hdri and the default textures

Options: --mirror DIR (or HALLER_SOURCES_MIRROR) takes the files from a local copy laid out as
DIR/<source>/<version>/<file name> when their SHA-256 matches; --offline forbids any download.
Mirror sources and versions: fonts/<font folder>, polyhaven/hdri, polyhaven/textures, polyhaven/models,
blender/5.2.3. Downloaded originals are kept in <target>/.download (delete it to save space).

Layout written: ASSETS_DIR/hdri/<name>_2k.hdr, ASSETS_DIR/tex/<name>/{diff,nor,rough}.jpg and size_mm.txt (real
width of the texture tile in mm, from Poly Haven), ASSETS_DIR/props/<name>/<name>.gltf (+ .bin, textures/),
FONTS_DIR/<font folder>/<file>.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from haller.sources import add_mirror_argument, fetch  # noqa: E402

MANIFEST = json.loads((HERE / "data" / "assets.json").read_text())
DEFAULT_TEXTURES = ["cotton_jersey", "leather_white", "painted_concrete", "rough_linen", "smooth_concrete_floor"]


def get(url, sha, dest, source, version, a):
    """Fetch url (checked by SHA-256) into dest, through a cache named after the URL (unique mirror names)."""
    cache = Path(a.target) / ".download" / url.rsplit("/", 1)[1]
    fetch(url, sha, str(cache), source, version, a.mirror, a.offline)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size != cache.stat().st_size:
        shutil.copyfile(cache, dest)


def fonts(a, target):
    for f in MANIFEST["fonts"]:
        folder = f["path"].split("/")[0]
        get(f["url"], f["sha256"], Path(target) / f["path"], "fonts", folder, a)
    print("fonts:", len(MANIFEST["fonts"]), "files in", target)


def hdri(a):
    for h in MANIFEST["hdri"]:
        get(h["url"], h["sha256"], Path(a.target) / "hdri" / h["file"], "polyhaven", "hdri", a)
    print("hdri:", len(MANIFEST["hdri"]), "files")


def textures(a):
    sel = [t for t in MANIFEST["textures"] if a.all or t["name"] in DEFAULT_TEXTURES]
    for t in sel:
        d = Path(a.target) / "tex" / t["name"]
        for name, f in t["files"].items():
            get(f["url"], f["sha256"], d / name, "polyhaven", "textures", a)
        (d / "size_mm.txt").write_text(t["size_mm"])
    print("textures:", len(sel))


def props(a):
    for p in MANIFEST["props"]:
        d = Path(a.target) / "props" / p["name"]
        for rel, f in p["files"].items():
            get(f["url"], f["sha256"], d / rel, "polyhaven", "models", a)
    print("props:", len(MANIFEST["props"]))


def blender(a):
    b = MANIFEST["blender"]
    tar = Path(a.target) / ".download" / b["url"].rsplit("/", 1)[1]
    fetch(b["url"], b["sha256"], str(tar), "blender", b["version"], a.mirror, a.offline)
    out = Path(a.target) / f"blender-{b['version']}-linux-x64"
    if not (out / "blender").exists():
        subprocess.run(["tar", "-xJf", str(tar), "-C", str(a.target)], check=True)
    print("blender:", out / "blender")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["fonts", "hdri", "textures", "props", "blender", "all"])
    ap.add_argument("target")
    ap.add_argument("fonts_dir", nargs="?", help="with 'all': the font folder")
    ap.add_argument("--all", action="store_true", help="textures: every texture of the scene sampler")
    add_mirror_argument(ap)
    a = ap.parse_args()
    os.makedirs(a.target, exist_ok=True)
    if a.what == "fonts":
        fonts(a, a.target)
    elif a.what == "hdri":
        hdri(a)
    elif a.what == "textures":
        textures(a)
    elif a.what == "props":
        props(a)
    elif a.what == "blender":
        blender(a)
    else:
        if not a.fonts_dir:
            ap.error("all: give ASSETS_DIR and FONTS_DIR")
        fonts(a, a.fonts_dir)
        hdri(a)
        textures(a)


if __name__ == "__main__":
    main()
