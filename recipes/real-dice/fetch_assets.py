"""
Poly Haven assets of the real-dice generator (all CC0): 15 indoor HDRI environments (2k), the photographed table,
floor and cloth textures (diffuse, OpenGL normal and roughness maps), and the optional glTF models of the everyday
objects placed near the dice when a model enables clutter.

    python recipes/real-dice/fetch_assets.py ASSETS [--props] [--mirror DIR] [--offline]

ASSETS receives hdri/<name>_2k.hdr, tex/<name>/{diff,nor,rough}.jpg with size_mm.txt (real width of the texture
in millimetres), and with --props, props/<name>/ (glTF, binary and textures). Every file is listed in
data/assets.tsv with its official URL and SHA-256 and is checked after download; a file whose digest differs is
never used. The default model (config/usage.json) uses no prop: --props is needed only for models with clutter.

Downloads go to ASSETS/.cache/<file name of the URL>, then are hard-linked (or copied) into the layout above. With
--mirror DIR, a file is first looked up as DIR/polyhaven/1/<file name of the URL>.

The scene draws depend on the list of textures found in ASSETS/tex: add or remove a texture and the same seed gives
other scenes.
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from haller.sources import add_mirror_argument, fetch  # noqa: E402


def main():
    a = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    a.add_argument("assets")
    a.add_argument("--props", action="store_true", help="also fetch the glTF models of the clutter objects")
    add_mirror_argument(a)
    a = a.parse_args()
    cache = os.path.join(a.assets, ".cache")
    rows = [line.rstrip("\n").split("\t") for line in open(os.path.join(HERE, "data", "assets.tsv"))
            if not line.startswith("#")]
    done = 0
    for path, url, sha, size, asset in rows:
        if path.startswith("props/") and not a.props:
            continue
        cached = fetch(url, sha, os.path.join(cache, url.rsplit("/", 1)[1]), "polyhaven", "1", a.mirror, a.offline)
        dest = os.path.join(a.assets, path)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if os.path.exists(dest):
            os.remove(dest)
        try:
            os.link(cached, dest)
        except OSError:
            shutil.copyfile(cached, dest)
        done += 1
    sizes = json.load(open(os.path.join(HERE, "data", "texture_sizes.json")))
    for name, mm in sizes.items():
        d = os.path.join(a.assets, "tex", name)
        if os.path.isdir(d):
            with open(os.path.join(d, "size_mm.txt"), "w") as f:
                f.write(mm)
    print(f"{done} files checked in {a.assets}")


if __name__ == "__main__":
    main()
