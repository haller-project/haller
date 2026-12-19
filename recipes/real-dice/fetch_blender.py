"""
Blender 5.2.3 for Linux x86-64, the version the scenes were made with, from download.blender.org.

    python recipes/real-dice/fetch_blender.py DIR [--mirror DIR] [--offline]

DIR receives blender-5.2.3-linux-x64.tar.xz (checked by SHA-256, the digest published by blender.org) and the
unpacked folder blender-5.2.3-linux-x64/; the program is DIR/blender-5.2.3-linux-x64/blender. On macOS or Windows,
install Blender 5.2.3 from blender.org: the scene script runs the same, but another version changes the rendered
images and may change the rigid-body simulation.
"""
import argparse
import os
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from haller.sources import add_mirror_argument, fetch  # noqa: E402

VERSION = "5.2.3"
NAME = f"blender-{VERSION}-linux-x64"
URL = f"https://download.blender.org/release/Blender5.2/{NAME}.tar.xz"
SHA256 = "78486c018b4443efe5e75ab54c290ed8c15abafd249b862c2c9ce2530a918eec"


def main():
    a = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    a.add_argument("dir")
    add_mirror_argument(a)
    a = a.parse_args()
    tar = fetch(URL, SHA256, os.path.join(a.dir, NAME + ".tar.xz"), "blender", VERSION, a.mirror, a.offline)
    exe = os.path.join(a.dir, NAME, "blender")
    if not os.path.exists(exe):
        with tarfile.open(tar) as t:
            t.extractall(a.dir, filter="tar")
    print(exe)


if __name__ == "__main__":
    main()
