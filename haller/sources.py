"""
Downloads of external sources with a local mirror.

Every download script of the recipes fetches a file through fetch(): the file
is taken from the mirror directory when one is given (option --mirror DIR, or
the environment variable HALLER_SOURCES_MIRROR) and its SHA-256 matches;
otherwise it is downloaded from its official URL and must have the same
SHA-256. A file whose digest does not match is never used.

Mirror layout: DIR/<source>/<version>/<file name>, the files as published by
their source (archives are not unpacked), with SHA256SUMS next to them.

    python -m haller.sources check DIR      # SHA-256 of every file of a mirror against its SHA256SUMS
"""
import argparse
import hashlib
import os
import shutil
import sys
import time
import urllib.request

MIRROR_ENV = "HALLER_SOURCES_MIRROR"
USER_AGENT = "haller-recipe/1 (+https://github.com/haller-project/haller)"


def add_mirror_argument(parser: argparse.ArgumentParser):
    parser.add_argument("--mirror", default=os.environ.get(MIRROR_ENV),
                        help=f"local mirror of the sources (default: ${MIRROR_ENV}); files are taken from it when "
                             "their SHA-256 matches, and downloaded otherwise")
    parser.add_argument("--offline", action="store_true",
                        help="never download: a file missing from the mirror is an error")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, target: str, retries: int = 4, timeout: int = 120):
    tmp = target + ".part"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(tmp, target)
            return
        except Exception as e:      # network errors: retried with a growing delay
            if attempt == retries - 1:
                raise SystemExit(f"{url}: download failed ({e})")
            time.sleep(5 * (attempt + 1))


def fetch(url: str, sha256: str, target: str, source: str, version: str, mirror: str = None,
          offline: bool = False) -> str:
    """The file `target` with the given SHA-256: kept if already there, else copied from
    MIRROR/source/version/<name of target>, else downloaded from `url`."""
    if os.path.exists(target) and sha256_file(target) == sha256:
        return target
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    if mirror:
        m = os.path.join(mirror, source, version, os.path.basename(target))
        if os.path.exists(m) and sha256_file(m) == sha256:
            shutil.copyfile(m, target)
            return target
    if offline:
        raise SystemExit(f"{os.path.basename(target)}: not in the mirror ({source}/{version}) and --offline")
    download(url, target)
    got = sha256_file(target)
    if got != sha256:
        os.remove(target)
        raise SystemExit(f"{url}: SHA-256 {got}, expected {sha256}")
    return target


def check(directory: str) -> int:
    bad = 0
    for root, _, files in os.walk(directory):
        if "SHA256SUMS" not in files:
            continue
        for line in open(os.path.join(root, "SHA256SUMS")):
            digest, name = line.split(None, 1)
            name = name.strip().lstrip("*")
            path = os.path.join(root, name)
            if not os.path.exists(path) or sha256_file(path) != digest:
                print("BAD", path)
                bad += 1
    return bad


def main():
    p = argparse.ArgumentParser(description="check a mirror of the external sources")
    sp = p.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("check")
    c.add_argument("directory")
    a = p.parse_args()
    bad = check(a.directory)
    print("mismatches:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
