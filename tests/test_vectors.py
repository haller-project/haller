"""
The reference vectors of the Haller-2 networks, shipped in SeedSigner (tests/haller_vectors), are reproduced bit for
bit by the engine of the SeedSigner checkout (seedsigner.helpers.haller, C library under helpers/haller/native), and
the int16 reader of the engine agrees with the float reader published here (haller.vectors.check_float): the float
weights of the reader that the checkout ships, chosen by the SHA-256 of its int16 file (Haller-2:
recipes/haller-2-reader/data/haller-2-reader-float.npz; Haller-2.1:
recipes/haller-2-reader-metal/data/haller-2.1-reader-float.npz).

    HALLER_SEEDSIGNER=../seedsigner pytest tests      # or PYTHONPATH=../seedsigner/src

The engine is read through its tools library (libhaller_tools.so), built in the checkout by its Makefile when
missing (make and a C compiler are needed). Without a checkout of the engine, the tests are skipped.
"""
import base64
import ctypes
import hashlib
import json
import os
import subprocess
import zlib

import pytest

haller_engine = pytest.importorskip(
    "seedsigner.helpers.haller",
    reason="no SeedSigner checkout with the Haller-2 engine: set HALLER_SEEDSIGNER (see tests/conftest.py)")

HERE = os.path.dirname(os.path.abspath(__file__))
RECIPES = os.path.join(HERE, "..", "recipes")
# float weights published for each int16 reader shipped by a release (SHA-256 of the int16 file)
FLOAT_READERS = {
    "aed55c75c37505c8dcdcccc0d8d71b7b9ecf362cbed9c89e98b3e7a3a150eeee": ("haller-2-reader", "haller-2-reader-float.npz"),
    "1ad36b91d247bc4677e9a94ccbb87ebd0c811e114f1154a8aa87903106f5924d": ("haller-2-reader-metal",
                                                                         "haller-2.1-reader-float.npz"),
}
FORK = os.path.abspath(os.path.join(os.path.dirname(haller_engine.__file__), "..", "..", "..", ".."))
VECTORS = os.path.join(FORK, "tests", "haller_vectors")
INPUT_HEIGHT = 32
DETECTOR_WIDTH, DETECTOR_HEIGHT, DETECTOR_OUTPUTS = 288, 384, 11


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_vectors(name: str) -> dict:
    with open(os.path.join(VECTORS, name)) as f:
        return json.load(f)


def manifest_sources() -> dict:
    """File name -> SHA-256 of the int16 networks the shipped blob was packed from (haller-weights.json)."""
    with open(os.path.join(haller_engine.RESOURCES, "haller-weights.json")) as f:
        sources = json.load(f)["sources"]
    return {name: digest for part in sources.values() for name, digest in part.items() if name.endswith(".npz")}


@pytest.fixture(scope="module")
def tools():
    native = os.path.join(os.path.dirname(haller_engine.__file__), "native")
    done = subprocess.run(["make", "-s", "-C", native, "tools"], capture_output=True, text=True)
    assert done.returncode == 0, f"make tools failed: {done.stderr[-2000:]}"
    from seedsigner.helpers.haller.bench import Bench
    bench = Bench()
    lib = bench.lib
    lib.haller_tools_reader_logits.restype = ctypes.c_int
    lib.haller_tools_reader_logits.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
    lib.haller_tools_detector_maps.restype = ctypes.c_int
    lib.haller_tools_detector_maps.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    return bench


def test_vectors_match_the_shipped_networks():
    sources = manifest_sources()
    for name in ("haller-2-reader-vectors.json", "haller-2-detector-vectors.json"):
        v = load_vectors(name)
        assert sources[v["weights"]] == v["weights_sha256"], name


def test_reader_vectors(tools):
    v = load_vectors("haller-2-reader-vectors.json")
    assert len(v["strips"]) > 0
    for strip in v["strips"]:
        width = strip["width"]
        ink = zlib.decompress(base64.b64decode(strip["ink"]))
        assert len(ink) == INPUT_HEIGHT * width
        frames = max(1, width // 4)
        logits = (ctypes.c_float * (64 * frames))()
        classes = tools.lib.haller_tools_reader_logits(tools.model, ink, width, logits)
        assert classes == v["classes"]
        produced = bytes(logits)[:4 * classes * frames]
        assert hashlib.sha256(produced).hexdigest() == strip["logits_sha256"], strip["label"]


def test_reader_agrees_with_the_float_reader():
    pytest.importorskip("torch", reason="the float reader is computed by PyTorch (pip install -e '.[train]')")
    import numpy as np

    from haller import vectors
    v = load_vectors("haller-2-reader-vectors.json")
    if v["weights_sha256"] not in FLOAT_READERS:
        pytest.skip("the checkout ships a reader whose float weights are not published here")
    recipe, name = FLOAT_READERS[v["weights_sha256"]]
    data = os.path.join(RECIPES, recipe, "data")
    path = os.path.join(data, name)
    with open(os.path.join(data, "SHA256SUMS")) as f:
        sums = {n: digest for digest, n in (line.split() for line in f if line.strip())}
    assert sha256(path) == sums[name]
    agreement = vectors.check_float(v["strips"], dict(np.load(path)))
    print(agreement)
    assert agreement["strips_checked"] > 0


def test_detector_vectors(tools):
    v = load_vectors("haller-2-detector-vectors.json")
    assert len(v["images"]) > 0
    maps = (ctypes.c_float * (DETECTOR_OUTPUTS * (DETECTOR_HEIGHT // 2) * (DETECTOR_WIDTH // 2)))()
    for image in v["images"]:
        pixels = zlib.decompress(base64.b64decode(image["image"]))
        assert len(pixels) == DETECTOR_WIDTH * DETECTOR_HEIGHT
        assert tools.lib.haller_tools_detector_maps(tools.model, pixels, maps) == 0
        assert hashlib.sha256(bytes(maps)).hexdigest() == image["maps_sha256"], image["label"]
