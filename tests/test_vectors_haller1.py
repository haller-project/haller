"""
Haller-1: the reference vectors of the word models shipped in SeedSigner
(resources/handwriting/*-vectors.json) match SeedSigner's Haller-1 C library,
and the quantized models agree with the float models they come from
(haller.vectors.check_float).

The Haller-1 word library (seedsigner.helpers.handwriting) is no longer in the
current SeedSigner fork, which runs the Haller-2 engine (tests/test_vectors.py).
These tests run on a checkout of the fork at a commit that still has it, the
one the Haller-2 reader recipe uses for its per-epoch evaluation:

    git clone https://github.com/haller-project/seedsigner-haller ../seedsigner-h1
    git -C ../seedsigner-h1 checkout ee63ab3
    HALLER_SEEDSIGNER=../seedsigner-h1 pytest tests/test_vectors_haller1.py

Without such a checkout they are skipped. The Haller-1 release, with its
recipe and these tests, is kept at tag haller-1.

The float models of Haller-1 are in recipes/haller-1/data; HALLER_FLOAT
("NAME=FLOAT.npz,...", NAME being the weights file without .npz) checks other
ones.
"""
import glob
import json
import os

import numpy as np
import pytest

seedsigner_native = pytest.importorskip(
    "seedsigner.helpers.handwriting.native",
    reason="no SeedSigner checkout with the Haller-1 word library (commit ee63ab3): see the docstring")

from haller import native, vectors  # noqa: E402  (needs the library imported above)

RESOURCES = os.path.join(os.path.dirname(seedsigner_native.__file__), "..", "..", "..", "resources", "handwriting")
# vectors of the word models (with "strips"); the detector's are checked by its own tests
FILES = [p for p in sorted(glob.glob(os.path.join(RESOURCES, "*-vectors.json"))) if "strips" in json.load(open(p))]
RECIPES = os.path.join(os.path.dirname(__file__), "..", "recipes", "haller-1", "data")
FLOAT = {name: os.path.join(RECIPES, f"{name}-float.npz") for name in ("haller-1-capitals", "haller-1-lowercase")}
FLOAT.update(item.split("=", 1) for item in os.environ.get("HALLER_FLOAT", "").split(",") if item)


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_vectors(path):
    with open(path) as f:
        v = json.load(f)
    weights = os.path.join(RESOURCES, v["weights"])
    model, decoder = native.word_model(weights), native.Decoder()
    for entry in v["strips"]:
        out = vectors.c_outputs(model, decoder, vectors.decode_ink(entry))
        assert {k: entry[k] for k in out} == out, entry["label"]
    name = v["weights"][:-len(".npz")]
    if name in FLOAT:
        print(vectors.check_float(v["strips"], dict(np.load(FLOAT[name]))))


def test_files_found():
    assert len(FILES) >= 2
