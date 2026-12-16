"""
The tests that compare the networks with SeedSigner's C code need a checkout of the SeedSigner fork
(https://github.com/haller-project/seedsigner-haller). Give its root directory in HALLER_SEEDSIGNER, or put its
`src` directory on PYTHONPATH:

    git clone https://github.com/haller-project/seedsigner-haller ../seedsigner
    HALLER_SEEDSIGNER=../seedsigner pytest tests

Without a checkout, these tests are skipped and say why.
"""
import os
import sys

SEEDSIGNER = os.environ.get("HALLER_SEEDSIGNER")
if SEEDSIGNER:
    sys.path.insert(0, os.path.join(os.path.abspath(SEEDSIGNER), "src"))
