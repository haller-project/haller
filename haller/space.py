"""
Multitask readers (haller.train --space): 38 output classes, the 38th (index
37, haller.model.SPACE_CLASS) being the space between two written tokens.

SeedSigner's C library computes 37 classes. A 38-class quantized model is read
exactly with it by two networks that share all layers and differ only in the
rows of the output layer (each row of the output layer has its own scale, see
haller.quantize, so that rows can be taken apart without changing them):
- network A: rows 0-36 (blank, letters, digits);
- network B: row 37 (space) in place of row 0, rows 1-36 unchanged.
The logits of A and the first logit of B are the 38 logits of the model. The
cost of the convolutions is paid twice: this is for measurements, not for the
device.

SpaceModel.log_probs returns 37 classes, the space merged into the blank
(log-sum of both): the input of the decoders of SeedSigner (BIP39 words, line
numbers, fingerprints), for which a space is a frame with no character.
SpaceModel.log_probs38 returns the 38 classes.
"""
import numpy as np

from .model import NUM_CLASSES, SPACE_CLASS


def classes(weights) -> int:
    """Number of output classes of quantized or float weights (path or dictionary)."""
    w = dict(np.load(weights)) if isinstance(weights, (str, bytes)) or hasattr(weights, "read") else weights
    return int(np.asarray(w["out.weight"]).shape[0])


def split(q: dict) -> tuple[dict, dict]:
    """Quantized 38-class weights -> the 37-class weights of networks A and B (see the module docstring)."""
    a, b = dict(q), dict(q)
    rows_a = np.arange(NUM_CLASSES)
    rows_b = np.concatenate([[SPACE_CLASS], np.arange(1, NUM_CLASSES)])
    for k in ("out.weight", "out.scale", "out.bias"):
        a[k] = np.ascontiguousarray(np.asarray(q[k])[rows_a])
        b[k] = np.ascontiguousarray(np.asarray(q[k])[rows_b])
    return a, b


def _load(weights) -> dict:
    if isinstance(weights, dict):
        return weights
    with np.load(weights) as d:
        return {k: d[k] for k in d.files}


class SpaceModel:
    """Reads a 38-class quantized model with the C library (two 37-class networks)."""

    def __init__(self, weights):
        from . import native
        a, b = split(_load(weights))
        self.a, self.b = native.word_model(a), native.word_model(b)

    def logits38(self, ink: np.ndarray) -> np.ndarray:
        za = self.a.logits(ink)
        zb = self.b.logits(ink)
        return np.concatenate([za, zb[:1]], 0)

    def log_probs38(self, ink: np.ndarray) -> np.ndarray:
        z = self.logits38(ink).astype(np.float64)
        z -= z.max(0, keepdims=True)
        z -= np.log(np.exp(z).sum(0, keepdims=True))
        return z.astype(np.float32)

    def log_probs(self, ink: np.ndarray) -> np.ndarray:
        """37 classes, the space merged into the blank."""
        return merge(self.log_probs38(ink))


def merge(lp38: np.ndarray) -> np.ndarray:
    """(38, frames) log-probabilities -> (37, frames), the space merged into the blank."""
    out = lp38[:NUM_CLASSES].copy()
    out[0] = np.logaddexp(lp38[0], lp38[SPACE_CLASS])
    return out


def word_model(weights):
    """haller.native.word_model, or SpaceModel for 38-class weights: an object with log_probs (37 classes)."""
    from . import native
    w = _load(weights)
    return SpaceModel(w) if classes(w) > NUM_CLASSES else native.word_model(w)


def greedy(lp38: np.ndarray) -> str:
    """Best path decoding of 38-class log-probabilities (blank removed, repeats collapsed): text read, spaces kept."""
    from .model import ALPHABET
    best = lp38.argmax(0)
    out, prev = [], 0
    for k in best:
        if k != prev and k != 0:
            out.append(" " if k == SPACE_CLASS else ALPHABET[k - 1])
        prev = k
    return "".join(out)


__all__ = ["SpaceModel", "classes", "greedy", "merge", "split", "word_model"]
