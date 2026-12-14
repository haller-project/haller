"""BIP39 English word list and mnemonic encoding of an entropy."""
import hashlib
import os

WORDS = [m.strip() for m in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "bip39_english.txt"))]


def mnemonic(entropy: bytes):
    # BIP39: entropy + first bits of SHA-256, split into 11-bit words
    n = len(entropy) * 8
    bits = int.from_bytes(entropy, "big") << (n // 32)
    bits |= hashlib.sha256(entropy).digest()[0] >> (8 - n // 32)
    n_words = (n + n // 32) // 11
    return [WORDS[(bits >> (11 * (n_words - 1 - i))) & 2047] for i in range(n_words)]
