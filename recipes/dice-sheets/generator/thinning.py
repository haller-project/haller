"""Zhang-Suen thinning of a 0/1 mask, bit-identical to the reference numpy implementation (model.thin_reference).

Three implementations with the same output:
  - a small C function compiled on first use with the system C compiler (cc), loaded through ctypes; the shared
    object is cached under $XDG_CACHE_HOME/haller-dice (or ~/.cache/haller-dice), keyed by the hash of the source;
  - a numpy fallback that looks the removal decision up in a 256-entry table per sub-iteration (used when no C
    compiler is available or HALLER_THIN=numpy);
  - the reference (model.thin_reference), kept for the identity test.

Rules of the reference: pixels outside the mask count as 0; each sub-iteration decides every removal from the image
as it was at the start of the sub-iteration; the loop ends after a full iteration (both sub-iterations) without a
removal.
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile

import numpy as np

C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* img: h x w, values 0/1, modified in place. Returns the number of iterations. */
int zs_thin(uint8_t *img, int h, int w) {
    int W = w + 2, H = h + 2, it = 0;
    uint8_t *p = (uint8_t *)calloc((size_t)W * H, 1);
    uint8_t *rm = (uint8_t *)malloc((size_t)h * w);
    if (!p || !rm) { free(p); free(rm); return -1; }
    for (int y = 0; y < h; y++) memcpy(p + (size_t)(y + 1) * W + 1, img + (size_t)y * w, w);
    for (;;) {
        int changed = 0;
        it++;
        for (int step = 0; step < 2; step++) {
            int any = 0;
            for (int y = 0; y < h; y++) {
                const uint8_t *r0 = p + (size_t)y * W, *r1 = r0 + W, *r2 = r1 + W;
                for (int x = 0; x < w; x++) {
                    uint8_t *o = rm + (size_t)y * w + x;
                    *o = 0;
                    if (!r1[x + 1]) continue;
                    int P2 = r0[x + 1], P3 = r0[x + 2], P4 = r1[x + 2], P5 = r2[x + 2];
                    int P6 = r2[x + 1], P7 = r2[x], P8 = r1[x], P9 = r0[x];
                    int B = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9;
                    if (B < 2 || B > 6) continue;
                    int A = (!P2 && P3) + (!P3 && P4) + (!P4 && P5) + (!P5 && P6) + (!P6 && P7) + (!P7 && P8)
                          + (!P8 && P9) + (!P9 && P2);
                    if (A != 1) continue;
                    int c = step == 0 ? (P2 * P4 * P6 == 0) && (P4 * P6 * P8 == 0)
                                      : (P2 * P4 * P8 == 0) && (P2 * P6 * P8 == 0);
                    if (c) { *o = 1; any = 1; }
                }
            }
            if (any) {
                for (int y = 0; y < h; y++) {
                    uint8_t *row = p + (size_t)(y + 1) * W + 1;
                    const uint8_t *m = rm + (size_t)y * w;
                    for (int x = 0; x < w; x++) if (m[x]) row[x] = 0;
                }
                changed = 1;
            }
        }
        if (!changed) break;
    }
    for (int y = 0; y < h; y++) memcpy(img + (size_t)y * w, p + (size_t)(y + 1) * W + 1, w);
    free(p); free(rm);
    return it;
}
"""

_LIB = None
_TRIED = False


def _load():
    """The compiled thinning function, or None (no compiler, build error, or HALLER_THIN=numpy)."""
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    if os.environ.get("HALLER_THIN") == "numpy":
        return None
    tag = hashlib.sha256(C_SOURCE.encode()).hexdigest()[:16]
    d = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "haller-dice")
    so = os.path.join(d, f"zs_thin_{tag}.so")
    try:
        if not os.path.exists(so):
            os.makedirs(d, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=d) as tmp:
                src = os.path.join(tmp, "zs_thin.c")
                open(src, "w").write(C_SOURCE)
                out = os.path.join(tmp, "zs_thin.so")
                subprocess.run([os.environ.get("CC", "cc"), "-O2", "-shared", "-fPIC", "-o", out, src],
                               check=True, capture_output=True)
                os.replace(out, so)   # atomic: concurrent processes may build at the same time
        lib = ctypes.CDLL(so)
        lib.zs_thin.restype = ctypes.c_int
        lib.zs_thin.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        _LIB = lib
    except (OSError, subprocess.CalledProcessError):
        _LIB = None
    return _LIB


def _tables():
    """Removal decision per 8-neighbour code (bit j = neighbour P2..P9 in that order), one table per sub-iteration."""
    t = np.zeros((2, 256), bool)
    for code in range(256):
        nb = [(code >> j) & 1 for j in range(8)]
        P2, P3, P4, P5, P6, P7, P8, P9 = nb
        B = sum(nb)
        A = sum(1 for j in range(8) if nb[j] == 0 and nb[(j + 1) % 8] == 1)
        ok = 2 <= B <= 6 and A == 1
        t[0, code] = ok and P2 * P4 * P6 == 0 and P4 * P6 * P8 == 0
        t[1, code] = ok and P2 * P4 * P8 == 0 and P2 * P6 * P8 == 0
    return t


_TABLES = None


def thin_numpy(m):
    """Zhang-Suen thinning by table lookup (same output as the reference)."""
    global _TABLES
    if _TABLES is None:
        _TABLES = _tables()
    img = m.astype(np.uint8).copy()
    while True:
        changed = False
        for step in (0, 1):
            p = np.pad(img, 1)
            code = (p[:-2, 1:-1] | (p[:-2, 2:] << 1) | (p[1:-1, 2:] << 2) | (p[2:, 2:] << 3) | (p[2:, 1:-1] << 4)
                    | (p[2:, :-2] << 5) | (p[1:-1, :-2] << 6) | (p[:-2, :-2] << 7))
            rm = (img == 1) & _TABLES[step][code]
            if rm.any():
                img[rm] = 0
                changed = True
        if not changed:
            return img


def thin(m):
    """Zhang-Suen thinning of a 0/1 mask: compiled when possible, else the numpy table version."""
    lib = _load()
    if lib is None:
        return thin_numpy(m)
    img = np.array(m, dtype=np.uint8, order="C", copy=True)
    if img.max(initial=0) > 1:
        raise ValueError("thin expects a 0/1 mask")
    if img.size and lib.zs_thin(img.ctypes.data, img.shape[0], img.shape[1]) < 0:
        return thin_numpy(m)
    return img
