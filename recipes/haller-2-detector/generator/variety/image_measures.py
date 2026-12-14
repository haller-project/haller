"""Variety measurements on the final image (real photo or generated page), identical for both.

word_gaps(grey, quad): rectifies the word box (quadrilateral, top-left corner first) to a height of 64 px,
binarises it (Otsu), removes long horizontal strokes (printed line under the word, grid squares), then returns the
list of inner gaps between ink columns, relative to the height of the ink box. A column carries ink if it has at
least 2 black pixels (at 64 px height), so that isolated noise is not counted as a letter.
"""
import cv2
import numpy as np

H_NORM = 64


def rectify(grey, quad):
    q = np.asarray(quad, np.float32)
    w = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
    h = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    if h < 4 or w < 4:
        return None
    if h > w * 1.3:   # vertical word: the long side carries the text
        q = np.roll(q, -1, 0)
        w, h = h, w
    s = H_NORM / h
    W2 = max(8, int(round(w * s)))
    dst = np.float32([[0, 0], [W2 - 1, 0], [W2 - 1, H_NORM - 1], [0, H_NORM - 1]])
    M = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(grey, M, (W2, H_NORM), flags=cv2.INTER_AREA, borderValue=255)


def word_ink(crop):
    """Binary ink mask of a rectified word, without long horizontal strokes."""
    c = cv2.GaussianBlur(crop, (3, 3), 0)
    _, b = cv2.threshold(c, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if b.mean() > 0.6:      # very pale word or box without background: no measurement
        return None
    lon = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, crop.shape[1] // 3), 1)))
    return (b & (1 - lon)).astype(np.uint8)


def word_gaps(grey, quad):
    crop = rectify(grey, quad)
    if crop is None:
        return None
    b = word_ink(crop)
    if b is None:
        return None
    ys = np.nonzero(b.sum(1) >= 2)[0]
    if len(ys) < 8:
        return None
    hb = ys[-1] - ys[0] + 1
    col = b.sum(0) >= 2
    xs = np.nonzero(col)[0]
    if len(xs) < 4:
        return None
    c = col[xs[0]:xs[-1] + 1]
    runs, n = [], 0
    for v in c:
        if v:
            if n:
                runs.append(n)
            n = 0
        else:
            n += 1
    return [r / hb for r in runs]


def max_gap(grey, quad):
    b = word_gaps(grey, quad)
    if b is None:
        return None
    return max(b) if b else 0.0
