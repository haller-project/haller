"""
Word strips of the real-word lots of the Haller-2 reader: the word image
normalization and the perspective crop of the SeedSigner fork as they were
when these lots were made (handwriting engine of the fork's detector branch,
28 November 2026), kept here so that haller.realwords rebuilds the same
strips whatever the current engine does.

Copied from src/seedsigner/helpers/handwriting/preprocess.py (normalize_word,
locate_word and their helpers) and detector.py / page.py (rectified_crop,
homography). The fork could compute box_mean, remove_long_runs and the
percentile in its C library; these are the numpy versions, which give the
same results.

Results also depend on numpy and Pillow (image reduction and resampling):
the lots were made with numpy 2.5.5 and Pillow 13.0.0 (Python 3.14). An
earlier engine (the Haller-1 release) removes ruled lines with another
threshold and changes about 1 % of the strips.
"""
import numpy as np
from PIL import Image

INPUT_HEIGHT = 32
MAX_INPUT_WIDTH = 256

# Lines are reduced to at most this height before processing
WORKING_HEIGHT = 64

# Ruled and printed lines removed by locate_word: horizontal runs from RULE_TEXT_HEIGHTS text heights on, the text
# height taken as the height of the crop divided by RULE_CROP_HEIGHTS
RULE_TEXT_HEIGHTS = 3.0
RULE_CROP_HEIGHTS = 1.6


def box_mean(a: np.ndarray, radius: int) -> np.ndarray:
    """Mean over a (2r+1) x (2r+1) window, edges replicated (integral image)."""
    k = 2 * radius + 1
    p = np.pad(a, radius + 1, mode="edge").astype(np.float64)
    s = p.cumsum(0).cumsum(1)
    total = s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]
    return (total / (k * k))[:a.shape[0], :a.shape[1]].astype(np.float32)


def remove_long_runs(mask: np.ndarray, min_length: int) -> np.ndarray:
    """Removes horizontal runs of ink longer than `min_length` (ruled and printed lines)."""
    starts = mask.copy()
    starts[:, 1:] &= ~mask[:, :-1]
    run_ids = np.cumsum(starts.ravel()).reshape(mask.shape) * mask
    lengths = np.bincount(run_ids.ravel())
    lengths[0] = 0
    return mask & ~(lengths >= min_length)[run_ids]


def text_rows(mask: np.ndarray):
    """Rows of the main line of text: the heaviest block of consecutive inked rows, extended while ink
    continues (ascenders, descenders)."""
    profile = mask.sum(1)
    if profile.max() == 0:
        return None
    active = np.append(profile > max(2, 0.08 * profile.max()), False)
    blocks, start = [], None
    for y, on in enumerate(active):
        if on and start is None:
            start = y
        elif not on and start is not None:
            if blocks and start - blocks[-1][1] <= 2:
                blocks[-1][1] = y
            else:
                blocks.append([start, y])
            start = None
    if not blocks:
        return None
    y0, y1 = max(blocks, key=lambda b: profile[b[0]:b[1]].sum())
    while y0 > 0 and profile[y0 - 1] > 0:
        y0 -= 1
    while y1 < len(profile) and profile[y1] > 0:
        y1 += 1
    return y0, y1


def word_columns(mask: np.ndarray, height: int):
    """Inked columns of the word: groups of columns separated by gaps wider than the line height; groups
    holding less than 3 % of the ink are dropped."""
    ink_per_column = mask.sum(0)
    columns = np.nonzero(ink_per_column)[0]
    if columns.size == 0:
        return None
    groups = np.split(columns, np.nonzero(np.diff(columns) > height)[0] + 1)
    total = ink_per_column.sum()
    kept = [g for g in groups if ink_per_column[g].sum() >= 0.03 * total]
    return np.concatenate(kept) if kept else None


def normalize_word(line: Image.Image):
    """Ink map (uint8, INPUT_HEIGHT x width, width <= MAX_INPUT_WIDTH) of the word written on `line`, or None
    if no ink is found."""
    line = line.convert("L")
    if line.height > WORKING_HEIGHT:
        line = line.reduce(-(-line.height // WORKING_HEIGHT))
    a = np.asarray(line, np.float32)

    # ink relative to the local paper brightness
    background = box_mean(a, max(4, line.height // 4))
    ink = np.clip((background - a) / np.maximum(0.5 * background, 1), 0, 1)

    # ink pixels: threshold adapted to the contrast of the darkest strokes
    strongest = np.percentile(ink, 99.5)
    if strongest < 0.08:
        return None
    threshold = max(0.06, 0.35 * strongest)
    mask = ink > threshold

    # ruled and printed lines, found on a more permissive mask, removed with one pixel of margin
    faint = ink > 0.5 * threshold
    rule = line.width // 4 if RULE_TEXT_HEIGHTS is None else int(RULE_TEXT_HEIGHTS * line.height / RULE_CROP_HEIGHTS)
    long_runs = faint & ~remove_long_runs(faint, max(24, rule))
    long_runs[1:] |= long_runs[:-1]
    long_runs[:-1] |= long_runs[1:]
    mask &= ~long_runs

    rows = text_rows(mask)
    if rows is None:
        return None
    y0, y1 = rows
    height = y1 - y0
    columns = word_columns(mask[y0:y1], height)
    if columns is None:
        return None
    margin_y, margin_x = int(0.15 * height), int(0.2 * height)
    y0, y1 = max(0, y0 - margin_y), min(a.shape[0], y1 + margin_y + 1)
    x0, x1 = max(0, columns[0] - margin_x), min(a.shape[1], columns[-1] + margin_x + 1)

    word = (ink * mask)[y0:y1, x0:x1]
    width = int(round(word.shape[1] * INPUT_HEIGHT / word.shape[0]))
    width = min(max(width, 8), MAX_INPUT_WIDTH)
    resized = Image.fromarray((word * 255).astype(np.uint8)).resize((width, INPUT_HEIGHT), Image.BILINEAR)
    return np.asarray(resized)


def homography(src: list, dst: list) -> np.ndarray:
    """Pillow PERSPECTIVE coefficients mapping the points dst (output) to the points src (input)."""
    a, b = [], []
    for (u, v), (x, y) in zip(dst, src):
        a.append([u, v, 1, 0, 0, 0, -x * u, -x * v])
        b.append(x)
        a.append([0, 0, 0, u, v, 1, -y * u, -y * v])
        b.append(y)
    if len(src) > 4:
        return np.linalg.lstsq(np.array(a, float), np.array(b, float), rcond=None)[0]
    return np.linalg.solve(np.array(a, float), np.array(b, float))


def rectified_crop(photo: Image.Image, quad: list, fill: int) -> Image.Image:
    """Quad (clockwise from the top left) cut out and straightened."""
    q = np.array(quad)
    w = max(4, int(round((np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2)))
    h = max(4, int(round((np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2)))
    coefficients = homography([tuple(p) for p in q], [(0, 0), (w, 0), (w, h), (0, h)])
    return photo.transform((w, h), Image.PERSPECTIVE, coefficients, Image.BILINEAR, fillcolor=fill)
