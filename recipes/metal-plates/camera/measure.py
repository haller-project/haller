"""Image quality measurements used by the SeedSigner camera model: blur, noise, tone and vignetting of a photo of a written
seed, measured on the grayscale image brought to the working resolution of
the engine (2592 px on the long side, the OV5647 still resolution).

Only numpy and Pillow are used.

Measures (all at 2592 px on the long side):
- blur: equivalent Gaussian blur, in pixels, of the ink edges, from the
  median 10-90 % width of their profile across the edge.
  This is the "sharpness index" stored by the site (lower is sharper).
- noise: standard deviation of the sensor noise in 8-bit units, estimated
  in flat areas (Immerkaer operator), overall and by brightness band;
  noise2: the same on the image binned 2x2 (coarse-scale noise).
- paper, ink: brightness of the paper (90th percentile) and of the ink
  (1st percentile of the dark strokes), 8-bit units; contrast = (paper - ink) / paper.
- vignetting: relative brightness of the paper at the corners of the frame
  against the centre, from a radial fit on bright flat blocks.
"""
import math

import numpy as np
from PIL import Image

LONG_SIDE = 2592
MIN_STEPS = 40


def to_working_gray(image: Image.Image, long_side: int = LONG_SIDE) -> np.ndarray:
    """Grayscale float32 array in 0..255, resized so that the long side is
    `long_side` (up or down, Lanczos)."""
    gray = image.convert("L")
    scale = long_side / max(gray.size)
    if abs(scale - 1) > 1e-3:
        gray = gray.resize((round(gray.width * scale), round(gray.height * scale)), Image.LANCZOS)
    return np.asarray(gray, dtype=np.float32)


def gaussian_kernel(sigma: float) -> np.ndarray:
    radius = max(1, int(math.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def convolve_separable(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Convolution of a 2-D array by the separable kernel k (x) k, edges reflected."""
    r = len(k) // 2
    p = np.pad(a, ((0, 0), (r, r)), mode="reflect")
    out = np.zeros_like(a)
    for j, w in enumerate(k):
        out += w * p[:, j:j + a.shape[1]]
    p = np.pad(out, ((r, r), (0, 0)), mode="reflect")
    out2 = np.zeros_like(a)
    for j, w in enumerate(k):
        out2 += w * p[j:j + a.shape[0], :]
    return out2


def gaussian(a: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.05:
        return a.copy()
    return convolve_separable(a, gaussian_kernel(sigma))


def gradient_magnitude(a: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude (same shape, zero on the border)."""
    g = np.zeros_like(a)
    c = a[1:-1, 1:-1]
    gx = (a[:-2, 2:] + 2 * a[1:-1, 2:] + a[2:, 2:]) - (a[:-2, :-2] + 2 * a[1:-1, :-2] + a[2:, :-2])
    gy = (a[2:, :-2] + 2 * a[2:, 1:-1] + a[2:, 2:]) - (a[:-2, :-2] + 2 * a[:-2, 1:-1] + a[:-2, 2:])
    g[1:-1, 1:-1] = np.hypot(gx, gy) / 8
    del c
    return g


def local_max3(a: np.ndarray) -> np.ndarray:
    """Mask of the pixels equal to the maximum of their 3x3 neighbourhood."""
    p = np.pad(a, 1, mode="edge")
    m = a.copy()
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            np.maximum(m, p[dy:dy + a.shape[0], dx:dx + a.shape[1]], out=m)
    return a >= m


def bilinear(a: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Values of `a` at the real coordinates (y, x), clipped to the image."""
    h, w = a.shape
    y = np.clip(y, 0, h - 1.001)
    x = np.clip(x, 0, w - 1.001)
    y0, x0 = np.floor(y).astype(np.int64), np.floor(x).astype(np.int64)
    fy, fx = y - y0, x - x0
    return ((1 - fy) * ((1 - fx) * a[y0, x0] + fx * a[y0, x0 + 1])
            + fy * ((1 - fx) * a[y0 + 1, x0] + fx * a[y0 + 1, x0 + 1]))


def edge_widths(gray: np.ndarray, points: int = 4000, half: int = 40, min_step: float = 0.35):
    """10-90 % rise distance (pixels) of the ink/paper edges.

    Edge points are the local maxima of the gradient of the image smoothed by
    1 px, strongest first. The profile across each edge is sampled along the
    gradient (dark side to bright side, +/- `half` px); its dark level is the
    minimum on the dark side and its bright level the maximum on the bright
    side. Only edges whose step is at least `min_step` of the global
    paper-ink range are kept, which keeps the pen strokes and drops the
    texture of the paper and the noise."""
    a = gaussian(gray, 1.0)
    h, w = a.shape
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    gx[:, 1:-1] = (a[:, 2:] - a[:, :-2]) / 2
    gy[1:-1, :] = (a[2:, :] - a[:-2, :]) / 2
    mag = np.hypot(gx, gy)
    border = half + 2
    mask = np.zeros(mag.shape, bool)
    mask[border:-border, border:-border] = True
    mask &= local_max3(mag) & (mag > 0)
    ys, xs = np.nonzero(mask)
    if ys.size < 50:
        return np.array([]), np.array([], bool)
    order = np.argsort(mag[ys, xs])[::-1][:points * 4]
    ys, xs = ys[order], xs[order]
    paper, ink, _ = tone(gray)
    rng = max(paper - ink, 1.0)
    t = np.arange(-half, half + 1, 0.5, dtype=np.float32)
    uy = gy[ys, xs] / mag[ys, xs]
    ux = gx[ys, xs] / mag[ys, xs]
    prof = bilinear(gray, ys[:, None] + uy[:, None] * t[None, :], xs[:, None] + ux[:, None] * t[None, :])
    mid = len(t) // 2
    lo = prof[:, :mid + 1].min(1)
    hi = prof[:, mid:].max(1)
    keep = (hi - lo) >= min_step * rng
    prof, lo, hi = prof[keep][:points], lo[keep][:points], hi[keep][:points]
    if len(prof) < 30:
        return np.array([]), np.array([], bool)
    norm = (prof - lo[:, None]) / (hi - lo)[:, None]
    widths, steps = [], []
    plateau = 6  # samples of 0.5 px: 3 px
    for p in norm:
        # crossings nearest to the centre, walking outwards
        i10 = mid
        while i10 > 0 and p[i10] > 0.1:
            i10 -= 1
        i90 = mid
        while i90 < len(p) - 1 and p[i90] < 0.9:
            i90 += 1
        # sub-sample interpolation of the crossings
        a10 = i10 + (0.1 - p[i10]) / (p[i10 + 1] - p[i10]) if p[i10 + 1] != p[i10] else i10
        a90 = i90 - (p[i90] - 0.9) / (p[i90] - p[i90 - 1]) if p[i90] != p[i90 - 1] else i90
        widths.append((a90 - a10) * 0.5)
        # a true step: flat on both sides beyond the crossings (the stroke is
        # wider than the blur, so its width does not limit the rise)
        dark = p[max(i10 - plateau, 0):i10 + 1]
        bright = p[i90:i90 + plateau + 1]
        steps.append(i10 >= plateau and i90 + plateau < len(p) and dark.max() < 0.15 and bright.min() > 0.85)
    return np.array(widths), np.array(steps, bool)


def blur_sigma(gray: np.ndarray, detail: bool = False):
    """Equivalent Gaussian blur (pixels) of the ink edges: median 10-90 %
    edge width divided by 2.563 (10-90 % width of a step blurred by a
    Gaussian of standard deviation 1).

    Only true steps are used when there are at least MIN_STEPS of them
    (edges flat on both sides: strokes wider than the blur, edges of the
    page or of the card). A pen stroke narrower than the blur limits the
    rise and would make the blur look smaller than it is; without enough
    steps, all the edges are used and the estimate is a lower bound."""
    w, steps = edge_widths(gray)
    if w.size == 0:
        return (float("nan"), 0) if detail else float("nan")
    use = w[steps] if steps.sum() >= MIN_STEPS else w
    s = float(np.median(use)) / 2.563
    return (s, int(steps.sum())) if detail else s


def noise_bands(gray: np.ndarray, bands=(0, 64, 96, 128, 160, 192, 256)):
    """Noise standard deviation (Immerkaer 1996) in flat areas, overall and by
    brightness band. Returns (overall, {band_low: (sigma, pixel count)})."""
    a = gray
    lap = (a[:-2, :-2] - 2 * a[:-2, 1:-1] + a[:-2, 2:]
           - 2 * a[1:-1, :-2] + 4 * a[1:-1, 1:-1] - 2 * a[1:-1, 2:]
           + a[2:, :-2] - 2 * a[2:, 1:-1] + a[2:, 2:])
    smooth = gaussian(a, 1.5)
    grad = gradient_magnitude(smooth)[1:-1, 1:-1]
    level = smooth[1:-1, 1:-1]
    flat = grad <= np.percentile(grad, 50)
    k = math.sqrt(math.pi / 2) / 6
    absl = np.abs(lap)
    out = {}
    for lo, hi in zip(bands[:-1], bands[1:]):
        m = flat & (level >= lo) & (level < hi)
        n = int(m.sum())
        out[lo] = (float(k * absl[m].mean()) if n > 2000 else None, n)
    overall = float(k * absl[flat].mean())
    return overall, out


def bin2(gray: np.ndarray) -> np.ndarray:
    """Mean of 2x2 blocks: the coarse-scale noise (blotches left by the
    demosaicing and the denoising of the camera) is measured on it."""
    h, w = (gray.shape[0] // 2) * 2, (gray.shape[1] // 2) * 2
    g = gray[:h, :w]
    return (g[0::2, 0::2] + g[1::2, 0::2] + g[0::2, 1::2] + g[1::2, 1::2]) / 4


def tone(gray: np.ndarray):
    """Paper level (90th percentile), ink level (1st percentile of the pixels
    darker than half the paper, or 1st percentile overall when there are
    few), contrast."""
    paper = float(np.percentile(gray, 90))
    dark = gray[gray < 0.6 * paper]
    ink = float(np.percentile(dark, 5)) if dark.size > 5000 else float(np.percentile(gray, 1))
    return paper, ink, (paper - ink) / paper if paper > 0 else 0.0


def vignetting(gray: np.ndarray, block: int = 48):
    """Corner/centre brightness ratio of the paper: the image is cut into
    blocks, the bright and flat blocks (paper) give their 75th percentile, and
    a model L = L0 * (1 - k r^2) is fitted, r = 1 at the corners. Returns
    1 - k (1 = no vignetting), or None if the paper is not spread enough."""
    h, w = gray.shape
    ny, nx = h // block, w // block
    a = gray[:ny * block, :nx * block].reshape(ny, block, nx, block).transpose(0, 2, 1, 3).reshape(ny, nx, -1)
    p75 = np.percentile(a, 75, axis=2)
    spread = np.percentile(a, 90, axis=2) - np.percentile(a, 10, axis=2)
    yy, xx = np.mgrid[0:ny, 0:nx]
    cy, cx = (ny - 1) / 2, (nx - 1) / 2
    r2 = (((yy - cy) * block) ** 2 + ((xx - cx) * block) ** 2) / ((h / 2) ** 2 + (w / 2) ** 2)
    ref = np.percentile(p75, 90)
    paper = (p75 > 0.55 * ref) & (spread < 0.25 * ref)
    if paper.sum() < 30 or r2[paper].max() < 0.4 or r2[paper].min() > 0.15:
        return None
    x, y = r2[paper], p75[paper]
    A = np.stack([np.ones_like(x), x], 1)
    (l0, slope), *_ = np.linalg.lstsq(A, y, rcond=None)
    if l0 <= 0:
        return None
    return float(1 + slope / l0)


def measure(image: Image.Image) -> dict:
    """All the measures of a photo, at 2592 px on the long side."""
    gray = to_working_gray(image)
    return measure_gray(gray)


def measure_gray(gray: np.ndarray) -> dict:
    paper, ink, contrast = tone(gray)
    noise, bands = noise_bands(gray)
    return dict(blur=blur_sigma(gray), noise=noise, noise2=noise_bands(bin2(gray))[0],
                noise_bands={k: v[0] for k, v in bands.items()},
                paper=paper, ink=ink, contrast=contrast, vignetting=vignetting(gray),
                size=list(gray.shape[::-1]))


def sharpness_index(image: Image.Image) -> float | None:
    """Sharpness index stored by the collection site: the equivalent blur in
    pixels at 2592 px on the long side, rounded to 0.1 (lower is sharper)."""
    s = blur_sigma(to_working_gray(image))
    return None if math.isnan(s) else round(s, 1)
