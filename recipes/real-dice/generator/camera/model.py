"""Model of the SeedSigner camera (OV5647 "ZeroCam", fixed focus, picamera
JPEG quality 85) and adaptive degradation of a phone or webcam photo to
what a SeedSigner would have captured of the same page.

Adaptive: each quality measure (measure.py) of the photo is compared to the
target level of the Pi, and only the missing part is added. A photo that is
already as blurred or as noisy as the Pi is not degraded further on that
measure. Steps, in the order of the real capture chain:

1. working resolution: grayscale, 2592 px on the long side (the engine
   reads grayscale; the Pi still is 2592 x 1944);
2. optical blur: defocus disk (fixed-focus lens out of its focus distance),
   radius such that the edge blur reaches the target, none if the photo is
   already as blurred (a Gaussian blur is available for comparison: at the
   same edge width it harms the reading much less than real defocus);
3. sensor noise: white Gaussian noise, amplitude found so that the noise
   measured after step 4 on the image binned 2x2 reaches the target (the
   saved Pi photos went through the JPEG of the application, which removes
   most of the finest noise; the mid-scale noise is what survives and what
   the engine sees once a word is reduced);
4. JPEG quality 85, as returned by picamera to the application.

Not simulated: framing, perspective and the small preview of the Pi, lens
distortion, tone curve and vignetting (the provisional measures do not
separate them from the lighting and the page; see camera-model.json
"not_modelled").

The target ("profile") is camera-model.json: the blur and noise levels
measured on SeedSigner stills of written pages (good, median and poor
captures). The stills themselves are not part of this recipe.
"""
import io
import json
import math
import os

import numpy as np
from PIL import Image

from measure import blur_sigma, bin2, gaussian, noise_bands, to_working_gray

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROFILE = os.path.join(HERE, "camera-model.json")
JPEG_QUALITY = 85


def load_profile(path=DEFAULT_PROFILE, level="median"):
    p = json.load(open(path))
    return dict(p["targets"][level], level=level, version=p.get("version"), psf=p.get("psf", "disk"))


def esf_width(radius, sigma):
    """10-90 % width (pixels) of a straight step blurred by a defocus disk
    of `radius` followed by a Gaussian of `sigma` (1-D: line spread
    functions convolved, then integrated)."""
    step = 0.02
    half = radius + 5 * sigma + 3
    x = np.arange(-half, half + step, step)
    if radius > step:
        lsf = np.sqrt(np.clip(radius * radius - x * x, 0, None))
    else:
        lsf = (np.abs(x) < step / 2).astype(float)
    if sigma > step:
        g = np.exp(-0.5 * (x / sigma) ** 2)
        lsf = np.convolve(lsf, g, mode="same")
    esf = np.cumsum(lsf)
    esf /= esf[-1]
    return float(np.interp(0.9, esf, x) - np.interp(0.1, esf, x))


def disk_radius(target, current):
    """Radius of the defocus disk that, added to a photo whose edges have the
    Gaussian-equivalent blur `current`, gives edges of Gaussian-equivalent
    blur `target` (bisection on the step-edge width, independent of the
    content of the photo)."""
    want = 2.563 * target
    if esf_width(0, current) >= want:
        return 0.0
    lo, hi = 0.0, 4 * target + 2
    for _ in range(30):
        mid = (lo + hi) / 2
        if esf_width(mid, current) < want:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def disk_kernel(radius, oversample=8):
    """Normalized defocus disk, edges anti-aliased by oversampling."""
    r = int(math.ceil(radius)) + 1
    n = (2 * r + 1) * oversample
    c = (np.arange(n) + 0.5) / oversample - (r + 0.5)
    yy, xx = np.meshgrid(c, c, indexing="ij")
    fine = (xx * xx + yy * yy <= radius * radius).astype(np.float64)
    k = fine.reshape(2 * r + 1, oversample, 2 * r + 1, oversample).sum((1, 3))
    return k / k.sum()


def convolve_fft(a, k):
    """2-D convolution of `a` by the small kernel `k`, edges reflected."""
    r = k.shape[0] // 2
    p = np.pad(a, r, mode="reflect")
    shape = p.shape
    kp = np.zeros(shape, np.float64)
    kp[:k.shape[0], :k.shape[1]] = k
    kp = np.roll(kp, (-r, -r), (0, 1))
    out = np.fft.irfft2(np.fft.rfft2(p) * np.fft.rfft2(kp), s=shape)
    return out[r:r + a.shape[0], r:r + a.shape[1]].astype(np.float32)


def blur_to(gray, target, psf="disk", tol=0.15):
    """Extra optical blur so that the edge blur reaches `target` (Gaussian
    equivalent, pixels); nothing when the photo is already as blurred.

    psf="disk": defocus disk, the blur of a fixed-focus lens out of its
    focus distance; radius from the step-edge width (disk_radius).
    psf="gaussian": Gaussian, s_add = sqrt(target^2 - measured^2).
    Both are computed on the physics of a step edge rather than by a search
    on the measure: on thin pen strokes the measure grows slower than the
    blur, and a search would over-blur them. Returns (image, size added)."""
    b0 = blur_sigma(gray)
    if not (b0 < target):
        return gray, 0.0
    if psf == "gaussian":
        s = math.sqrt(target * target - b0 * b0)
        return gaussian(gray, s), s
    radius = disk_radius(target, b0)
    if radius < 0.3:
        return gray, 0.0
    out = convolve_fft(gray, disk_kernel(radius))
    if blur_sigma(out) <= target + tol:
        return out, radius
    # The measure of the sharp photo is a lower bound on thin strokes, so the
    # physical radius overshoots: search below it until the measure meets
    # the target (never above the physical radius).
    lo, hi = 0.0, radius
    for _ in range(6):
        mid = (lo + hi) / 2
        if blur_sigma(convolve_fft(gray, disk_kernel(mid))) < target:
            lo = mid
        else:
            hi = mid
    radius = (lo + hi) / 2
    return convolve_fft(gray, disk_kernel(radius)), radius


def add_noise(gray, amplitude, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(gray + amplitude * rng.standard_normal(gray.shape).astype(np.float32), 0, 255)


def noise_to(gray, target2, seed=0):
    """Adds white Gaussian noise before the JPEG compression of the Pi so
    that the noise measured after it, on the image binned 2x2, reaches
    `target2` (bisection on the amplitude); nothing when the photo is
    already as noisy. Returns (image after JPEG, amplitude)."""
    def after(amp):
        return jpeg(add_noise(gray, amp, seed)) if amp > 0 else jpeg(gray)
    base = after(0)
    if noise_bands(bin2(base))[0] >= target2:
        return base, 0.0
    lo, hi = 0.0, 2.0
    while noise_bands(bin2(after(hi)))[0] < target2 and hi < 32:
        lo, hi = hi, hi * 2
    for _ in range(7):
        mid = (lo + hi) / 2
        if noise_bands(bin2(after(mid)))[0] < target2:
            lo = mid
        else:
            hi = mid
    amp = (lo + hi) / 2
    return after(amp), amp


def jpeg(gray, quality=JPEG_QUALITY):
    buf = io.BytesIO()
    Image.fromarray(np.clip(gray + 0.5, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())), dtype=np.float32)


def as_seedsigner(image: Image.Image, profile=None, seed=0):
    """Returns (grayscale PIL image as a SeedSigner would see it, report)."""
    profile = profile or load_profile()
    gray = to_working_gray(image)
    before = dict(blur=blur_sigma(gray), noise=noise_bands(gray)[0], noise2=noise_bands(bin2(gray))[0])
    g, s_add = blur_to(gray, profile["blur"], profile.get("psf", "disk"))
    g, amp = noise_to(g, profile["noise2"], seed=seed)
    after = dict(blur=blur_sigma(g), noise=noise_bands(g)[0], noise2=noise_bands(bin2(g))[0])
    report = dict(profile=profile["level"], profile_values={k: profile[k] for k in ("blur", "noise", "noise2")},
                  before=before, added=dict(psf=profile.get("psf", "disk"), blur=s_add, noise=amp),
                  after=after)
    return Image.fromarray(np.clip(g + 0.5, 0, 255).astype(np.uint8)), report
