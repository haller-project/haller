"""Realistic lighting augmentations for photos of blank writing supports.

Applied to the photo BEFORE the simulated handwriting is placed: the ink then follows
the local brightness (place_writing.place_word), so shadow and tint stay
consistent between the paper and the ink.

Draw (one photo in three stays unmodified):
  temperature   white balance shifted to 2700 K (lamp) to 7500 K (overcast sky),
                by black-body RGB gains, applied in linear space;
  exposure      gain 0.55 to 1.45 in linear space, highlight clipping;
  shadow         soft cast shadow: random polygon (hand, phone) entering from
                one edge, wide Gaussian blur, darkening by 25 to 60 %;
  gradient      grazing light: linear gradient in a random direction, 0.55 to 1;
  dim        low light: gain 0.2 to 0.45, photon (Poisson) and read noise,
                chrominance noise, slight denoising blur.
Several effects can combine; the drawn parameters are returned.
"""
import math

import numpy as np
from scipy import ndimage


def srgb_lin(x):
    x = x / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_srgb(x):
    x = np.clip(x, 0, 1)
    return 255.0 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def rgb_kelvin(t):
    """RGB colour (0-1) of a black body at t kelvins (Tanner Helland approximation)."""
    t = t / 100.0
    r = 1.0 if t <= 66 else min(1.0, 1.292936 * (t - 60) ** -0.1332047)
    g = (0.3900816 * math.log(t) - 0.6318414) if t <= 66 else 1.1298909 * (t - 60) ** -0.0755148
    b = 1.0 if t >= 66 else (0.0 if t <= 19 else 0.5432068 * math.log(t - 10) - 1.1962541)
    return np.clip(np.array([r, g, b]), 0.05, 1.0)


def temperature(lin, t, ref=5500.0):
    g = rgb_kelvin(t) / rgb_kelvin(ref)
    g = g / g.mean()
    return lin * g


def shadow(shape, rng):
    h, w = shape
    border = rng.integers(4)
    n = int(rng.integers(4, 8))
    prof = rng.uniform(0.2, 0.6)
    pts = []
    for _ in range(n):
        u, v = rng.uniform(0, 1), rng.uniform(-0.2, prof)
        pts.append({0: (u, v), 1: (1 - v, u), 2: (u, 1 - v), 3: (v, u)}[int(border)])
    from PIL import Image, ImageDraw
    m = Image.new("L", (w, h), 0)
    hull = np.array(pts) * [w, h]
    c = hull.mean(0)
    hull = hull[np.argsort(np.arctan2(hull[:, 1] - c[1], hull[:, 0] - c[0]))]
    ImageDraw.Draw(m).polygon([tuple(p) for p in hull], fill=255)
    s = rng.uniform(0.02, 0.07) * max(h, w)
    m = ndimage.gaussian_filter(np.asarray(m, np.float32) / 255, s)
    force = rng.uniform(0.25, 0.6)
    return 1 - force * m, dict(border=int(border), force=round(float(force), 2), blur=round(float(s), 1))


def gradient(shape, rng):
    h, w = shape
    a = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w]
    p = (xx / w - 0.5) * math.cos(a) + (yy / h - 0.5) * math.sin(a)
    p = (p - p.min()) / max(1e-6, p.max() - p.min())
    bottom = rng.uniform(0.55, 0.9)
    return bottom + (1 - bottom) * p, dict(angle=round(math.degrees(a)), min=round(float(bottom), 2))


def augment(rgb, rng, p_raw=1 / 3, t_min=2700.0, t_max=7500.0):
    """rgb: float32 HxWx3 (0-255). Returns (augmented rgb, parameters). t_min, t_max: bounds of the drawn white
    balance (log-uniform)."""
    if rng.random() < p_raw:
        return rgb, dict(raw=True)
    lin = srgb_lin(rgb)
    par = {}
    if rng.random() < 0.7:
        t = float(np.exp(rng.uniform(np.log(t_min), np.log(t_max))))
        lin = temperature(lin, t)
        par["temperature"] = round(t)
    dim = rng.random() < 0.2
    if dim:
        g = rng.uniform(0.2, 0.45)
    else:
        g = float(np.exp(rng.normal(0, 0.2))) if rng.random() < 0.7 else 1.0
        g = float(np.clip(g, 0.55, 1.45))
    lin = lin * g
    par["exposure"] = round(g, 2)
    if rng.random() < 0.35:
        m, po = shadow(lin.shape[:2], rng)
        lin = lin * m[..., None]
        par["shadow"] = po
    if rng.random() < 0.35:
        m, pg = gradient(lin.shape[:2], rng)
        lin = lin * m[..., None]
        par["gradient"] = pg
    if dim:
        k = rng.uniform(150, 600)  # photons per linear unit: lower = noisier
        lin = rng.poisson(np.clip(lin, 0, 1) * k) / k
        lin = lin + rng.normal(0, rng.uniform(0.002, 0.01), lin.shape)
        chroma = ndimage.gaussian_filter(rng.normal(0, rng.uniform(0.004, 0.015), lin.shape), (2, 2, 0))
        lin = lin + chroma
        lin = ndimage.gaussian_filter(lin, (0.6, 0.6, 0))
        par["dim"] = dict(photons=round(float(k)))
    return lin_srgb(lin).astype(np.float32), par


def measurements(rgb):
    """Mean luminance (0-255) and apparent temperature (R/B ratio of the bright paper, in approximate kelvins)."""
    lum = rgb.mean(2)
    light_ = lum > np.percentile(lum, 70)
    r, b = rgb[..., 0][light_].mean(), rgb[..., 2][light_].mean()
    ratio = r / max(b, 1e-3)
    ts = np.exp(np.linspace(np.log(2000), np.log(10000), 200))
    rr = np.array([(rgb_kelvin(t)[0] / rgb_kelvin(t)[2]) / (rgb_kelvin(5500)[0] / rgb_kelvin(5500)[2]) for t in ts])
    t = float(ts[np.argmin(np.abs(rr - ratio))])
    return dict(luminance=round(float(lum.mean()), 1), temperature=round(t), r_b=round(float(ratio), 3))
