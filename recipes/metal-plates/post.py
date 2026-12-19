"""Phone camera pipeline applied to the linear radiance rendered by scene.py.

Steps (linear scene-referred input, float16 H x W x 3):
  lens: lateral chromatic aberration, vignetting, slight blur (lens MTF), optional hand-shake motion blur;
  sensor: auto exposure, photon shot noise + read noise at the chosen ISO, per-channel gain (white balance);
  ISP: chroma denoise, luminance denoise, local tone mapping (shadow lift), tone curve, sharpening, sRGB;
  output: JPEG with chroma subsampling 4:2:0 at the chosen quality.

Usage: python post.py RADIANCE.npy OUT.jpg PARAMS.json
PARAMS keys (all optional): ev (exposure bias, stops), iso, wb_err [r, b] multipliers, vignette, ca_px,
blur_px, shake_px, shake_deg, sharpen, denoise, shadow_lift, quality, out_w.
"""
import json
import math
import sys

import numpy as np
from PIL import Image
from scipy import ndimage


def shift_scale(ch, s):
    """Radial scale of one channel around the centre (lateral chromatic aberration)."""
    h, w = ch.shape
    cy, cx = (h - 1) / 2, (w - 1) / 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return ndimage.map_coordinates(ch, [cy + (yy - cy) / s, cx + (xx - cx) / s], order=1, mode="nearest")


def motion_kernel(length, ang_deg):
    n = max(3, int(math.ceil(length)) | 1)
    k = np.zeros((n, n), np.float32)
    c = n // 2
    for t in np.linspace(-length / 2, length / 2, 4 * n):
        x = c + t * math.cos(math.radians(ang_deg))
        y = c + t * math.sin(math.radians(ang_deg))
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        for dy, wy in ((0, 1 - fy), (1, fy)):
            for dx, wx in ((0, 1 - fx), (1, fx)):
                if 0 <= y0 + dy < n and 0 <= x0 + dx < n:
                    k[y0 + dy, x0 + dx] += wx * wy
    return k / k.sum()


def tone(x, shoulder=0.85):
    """Phone-like global curve on [0, inf): linear toe, soft highlight roll-off, then slight S contrast."""
    y = np.where(x < shoulder, x, shoulder + (1 - shoulder) * np.tanh((x - shoulder) / (1 - shoulder)))
    y = np.clip(y, 0, 1)
    return y + 0.08 * np.sin(2 * math.pi * y) * y * (1 - y) * 2


def highlight(out, img, drive="max"):
    """Blend highlights towards white as channels saturate (sensor clipping), no coloured rims. drive selects the
    channel measure that starts the blend: "max" (largest channel; a saturated colour such as a lit red body turns
    white), "min" (smallest channel: every channel must saturate, as on a sensor, so a lit red stays red) or "lum"
    (luminance)."""
    x = np.clip(img, 0, None)
    v = x.max(-1) if drive == "max" else x.min(-1) if drive == "min" else x @ np.array([0.2126, 0.7152, 0.0722],
                                                                                         np.float32)
    ly = out @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    t = np.clip((v - 0.75) / 0.5, 0, 1)[..., None]
    return out * (1 - t) + np.maximum(out.max(-1, keepdims=True), ly[..., None]) * t


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def main():
    src, dst, pfile = sys.argv[1:4]
    p = json.load(open(pfile))
    rng = np.random.default_rng(p.get("rng", 0))
    img = np.load(src).astype(np.float32)
    img = np.nan_to_num(img, nan=0.0, posinf=50.0)
    h, w, _ = img.shape
    # Lens.
    ca = p.get("ca_px", 0.6)
    if ca:
        r = max(h, w) / 2
        img[..., 0] = shift_scale(img[..., 0], 1 + ca / r)
        img[..., 2] = shift_scale(img[..., 2], 1 - ca / r)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)) / math.sqrt(2)
    img *= (1 - p.get("vignette", 0.25) * rr ** 2)[..., None]
    if p.get("shake_px", 0) > 0.3:
        k = motion_kernel(p["shake_px"], p.get("shake_deg", 0))
        img = np.stack([ndimage.convolve(img[..., c], k, mode="nearest") for c in range(3)], -1)
    bl = p.get("blur_px", 0.5)
    if bl > 0:
        img = ndimage.gaussian_filter(img, (bl, bl, 0))
    # Exposure: phones meter on a centre-weighted mean and accept clipped specular highlights.
    lum = img @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    wgt = np.exp(-(rr / 0.6) ** 2)
    mean = float((lum * wgt).sum() / wgt.sum())
    expo = 0.20 / max(mean, 1e-6) * 2 ** p.get("ev", 0.0)
    img *= expo
    # White balance: grey-world estimate pulled toward neutral, plus a residual error.
    # Grey-world on mid-tones only (specular highlights and deep shadows excluded), gains bounded like a phone
    # AWB that trusts its illuminant estimate only partly.
    # Illuminant estimate: mix of grey-world on mid-tones and of the bright (specular) pixels, which on metal
    # scenes carry the colour of the light sources.
    lum2 = img @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    sel = (lum2 > np.percentile(lum2, 20)) & (lum2 < np.percentile(lum2, 90))
    hi = (lum2 > np.percentile(lum2, 95)) & (lum2 < np.percentile(lum2, 99.8))
    m = 0.4 * img[sel].mean(0) / img[sel].mean() + 0.6 * img[hi].mean(0) / img[hi].mean()
    gw = m[1] / np.maximum(m, 1e-6)
    s = p.get("awb_strength", 0.6)
    gains = np.clip(gw ** s, 0.8, 1.25) * np.array([p.get("wb_err", [1, 1])[0], 1, p.get("wb_err", [1, 1])[1]],
                                                   np.float32)
    img *= gains
    # Sensor noise in a raw-like domain (full well normalised to 1 at base exposure).
    iso = p.get("iso", 200)
    k = 1 / 1500 * iso / 100           # signal scale per electron (small phone pixels: few electrons)
    sig = np.sqrt(np.clip(img, 0, None) * k + (0.003 * iso / 100) ** 2)
    img = img + rng.standard_normal(img.shape).astype(np.float32) * sig
    # ISP denoise: chroma strongly, luminance lightly (phones smear fine texture).
    Y = img @ np.array([0.299, 0.587, 0.114], np.float32)
    C = img - Y[..., None]
    C = ndimage.gaussian_filter(C, (p.get("chroma_dn", 2.0),) * 2 + (0,))
    dn = p.get("denoise", 0.7)
    if dn > 0:
        Yb = ndimage.gaussian_filter(Y, dn)
        thr = 2 * np.sqrt(np.clip(Yb, 0, None) * k + (0.003 * iso / 100) ** 2)
        d = Y - Yb
        Y = Yb + d * np.clip(np.abs(d) / (thr + 1e-6), 0, 1)
    # Local tone mapping: lift shadows using a blurred luminance (HDR-style).
    Ybig = ndimage.gaussian_filter(np.clip(Y, 1e-4, None), max(h, w) / 40)
    lift = p.get("shadow_lift", 0.35)
    gain = np.power(np.clip(Ybig / 0.2, 0.05, 20), -lift * 0.5)
    Y2 = Y * gain
    img = (Y2[..., None] + C * gain[..., None])
    out = tone(np.clip(img, 0, None))
    # Highlights desaturate towards white as channels saturate (sensor clipping), no coloured rims.
    out = highlight(out, img, p.get("highlight_drive", "max"))
    out = srgb(out)
    # Sharpening on the display-referred luminance (halo-producing unsharp mask).
    sh = p.get("sharpen", 0.8)
    if sh > 0:
        Yd = out @ np.array([0.299, 0.587, 0.114], np.float32)
        blur = ndimage.gaussian_filter(Yd, p.get("sharpen_r", 1.2))
        out = out + sh * (Yd - blur)[..., None]
    out = np.clip(out, 0, 1)
    im = Image.fromarray((out * 255 + rng.uniform(0, 1, out.shape)).clip(0, 255).astype(np.uint8))
    if p.get("out_w") and p["out_w"] != w:
        im = im.resize((p["out_w"], round(h * p["out_w"] / w)), Image.LANCZOS)
    im.save(dst, quality=int(p.get("quality", 90)), subsampling=2, optimize=True)
    print("POST_DONE", dst, "exp", round(expo, 3), "gains", np.round(gains, 3).tolist())


if __name__ == "__main__":
    main()
