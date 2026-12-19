"""Image operations of the phone-like ISP used by post_dice.py: lateral chromatic aberration, motion blur kernel,
tone curve and sRGB encoding."""
import math

import numpy as np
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
