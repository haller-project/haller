"""Camera pipeline and ground truth of rendered dice scenes (output of scene_dice.py).

Per scene PREFIX (PREFIX.exr, PREFIX.idx.exr, PREFIX.json) it writes:
  PREFIX.jpg        colour photo at render resolution (phone-like ISP of isp_ops.py: exposure, white
                    balance, sensor noise, denoise, tone curve, sharpening, JPEG);
  PREFIX.pi.jpg     SeedSigner capture: the colour photo resized to the OV5647 still (2592 x 1944), then
                    camera/model.py (gray, measured Pi blur and noise, JPEG 85); Pi camera scenes only;
  PREFIX.det.png    detector view: the capture fitted into 384 x 288 with a BOX filter (as the engine does);
  PREFIX.truth.json per die: value, cocked, tilt, top-face corners and centre, box (capture pixels), visible
                    fraction of the die and of its top face, reading-order rank; per scene: order rule, camera.

    python post_dice.py SCENES_DIR [--ids 000000,...] [--workers 2] [--level mix] [--keep-exr] [--redo]

The camera parameters are drawn from a generator seeded by the scene id (reproducible).
"""
import argparse
import json
import math
import zlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "camera"))
import exr_io  # noqa: E402

SS = (2592, 1944)
DET = (384, 288)
LEVELS = ["good", "median", "median", "poor"]


def isp(img, p, guard_mask=None):
    """Phone-like ISP: lens (chromatic aberration, vignetting, blur, hand shake), auto exposure, white balance, sensor
    noise, chroma and luminance denoise, local tone mapping, tone curve, sharpening. With p["clip_guard"] and
    guard_mask (pixels of the dice), the exposure is lowered when needed so that the 90th percentile of the largest
    channel over the dice stays at or below clip_guard (subject metering: white or red dice do not clip; specular
    highlights may still clip)."""
    import isp_ops as mp
    rng = np.random.default_rng(p.get("rng", 0))
    img = np.nan_to_num(img.astype(np.float32), nan=0.0, posinf=50.0)
    h, w, _ = img.shape
    ca = p.get("ca_px", 0.4)
    if ca:
        r = max(h, w) / 2
        img[..., 0] = mp.shift_scale(img[..., 0], 1 + ca / r)
        img[..., 2] = mp.shift_scale(img[..., 2], 1 - ca / r)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)) / math.sqrt(2)
    img *= (1 - p.get("vignette", 0.25) * rr ** 2)[..., None]
    if p.get("shake_px", 0) > 0.3:
        k = mp.motion_kernel(p["shake_px"], p.get("shake_deg", 0))
        img = np.stack([ndimage.convolve(img[..., c], k, mode="nearest") for c in range(3)], -1)
    bl = p.get("blur_px", 0.5)
    if bl > 0:
        img = ndimage.gaussian_filter(img, (bl, bl, 0))
    lum = img @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    wgt = np.exp(-(rr / 0.6) ** 2)
    mean = float((lum * wgt).sum() / wgt.sum())
    expo = p.get("ae_target", 0.20) / max(mean, 1e-6) * 2 ** p.get("ev", 0.0)
    if p.get("clip_guard") and guard_mask is not None and guard_mask.any():
        top = float(np.percentile(img[guard_mask].max(-1), 90))
        if top * expo > p["clip_guard"]:
            p["clip_guard_scale"] = round(p["clip_guard"] / (top * expo), 4)
            expo = p["clip_guard"] / top
    img *= expo
    lum2 = img @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    sel = (lum2 > np.percentile(lum2, 20)) & (lum2 < np.percentile(lum2, 90))
    hi = (lum2 > np.percentile(lum2, 95)) & (lum2 < np.percentile(lum2, 99.8))
    m = 0.6 * img[sel].mean(0) / img[sel].mean() + 0.4 * img[hi].mean(0) / max(img[hi].mean(), 1e-6)
    gw = m[1] / np.maximum(m, 1e-6)
    s = p.get("awb_strength", 0.8)
    gains = np.clip(gw ** s, 0.75, 1.35) * np.array([p.get("wb_err", [1, 1])[0], 1, p.get("wb_err", [1, 1])[1]],
                                                    np.float32)
    img *= gains
    iso = p.get("iso", 200)
    k = 1 / 1500 * iso / 100
    if iso > 0:
        sig = np.sqrt(np.clip(img, 0, None) * k + (0.003 * iso / 100) ** 2)
        img = img + rng.standard_normal(img.shape).astype(np.float32) * sig
    Y = img @ np.array([0.299, 0.587, 0.114], np.float32)
    C = img - Y[..., None]
    if p.get("chroma_dn", 2.0) > 0:
        C = ndimage.gaussian_filter(C, (p.get("chroma_dn", 2.0),) * 2 + (0,))
    dn = p.get("denoise", 0.7)
    if dn > 0 and iso > 0:
        Yb = ndimage.gaussian_filter(Y, dn)
        thr = 2 * np.sqrt(np.clip(Yb, 0, None) * k + (0.003 * iso / 100) ** 2)
        d = Y - Yb
        Y = Yb + d * np.clip(np.abs(d) / (thr + 1e-6), 0, 1)
    Ybig = ndimage.gaussian_filter(np.clip(Y, 1e-4, None), max(h, w) / 40)
    lift = p.get("shadow_lift", 0.3)
    gain = np.power(np.clip(Ybig / 0.2, 0.05, 20), -lift * 0.5)
    img = Y[..., None] * gain[..., None] + C * gain[..., None]
    out = mp.tone(np.clip(img, 0, None))
    out = mp.highlight(out, img, p.get("highlight_drive", "max"))
    out = mp.srgb(out)
    if p.get("contrast", 1.0) != 1.0:
        # Camera tone curve with more contrast (phone and Pi ISPs stretch mid-tones, clip whites and blacks).
        out = np.clip(p.get("contrast_pivot", 0.5) + (out - p.get("contrast_pivot", 0.5)) * p["contrast"], 0, 1)
    sh = p.get("sharpen", 0.6)
    if sh > 0:
        Yd = out @ np.array([0.299, 0.587, 0.114], np.float32)
        blur = ndimage.gaussian_filter(Yd, p.get("sharpen_r", 1.2))
        out = out + sh * (Yd - blur)[..., None]
    out = np.clip(out, 0, 1)
    return Image.fromarray((out * 255 + rng.uniform(0, 1, out.shape)).clip(0, 255).astype(np.uint8))


def sample_isp(r, phone):
    iso = float(np.clip(r.lognormal(math.log(300 if not phone else 200), 0.6), 50, 3200))
    return dict(rng=int(r.integers(1 << 30)), ev=float(r.normal(-0.1, 0.3)), iso=iso,
                wb_err=[1 + float(r.normal(0, 0.05)), 1 + float(r.normal(0, 0.05))],
                awb_strength=float(r.uniform(0.6, 1.0)), vignette=float(r.uniform(0.1, 0.4)),
                ca_px=float(r.uniform(0.1, 0.5)), blur_px=float(r.uniform(0.3, 0.7)),
                shake_px=float(r.uniform(0.8, 3.0) if r.random() < 0.2 else 0.0), shake_deg=float(r.uniform(0, 180)),
                chroma_dn=float(r.uniform(1.0, 2.5)), denoise=float(r.uniform(0.5, 1.2)),
                shadow_lift=float(r.uniform(0.1, 0.4) if phone else r.uniform(0.0, 0.2)),
                sharpen=float(r.uniform(0.3, 0.9) if phone else r.uniform(0.1, 0.5)),
                sharpen_r=float(r.uniform(0.8, 1.6)), quality=int(r.integers(78, 93)))


def det_view(img):
    """Fit into the detector input with a BOX filter, padding with the median gray (hw_search.c)."""
    W, H = DET if img.width >= img.height else DET[::-1]
    s = min(W / img.width, H / img.height)
    w, h = max(1, round(img.width * s)), max(1, round(img.height * s))
    small = img.resize((w, h), Image.BOX)
    out = Image.new("L", (W, H), int(np.median(np.asarray(img))))
    out.paste(small, ((W - w) // 2, (H - h) // 2))
    return out


RENDER_BLUR_2592 = 1.0   # Gaussian-equivalent edge blur of a half-resolution render resized to 2592 (pixels)


def as_pi(cam, image, profile, seed=0, render_w=1296):
    """SeedSigner capture of a rendered scene. The Pi blur is applied as the defocus disk that takes a sharp edge
    (the render, about RENDER_BLUR_2592 px) to the measured Pi blur: the adaptive measure of camera/model.py is
    made for pages of handwriting and does not converge on dice scenes (soft bevels and shadows). The noise stays
    adaptive (measured on flat areas, after the JPEG 85 of the Pi)."""
    from measure import bin2, noise_bands, to_working_gray
    gray = to_working_gray(image)
    radius = cam.disk_radius(profile["blur"], RENDER_BLUR_2592 if render_w < SS[0] else 0.6)
    g = cam.convolve_fft(gray, cam.disk_kernel(radius)) if radius > 0.3 else gray
    g, amp = cam.noise_to(g, profile["noise2"], seed=seed)
    rep = dict(added=dict(psf="disk", radius=radius, noise=amp),
               after=dict(noise=noise_bands(g)[0], noise2=noise_bands(bin2(g))[0]))
    return Image.fromarray(np.clip(g + 0.5, 0, 255).astype(np.uint8)), rep


def reading_order(dice):
    """Reading order of the dice, independent of their values: rows from top to bottom of the capture, left to
    right within a row. Dice are taken by increasing y of their top-face centre; a die joins the current row when
    its y is within 0.6 median die heights of the row's mean y, else it starts a new row. Cocked and hidden dice
    keep their place (the device shows the numbered dice for review)."""
    if not dice:
        return []
    hs = [d["box"][3] - d["box"][1] for d in dice]
    tol = 0.6 * float(np.median(hs))
    idx = sorted(range(len(dice)), key=lambda i: dice[i]["top_centre"][1])
    rows, cur = [], [idx[0]]
    for i in idx[1:]:
        my = np.mean([dice[j]["top_centre"][1] for j in cur])
        if abs(dice[i]["top_centre"][1] - my) <= tol:
            cur.append(i)
        else:
            rows.append(cur)
            cur = [i]
    rows.append(cur)
    order = []
    for row in rows:
        order += sorted(row, key=lambda i: dice[i]["top_centre"][0])
    rank = [0] * len(dice)
    for k, i in enumerate(order):
        rank[i] = k
    return rank


def poly_mask(shape, pts):
    im = Image.new("L", (shape[1], shape[0]), 0)
    if len(pts) >= 3:
        ImageDraw.Draw(im).polygon([tuple(p) for p in pts], fill=1)
    return np.asarray(im, bool)


def process(prefix, level_mode, keep_exr):
    t = json.load(open(prefix + ".json"))
    sid = t["id"]
    r = np.random.default_rng([int(sid), 77])
    phone = t["camera"].get("model") == "phone"
    rgb, idx = exr_io.read(prefix)
    h, w = rgb.shape[:2]
    # Visibility from the object index mask.
    for i, d in enumerate(t["dice"]):
        vis = idx == (i + 1)
        hull = poly_mask((h, w), d["hull"])
        top = poly_mask((h, w), d["top_corners"])
        d["visible_px"] = int(vis.sum())
        d["visible_frac"] = round(float(vis.sum() / max(hull.sum(), 1)), 3)
        d["top_visible_frac"] = round(float((vis & top).sum() / max(top.sum(), 1)), 3)
        ys, xs = np.nonzero(vis)
        d["in_frame"] = bool(d["box"][0] >= 0 and d["box"][1] >= 0 and d["box"][2] <= w and d["box"][3] <= h)
        if len(xs):
            d["vis_box"] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    ip = sample_isp(r, phone)
    if t["camera"].get("p_shake") is not None and ip["shake_px"] > 0:
        # Model option: hand shake rarer than the default 20 % of phone scenes (own draw, the stream of r is kept).
        rs = np.random.default_rng(zlib.crc32(f"shake-{sid}".encode()))
        if rs.random() >= t["camera"]["p_shake"] / 0.2:
            ip["shake_px"] = 0.0
    if t["camera"].get("ae_target"):
        ip["ae_target"] = t["camera"]["ae_target"]   # model option, drawn in the recipe (make_scenes.py)
    if t["camera"].get("highlight_drive"):
        ip["highlight_drive"] = t["camera"]["highlight_drive"]   # model option; "max" (earlier lots) when absent
    for k in ("contrast", "contrast_pivot"):
        if t["camera"].get(k):
            ip[k] = t["camera"][k]
    if not phone:
        # Pi capture: blur, noise and JPEG come from camera/model.py (measured on real Pi stills); the ISP
        # keeps only exposure, white balance, vignetting and the tone curve (noise or blur added here at render
        # resolution would be magnified by the resize to 2592 and exceed the Pi targets).
        ip.update(ca_px=0.0, blur_px=0.0, shake_px=0.0, iso=0.0, denoise=0.0, sharpen=0.0, chroma_dn=0.0, quality=95)
    if t["camera"].get("clip_guard"):
        ip["clip_guard"] = t["camera"]["clip_guard"]   # model option (make_scenes.py)
    photo = isp(rgb, ip, guard_mask=(idx > 0) if idx is not None else None)
    photo.save(prefix + ".jpg", quality=ip["quality"], subsampling=2)
    out = dict(id=sid, render_res=[w, h], isp=ip, camera=t["camera"], frames=t["frames"], at_rest=t["at_rest"])
    sx = 1.0
    if not phone:
        import model as cam
        level = LEVELS[int(r.integers(len(LEVELS)))] if level_mode == "mix" else level_mode
        big = photo.resize(SS, Image.LANCZOS)
        deg, rep = as_pi(cam, big, cam.load_profile(level=level), seed=int(r.integers(1 << 30)), render_w=w)
        deg.save(prefix + ".pi.jpg", quality=95)
        det_view(deg).save(prefix + ".det.png")
        sx = SS[0] / w
        out.update(capture=list(SS), pi_level=level, pi_report=dict(added=rep["added"], after=rep["after"]))
    else:
        det_view(photo.convert("L")).save(prefix + ".det.png")
        out.update(capture=[w, h])

    def sc(v):
        return [round(x * sx, 2) for x in v]
    dice = []
    for d in t["dice"]:
        e = dict(d)
        e["box"] = sc(d["box"])
        e["top_centre"] = sc(d["top_centre"])
        e["top_corners"] = [sc(c) for c in d["top_corners"]]
        e["hull"] = [sc(c) for c in d["hull"]]
        if "vis_box" in d:
            e["vis_box"] = sc(d["vis_box"])
        dice.append(e)
    rank = reading_order(dice)
    for d, k in zip(dice, rank):
        d["order"] = k
    out["dice"] = dice
    out["order_rule"] = "rows top to bottom by top-face centre y (row tolerance 0.6 median die height), left to right"
    out["sequence"] = [dice[i]["value"] for i in sorted(range(len(dice)), key=lambda i: dice[i]["order"])]
    json.dump(out, open(prefix + ".truth.json", "w"))
    if not keep_exr:
        for ext in (".exr", ".idx.exr"):
            try:
                os.remove(prefix + ext)
            except FileNotFoundError:
                pass
    return sid


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scenes_dir", help="OUTDIR/scenes of make_scenes.py")
    ap.add_argument("--ids", default=None, help="comma-separated scene ids (default: every rendered scene)")
    ap.add_argument("--workers", type=int, default=2, help="parallel processes")
    ap.add_argument("--level", default="mix", choices=["mix", "good", "median", "poor"],
                    help="Pi camera quality level (mix: drawn per scene)")
    ap.add_argument("--keep-exr", action="store_true", help="keep the EXR renders (deleted by default)")
    ap.add_argument("--redo", action="store_true", help="process scenes that already have a truth file")
    a = ap.parse_args()
    d = Path(a.scenes_dir)
    ids = a.ids.split(",") if a.ids else sorted(p.name[:-5] for p in d.glob("*.json")
                                                if not p.name.endswith(".truth.json"))
    todo = [str(d / i) for i in ids if (a.redo or not (d / f"{i}.truth.json").exists())
            and (d / f"{i}.exr").exists()]
    with ProcessPoolExecutor(a.workers) as ex:
        for sid in ex.map(process, todo, [a.level] * len(todo), [a.keep_exr] * len(todo)):
            print("POST_DONE", sid, flush=True)


if __name__ == "__main__":
    main()
