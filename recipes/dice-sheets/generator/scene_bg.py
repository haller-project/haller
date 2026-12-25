"""Photographic backgrounds for the slip scene (model key `scene_bg`).

The backgrounds are generated phone photos of a BLANK slip of paper held in hand or lying on a table next to a
device, a pen or a cable (make_backgrounds.py, an image generation model). This module

  index   finds the blank slip in every background (bright, low-chroma region; its quadrilateral; the visible paper
          mask, which excludes thumbs and objects lying over the slip) and writes BG_DIR/index.json, the masks
          BG_DIR/mask_<id>.png and an overlay BG_DIR/check_<id>.jpg for the visual check;
  compose writes the synthetic slip writing onto the blank slip: the darkness of the ink (page / paper estimate)
          is warped through the homography content -> slip quadrilateral and multiplies the photo inside the paper
          mask, so the photo's own light, shading and grain stay; rolls whose box lies under a thumb or an object
          leave the truth (listed as hidden); then the 3:4 frame is cut around the writing, resized to 960 x 1280
          and goes through the same blur, noise and JPEG stage as the drawn scenes.

    python scene_bg.py index BG_DIR

Only backgrounds listed in BG_DIR/ok.txt (one id per line, written after the visual check: no text, no logo, no
recognisable person, blank slip found) are used by `compose`.
"""
import argparse
import io
import json
import os

import numpy as np
from PIL import Image, ImageFilter

_CACHE = {}


def find_slip(rgb):
    """Blank slip of a background photo: (quad 4x2 float32 ordered TL, TR, BR, BL; visible paper mask uint8 0/1;
    stats). None when no plausible slip is found."""
    import cv2
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = cv2.medianBlur(lab[..., 0].astype(np.uint8), 5).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    chroma = cv2.medianBlur(np.clip(chroma, 0, 255).astype(np.uint8), 5)
    t, _ = cv2.threshold(L.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cand = ((L > max(t, 110)) & (chroma < 22)).astype(np.uint8)
    r = max(9, int(min(h, w) * 0.025) | 1)   # a wide opening cuts the thin bridges to light cloth or a wall
    core = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
    n, lab_cc, st, _ = cv2.connectedComponentsWithStats(core, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    region = cand & cv2.dilate((lab_cc == k).astype(np.uint8), np.ones((r, r), np.uint8))
    # the slip is brighter and more even than a light background: keep its own level only
    lev = np.median(L[region > 0])
    region = region & (np.abs(L - lev) < max(18.0, 2.5 * float(np.std(L[region > 0])))).astype(np.uint8)
    region = cv2.morphologyEx(region, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab_cc, st, _ = cv2.connectedComponentsWithStats(region, 8)
    if n < 2:
        return None
    region = (lab_cc == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))   # thin rules, specks
    cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    quad = None
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.12, 23):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            quad = ap.reshape(4, 2).astype(np.float32)
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
    quad = order_quad(quad)
    qmask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(qmask, quad.astype(np.int32), 1)
    area_q = float(qmask.sum())
    mask = region & qmask
    stats = dict(area=round(area_q / (h * w), 3), paper_in_quad=round(float(mask.sum()) / max(area_q, 1), 3),
                 region_in_quad=round(float((region & qmask).sum()) / max(float(region.sum()), 1), 3),
                 paper_level=round(float(np.percentile(L[mask > 0], 90) if mask.any() else 0), 1))
    return quad, mask, stats


def order_quad(q):
    """Corners ordered top-left, top-right, bottom-right, bottom-left (image orientation)."""
    s = q.sum(1)
    d = q[:, 0] - q[:, 1]
    return np.array([q[np.argmin(s)], q[np.argmax(d)], q[np.argmax(s)], q[np.argmin(d)]], np.float32)


def index(bg_dir, ok=None):
    import cv2
    out = []
    for f in sorted(os.listdir(bg_dir)):
        if not (f.startswith("bg") and f.endswith((".png", ".webp"))) or f.startswith("mask_"):
            continue
        i = os.path.splitext(f)[0]
        rgb = np.asarray(Image.open(os.path.join(bg_dir, f)).convert("RGB"))
        r = find_slip(rgb)
        if r is None:
            out.append(dict(id=i, found=False))
            continue
        quad, mask, st = r
        Image.fromarray(mask * 255).save(os.path.join(bg_dir, f"mask_{i}.png"))
        ov = rgb.copy()
        ov[mask > 0] = (0.6 * ov[mask > 0] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
        cv2.polylines(ov, [quad.astype(np.int32)], True, (255, 0, 0), 4)
        Image.fromarray(ov).resize((rgb.shape[1] // 3, rgb.shape[0] // 3)).save(os.path.join(bg_dir, f"check_{i}.jpg"),
                                                                                 quality=85)
        out.append(dict(id=i, found=True, quad=quad.round(1).tolist(), size=[rgb.shape[1], rgb.shape[0]], **st))
    json.dump(out, open(os.path.join(bg_dir, "index.json"), "w"), indent=1)
    for o in out:
        print(o["id"], o.get("area"), o.get("paper_in_quad"), o.get("region_in_quad"), o.get("paper_level"))


def load(bg_dir):
    if bg_dir not in _CACHE:
        idx = {o["id"]: o for o in json.load(open(os.path.join(bg_dir, "index.json"))) if o.get("found")}
        okf = os.path.join(bg_dir, "ok.txt")
        ids = [l.split()[0] for l in open(okf).read().splitlines() if l.strip()] if os.path.exists(okf) else []
        _CACHE[bg_dir] = [idx[i] for i in ids if i in idx]
    return _CACHE[bg_dir]


def image_path(bg_dir, i):
    """The background image of id i: i.png when present (lossless original), else i.webp."""
    p = os.path.join(bg_dir, i + ".png")
    return p if os.path.exists(p) else os.path.join(bg_dir, i + ".webp")


def ink_darkness(page):
    """Darkness factor of the writing: page / local paper estimate (closing removes the strokes), in [0, 1]."""
    import cv2
    pg = np.asarray(page, np.float32)
    k = max(5, int(min(pg.shape[:2]) * 0.03) | 1)
    paper = cv2.morphologyEx(pg, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    paper = cv2.GaussianBlur(paper, (0, 0), k / 2)
    return np.clip(pg / np.maximum(paper, 1), 0, 1)


def compose(page, content_box, roll_boxes, rng, mrng, cfg, hard, frame=(960, 1280)):
    """Writes the slip canvas onto a background. page: PIL RGB slip canvas; content_box: [x0, y0, x1, y1] of all the
    writing in page pixels; roll_boxes: page boxes of the rolls. Returns (JPEG bytes, frame boxes, hidden indices,
    stats)."""
    import cv2
    bgs = load(cfg["dir"])
    g = np.random.default_rng([int(mrng.integers(1 << 30)), 7780])
    bg = bgs[int(g.integers(len(bgs)))]
    rgb = np.asarray(Image.open(image_path(cfg["dir"], bg["id"])).convert("RGB"), np.float32)
    mask = np.asarray(Image.open(os.path.join(cfg["dir"], f"mask_{bg['id']}.png")), np.float32) / 255
    if g.random() < 0.5 and cfg.get("flip", True):   # mirror the background (twice as many scenes)
        rgb, mask = rgb[:, ::-1].copy(), mask[:, ::-1].copy()
        q = np.array(bg["quad"], np.float32)
        q[:, 0] = rgb.shape[1] - 1 - q[:, 0]
        quad = order_quad(q)
    else:
        quad = np.array(bg["quad"], np.float32)
    bh, bw = rgb.shape[:2]
    # rectified slip plane, content fitted inside with a margin
    Wq = (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2
    Hq = (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2
    x0, y0, x1, y1 = content_box
    cw, ch = x1 - x0, y1 - y0
    s = min(Wq / cw, Hq / ch) * g.uniform(*cfg.get("fit", [0.72, 0.92]))
    ox = (Wq - cw * s) * g.uniform(0.3, 0.7)
    oy = (Hq - ch * s) * g.uniform(0.25, 0.6)
    A = np.array([[s, 0, ox - x0 * s], [0, s, oy - y0 * s], [0, 0, 1]], np.float64)   # page -> plane
    P = cv2.getPerspectiveTransform(np.float32([[0, 0], [Wq, 0], [Wq, Hq], [0, Hq]]), quad)   # plane -> bg
    Hm = P @ A
    W, H = frame
    for _ in range(3):   # the writing must fit in the tallest 3:4 frame of the background
        cb = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], np.float64) @ Hm.T
        cb = cb[:, :2] / cb[:, 2:]
        hmax = min(bh, bw * H / W) * 0.94
        if cb[:, 1].max() - cb[:, 1].min() <= hmax:
            break
        k = hmax / (cb[:, 1].max() - cb[:, 1].min())
        s *= k
        ox, oy = (Wq - cw * s) * g.uniform(0.3, 0.7), (Hq - ch * s) * g.uniform(0.25, 0.6)
        A = np.array([[s, 0, ox - x0 * s], [0, s, oy - y0 * s], [0, 0, 1]], np.float64)
        Hm = P @ A
    D = ink_darkness(page)
    vr = np.random.default_rng([int(s * 1e6) % (1 << 31), int(ox * 1e3) % (1 << 31), 7797])   # own draws (twins)
    if cfg.get("ink_field"):   # ink darkness changing smoothly across the slip
        amp = vr.uniform(*cfg["ink_field"])
        ph, pw = D.shape[:2]
        cell = max(8.0, max(cw, ch) / 4)
        u = vr.uniform(0, 1, (int(ph / cell) + 3, int(pw / cell) + 3)).astype(np.float32)
        u = cv2.resize(u, (pw, ph), interpolation=cv2.INTER_CUBIC).clip(0, 1)
        D = 1 - (1 - D) * (1 - amp * u)[..., None]
    sig = g.uniform(*cfg.get("ink_blur", [0.5, 1.1]))
    Dw = cv2.warpPerspective(D, Hm, (bw, bh), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(1, 1, 1))
    Dw = cv2.GaussianBlur(Dw, (0, 0), sig)
    msoft = cv2.GaussianBlur(mask, (0, 0), 1.5)[..., None]
    a = rgb * (1 - (1 - Dw) * msoft)
    if cfg.get("light"):   # uneven light over paper and ink: linear gradient and one soft shadow blob
        amp = vr.uniform(*cfg["light"])
        yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
        th = vr.uniform(0, 2 * np.pi)
        lin = (np.cos(th) * (xx / bw - 0.5) + np.sin(th) * (yy / bh - 0.5)) + 0.5
        cx_, cy_ = quad[:, 0].mean() + vr.normal(0, 0.3) * Wq, quad[:, 1].mean() + vr.normal(0, 0.3) * Hq
        rad = vr.uniform(0.3, 0.8) * max(Wq, Hq)
        blob = np.exp(-((xx - cx_) ** 2 + (yy - cy_) ** 2) / (2 * rad ** 2))
        wb = vr.uniform(0.2, 0.8)
        f = (1 - wb) * np.clip(lin, 0, 1) + wb * blob
        a = a * (1 - amp * f)[..., None]
    # roll boxes in the background, hidden when not on visible paper
    boxes, hidden = [], []
    for j, b in enumerate(roll_boxes):
        pts = np.array([[b[0], b[1], 1], [b[2], b[1], 1], [b[2], b[3], 1], [b[0], b[3], 1]], np.float64) @ Hm.T
        pts = pts[:, :2] / pts[:, 2:]
        bb = [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]
        xi0, yi0 = int(max(0, bb[0])), int(max(0, bb[1]))
        xi1, yi1 = int(min(bw, bb[2] + 1)), int(min(bh, bb[3] + 1))
        cov = float(mask[yi0:yi1, xi0:xi1].mean()) if xi1 > xi0 and yi1 > yi0 else 0.0
        if cov < cfg.get("min_visible", 0.9):
            hidden.append(j)
        boxes.append(bb)
    # 3:4 frame around the writing (fill: share of the frame width taken by the writing)
    cb = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], np.float64) @ Hm.T
    cb = cb[:, :2] / cb[:, 2:]
    ex0, ey0 = cb.min(0)
    ex1, ey1 = cb.max(0)
    fill = g.uniform(*cfg.get("fill", [0.78, 0.95]))
    if cfg.get("fill_log"):   # v5: log-uniform share of the frame width taken by the writing (same single draw)
        lo, hi = cfg.get("fill", [0.78, 0.95])
        u = (fill - lo) / max(hi - lo, 1e-9)
        fill = float(np.exp(np.log(cfg["fill_log"][0]) + u * (np.log(cfg["fill_log"][1]) - np.log(cfg["fill_log"][0]))))
    fw = max((ex1 - ex0) / fill, (ey1 - ey0) / fill * W / H)
    lo = max(0.45 * bw, W / cfg["max_up"]) if cfg.get("max_up") else 0.45 * bw   # at most max_up x upscale
    fw = float(np.clip(fw, min(lo, bw, bh * W / H), min(bw, bh * W / H)))
    fh = fw * H / W
    cx = (ex0 + ex1) / 2 + g.uniform(-0.04, 0.04) * fw
    cy = (ey0 + ey1) / 2 + g.uniform(-0.04, 0.04) * fh
    fx0 = float(np.clip(cx - fw / 2, 0, bw - fw))
    fy0 = float(np.clip(cy - fh / 2, 0, bh - fh))
    M = np.array([[W / fw, 0, -fx0 * W / fw], [0, H / fh, -fy0 * H / fh]], np.float64)
    edge = cv2.BORDER_REPLICATE
    if cfg.get("tilt"):   # in-plane rotation of the camera (degrees), the frame widened until every roll stays in it
        t, c = np.deg2rad(cfg["tilt"]), np.array([W / 2, H / 2])
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        q = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) / 2, (b[3] - b[1]) / 2] for b in boxes], np.float64)
        zc, k = q[:, :2] @ M[:, :2].T + M[:, 2] - c, 1.0
        for _ in range(30):
            p, hw = zc @ R.T * k + c, q[:, 2:] * W / fw * k
            if (p - hw).min() >= 2 and (p + hw)[:, 0].max() <= W - 2 and (p + hw)[:, 1].max() <= H - 2:
                break
            k *= 0.96
        M = np.hstack([k * R @ M[:, :2], (k * R @ (M[:, 2] - c) + c)[:, None]])
        turned = np.hstack([p - hw, p + hw]).tolist()
        Mi = np.linalg.inv(np.vstack([M, [0, 0, 1]]))
        e = np.array([[0, 0, 1], [W, 0, 1], [W, H, 1], [0, H, 1]], np.float64) @ Mi.T[:, :2]   # corners of the frame in the background
        over = [-e[:, 0].min(), -e[:, 1].min(), e[:, 0].max() - bw, e[:, 1].max() - bh]
        near = [min(b[0] for b in boxes), min(b[1] for b in boxes), bw - max(b[2] for b in boxes), bh - max(b[3] for b in boxes)]
        if all(v < n - 5 for v, n in zip(over, near)):   # beyond the background: its mirror image, unless that would copy a roll
            edge = cv2.BORDER_REFLECT_101
    img = cv2.warpAffine(np.clip(a, 0, 255).astype(np.float32), M, (W, H), flags=cv2.INTER_AREA if fw > W else
                         cv2.INTER_CUBIC, borderMode=edge)
    fb = []
    for j, bb in enumerate(boxes):
        u0, v0 = bb[0] * W / fw - fx0 * W / fw, bb[1] * H / fh - fy0 * H / fh
        u1, v1 = bb[2] * W / fw - fx0 * W / fw, bb[3] * H / fh - fy0 * H / fh
        if cfg.get("tilt"):
            u0, v0, u1, v1 = turned[j]
        if u0 < 0 or v0 < 0 or u1 > W or v1 > H:
            if j not in hidden:
                hidden.append(j)
        fb.append([float(u0), float(v0), float(u1), float(v1)])
    # camera stage (as in model.scene_photo): optics blur, noise, JPEG
    blur, noise, quality = (rng.uniform(0.3, 0.8), rng.uniform(1, 3), int(rng.integers(80, 93))) if not hard else (
        rng.uniform(0.8, 1.4), rng.uniform(3, 5), int(rng.integers(65, 80)))
    blur *= W / fw if fw < W else 1.0   # upscaled frames are already soft
    cap = cfg.get("capture")
    crng = np.random.default_rng([int(blur * 1e6), 7779])   # own draws: twin of the model without the key
    if cap and crng.random() < cap.get("p", 1.0):   # low-resolution phone or video capture (model key `capture`)
        import model
        im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        data = model.phone_capture(im, crng, model.bounded(cap, fb), hard, True, mrng, blur)
        st = dict(scene="slip_bg", background=bg["id"], fill=round(float(fill), 3), frame_scale=round(float(W / fw), 3),
                  hidden=len(hidden), blur=round(float(blur), 2), capture=True, hard=hard)
        return data, fb, sorted(hidden), st
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur * 0.6))
    b = np.asarray(out, np.float32) + rng.normal(0, noise, (H, W, 1))
    out = Image.fromarray(np.clip(b, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=quality)
    st = dict(scene="slip_bg", background=bg["id"], fill=round(float(fill), 3), frame_scale=round(float(W / fw), 3),
              hidden=len(hidden), blur=round(float(blur), 2), noise=round(float(noise), 1), quality=quality, hard=hard)
    return buf.getvalue(), fb, sorted(hidden), st


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("index")
    p.add_argument("bg_dir")
    a = ap.parse_args()
    if a.cmd == "index":
        index(a.bg_dir)


if __name__ == "__main__":
    main()
