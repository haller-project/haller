"""Simulated handwriting placed on photos of real blank media (cards, notebooks, ruled or squared sheets,
Post-it notes, printed official templates), to train and evaluate the detector on a real background.

Annotation of a medium (JSON next to the photo, NAME.json):
    {"image": "NAME.jpg",
     "zones": [{"quad": [[x, y] x 4], "type": "box" | "line", "number": 3,
                "number_quad": [[x, y] x 4]}, ...],          # printed number of the box (optional)
     "template": "seedsigner_mnemonic_12w", "corners": [[x, y] x 4],   # or: annotated template (cases.json) and
                                                                     # corners of the card in the photo
     "page": [[x, y] x 4], "lines": {"y0": 0.1, "step": 0.05, "n": 16, "margin": 0.12},   # or: ruled sheet,
                                                                     # lines as fractions of the rectified page
     "cards": [[[x, y] x 4]],                                    # card corners for the ground truth (optional)
     "exclude": [[[x, y] x 4]]}                                  # ink already present: area not scored
Quadrilaterals run clockwise from the top left, in the writing direction.

Rendering of a zone: word rendered by handwriting.Hand (same handwriting as the simulated pages), placed in the
rectified rectangle of the zone (height 45 to 80 % of the box or line spacing, baseline near the bottom), then
projected into the photo by the zone homography. Ink: colour (blue, black), opacity, thickness; lighting: the ink
follows the local brightness of the paper (shadows, glare); sharpness: blur estimated from the photo (edge width of
the printed lines), noise, JPEG recompression. Ground truth in benchmark format (pages.py): word / number objects
(printed or handwritten) with their ink quadrilateral, cards.

    python3 place_writing.py bench MEDIA_DIR OUTPUT N SEED     photos + ground_truth.json
    python3 place_writing.py shard MEDIA_DIR OUTPUT.npz N SEED   training batch (x, y, meta)
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
import handwriting as D  # noqa: E402
import pages as U  # noqa: E402
from handwriting import G, mnemonic  # noqa: E402

INKS = {"blue": (35, 45, 120), "black": (25, 25, 30), "light_blue": (60, 80, 170), "grey": (70, 70, 75)}


def homography(src, dst):
    """3 x 3 matrix that maps the points src onto dst (4 points)."""
    a, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        b.append(u)
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b.append(v)
    h = np.linalg.solve(np.array(a, float), np.array(b, float))
    return np.append(h, 1).reshape(3, 3)


def apply_homography(H, pts):
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:]


def support_zones(a):
    """Writing zones of an annotated medium: list of dict(quad, type, number, number_quad)."""
    zones = list(a.get("zones", []))
    if a.get("template") and a.get("corners"):
        boxes = {m["id"]: m for m in json.load(open(os.path.join(U.TEMPLATES, "cases.json")))}[a["template"]]
        x0, y0, x1, y1 = boxes["card"]
        H = homography([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], a["corners"])
        nums = {int(b[4]): b for b in boxes["numbers"]}
        for c in boxes["boxes"]:
            q = apply_homography(H, [(c[0], c[1]), (c[2], c[1]), (c[2], c[3]), (c[0], c[3])]).tolist()
            b = nums.get(int(c[4]))
            nq = apply_homography(H, [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]).tolist() if b else None
            zones.append(dict(quad=q, type="box", number=int(c[4]), number_quad=nq))
    if a.get("page") and a.get("lines"):
        L = a["lines"]
        if L == "auto":
            L = detect_lines(a)
        H = homography([(0, 0), (1, 0), (1, 1), (0, 1)], a["page"])
        for k in range(L["n"]):
            yb = L["y0"] + L["step"] * (k + 1)
            q = apply_homography(H, [(L.get("margin", 0.08), yb - L["step"]), (0.95, yb - L["step"]), (0.95, yb),
                              (L.get("margin", 0.08), yb)]).tolist()
            zones.append(dict(quad=q, type="line", number=None, number_quad=None))
    return zones


def detect_lines(a, support_dir=None):
    """Lines of a ruled or squared sheet: rectified page (1000 px high), vertical profile of the pixels darker than
    the paper, line spacing by autocorrelation, then phase; returns dict(y0, step, n, margin) as fractions of the
    page (y0 = first line minus one spacing)."""
    im = Image.open(os.path.join(support_dir or a["_dir"], a["image"])).convert("L")
    Hp = 1000
    Wp = int(Hp * 0.75)
    Hm = homography([(0, 0), (Wp, 0), (Wp, Hp), (0, Hp)], a["page"])
    gx, gy = np.meshgrid(np.arange(Wp) + 0.5, np.arange(Hp) + 0.5)
    uv = apply_homography(Hm, np.c_[gx.ravel(), gy.ravel()])
    from scipy import ndimage
    g = np.asarray(im, np.float32)
    r = ndimage.map_coordinates(g, [uv[:, 1], uv[:, 0]], order=1).reshape(Hp, Wp)
    background = ndimage.uniform_filter(r, 25)
    dark_map = (background - r) > 8
    prof = dark_map[:, int(0.1 * Wp):int(0.9 * Wp)].mean(1)
    prof = prof - ndimage.uniform_filter1d(prof, 61)
    ac = np.correlate(prof, prof, "full")[Hp - 1:]
    lo = 12
    step = lo + int(np.argmax(ac[lo:250]))
    phase = int(np.argmax([prof[k::step].sum() for k in range(step)]))
    ys = np.arange(phase, Hp, step)
    ys = ys[(ys > 0.04 * Hp) & (ys < 0.97 * Hp)]
    return dict(y0=(ys[0] - step) / Hp, step=step / Hp, n=len(ys), margin=a.get("margin", 0.1))


def photo_blur(g):
    """Standard deviation (px) of the photo blur, estimated on the steepest sharp edges."""
    gy, gx = np.gradient(g)
    m = np.hypot(gx, gy)
    strong_line = np.percentile(m, 99.5)
    contrast = np.percentile(g, 95) - np.percentile(g, 5)
    # step edge of height C blurred by a Gaussian of sigma: max slope C / (sigma sqrt(2 pi))
    return float(np.clip(contrast / max(strong_line, 1e-3) / 2.5, 0.4, 4.0))


def place_word(rgb, lum, zone, word, hand, ink, rng, blur):
    """Places `word` in the zone; returns the ink quadrilateral in the photo, or None."""
    q = np.array(zone["quad"], float)
    w = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
    h = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    if w < 8 or h < 6:
        return None
    k = 3.0  # supersampled rendering, then reduced by the projection
    W, Hh = int(w * k), int(h * k)
    height = Hh * (rng.uniform(0.45, 0.8) if zone["type"] == "box" else rng.uniform(0.5, 0.85))
    m, base = U.write_word(hand, word, height, rng, maxw=int(W * 0.95))
    m = np.asarray(m, np.float32)
    canvas = np.full((Hh, W), 255, np.float32)
    x = int(rng.uniform(0.02, max(0.03, 0.98 - m.shape[1] / W)) * W)
    yb = int(Hh * (rng.uniform(0.78, 0.95) if zone["type"] == "box" else rng.uniform(0.85, 1.0)))
    y = yb - base
    y0, x0 = max(0, y), max(0, x)
    y1, x1 = min(Hh, y + m.shape[0]), min(W, x + m.shape[1])
    if y1 <= y0 or x1 <= x0:
        return None
    canvas[y0:y1, x0:x1] = np.minimum(canvas[y0:y1, x0:x1], m[y0 - y:y1 - y, x0 - x:x1 - x])
    alpha = 1 - canvas / 255
    if ink["kind"] == "pencil":
        alpha *= np.clip(rng.normal(0.8, 0.25, alpha.shape), 0.2, 1)
    ys, xs = np.nonzero(alpha > 0.5)
    if len(xs) == 0:
        return None
    # projection supersampled rectangle -> photo zone
    src = [(0, 0), (W, 0), (W, Hh), (0, Hh)]
    Hm = homography(src, q)
    Hinv = np.linalg.inv(Hm)
    bx0, by0 = np.floor(q.min(0)).astype(int) - 2
    bx1, by1 = np.ceil(q.max(0)).astype(int) + 2
    bx0, by0 = max(0, bx0), max(0, by0)
    bx1, by1 = min(rgb.shape[1], bx1), min(rgb.shape[0], by1)
    if bx1 <= bx0 or by1 <= by0:
        return None
    gx, gy = np.meshgrid(np.arange(bx0, bx1) + 0.5, np.arange(by0, by1) + 0.5)
    uv = apply_homography(Hinv, np.c_[gx.ravel(), gy.ravel()])
    # mean over 3 x 3 source subpixels (simple anti-aliasing)
    from scipy import ndimage
    a_smooth = ndimage.uniform_filter(alpha, size=int(k))
    a = ndimage.map_coordinates(a_smooth, [uv[:, 1], uv[:, 0]], order=1, cval=0).reshape(gx.shape)
    if blur > 0.5:
        a = ndimage.gaussian_filter(a, blur * 0.8)
    a = np.clip(a * ink["opacity"], 0, 1)
    # the ink follows the local lighting of the paper
    lighting = np.clip(lum[by0:by1, bx0:bx1] / max(1.0, np.percentile(lum, 95)), 0.15, 1.1)
    for c in range(3):
        target = ink["colour"][c] * lighting
        rgb[by0:by1, bx0:bx1, c] = rgb[by0:by1, bx0:bx1, c] * (1 - a) + target * a
    # ink quadrilateral in the photo
    pts = [(xs.min(), ys.min()), (xs.max() + 1, ys.min()), (xs.max() + 1, ys.max() + 1), (xs.min(), ys.max() + 1)]
    return apply_homography(Hm, pts).tolist()


def render(support_dir, a, rng, ex, par, fonts, style=None):
    """One page: photo of the medium with the handwriting, ground truth in benchmark format."""
    im = Image.open(os.path.join(support_dir, a["image"])).convert("RGB")
    rgb = np.asarray(im, np.float32).copy()
    lum = np.asarray(im.convert("L").filter(ImageFilter.GaussianBlur(9)), np.float32)
    blur = photo_blur(np.asarray(im.convert("L"), np.float32))
    zones = support_zones(dict(a, _dir=support_dir))
    boxes = sorted([z for z in zones if z.get("number")], key=lambda z: z["number"])
    free_lines = [z for z in zones if not z.get("number")]
    n_max = len(boxes) or len(free_lines)
    lengths = [n for n in U.SEED_LENGTHS if n <= n_max] or [n_max]
    n = int(rng.choice(lengths))
    chosen = boxes[:n] if boxes else free_lines[:n]
    style = style or D.STYLES[rng.choice(3, p=np.array(D.STYLE_WEIGHTS) / sum(D.STYLE_WEIGHTS))]
    hand = D.Hand(style, rng, ex, par, fonts)
    kind = str(rng.choice(["ballpoint", "felt_tip", "pencil"], p=[0.6, 0.25, 0.15]))
    colour_name = str(rng.choice(list(INKS), p=[0.5, 0.35, 0.1, 0.05])) if kind != "pencil" else "grey"
    colour = np.array(INKS[colour_name], float) * rng.uniform(0.8, 1.15)
    ink = dict(kind=kind, colour=colour, opacity=rng.uniform(0.75, 1.0) if kind != "pencil" else rng.uniform(0.5, 0.8))
    words = list(mnemonic(rng.bytes(n * 4 // 3))) if n in U.SEED_LENGTHS else \
        list(mnemonic(rng.bytes(16)))[:n]
    objects = []
    write_numbers = not boxes and rng.random() < 0.6
    for k, (z, word) in enumerate(zip(chosen, words)):
        qz = np.array(z["quad"], float)
        if write_numbers:   # handwritten number before the word, on the first fifth of the zone
            f = rng.uniform(0.1, 0.16)
            zn = dict(type=z["type"], quad=[qz[0].tolist(), (qz[0] + f * (qz[1] - qz[0])).tolist(),
                                             (qz[3] + f * (qz[2] - qz[3])).tolist(), qz[3].tolist()])
            qn = place_word(rgb, lum, zn, f"{k + 1}" + str(rng.choice(["", ".", ")"])), hand, ink, rng, blur)
            if qn:
                objects.append(dict(category="number", k=k, value=k + 1, quad=qn))
            z = dict(z, quad=[zn["quad"][1], qz[1].tolist(), qz[2].tolist(), zn["quad"][2]])
        q = place_word(rgb, lum, z, word, hand, ink, rng, blur)
        if q:
            objects.append(dict(category="word", k=k, word=word, quad=q))
    for z in boxes:   # printed numbers: all boxes, filled or not (as in the simulated templates)
        if z.get("number_quad"):
            objects.append(dict(category="number", k=z["number"] - 1, value=z["number"], printed=True,
                               quad=z["number_quad"]))
    for qx in a.get("exclude", []):   # ink already present on the medium: area not scored
        objects.append(dict(category="word", hidden=True, quad=qx))
    rgb += rng.normal(0, rng.uniform(1, 4), rgb.shape)
    out = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    cards = [dict(corners=c, target=True, n=n) for c in a.get("cards", [])]
    if a.get("corners") and not cards:
        cards = [dict(corners=a["corners"], target=True, n=n)]
    v = dict(objects=objects, cards=cards, links=[], style=style, defect="real_support", n=n,
             type="card" if cards else "list", format="card" if cards else "list",
             support=a.get("support", "real"), ink=kind, colour=colour_name, blur=round(blur, 2),
             source=a["image"], ambiguous=False)
    return out, v


def turn(im, v, rng):
    """Rotation by 0, 90, 180 or 270 degrees (photo and ground truth)."""
    k = int(rng.choice(4, p=[0.7, 0.1, 0.1, 0.1]))
    for _ in range(k):
        w, h = im.size
        im = im.transpose(Image.ROTATE_90)
        f = lambda pts: [[y, w - x] for x, y in pts]  # noqa: E731
        for o in v["objects"]:
            o["quad"] = f(o["quad"])
        for c in v["cards"]:
            c["corners"] = f(c["corners"])
    return im, v


def to_targets(im, v):
    """Image reduced to the network format (grey, 288 x 384, median-grey padding bands) and targets (192 x 144 x 12)."""
    import det_engine as E
    x, s, (ox, oy) = E.reduce_photo(im.convert("L"))
    v2 = dict(v, objects=[dict(o, quad=[(px * s + ox, py * s + oy) for px, py in o["quad"]]) for o in v["objects"]],
              cards=[dict(c, corners=[(px * s + ox, py * s + oy) for px, py in c["corners"]]) for c in v["cards"]])
    return x, U.page_targets(v2, 0.5)


def main():
    mode, d, output, count, rng_seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    rng = np.random.default_rng(rng_seed)
    ex, par = G.load_emnist(train=True)
    fonts = D.font_lists(False)
    supports = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*.json")))
                if os.path.basename(f) != "ground_truth.json"]
    if mode == "bench":
        os.makedirs(output, exist_ok=True)
        truth = {}
        for i in range(count):
            a = supports[rng.integers(len(supports))]
            im, v = render(d, a, rng, ex, par, fonts)
            name = f"s{rng_seed:05d}_{i:04d}.jpg"
            im.convert("L").save(os.path.join(output, name), quality=int(rng.integers(75, 95)))
            truth[name] = v
        json.dump(truth, open(os.path.join(output, "ground_truth.json"), "w"), ensure_ascii=False,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    else:
        X = np.zeros((count, 384, 288), np.uint8)
        Y = np.zeros((count, 192, 144, 12), np.uint8)
        meta = []
        for i in range(count):
            a = supports[rng.integers(len(supports))]
            im, v = render(d, a, rng, ex, par, fonts)
            im, v = turn(im, v, rng)
            X[i], Y[i] = to_targets(im, v)
            meta.append(dict(style=v["style"], defect=v["defect"], format=v["format"], support=v["support"],
                             n=v["n"], source=v["source"]))
        np.savez_compressed(output, x=X, y=Y, meta=json.dumps(meta))


if __name__ == "__main__":
    main()
