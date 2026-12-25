"""Slip scene of the realism model (model key `slip`): a small torn or cut slip of paper with
large rolls in 5-digit groups, held by thumbs or lying on a table next to a signing device, a pen or a cable,
captured like a video frame. Modelled on the use-matched references (frames of Bitcoin dice tutorial videos).

layout_slip draws the slip (page pixels) and fills the truth like the layouts of sheets.py; slip_mask cuts its
edges; props() draws thumbs, a device, a pen and a cable over the composed frame.
"""
import numpy as np

import sheets


def layout_slip(rng, mrng, w, rolls, out, words=None, m=None):
    """The slip canvas (RGB 0-1): rolls in groups of 5, one or two columns of groups (or labelled rows of 10),
    optional dot after each group, optional numbered word list below. Glyphs are drawn first and placed from
    their real widths, so groups never run into each other."""
    h = mrng.uniform(42, 72)
    m = m or {}
    brng = np.random.default_rng([int(h * 1e6), 7782])   # own draws: the scene stays the twin of a model without the key
    if not (m.get("slip_bold") and brng.random() < m["slip_bold"]):
        w.stroke = min(w.stroke, 1)   # ballpoint or pencil: the video references show thin strokes
    if m.get("slip_ink"):   # faint grey pencil or ballpoint, as in the video stills
        lo, hi = m["slip_ink"]
        w.darkness = float(mrng.uniform(lo, hi))
        w.color = [[0.35, 0.35, 0.38], [0.15, 0.15, 0.17], [0.12, 0.16, 0.5]][int(mrng.choice(3, p=[0.45, 0.3, 0.25]))]
    if m.get("slip_nist") and w.nist is not None:   # a real hand (NIST SD19 writer) rather than a font
        w.kind, w.font = "nist", None
        lw = w.nist.get("letter_writers", w.nist["writers"])   # model key nist_letters: writers with letters
        pool = lw if m.get("legacy_slips") else w.nist["writers"]   # roll digits: any writer of the list
        w.nist_writer = int(pool[int(mrng.integers(len(pool)))])
        if not m.get("legacy_slips") and w.nist_writer not in lw:   # word list in the hand of a letter writer
            w.letter_writer = int(lw[int(np.random.default_rng([int(h * 1e6), 7797]).integers(len(lw)))])
            out["writer"]["letter_writer"] = w.letter_writer
        out["writer"]["nist_writer"] = w.nist_writer   # the truth keeps the writer id (redrawn here)
    labelled = mrng.random() < 0.2
    cols = 1 if labelled else 2 if len(rolls) > 60 else int(mrng.choice([1, 2], p=[0.35, 0.65]))
    per_line = 10 if labelled else 5
    halves = labelled   # rows of ten with a small gap after the fifth roll
    if not m.get("legacy_slips") and not labelled:   # share of two-column slips (own draw, twin scene kept)
        two = np.random.default_rng([int(h * 1e6), 7798]).random() < m.get("slip_two_col", 0.25) / 0.8
        cols = 2 if two else 1
        if cols == 1 and len(rolls) > 60:   # a long sequence in one column: rows of ten
            per_line, halves = 10, True
    tp = m.get("slip_template")
    trng = np.random.default_rng([int(h * 1e6), 7795])   # own draws (twin scene of a model without the key kept)
    if tp and not labelled:   # varied group sizes; size 10 = plain rows of ten without group gaps, one column
        sizes, ps = zip(*tp.get("groups", [[5, 1.0]]))
        per_line = int(trng.choice(sizes, p=np.array(ps) / sum(ps)))
        if per_line >= 8:
            cols = 1
        halves = per_line == 10 and halves
    groups = [rolls[k:k + per_line] for k in range(0, len(rolls), per_line)]
    rows = (len(groups) + cols - 1) // cols
    gap = h * mrng.uniform(0.08, 0.3)
    pitch = None
    if m.get("slip_pitch"):   # centre-to-centre digit pitch in roll heights (references: 1.26-1.39 per image)
        prng = np.random.default_rng(int(h * 1e6))   # own draws: the twin scene of a model without the key is kept
        pitch = h * prng.uniform(*m["slip_pitch"])
    step = h * mrng.uniform(1.35, 1.9)
    lab_w = h * mrng.uniform(2.5, 3.0) if labelled else 0
    mx, my = h * mrng.uniform(0.6, 1.4), h * mrng.uniform(0.6, 1.2)
    hd = m.get("hand")
    scans = []   # truth fields of the source of each roll, in order

    def glyph(v, height):
        g = despeck(w.ink(str(v), height, rng))
        scans.append(w.source())
        return g

    if hd:   # smooth size, baseline and pitch along each row (own draws)
        hrng = np.random.default_rng([int(h * 1e6), 7791])

        def wave(n, amp):
            ph, per = hrng.uniform(0, 2 * np.pi), hrng.uniform(5, 12)
            return amp * np.sin(ph + 2 * np.pi * np.arange(n) * 1.4 / per)

        sizes = [1 + wave(len(g), hrng.uniform(*hd.get("size_wave", [0.0, 0.05]))) for g in groups]
        bases = [h * wave(len(g), hrng.uniform(*hd.get("wave", [0.0, 0.06]))) for g in groups]
        pitches = [1 + wave(len(g), hrng.uniform(*hd.get("pitch_wave", [0.0, 0.06]))) for g in groups]
        inks = [[glyph(v, h * f) for v, f in zip(g, fs)] for g, fs in zip(groups, sizes)]
    else:
        inks = [[glyph(v, h) for v in g] for g in groups]
    if pitch:
        widths = [sum(max(i.shape[1] + 0.05 * h, pitch) for i in g[:-1]) + g[-1].shape[1] * 1.1 + 0.12 * pitch
                  + (0.3 * h if halves else 0) for g in inks]
    else:
        widths = [sum(i.shape[1] for i in g) + gap * (len(g) - 1) + (0.3 * h if halves else 0) for g in inks]
    steps = None
    if hd and pitch and m.get("irregular"):   # uneven spacing: the steps of every row drawn first, the paper is as wide as they need
        irng, steps = np.random.default_rng([int(h * 1e6), 7808]), []
        for gi, g in enumerate(inks):
            row = [max(a.shape[1] + 0.05 * h, a.shape[1] / 2 - b.shape[1] / 2 + pitch * pitches[gi][k] * float(np.clip(np.exp(irng.normal(0, m["irregular"]["pitch"])), 0.2, 2.5)))
                   for k, (a, b) in enumerate(zip(g, g[1:]))]
            steps.append(row)
            widths[gi] = sum(row) + g[-1].shape[1] * 1.1 + (0.3 * h if halves else 0)
    col_order = bool(m.get("slip_order")) and cols == 2 and len(groups) > 1 and \
        np.random.default_rng([int(h * 1e6), 7796]).random() < m["slip_order"]   # own draws (twin scene kept)

    def cell(gi):   # (column, row) of group gi: rows (left group, right group, next row) or whole columns
        return divmod(gi, rows) if col_order else (gi % cols, gi // cols)

    colw = [max([widths[gi] for gi in range(len(groups)) if cell(gi)[0] == c] or [0]) for c in range(cols)]
    colgap = h * mrng.uniform(1.0, 2.2)
    if m.get("slip_colgap"):   # room for a letter or a number before the second column, own draw
        colgap = h * np.random.default_rng([int(h * 1e6), 7799]).uniform(*m["slip_colgap"])
    colx = [mx + lab_w + sum(colw[:c]) + c * colgap for c in range(cols)]
    want_words = words is not None and mrng.random() < m.get("slip_words", 0.4)
    words_h = (13 if cols == 1 else 7) * h * 0.75 * 1.6 if want_words else 0
    W = int(colx[-1] + colw[-1] + mx + h * mrng.uniform(0, 1.0) + 0.6 * h)
    H = int(2 * my + rows * step + words_h + h * mrng.uniform(0, 1.0))
    canvas = sheets.paper(rng, (W, H))
    if mrng.random() < (hd.get("ruled", 0.15) if hd else 0.15):   # faint ruled lines on a cut piece of notepad
        sheets.ruled(canvas, rng, step, (0.62, 0.72, 0.9), 1)
    dots = mrng.random() < 0.3
    if tp:
        dots = trng.random() < tp.get("dots", 0.3)
    drift = mrng.normal(0, 0.012)
    out["layout"] = "slip"
    if not m.get("legacy_slips"):
        out["columns"] = cols   # truth: number of columns of groups
    if cols == 2:
        out["order"] = "columns" if col_order else "rows"   # truth: the order in which the two columns were written
    for gi, (g, gink) in enumerate(zip(groups, inks)):
        c, r = cell(gi)   # reading order: rows (left group then right group) or, model key slip_order, columns
        x = colx[c] + mrng.normal(0, 0.06 * h)
        cy = my + (r + 0.6) * step + mrng.normal(0, 0.06 * h)
        if labelled:
            b, _ = w.text(canvas, f"{(r + 1) * 10})", mx, cy, h * 0.8, rng, spacing=0.1)
            if b:
                out["labels"].append(b)
        x0 = x
        for k, (v, gl) in enumerate(zip(g, gink)):
            gh, gwid = gl.shape
            if hd:   # bottom on a smoothly drifting baseline
                base = cy + 0.5 * h + drift * (x - x0) + bases[gi][k]
                yy = int(round(base - gh + rng.normal(0, 0.05 * h) * hd.get("base_sd", 0.015) / 0.05))
            else:
                yy = int(round(cy + drift * (x - x0) - gh / 2 + rng.normal(0, 0.05 * h)))
            sheets.put(canvas, gl, int(x), yy, w.darkness * rng.uniform(0.85, 1.0), w.color)
            out["rolls"].append(dict(v=int(v), box=[int(x), yy, int(x) + gwid, yy + gh],
                                     **scans[len(out["rolls"])]))
            if pitch and k + 1 < len(gink):   # next centre one pitch away (+-10 %), never touching
                nw = gink[k + 1].shape[1]
                if steps:
                    x += steps[gi][k]
                elif hd:
                    u = 1 + (prng.uniform(0.9, 1.1) - 1) * hd.get("pitch_sd", 0.03) / 0.0577
                    x = max(x + gwid + 0.05 * h, x + gwid / 2 + pitch * pitches[gi][k] * u - nw / 2)
                else:
                    x = max(x + gwid + 0.05 * h, x + gwid / 2 + pitch * prng.uniform(0.9, 1.1) - nw / 2)
            else:
                x += gwid + gap * rng.uniform(0.7, 1.3)
            if halves and k == 4:
                x += 0.3 * h
        if dots:
            w.text(canvas, ".", x + 0.1 * h, cy, h, rng)
    if want_words:
        n = 12 if mrng.random() < 0.8 else 24
        ncol = 2 if (cols == 2 or n == 24) else 1
        nrow = (n + ncol - 1) // ncol
        hh = h * mrng.uniform(0.6, 0.8)
        top = my + rows * step + h * 0.6
        stepw = hh * mrng.uniform(1.4, 1.7)
        cw = (W - 2 * mx) / ncol
        fmt = mrng.choice(["{k}) {w}", "{k}. {w}", "{k} {w}"])
        if tp and trng.random() < tp.get("plain_words", 0.0):   # words without numbers
            fmt = "{w}"
        for k in range(n):
            c, r = k // nrow, k % nrow
            cy = top + (r + 0.5) * stepw
            if cy > H - 0.4 * hh:
                break
            s = fmt.format(k=k + 1, w=words[int(mrng.integers(len(words)))])
            b, _ = w.text(canvas, s, mx + c * cw, cy, hh, rng)
            if b:   # not in "text": the camera frames the rolls, the word list may be cut by the frame
                out.setdefault("context", []).append(b)
    out["empty_boxes"] = 0
    return canvas


def despeck(g, keep=0.08):
    """Removes the specks of a glyph mask (scan dust of the NIST forms): connected components smaller than `keep`
    times the largest one."""
    import cv2
    n, lab, st, _ = cv2.connectedComponentsWithStats((g > 0.25).astype(np.uint8), connectivity=8)
    if n <= 2:
        return g
    areas = st[1:, cv2.CC_STAT_AREA]
    small = [k + 1 for k, a in enumerate(areas) if a < keep * areas.max()]
    if small:
        g = g.copy()
        grow = cv2.dilate(np.isin(lab, small).astype(np.uint8), np.ones((3, 3), np.uint8))
        g[grow > 0] = 0
    return g


def slip_mask(ph, pw, mrng, margin):
    """Paper mask (0-1) of the slip: one to three edges torn (jagged) or cut slightly askew, never deeper than
    `margin` pixels."""
    m = np.ones((ph, pw), np.float32)
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    for side in range(4):
        if mrng.random() > 0.55:
            continue
        n = pw if side in (0, 2) else ph
        torn = mrng.random() < 0.6
        base = mrng.uniform(0, 0.5) * margin
        tilt = mrng.uniform(-0.4, 0.4) * margin
        t = np.linspace(-0.5, 0.5, n)
        prof = base + tilt * t
        if torn:
            walk = np.cumsum(mrng.normal(0, 1.2, n))
            walk -= np.linspace(walk[0], walk[-1], n)
            prof = prof + np.abs(walk) * 0.5 + np.abs(mrng.normal(0, 1.5, n))
        prof = np.clip(prof, 0, margin)
        if side == 0:
            m *= np.clip(yy - prof[None, :] + 0.5, 0, 1)
        elif side == 2:
            m *= np.clip((ph - 1 - yy) - prof[None, :] + 0.5, 0, 1)
        elif side == 1:
            m *= np.clip((pw - 1 - xx) - prof[:, None] + 0.5, 0, 1)
        else:
            m *= np.clip(xx - prof[:, None] + 0.5, 0, 1)
    return m


SKIN = np.array([[235, 190, 165], [220, 170, 140], [185, 135, 105], [130, 92, 70]], np.float32)


def capsule(uu, vv, p0, p1, r0, r1):
    """Signed distance helper: distance to segment p0-p1 and the radius at the nearest point (tapered)."""
    d = np.array(p1, np.float32) - np.array(p0, np.float32)
    L2 = max(float(d @ d), 1e-6)
    t = np.clip(((uu - p0[0]) * d[0] + (vv - p0[1]) * d[1]) / L2, 0, 1)
    dist = np.hypot(uu - (p0[0] + t * d[0]), vv - (p0[1] + t * d[1]))
    return dist, r0 + (r1 - r0) * t, t


def blend(a, mask, color, shadow=None, sh_amt=0.35):
    if shadow is not None:
        a *= (1 - sh_amt * shadow)[..., None]
    return a * (1 - mask[..., None]) + color * mask[..., None]


def thumb(a, uu, vv, mrng, tip, direction, r, shade_tone):
    """A thumb entering the frame along `direction` (unit vector) with its tip at `tip` (the rest of the hand is
    behind the slip or out of frame): rounded shading lit from one side, a nail on the distal third, skin
    creases at the joint, soft shadow on the paper."""
    import cv2
    H, W = a.shape[:2]
    L = 1.5 * max(H, W)
    base = (tip[0] - direction[0] * L, tip[1] - direction[1] * L)
    dist, rad, t = capsule(uu, vv, base, tip, r * 1.35, r)
    mask = np.clip((rad - dist) / 1.8, 0, 1)
    du, dv = uu - tip[0], vv - tip[1]
    along = du * direction[0] + dv * direction[1]          # 0 at the tip, negative towards the hand
    across = -du * direction[1] + dv * direction[0]
    q = np.clip(across / np.maximum(rad, 1), -1, 1)
    light = mrng.uniform(-0.6, 0.6)
    shade = 0.62 + 0.3 * np.sqrt(np.clip(1 - q ** 2, 0, 1)) + 0.12 * light * q
    shade *= 1 + 0.08 * np.clip(along / r + 1, -1, 0)
    col = shade_tone[None, None] * shade[..., None]
    # nail: from 0.15 r to 1.3 r behind the tip, 0.55 r half-width, slightly lighter and pinker, thin dark rim
    nl = mrng.uniform(1.0, 1.4) * r
    nw = mrng.uniform(0.48, 0.62) * r
    e = ((along + 0.15 * r + nl / 2) / (nl / 2)) ** 2 + (across / nw) ** 4
    nail = np.clip((1 - e) * 5, 0, 1) * mask
    rim = np.clip(1 - np.abs(e - 1) * 6, 0, 1) * mask
    col = col * (1 + 0.12 * nail[..., None]) * np.array([1.02, 0.98, 0.98])[None, None] ** nail[..., None]
    col = col * (1 - 0.18 * rim[..., None])
    for k in range(int(mrng.integers(1, 4))):   # creases at the joint
        c0 = -mrng.uniform(1.9, 2.6) * r - k * 0.12 * r
        crease = np.exp(-((along - c0 - 0.15 * across ** 2 / r) / 1.5) ** 2) * (np.abs(across) < 0.8 * rad)
        col = col * (1 - 0.12 * crease[..., None])
    col = col * (1 + 0.025 * mrng.normal(0, 1, (H, W, 1)).astype(np.float32))
    col = cv2.GaussianBlur(col.astype(np.float32), (0, 0), 0.8)
    off = (int(mrng.integers(3, 12)), int(mrng.integers(-8, 8)))
    sh = cv2.GaussianBlur(np.roll(mask, off, (0, 1)), (0, 0), mrng.uniform(5, 12))
    return blend(a, mask, col, np.clip(sh - mask, 0, 1), mrng.uniform(0.25, 0.5)), mask


def device(a, uu, vv, mrng, center, size, ang):
    """A dark signing-device-like box (rounded rectangle) with a small screen and buttons."""
    import cv2
    H, W = a.shape[:2]
    c, s = np.cos(ang), np.sin(ang)
    du, dv = uu - center[0], vv - center[1]
    x = du * c + dv * s
    y = -du * s + dv * c
    hw, hh = size[0] / 2, size[1] / 2
    rr = 0.18 * min(hw, hh)
    qx, qy = np.maximum(np.abs(x) - hw + rr, 0), np.maximum(np.abs(y) - hh + rr, 0)
    d = np.hypot(qx, qy) - rr
    mask = np.clip(-d / 1.5, 0, 1)
    v = mrng.uniform(20, 70)
    body = np.full((H, W, 3), v, np.float32) * (1 + 0.25 * (-y / hh))[..., None]
    body = body * (1 + 0.6 * np.exp(-((np.abs(d)) / 3) ** 2))[..., None]   # edge highlight
    # screen
    sx0, sx1 = -hw * mrng.uniform(0.6, 0.8), hw * mrng.uniform(0.2, 0.6)
    sy0, sy1 = -hh * mrng.uniform(0.5, 0.8), hh * mrng.uniform(-0.1, 0.4)
    scr = ((x > sx0) & (x < sx1) & (y > sy0) & (y < sy1)).astype(np.float32)
    sv = mrng.uniform(8, 25) if mrng.random() < 0.6 else mrng.uniform(150, 220)
    body = body * (1 - scr[..., None]) + sv * scr[..., None]
    if sv > 100:   # a lit screen with a few dark lines of text
        for k in range(int(mrng.integers(2, 5))):
            ly = sy0 + (k + 1) * (sy1 - sy0) / 6
            line = scr * (np.abs(y - ly) < 0.03 * hh) * (x < sx0 + (sx1 - sx0) * mrng.uniform(0.3, 0.9))
            body = body * (1 - 0.8 * line[..., None])
    for k in range(int(mrng.integers(0, 4))):   # buttons
        bx, by = mrng.uniform(-0.7, 0.7) * hw, mrng.uniform(0.5, 0.85) * hh
        bm = np.clip((0.09 * hh - np.hypot(x - bx, y - by)) / 1.2, 0, 1)
        body = body * (1 - bm[..., None]) + mrng.uniform(150, 230) * bm[..., None]
    off = (int(mrng.integers(4, 16)), int(mrng.integers(-12, 12)))
    sh = cv2.GaussianBlur(np.roll(mask, off, (0, 1)), (0, 0), mrng.uniform(5, 12))
    return blend(a, mask, body, np.clip(sh - mask, 0, 1), mrng.uniform(0.3, 0.55)), mask


def stick(a, uu, vv, mrng, p0, p1, r, color, shadow=True):
    """A pen or a cable segment: a shaded capsule with a highlight."""
    import cv2
    dist, rad, _ = capsule(uu, vv, p0, p1, r, r)
    mask = np.clip((rad - dist) / 1.2, 0, 1)
    q = np.clip(dist / max(r, 1), 0, 1)
    col = np.array(color, np.float32)[None, None] * (0.75 + 0.25 * np.sqrt(1 - q ** 2))[..., None]
    col = col + 60 * np.exp(-((q - 0.3) / 0.15) ** 2)[..., None]
    sh = None
    if shadow:
        sh = cv2.GaussianBlur(np.roll(mask, (int(r * 0.8) + 2, 2), (0, 1)), (0, 0), r + 2)
        sh = np.clip(sh - mask, 0, 1)
    return blend(a, mask, col, sh, 0.35), mask


def cable(a, uu, vv, mrng, W, H):
    """A thin cable crossing part of the frame along a smooth curve."""
    pts = [(mrng.uniform(-0.1, 1.1) * W, mrng.uniform(-0.1, 0.4) * H) for _ in range(4)]
    r = mrng.uniform(4, 9)
    col = [mrng.uniform(200, 245)] * 3 if mrng.random() < 0.6 else [mrng.uniform(15, 40)] * 3
    t = np.linspace(0, 1, 14)
    P = np.array(pts)
    curve = ((1 - t) ** 3)[:, None] * P[0] + (3 * (1 - t) ** 2 * t)[:, None] * P[1] + \
        (3 * (1 - t) * t ** 2)[:, None] * P[2] + (t ** 3)[:, None] * P[3]
    mask = np.zeros(a.shape[:2], np.float32)
    for k in range(len(curve) - 1):
        a, m = stick(a, uu, vv, mrng, curve[k], curve[k + 1], r, col, shadow=True)
        mask = np.maximum(mask, m)
    return a, mask


def placemat(mrng, h, w):
    """Woven placemat texture (float RGB 0-255)."""
    import cv2
    p = mrng.uniform(9, 18)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = mrng.uniform(0, np.pi)
    u = xx * np.cos(ang) + yy * np.sin(ang)
    v = -xx * np.sin(ang) + yy * np.cos(ang)
    wx, wy = np.sin(2 * np.pi * u / p), np.sin(2 * np.pi * v / p)
    weave = np.where((np.floor(u / p) + np.floor(v / p)) % 2 == 0, np.abs(wx), np.abs(wy))
    holes = ((np.abs(wx) < 0.25) & (np.abs(wy) < 0.25)).astype(np.float32)
    base = mrng.uniform(50, 150)
    g = base * (0.55 + 0.45 * weave) * (1 - 0.6 * holes)
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 0.8)
    tint = np.array([1.0, mrng.uniform(0.9, 1.0), mrng.uniform(0.75, 0.95)], np.float32)
    return g[..., None] * tint[None, None]


def props(a, inside, slip_quad, mrng, roll_boxes, uu, vv, strict=False):
    """Thumbs, device, pen over the composed frame (float RGB 0-255). Avoids hiding roll centres (at most a part
    of one group, like the references); with `strict` no roll box is touched by a prop (the placement is redrawn).
    Returns the frame, the occluder mask and the list of props drawn."""
    H, W = a.shape[:2]
    occ = np.zeros((H, W), np.float32)
    drawn = []
    centres = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in roll_boxes]

    def hides(mask):
        if strict:   # rolls whose box (grown by a margin) meets the occluder
            n = 0
            for b in roll_boxes:
                mg = 0.15 * max(b[2] - b[0], b[3] - b[1])
                x0, y0 = int(np.clip(b[0] - mg, 0, W - 1)), int(np.clip(b[1] - mg, 0, H - 1))
                x1, y1 = int(np.clip(b[2] + mg, 1, W)), int(np.clip(b[3] + mg, 1, H))
                n += bool(x1 > x0 and y1 > y0 and mask[y0:y1, x0:x1].max() > 0.5)
            return n
        n = 0
        for cx, cy in centres:
            xi, yi = int(np.clip(cx, 0, W - 1)), int(np.clip(cy, 0, H - 1))
            n += mask[yi, xi] > 0.5
        return n

    quad = np.array(slip_quad, np.float32)
    held = mrng.random() < 0.55
    if held:
        tone = SKIN[int(mrng.choice(4, p=[0.4, 0.35, 0.18, 0.07]))] * mrng.uniform(0.85, 1.05)
        n_th = 1 if mrng.random() < 0.6 else 2
        edges = list(range(4))
        mrng.shuffle(edges)
        for e in edges[:n_th * 2]:
            if n_th == 0:
                break
            p0, p1 = quad[e], quad[(e + 1) % 4]
            t = mrng.uniform(0.25, 0.75)
            pt = p0 + t * (p1 - p0)
            ctr = quad.mean(0)
            nrm = np.array([-(p1 - p0)[1], (p1 - p0)[0]])
            nrm /= max(np.linalg.norm(nrm), 1e-6)
            if (ctr - pt) @ nrm < 0:
                nrm = -nrm   # into the slip
            direction = nrm + mrng.normal(0, 0.25, 2)
            direction /= np.linalg.norm(direction)
            r = mrng.uniform(0.07, 0.12) * W
            tip = pt + direction * r * mrng.uniform(0.2, 1.3)
            trial, m = thumb(a.copy(), uu, vv, mrng, tip, direction, r, tone)
            if hides(m) <= (0 if strict else 3):
                a, occ = trial, np.maximum(occ, m)
                drawn.append("thumb")
                n_th -= 1
    if mrng.random() < (0.35 if not held else 0.2):
        for _ in range(4):
            cx = mrng.choice([mrng.uniform(-0.1, 0.25), mrng.uniform(0.75, 1.1)]) * W
            cy = mrng.uniform(-0.1, 1.1) * H
            size = (mrng.uniform(0.35, 0.6) * W, mrng.uniform(0.18, 0.3) * H)
            trial, m = device(a.copy(), uu, vv, mrng, (cx, cy), size, mrng.uniform(-0.6, 0.6))
            if hides(m) == 0:
                a, occ = trial, np.maximum(occ, m)
                drawn.append("device")
                break
    if mrng.random() < 0.2:
        for _ in range(4):
            ang = mrng.uniform(0, np.pi)
            cx, cy = mrng.uniform(0, 1) * W, mrng.uniform(0, 1) * H
            L = mrng.uniform(0.4, 0.8) * H
            p0 = (cx - np.cos(ang) * L / 2, cy - np.sin(ang) * L / 2)
            p1 = (cx + np.cos(ang) * L / 2, cy + np.sin(ang) * L / 2)
            col = [[30, 30, 35], [40, 50, 120], [180, 180, 185], [150, 30, 30]][int(mrng.integers(4))]
            trial, m = stick(a.copy(), uu, vv, mrng, p0, p1, mrng.uniform(0.012, 0.02) * W, col)
            if hides(m) == 0:
                a, occ = trial, np.maximum(occ, m)
                drawn.append("pen")
                break
    return a, occ, drawn
