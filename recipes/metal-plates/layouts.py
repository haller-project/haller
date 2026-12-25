"""Layouts of stamped backups other than one plate with rows of words:
sticks or tags holding one word each, and two plates laid side by side. Used by plate_gen.py when the model has a key
"layout" = {"kind": "sticks" | "tags" | "pair"}.

All pieces of a photo go into one height field: the outline is the union of the pieces (signed distance, mm, positive
inside), so scene.py needs no change. Coordinates: mm, x right, y down, as in plate_gen.py.
"""
import math

import numpy as np

# Invented makers and product words for the brand mark; some product words are BIP39 words on purpose.
SYLLABLES_C, SYLLABLES_V = "BCDFGKLMNPRSTVZ", "AEIOU"
PRODUCT = ["KEY", "KEYS", "SEED", "SAFE", "STEEL", "VAULT", "CARD", "LOCK", "METAL", "GUARD", "BACKUP", "STORE"]


class Piece:
    """One stick, tag or plate: centre, length (along u), height (along v), rotation, ends, hole."""

    def __init__(self, cx, cy, L, h, ang, radius, tip_end=0, holes=()):
        self.cx, self.cy, self.L, self.h, self.ang = cx, cy, L, h, ang
        self.radius, self.tip_end, self.holes = radius, tip_end, list(holes)   # holes: (u, v, r)

    def point(self, u, v):
        c, s = math.cos(self.ang), math.sin(self.ang)
        return self.cx + u * c - v * s, self.cy + u * s + v * c

    def extent(self):
        c, s = abs(math.cos(self.ang)), abs(math.sin(self.ang))
        return self.L / 2 * c + self.h / 2 * s, self.L / 2 * s + self.h / 2 * c

    def sdf(self, x, y):
        c, s = math.cos(self.ang), math.sin(self.ang)
        dx, dy = x - self.cx, y - self.cy
        u, v = dx * c + dy * s, -dx * s + dy * c
        r = self.radius
        qx, qy = np.abs(u) - (self.L / 2 - r), np.abs(v) - (self.h / 2 - r)
        outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
        sd = -outside
        if self.tip_end:     # pointed end: the half height tapers over 0.9 h to 0.06 h
            tip = 0.9 * self.h
            a = np.clip((u * self.tip_end - (self.L / 2 - tip)) / tip, 0, 1)
            half = self.h / 2 * (1 - 0.88 * a)
            sd = np.minimum(sd, (half - np.abs(v)) * 0.92)
        for hu, hv, hr in self.holes:
            sd = np.minimum(sd, np.hypot(u - hu, v - hv) - hr)
        return sd


def outline(pieces, Wmm, Hmm, ppm):
    ny, nx = int(round(Hmm * ppm)), int(round(Wmm * ppm))
    sd = np.full((ny, nx), -50.0, np.float32)
    for p in pieces:
        ex, ey = p.extent()
        x0, x1 = max(0, int((p.cx - ex - 1) * ppm)), min(nx, int((p.cx + ex + 1) * ppm) + 1)
        y0, y1 = max(0, int((p.cy - ey - 1) * ppm)), min(ny, int((p.cy + ey + 1) * ppm) + 1)
        x = (np.arange(x0, x1, dtype=np.float32) + 0.5) / ppm
        y = (np.arange(y0, y1, dtype=np.float32)[:, None] + 0.5) / ppm
        sd[y0:y1, x0:x1] = np.maximum(sd[y0:y1, x0:x1], p.sdf(x, y))
    return sd


def stamp(piece, ch, u, v, wi, kind, cap, **kw):
    x, y = piece.point(u, v)
    return dict(ch=ch, x=x, y=y, wi=wi, kind=kind, cap=cap, ang=piece.ang, depth=1.0, raised=False, mirror=False, **kw)


def text_width(text, cap, width, gap=0.22):
    return sum(width(c, cap) for c in text) + gap * cap * max(0, len(text) - 1)


def stamp_text(piece, text, u0, v, wi, kind, cap, width, gap=0.22, **kw):
    out, u = [], u0
    for c in text:
        w = width(c, cap)
        out.append(dict(stamp(piece, c, u + w / 2, v, wi, kind, cap), **kw))
        u += w + gap * cap
    return out


def brand_text(rng):
    name = "".join(SYLLABLES_C[rng.integers(len(SYLLABLES_C))] + SYLLABLES_V[rng.integers(len(SYLLABLES_V))]
                   for _ in range(int(rng.integers(2, 4))))
    a, b = (str(x) for x in rng.choice(PRODUCT, 2, replace=False))
    return str(rng.choice([f"{name}-{a}", f"{a}-{b}", f"{name} {a}", f"CRYPTO-{a}", name]))


def pieces_layout(toks, kind, rng, H, width):
    """Sticks or tags, one word each. Returns (stamps, pieces, Wmm, Hmm, info)."""
    n_words = len(toks)
    n = 12 if n_words == 12 and rng.random() < 0.6 else int(rng.integers(6, n_words + 1))
    first = int(rng.integers(0, n_words - n + 1))
    words = list(range(first, first + n))
    pitch = float(rng.uniform(0.8, 3.2)) * H
    face = rng.random() < 0.8
    num_cap = H * float(rng.uniform(1.2, 2.0))
    num_depth = float(rng.uniform(1.0, 1.6))
    mirrored = rng.random() < 0.5
    mirror_raised = rng.random() < 0.6
    turned_share = float(rng.uniform(0, 0.2))
    brand = rng.random() < 0.6
    hole_end = int(rng.choice([-1, 1]))
    has_hole_p = 0.9
    two_lines = kind == "tags" and rng.random() < 0.5
    if kind == "sticks":
        h = H * float(rng.uniform(max(2.2, 1.2 * num_cap / H), 4.0))
        aspect = float(rng.uniform(5.0, 10.0))
        tip = bool(rng.random() < 0.5)
        radius = h * float(rng.uniform(0.35, 0.5))
        two_lines = False
    else:
        h = H * float(rng.uniform(4.0, 5.5) if two_lines else rng.uniform(2.2, 4.0))
        num_cap = min(num_cap, 0.36 * h if two_lines else 0.75 * h)
        aspect = float(rng.uniform(1.8, 4.0))
        tip = False
        radius = h * float(rng.uniform(0.05, 0.45))
    hole_r = h * float(rng.uniform(0.18, 0.3))
    if two_lines:
        hole_r = min(hole_r, 0.22 * h)
    # Room taken at the two ends (hole, tip, margins) and by the numbers of the piece.
    end_hole = 2 * hole_r + 0.35 * h
    end_other = 0.9 * h if tip else 0.3 * h
    num_w = (text_width("24", num_cap, width) + 0.6 * H) if face and not two_lines else 0.0
    mir_w = (text_width("24", num_cap, width) + 0.6 * H) if mirrored else 0.0
    used = end_hole + end_other + num_w + mir_w
    tight = max(text_width(toks[i], H, width, 0.18) for i in words)
    L = max(h * aspect, used + tight + 0.5 * H)
    free = L - used
    stamps, pieces = [], []
    total = n + (1 if brand else 0)
    gap_y = float(rng.uniform(0.04, 0.8)) * h
    gap_x = float(rng.uniform(0.04, 0.8)) * h
    rot_sd = float(rng.uniform(0, 4.0))
    shift_sd = float(rng.uniform(0, 0.3)) * h
    ratio = float(rng.uniform(0.9, 1.35))       # target height over width of the arrangement (portrait frame)
    cols = min((1, 2, 3), key=lambda c: abs(math.log(math.ceil(total / c) * (h + gap_y) / (c * (L + gap_x)) / ratio)))
    rows = math.ceil(total / cols)
    angs = [math.radians(float(np.clip(rng.normal(0, rot_sd), -10, 10))) for _ in range(total)]
    shifts = [float(rng.normal(0, shift_sd)) for _ in range(total)]
    # Row pitch that keeps two rotated neighbours of a column apart.
    y = 0.0
    centres = [None] * total
    for c in range(cols):
        y, prev = 0.0, None
        for i in range(c * rows, min(total, (c + 1) * rows)):
            if prev is not None:
                y += h + gap_y + L / 2 * abs(math.sin(angs[i]) - math.sin(angs[prev]))
            centres[i] = (c * (L + gap_x + h * 0.6) + shifts[i], y)
            prev = i
    n_turned = 0
    for i in range(total):
        cx, cy = centres[i]
        header = brand and i % rows == 0 and i == 0
        turned = not header and rng.random() < turned_share
        ang = angs[i] + (math.pi if turned else 0.0)
        hole = rng.random() < has_hole_p
        holes = [(hole_end * (L / 2 - hole_r - 0.18 * h), 0.0, hole_r)] if hole else []
        p = Piece(cx, cy, L, h, ang, radius, -hole_end if tip else 0, holes)
        pieces.append(p)
        lo = -L / 2 + (end_hole if hole_end < 0 else end_other)
        if header:
            text = brand_text(rng)
            cap = min(0.55 * h, H * 1.8)
            room = L - end_hole - end_other
            cap *= min(1.0, room / max(1e-6, text_width(text.replace(" ", "I"), cap, width)))
            u = lo + (room - text_width(text.replace(" ", "I"), cap, width)) * float(rng.uniform(0.1, 0.9))
            for c in text:
                w = width("I" if c == " " else c, cap)
                if c != " ":
                    stamps.append(stamp(p, c, u + w / 2, 0.0, -1, "brand", cap))
                u += w + 0.22 * cap
            continue
        wi = words[i - (1 if brand else 0)]
        n_turned += turned
        v_word = 0.18 * h if two_lines else 0.0
        if face and two_lines:
            num = str(wi + 1)
            stamps += stamp_text(p, num, lo + (free - text_width(num, num_cap, width)) / 2, -0.25 * h, wi, "num",
                                 num_cap, width, depth=num_depth)
        elif face:
            stamps += stamp_text(p, str(wi + 1), lo, 0.0, wi, "num", num_cap, width, depth=num_depth)
        tok = toks[wi]
        u0 = lo + num_w
        k = len(tok)
        natural = text_width(tok, H, width, 0.18)
        room = free - 0.3 * H
        if k > 1:
            step = min(pitch, (room - width(tok[-1], H)) / (k - 1))
            step = max(step, natural / k)
        else:
            step = 0.0
        span = step * (k - 1) + width(tok[-1], H)
        start = u0 + max(0.0, room - span) * float(rng.uniform(0.2, 0.8))
        for j, c in enumerate(tok):
            jit = float(rng.normal(0, 0.08)) * H
            stamps.append(stamp(p, c, start + j * step + width(c, H) / 2 + jit, v_word, wi,
                                "turned" if turned else "word", H))
        if mirrored and rng.random() < 0.8:
            other = str((wi + 12) % 24 + 1)
            end = lo + num_w + free + mir_w
            seq = stamp_text(p, other[::-1], end - text_width(other, num_cap, width), v_word, -1, "mirror", num_cap,
                             width, depth=num_depth, mirror=True, raised=mirror_raised)
            stamps += seq
    # Shift everything into the positive quadrant.
    x0 = min(p.cx - p.extent()[0] for p in pieces) - 1.5
    y0 = min(p.cy - p.extent()[1] for p in pieces) - 1.5
    for p in pieces:
        p.cx -= x0
        p.cy -= y0
    for s in stamps:
        s["x"] -= x0
        s["y"] -= y0
    Wmm = max(p.cx + p.extent()[0] for p in pieces) + 1.5
    Hmm = max(p.cy + p.extent()[1] for p in pieces) + 1.5
    info = dict(kind=kind, pieces=total, words=n, pitch_cap=pitch / H, turned=int(n_turned), brand=bool(brand),
                mirrored=bool(mirrored), face=bool(face), cols=cols)
    return stamps, pieces, Wmm, Hmm, info


def pair_layout(toks, variant, rng, H, font, build_layout):
    """Two plates of one seed laid side by side (or one above the other), touching or nearly."""
    half = len(toks) // 2
    blocks = []
    for part in (toks[:half], toks[half:]):
        _, chars, tw, th = build_layout(part, variant, rng, H, int(rng.choice([1, 1, 2])), font)
        blocks.append((chars, tw, th))
    margin = float(rng.uniform(3, 8))
    w = max(b[1] for b in blocks) + 2 * margin
    h = max(b[2] for b in blocks) + 2 * margin
    gap = float(rng.uniform(0.04, 0.3)) * h
    side = w <= h * 1.3          # side by side when the plates are tall, stacked otherwise
    radius = float(rng.choice([1.0, 3.0, 5.0]))
    stamps, pieces = [], []
    for k, (chars, tw, th) in enumerate(blocks):
        cx = w / 2 + 1.5 + (k * (w + gap) if side else 0.0)
        cy = h / 2 + 1.5 + (0.0 if side else k * (h + gap))
        p = Piece(cx, cy, w, h, math.radians(float(rng.normal(0, 1.5))), radius)
        pieces.append(p)
        for ch, x, y, wi, kind in chars:
            u = x + margin - w / 2
            v = y + margin - h / 2 + H / 2
            stamps.append(stamp(p, ch, u, v, wi + k * half, kind, H, left=True))
    x0 = min(p.cx - p.extent()[0] for p in pieces) - 1.5
    y0 = min(p.cy - p.extent()[1] for p in pieces) - 1.5
    for p in pieces:
        p.cx -= x0
        p.cy -= y0
    for s in stamps:
        s["x"] -= x0
        s["y"] -= y0
    Wmm = max(p.cx + p.extent()[0] for p in pieces) + 1.5
    Hmm = max(p.cy + p.extent()[1] for p in pieces) + 1.5
    return stamps, pieces, Wmm, Hmm, dict(kind="pair", pieces=2, words=len(toks))
