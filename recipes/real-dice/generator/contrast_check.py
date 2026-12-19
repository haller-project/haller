"""Filter of the rendered scenes (contrast floor of the default model): measures, on the rendered
capture (`<id>.jpg`, converted to gray), for every in-frame die whose top face is visible (top_visible_frac >= 0.8):

  pip  = distance between the median of the top face (body) and its low tail (dark pips) or high tail (light pips;
         polarity from the batch styles), at a percentile set by the face value (0.5 for 1, 1 for 2, 2 for 3, 3 for 4-6);
  bg   = |median of the top face - median of a ring around the die box, other dice left out| (body against the
         background); --ring-pct takes a higher percentile of the ring instead of the median, which leaves the die's
         own shadow out.

A scene passes when every measured die has pip >= --pip-min and bg >= --bg-min (gray levels 0-255), and, with 3 dice
or more, no die rests away from the group: the distance from each die to its nearest neighbour (truth pos_mm) is at
most --straggler times the die size. Every die must rest flat: a scene with a die flagged cocked or
tilted more than --max-tilt degrees fails.

    python contrast_check.py SCENES_DIR [--pip-min 70] [--bg-min 25] [--straggler 3.5] [--max-tilt 5]
        [--ring-pct 50] [--out REPORT.json]

Writes the report (per scene: pass flag and per-die values) and prints the share of scenes that pass.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


PIP_PCT = {1: 0.5, 2: 1.0, 3: 2.0}   # tail percentile per face value; 3.0 for 4-6


def lum(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def pip_signs(style_dice, values):
    """-1 when the pips of a die are darker than its body, +1 when lighter (from the scene's batch styles)."""
    out = []
    for st, v in zip(style_dice, values):
        pc = st["one_color"] if v == 1 and st.get("one_color") else st["pip"]["color"]
        out.append(-1 if lum(pc) < lum(st["body"]["color"]) else 1)
    return out


def measure(prefix, styles=None, ring_pct=50.0):
    t = json.load(open(f"{prefix}.truth.json"))
    im = Image.open(f"{prefix}.jpg").convert("L")
    a = np.asarray(im).astype(float)
    sx = im.width / t["capture"][0]
    out = []
    signs = pip_signs(styles, [d.get("value") for d in t["dice"]]) if styles else None
    for i, d in enumerate(t["dice"]):
        if not d.get("in_frame", True) or d.get("top_visible_frac", 1) < 0.8:
            continue
        c = np.array(d["top_corners"]) * sx
        cen = c.mean(0)
        m = Image.new("L", im.size, 0)
        ImageDraw.Draw(m).polygon([tuple(p) for p in cen + (c - cen) * 0.85], fill=1)
        v = a[np.asarray(m) > 0]
        if v.size < 30:
            continue
        body = float(np.median(v))
        # The pips cover a share of the top face that grows with the value: a single pip covers ~1-2 % of it, so the
        # tail percentile is set from the value (a fixed 3rd percentile missed the 1 face).
        q = PIP_PCT.get(d.get("value"), 3.0)
        lo, hi = np.percentile(v, [q, 100 - q])
        sign = signs[i] if signs and i < len(signs) else 0
        # Known pip polarity (dark pips on a light body or the reverse): only that tail counts, so a specular
        # highlight on a light die is not taken for pips.
        pip = body - lo if sign < 0 else hi - body if sign > 0 else max(body - lo, hi - body)
        x0, y0, x1, y1 = (np.array(d["vis_box"]) * sx).tolist()
        w = max(x1 - x0, y1 - y0)
        X0, Y0 = max(int(x0 - 0.4 * w), 0), max(int(y0 - 0.4 * w), 0)
        X1, Y1 = min(int(x1 + 0.4 * w), a.shape[1]), min(int(y1 + 0.4 * w), a.shape[0])
        ring = a[Y0:Y1, X0:X1]
        inner = np.zeros(ring.shape, bool)
        inner[max(int(y0) - Y0, 0):int(y1) - Y0, max(int(x0) - X0, 0):int(x1) - X0] = True
        # The other dice are not background: their hulls are left out of the ring (crowded dice of one colour
        # otherwise measure a die against its neighbours).
        others = Image.new("L", (ring.shape[1], ring.shape[0]), 0)
        dr = ImageDraw.Draw(others)
        for j, e in enumerate(t["dice"]):
            if j != i and e.get("hull") and len(e["hull"]) >= 3:
                dr.polygon([(x * sx - X0, y * sx - Y0) for x, y in e["hull"]], fill=1)
        keep = ~inner & (np.asarray(others) == 0)
        if keep.sum() < 0.1 * (~inner).sum():
            keep = ~inner   # die surrounded by others: the old ring
        # ring_pct 50: median of the ring; a higher percentile measures the surface outside the die's own shadow
        # (the shadow only darkens the ring).
        bg = float(np.percentile(ring[keep], ring_pct)) if keep.any() else body
        out.append(dict(die=i, value=d.get("value"), pip=round(pip, 1), bg=round(abs(body - bg), 1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes")
    ap.add_argument("--pip-min", type=float, default=70)
    ap.add_argument("--bg-min", type=float, default=25)
    ap.add_argument("--straggler", type=float, default=3.5)
    ap.add_argument("--max-tilt", type=float, default=5.0)
    ap.add_argument("--ring-pct", type=float, default=50.0,
                    help="percentile of the background ring (50 = median; e.g. 75 leaves the die's own shadow out)")
    ap.add_argument("--out")
    a = ap.parse_args()
    rep = {}
    sizes, styles = {}, {}   # scene id -> die sizes (mm) and styles, from the batch files next to the scenes folder
    for b in (Path(a.scenes).parent / "batches").glob("*.json"):
        for sc in json.load(open(b))["scenes"]:
            sizes[sc["id"]] = [d["style"]["size_mm"] for d in sc["dice"]]
            styles[sc["id"]] = [d["style"] for d in sc["dice"]]
    for f in sorted(Path(a.scenes).glob("*.truth.json")):
        sid = f.name[: -len(".truth.json")]
        dice = measure(str(f.parent / sid), styles.get(sid), a.ring_pct)
        ok = all(x["pip"] >= a.pip_min and x["bg"] >= a.bg_min for x in dice)
        t = json.load(open(f))
        pos = np.array([d["pos_mm"][:2] for d in t["dice"]], float)
        size = np.array(sizes.get(sid, [16.0] * len(pos)), float)
        nn = []
        if len(pos) >= 3:
            dd = np.hypot(*(pos[:, None] - pos[None]).transpose(2, 0, 1))
            np.fill_diagonal(dd, np.inf)
            nn = (dd.min(1) / size).round(2).tolist()
        straggler = bool(nn) and max(nn) > a.straggler
        tilted = any(d.get("cocked") or d.get("tilt_deg", 0) > a.max_tilt for d in t["dice"])
        rep[sid] = dict(ok=ok and not straggler and not tilted, straggler=straggler, tilted=tilted, nn_over_size=nn,
                        dice=dice)
    n = len(rep)
    k = sum(v["ok"] for v in rep.values())
    if a.out:
        json.dump(dict(pip_min=a.pip_min, bg_min=a.bg_min, ring_pct=a.ring_pct, scenes=rep), open(a.out, "w"), indent=0)
    print(f"{k}/{n} scenes pass (pip >= {a.pip_min}, bg >= {a.bg_min}); failing: "
          + " ".join(s for s, v in rep.items() if not v["ok"]))


if __name__ == "__main__":
    main()
