"""Marks and text that real dice sheets carry around the rolls (model key `extras`), drawn on the finished page: the rolls keep the
place and the shape they have without the key, so two sheets of the same seed and the same `pad` differ by the marks only (own random draws).

  pad         [left, right] blank paper added at the sides, in roll heights (use the same value for the sheets to compare)
  separators  {"kind": "comma" | "dash" | "dot" | "slash", "size": [lo, hi], "row_end": p}  a mark after each roll that has room for it; p: share of the rows closed by a hook
  prefix      {"chars": "HT", "size": [lo, hi]}   a letter right before each group of rolls (coin flip and dice in one code)
  labels      {"format": "{row})" | "{last})" | "{row}.", "gap": [lo, hi], "size": [lo, hi]}   a label before each row: number of the row, or of its last roll
  side        {"kind": "words" | "numbered" | "print_codes", "scale": [lo, hi], "gap": [lo, hi]}   lines of text at the right of the block, in roll heights; print_codes = lines of a printed
              dice word list ("25314 grape"). The camera frames the rolls, not this text: it may run out of the frame
  bars        {"count": n, "width": [lo, hi], "marks": bool}   thick strokes of the pen between two rolls of a row; check marks at the end of the rows
  form        {"style": "cells" | "box" | "line", "numbers": bool}   printed form lines around each group (one box per character, one box, or a line below), printed numbers before it
  rules       {"row": n, "side": bool}   lines of the pen: n horizontal ones between two rows, one vertical one between the block and the text beside it
  grid5       {"width": [lo, hi]}   the line in the middle of a grid drawn thick (columns 5 | 6, and rows 5 | 6)
  framed      true: labels and prefixes count as labels of the sheet, text beside as context, so that the frame and the paper hold them
Truth: out["extras"] = the boxes of the marks, page pixels before the crop.
"""
import numpy as np
from PIL import Image

import sheets


def rows_of(rolls):
    """Indices of the rolls by row, in the order of the page (a new row starts when x falls back)."""
    rows = [[0]]
    for i in range(1, len(rolls)):
        a, b = rolls[i - 1]["box"], rolls[i]["box"]
        if b[0] < a[0] or abs(b[1] + b[3] - a[1] - a[3]) / 2 > 0.8 * max(a[3] - a[1], b[3] - b[1]):
            rows.append([])
        rows[-1].append(i)
    return rows


def groups_of(rolls, rows):
    """First index of each group: start of a row, or a gap clearly wider than the usual interval."""
    cx = [(r["box"][0] + r["box"][2]) / 2 for r in rolls]
    d = [cx[b] - cx[a] for r in rows for a, b in zip(r, r[1:])]
    med = float(np.median(d)) if d else 0.0
    return [i for r in rows for k, i in enumerate(r) if k == 0 or cx[i] - cx[r[k - 1]] > 1.55 * med]


def draw(img, out, g, w, words, cfg):
    """img: page (PIL); out: truth of the sheet, boxes shifted by the padding; g: random generator; w: the writer of the rolls. Returns the page."""
    a = np.asarray(img, np.float32) / 255
    rolls = out["rolls"]
    h = float(np.median([r["box"][3] - r["box"][1] for r in rolls]))
    if cfg.get("pad"):
        l, r = (int(round(v * h)) for v in cfg["pad"])
        side = lambda n: np.repeat(np.median(a[:, :1] if n == l else a[:, -1:], axis=(0, 1), keepdims=True), a.shape[0], 0).repeat(n, 1)
        a = np.concatenate([side(l), a, side(r)], 1).astype(np.float32)
        if not cfg.get("framed"):   # grain of the first version: a faint grey band once written onto a photographed slip
            a[:, :l] *= 1 + 0.01 * g.normal(0, 1, (a.shape[0], l, 1)).astype(np.float32)
        sh = lambda b: [b[0] + l, b[1], b[2] + l, b[3]]
        for x in rolls:
            x["box"] = sh(x["box"])
        for k in ("labels", "text", "context"):
            if out.get(k):
                out[k] = [sh(b) for b in out[k]]
        if out.get("grid_box"):
            out["grid_box"] = sh(out["grid_box"])
    H, W = a.shape[:2]
    rows = rows_of(rolls)
    marks = out["extras"] = []
    pen = int(max(1, round(0.08 * h)))
    line = lambda p, q, n=pen: sheets.pen_line(a, p, q, g, n, w.color, w.darkness)
    c = cfg.get("separators")
    if c:
        for r in rows:
            for i, j in zip(r, r[1:] + [None]):
                b, s = rolls[i]["box"], h * g.uniform(*c.get("size", [0.25, 0.45]))
                room = rolls[j]["box"][0] - b[2] if j is not None else 9 * h
                if j is None:   # end of the row
                    if g.random() < c.get("row_end", 0.0):
                        x, y = b[2] + 0.5 * h, b[3] - 0.1 * h
                        line((x, y - 0.35 * h), (x + 0.05 * h, y)), line((x + 0.05 * h, y), (x - 0.25 * h, y + 0.05 * h))
                        marks.append([int(x - 0.3 * h), int(y - 0.4 * h), int(x + 0.1 * h), int(y + 0.1 * h)])
                    continue
                if room < 0.22 * h:
                    continue
                x, base = b[2] + min(0.5 * room, 0.45 * h) + g.normal(0, 0.04 * h), b[3]
                if c["kind"] == "comma":
                    p, q = (x + 0.12 * s, base - 0.45 * s), (x - 0.15 * s, base + 0.55 * s)
                elif c["kind"] == "slash":
                    p, q = (x + 0.15 * h, b[1]), (x - 0.15 * h, base)
                elif c["kind"] == "dash":
                    m, s = (b[1] + b[3]) / 2, min(s, 0.8 * room)
                    p, q = (x - 0.5 * s, m), (x + 0.5 * s, m + g.normal(0, 0.05 * h))
                else:
                    p, q = (x, base - 0.12 * h), (x + 0.06 * h, base - 0.06 * h)
                line(p, q, pen if c["kind"] != "dot" else max(2, int(round(0.14 * h))))
                marks.append([int(min(p[0], q[0])) - 1, int(min(p[1], q[1])) - 1, int(max(p[0], q[0])) + 2, int(max(p[1], q[1])) + 2])
    heads = {}   # first roll of a group -> left edge of its letter
    c = cfg.get("prefix")
    if c:
        for i in groups_of(rolls, rows):
            b = rolls[i]["box"]
            ch = c["chars"][int(g.integers(len(c["chars"])))]
            hh = h * g.uniform(*c.get("size", [0.9, 1.05]))
            k = w.ink(ch, hh, g)
            if k is None:
                continue
            x, y = int(b[0] - 0.22 * h - k.shape[1]), int((b[1] + b[3]) / 2 - k.shape[0] / 2 + g.normal(0, 0.04 * h))
            sheets.put(a, k, x, y, w.darkness * g.uniform(0.9, 1.0), w.color)
            marks.append([x, y, x + k.shape[1], y + k.shape[0]])
            heads[i] = x
            if cfg.get("framed"):
                out["labels"].append(marks[-1])
    c = cfg.get("labels")
    if c:
        for k, r in enumerate(rows):
            b, s = rolls[r[0]]["box"], c["format"].format(row=k + 1, last=r[-1] + 1)
            hh = h * g.uniform(*c.get("size", [0.75, 0.95]))
            wide = hh * sum(0.35 if ch in ").:" else 0.62 if ch != "1" else 0.35 for ch in s) + 0.15 * hh * len(s)
            cy = (b[1] + b[3]) / 2
            q, xe = w.text(a, s.rstrip(")"), b[0] - wide - h * g.uniform(*c.get("gap", [0.3, 0.9])), cy, hh, g)
            if q and s.endswith(")"):   # the writer has no glyph for it: an arc in two strokes
                xe, r_ = q[2] + 0.12 * hh, hh * g.uniform(0.55, 0.7)
                line((xe, cy - r_), (xe + 0.16 * hh, cy)), line((xe + 0.16 * hh, cy), (xe, cy + r_))
                q = [q[0], min(q[1], int(cy - r_)), int(xe + 0.2 * hh), max(q[3], int(cy + r_))]
            if q:
                marks.append(q)
                if cfg.get("framed"):
                    out["labels"].append(q)
    c = cfg.get("side")
    if c:
        hh = h * g.uniform(*c["scale"])
        x0 = max(r["box"][2] for r in rolls) + h * g.uniform(*c.get("gap", [0.7, 1.5]))
        y, y1 = min(r["box"][1] for r in rolls) + hh / 2, max(r["box"][3] for r in rolls)
        step = hh * g.uniform(1.5, 2.0)
        ncol, num = 1 if hh > 0.6 * h or c.get("one_column") else 2, 0
        while y < y1:
            for k in range(ncol):
                s = words[int(g.integers(len(words)))]
                x = x0 + k * 11 * hh
                if c["kind"] == "print_codes":
                    s = "".join(str(v) for v in g.integers(1, 7, 5)) + "  " + s
                    x1, yb = int(min(W, x + 12 * hh)), int(min(H, y + hh))
                    if x1 - x > 4 * hh:   # drawn on a window: printed_text allocates a page-sized mask
                        win = a[int(max(0, y - hh)):yb, int(x):x1].copy()
                        q = sheets.printed_text(win, s, 2, y + hh / 2 - int(max(0, y - hh)), hh, g)
                        a[int(max(0, y - hh)):yb, int(x):x1] = win
                        q = q and [q[0] + int(x), q[1] + int(max(0, y - hh)), q[2] + int(x), q[3] + int(max(0, y - hh))]
                    else:
                        q = None
                else:
                    if c["kind"] == "numbered":
                        num += 1
                        s = f"{num}. {s}"
                    q = w.text(a, s, x, y, hh, g)[0] if x < W else None
                if q:
                    marks.append(q)
                    if cfg.get("framed"):
                        out.setdefault("context", []).append([max(0, q[0]), max(0, q[1]), min(W, q[2]), min(H, q[3])])
            y += step
    c = cfg.get("form")
    if c:
        gs, tone = groups_of(rolls, rows), [g.uniform(0.3, 0.6)] * 3
        thin = max(1, int(round(0.03 * h)))
        for k, i in enumerate(gs):
            idx = range(i, gs[k + 1] if k + 1 < len(gs) else len(rolls))
            B = [rolls[j]["box"] for j in idx]
            x0, x1 = heads.get(i, B[0][0]) - 0.18 * h, B[-1][2] + 0.18 * h
            y0, y1 = min(b[1] for b in B) - 0.14 * h, max(b[3] for b in B) + 0.14 * h
            seg = [((x0, y1), (x1, y1))]
            if c["style"] != "line":
                seg += [((x0, y0), (x1, y0)), ((x0, y0), (x0, y1)), ((x1, y0), (x1, y1))]
            if c["style"] == "cells":
                e = ([heads[i] + 0.7 * h] if i in heads else []) + [b[2] for b in B]
                s = [b[0] for b in B] if i in heads else [b[0] for b in B[1:]]
                seg += [((x, y0), (x, y1)) for x in ((max(u, 0) + v) / 2 for u, v in zip(e, s))]
            for p, q in seg:   # printed: straight and even
                xa, xb, ya, yb = int(round(p[0])), int(round(q[0])), int(round(p[1])), int(round(q[1]))
                sheets.put(a, np.full((yb - ya + thin, xb - xa + thin), 0.9, np.float32), xa, ya, 0.85, tone)
            if c.get("numbers"):
                hh = 0.45 * h
                xa, ya = int(max(0, x0 - 1.4 * h)), int(max(0, (y0 + y1) / 2 - hh))
                win = a[ya:int(min(H, ya + 2 * hh)), xa:int(max(1, x0 - 0.1 * h))].copy()
                q = sheets.printed_text(win, str(k + 1), win.shape[1] - 2, 1.5 * hh, hh, g, anchor="rs") if min(win.shape[:2]) > 8 else None
                if q:
                    a[ya:ya + win.shape[0], xa:xa + win.shape[1]] = win
                    marks.append([q[0] + xa, q[1] + ya, q[2] + xa, q[3] + ya])
                    if cfg.get("framed"):
                        out["labels"].append(marks[-1])
    c = cfg.get("rules")
    if c:
        X0, X1 = min(r["box"][0] for r in rolls), max(r["box"][2] for r in rolls)
        if c.get("row") and len(rows) > 2:
            for k in g.choice(np.arange(1, len(rows)), min(c["row"], len(rows) - 1), replace=False):
                y = (max(rolls[i]["box"][3] for i in rows[k - 1]) + min(rolls[i]["box"][1] for i in rows[k])) / 2
                line((X0 - g.uniform(0, 1.0) * h, y), (X1 + g.uniform(0, 1.0) * h, y))
        if c.get("side"):
            x = X1 + 0.4 * h
            line((x, min(r["box"][1] for r in rolls) - 0.3 * h), (x, max(r["box"][3] for r in rolls) + 0.3 * h))
    c = cfg.get("grid5")
    if c and len(rows) > 1 and max(len(r) for r in rows) >= 6:
        t = int(round(max(2, h * g.uniform(*c.get("width", [0.08, 0.16])))))
        full = max(rows, key=len)
        x = (rolls[full[4]]["box"][2] + rolls[full[5]]["box"][0]) / 2
        Y0, Y1 = min(r["box"][1] for r in rolls), max(r["box"][3] for r in rolls)
        line((x, Y0 - 0.1 * h), (x, Y1 + 0.1 * h), t)
        if len(rows) >= 8:
            y = (max(rolls[i]["box"][3] for i in rows[4]) + min(rolls[i]["box"][1] for i in rows[5])) / 2
            line((min(r["box"][0] for r in rolls) - 0.2 * h, y), (max(r["box"][2] for r in rolls) + 0.2 * h, y), t)
    c = cfg.get("bars")
    if c:
        inner = [i for r in rows for i in r[1:]]
        for i in g.choice(inner, min(c.get("count", 0), len(inner)), replace=False) if inner else []:
            p, q = rolls[i - 1]["box"], rolls[i]["box"]
            x, t = (p[2] + q[0]) / 2, max(2, h * g.uniform(*c.get("width", [0.1, 0.2])))
            y0, y1 = min(p[1], q[1]) - 0.1 * h, max(p[3], q[3]) + 0.1 * h
            line((x, y0), (x + g.normal(0, 0.03) * h, y1), int(round(t)))
            marks.append([int(x - t), int(y0), int(x + t), int(y1)])
        if c.get("marks"):
            xe = max(r["box"][2] for r in rolls) + 1.1 * h
            for r in rows:
                b = rolls[r[-1]]["box"]
                marks.append(sheets.check_mark(a, g, w, xe, (b[1] + b[3]) / 2, h * g.uniform(0.6, 0.9)))
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
