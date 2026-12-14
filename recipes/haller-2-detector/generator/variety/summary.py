"""Variety factors derived from the ground truth of a generated page (word geometry, cards, truncation), without
random draws.

The definitions follow those of the script that measures the real-photo statistics, so that the logged values are
comparable to the statistics measured on real photos:
  word_height          median height of the word boxes / short side of the image;
  axis_deg        text axis modulo 180 (circular median of the long side of the word boxes);
  tilt_deg  deviation of the axis from the nearest multiple of 90°;
  card_share     area of the target card quadrilateral / image area;
  perspective    ratio of the opposite sides of the card quadrilateral, minus 1 (max over the two pairs);
  columns       median number of words per text line.
The gaps between letters (`record_word`) are measured on the clean ink of the word, before the photo step:
  max_letter_gap  largest inner gap of the word / height of the word ink box (one value per word).
"""
import math

import numpy as np

from . import journal as J


def record_word(m):
    """Largest gap between the letters of word m (255 = paper), relative to the height of its ink box.

    Ink threshold relative to the darkest stroke of the word (halfway between that stroke and the paper): a thin or
    pale stroke counts as ink; paleness is a separate factor (ink_level, alterations)."""
    if not J.active():
        return
    m = np.asarray(m)
    if m.size == 0:
        return
    black = float(m.min())
    if black > 245:
        return
    threshold = 255 - 0.5 * (255 - black)
    ys = np.nonzero((m < threshold).any(1))[0]
    if len(ys) < 2:
        return
    h = ys[-1] - ys[0] + 1
    b = J.inner_gaps(m, h, threshold)
    J.append_value("max_letter_gap", max(b) if b else 0.0)


def word_geometry(quads, side_):
    if len(quads) == 0:
        return {}
    qs = np.array(quads, float)
    e1, e2 = qs[:, 1] - qs[:, 0], qs[:, 3] - qs[:, 0]
    l1, l2 = np.hypot(*e1.T), np.hypot(*e2.T)
    lon = np.where((l1 >= l2)[:, None], e1, e2)
    h = np.minimum(l1, l2)
    ang = (np.degrees(np.arctan2(lon[:, 1], lon[:, 0])) + 90) % 180 - 90
    a2 = np.radians(2 * ang)
    axis = float(np.degrees(np.arctan2(np.median(np.sin(a2)), np.median(np.cos(a2)))) / 2)
    c = qs.mean(1)
    t = np.array([math.cos(math.radians(axis)), math.sin(math.radians(axis))])
    v = c @ np.array([-t[1], t[0]])
    o = np.argsort(v)
    hm = float(np.median(h))
    lines, cur = [], [o[0]]
    for a, b in zip(o[:-1], o[1:]):
        if v[b] - v[a] > 0.6 * hm:
            lines.append(cur)
            cur = []
        cur.append(b)
    lines.append(cur)
    return dict(word_height=hm / side_, axis_deg=axis, tilt_deg=abs(((axis + 45) % 90) - 45),
                columns=int(round(float(np.median([len(l) for l in lines])))))


def relative_sizes(quads):
    """Height of each word (short side of its box) / median word height of the page."""
    if len(quads) < 3:
        return []
    qs = np.array(quads, float)
    h = np.minimum(np.hypot(*(qs[:, 1] - qs[:, 0]).T), np.hypot(*(qs[:, 3] - qs[:, 0]).T))
    m = float(np.median(h))
    return [float(x / m) for x in h] if m > 0 else []


def quad_area(q):
    q = np.asarray(q, float)
    return 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1)))


def perspective(q):
    q = np.asarray(q, float)
    c = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    return float(max(max(c[0], c[2]) / max(min(c[0], c[2]), 1e-6), max(c[1], c[3]) / max(min(c[1], c[3]), 1e-6)) - 1)


def finish_page(v, frame):
    """Adds to the page log the factors derived from the ground truth v (image of size `frame`) and closes it."""
    if not J.active():
        return None
    W, H = frame
    for k in ("style", "defect", "format", "type", "support", "support_category", "ink", "n", "ambiguous",
              "occlusion", "frame_ratio", "order", "template"):
        if k in v and v[k] is not None and not isinstance(v[k], (list, dict)):
            J.record(k, v[k])
    for k in ("orientation", "crop", "relative_height", "drawn_columns", "lines", "colour", "source"):
        if k in v and isinstance(v[k], (int, float, str, bool)):
            J.record(k, v[k])
    lu = v.get("lighting")
    if isinstance(lu, dict):
        J.record("lighting_raw", bool(lu.get("raw")))
        for k in ("temperature", "exposure"):
            if k in lu:
                J.record("lighting_" + k, lu[k])
        J.record("lighting_shadow", bool(lu.get("shadow")))
        J.record("lighting_dim", bool(lu.get("dim")))
    ob = [o for o in v.get("objects") or [] if not o.get("other")]
    words = [o["quad"] for o in ob if o.get("category") == "word" and not o.get("hidden")]
    J.record("n_words_seen", len(words))
    g = word_geometry(words, min(W, H))
    for r in relative_sizes(words):
        J.append_value("relative_word_size", r)
    for k, x in g.items():
        J.record(k, x)
    nm = max(1, sum(1 for o in ob if o.get("category") == "word"))
    J.record("partial_word_share", sum(1 for o in ob if o.get("category") == "word" and o.get("partial")) / nm)
    J.record("hidden_word_share", sum(1 for o in ob if o.get("category") == "word" and o.get("hidden")) / nm)
    alt = [o["alteration"] for o in ob if o.get("alteration")]
    J.record("n_alterations", len(alt))
    for a in alt:
        J.append_value("alterations", a)
    ne = sum(1 for o in ob if o.get("category") == "number" and not o.get("printed"))
    J.record("written_numbers", bool(ne >= 0.5 * nm))
    for c in v.get("cards") or []:
        if c.get("target", True) and c.get("corners"):
            J.record("card_share", quad_area(c["corners"]) / (W * H))
            J.record("perspective", perspective(c["corners"]))
            break
    return J.close_page()
