"""Generator v6 (model key `modes`): marks, text, hand and capture seen on real dice sheets, each drawn per sheet with its own probability, so that they also occur together.

  "modes": {"p": {mode: probability}, "force": [modes always on], "off": [modes never on], "silent": [marks placed but not drawn: the twin of a sheet that has them], "scale": factor on the probabilities (at most 0.8), "kinds": {"separators": {kind: share}}, "form": share of the letter prefixes with a printed form (0.5)}

  separators  a mark after each roll (comma, dash, dot, slash) with a closing hook on some rows; slips and spaced rows
  prefix      a letter before each group of rolls, half of the time with printed form boxes and printed numbers; slips, spaced rows; never with separators
  labels      a number before each row ("10)", "1)", "1.", "10:"), when the sheet has none; slips and plain rows
  side        a word list beside the block (plain, numbered or printed), at 0.3 to 2.5 times the size of the rolls; slips and plain rows
  bars        thick strokes between two cells of a grid or a card, sometimes the line in the middle of the grid drawn thick, sometimes check marks
  lines       lines of the pen: under a row of the block, or between the block and the text beside it; slips and plain rows
  tilt        the camera turned by 12 to 30 degrees in the plane of the sheet
  irregular   uneven spacing and digit height; slips and spaced rows (with the key `uneven`: spacing of spaced rows only)
  pencil      a faint pencil, low resolution, blur
Every sheet draws one number per mode in a fixed order: raising a probability only adds sheets to those that have the mode. Truth: out["modes"] = the modes drawn; those that do not
apply to the layout are listed too, out["modes"]["applied"] holds the marks really drawn.
"""

ORDER = ("separators", "prefix", "labels", "side", "bars", "lines", "tilt", "irregular", "pencil")
SPACED = ("slip", "plain_spaced")
ROWS = SPACED + ("plain_tight",)
GRIDS = ("printed_grid", "card", "hand_grid")
KINDS = {"comma": 0.6, "dash": 0.13, "dot": 0.12, "slash": 0.15}


def pick(m, g, is_slip):
    """The model of one sheet and the modes drawn for it."""
    c = m["modes"]
    u = dict(zip(ORDER, g.random(len(ORDER))))
    p = {k: min(0.8, c.get("scale", 1.0) * v) if v < 0.8 else v for k, v in c.get("p", {}).items()}
    on = [k for k in ORDER if (u[k] < p.get(k, 0.0) or k in c.get("force", ())) and k not in c.get("off", ())]
    if m.get("uneven") and is_slip and "irregular" in on:   # v6.1: the unevenness of slips is a law of every sheet (model.py), its upper end is this mode
        on.remove("irregular")
    if "prefix" in on and "separators" in on:
        on.remove("separators" if "prefix" in c.get("force", ()) else "prefix")
    d = dict(on=on, applied=[], kinds=c.get("kinds", {}).get("separators", KINDS), form_p=c.get("form", 0.5), silent=list(c.get("silent", ())))
    v = g.random(6)   # drawn for every sheet: the same values whatever the probabilities
    m = dict(m)
    if "tilt" in on:
        d["tilt"] = float((12 + 18 * v[0]) * (1 if v[1] < 0.5 else -1))
        m["camera"] = dict(m.get("camera", {}), rot=d["tilt"])
        if m.get("scene_bg"):
            m["scene_bg"] = dict(m["scene_bg"], tilt=d["tilt"])
        if m.get("roll_h"):   # the frame of a turned sheet is up to 1.5 times wider
            m["roll_h"] = [1.5 * m["roll_h"][0], m["roll_h"][1]]
        d["applied"].append("tilt")
    if "irregular" in on:
        s, z = 0.25 + 0.25 * v[2], 0.08 + 0.1 * v[3]
        m["irregular"] = dict(pitch=s, size=0.0 if m.get("uneven") else z)
        m["hand"] = dict(m.get("hand", {}), pitch_sd=s, size_sd=z, base_sd=0.06)
    if "pencil" in on:
        lo = 0.3 + 0.15 * v[4]
        m["ink"] = m["slip_ink"] = [lo, lo + 0.1]
        m["capture"] = dict(m.get("capture", {}), p=1.0, pages=True, down=[2.0, 4.0], min_roll=14)   # still legible to a person
        d["applied"].append("pencil")
    if is_slip:
        if "prefix" in on:
            m["slip_template"] = dict(groups=[[4, 0.7], [5, 0.3]], dots=0.0)
            m["slip_two_col"], m["slip_colgap"] = 0.5, [3.2, 4.5]
        if "side" in on:
            m["slip_words"], m["slip_two_col"] = 0.0, 0.0
    elif "side" in on:
        m["context_side"] = 0.0
    if "separators" in on:
        m["commas"] = 0.0
    return m, d


def marks(d, out, g):
    """The configuration of extras.py for the sheet `out`, whose rolls are placed; None without marks."""
    on, lay, c = d["on"], out["layout"], dict(framed=True)
    slip = lay == "slip"
    left = right = 0.0
    if "irregular" in on and lay in SPACED:
        d["applied"].append("irregular")
    r = g.random(8)
    if "separators" in on and lay in SPACED:
        ks, ps = zip(*d["kinds"].items())
        d["separator"] = str(g.choice(ks, p=[x / sum(ps) for x in ps]))
        c["separators"] = dict(kind=d["separator"], row_end=0.5 if r[0] < 0.4 else 0.0)
    if "prefix" in on and lay in SPACED:
        c["prefix"] = dict(chars="HT" if r[1] < 0.7 else "ABCDEFGHJKLMNPRTUVWXYZ")
        left = 1.6
        if r[2] < d["form_p"]:
            c["form"] = dict(style=("cells", "box", "line")[int(3 * r[3])], numbers=bool(r[4] < 0.7))
            left = 3.2
    if "labels" in on and lay in ROWS and not out["labels"] and "form" not in c:
        c["labels"] = dict(format=("{last})", "{row})", "{row}.", "{last}:")[int(4 * r[3])], gap=[0.35, 1.0] if "prefix" not in c else [1.3, 1.8])
        left += 3.5
    if "side" in on and lay in ROWS:
        k = g.choice(3, p=[0.35, 0.5, 0.15])
        s = float(g.uniform(*([0.3, 0.5], [0.8, 1.2], [1.5, 2.5])[k]))
        c["side"] = dict(kind=("words", "numbered", "print_codes")[int(g.choice(3, p=[0.4, 0.4, 0.2])) if k == 0 else int(r[5] < 0.5)], scale=[s, s], gap=[0.7, 1.5], one_column=True)
        right = 2.0 + 9.0 * s
    if "lines" in on and lay in ROWS:
        c["rules"] = dict(row=0 if "side" in c and r[6] < 0.6 else int(1 + 2 * r[7]), side="side" in c)
    if "bars" in on and lay in GRIDS:
        if r[0] < 0.7:
            c["bars"] = dict(count=int(1 + 3 * r[1]), width=[0.08, 0.24], marks=bool(r[2] < 0.3))
        if r[0] > 0.5:
            c["grid5"] = dict(width=[0.08, 0.2])
    for k in d["silent"]:
        c.pop(k, None)
        if k == "prefix":
            c.pop("form", None)
    d["applied"] += [k for k in c if k not in ("framed", "form", "rules", "grid5")] + (["lines"] if "rules" in c else []) + (["bars"] if "grid5" in c and "bars" not in c else [])
    d["form"] = c.get("form", {}).get("style")
    if len(c) == 1:
        return None
    c["pad"] = [left, right] if slip else [0, 0]
    return c
