"""Scene recipes for scene_dice.py: dice styles, throw, surface, light and camera, drawn from a seeded RNG.

    python make_scenes.py OUTDIR --assets ASSETS --seed N --count K [--batch 25] [--model MODEL.json|none]
        [--res 1296x972] [--camera pi|phone|mix] [--samples 256] [--adaptive 0.02] [--absolute]

Writes OUTDIR/batches/bNNN.json (K scenes split in batches for one Blender process each) and OUTDIR/recipe.json
(arguments, model and the code version). ASSETS is the folder written by fetch_assets.py (hdri/, tex/, props/).
Scene outputs go to OUTDIR/scenes/<id>.{exr,json}. Paths in the batches are relative (asset paths to ASSETS, output
prefixes to OUTDIR), so the batches can be rendered on another machine: scene_dice.py resolves them with its own
--assets and the folder of the batch. --absolute writes absolute paths instead.

A model is a JSON dictionary of overrides of the distributions below (keys of DEFAULTS). The default model is
config/usage.json of this recipe (top-down views of generic, high-contrast dice); --model none uses DEFAULTS alone
(the wider scene mix: oblique views, translucent, wood and metal dice, trays, clutter).

Scenes depend only on the seed, the scene index, the model and the asset folder: the same arguments give the same
batches on any machine, provided the assets match the manifest of fetch_assets.py.
"""
import argparse
import json
import math
import subprocess
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE.parent / "config" / "usage.json"

DEFAULTS = dict(
    n_dice=[3, 12],
    p_kind=dict(opaque=0.50, translucent=0.16, pearl=0.08, wood=0.08, metal=0.08, casino=0.10),
    p_one_set=0.45,          # every die of the throw from one set (same style)
    p_tray=0.15, p_sheet=0.15, p_felt=0.20,
    p_drop=0.25,             # dice released from the hand just above the table (clusters, touching dice)
    p_lean=0.35,             # in a release: one die dropped onto the edge of another
    p_cock=0.0,              # one die leant against a neighbour after the throw (cocked die), angle in cock_deg
    cock_deg=[12, 40],
    uniform_rot=False,       # initial orientations uniform over rotations (quaternions) instead of uniform Euler
    p_wear=0.3,
    p_red_one=0.12,
    p_flush=0.25,            # painted flush pips (no recess)
    p_numeral=0.0,
    p_phone=0.15,
    fill=[0.35, 0.9],
    elev=[48, 90],
    p_lamp=0.4, p_window=0.35,
    p_occluder=0.7,
    felt_weave=False,        # felt and tray floors carry the weave of a photographed cloth texture
    translucent_density=[1.5, 1.5],   # volume absorption per cm of translucent dice
    p_hard=0.5,              # share of desk lamps with a small (hard-shadow) emitter
    soft_mm=[60, 250],       # emitter size of soft desk lamps
    p_fill=0.0,              # second, large and weak light (multiple soft shadows)
    set_var=0.0,             # variation between the dice of one set (colour, gloss, size, bevel, pips, wear), 0-1
    pip_jitter=0.0,          # irregular pips within a die (position, radius, depth), 0-1
    p_clutter=0.0,           # everyday objects at the frame edges
    clutter_n=[1, 4],
    p_low_elev=0.0,          # share of oblique views drawn in low_elev instead of elev (two side faces visible)
    low_elev=[30, 55],
    p_closeup=0.0,           # close-ups: 1-3 dice, large in the frame (closeup_fill, camera down to 50 mm)
    closeup_fill=[0.3, 0.7],
    max_dist_mm=None,        # camera distance cap in mm (the user holds the device close; dice far from the centre may
                             # leave the frame, flagged in_frame False); None = camera default (Pi 500, phone 600)
    pip_min_contrast=0.0,    # minimum luminance difference between pip paint and body (gray camera)
    p_print=0.0,             # share of clutter items that are printed distractors (numbered tokens, numeral cards)
    clutter_near=0.0,        # share of clutter items placed among the dice instead of at the frame edges (image
                             # position in the central 60 %, at least 1.5 die sizes from every die centre beyond the
                             # object's own radius): numbered tokens, pipless cubes, pawns, coins
    anti_repeat=False,       # textured surfaces read twice (rotated, offset) and mixed by noise: no visible tiling
    tone_mottle=[0.0, 0.0],  # low-frequency tone variation of textured surfaces (strength range)
    ae_target=None,          # [lo, hi]: auto-exposure target (linear mean, centre-weighted) drawn per scene; None = 0.20
    contrast=None,           # [lo, hi]: gain of the sRGB tone curve around a pivot drawn in [0.4, 0.6]; None = 1
    bevel_opaque=None,       # [lo, hi]: bevel fraction of rounded opaque/pearl dice (default range 0.07-0.17)
    body_albedo_max=None,    # cap on the luminance of opaque/pearl body colours (white plastic clips in 44 % of crops)
    pip_matte=False,         # matte pip paint: lower albedo for white pips, higher roughness (no glowing pips)
    table_props=0.0,         # weight of everyday tabletop objects (PROPS_TABLE) among clutter kinds (0 = none)
    # Usage scope options. None keeps the earlier draws unchanged.
    n_dice_w=None,           # [[n, weight], ...]: number of dice per scene drawn from these weights instead of n_dice
    fill_by_n=None,          # [[n_max, [lo, hi]], ...] ascending: framing fill range chosen by the number of dice
    size_w=None,             # [[size_mm, weight], ...]: die sizes instead of the default 12-19 mm mix
    opaque_colour_w=None,    # {colour name: weight}: weights of OPAQUE_COLOURS (missing names get weight 0)
    drop_spread_mm=None,     # [lo, hi]: spread of the dice released from the hand (default 12-30 mm)
    drop_speed=None,         # [lo, hi]: speed of a release in mm/s (default 80-250)
    drop_pack=False,         # releases start as a non-overlapping disc of dice sized by their number (gathered dice)
    sheet_off_mm=30.0,       # standard deviation of the paper sheet offset from the dice (mm)
    bg_contrast_min=0.0,     # minimum |body - background| in display luminance (0-1) for every die: the surface,
                             # felt or sheet is redrawn until it holds (up to 40 draws)
    focal_scale=None,        # list of focal multipliers drawn uniformly (narrower field of view, camera higher)
    phone_focal_mm=5.1,      # phone lens (5.1 mm on a 7 mm wide sensor = 26 mm equivalent)
    tex_w=None,              # {texture name: weight} for textured surfaces (others weight 1); loud fabrics rarer
    weave_exclude=None,      # cloth textures not used as felt weave (e.g. ["poly_wool_herringbone"])
    p_shake=None,            # share of phone scenes with hand shake (motion blur); None = post_dice default 0.2
    min_dist_mm=None,        # camera distance floor in mm (default 100; lower for 1-3 small dice)
    body_rough=None,         # [lo, hi]: roughness of opaque/pearl bodies (default 0.12-0.45; glossy tops seen from
                             # straight above mirror the light and lose their pips)
    mix_types=None,          # [lo, hi]: mixed throws hold k distinct die types, k drawn in [lo, min(n, hi)]; types differ
                             # in body colour, pip colour or size (2 mm steps); None = earlier draw (k in [2, min(n, 4)]
                             # 60 % of the time, else k = n, types not forced apart)
    samples=256,             # Cycles samples per pixel
    adaptive=0.02,           # Cycles adaptive sampling threshold
    highlight_drive=None,    # channel that drives the ISP blend of highlights to white: "max" (default of the shared
                             # ISP; lit red bodies turn white), "min" (all channels must saturate, as on a sensor) or
                             # "lum"; None = "max"
    placement="physics",     # "physics": dice thrown and simulated (rigid bodies); "direct": every die placed flat on
                             # the table with a uniform top value and a random yaw, no simulation (place_dice)
    place_radius=[0.75, 1.15],   # direct placement: group radius = factor x mean die size x sqrt(number of dice)
    p_touch=0.15,            # direct placement: share of dice set against an already placed die (gap 0-0.6 mm)
    place_tilt_deg=0.0,      # direct placement: maximum tilt noise (deg), 0 = dice exactly flat
    max_nn=3.2,              # direct placement, 3 dice or more: no die farther than this many sizes from its nearest
                             # neighbour (the layout is redrawn)
    bg_gap=None,             # [up, down, down_mid]: signed display-luminance gap between each die body and the surface
                             # drawn under it: the body is lighter by >= up, or darker by >= down (by >= down_mid for
                             # bodies of display luminance >= 0.3, e.g. red); the surface is redrawn, then the die
                             # types, until every die holds (replaces bg_contrast_min when set)
    clip_guard=None,         # cap of the auto-exposure so that the 90th percentile of the largest channel over the
                             # dice stays at or below this linear value (subject metering: no clipped white or red dice;
                             # specular highlights may still clip)
    pip_gap_min=None,        # minimum display-luminance gap between pips (and a coloured 1 pip) and body, after the
                             # matte pip paint: light pips are brightened, then the body deepened (dark pips: darkened,
                             # then the body lightened) until it holds; the colour of the die is kept
    felts_extra=None,        # [[r, g, b], ...]: cloth colours added to FELTS for the table cloth (e.g. white, cream
                             # or light grey tablecloths, light surfaces for dark dice); None keeps FELTS alone
    dark_rough_min=None,     # roughness floor of dark bodies (display luminance < 0.3): glossy black tops seen from
                             # straight above mirror the sky or a lamp and read grey
    dark_marble=None,        # [p, [lo, hi]]: share p of dark opaque die types (display luminance < 0.3) made marbled:
                             # soft lighter veins (vein colour = body + f x (0.75 - body), f in [lo, hi]) and a clear
                             # coat; drawn per die type, so all dice of a set match
    dark_gloss=None,         # [p, [lo, hi]]: share p of dark opaque die types given a glossy top (roughness in [lo, hi],
                             # overrides dark_rough_min): highlights and window reflections near the pips
    dark_smoky=None,         # [p, [lo, hi]]: share p of dark opaque die types (not marbled) made to look like smoky resin:
                             # body lifted towards mid grey by g in [lo, hi], broad soft lighter glow (noise bands of
                             # width 0.08-0.18), glossy coat; drawn per die type
    colour_swirl=None,       # [lo, hi]: pearl dice become swirled resin: broad lighter streaks of the body hue (colour
                             # x 1.4-2.2, then moved towards white by f in [lo, hi]), glossy coat; None keeps the fine
                             # pearl mottle
    dark_value_w=None,       # [w1, ..., w6]: weights of the top value of marbled or glossy dark dice and of translucent
                             # dice (direct placement); None = uniform
    trans_colour_w=None,     # {colour name: weight}: weights of TRANSLUCENT_COLOURS for translucent dice (missing names
                             # get weight 0); None = uniform draw
    trans_dark_pip=0.0,      # share of translucent dice (other than clear and yellow) with black pips instead of white
    trans_scatter=None,      # [lo, hi]: translucent dice: volume scatter density (per cm) added to the absorption (milky
                             # resin that glows softly); None = clear resin
    trans_shadow_pass=False, # translucent and casino dice let shadow rays through (tinted): refractive caustics are off,
                             # so without it the table under the die is unlit and the die reads as black glass
    trans_tint=None,         # [lo, hi]: translucent dice: the tint is moved towards white by t in [lo, hi] (lighter smoky
                             # resin: the table shows through); None keeps the colour of TRANSLUCENT_COLOURS
    edge_frame=None,         # [p, [lo, hi], off]: share p of scenes (direct placement) framed tight: fill in [lo, hi]
                             # and the aim moved by off x the group radius towards a random direction, so that dice
                             # reach the image edges and corners (side faces visible under a wide lens)
)

OPAQUE_COLOURS = [
    ("white", [0.85, 0.85, 0.83], 0.22), ("ivory", [0.82, 0.76, 0.6], 0.06), ("black", [0.025, 0.025, 0.025], 0.1),
    ("red", [0.6, 0.04, 0.04], 0.12), ("blue", [0.04, 0.1, 0.5], 0.08), ("green", [0.05, 0.35, 0.08], 0.08),
    ("yellow", [0.8, 0.6, 0.03], 0.06), ("orange", [0.8, 0.25, 0.02], 0.05), ("purple", [0.2, 0.05, 0.35], 0.05),
    ("pink", [0.8, 0.3, 0.45], 0.04), ("grey", [0.3, 0.3, 0.3], 0.04), ("teal", [0.03, 0.35, 0.35], 0.04),
    ("brown", [0.25, 0.12, 0.05], 0.03),
]
TRANSLUCENT_COLOURS = [
    ("red", [0.85, 0.08, 0.08]), ("blue", [0.1, 0.25, 0.9]), ("green", [0.1, 0.7, 0.2]), ("clear", [0.92, 0.92, 0.92]),
    ("yellow", [0.95, 0.8, 0.1]), ("purple", [0.5, 0.15, 0.8]), ("orange", [0.95, 0.4, 0.05]),
    ("smoke", [0.35, 0.35, 0.38]),
]
METALS = [("silver", [0.9, 0.9, 0.88]), ("gold", [0.95, 0.75, 0.35]), ("gunmetal", [0.35, 0.36, 0.38]),
          ("copper", [0.95, 0.6, 0.45]), ("black", [0.08, 0.08, 0.09])]
FELTS = [[0.05, 0.25, 0.08], [0.35, 0.03, 0.04], [0.04, 0.08, 0.3], [0.03, 0.03, 0.03], [0.25, 0.25, 0.25],
         [0.2, 0.05, 0.25], [0.5, 0.35, 0.2]]


def pick_w(r, items, weights):
    w = np.asarray(weights, float)
    return items[int(r.choice(len(items), p=w / w.sum()))]


def contrast_pip(r, body):
    lum = 0.2126 * body[0] + 0.7152 * body[1] + 0.0722 * body[2]
    if lum > 0.35:
        return pick_w(r, [[0.02, 0.02, 0.02], [0.5, 0.03, 0.03], [0.03, 0.06, 0.35]], [0.8, 0.12, 0.08])
    return pick_w(r, [[0.88, 0.88, 0.86], [0.85, 0.65, 0.2], [0.9, 0.85, 0.4]], [0.85, 0.1, 0.05])


def die_style(r, m, assets):
    kind = pick_w(r, list(m["p_kind"]), list(m["p_kind"].values()))
    if m["size_w"]:
        size = float(pick_w(r, [x[0] for x in m["size_w"]], [x[1] for x in m["size_w"]]) + r.normal(0, 0.3))
    else:
        size = float(pick_w(r, [12, 14, 15, 16, 16, 18, 19], [0.12, 0.12, 0.1, 0.36, 0.0, 0.15, 0.15]) + r.normal(0, 0.3))
    st = dict(size_mm=round(size, 2), chirality=int(r.choice([1, -1])), diag=bool(r.random() < 0.5),
              six_rows=bool(r.random() < 0.5), kind_tag=kind)
    rounded = kind != "casino" and r.random() < 0.9
    u = r.random()   # one draw either way, so that a bevel option keeps the rest of the stream unchanged
    lo, hi = (0.07, 0.17) if rounded else (0.004, 0.02)
    if rounded and m["bevel_opaque"] and kind in ("opaque", "pearl"):
        lo, hi = m["bevel_opaque"]
    st["bevel_frac"] = float(lo + u * (hi - lo))
    st["bevel_seg"] = 6 if rounded else 1
    flush = kind == "casino" or r.random() < m["p_flush"]
    st["pip"] = dict(radius_frac=float(r.uniform(0.14, 0.2)), depth_mm=float(0.03 if flush else r.uniform(0.4, 1.0)),
                     rough=float(r.uniform(0.25, 0.6)))
    st["pip_spread"] = float(r.uniform(0.48, 0.58))
    if kind in ("opaque", "pearl"):
        cw = m["opaque_colour_w"]
        name, col, _ = pick_w(r, OPAQUE_COLOURS, [c[2] if not cw else cw.get(c[0], 0.0) for c in OPAQUE_COLOURS])
        col = [float(np.clip(c * r.uniform(0.85, 1.15), 0, 1)) for c in col]
        st["body"] = dict(kind=kind, color=col, rough=float(r.uniform(*(m["body_rough"] or [0.12, 0.45]))), sss=float(r.uniform(0.0, 0.2)),
                          swirl_scale=float(r.uniform(0.8, 3.0)))
        st["pip"]["color"] = contrast_pip(r, col)
    elif kind in ("translucent", "casino"):
        if m["trans_colour_w"] and kind == "translucent":
            tw = m["trans_colour_w"]
            name, col = pick_w(r, TRANSLUCENT_COLOURS, [tw.get(c[0], 0.0) for c in TRANSLUCENT_COLOURS])
        else:
            name, col = TRANSLUCENT_COLOURS[int(r.integers(len(TRANSLUCENT_COLOURS)))]
        if kind == "casino":
            name, col = pick_w(r, TRANSLUCENT_COLOURS[:4], [0.6, 0.15, 0.15, 0.1])
        if m["trans_tint"] and kind == "translucent":
            t = float(r.uniform(*m["trans_tint"]))
            col = [c + t * (1.0 - c) for c in col]
        st["body"] = dict(kind="translucent", color=col, rough=float(r.uniform(0.01, 0.12)),
                          density=float(r.uniform(*m["translucent_density"])))
        if m["trans_scatter"] and kind == "translucent":
            st["body"]["scatter"] = float(r.uniform(*m["trans_scatter"]))
        if m["trans_shadow_pass"]:
            st["body"]["shadow_pass"] = True
        st["pip"]["color"] = [0.9, 0.9, 0.88] if name not in ("clear", "yellow") or r.random() < 0.3 else [0.03] * 3
        if m["trans_dark_pip"] > 0 and kind == "translucent" and name not in ("clear", "yellow") \
                and r.random() < m["trans_dark_pip"]:
            st["pip"]["color"] = [0.03] * 3
        if kind == "casino":
            st["pip"]["radius_frac"] = float(r.uniform(0.15, 0.19))
    elif kind == "wood":
        texs = [t for t in ("fine_grained_wood", "plywood", "kitchen_wood", "oak_wood_planks", "wood_table_001")
                if (assets / "tex" / t / "diff.jpg").exists()]
        t = texs[int(r.integers(len(texs)))]
        st["body"] = dict(kind="wood", color=[0.5, 0.35, 0.2], tex=str(assets / "tex" / t / "diff.jpg"),
                          tex_scale=float(r.uniform(0.15, 0.6)), tex_rot=[float(r.uniform(0, 360)) for _ in range(3)],
                          value=float(r.uniform(0.6, 1.2)), rough=float(r.uniform(0.4, 0.7)))
        st["pip"]["color"] = [0.02, 0.015, 0.01]
        st["pip"]["depth_mm"] = float(r.uniform(0.5, 1.0))
    else:
        name, col = METALS[int(r.integers(len(METALS)))]
        st["body"] = dict(kind="metal", color=col, rough=float(r.uniform(0.15, 0.45)))
        st["pip"]["color"] = contrast_pip(r, [0.5, 0.5, 0.5] if name != "black" else [0.05] * 3)
        st["pip"]["depth_mm"] = float(r.uniform(0.4, 0.9))
    if r.random() < m["p_red_one"] and kind != "wood":
        st["one_color"] = [0.6, 0.02, 0.02]
        st["one_scale"] = float(r.uniform(1.3, 1.9))
    if r.random() < m["p_wear"]:
        st["wear"] = float(r.uniform(0.2, 1.0))
        st["pip"]["paint_loss"] = float(r.uniform(0.0, 0.45))
    st["colour_tag"] = name if kind != "wood" else "wood"
    if m["pip_min_contrast"] > 0:
        lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
        lb = lum(st["body"]["color"]) if kind not in ("translucent", "casino") else lum(st["body"]["color"]) * 0.6
        if abs(lum(st["pip"]["color"]) - lb) < m["pip_min_contrast"]:
            st["pip"]["color"] = [0.02, 0.02, 0.02] if lb > 0.3 else [0.88, 0.88, 0.86]
        if st.get("one_color") and abs(lum(st["one_color"]) - lb) < m["pip_min_contrast"]:
            st["one_color"] = st["pip"]["color"]
    return st


def contrast_fix(s, gmin):
    """pip_gap_min: brings the display-luminance gap between pips and body to gmin without changing the colour of
    the die: light pips are brightened (up to albedo luminance 0.8), then the body is deepened (down to 0.3 of its
    albedo); dark pips are darkened (down to 0.02), then the body lightened (up to albedo luminance 0.65). A coloured
    1 pip that stays below the gap takes the pip colour."""
    def y(c):
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    if s["body"]["kind"] not in ("opaque", "pearl"):
        return
    body, pc = list(s["body"]["color"]), list(s["pip"]["color"])
    light = disp_lum(pc) > disp_lum(body)
    k = 1.0
    for _ in range(40):
        if abs(disp_lum(pc) - disp_lum(body)) >= gmin:
            break
        if light:
            if y(pc) < 0.8:
                pc = [min(1.0, c * 1.06) for c in pc]
            elif k > 0.3:
                k *= 0.94
                body = [c * 0.94 for c in body]
            else:
                break
        else:
            if y(pc) > 0.02:
                pc = [max(0.0, c * 0.85) for c in pc]
            elif y(body) < 0.65:
                body = [min(1.0, c * 1.06) for c in body]
            else:
                break
    s["body"]["color"], s["pip"]["color"] = [float(c) for c in body], [float(c) for c in pc]
    if s.get("one_color") and abs(disp_lum(s["one_color"]) - disp_lum(body)) < gmin:
        s["one_color"] = s["pip"]["color"]


def vary_style(r, st, m):
    """Copy of a die style with the small differences between dice of one set (moulding, dye batch, wear of each
    die) and irregular pips."""
    v = m["set_var"]
    s = json.loads(json.dumps(st))
    if v > 0:
        s["size_mm"] = round(s["size_mm"] * (1 + float(np.clip(r.normal(0, 0.012 * v), -0.03, 0.03))), 2)
        s["bevel_frac"] = float(s["bevel_frac"] * (1 + np.clip(r.normal(0, 0.12 * v), -0.3, 0.3)))
        b = s["body"]
        g = r.normal(0, 0.05 * v)
        b["color"] = [float(np.clip(c * (1 + g + r.normal(0, 0.02 * v)), 0, 1)) for c in b["color"]]
        b["rough"] = float(np.clip(b.get("rough", 0.3) + r.normal(0, 0.06 * v), 0.01, 0.9))
        s["pip"]["radius_frac"] = float(s["pip"]["radius_frac"] * (1 + np.clip(r.normal(0, 0.05 * v), -0.12, 0.12)))
        s["pip_spread"] = float(s.get("pip_spread", 0.52) * (1 + np.clip(r.normal(0, 0.02 * v), -0.05, 0.05)))
        if s.get("wear") is not None or r.random() < 0.25 * v:
            s["wear"] = float(np.clip(s.get("wear", 0.2) * r.uniform(0.3, 1.6), 0.05, 1.0))
            s["pip"]["paint_loss"] = float(np.clip(s["pip"].get("paint_loss", 0.1) * r.uniform(0.3, 1.8), 0, 0.5))
    cap = m["body_albedo_max"]
    if cap and s["body"]["kind"] in ("opaque", "pearl"):
        col = s["body"]["color"]
        lum = 0.2126 * col[0] + 0.7152 * col[1] + 0.0722 * col[2]
        if lum > cap:
            s["body"]["color"] = [c * cap / lum for c in col]
    if m["pip_matte"]:
        # Real pip paint is matte and a little darker than the moulded body; white pips at albedo 0.88 with a low
        # roughness read as lit from inside.
        # Drawn from the base style (same for every die of a set), not from r.
        rs = np.random.default_rng(zlib.crc32(json.dumps(st, sort_keys=True).encode()))
        pc = s["pip"]
        lum = 0.2126 * pc["color"][0] + 0.7152 * pc["color"][1] + 0.0722 * pc["color"][2]
        k = float(rs.uniform(0.62, 0.85))
        if lum > 0.4:
            pc["color"] = [c * k for c in pc["color"]]
        pc["rough"] = float(np.clip(pc.get("rough", 0.4) + rs.uniform(0.25, 0.45), 0.55, 0.92))
    if m["pip_gap_min"]:
        contrast_fix(s, m["pip_gap_min"])
    if m["dark_rough_min"] and s["body"]["kind"] in ("opaque", "pearl") and disp_lum(s["body"]["color"]) < 0.3:
        s["body"]["rough"] = float(max(s["body"]["rough"], m["dark_rough_min"]))
    if (m["dark_marble"] or m["dark_gloss"]) and s["body"]["kind"] == "opaque" and disp_lum(s["body"]["color"]) < 0.3:
        # Drawn from the base style (same for every die of a set), not from r.
        rd = np.random.default_rng(zlib.crc32(json.dumps(st, sort_keys=True).encode()) ^ 0x5EED)
        u_m, u_g = rd.random(), rd.random()
        if m["dark_marble"] and u_m < m["dark_marble"][0]:
            b = s["body"]
            f = float(rd.uniform(*m["dark_marble"][1]))
            b["kind"] = "pearl"
            b["color2"] = [float(c + f * (0.75 - c)) for c in b["color"]]
            b["vein"] = dict(scale=float(rd.uniform(0.8, 2.5)), width=float(rd.uniform(0.04, 0.1)),
                             distortion=float(rd.uniform(0.3, 1.2)), coat=float(rd.uniform(0.1, 0.6)))
        if m["dark_gloss"] and u_g < m["dark_gloss"][0]:
            s["body"]["rough"] = float(rd.uniform(*m["dark_gloss"][1]))
    if m["dark_smoky"] and s["body"]["kind"] == "opaque" and disp_lum(s["body"]["color"]) < 0.3:
        rs2 = np.random.default_rng(zlib.crc32(json.dumps(st, sort_keys=True).encode()) ^ 0x5340)
        if rs2.random() < m["dark_smoky"][0]:
            b = s["body"]
            g = float(rs2.uniform(*m["dark_smoky"][1]))
            b["kind"] = "pearl"
            b["color"] = [float(c + g * (0.5 - c)) for c in b["color"]]
            b["color2"] = [float(c + rs2.uniform(0.12, 0.25) * (0.85 - c)) for c in b["color"]]
            b["vein"] = dict(scale=float(rs2.uniform(0.5, 1.2)), width=float(rs2.uniform(0.08, 0.18)),
                             distortion=float(rs2.uniform(0.2, 0.6)), coat=float(rs2.uniform(0.4, 0.8)))
            b["smoky"] = True
    if m["colour_swirl"] and s["body"]["kind"] == "pearl" and not s["body"].get("vein"):
        # Swirled resin dice: deep body colour with broad lighter streaks of the same hue (drawn per die type).
        rs3 = np.random.default_rng(zlib.crc32(json.dumps(st, sort_keys=True).encode()) ^ 0x5A1E)
        b = s["body"]
        f = float(rs3.uniform(*m["colour_swirl"]))
        k = float(rs3.uniform(1.4, 2.2))
        b["color2"] = [float(min(1.0, c * k) + f * (0.9 - min(1.0, c * k))) for c in b["color"]]
        b["vein"] = dict(scale=float(rs3.uniform(0.6, 1.8)), width=float(rs3.uniform(0.08, 0.2)),
                         distortion=float(rs3.uniform(0.4, 1.5)), coat=float(rs3.uniform(0.3, 0.8)))
        b["swirl"] = True
    if m["pip_jitter"] > 0:
        s["pip"]["jitter"] = float(m["pip_jitter"] * r.uniform(0.3, 1.0))
    s["pip"]["seed"] = int(r.integers(1 << 30))
    return s


PROP_NAMES = ["cross_pein_hammer", "measuring_tape_01", "pliers", "screwdriver", "wooden_hammer_01"]
CLUTTER_KINDS = ["prop", "card", "paper", "pen", "coin", "cable", "box"]
CLUTTER_W = [0.12, 0.2, 0.18, 0.15, 0.12, 0.13, 0.1]
# Everyday tabletop objects (Poly Haven, CC0; polyhaven_fetch.py): longest horizontal extent in mm (model scales are
# not reliable), upright = keep the modelled orientation, pick = the model is a set, keep one object of it.
PROPS_TABLE = {
    "binder_notebook": dict(long_mm=[140, 240], upright=True, pick=True),
    "book_encyclopedia_set_01": dict(long_mm=[190, 270], upright=False, pick=True),
    "carved_wooden_plate": dict(long_mm=[180, 270], upright=True),
    "chess_set": dict(long_mm=[280, 450], upright=True, w=0.3),
    "cigarette_pack": dict(long_mm=[85, 92], upright=False),
    "classic_laptop": dict(long_mm=[290, 340], upright=True),
    "clipboard": dict(long_mm=[300, 340], upright=True),
    "croissant": dict(long_mm=[100, 140], upright=True),
    "digital_wrist_watch": dict(long_mm=[190, 230], upright=False),
    "flathead_screwdriver": dict(long_mm=[150, 250], upright=False),
    "gamepad": dict(long_mm=[380, 500], upright=True),
    "jug_01": dict(long_mm=[120, 180], upright=True),
    "lemon": dict(long_mm=[65, 90], upright=False),
    "magnifying_glass_01": dict(long_mm=[160, 260], upright=False),
    "office_notepads": dict(long_mm=[75, 150], upright=True, pick=True),
    "pocket_watch": dict(long_mm=[45, 60], upright=False),
    "postcard_set_01": dict(long_mm=[140, 150], upright=False, pick=True),
    "round_spectacles": dict(long_mm=[125, 145], upright=True),
    "rubber_duck_toy": dict(long_mm=[70, 110], upright=True),
    "stationery_supplies": dict(long_mm=[200, 300], upright=True),
    "sungka_board": dict(long_mm=[450, 600], upright=True, w=0.5),
    "tea_set_01": dict(long_mm=[90, 200], upright=True, pick=True),
    "vintage_lighter": dict(long_mm=[50, 62], upright=True),
    "vintage_stapler": dict(long_mm=[150, 210], upright=True),
    "wooden_bowl_01": dict(long_mm=[140, 250], upright=True),
    "wooden_cutting_board": dict(long_mm=[280, 450], upright=True),
}


def clutter_items(r, m, assets):
    """Objects of everyday life lying near the dice: tools, playing cards, a score sheet, pens, coins, a cable, a
    box or book edge. Positions are image coordinates near a border (u, v in 0-1), resolved on the table by
    scene_dice.add_clutter after the camera is placed."""
    out = []
    kinds, kw = CLUTTER_KINDS, CLUTTER_W
    table = [p for p in PROPS_TABLE if (assets / "props" / p / f"{p}.gltf").exists()]
    if m["table_props"] > 0 and table:
        # Real objects replace part of the bare paper sheets and plain boxes (these looked synthetic).
        kw = [w * (0.4 if k in ("paper", "box") else 1.0) for k, w in zip(kinds, kw)]
        kinds, kw = kinds + ["object"], kw + [m["table_props"]]
    for _ in range(int(r.integers(m["clutter_n"][0], m["clutter_n"][1] + 1))):
        k = pick_w(r, kinds, kw)
        if m["p_print"] > 0 and r.random() < m["p_print"]:
            k = "token" if r.random() < 0.55 else "numcard"
        near = m["clutter_near"] > 0 and r.random() < m["clutter_near"]
        if near:
            k = pick_w(r, ["token", "cube", "pawn", "coin"], [0.35, 0.3, 0.25, 0.1])
            uv = [float(r.uniform(0.2, 0.8)), float(r.uniform(0.2, 0.8))]
        else:
            side = int(r.integers(4))
            t, e = float(r.uniform(0.05, 0.95)), float(r.uniform(-0.12, 0.1))
            uv = [[e, t], [1 - e, t], [t, e], [t, 1 - e]][side]
        it = dict(kind=k, uv=uv, rot_deg=float(r.uniform(0, 360)))
        if near:
            it["near_gap"] = 1.5
        if k == "cube":
            it.update(size_mm=float(r.uniform(8, 20)), bevel=float(r.uniform(0.03, 0.15)), rough=float(r.uniform(0.3, 0.7)),
                      color=pick_w(r, [[0.55, 0.35, 0.18], [0.85, 0.85, 0.83], [0.03, 0.03, 0.03], [0.6, 0.05, 0.05],
                                       [0.05, 0.1, 0.5], [0.05, 0.35, 0.08], [0.8, 0.6, 0.05]],
                                   [0.25, 0.2, 0.15, 0.1, 0.1, 0.1, 0.1]), overlap=1.0)
        elif k == "pawn":
            it.update(radius_mm=float(r.uniform(5, 9)), height_mm=float(r.uniform(14, 26)), overlap=1.0,
                      color=pick_w(r, [[0.6, 0.05, 0.05], [0.05, 0.1, 0.5], [0.05, 0.35, 0.08], [0.8, 0.6, 0.05],
                                       [0.85, 0.85, 0.83], [0.03, 0.03, 0.03], [0.55, 0.35, 0.18]],
                                   [0.18, 0.18, 0.16, 0.16, 0.12, 0.1, 0.1]))
        elif k == "prop":
            names = [p for p in PROP_NAMES if (assets / "props" / p / f"{p}.gltf").exists()]
            nm = names[int(r.integers(len(names)))]
            # Elongated tools: their bounding circle overstates the footprint.
            it.update(path=str(assets / "props" / nm / f"{nm}.gltf"), name=nm, overlap=0.45)
        elif k == "object":
            nm = pick_w(r, table, [PROPS_TABLE[t].get("w", 1.0) for t in table])
            spec = PROPS_TABLE[nm]
            it.update(kind="prop", path=str(assets / "props" / nm / f"{nm}.gltf"), name=nm, upright=spec["upright"],
                      long_mm=float(r.uniform(*spec["long_mm"])), overlap=0.6,
                      pick=int(r.integers(1 << 20)) if spec.get("pick") else None)
        elif k == "card":
            back = bool(r.random() < 0.5)
            it.update(size_mm=[63, 88, 0.3], bevel_mm=0.15, back=back, pattern=float(r.uniform(30, 90)),
                      color=pick_w(r, [[0.5, 0.03, 0.03], [0.03, 0.08, 0.4], [0.05, 0.05, 0.05]], [0.45, 0.45, 0.1])
                      if back else [0.9, 0.9, 0.88], coat=0.3)
        elif k == "paper":
            sz = [210, 297] if r.random() < 0.5 else [float(r.uniform(70, 150)), float(r.uniform(90, 210))]
            it.update(size_mm=[*sz, 0.1], color=[float(x) for x in np.clip(np.array([0.86, 0.85, 0.8]) *
                                                                         r.uniform(0.85, 1.05), 0, 1)])
        elif k == "pen":
            it.update(radius_mm=float(r.uniform(3.5, 5.5)), length_mm=float(r.uniform(120, 150)),
                      hex=bool(r.random() < 0.4),
                      color=pick_w(r, [[0.02, 0.02, 0.02], [0.05, 0.1, 0.5], [0.6, 0.05, 0.05], [0.8, 0.6, 0.05],
                                       [0.85, 0.85, 0.85]], [0.3, 0.25, 0.15, 0.15, 0.15]))
        elif k == "coin":
            it.update(radius_mm=float(r.uniform(8, 13)), length_mm=float(r.uniform(1.5, 2.3)),
                      color=pick_w(r, [[0.9, 0.75, 0.4], [0.85, 0.85, 0.85], [0.9, 0.55, 0.4]], [0.4, 0.4, 0.2]),
                      rough=float(r.uniform(0.2, 0.5)))
        elif k == "cable":
            pts, p, a = [], np.zeros(2), r.uniform(0, 2 * math.pi)
            for _ in range(int(r.integers(4, 8))):
                pts.append([float(p[0]), float(p[1])])
                a += r.normal(0, 0.7)
                p = p + 45 * np.array([math.cos(a), math.sin(a)])
            it.update(points_mm=pts, radius_mm=float(r.uniform(1.5, 3.0)),
                      color=pick_w(r, [[0.02, 0.02, 0.02], [0.85, 0.85, 0.83], [0.3, 0.3, 0.3]], [0.5, 0.4, 0.1]),
                      overlap=0.3)
        elif k == "token":
            # Board-game token: a light disc with a printed number and dots (Catan-like), or a coloured counter.
            it.update(radius_mm=float(r.uniform(12, 22)), length_mm=float(r.uniform(1.5, 4)),
                      color=pick_w(r, [[0.85, 0.78, 0.6], [0.88, 0.88, 0.85], [0.6, 0.1, 0.1], [0.1, 0.2, 0.6]],
                                   [0.5, 0.2, 0.15, 0.15]), text=str(int(r.choice([2, 3, 4, 5, 6, 8, 9, 10, 11, 12]))),
                      ink=pick_w(r, [[0.02, 0.02, 0.02], [0.6, 0.03, 0.03]], [0.7, 0.3]), dots=int(r.integers(0, 6)),
                      overlap=0.9)
        elif k == "numcard":
            # Playing card face: corner numerals and printed suit marks (dots).
            it.update(size_mm=[63, 88, 0.3], bevel_mm=0.15, back=False, color=[0.9, 0.9, 0.88],
                      text=str(pick_w(r, ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"], [1] * 13)),
                      ink=pick_w(r, [[0.02, 0.02, 0.02], [0.6, 0.03, 0.03]], [0.5, 0.5]), dots=int(r.integers(2, 11)))
        else:
            it.update(size_mm=[float(r.uniform(100, 240)), float(r.uniform(140, 300)), float(r.uniform(15, 40))],
                      bevel_mm=1.0, color=[float(x) for x in r.uniform(0.05, 0.8, 3)], rough=float(r.uniform(0.3, 0.8)))
        out.append(it)
    return out


SMALL_TILES = {"denim_fabric": "denim_fabric_04"}

CLOTHS = ["cotton_jersey", "rough_linen", "terry_cloth", "wool_boucle", "waffle_pique_cotton", "poly_wool_herringbone"]


def weave_cloth(r, assets, exclude=None):
    names = [c for c in CLOTHS if (assets / "tex" / c / "diff.jpg").exists() and c not in (exclude or [])]
    c = names[int(r.integers(len(names)))]
    tdir = assets / "tex" / c
    size = float((tdir / "size_mm.txt").read_text()) if (tdir / "size_mm.txt").exists() else 1000.0
    return dict(tex_dir=str(tdir), scale_mm=size * float(r.uniform(0.3, 0.8)), rot_deg=float(r.uniform(0, 180)),
                weave=float(r.uniform(0.6, 0.95)), weave_gain=2.0, sheen=float(r.uniform(0.2, 0.6)),
                normal_strength=float(r.uniform(0.5, 1.2)))


def disp_lum(c):
    """Display (sRGB) luminance of a linear RGB albedo."""
    y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    return 1.055 * y ** (1 / 2.4) - 0.055 if y > 0.0031308 else 12.92 * y


_TEX_LUM = {}


def tex_lum(tdir):
    """Mean display luminance of a surface texture (diff.jpg is stored in sRGB)."""
    if tdir not in _TEX_LUM:
        from PIL import Image
        im = Image.open(Path(tdir) / "diff.jpg").convert("L")
        im.thumbnail((256, 256))
        _TEX_LUM[tdir] = float(np.asarray(im).mean()) / 255
    return _TEX_LUM[tdir]


def fill_range(m, n):
    if m["fill_by_n"]:
        for n_max, rng in m["fill_by_n"]:
            if n <= n_max:
                return rng
        return m["fill_by_n"][-1][1]
    return m["fill"]


def throw(r, n, sizes, m, tray):
    """Initial state of the dice: a throw from the hand (moving cluster), or a release just above the table."""
    drop = r.random() < m["p_drop"]
    ang = r.uniform(0, 2 * math.pi)
    u = np.array([math.cos(ang), math.sin(ang)])
    if tray:
        start = -u * min(tray["inner_mm"]) * 0.3
    else:
        start = -u * r.uniform(40, 120) if not drop else np.zeros(2)
    speed = r.uniform(*(m["drop_speed"] or [80, 250])) if drop else r.uniform(250, 750)
    height = r.uniform(15, 40) if drop else r.uniform(30, 90)
    out = []
    spread = r.uniform(*(m["drop_spread_mm"] or [12, 30])) if drop or not m["drop_spread_mm"] else r.uniform(12, 30)
    placed = []
    pack = drop and m["drop_pack"]
    if pack:
        # Release of a gathered handful: dice side by side in a disc whose radius grows with their number, no two
        # overlapping (overlapping starts push the dice apart and scatter them over the table).
        radius = 0.75 * max(sizes) * math.sqrt(n) + spread
    for i in range(n):
        for _ in range(200 if pack else 50):
            if pack:
                a_, r_ = r.uniform(0, 2 * math.pi), radius * math.sqrt(r.random())
                p = start + r_ * np.array([math.cos(a_), math.sin(a_)])
                z = height + r.uniform(0, 4)
                if all(np.hypot(*(p - q[:2])) > (sizes[i] + s) * 0.75 for q, s in placed):
                    break
                continue
            p = start + r.normal(0, spread, 2)
            z = height + r.uniform(0, 25)
            if all(np.hypot(*(p - q[:2])) > (sizes[i] + s) * 0.9 or abs(z - q[2]) > (sizes[i] + s) for q, s in placed):
                break
        placed.append((np.array([p[0], p[1], z]), sizes[i]))
        v = u * speed * r.uniform(0.7, 1.3) + r.normal(0, 60, 2)
        axis = r.normal(0, 1, 3)
        axis /= np.linalg.norm(axis)
        out.append(dict(pos_mm=[float(p[0]), float(p[1]), float(z)], rot_deg=[float(x) for x in r.uniform(0, 360, 3)],
                        vel_mm_s=[float(v[0]), float(v[1]), float(r.uniform(-150, 50))],
                        angvel_deg_s=[float(x) for x in axis * r.uniform(200, 1500 if not drop else 500)]))
    if drop and n >= 2 and r.random() < m["p_lean"]:
        # Cocked die: release die 1 over an edge of die 0, slowly, so that it rests against it or slides off.
        a0 = r.uniform(0, 2 * math.pi)
        off = (sizes[0] + sizes[1]) * r.uniform(0.35, 0.55)
        p0 = np.array(out[0]["pos_mm"])
        out[1]["pos_mm"] = [float(p0[0] + off * math.cos(a0)), float(p0[1] + off * math.sin(a0)),
                            float(p0[2] + sizes[0] * 0.9)]
        out[1]["vel_mm_s"] = list(out[0]["vel_mm_s"])
        out[1]["angvel_deg_s"] = [float(x) for x in r.normal(0, 60, 3)]
        out[0]["angvel_deg_s"] = [float(x) for x in r.normal(0, 60, 3)]
    return out, drop


def squares_overlap(a, b, margin=0.0):
    """Separating-axis test of two squares a, b = (x, y, side, yaw_rad) on the table, grown by margin/2 each."""
    corners = []
    for x, y, s, t in (a, b):
        h = s / 2 + margin / 2
        c, n = math.cos(t), math.sin(t)
        corners.append(np.array([[x + c * u - n * v, y + n * u + c * v] for u, v in ((-h, -h), (h, -h), (h, h), (-h, h))]))
    for t in (a[3], b[3]):
        for ax in (np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])):
            pa, pb = corners[0] @ ax, corners[1] @ ax
            if pa.max() <= pb.min() or pb.max() <= pa.min():
                return False
    return True


def place_dice(r, sizes, m):
    """Direct placement of flat dice: uniform top value, random yaw, positions drawn in a disc
    whose radius grows with the number of dice, no two dice overlapping (2D rejection sampling); a share p_touch of
    the dice is set against an already placed die (contact gap 0-0.6 mm), as in a gathered throw. With 3 dice or more,
    the layout is redrawn while a die rests farther than max_nn sizes from its nearest neighbour."""
    n = len(sizes)
    mean = float(np.mean(sizes))
    for _layout in range(50):
        radius = float(r.uniform(*m["place_radius"])) * mean * math.sqrt(n)
        sq = []
        for i in range(n):
            yaw = float(r.uniform(0, 2 * math.pi))
            ok = False
            if sq and r.random() < m["p_touch"]:
                j = int(r.integers(len(sq)))
                for _try in range(20):
                    th = r.uniform(0, 2 * math.pi)
                    u = np.array([math.cos(th), math.sin(th)])
                    gap = float(r.uniform(0.0, 0.6))
                    lo, hi = 0.0, (sizes[i] + sq[j][2]) * 0.75 + gap
                    for _b in range(18):   # smallest distance along u with no overlap (contact)
                        mid = (lo + hi) / 2
                        p = np.array(sq[j][:2]) + u * mid
                        if squares_overlap((p[0], p[1], sizes[i], yaw), sq[j], gap):
                            lo = mid
                        else:
                            hi = mid
                    p = np.array(sq[j][:2]) + u * hi
                    cand = (float(p[0]), float(p[1]), sizes[i], yaw)
                    if all(not squares_overlap(cand, q, 0.3) for k, q in enumerate(sq) if k != j):
                        ok = True
                        break
            if not ok:
                for _try in range(300):
                    a_, r_ = r.uniform(0, 2 * math.pi), radius * math.sqrt(r.random())
                    cand = (r_ * math.cos(a_), r_ * math.sin(a_), sizes[i], yaw)
                    if all(not squares_overlap(cand, q, 0.3) for q in sq):
                        ok = True
                        break
                    if _try % 60 == 59:
                        radius *= 1.1   # crowded disc: widen it a little
            sq.append(cand)
        pos = np.array([q[:2] for q in sq])
        if n < 3:
            break
        dd = np.hypot(*(pos[:, None] - pos[None]).transpose(2, 0, 1))
        np.fill_diagonal(dd, np.inf)
        if (dd.min(1) / np.asarray(sizes)).max() <= m["max_nn"]:
            break
    pos -= pos.mean(0)
    out = []
    for (x, y, s, yaw), p in zip(sq, pos):
        out.append(dict(pos_mm=[float(p[0]), float(p[1])], yaw_deg=float(math.degrees(yaw)),
                        top_value=int(r.integers(1, 7)),
                        tilt_deg=float(r.uniform(0, m["place_tilt_deg"])) if m["place_tilt_deg"] > 0 else 0.0,
                        tilt_dir_deg=float(r.uniform(0, 360))))
    return out


def bg_ok(m, body_l, bg):
    """bg_gap rule: every body lighter than the surface by >= up, or darker by >= down (down_mid for mid bodies)."""
    up, down, down_mid = m["bg_gap"]
    return all(b - bg >= up or bg - b >= (down_mid if b >= 0.3 else down) for b in body_l)


def body_disp(st, m):
    """Display luminance of a die body after the albedo cap of vary_style (body_albedo_max) and the pip_gap_min
    adjustment."""
    s = json.loads(json.dumps(st))
    col = s["body"]["color"]
    cap = m["body_albedo_max"]
    y = 0.2126 * col[0] + 0.7152 * col[1] + 0.0722 * col[2]
    if cap and s["body"]["kind"] in ("opaque", "pearl") and y > cap:
        s["body"]["color"] = [c * cap / y for c in col]
    if m["pip_gap_min"]:
        contrast_fix(s, m["pip_gap_min"])
    return disp_lum(s["body"]["color"])


BG_RANGE = np.arange(0.15, 0.951, 0.01)   # display luminance of the surfaces the generator can draw (black felt to paper)


def bg_feasible(m, body_l):
    """True when some surface luminance satisfies bg_gap for every body of body_l."""
    return any(bg_ok(m, body_l, float(bg)) for bg in BG_RANGE)


def scene(r, idx, m, assets, res, camera_mode, out_dir, rm=None, rc=None):
    """r draws the scene; rm draws only what a model change adds, so that two models give twin scenes; rc draws
    the cocked die and the uniform orientations (shared by both models of a paired comparison)."""
    rm = rm if rm is not None else r
    rc = rc if rc is not None else rm
    if m["n_dice_w"]:
        n = int(pick_w(r, [x[0] for x in m["n_dice_w"]], [x[1] for x in m["n_dice_w"]]))
    else:
        n = int(r.integers(m["n_dice"][0], m["n_dice"][1] + 1))
    closeup = m["p_closeup"] > 0 and rm.random() < m["p_closeup"]
    if closeup:
        n = int(rm.integers(1, 4))
    def draw_styles():
        if r.random() < m["p_one_set"] or n < 2:
            st = die_style(r, m, assets)
            return [st] * n
        if m["mix_types"]:
            k = int(r.integers(m["mix_types"][0], max(m["mix_types"][0], min(n, m["mix_types"][1])) + 1))
            base, seen = [], set()
            for _ in range(k):
                for _try in range(30):
                    st = die_style(r, m, assets)
                    key = (st["colour_tag"], tuple(round(c, 1) for c in st["pip"]["color"]), round(st["size_mm"] / 2))
                    # bg_gap: a type that no surface can carry with the types already drawn (e.g. a black die with
                    # white ones) is redrawn, so mixed throws stay mixed.
                    if key not in seen and (not m["bg_gap"] or bg_feasible(m, [body_disp(b, m) for b in base + [st]])):
                        break
                seen.add(key)
                base.append(st)
        else:
            k = int(r.integers(2, min(n, 4) + 1)) if r.random() < 0.6 else n
            base = [die_style(r, m, assets) for _ in range(k)]
        styles = [base[i % k] for i in range(n)]
        r.shuffle(styles)
        return styles

    def draw_surface(body_l):
        """Surface (textured table, felt, or a paper sheet on the table); redrawn until the contrast rule holds."""
        texs = sorted(d for d in (assets / "tex").iterdir() if (d / "diff.jpg").exists())
        tries = 120 if m["bg_gap"] else 40 if m["bg_contrast_min"] > 0 else 1
        for _attempt in range(tries):
            surf_kind = "tex"
            if m["tex_w"]:
                tdir = pick_w(r, texs, [m["tex_w"].get(d.name, 1.0) for d in texs])
            else:
                tdir = texs[int(r.integers(len(texs)))]
            if m["anti_repeat"] and tdir.name in SMALL_TILES and (assets / "tex" / SMALL_TILES[tdir.name]).is_dir():
                tdir = assets / "tex" / SMALL_TILES[tdir.name]   # tile too small for the frame: its seams repeat
            size_m = float((tdir / "size_mm.txt").read_text()) if (tdir / "size_mm.txt").exists() else 1000.0
            surface = dict(kind="tex", tex_dir=str(tdir), scale_mm=size_m * r.uniform(0.85, 1.15), rot_deg=r.uniform(0, 180),
                           off=[r.uniform(0, 1), r.uniform(0, 1)], value=r.uniform(0.7, 1.15), sat=r.uniform(0.8, 1.1),
                           roughness_mul=r.uniform(0.9, 1.1), normal_strength=r.uniform(0.6, 1.2))
            sheet = None
            x = r.random()
            if x < m["p_felt"]:
                surf_kind = "felt"
                felts = FELTS + (m["felts_extra"] or [])
                surface = dict(kind="felt", color=[float(c * r.uniform(0.8, 1.2)) for c in felts[int(r.integers(len(felts)))]],
                               mottle=r.uniform(0.05, 0.25))
                if m["felt_weave"]:
                    surface.update(weave_cloth(rm, assets, m["weave_exclude"]))
            elif x < m["p_felt"] + m["p_sheet"]:
                surf_kind = "sheet"
                paper = [float(v) for v in np.clip(np.array([0.85, 0.84, 0.8]) * r.uniform(0.85, 1.05) +
                                                   r.normal(0, 0.02, 3), 0, 1)]
                sheet = dict(size_mm=[297, 210] if r.random() < 0.7 else [r.uniform(150, 300), r.uniform(100, 220)],
                             rot_deg=r.uniform(0, 180), off_mm=[r.normal(0, m["sheet_off_mm"]), r.normal(0, m["sheet_off_mm"])],
                             material=dict(kind="paper", color=paper, mottle=r.uniform(0.03, 0.12)))
            if tries == 1 or not body_l:
                return surface, sheet, surf_kind, True
            bg = (disp_lum(sheet["material"]["color"]) if sheet else disp_lum(surface["color"]) if surface["kind"] == "felt"
                  else min(1.0, tex_lum(surface["tex_dir"]) * surface["value"]))
            if m["bg_gap"]:
                if bg_ok(m, body_l, bg):
                    return surface, sheet, surf_kind, True
            elif min(abs(b - bg) for b in body_l) >= m["bg_contrast_min"]:
                return surface, sheet, surf_kind, True
        return surface, sheet, surf_kind, False

    hdris = sorted((assets / "hdri").glob("*.hdr"))
    tray = None
    redraws = 0
    for _types in range(30 if m["bg_gap"] else 1):
        # bg_gap: when no surface suits the drawn die types (e.g. white and black dice in one throw), the types are
        # redrawn (the share of such scenes is reported by the recipe tags: redraws).
        styles = draw_styles()
        n_types = len({id(s) for s in styles})
        one_set = n_types == 1
        base_sizes = [s["size_mm"] for s in styles]   # the throw uses the set sizes, so that both models draw alike
        if (m["set_var"] > 0 or m["pip_jitter"] > 0 or m["pip_matte"] or m["body_albedo_max"] or m["pip_gap_min"]
                or m["dark_rough_min"] or m["dark_marble"] or m["dark_gloss"] or m["dark_smoky"]):
            styles = [vary_style(rm, st, m) for st in styles]
        body_l = [disp_lum(st["body"]["color"]) for st in styles if st["body"]["kind"] in ("opaque", "pearl")]
        surface, sheet, surf_kind, ok = draw_surface(body_l)
        if ok:
            break
        redraws += 1
    if r.random() < m["p_tray"]:
        surf_kind += "+tray"
        felt = dict(kind="felt", color=[float(c) for c in FELTS[int(r.integers(len(FELTS)))]], mottle=0.1)
        if m["felt_weave"]:
            felt.update(weave_cloth(rm, assets))
        tray = dict(inner_mm=[float(r.uniform(150, 280)), float(r.uniform(110, 220))], wall_mm=float(r.uniform(8, 18)),
                    height_mm=float(r.uniform(18, 40)), felt=felt,
                    color=pick_w(r, [[0.25, 0.13, 0.06], [0.03, 0.03, 0.03], [0.4, 0.25, 0.12], [0.3, 0.05, 0.05]],
                                 [0.4, 0.3, 0.2, 0.1]), rough=float(r.uniform(0.3, 0.7)))
    if m["anti_repeat"] or m["tone_mottle"][1] > 0:
        for sf in (surface, tray["felt"] if tray else None):
            if sf is None or not sf.get("tex_dir"):
                continue
            if m["anti_repeat"]:
                # No rotation other than 180 deg: wood grain, planks, tiles and twill are directional, and a
                # rotated second read shows as a crossed pattern.
                sf["anti_repeat"] = dict(rot_deg=180.0 * float(rm.random() < 0.5), off=[float(rm.uniform(0, 1)),
                                         float(rm.uniform(0, 1))], mask_tiles=float(rm.uniform(0.4, 1.0)),
                                         scale2=float(rm.uniform(0.9, 1.1)))
            sf["tone_mottle"] = float(rm.uniform(*m["tone_mottle"]))
            sf["mottle_mm"] = float(rm.uniform(120, 500))
    drops, dropped = throw(r, n, base_sizes, m, tray)
    soft = surf_kind.startswith("felt") or tray is not None
    phys = dict(friction=float(r.uniform(0.5, 0.9) if soft else r.uniform(0.3, 0.6)),
                restitution=float(r.uniform(0.1, 0.3) if soft else r.uniform(0.3, 0.55)),
                lin_damp=float(r.uniform(0.3, 0.7) if soft else r.uniform(0.1, 0.4)),
                ang_damp=float(r.uniform(0.4, 0.8) if soft else r.uniform(0.2, 0.5)),
                frames=160, substeps=20)
    world = dict(hdri=str(hdris[int(r.integers(len(hdris)))]), rot_deg=r.uniform(0, 360), strength=r.uniform(0.5, 1.4),
                 tint=[1 + r.normal(0, 0.03), 1.0, 1 + r.normal(0, 0.03)])
    lamp = None
    key = r.random()
    if key < m["p_lamp"]:
        la, le, ld = math.radians(r.uniform(0, 360)), math.radians(r.uniform(35, 80)), r.uniform(300, 900)
        hard = r.random() < m["p_hard"]
        lamp = dict(pos_mm=[math.cos(la) * math.cos(le) * ld, math.sin(la) * math.cos(le) * ld, math.sin(le) * ld],
                    size_mm=r.uniform(5, 30) if hard else r.uniform(*m["soft_mm"]), kelvin=r.uniform(2700, 5500),
                    power_w=r.uniform(3, 15) * (ld / 500) ** 2, spot=bool(r.random() < 0.5), spot_deg=r.uniform(50, 100))
        world["strength"] *= r.uniform(0.2, 0.6)
    elif key < m["p_lamp"] + m["p_window"]:
        wa, we, wd = math.radians(r.uniform(0, 360)), math.radians(r.uniform(15, 50)), r.uniform(800, 2500)
        lamp = dict(pos_mm=[math.cos(wa) * math.cos(we) * wd, math.sin(wa) * math.cos(we) * wd, math.sin(we) * wd],
                    rect_mm=[r.uniform(600, 1400), r.uniform(900, 1600)], size_mm=1000, kelvin=r.uniform(5000, 7500),
                    power_w=r.uniform(150, 900) * (wd / 1500) ** 2)
        world["strength"] *= r.uniform(0.3, 0.8)
    phone = camera_mode == "phone" or (camera_mode == "mix" and r.random() < m["p_phone"])
    w, h = res
    if phone:
        cam = dict(model="phone", sensor_mm=7.0, focal_mm=float(m["phone_focal_mm"]), fstop=1.8, focus_err_mm=float(r.normal(0, 8)),
                   min_dist_mm=100, max_dist_mm=600)
    else:
        # OV5647 module: 3.76 mm wide sensor, 3.6 mm lens; no depth of field here (the Pi model adds the blur).
        cam = dict(model="pi", sensor_mm=3.76, focal_mm=3.6, fstop=0, min_dist_mm=100, max_dist_mm=500)
    cam.update(elev_deg=float(r.uniform(*m["elev"])), az_deg=float(r.uniform(0, 360)), roll_deg=float(r.normal(0, 8)),
               fill=float(r.uniform(*fill_range(m, n))), aim_err_mm=[float(r.normal(0, 8)), float(r.normal(0, 8))])
    if m["focal_scale"]:
        cam["focal_mm"] = float(cam["focal_mm"] * m["focal_scale"][int(rm.integers(len(m["focal_scale"])))])
        cam["equiv_mm"] = round(cam["focal_mm"] * 43.27 / math.hypot(cam["sensor_mm"], cam["sensor_mm"] * 0.75), 1)
    if m["p_low_elev"] > 0 and rm.random() < m["p_low_elev"]:
        cam["elev_deg"] = float(rm.uniform(*m["low_elev"]))
    if m["ae_target"]:
        cam["ae_target"] = float(rm.uniform(*m["ae_target"]))
    if m["contrast"]:
        cam["contrast"] = float(rm.uniform(*m["contrast"]))
        cam["contrast_pivot"] = float(rm.uniform(0.4, 0.6))
    if m["p_shake"] is not None:
        cam["p_shake"] = float(m["p_shake"])
    if m["min_dist_mm"]:
        cam["min_dist_mm"] = float(m["min_dist_mm"])
    if m["highlight_drive"]:
        cam["highlight_drive"] = m["highlight_drive"]
    if m["max_dist_mm"]:
        cam["max_dist_mm"] = min(cam["max_dist_mm"], float(m["max_dist_mm"]))
    if closeup:
        cam.update(fill=float(rm.uniform(*m["closeup_fill"])), min_dist_mm=50,
                   aim_err_mm=[float(rm.normal(0, 3)), float(rm.normal(0, 3))])
    occ = None
    if r.random() < m["p_occluder"]:
        occ = dict(size_mm=[70, 45] if not phone else [75, 155], color=[float(r.uniform(0.02, 0.2))] * 3,
                   hand=bool(r.random() < 0.6), hand_off_mm=[float(r.normal(0, 40)), float(r.uniform(60, 160)),
                                                             float(r.uniform(0, 80))])
    lamp2 = None
    if rm.random() < m["p_fill"]:
        fa, fe, fd = math.radians(rm.uniform(0, 360)), math.radians(rm.uniform(30, 75)), rm.uniform(500, 1500)
        lamp2 = dict(pos_mm=[math.cos(fa) * math.cos(fe) * fd, math.sin(fa) * math.cos(fe) * fd, math.sin(fe) * fd],
                     size_mm=rm.uniform(250, 800), kelvin=rm.uniform(2700, 6500),
                     power_w=rm.uniform(1.5, 8) * (fd / 500) ** 2)
    clutter = clutter_items(rm, m, assets) if rm.random() < m["p_clutter"] else []
    cock = None
    if n >= 2 and rc.random() < m["p_cock"]:
        cock = dict(angle_deg=float(rc.uniform(*m["cock_deg"])))
    if m["uniform_rot"]:
        for d in drops:
            q = rc.normal(0, 1, 4)
            d["quat"] = [float(x) for x in q / np.linalg.norm(q)]
    places = None
    if m["placement"] == "direct":
        # Every die flat on the table at its planned place: the throw and the simulation are skipped.
        places = place_dice(rc, [s["size_mm"] for s in styles], m)
        for d, pl in zip(drops, places):
            d["place"] = pl
        if sheet:
            # The contrast rule assumed every die on the sheet: centre the sheet on the group, then enlarge it
            # (A4 to A3) if a die still rests within one die size of its edge.
            def fits():
                t = math.radians(sheet["rot_deg"])
                for pl, st in zip(places, styles):
                    x, y = pl["pos_mm"][0] - sheet["off_mm"][0], pl["pos_mm"][1] - sheet["off_mm"][1]
                    u, v = x * math.cos(t) + y * math.sin(t), -x * math.sin(t) + y * math.cos(t)
                    if abs(u) > sheet["size_mm"][0] / 2 - st["size_mm"] or abs(v) > sheet["size_mm"][1] / 2 - st["size_mm"]:
                        return False
                return True
            if not fits():
                sheet["off_mm"] = [0.0, 0.0]
            if not fits():
                sheet["size_mm"] = [420.0, 297.0]
    edge = False
    if places and m["dark_value_w"]:
        for st, pl in zip(styles, places):
            if st["body"].get("vein") or st["body"]["kind"] == "translucent" or (m["dark_gloss"] and disp_lum(st["body"]["color"]) < 0.3
                                          and st["body"].get("rough", 1.0) < m["dark_gloss"][1][1]):
                pl["top_value"] = int(pick_w(rm, [1, 2, 3, 4, 5, 6], list(m["dark_value_w"])))
    if places and m["edge_frame"] and rm.random() < m["edge_frame"][0]:
        edge = True
        pos = np.array([pl["pos_mm"] for pl in places])
        rad = float(np.hypot(*(pos - pos.mean(0)).T).max()) + max(s["size_mm"] for s in styles) / 2
        t = float(rm.uniform(0, 2 * math.pi))
        k = float(rm.uniform(0.3, 1.0)) * m["edge_frame"][2] * rad
        cam.update(fill=float(rm.uniform(*m["edge_frame"][1])), aim_err_mm=[k * math.cos(t), k * math.sin(t)])
    if m["clip_guard"]:
        cam["clip_guard"] = float(m["clip_guard"])
    sid = f"{idx:06d}"
    return dict(id=sid, out=str(out_dir / "scenes" / sid), res=[w, h], samples=int(m["samples"]), adaptive=float(m["adaptive"]),
                denoise=True,
                dice=[dict(style=s, drop=d, mass_g=float((s["size_mm"] / 16) ** 3 * (8 if s["body"]["kind"] == "metal"
                                                                                       else 1.2) * 3.4))
                      for s, d in zip(styles, drops)],
                phys=phys, cock=cock, lamp2=lamp2, clutter=clutter, surface=surface, sheet=sheet, tray=tray, world=world, lamp=lamp, occluder=occ, camera=cam,
                tags=dict(n=n, closeup=closeup, elev=round(cam["elev_deg"]), surface=surf_kind, clutter=len(clutter), fill=lamp2 is not None, drop=dropped, phone=phone, one_set=one_set, n_types=n_types,
                          placement=m["placement"], type_redraws=redraws, bg_rule_ok=ok, edge_frame=edge,
                          kinds=sorted({s["kind_tag"] for s in styles}), lamp=None if not lamp else
                          ("window" if "rect_mm" in lamp else ("hard" if lamp["size_mm"] < 40 else "soft"))))


def relative(obj, prefixes):
    """Copy of obj with every string path under one of prefixes [(absolute prefix, replacement)] rewritten."""
    if isinstance(obj, dict):
        return {k: relative(v, prefixes) for k, v in obj.items()}
    if isinstance(obj, list):
        return [relative(v, prefixes) for v in obj]
    if isinstance(obj, str):
        for a, b in prefixes:
            if obj.startswith(a + "/"):
                return b + obj[len(a) + 1:]
    return obj


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", help="output folder of the scene set")
    ap.add_argument("--assets", required=True, help="asset folder written by fetch_assets.py")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--start", type=int, default=0, help="index of the first scene")
    ap.add_argument("--batch", type=int, default=25, help="scenes per batch (one Blender process each)")
    ap.add_argument("--model", default=str(DEFAULT_MODEL),
                    help="JSON model (overrides of DEFAULTS); 'none' for DEFAULTS alone (default: config/usage.json)")
    ap.add_argument("--res", default="1296x972", help="render resolution (half of the 2592 x 1944 Pi still)")
    ap.add_argument("--camera", default="mix", choices=["pi", "phone", "mix"])
    ap.add_argument("--samples", type=int, default=None, help="Cycles samples per pixel (default: model, else 256)")
    ap.add_argument("--adaptive", type=float, default=None,
                    help="Cycles adaptive sampling threshold (default: model, else 0.02)")
    ap.add_argument("--absolute", action="store_true", help="write absolute paths in the batches")
    a = ap.parse_args()
    m = dict(DEFAULTS)
    if a.model and a.model != "none":
        extra = json.load(open(a.model))
        unknown = sorted(set(extra) - set(DEFAULTS))
        if unknown:
            raise SystemExit(f"{a.model}: unknown model keys {unknown}")
        m.update(extra)
    if a.samples is not None:
        m["samples"] = a.samples
    if a.adaptive is not None:
        m["adaptive"] = a.adaptive
    out = Path(a.out).resolve()
    (out / "batches").mkdir(parents=True, exist_ok=True)
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    assets = Path(a.assets).resolve()
    if not (assets / "hdri").is_dir() or not (assets / "tex").is_dir():
        raise SystemExit(f"{assets}: no hdri/ or tex/ folder (run fetch_assets.py first)")
    res = [int(v) for v in a.res.split("x")]
    scenes = []
    for i in range(a.start, a.start + a.count):
        r = np.random.default_rng([a.seed, i])
        scenes.append(scene(r, i, m, assets, res, a.camera, out, rm=np.random.default_rng([a.seed, i, 99]),
                            rc=np.random.default_rng([a.seed, i, 98])))
    if not a.absolute:
        # Batches live in OUTDIR/batches: output prefixes are written relative to OUTDIR, assets relative to ASSETS.
        scenes = relative(scenes, [(str(assets), "@assets/"), (str(out), "@set/")])
    for b in range(0, len(scenes), a.batch):
        json.dump(dict(scenes=scenes[b:b + a.batch]), open(out / "batches" / f"b{b // a.batch:03d}.json", "w"))
    try:
        rev = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True).stdout.strip()
    except Exception:
        rev = "?"
    args = dict(vars(a), out=str(out), assets=str(assets))
    json.dump(dict(args=args, model=m, git=rev), open(out / "recipe.json", "w"), indent=1)
    print(f"{len(scenes)} scenes in {math.ceil(len(scenes) / a.batch)} batches -> {out}")


if __name__ == "__main__":
    main()
