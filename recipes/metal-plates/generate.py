"""Synthetic photos of stamped metal seed plates: plate model (CPU), Blender scene and render, phone camera
pipeline, SeedSigner camera model, labels.

    python generate.py OUT_DIR --assets ASSETS --fonts FONTS --blender BLENDER [--config config/default.json]
        [--n 8] [--start 0] [--seed 1] [--device OPTIX] [--threads 4] [--samples N] [--res-scale 1.0]
        [--entropy seeded|random|FILE] [--keep] [--plates-only]

Each scene k gets OUT_DIR/kNN/ with:
  plate.json        plate model: test seed, stamped tokens, per-letter boxes in mm, plate parameters
  scene.json        Blender scene (material, pose, table, lights, camera)
  post.json         phone camera pipeline parameters
  img.jpg           phone photo (colour JPEG)
  img_ss.png        mode "seedsigner" only: the same photo as a SeedSigner camera captures it (grayscale,
                    2592 px on the long side, lossless PNG of the JPEG the camera returns); img_ss.json: its report
  proj.json         per-letter quads and plate outline in pixels of the render
  label.json        labels of the output image (see README.md)
  render.log        Blender log
Plate maps and the linear radiance are deleted unless --keep. A failed scene is reported and skipped.

Scene k draws from numpy.random.default_rng([seed, k]): a scene does not depend on the other scenes, so --start and
--n split a run into shards that give the same scenes. Model keys draw from default_rng([seed, k, 7919]), so two
model files that differ by one key give twin scenes that differ only by that key.

Modes (config key "mode"): "seedsigner" (default: SeedSigner camera framing, OV5647 geometry, portrait
1944 x 2592, then camera/model.py), "phone" (hand-held phone at 15-35 cm, 2016 x 1512) and "closeup" (close framing
around a random letter or plate edge).
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ASSETS = Path("assets")   # set by --assets
MODEL = {}                # model keys (config "model"): plate_gen parameters, scene and post hooks

# Lists drawn from by the scene sampler. They are fixed here, not read from the asset folder, so that a scene does
# not depend on which optional assets are present. The default model renders only 5 of the table textures and no
# prop (see fetch_assets.py).
TABLE_TEXTURES = ["brown_leather", "cotton_jersey", "dark_wood", "denim_fabric", "denim_fabric_04", "dirty_carpet",
                  "fabric_leather_02", "fine_grained_wood", "kitchen_wood", "laminate_floor", "leather_white",
                  "linoleum_brown", "marble_01", "oak_wood_planks", "painted_concrete", "plywood",
                  "poly_wool_herringbone", "rough_linen", "smooth_concrete_floor", "synthetic_wood", "tatami_mat",
                  "terry_cloth", "waffle_pique_cotton", "wood_floor_worn", "wood_table_001", "wood_table_worn",
                  "wool_boucle"]
PROP_DRAW_NAMES = ["binder_notebook", "book_encyclopedia_set_01", "carved_wooden_plate", "cassette_player",
                   "ceramic_pot", "chess_set", "cigarette_pack", "classic_laptop", "clipboard", "croissant",
                   "cross_pein_hammer", "digital_wrist_watch", "flathead_screwdriver", "gamepad", "jug_01", "lemon",
                   "magnifying_glass_01", "measuring_tape_01", "medical_tape", "office_notepads", "pocket_watch",
                   "postcard_set_01", "round_spectacles", "rubber_duck_toy", "screwdriver", "stationery_supplies",
                   "sungka_board", "tea_set_01", "vintage_lighter", "vintage_stapler", "wooden_bowl_01",
                   "wooden_cutting_board", "wooden_hammer_01"]

MATERIALS = {
    # kind: (probability, sampler)
    "brushed": (0.45, lambda r: dict(base_color=[0.58, 0.57, 0.55], roughness=r.uniform(0.16, 0.32),
                                     aniso=r.uniform(0.2, 0.6), brush_amp=r.uniform(0.04, 0.12),
                                     brush_scale=r.uniform(0.6, 1.5), blotch=r.uniform(0.02, 0.08),
                                     halo=r.uniform(0.4, 0.9))),
    "mill": (0.2, lambda r: dict(base_color=[0.55, 0.55, 0.54], roughness=r.uniform(0.28, 0.48),
                                 aniso=r.uniform(0.0, 0.2), brush_amp=r.uniform(0.02, 0.06),
                                 brush_scale=r.uniform(0.5, 1.0), blotch=r.uniform(0.05, 0.15), halo=0.3)),
    "beadblast": (0.15, lambda r: dict(base_color=[0.52, 0.51, 0.49], roughness=r.uniform(0.42, 0.6),
                                       aniso=0.0, brush_amp=0.02, brush_scale=1.0,
                                       blotch=r.uniform(0.03, 0.1), halo=0.2)),
    "titanium": (0.12, lambda r: dict(base_color=[0.43, 0.41, 0.38], roughness=r.uniform(0.28, 0.45),
                                      aniso=r.uniform(0.0, 0.3), brush_amp=r.uniform(0.03, 0.1),
                                      brush_scale=1.0, blotch=r.uniform(0.05, 0.15), halo=0.5)),
    "aluminium": (0.08, lambda r: dict(base_color=[0.86, 0.86, 0.85], roughness=r.uniform(0.22, 0.4),
                                       aniso=r.uniform(0.0, 0.5), brush_amp=r.uniform(0.05, 0.15),
                                       brush_scale=1.0, blotch=r.uniform(0.05, 0.2), halo=0.5)),
}


def pick(r, items, p=None):
    return items[r.choice(len(items), p=p)]


def sample_scene(r, meta, kdir, samples):
    Wmm, Hmm = meta["plate_mm"]
    kinds = list(MATERIALS)
    probs = np.array([MATERIALS[k][0] for k in kinds])
    kind = pick(r, kinds, probs / probs.sum())
    mat = MATERIALS[kind][1](r)
    mat.update(kind=kind, aniso_rot=float(r.choice([0.0, 0.0, 90.0])) + r.normal(0, 2),
               dirt=r.uniform(0.3, 1.0), dirt_color=[float(r.uniform(0.12, 0.35))] * 3, smudge_dark=float(r.uniform(0.3, 0.8)), dirt_rough=r.uniform(0.15, 0.4), bump_scale=1.0,
               streak_amp=float(r.uniform(0.03, 0.12) if kind == "beadblast" else r.uniform(0.04, 0.25)),
               streak_len=float(r.uniform(10, 60)), streak_den=float(r.uniform(600, 3000)),
               grain_amp=float(r.uniform(0.02, 0.12) if kind in ("mill", "beadblast", "titanium") else r.uniform(0.0, 0.06)),
               grain_scale=float(r.uniform(3000, 12000)), brush_warp=float(r.uniform(0.001, 0.006)))
    # Plate pose on the table (Blender frame rotation about z, degrees).
    rot = float(r.normal(0, 8) if r.random() < 0.8 else r.uniform(-180, 180))
    pose = dict(x_mm=0.0, y_mm=0.0, rot_deg=rot, tilt_deg=[0, 0], lift_mm=0.0)
    # Camera: top-down documentation shot or oblique shot.
    top = r.random() < 0.6
    el = math.radians(r.uniform(70, 89) if top else r.uniform(35, 68))
    az = math.radians(r.normal(0, 12) if r.random() < 0.85 else r.uniform(-180, 180))
    landscape = Wmm >= Hmm * 0.9 or r.random() < 0.3
    res = [2016, 1512] if landscape else [1512, 2016]
    sensor = 9.6 if landscape else 7.2          # sensor_fit horizontal: width of the image's x axis
    # Hand-held phone at 15-35 cm; digital zoom (crop of the main camera) chosen to frame the plate.
    span = Wmm if landscape else Hmm
    span = max(span, (Hmm if landscape else Wmm) * res[0] / res[1])
    fill = r.uniform(0.5, 1.05)   # sometimes slightly cropped by the frame
    dist = r.uniform(150, 350)
    zoom = dist * fill * sensor / (span * 6.86)
    if zoom < 1:
        zoom, fill = 1.0, span * 6.86 / (dist * sensor)
    zoom = float(min(zoom, 3.0))
    dist = span / fill * 6.86 * zoom / sensor
    focal = 6.86 * zoom
    # Plate "down" direction (towards the reader) in the parameter frame (x right, y down), after rotation.
    th = math.radians(rot)
    down = np.array([math.sin(th), math.cos(th)])   # Blender rotation by +th maps (0,1)param -> this
    cdir = np.array([down[0] * math.cos(az) - down[1] * math.sin(az), down[0] * math.sin(az) + down[1] * math.cos(az)])
    tgt = np.array([r.normal(0, Wmm * 0.12), r.normal(0, Hmm * 0.12), 0.0])   # framing not centred
    pos = tgt + np.array([cdir[0] * math.cos(el), cdir[1] * math.cos(el), math.sin(el)]) * dist
    pos[2] += meta["thickness_mm"]
    tgt[2] = meta["thickness_mm"]
    up = [-down[0], -down[1], 0.0]
    cam = dict(pos_mm=pos.tolist(), target_mm=tgt.tolist(), up_mm=up, roll_deg=float(r.normal(0, 3)),
               sensor_mm=sensor, focal_mm=focal, fstop=1.8 * zoom, focus_err_mm=float(r.normal(0, 1.5)))
    hdris = sorted((ASSETS / "hdri").glob("*.hdr"))
    world = dict(hdri=str(pick(r, hdris)), rot_deg=r.uniform(0, 360), strength=r.uniform(0.6, 1.4),
                 tint=[1 + r.normal(0, 0.03), 1.0, 1 + r.normal(0, 0.03)])
    key = r.random()          # key light: desk lamp, window, or only the room (HDRI)
    lamp = None
    if key < 0.35:
        la = math.radians(r.uniform(0, 360))
        le = math.radians(r.uniform(35, 75))
        ld = r.uniform(300, 650)
        lamp = dict(pos_mm=[math.cos(la) * math.cos(le) * ld, math.sin(la) * math.cos(le) * ld, math.sin(le) * ld],
                    size_mm=r.uniform(30, 160), kelvin=r.uniform(2700, 5000), power_w=r.uniform(3, 15),
                    spot=bool(r.random() < 0.5), spot_deg=r.uniform(50, 90))
    window = None
    if 0.35 <= key < 0.8:
        wa = math.radians(r.uniform(0, 360))
        we = math.radians(r.uniform(15, 50))
        wdist = r.uniform(800, 2500)
        window = dict(pos_mm=[math.cos(wa) * math.cos(we) * wdist, math.sin(wa) * math.cos(we) * wdist,
                              math.sin(we) * wdist], size_mm=[r.uniform(600, 1400), r.uniform(900, 1600)],
                      kelvin=r.uniform(5000, 7500), power_w=r.uniform(150, 900) * (wdist / 1500) ** 2)
        world["strength"] *= r.uniform(0.3, 0.8)
    occ = None
    if r.random() < (0.8 if top else 0.3):
        occ = dict(size_mm=[r.uniform(70, 80), r.uniform(150, 165)], torso=bool(r.random() < 0.8),
                   torso_mm=[r.uniform(350, 480), r.uniform(300, 600)], torso_back_mm=r.uniform(250, 450),
                   color=[float(r.uniform(0.02, 0.15))] * 3)
    # Props seen in real photos (tools of the stamping session), placed off the plate, often cut by the frame.
    props = []
    if r.random() < 0.3:
        names = PROP_DRAW_NAMES
        for name in r.choice(names, size=1, replace=False):
            side = r.choice(4)
            half = 0.5 * np.array([Wmm, Hmm])
            # Keep the whole prop off the plate: gap counts from the plate edge to the prop centre and includes
            # half the prop's longest dimension (mm, Poly Haven dimensions).
            half_len = {"cross_pein_hammer": 150, "wooden_hammer_01": 140, "measuring_tape_01": 85,
                        "screwdriver": 105, "pliers": 90}.get(name, 120)
            gap = r.uniform(10, 60) + half_len
            off = [[half[0] + gap, r.normal(0, half[1])], [-half[0] - gap, r.normal(0, half[1])],
                   [r.normal(0, half[0]), half[1] + gap], [r.normal(0, half[0]), -half[1] - gap]][side]
            th = math.radians(rot)
            pos = [off[0] * math.cos(th) + off[1] * math.sin(th), -off[0] * math.sin(th) + off[1] * math.cos(th), 0]
            props.append(dict(path=str(ASSETS / "props" / name / f"{name}.gltf"), pos_mm=pos,
                              rot_deg=r.uniform(0, 360)))
    tdir = ASSETS / "tex" / pick(r, TABLE_TEXTURES)
    size_m = float((tdir / "size_mm.txt").read_text()) / 1000 if (tdir / "size_mm.txt").exists() else 1.0
    table = dict(tex_dir=str(tdir), scale_m=size_m * r.uniform(0.85, 1.15), rot_deg=r.uniform(0, 180),
                 off=[r.uniform(0, 1), r.uniform(0, 1)], value=r.uniform(0.7, 1.15), sat=r.uniform(0.8, 1.1),
                 roughness_mul=r.uniform(0.9, 1.1), normal_strength=r.uniform(0.6, 1.2))
    return dict(plate_dir=str(kdir), out=str(kdir / "radiance.npy"), res=res, samples=samples, denoise=False,
                material=mat, plate_pose=pose, table=table, world=world, lamp=lamp, window=window, occluder=occ,
                props=props,
                camera=cam,
                tags=dict(kind=kind, top=top, zoom=zoom, lamp=lamp is not None, window=window is not None,
                          occ=occ is not None))


CLOSEUP = False


def closeup_camera(r, meta, sc):
    """Close framing (close-up mode): field of view 13-24 cap heights wide around a random letter (or, 30 % of the
    time, a point near the plate edge), phone main camera with digital zoom, elevation 50-90 deg. Lighting as in
    the full scenes."""
    Wmm, Hmm = meta["plate_mm"]
    H = meta["cap_height_mm"]
    letters = meta["letters"]
    rot = sc["plate_pose"]["rot_deg"]
    if r.random() < 0.3:
        side = r.choice(4)
        inset = H * r.uniform(1.5, 4)
        px_, py_ = [(r.uniform(0, Wmm), inset), (Wmm - inset, r.uniform(0, Hmm)), (r.uniform(0, Wmm), Hmm - inset),
                    (inset, r.uniform(0, Hmm))][side]
    else:
        L = letters[r.integers(len(letters))]
        x0, y0, x1, y1 = L["bbox_mm"]
        px_, py_ = (x0 + x1) / 2, (y0 + y1) / 2
    th = math.radians(rot)
    xc, yc = px_ - Wmm / 2, -(py_ - Hmm / 2)            # Blender frame relative to the plate centre
    bx, by = xc * math.cos(th) - yc * math.sin(th), xc * math.sin(th) + yc * math.cos(th)
    tgt = np.array([bx, -by, meta["thickness_mm"]])     # parameter frame (y down)
    top = r.random() < 0.55
    el = math.radians(r.uniform(72, 89) if top else r.uniform(50, 72))
    az = math.radians(r.normal(0, 15) if r.random() < 0.8 else r.uniform(-180, 180))
    res = [2016, 1512]
    sensor = 9.6
    field = H * r.uniform(13, 24)
    dist = r.uniform(90, 220)
    zoom = dist * sensor / (field * 6.86)
    if zoom < 1:
        zoom, dist = 1.0, field * 6.86 / sensor
    down = np.array([math.sin(th), math.cos(th)])
    cdir = np.array([down[0] * math.cos(az) - down[1] * math.sin(az), down[0] * math.sin(az) + down[1] * math.cos(az)])
    pos = tgt + np.array([cdir[0] * math.cos(el), cdir[1] * math.cos(el), math.sin(el)]) * dist
    up = [-down[0], -down[1], 0.0]
    cam = dict(pos_mm=pos.tolist(), target_mm=tgt.tolist(), up_mm=up, roll_deg=float(r.normal(0, 4)),
               sensor_mm=sensor, focal_mm=6.86 * zoom, fstop=1.8 * zoom, focus_err_mm=float(r.normal(0, 0.6)))
    sc["camera"] = cam
    sc["res"] = res
    # Directional key light dominates the room fill, so that one groove wall is lit and the other is in shade
    # (grooves lit all around look like tubes).
    if r.random() < 0.0:     # disabled, the draw is kept so that seeds keep their scenes
        # Bright ceiling overhead: most indoor photos show the plate mid-grey to bright, not a dark mirror
        # (kept for reference, never used).
        h = r.uniform(1200, 2200)
        sc["ceiling"] = dict(pos_mm=[r.normal(0, 400), r.normal(0, 400), h], size_mm=[r.uniform(600, 2000)] * 2,
                             kelvin=r.uniform(3000, 5500), power_w=r.uniform(100, 500) * (h / 1600) ** 2)
    if sc.get("lamp"):
        sc["world"]["strength"] *= r.uniform(0.25, 0.6)
    elif sc.get("window"):
        sc["world"]["strength"] *= r.uniform(0.5, 0.9)
    sc["props"] = []
    sc["tags"].update(closeup=True, field_mm=field)
    return sc


SEEDSIGNER = False


def seedsigner_camera(r, meta, sc):
    """SeedSigner capture: OV5647 module (3.76 x 2.74 mm sensor, 3.6 mm lens, f/2.9, 2592 x 1944), plate held
    under the camera at 12-35 cm and filling 55-95 % of the frame width, near top-down. The fixed-focus lens is
    modelled by a focus error of up to a few centimetres; camera/model.py adds the measured Pi blur and noise."""
    Wmm, Hmm = meta["plate_mm"]
    rot = sc["plate_pose"]["rot_deg"]
    # ss_portrait: the SeedSigner capture reaches the engine as a portrait 1944 x 2592 image (camera mounted
    # sideways), so the detector always sees 288 x 384 portrait. The sensor's short side
    # (2.74 mm) is then the horizontal one.
    portrait = bool(MODEL.get("ss_portrait"))
    res = [1944, 2592] if portrait else [2592, 1944]
    sensor, focal = (2.74 if portrait else 3.76), 3.6
    f_lo, f_hi = MODEL.get("ss_fill", [0.55, 0.95])     # > 1: the plate is cut by the frame (close captures)
    u = r.uniform(0.0, 1.0)
    fill = f_lo + (f_hi - f_lo) * u
    cut_p = MODEL.get("ss_fill_cut_p")
    if cut_p:
        # Users frame their whole plate: ss_fill stays below 1 and only a share cut_p of the scenes is cut by the
        # frame edge (fill in ss_fill_cut). The same draw u is reused, so the scene stream stays aligned.
        c_lo, c_hi = MODEL.get("ss_fill_cut", [1.0, 1.12])
        fill = c_lo + (c_hi - c_lo) * u / cut_p if u < cut_p else f_lo + (f_hi - f_lo) * (u - cut_p) / (1 - cut_p)
    span = max(Wmm, Hmm * res[0] / res[1])
    cap_det = (meta.get("layout") or {}).get("cap_det_target")
    if cap_det:     # layouts: the framing gives the cap height at the 288 x 384 detector input
        fill = float(np.clip(cap_det * span / (288 * meta["cap_height_mm"]), 0.35, 1.02))
    dist = float(np.clip(span / fill * focal / sensor, 100, 380))
    th = math.radians(rot)
    tgt = np.array([r.normal(0, Wmm * 0.05), r.normal(0, Hmm * 0.05), meta["thickness_mm"]])
    e_lo, e_hi = MODEL.get("ss_elev", [70, 89])          # 90 = straight on
    el = math.radians(e_lo + (e_hi - e_lo) * r.uniform(0.0, 1.0))
    az = math.radians(r.uniform(-180, 180))
    down = np.array([math.sin(th), math.cos(th)])
    cdir = np.array([down[0] * math.cos(az) - down[1] * math.sin(az), down[0] * math.sin(az) + down[1] * math.cos(az)])
    pos = tgt + np.array([cdir[0] * math.cos(el), cdir[1] * math.cos(el), math.sin(el)]) * dist
    up = [-down[0], -down[1], 0.0]
    # ss_roll_sd: camera roll (deg). Real references are held nearly level (word rows: median 0.3 deg, q90 2.4 deg,
    # measured on the word rows); normal(0, 1) * sd keeps twins on the same draw.
    sc["camera"] = dict(pos_mm=pos.tolist(), target_mm=tgt.tolist(), up_mm=up,
                        roll_deg=float(r.normal(0, 1)) * MODEL.get("ss_roll_sd", 5.0),
                        sensor_mm=sensor, focal_mm=focal, fstop=2.9,
                        focus_err_mm=float(r.normal(0, 1.0)) * MODEL.get("ss_focus_sd", 25.0))
    sc["res"] = res
    sc["props"] = []
    sc["tags"].update(seedsigner=True, fill=fill, dist_mm=dist)
    if MODEL.get("ss_device_occluder"):
        # The signing device is small (about 70 x 40 mm) and held by one hand: the photographer's phone-and-torso
        # occluder of the phone scenes would hide every near-specular source.
        if sc.get("occluder"):
            sc["occluder"].update(size_mm=[70.0, 40.0], torso=False)
    if sc.get("lamp"):
        sc["world"]["strength"] *= r.uniform(0.25, 0.6)
    elif sc.get("window"):
        sc["world"]["strength"] *= r.uniform(0.5, 0.9)
    return sc


def sample_post(r, k):
    iso = float(np.clip(r.lognormal(math.log(250), 0.6), 50, 2500))
    return dict(rng=int(r.integers(1 << 30)), ev=r.normal(-0.1, 0.3), iso=iso,
                wb_err=[1 + r.normal(0, 0.04), 1 + r.normal(0, 0.04)], awb_strength=r.uniform(0.75, 1.0),
                vignette=r.uniform(0.12, 0.35), ca_px=r.uniform(0.1, 0.4), blur_px=r.uniform(0.35, 0.8),
                shake_px=float(r.uniform(0.8, 3.0) if r.random() < 0.25 else 0.0), shake_deg=r.uniform(0, 180),
                chroma_dn=r.uniform(1.0, 2.5), denoise=r.uniform(0.6, 1.3), shadow_lift=r.uniform(0.15, 0.45),
                sharpen=r.uniform(0.3, 0.9), sharpen_r=r.uniform(0.8, 1.6), quality=int(r.integers(75, 93)))


def model_scene(mr, meta, sc):
    """Scene changes selected by the model keys, drawn from mr only (twins stay matched). Empty for {}."""
    pp = MODEL.get("ss_props_p")
    if pp is not None:
        # Stamping-session tools next to the plate (real captures show hammers, punches, tape, pliers at the frame
        # edge). Placed just off the plate so that the close SeedSigner framing cuts them.
        u, n = mr.random(), int(mr.integers(1, 3))
        tools = ["cross_pein_hammer", "wooden_hammer_01", "screwdriver", "flathead_screwdriver", "measuring_tape_01",
                 "pliers"]
        half_len = {"cross_pein_hammer": 150, "wooden_hammer_01": 140, "measuring_tape_01": 85, "screwdriver": 105,
                    "flathead_screwdriver": 105, "pliers": 90}
        Wmm, Hmm = meta["plate_mm"]
        rot = sc["plate_pose"]["rot_deg"]
        th = math.radians(rot)
        picks = [(str(mr.choice(tools)), int(mr.integers(4)), float(mr.uniform(3, 30)), float(mr.normal(0, 0.3)),
                  float(mr.uniform(0, 360))) for _ in range(n)]
        if u < pp and (ASSETS / "props").exists():
            sc["props"] = []
            for name, side, gap0, t, prot in picks:
                if not (ASSETS / "props" / name / f"{name}.gltf").exists():
                    continue
                # 0.6 leaves every tool outside the frame; 0.35 lays hammers across the plate; props_gap sets it.
                gap = gap0 + half_len[name] * MODEL.get("props_gap", 0.35)
                off = [[Wmm / 2 + gap, t * Hmm / 2], [-Wmm / 2 - gap, t * Hmm / 2],
                       [t * Wmm / 2, Hmm / 2 + gap], [t * Wmm / 2, -Hmm / 2 - gap]][side]
                pos = [off[0] * math.cos(th) + off[1] * math.sin(th), -off[0] * math.sin(th) + off[1] * math.cos(th), 0]
                sc["props"].append(dict(path=str(ASSETS / "props" / name / f"{name}.gltf"), pos_mm=pos, rot_deg=prot))
    tp = MODEL.get("table_plain_p")
    if tp is not None:
        # Plain, light surfaces (paper, painted desk, cutting mat seen out of focus): real captures show them more
        # often than patterned wood or fabric, which look synthetic.
        u, v, rgh = mr.random(), float(mr.uniform(0.35, 0.85)), float(mr.uniform(0.4, 0.9))
        if u < tp:
            sc["table"] = dict(color=[v, v * float(mr.uniform(0.97, 1.0)), v * float(mr.uniform(0.93, 1.0))],
                               roughness=rgh)
    ts = MODEL.get("table_set")
    if ts:
        # Textured surfaces restricted to what real captures show (cloth, light fabric, paper-like or painted
        # surfaces; plain colour looks like an empty backdrop, wood patterns look synthetic).
        pick_, val_ = str(mr.choice(ts["names"])), float(mr.uniform(*ts.get("value", [0.8, 1.2])))
        if mr.random() < ts.get("p", 1.0) and "tex_dir" in sc["table"]:
            tdir = ASSETS / "tex" / pick_
            if (tdir / "diff.jpg").exists():
                size_m = float((tdir / "size_mm.txt").read_text()) / 1000 if (tdir / "size_mm.txt").exists() else 1.0
                sc["table"].update(tex_dir=str(tdir), scale_m=size_m * float(mr.uniform(0.85, 1.15)), value=val_)
    op = MODEL.get("occluder_p")
    if op is not None and sc.get("occluder") and mr.random() >= op:
        # The device occluder casts a hard rectangular shadow under a small lamp; keep it in a share of the scenes
        # only.
        sc["occluder"] = None
    hp = MODEL.get("hand_p", 0.0)
    if hp and mr.random() < hp:
        # Plate held in the hand: a thumb on the face at one margin (never over the text block), fingers under the
        # opposite side, the plate lifted off the table and slightly tilted.
        Wmm, Hmm = meta["plate_mm"]
        bx = [b["bbox_mm"] for b in meta["letters"]]
        tx0, ty0 = min(b[0] for b in bx), min(b[1] for b in bx)
        tx1, ty1 = max(b[2] for b in bx), max(b[3] for b in bx)
        margins = {"left": tx0, "right": Wmm - tx1, "bottom": Hmm - ty1, "top": ty0}
        side = max(margins, key=lambda k_: margins[k_] * mr.uniform(0.7, 1.3))
        # Linear skin albedos (light to dark).
        tone = [[0.55, 0.36, 0.28], [0.5, 0.32, 0.24], [0.42, 0.26, 0.19], [0.26, 0.15, 0.1], [0.58, 0.4, 0.33]]
        col = [c * float(mr.uniform(0.9, 1.1)) for c in tone[int(mr.integers(len(tone)))]]
        r_ = float(mr.uniform(7.5, 10.0))
        L = float(mr.uniform(55, 75))
        # Tip inside the plate edge (mm): up to the margin plus a few mm (a thumb may touch the outer letters).
        over = float(min(margins[side] + 4.0, mr.uniform(8, 18)))
        if side in ("left", "right"):
            y = float(mr.uniform(0.3, 0.7) * Hmm)
            x = (over - L / 2) if side == "left" else (Wmm - over + L / 2)
            ang = (0 if side == "left" else 180) + float(mr.normal(0, 15))
            under = [dict(pos_mm=[(Wmm + L / 2 - 3) if side == "left" else (3 - L / 2), y + d], z="under",
                          angle_deg=ang + 180 + float(mr.normal(0, 10)), length_mm=L, radius_mm=r_ * 0.95, color=col,
                          thickness_mm=meta["thickness_mm"]) for d in (-r_ * 2.1, 0.0, r_ * 2.1)[:int(mr.integers(1, 4))]]
        else:
            x = float(mr.uniform(0.25, 0.75) * Wmm)
            y = (Hmm - over + L / 2) if side == "bottom" else (over - L / 2)
            ang = (-90 if side == "bottom" else 90) + float(mr.normal(0, 15))
            under = [dict(pos_mm=[x + d, (3 - L / 2) if side == "bottom" else (Hmm + L / 2 - 3)], z="under",
                          angle_deg=ang + 180 + float(mr.normal(0, 10)), length_mm=L, radius_mm=r_ * 0.95, color=col,
                          thickness_mm=meta["thickness_mm"]) for d in (-r_ * 2.1, 0.0, r_ * 2.1)[:int(mr.integers(1, 4))]]
        sc["fingers"] = [dict(pos_mm=[x, y], z="top", angle_deg=ang, length_mm=L, radius_mm=r_ * 1.1, color=col)] + under
        cd_ = float(np.linalg.norm(np.array(sc["camera"]["pos_mm"]) - np.array(sc["camera"]["target_mm"])))
        lift = float(mr.uniform(20, 120))
        sc["plate_pose"]["lift_mm"] = min(lift, 0.2 * cd_)
        # Keep the framing: the camera follows the lifted plate.
        for k_ in ("pos_mm", "target_mm"):
            sc["camera"][k_][2] += sc["plate_pose"]["lift_mm"]
        sc["plate_pose"]["tilt_deg"] = [float(mr.normal(0, 4)), float(mr.normal(0, 4))]
        sc["tags"]["hand"] = side
    kb = MODEL.get("key_boost")
    if kb:
        # Stronger key light against the room: real captures are contrasted, with one dominant source.
        f = float(np.exp(mr.uniform(np.log(kb[0]), np.log(kb[1]))))
        for key in ("lamp", "window"):
            if sc.get(key):
                sc[key]["power_w"] *= f
        if not sc.get("lamp") and not sc.get("window") and mr.random() < MODEL.get("add_lamp_p", 0.0):
            la, le, ld = mr.uniform(0, 2 * math.pi), math.radians(mr.uniform(45, 80)), mr.uniform(300, 650)
            sc["lamp"] = dict(pos_mm=[math.cos(la) * math.cos(le) * ld, math.sin(la) * math.cos(le) * ld,
                                      math.sin(le) * ld], size_mm=mr.uniform(30, 160), kelvin=mr.uniform(2700, 5000),
                              power_w=mr.uniform(3, 15) * f, spot=bool(mr.random() < 0.5), spot_deg=mr.uniform(50, 90))
            sc["world"]["strength"] *= mr.uniform(0.25, 0.6)
    lk = MODEL.get("lamp_kelvin")
    if lk:
        # Neutral lamps (golden tints under warm lamps look staged); one draw per scene from the model stream.
        kv = float(mr.uniform(lk[0], lk[1]))
        for key in ("lamp", "window"):
            if sc.get(key):
                sc[key]["kelvin"] = kv
    sl = MODEL.get("soft_light")
    if sl:
        # Even, diffuse light: users make sure the plate is well lit when they scan it. Every lamp becomes a large
        # disk source (no spot cone) placed high above the plate, and the room fill is raised back, so that there is
        # no hot spot and only a gentle falloff across the plate. The irradiance at the plate is kept.
        for key in ("lamp",):
            L = sc.get(key)
            if not L:
                continue
            p0 = np.array(L["pos_mm"], float)
            d0 = float(np.linalg.norm(p0))
            az = math.atan2(p0[1], p0[0])
            el = math.radians(mr.uniform(*sl.get("elev_deg", [55, 85])))
            d = float(mr.uniform(*sl.get("dist_mm", [500, 1000])))
            L["pos_mm"] = [math.cos(az) * math.cos(el) * d, math.sin(az) * math.cos(el) * d, math.sin(el) * d]
            L["size_mm"] = float(mr.uniform(*sl.get("size_mm", [400, 1000])))
            L["spot"] = False
            L["power_w"] *= (d / d0) ** 2
        if sc.get("lamp") or sc.get("window"):
            sc["world"]["strength"] *= float(mr.uniform(*sl.get("fill_mul", [1.5, 2.5])))
    if MODEL.get("material"):
        for k_, v_ in MODEL["material"].items():
            if isinstance(v_, list) and len(v_) == 2:
                sc["material"][k_] = float(mr.uniform(v_[0], v_[1]))
            else:
                sc["material"][k_] = v_
    g = MODEL.get("glare")
    if g and mr.random() < g.get("p", 0.5):
        # Specular glare: a small bright source on the mirror ray of a random point of the field of view.
        cam = sc["camera"]
        pos, tgt = np.array(cam["pos_mm"]), np.array(cam["target_mm"])
        field = sc["tags"].get("field_mm", max(meta["plate_mm"]))
        # q_span: share of the field where the highlight may fall (smaller: on the text block more often).
        qs = g.get("q_span", [1.0, 0.8])
        q = tgt + np.array([mr.uniform(-0.5, 0.5) * qs[0] * field, mr.uniform(-0.5, 0.5) * qs[1] * field, 0.0])
        v = q - pos
        v /= np.linalg.norm(v)
        rdir = v * np.array([1, 1, -1])
        # Near top-down shots the mirror ray runs back to the photographer (phone, head): a source there is hidden.
        # Keep the source at least min_off_deg from the camera direction seen from q (off-specular highlight).
        c = (pos - q) / np.linalg.norm(pos - q)
        amin = math.radians(g.get("min_off_deg", 18) + mr.uniform(0, 12))
        if math.acos(float(np.clip(rdir @ c, -1, 1))) < amin:
            h = rdir - c * (rdir @ c)
            if np.linalg.norm(h) < 1e-3:
                t = mr.uniform(0, 2 * math.pi)
                h = np.array([math.cos(t), math.sin(t), 0.0])
                h -= c * (h @ c)
            h /= np.linalg.norm(h)
            rdir = c * math.cos(amin) + h * math.sin(amin)
            if rdir[2] < 0.3:
                rdir = c * math.cos(amin) - h * math.sin(amin)
        d = mr.uniform(*g.get("dist_mm", [600, 2000]))
        size = float(np.exp(mr.uniform(np.log(g.get("size_mm", [30, 300])[0]), np.log(g.get("size_mm", [30, 300])[1]))))
        power = float(np.exp(mr.uniform(np.log(g.get("power_w", [5, 120])[0]), np.log(g.get("power_w", [5, 120])[1]))))
        power *= (d / 1000) ** 2
        # The highlight peak falls with the square of the roughness (GGX lobe width): scale the power so that rough
        # finishes still show a clipped highlight.
        power *= (max(sc["material"].get("roughness", 0.25), 0.1) / 0.25) ** 2
        gk = float(mr.uniform(2800, 6500))
        if lk:
            gk = float(np.clip(gk, lk[0], lk[1]))
        sc["glints"] = [dict(pos_mm=(q + rdir * d).tolist(), aim_mm=q.tolist(), size_mm=size, power_w=power,
                             kelvin=gk)]
        sc["tags"]["glare"] = True
    gl = MODEL.get("glint")
    if gl and mr.random() < gl.get("p", 0.2):
        # Glints on the letter walls of polished plates (reader error analysis: about one real word in five shows
        # clipped highlights on its strokes). Same soft light, no extra source: the groove walls are made glossy
        # and clean, so they mirror the large lamp or window; the plate face keeps its finish. Drawn last from mr,
        # so the earlier scene draws are unchanged.
        target = float(mr.uniform(*gl.get("groove_rough", [0.2, 0.35])))
        sc["material"]["dirt_rough"] = target - sc["material"].get("roughness", 0.25)
        sc["material"]["dirt"] = sc["material"].get("dirt", 0.5) * float(mr.uniform(*gl.get("dirt_mul", [0.0, 0.3])))
        sc["material"]["groove_bump_mul"] = float(gl.get("groove_bump_mul", 0.15))
        if gl.get("elev_deg") and sc.get("lamp"):
            # Same soft lamp, lower and off-axis, so that one wall of each groove faces it and the opposite wall
            # and the floor stay dark (real glints light one wall only).
            L = sc["lamp"]
            p0 = np.array(L["pos_mm"], float)
            d = float(np.linalg.norm(p0))
            az = math.atan2(p0[1], p0[0])
            el = math.radians(mr.uniform(*gl["elev_deg"]))
            L["pos_mm"] = [math.cos(az) * math.cos(el) * d, math.sin(az) * math.cos(el) * d, math.sin(el) * d]
        sc["tags"]["glint"] = True
    return sc


def model_post(mr, pp, meta=None):
    """Phone-pipeline changes of the model under test, drawn from mr only."""
    if MODEL.get("ev_shift"):
        pp["ev"] = pp["ev"] + float(MODEL["ev_shift"])
    # Extra exposure on seed-word plates (not HODL test plates): real seed-word plates are photographed with a
    # bright, often clipped face around the letters (white laser-marked templates, polished faces).
    ew = MODEL.get("ev_shift_words")
    if ew and meta is not None and any(str(t).upper() != "HODL" for t in meta.get("tokens", [])):
        # ev_shift_words_mul {"blank"|"marker"|"grid": factor}: per plate kind scale of the shift (the draw is kept).
        mul = MODEL.get("ev_shift_words_mul", {}).get(plate_kind(meta), 1.0)
        pp["ev"] = pp["ev"] + float(mr.uniform(ew[0], ew[1])) * mul
    return pp


def plate_kind(meta):
    """Plate kind as used for the per-kind comparison with real plates: marker, grid (printed template) or blank."""
    if meta.get("marker", 0) > 0:
        return "marker"
    return "grid" if meta.get("commercial") else "blank"


def model_template(tr, meta, sc):
    """Template face of printed-template plates (template_face: {"gray": [lo, hi], "rough_add": [lo, hi]}).

    Real templates photograph with a bright face that is rarely clipped (bright diffuse surface rather than a
    specular one). Draws from its own generator tr, only when the key is set and the plate is a template.
    """
    tf = MODEL.get("template_face")
    if not tf or plate_kind(meta) != "grid":
        return sc
    g = float(tr.uniform(*tf["gray"]))
    sc["material"]["base_color"] = [g, g, g * 0.985]
    ra = tf.get("rough_add")
    if ra:
        sc["material"]["roughness"] = min(0.8, sc["material"]["roughness"] + float(tr.uniform(*ra)))
    return sc


def deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            deep_update(d[k], v)
        else:
            d[k] = v


def run(cmd, log=None, env=None):
    if log:
        with open(log, "a") as f:
            return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    return subprocess.run(cmd, env=env).returncode


def label(kdir, meta, sc, image_name, level, seed, k):
    """label.json: ground truth in pixels of the output image."""
    proj = json.load(open(kdir / "proj.json"))
    w, h = Image.open(kdir / image_name).size
    sx, sy = w / proj["res"][0], h / proj["res"][1]
    def px(p):
        return [round(p[0] * sx, 2), round(p[1] * sy, 2)]
    lab = dict(image=image_name, size=[w, h], seed=seed, index=k,
               words=meta["words"], tokens=meta["tokens"], variant=meta["variant"], n_words=meta["n_words"],
               letters=[dict(char=L["char"], word=L["word"], kind=L["kind"], quad=[px(q) for q in L["quad"]])
                        for L in proj["letters"]],
               plate_outline=[px(p) for e in range(4) for p in proj["outline"][e::4][::4]],   # 200 points, clockwise
               plate=dict(plate_mm=meta["plate_mm"], thickness_mm=meta["thickness_mm"],
                          cap_height_mm=meta["cap_height_mm"], marker=meta["marker"], commercial=meta["commercial"],
                          font=Path(meta["font"]).name, base_depth_mm=meta["base_depth_mm"]),
               material=sc["material"]["kind"], camera=sc["camera"], camera_profile=level)
    (kdir / "label.json").write_text(json.dumps(lab, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_dir")
    ap.add_argument("--config", default=str(HERE / "config" / "default.json"),
                    help="run settings and model keys (default: config/default.json)")
    ap.add_argument("--assets", required=True, help="asset folder written by fetch_assets.py")
    ap.add_argument("--fonts", required=True, help="font folder written by fetch_assets.py fonts")
    ap.add_argument("--blender", default="blender", help="Blender executable (the version of the README)")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default=os.environ.get("CYCLES_DEVICE", "OPTIX"),
                    help="Cycles device: OPTIX, CUDA, HIP, ONEAPI, METAL or CPU")
    ap.add_argument("--threads", type=int, default=4, help="Blender CPU threads (scene building, CPU renders)")
    ap.add_argument("--samples", type=int, default=None, help="Cycles samples (default: from the config)")
    ap.add_argument("--res-scale", type=float, default=1.0,
                    help="scale of the render resolution (smoke tests only: the camera model expects full size)")
    ap.add_argument("--entropy", default="seeded",
                    help="seed entropy of the test seeds: seeded (from --seed and k, reproducible), random "
                         "(os.urandom), or a file with one hex entropy per scene index")
    ap.add_argument("--keep", action="store_true", help="keep the plate maps and the linear radiance")
    ap.add_argument("--plates-only", action="store_true", help="stop after plate.json, scene.json and post.json")
    a = ap.parse_args()
    global ASSETS, MODEL, CLOSEUP, SEEDSIGNER
    cfg = json.loads(Path(a.config).read_text())
    MODEL = cfg.get("model", {})
    mode = cfg.get("mode", "seedsigner")
    CLOSEUP, SEEDSIGNER = mode == "closeup", mode == "seedsigner"
    samples = a.samples or cfg.get("samples", 128)
    ASSETS = Path(a.assets).resolve()
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    model_file = out / "model.json"
    model_file.write_text(json.dumps(MODEL, indent=1))
    ents = Path(a.entropy).read_text().split() if a.entropy not in ("seeded", "random") else []
    env = dict(os.environ, CYCLES_DEVICE=a.device)
    sys.path.insert(0, str(HERE / "camera"))
    import model as camera_model   # noqa: E402
    for k in range(a.start, a.start + a.n):
        r = np.random.default_rng([a.seed, k])
        kdir = out / f"k{k:02d}"
        kdir.mkdir(exist_ok=True)
        t0 = time.time()
        try:
            pa = ["--seed-int", str(int(r.integers(1 << 30)))]
            pa += ["--variant", "full" if k % 2 == 0 else "short4"]
            if r.random() < cfg.get("marker_prob", 0.0):
                pa += ["--marker", f"{r.uniform(0.7, 1.0):.2f}"]
            if r.random() < cfg.get("text_prob", 0.0):
                pa += ["--text", "HODL", "--variant", "short4"]
            if ents:
                pa += ["--entropy-hex", ents[k]]
            elif a.entropy == "seeded":
                pa += ["--entropy-hex", hashlib.sha256(f"metal-plates:{a.seed}:{k}".encode()).hexdigest()]
            pa += ["--model", str(model_file), "--fonts", str(Path(a.fonts).resolve())]
            if run([sys.executable, str(HERE / "plate_gen.py"), str(kdir)] + pa) != 0:
                raise RuntimeError("plate_gen.py failed")
            meta = json.load(open(kdir / "plate.json"))
            sc = sample_scene(r, meta, kdir, samples)
            if CLOSEUP:
                sc = closeup_camera(r, meta, sc)
            if SEEDSIGNER:
                sc = seedsigner_camera(r, meta, sc)
            # Model hooks draw from their own generator: the main stream does not depend on the model keys.
            mr = np.random.default_rng([a.seed, k, 7919])
            sc = model_scene(mr, meta, sc)
            sc = model_template(np.random.default_rng([a.seed, k, 7937]), meta, sc)
            if MODEL.get("scene"):
                deep_update(sc, MODEL["scene"])
            if a.res_scale != 1.0:
                sc["res"] = [max(16, round(v * a.res_scale)) for v in sc["res"]]
            tdir = sc["table"].get("tex_dir")
            if tdir and not (Path(tdir) / "diff.jpg").exists():
                raise RuntimeError(f"table texture {Path(tdir).name} missing: run fetch_assets.py textures --all")
            missing = [p for p in sc.get("props") or [] if not Path(p["path"]).exists()]
            if missing:
                print(f"{kdir.name}: props not fetched, left out:", [Path(p["path"]).stem for p in missing])
                sc["props"] = [p for p in sc["props"] if p not in missing]
            (kdir / "scene.json").write_text(json.dumps(sc, indent=1))
            pp = sample_post(r, k)
            pp = model_post(mr, pp, meta)
            if MODEL.get("post"):
                deep_update(pp, MODEL["post"])
            (kdir / "post.json").write_text(json.dumps(pp, indent=1))
            if a.plates_only:
                print(f"PLATE_DONE {kdir.name}", flush=True)
                continue
            rc = run([a.blender, "-b", "--factory-startup", "-t", str(a.threads), "-P", str(HERE / "scene.py"), "--",
                      str(kdir / "scene.json")], log=kdir / "render.log", env=env)
            if rc != 0 or not (kdir / "radiance.npy").exists() or "Traceback" in (kdir / "render.log").read_text():
                raise RuntimeError("render failed, see " + str(kdir / "render.log"))
            if run([sys.executable, str(HERE / "post.py"), str(kdir / "radiance.npy"), str(kdir / "img.jpg"),
                    str(kdir / "post.json")]) != 0:
                raise RuntimeError("post.py failed")
            level, image_name = None, "img.jpg"
            if SEEDSIGNER:
                lvl = cfg.get("camera_level", "mixed")
                level = lvl if lvl != "mixed" else str(r.choice(["good", "median", "median", "poor"]))
                img, rep = camera_model.as_seedsigner(Image.open(kdir / "img.jpg"),
                                                      camera_model.load_profile(level=level),
                                                      seed=int(r.integers(1 << 30)))
                img.save(kdir / "img_ss.png")
                (kdir / "img_ss.json").write_text(json.dumps(rep, indent=1))
                image_name = "img_ss.png"
            if (kdir / "radiance.npy.proj.json").exists():
                (kdir / "radiance.npy.proj.json").rename(kdir / "proj.json")
            if not a.keep:
                for f in ("radiance.npy", "mesh.npy", "maps.npy", "maps2.npy", "sd.npy"):
                    (kdir / f).unlink(missing_ok=True)
            label(kdir, meta, sc, image_name, level, a.seed, k)
            print(f"SCENE_DONE {kdir.name} {time.time() - t0:.0f}s", flush=True)
        except Exception as e:
            print(f"SCENE_FAIL {kdir.name} {e}", flush=True)
    print("RUN_DONE", out, flush=True)


if __name__ == "__main__":
    main()
