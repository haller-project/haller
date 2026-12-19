"""Blender scene of a stamped metal seed plate photographed with a phone (run inside Blender, background mode).

    blender -b --factory-startup -P scene.py -- scene.json

Environment: CYCLES_DEVICE = OPTIX (default), CUDA, HIP, ONEAPI, METAL or CPU; MP_PACK = 1 (default) packs the plate
maps into the scene; MP_GPU_LOCK = optional path of a lock file taken around the render only (several workers
sharing one GPU build their scenes in parallel and render one at a time).

scene.json (written by generate.py):
  plate_dir   : folder from plate_gen.py (mesh.npy, maps.npy, plate.json)
  out         : output .npy (float16 H x W x 3 linear scene radiance)
  res         : [w, h]; samples; denoise (bool)
  material    : {kind, base_color, roughness, aniso, aniso_rot, brush_amp, brush_scale, dirt, bump_scale,
                 edge_color}
  plate_pose  : {x_mm, y_mm, rot_deg, tilt_deg [rx, ry], lift_mm}
  table       : {tex_dir, scale_m, rot_deg, tint, roughness_mul} or {color, roughness}
  world       : {hdri, rot_deg, strength, tint}
  lamp        : null or {pos_mm [x,y,z], size_mm, kelvin, power_w, spot: bool}
  occluder    : null or {offset_mm [x,y,z] relative to the camera, size_mm [w,h], torso: bool}
  camera      : {pos_mm [x,y,z], target_mm [x,y,z], roll_deg, sensor_mm, focal_mm, fstop, focus_err_mm}

Units: millimetres in the parameters, metres in Blender. Plate frame: x right, y down the plate (image rows),
z up out of the plate; Blender frame: (x, -y, z). The table top is at z = 0, the plate rests on it.
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

S = 1e-3


def P(p):
    return Vector((p[0] * S, -p[1] * S, p[2] * S))


def setup_render(cfg):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    dev = os.environ.get("CYCLES_DEVICE", "OPTIX")
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "NONE" if dev == "CPU" else dev
    prefs.refresh_devices()
    for d in prefs.devices:
        d.use = d.type == dev
    sc.cycles.device = "CPU" if dev == "CPU" else "GPU"
    w, h = cfg["res"]
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
    c = sc.cycles
    c.samples = cfg.get("samples", 512)
    c.use_adaptive_sampling = True
    c.adaptive_threshold = cfg.get("adaptive", 0.01)
    c.use_denoising = bool(cfg.get("denoise", False))
    if c.use_denoising:
        c.denoiser = "OPTIX" if dev == "OPTIX" else "OPENIMAGEDENOISE"
        c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.tile_size = 2048
    c.max_bounces = 8
    c.glossy_bounces = 6
    c.diffuse_bounces = 3
    c.transmission_bounces = 2
    c.sample_clamp_indirect = 2.0    # no fireflies in the grooves
    c.sample_clamp_direct = 30.0
    c.blur_glossy = 1.0
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.render.film_transparent = False
    sc.render.filter_size = 1.2
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.render.image_settings.exr_codec = "NONE"
    return sc


def image_from_array(name, arr):
    """RGBA float array (rows top->bottom) -> non-colour Blender image.

    Colour space and alpha mode are set before the pixels: changing them afterwards regenerates a generated
    image and silently discards the pixel data (every map read as 0, alpha as 1).
    """
    h, w = arr.shape[:2]
    im = bpy.data.images.new(name, w, h, alpha=True, float_buffer=True, is_data=True)
    im.colorspace_settings.name = "Non-Color"
    im.alpha_mode = "CHANNEL_PACKED"
    a = np.ascontiguousarray(arr[::-1].astype(np.float32)).reshape(-1)
    im.pixels.foreach_set(a)
    im.update()
    if os.environ.get("MP_PACK", "1") == "1":
        im.pack()
    return im


def build_plate(pdir, meta):
    hm = np.load(os.path.join(pdir, "mesh.npy"))
    ppm = meta["mesh_ppm"]
    Wmm, Hmm = meta["plate_mm"]
    ny, nx = hm.shape
    valid = ~np.isnan(hm)
    idx = -np.ones(hm.shape, np.int64)
    idx[valid] = np.arange(valid.sum())
    jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
    xs = (jj[valid] + 0.5) / ppm
    ys = (ii[valid] + 0.5) / ppm
    # Snap boundary vertices onto the exact outline (signed distance, mm, positive inside) for a clean edge.
    sd = np.load(os.path.join(pdir, "sd.npy"))
    gy, gx = np.gradient(sd, 1 / ppm)
    inv = ~valid
    border = valid & (np.roll(inv, 1, 0) | np.roll(inv, -1, 0) | np.roll(inv, 1, 1) | np.roll(inv, -1, 1))
    gn = np.hypot(gx, gy) + 1e-9
    mv_x = np.where(border, -sd * gx / gn, 0)[valid]
    mv_y = np.where(border, -sd * gy / gn, 0)[valid]
    xs = xs + mv_x
    ys = ys + mv_y
    zs = hm[valid]
    nv = len(xs)
    T = meta["thickness_mm"]
    top = np.stack([xs * S, -ys * S, zs * S], -1)
    bot = np.stack([xs * S, -ys * S, (zs - T) * S], -1)
    verts = np.concatenate([top, bot]).astype(np.float32)
    q = valid[:-1, :-1] & valid[1:, :-1] & valid[1:, 1:] & valid[:-1, 1:]
    a = idx[:-1, :-1][q]
    b = idx[1:, :-1][q]
    c = idx[1:, 1:][q]
    d = idx[:-1, 1:][q]
    ftop = np.stack([a, b, c, d], -1)            # counter-clockwise seen from +z (y flipped)
    fbot = ftop[:, ::-1] + nv                    # bottom: same cells, reversed winding
    # Side walls along boundary edges (edges used by a single top face), vertical between top and bottom.
    e = np.concatenate([ftop[:, [0, 1]], ftop[:, [1, 2]], ftop[:, [2, 3]], ftop[:, [3, 0]]])
    key = np.minimum(e[:, 0], e[:, 1]) * (2 * nv) + np.maximum(e[:, 0], e[:, 1])
    uniq, cnt = np.unique(key, return_counts=True)
    bset = uniq[cnt == 1]
    be = e[np.isin(key, bset)]
    # Walls get their own copies of the rim vertices: smooth-shaded around the outline (no sparkle from the
    # staircase of the grid), with a hard edge to the top and bottom faces.
    rim = np.unique(be)
    remap = np.full(nv, -1, np.int64)
    remap[rim] = np.arange(len(rim))
    base = 2 * nv
    verts = np.concatenate([verts, top[rim], bot[rim]]).astype(np.float32)
    rt, rb = base + remap[be], base + len(rim) + remap[be]
    fside = np.stack([rt[:, 1], rt[:, 0], rb[:, 0], rb[:, 1]], -1)
    faces = np.concatenate([ftop, fbot, fside])
    mat_idx = np.concatenate([np.zeros(len(ftop)), np.ones(len(fbot) + len(fside))]).astype(np.int32)
    me = bpy.data.meshes.new("plate")
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.reshape(-1))
    nf = len(faces)
    me.loops.add(nf * 4)
    me.loops.foreach_set("vertex_index", faces.reshape(-1).astype(np.int32))
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", (np.arange(nf) * 4).astype(np.int32))
    me.polygons.foreach_set("material_index", mat_idx)
    me.update(calc_edges=True)
    uv = me.uv_layers.new(name="UVMap")
    vx = np.concatenate([xs, xs, xs[rim], xs[rim]])
    vy = np.concatenate([ys, ys, ys[rim], ys[rim]])
    lv = faces.reshape(-1)
    u = (vx / Wmm)[lv]
    v = (1 - vy / Hmm)[lv]
    uv.data.foreach_set("uv", np.stack([u, v], -1).astype(np.float32).reshape(-1))
    me.validate()
    me.shade_smooth()
    # Sharp edges between the top surface and the walls (walls flat-shaded).

    ob = bpy.data.objects.new("plate", me)
    bpy.context.collection.objects.link(ob)
    return ob


def node(nt, kind, loc=(0, 0), **kw):
    n = nt.nodes.new(kind)
    n.location = loc
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def plate_material(meta, mcfg, pdir):
    maps = np.load(os.path.join(pdir, "maps.npy")).astype(np.float32)
    img = image_from_array("plate_maps", maps)
    # The 4th channel goes through a separate image: the alpha output of a float image texture is not reliable
    # as data in Cycles (it read as 1 everywhere).
    img_a = image_from_array("plate_maps_a", np.repeat(maps[..., 3:4], 4, -1))
    m = bpy.data.materials.new("steel")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    L = nt.links.new
    out = node(nt, "ShaderNodeOutputMaterial", (1400, 0))
    tc = node(nt, "ShaderNodeTexCoord", (-1400, 0))
    tex = node(nt, "ShaderNodeTexImage", (-1100, 200), image=img, interpolation="Cubic")
    a1 = node(nt, "ShaderNodeTexImage", (-1100, 0), interpolation="Linear", image=img_a)
    L(tc.outputs["UV"], tex.inputs["Vector"])
    L(tc.outputs["UV"], a1.inputs["Vector"])
    sep = node(nt, "ShaderNodeSeparateColor", (-800, 200))
    L(tex.outputs["Color"], sep.inputs["Color"])
    # Brushing: anisotropic noise in plate coordinates, streaks along the brush direction (UV u axis rotated).
    rot = math.radians(mcfg.get("aniso_rot", 0.0))
    # Brushing is not ruler-straight: the brush coordinates are warped by a low-frequency noise.
    wn = node(nt, "ShaderNodeTexNoise", (-1400, -300))
    wn.inputs["Scale"].default_value = 25.0
    L(tc.outputs["Object"], wn.inputs["Vector"])
    wv = node(nt, "ShaderNodeVectorMath", (-1250, -300), operation="MULTIPLY_ADD")
    L(wn.outputs["Color"], wv.inputs[0])
    wv.inputs[1].default_value = (0.0, mcfg.get("brush_warp", 0.0015), 0.0)
    L(tc.outputs["Object"], wv.inputs[2])
    mp = node(nt, "ShaderNodeMapping", (-1100, -300))
    L(wv.outputs["Vector"], mp.inputs["Vector"])
    mp.inputs["Rotation"].default_value = (0, 0, rot)
    bs = mcfg.get("brush_scale", 1.0)
    mp.inputs["Scale"].default_value = (6.0 * bs, 2500.0 * bs, 1.0)
    nz = node(nt, "ShaderNodeTexNoise", (-850, -300))
    nz.inputs["Scale"].default_value = 1.0
    nz.inputs["Detail"].default_value = 6.0
    nz.inputs["Roughness"].default_value = 0.65
    L(mp.outputs["Vector"], nz.inputs["Vector"])
    mp2 = node(nt, "ShaderNodeMapping", (-1100, -600))
    L(wv.outputs["Vector"], mp2.inputs["Vector"])
    mp2.inputs["Rotation"].default_value = (0, 0, rot)
    mp2.inputs["Scale"].default_value = (40.0 * bs, 9000.0 * bs, 1.0)
    nz2 = node(nt, "ShaderNodeTexNoise", (-850, -600))
    nz2.inputs["Scale"].default_value = 1.0
    nz2.inputs["Detail"].default_value = 3.0
    L(mp2.outputs["Vector"], nz2.inputs["Vector"])
    # Large-scale blotchy variation (mill finish unevenness, handling).
    nz3 = node(nt, "ShaderNodeTexNoise", (-850, -900))
    nz3.inputs["Scale"].default_value = 30.0
    nz3.inputs["Detail"].default_value = 4.0
    L(tc.outputs["Object"], nz3.inputs["Vector"])
    # Roughness = base + map.G + brush noise + blotches.
    def math_node(op, a_, b_, loc):
        n = node(nt, "ShaderNodeMath", loc, operation=op)
        for i, v in enumerate((a_, b_)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L(v, n.inputs[i])
        return n.outputs[0]
    ba = mcfg.get("brush_amp", 0.15)
    maps2 = np.load(os.path.join(pdir, "maps2.npy")).astype(np.float32)
    a2 = node(nt, "ShaderNodeTexImage", (-1100, 700), interpolation="Linear",
              image=image_from_array("plate_maps2_a", np.repeat(maps2[..., 3:4], 4, -1)))
    L(tc.outputs["UV"], a2.inputs["Vector"])
    tex2 = node(nt, "ShaderNodeTexImage", (-1100, 500), image=image_from_array("plate_maps2", maps2),
                interpolation="Linear")
    L(tc.outputs["UV"], tex2.inputs["Vector"])
    sep2 = node(nt, "ShaderNodeSeparateColor", (-800, 500))
    L(tex2.outputs["Color"], sep2.inputs["Color"])
    # The flat of the punch irons the brushed grain around each letter: brushing weaker there.
    keep = math_node("MULTIPLY", sep2.outputs["Red"], -mcfg.get("halo", 0.7), (-700, -100))
    keep = math_node("ADD", keep, 1.0, (-600, -100))
    # No brushing at all inside the grooves (the punch face replaced it).
    nog = math_node("SUBTRACT", 1.0, a1.outputs["Color"], (-700, 0))
    keep = math_node("MULTIPLY", keep, nog, (-550, -100))
    r1 = math_node("SUBTRACT", nz.outputs["Fac"], 0.5, (-600, -300))
    r1 = math_node("MULTIPLY", r1, ba, (-450, -300))
    r1 = math_node("MULTIPLY", r1, keep, (-400, -300))
    # Brushing strength modulated by the 30-unit blotch noise (brush_mod 1: full modulation; 0: none). At low
    # resolution a strong modulation looks like cloud-like reflections.
    bm = mcfg.get("brush_mod", 1.0)
    mod = math_node("ADD", math_node("MULTIPLY", math_node("SUBTRACT", math_node("MULTIPLY", nz3.outputs["Fac"], 2.0,
                                                                                 (-650, -800)), 1.0, (-600, -800)),
                                     bm, (-550, -800)), 1.0, (-500, -800))
    r1 = math_node("MULTIPLY", r1, mod, (-350, -300))
    r2 = math_node("SUBTRACT", nz2.outputs["Fac"], 0.5, (-600, -600))
    r2 = math_node("MULTIPLY", r2, ba * 0.7, (-450, -600))
    r2 = math_node("MULTIPLY", r2, keep, (-400, -600))
    r3 = math_node("SUBTRACT", nz3.outputs["Fac"], 0.5, (-600, -900))
    r3 = math_node("MULTIPLY", r3, mcfg.get("blotch", 0.08), (-450, -900))
    rr = math_node("ADD", r1, r2, (-300, -400))
    rr = math_node("ADD", rr, r3, (-200, -500))
    rr = math_node("ADD", rr, sep.outputs["Green"], (-100, -400))
    rr = math_node("ADD", rr, mcfg["roughness"], (0, -400))
    gd = math_node("MULTIPLY", a1.outputs["Color"], mcfg.get("dirt_rough", 0.25), (-100, -200))
    rsum = math_node("ADD", rr, gd, (100, -400))
    rr = node(nt, "ShaderNodeClamp", (250, -400))
    L(rsum, rr.inputs["Value"])
    rr.inputs["Min"].default_value = 0.03
    rr.inputs["Max"].default_value = 0.9
    # Bump: fine map height (mm) and brushing relief.
    hb = math_node("MULTIPLY", sep.outputs["Red"], 1e-3 * mcfg.get("bump_scale", 1.0), (-500, 500))
    if "groove_bump_mul" in mcfg:
        # Smoother groove walls (glint key): the fine relief inside the grooves is scaled down, so a glossy wall
        # gives one continuous highlight instead of a granular sparkle.
        gk = math_node("MULTIPLY", a1.outputs["Color"], 1.0 - mcfg["groove_bump_mul"], (-650, 600))
        hb = math_node("MULTIPLY", hb, math_node("SUBTRACT", 1.0, gk, (-550, 600)), (-450, 550))
    bump1 = node(nt, "ShaderNodeBump", (-200, 500))
    bump1.inputs["Distance"].default_value = 1.0
    bump1.inputs["Strength"].default_value = 1.0
    L(hb, bump1.inputs["Height"])
    hb2 = math_node("MULTIPLY", nz2.outputs["Fac"], 2e-6 * mcfg.get("brush_relief", 1.0), (-500, 700))
    hb2 = math_node("MULTIPLY", hb2, keep, (-450, 700))
    bump2 = node(nt, "ShaderNodeBump", (0, 600))
    bump2.inputs["Distance"].default_value = 1.0
    bump2.inputs["Strength"].default_value = 1.0
    L(hb2, bump2.inputs["Height"])
    L(bump1.outputs["Normal"], bump2.inputs["Normal"])
    tan = node(nt, "ShaderNodeTangent", (-200, 300), direction_type="UV_MAP")
    tan.uv_map = "UVMap"
    # Base colour darkened in grooves by dirt/oxide (map alpha).
    bc = node(nt, "ShaderNodeMix", (200, 300), data_type="RGBA", blend_type="MULTIPLY")
    bc.inputs["A"].default_value = (*mcfg["base_color"], 1)
    bc.inputs["B"].default_value = (*mcfg.get("dirt_color", (0.35, 0.33, 0.3)), 1)
    fac = math_node("MULTIPLY", a1.outputs["Color"], mcfg.get("dirt", 0.5), (0, 150))
    fac = math_node("ADD", fac, math_node("MULTIPLY", sep2.outputs["Green"], mcfg.get("smudge_dark", 0.25),
                                          (0, 250)), (100, 200))
    L(fac, bc.inputs["Factor"])
    # Dark streaks along the brushing / rolling direction (oxide and grime caught in the grain): a base-colour
    # change, visible whatever the reflection (tuning references: mill and brushed sheets).
    mpS = node(nt, "ShaderNodeMapping", (-1100, -1200))
    L(wv.outputs["Vector"], mpS.inputs["Vector"])
    mpS.inputs["Rotation"].default_value = (0, 0, rot)
    mpS.inputs["Scale"].default_value = (mcfg.get("streak_len", 30.0), mcfg.get("streak_den", 1500.0), 1.0)
    nzS = node(nt, "ShaderNodeTexNoise", (-850, -1200))
    nzS.inputs["Scale"].default_value = 1.0
    nzS.inputs["Detail"].default_value = 3.0
    L(mpS.outputs["Vector"], nzS.inputs["Vector"])
    st = math_node("SUBTRACT", nzS.outputs["Fac"], 0.5, (-600, -1200))
    st = math_node("MULTIPLY", st, 4.0, (-500, -1200))
    stc = node(nt, "ShaderNodeClamp", (-400, -1200))
    L(st, stc.inputs["Value"])
    stc.inputs["Min"].default_value = 0.0
    stc.inputs["Max"].default_value = 1.0
    sk = math_node("MULTIPLY", stc.outputs[0], -mcfg.get("streak_amp", 0.0), (-300, -1200))
    sk = math_node("ADD", sk, 1.0, (-200, -1200))
    sk = math_node("MULTIPLY", sk, keep if mcfg.get("streak_in_grooves", False) else nog, (-100, -1200))
    sk = math_node("ADD", sk, math_node("MULTIPLY", a1.outputs["Color"], 1.0, (-100, -1300)), (0, -1200))
    # Fine isotropic grain (mill finish, pitting, spangle): albedo speckle at 0.1-0.3 mm.
    gn = node(nt, "ShaderNodeTexNoise", (-850, -1500))
    gn.inputs["Scale"].default_value = mcfg.get("grain_scale", 6000.0)
    gn.inputs["Detail"].default_value = 2.0
    gn.inputs["Roughness"].default_value = 0.7
    L(tc.outputs["Object"], gn.inputs["Vector"])
    gr = math_node("SUBTRACT", gn.outputs["Fac"], 0.5, (-600, -1500))
    gr = math_node("MULTIPLY", gr, 2.0 * mcfg.get("grain_amp", 0.0), (-500, -1500))
    # Grain strength varies over the plate (not a uniform speckle): modulated by a 3-10 mm noise.
    gm = node(nt, "ShaderNodeTexNoise", (-850, -1700))
    gm.inputs["Scale"].default_value = 150.0
    gm.inputs["Detail"].default_value = 1.0
    L(tc.outputs["Object"], gm.inputs["Vector"])
    gr = math_node("MULTIPLY", gr, math_node("MULTIPLY", gm.outputs["Fac"], 2.0, (-650, -1700)), (-450, -1550))
    gr = math_node("ADD", gr, 1.0, (-400, -1500))
    sk = math_node("MULTIPLY", sk, gr, (100, -1300))
    bc2 = node(nt, "ShaderNodeMix", (350, 300), data_type="RGBA", blend_type="MULTIPLY")
    bc2.inputs["Factor"].default_value = 1.0
    L(bc.outputs["Result"], bc2.inputs["A"])
    L(sk, bc2.inputs["B"])
    bsdf = node(nt, "ShaderNodeBsdfPrincipled", (500, 100))
    bsdf.inputs["Metallic"].default_value = 1.0
    L(bc2.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Specular Tint"].default_value = (*mcfg.get("edge_color", (1, 1, 1)), 1)
    L(rr.outputs[0], bsdf.inputs["Roughness"])
    bsdf.inputs["Anisotropic"].default_value = mcfg.get("aniso", 0.5)
    bsdf.inputs["Anisotropic Rotation"].default_value = (mcfg.get("aniso_rot", 0.0) / 360.0) % 1.0
    L(tan.outputs["Tangent"], bsdf.inputs["Tangent"])
    L(bump2.outputs["Normal"], bsdf.inputs["Normal"])
    # Marker paint (map blue): dark satin dielectric.
    paint = node(nt, "ShaderNodeBsdfPrincipled", (500, -400))
    paint.inputs["Base Color"].default_value = (*mcfg.get("marker_color", (0.012, 0.012, 0.014)), 1)
    paint.inputs["Roughness"].default_value = mcfg.get("marker_rough", 0.35)
    L(bump1.outputs["Normal"], paint.inputs["Normal"])
    mix = node(nt, "ShaderNodeMixShader", (900, 0))
    L(sep.outputs["Blue"], mix.inputs["Fac"])
    L(bsdf.outputs[0], mix.inputs[1])
    L(paint.outputs[0], mix.inputs[2])
    # Dust specks and lint (maps2 alpha): rough light-grey diffuse particles on top.
    dust = node(nt, "ShaderNodeBsdfPrincipled", (900, -400))
    dust.inputs["Base Color"].default_value = (*mcfg.get("dust_color", (0.55, 0.55, 0.53)), 1)
    dust.inputs["Roughness"].default_value = 0.9
    mix2 = node(nt, "ShaderNodeMixShader", (1150, 0))
    L(a2.outputs["Color"], mix2.inputs["Fac"])
    L(mix.outputs[0], mix2.inputs[1])
    L(dust.outputs[0], mix2.inputs[2])
    L(mix2.outputs[0] if not mcfg.get("debug_no_dust") else mix.outputs[0], out.inputs["Surface"])
    # Side walls (sheared edge): rougher, isotropic.
    m2 = bpy.data.materials.new("steel_edge")
    m2.use_nodes = True
    p2 = m2.node_tree.nodes["Principled BSDF"]
    p2.inputs["Base Color"].default_value = (*[c * 0.9 for c in mcfg["base_color"]], 1)
    p2.inputs["Metallic"].default_value = 1.0
    p2.inputs["Roughness"].default_value = min(0.85, mcfg["roughness"] + 0.35)
    return m, m2


def table_material(tcfg):
    m = bpy.data.materials.new("table")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    L = nt.links.new
    if "tex_dir" in tcfg:
        tc = node(nt, "ShaderNodeTexCoord", (-1200, 0))
        mp = node(nt, "ShaderNodeMapping", (-1000, 0))
        L(tc.outputs["Object"], mp.inputs["Vector"])
        s = 1.0 / tcfg["scale_m"]
        mp.inputs["Scale"].default_value = (s, s, s)
        mp.inputs["Rotation"].default_value = (0, 0, math.radians(tcfg.get("rot_deg", 0)))
        mp.inputs["Location"].default_value = (tcfg.get("off", [0, 0])[0], tcfg.get("off", [0, 0])[1], 0)
        def img(name, noncolor):
            path = os.path.join(tcfg["tex_dir"], name)
            if not os.path.exists(path):
                return None
            t = node(nt, "ShaderNodeTexImage", (-700, 0))
            t.image = bpy.data.images.load(path)
            if noncolor:
                t.image.colorspace_settings.name = "Non-Color"
            L(mp.outputs["Vector"], t.inputs["Vector"])
            return t
        d = img("diff.jpg", False)
        if d:
            hsv = node(nt, "ShaderNodeHueSaturation", (-300, 200))
            hsv.inputs["Value"].default_value = tcfg.get("value", 1.0)
            hsv.inputs["Saturation"].default_value = tcfg.get("sat", 1.0)
            L(d.outputs["Color"], hsv.inputs["Color"])
            L(hsv.outputs["Color"], p.inputs["Base Color"])
        r = img("rough.jpg", True)
        if r:
            mm = node(nt, "ShaderNodeMath", (-300, -100), operation="MULTIPLY")
            mm.inputs[1].default_value = tcfg.get("roughness_mul", 1.0)
            L(r.outputs["Color"], mm.inputs[0])
            L(mm.outputs[0], p.inputs["Roughness"])
        n = img("nor.jpg", True)
        if n:
            nm = node(nt, "ShaderNodeNormalMap", (-300, -400))
            nm.inputs["Strength"].default_value = tcfg.get("normal_strength", 1.0)
            L(n.outputs["Color"], nm.inputs["Color"])
            L(nm.outputs["Normal"], p.inputs["Normal"])
    else:
        p.inputs["Base Color"].default_value = (*tcfg["color"], 1)
        p.inputs["Roughness"].default_value = tcfg.get("roughness", 0.6)
    return m


def world(wcfg):
    w = bpy.data.worlds.new("w")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    tc = node(nt, "ShaderNodeTexCoord", (-900, 0))
    mp = node(nt, "ShaderNodeMapping", (-700, 0))
    mp.inputs["Rotation"].default_value = (0, 0, math.radians(wcfg.get("rot_deg", 0)))
    env = node(nt, "ShaderNodeTexEnvironment", (-400, 0))
    env.image = bpy.data.images.load(wcfg["hdri"])
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    mx = node(nt, "ShaderNodeMix", (-150, 0), data_type="RGBA", blend_type="MULTIPLY")
    mx.inputs["Factor"].default_value = 1.0
    mx.inputs["B"].default_value = (*wcfg.get("tint", (1, 1, 1)), 1)
    nt.links.new(env.outputs["Color"], mx.inputs["A"])
    nt.links.new(mx.outputs["Result"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = wcfg.get("strength", 1.0)


def blackbody_color(k):
    """Approximate linear sRGB of a blackbody (normalised), for lamp colour."""
    t = k / 100.0
    r = 255 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255 if t >= 66 else (0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    c = [min(max(v, 0), 255) / 255 for v in (r, g, b)]
    c = [((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92 for v in c]
    m = max(c)
    return [v / m for v in c]


def add_prop(pr):
    """Import a CC0 glTF prop, lay it on its flattest side on the table at pos_mm, rotated rot_deg about z."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=pr["path"])
    obs = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in obs if o.type == "MESH"]
    root = bpy.data.objects.new("prop_root", None)
    bpy.context.collection.objects.link(root)
    for o in obs:
        if o.parent is None:
            o.parent = root
    bpy.context.view_layer.update()
    def bbox():
        pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
        lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
        hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
        return lo, hi
    lo, hi = bbox()
    d = hi - lo
    small = min(range(3), key=lambda i: d[i])
    if small == 0:
        root.rotation_euler = Euler((0, math.radians(90), 0))
    elif small == 1:
        root.rotation_euler = Euler((math.radians(90), 0, 0))
    bpy.context.view_layer.update()
    root.rotation_euler.rotate(Euler((0, 0, math.radians(pr.get("rot_deg", 0)))))
    bpy.context.view_layer.update()
    lo, hi = bbox()
    c = (lo + hi) / 2
    tgt = P(pr["pos_mm"])
    root.location += Vector((tgt.x - c.x, tgt.y - c.y, -lo.z))
    bpy.context.view_layer.update()


def export_projection(cfg, sc, cam, plate, meta):
    """Writes <out>.proj.json: per-letter quad and bbox in image pixels (x right, y down) and points sampled along
    the plate outline, for crop extraction. Plate frame points use the top surface (z = 0 in object space)."""
    from bpy_extras.object_utils import world_to_camera_view
    bpy.context.view_layer.update()
    w, h = cfg["res"]
    M = plate.matrix_world

    def px(x_mm, y_mm):
        v = world_to_camera_view(sc, cam, M @ Vector((x_mm * S, -y_mm * S, 0.0)))
        return [v.x * w, (1 - v.y) * h, v.z]

    letters = []
    for L in meta["letters"]:
        x0, y0, x1, y1 = L["bbox_mm"]
        q = [px(x0, y0), px(x1, y0), px(x1, y1), px(x0, y1)]
        xs, ys = [c[0] for c in q], [c[1] for c in q]
        letters.append(dict(char=L["char"], word=L["word"], kind=L["kind"], quad=[c[:2] for c in q],
                            bbox=[min(xs), min(ys), max(xs), max(ys)], depth=min(c[2] for c in q)))
    Wmm, Hmm = meta["plate_mm"]
    outline = []
    n = 200
    for k in range(n):
        t = k / n
        for (x, y) in ((t * Wmm, 0.0), (Wmm, t * Hmm), ((1 - t) * Wmm, Hmm), (0.0, (1 - t) * Hmm)):
            outline.append(px(x, y)[:2])
    centre = px(Wmm / 2, Hmm / 2)[:2]
    json.dump(dict(res=[w, h], letters=letters, outline=outline, centre=centre),
              open(cfg["out"] + ".proj.json", "w"))


def add_fingers(fingers, plate):
    """Fingers holding the plate at its margins (SeedSigner captures are often hand-held): elongated ellipsoids with a
    skin material, parented to the plate. Each finger: pos_mm [x, y] on the plate (plate frame, y down), z: 'top'
    (thumb resting on the face) or 'under', angle_deg of its axis in the plate plane, length_mm, radius_mm, color."""
    if not fingers:
        return
    skin = bpy.data.materials.new("skin")
    skin.use_nodes = True
    pb = skin.node_tree.nodes["Principled BSDF"]
    pb.inputs["Roughness"].default_value = 0.5
    pb.inputs["Subsurface Weight"].default_value = 0.6
    pb.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.2)
    pb.inputs["Subsurface Scale"].default_value = 0.004
    pb.inputs["Coat Weight"].default_value = 0.15      # slight sheen of skin
    pb.inputs["Coat Roughness"].default_value = 0.35
    for i, f in enumerate(fingers):
        m = skin.copy()
        m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*f.get("color", [0.3, 0.19, 0.15]), 1)
        nail = bpy.data.materials.new(f"nail{i}")
        nail.use_nodes = True
        nb = nail.node_tree.nodes["Principled BSDF"]
        nb.inputs["Base Color"].default_value = (*[min(1.0, c * 1.35 + 0.05) for c in f.get("color", [0.3, 0.19, 0.15])], 1)
        nb.inputs["Roughness"].default_value = 0.25
        L, r = f["length_mm"] * S, f["radius_mm"] * S
        z = r * 0.7 if f.get("z", "top") == "top" else -(f.get("thickness_mm", 1.0) * S + r * 0.7)
        parts = []
        # Finger = slightly tapered cylinder ending in a rounded tip (the tip points along +x before rotation); the
        # object origin is at the middle of the finger, as for pos_mm.
        bpy.ops.mesh.primitive_cone_add(vertices=40, radius1=r * 1.08, radius2=r, depth=L - r, location=(-r / 2, 0, 0),
                                        rotation=(0, math.pi / 2, 0))
        parts.append(bpy.context.active_object)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=20, radius=r, location=(L / 2 - r, 0, 0))
        parts.append(bpy.context.active_object)
        for o_ in parts:
            o_.data.materials.append(m)
        if f.get("z", "top") == "top":
            # Nail: a thin flattened ellipsoid on the upper side of the tip.
            bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=1.0,
                                                 location=(L / 2 - r * 1.3, 0, r * 0.82))
            nl = bpy.context.active_object
            nl.scale = (r * 0.9, r * 0.62, r * 0.18)
            nl.data.materials.append(nail)
            parts.append(nl)
        bpy.ops.object.select_all(action="DESELECT")
        for o_ in parts:
            o_.select_set(True)
        bpy.context.view_layer.objects.active = parts[0]
        bpy.ops.object.join()
        o = bpy.context.active_object
        o.name = f"finger{i}"
        bpy.ops.object.shade_smooth()
        o.scale = (1.0, 1.0, 0.82)
        o.rotation_euler = (0, 0, math.radians(f["angle_deg"]))
        o.parent = plate
        o.matrix_parent_inverse = Matrix.Identity(4)
        o.location = (f["pos_mm"][0] * S, -f["pos_mm"][1] * S, z)


def main():
    cfg = json.load(open(sys.argv[sys.argv.index("--") + 1]))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = setup_render(cfg)
    pdir = cfg["plate_dir"]
    meta = json.load(open(os.path.join(pdir, "plate.json")))
    Wmm, Hmm = meta["plate_mm"]
    T = meta["thickness_mm"]

    import time as _t
    t0 = _t.time()
    plate = build_plate(pdir, meta)
    t1 = _t.time()
    m, m2 = plate_material(meta, cfg["material"], pdir)
    print(f"TIMING mesh {t1 - t0:.1f}s material {_t.time() - t1:.1f}s", flush=True)
    plate.data.materials.append(m)
    plate.data.materials.append(m2)
    pp = cfg["plate_pose"]
    # Plate origin = its top-left corner; pose rotates around the plate centre, top surface at z = T + lift.
    centre = Matrix.Translation((-Wmm / 2 * S, Hmm / 2 * S, 0))
    tilt = pp.get("tilt_deg", [0, 0])
    R = Euler((math.radians(tilt[0]), math.radians(tilt[1]), math.radians(pp["rot_deg"]))).to_matrix().to_4x4()
    Tm = Matrix.Translation((pp["x_mm"] * S, -pp["y_mm"] * S, (T + pp.get("lift_mm", 0)) * S))
    plate.matrix_world = Tm @ R @ centre
    add_fingers(cfg.get("fingers") or [], plate)

    bpy.ops.mesh.primitive_plane_add(size=3.0, location=(0, 0, 0))
    table = bpy.context.active_object
    table.data.materials.append(table_material(cfg["table"]))

    world(cfg["world"])

    if cfg.get("lamp"):
        lc = cfg["lamp"]
        ld = bpy.data.lights.new("lamp", "SPOT" if lc.get("spot") else "AREA")
        if lc.get("spot"):
            ld.spot_size = math.radians(lc.get("spot_deg", 70))
            ld.spot_blend = 0.6
            ld.shadow_soft_size = lc["size_mm"] * S / 2
        else:
            ld.shape = "DISK"
            ld.size = lc["size_mm"] * S
        ld.energy = lc["power_w"]
        ld.color = blackbody_color(lc["kelvin"])
        lo = bpy.data.objects.new("lamp", ld)
        bpy.context.collection.objects.link(lo)
        lo.location = P(lc["pos_mm"])
        aim = P(lc.get("aim_mm", [pp["x_mm"], pp["y_mm"], 0])) - lo.location
        lo.rotation_euler = aim.to_track_quat("-Z", "Y").to_euler()

    if cfg.get("ceiling"):
        # Ceiling panel or bright ceiling: broad soft source overhead, seen in the metal's reflection.
        cc_ = cfg["ceiling"]
        cd_ = bpy.data.lights.new("ceiling", "AREA")
        cd_.shape = "RECTANGLE"
        cd_.size, cd_.size_y = cc_["size_mm"][0] * S, cc_["size_mm"][1] * S
        cd_.energy = cc_["power_w"]
        cd_.color = blackbody_color(cc_["kelvin"])
        co_ = bpy.data.objects.new("ceiling", cd_)
        bpy.context.collection.objects.link(co_)
        co_.location = P(cc_["pos_mm"])
        co_.rotation_euler = (P([pp["x_mm"], pp["y_mm"], 0]) - co_.location).to_track_quat("-Z", "Y").to_euler()

    for i, gc in enumerate(cfg.get("glints") or []):
        # Small bright source (ceiling spot, bulb, bright window pane) placed on the mirror ray of a point of the
        # field: it shows as a clipped specular glare on the plate, as in most real phone photos of metal.
        gd = bpy.data.lights.new(f"glint{i}", "AREA")
        gd.shape = "DISK"
        gd.size = gc["size_mm"] * S
        gd.energy = gc["power_w"]
        gd.color = blackbody_color(gc["kelvin"])
        go = bpy.data.objects.new(f"glint{i}", gd)
        bpy.context.collection.objects.link(go)
        go.location = P(gc["pos_mm"])
        go.rotation_euler = (P(gc["aim_mm"]) - go.location).to_track_quat("-Z", "Y").to_euler()

    if cfg.get("window"):
        # Window: large rectangular soft source, seen in the metal's reflections.
        wc = cfg["window"]
        wd = bpy.data.lights.new("window", "AREA")
        wd.shape = "RECTANGLE"
        wd.size, wd.size_y = wc["size_mm"][0] * S, wc["size_mm"][1] * S
        wd.energy = wc["power_w"]
        wd.color = blackbody_color(wc["kelvin"])
        wo = bpy.data.objects.new("window", wd)
        bpy.context.collection.objects.link(wo)
        wo.location = P(wc["pos_mm"])
        aim = P([pp["x_mm"], pp["y_mm"], 0]) - wo.location
        wo.rotation_euler = aim.to_track_quat("-Z", "Y").to_euler()

    for pr in cfg.get("props") or []:
        add_prop(pr)

    cc = cfg["camera"]
    cd = bpy.data.cameras.new("cam")
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = cc["sensor_mm"]
    cd.lens = cc["focal_mm"]
    cd.clip_start = 0.005
    cd.clip_end = 20.0
    cam = bpy.data.objects.new("cam", cd)
    bpy.context.collection.objects.link(cam)
    cam.location = P(cc["pos_mm"])
    tgt = P(cc["target_mm"])
    # Look-at with an explicit up hint (top of the plate), then roll.
    f = (tgt - cam.location).normalized()
    up = P(cc.get("up_mm", [0, -1, 0]))
    up = (up - f * up.dot(f)).normalized()
    if up.length < 1e-6:
        up = Vector((0, 1, 0))
    right = f.cross(up).normalized()
    up = right.cross(f).normalized()
    Rm = Matrix((right, up, -f)).transposed()
    cam.rotation_euler = Rm.to_euler()
    cam.rotation_euler.rotate_axis("Z", math.radians(cc.get("roll_deg", 0)))
    sc.camera = cam
    cd.dof.use_dof = cc.get("fstop", 0) > 0
    if cd.dof.use_dof:
        cd.dof.aperture_fstop = cc["fstop"]
        cd.dof.focus_distance = (tgt - cam.location).length + cc.get("focus_err_mm", 0) * S
        cd.dof.aperture_blades = 0

    if cfg.get("occluder"):
        # Phone body and photographer: seen by reflections and shadows, not by the camera.
        oc = cfg["occluder"]
        fwd = (tgt - cam.location).normalized()
        mat = bpy.data.materials.new("occ")
        mat.use_nodes = True
        mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*oc.get("color", (0.03,) * 3), 1)
        mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.5
        def add_box(size, back_m, name):
            bpy.ops.mesh.primitive_cube_add(size=1.0)
            o = bpy.context.active_object
            o.name = name
            o.scale = (size[0] * S, size[1] * S, size[2] * S)
            o.rotation_euler = cam.rotation_euler
            o.location = cam.location - fwd * back_m
            o.data.materials.append(mat)
            o.visible_camera = False
            return o
        add_box((oc["size_mm"][0], oc["size_mm"][1], 8), 0.006, "phone")
        if oc.get("torso"):
            t_ = add_box((oc.get("torso_mm", [420, 500])[0], oc.get("torso_mm", [420, 500])[1], 250),
                         oc.get("torso_back_mm", 350) * S, "torso")
            t_.location.z += oc.get("torso_up_mm", 0) * S
            t_.location -= Vector((0, 0, 0))

    export_projection(cfg, sc, cam, plate, meta)
    sc.render.filepath = cfg["out"] + ".exr"
    lock = None
    if os.environ.get("MP_GPU_LOCK"):
        # The scene is built outside the GPU lock (CPU work); the lock is taken for the render only, so that
        # another worker's render can run while this scene is built.
        import fcntl
        lock = open(os.environ["MP_GPU_LOCK"], "a")
        fcntl.flock(lock, fcntl.LOCK_EX)
    t2 = _t.time()
    bpy.ops.render.render(write_still=True)
    if lock:
        lock.close()
    print(f"TIMING scene {t2 - t0:.1f}s render {_t.time() - t2:.1f}s", flush=True)
    im = bpy.data.images.load(cfg["out"] + ".exr")
    w, h = cfg["res"]
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(h, w, 4)[::-1, :, :3]
    tmp = cfg["out"] + ".tmp.npy"
    np.save(tmp, a.astype(np.float16))
    os.replace(tmp, cfg["out"])
    os.remove(cfg["out"] + ".exr")
    if cfg.get("save_blend"):
        bpy.ops.wm.save_as_mainfile(filepath=cfg["save_blend"])
    print("RENDER_DONE", cfg["out"])


main()
