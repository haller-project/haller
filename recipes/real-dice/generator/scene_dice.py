"""Blender scene of six-sided dice thrown on a table and photographed by a signing-device camera (run inside
Blender, background mode). One Blender process renders a batch of scenes.

    blender -b --factory-startup -P scene_dice.py -- BATCH.json --assets ASSETS [--device OPTIX|CUDA|HIP|METAL|ONEAPI|CPU]
        [--path-map FROM=TO] [--overwrite] [--lock FILE]

Paths in the batch that start with "@assets/" are resolved against ASSETS (the folder of fetch_assets.py), and
those that start with "@set/" against the scene set folder (the parent of the folder holding BATCH.json, as written
by make_scenes.py). --path-map FROM=TO rewrites absolute paths written on another machine. --device selects the
Cycles device (default: the CYCLES_DEVICE environment variable, else OPTIX); with CPU, the denoiser is
OpenImageDenoise instead of the OptiX denoiser, so the images differ slightly from a GPU render.

batch.json: {"scenes": [scene, ...]} with, per scene (written by make_scenes.py):
  id, out (path prefix), res [w, h], samples, adaptive, denoise
  dice   : list of {size_mm, style (see build_die), drop {pos_mm, rot_deg, vel_mm_s, angvel_deg_s}}; with
           drop.place {pos_mm [x, y], yaw_deg, top_value, tilt_deg, tilt_dir_deg} on every die, the dice are placed
           flat with that face up and the rigid-body simulation is skipped (direct placement)
  phys   : {friction, restitution, lin_damp, ang_damp, frames, substeps}
  surface: {kind: tex|felt|paper, ...} ; tray: null or {inner_mm [w, h], wall_mm, height_mm, color, felt}
  world  : {hdri, rot_deg, strength, tint} ; lamp: null or {...} ; occluder: null or {...}
  camera : {mode: frame, elev_deg, az_deg, roll_deg, fill, sensor_mm, focal_mm, fstop, res}

Units: millimetres in the parameters; 1 Blender unit = 1 cm (unit scale 0.01) so that the rigid-body solver works
on objects of about 1.6 units (Bullet is unstable on centimetre objects expressed in metres). Gravity -981 cm/s^2.

Outputs per scene: OUT.exr (multilayer: Combined RGB, IndexOB), OUT.json (truth: per die value, cocked flag,
tilt, projected top-face corners and centre, 2D box from the evaluated mesh, camera, scene parameters).
"""
import json
import math
import os
import sys
import time

import bmesh
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Quaternion, Vector

S = 0.1   # Blender units per millimetre
LOCK = None   # file locked around each render (--lock)


def P(p):
    return Vector((p[0] * S, p[1] * S, p[2] * S))


# ---------------------------------------------------------------------------------------------------------------
# Render settings

def setup_render(cfg):
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    sc.unit_settings.scale_length = 0.01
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
    c.samples = cfg.get("samples", 256)
    c.use_adaptive_sampling = True
    c.adaptive_threshold = cfg.get("adaptive", 0.02)
    c.use_denoising = bool(cfg.get("denoise", True))
    if c.use_denoising:
        c.denoiser = "OPTIX" if dev == "OPTIX" else "OPENIMAGEDENOISE"
        c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.tile_size = 2048
    c.max_bounces = 10
    c.glossy_bounces = 6
    c.diffuse_bounces = 3
    c.transmission_bounces = 8
    c.transparent_max_bounces = 8
    c.caustics_reflective = False
    c.caustics_refractive = False
    c.sample_clamp_indirect = 3.0
    c.sample_clamp_direct = 30.0
    c.blur_glossy = 1.0
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.render.film_transparent = False
    sc.render.filter_size = 1.2
    vl = bpy.context.view_layer
    vl.use_pass_object_index = True
    st = sc.render.image_settings
    try:
        st.media_type = "IMAGE"
    except (AttributeError, TypeError):
        pass
    st.file_format = "OPEN_EXR"
    st.color_mode = "RGB"
    st.color_depth = "16"
    st.exr_codec = "ZIP"
    return sc


def node(nt, kind, loc=(0, 0), **kw):
    n = nt.nodes.new(kind)
    n.location = loc
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def principled(name, color, rough, **inputs):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*color, 1)
    p.inputs["Roughness"].default_value = rough
    for k, v in inputs.items():
        p.inputs[k].default_value = v
    return m


def blackbody_color(k):
    t = k / 100.0
    r = 255 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255 if t >= 66 else (0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    c = [min(max(v, 0), 255) / 255 for v in (r, g, b)]
    c = [((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92 for v in c]
    m = max(c)
    return [v / m for v in c]


# ---------------------------------------------------------------------------------------------------------------
# Dice

# Face normals in the die's local frame and the value carried by each face. Opposite faces sum to 7. The chirality
# flag swaps the faces of the y axis: with +1, the faces 1, 2, 3 meet counter-clockwise around the vertex
# (+x, +y, +z) seen from outside; with -1, clockwise (both exist on the market).
FACE_AXES = {"+z": (0, 0, 1), "-z": (0, 0, -1), "+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0)}


def face_values(chirality):
    if chirality > 0:
        return {"+z": 1, "-z": 6, "+x": 2, "-x": 5, "+y": 3, "-y": 4}
    return {"+z": 1, "-z": 6, "+x": 2, "-x": 5, "+y": 4, "-y": 3}


def face_frame(axis):
    n = Vector(FACE_AXES[axis])
    u = Vector((0, 0, 1)) if abs(n.z) < 0.5 else Vector((1, 0, 0))
    u = (u - n * u.dot(n)).normalized()
    v = n.cross(u)
    return n, u, v


def pip_layout(value, d, diag, six_rows):
    """Pip centres in face units (half size = 1). diag flips the diagonal of 2 and 3; six_rows turns the 6."""
    a, b = (1, 1) if diag else (1, -1)
    if value == 1:
        return [(0, 0)]
    if value == 2:
        return [(-a * d, -b * d), (a * d, b * d)]
    if value == 3:
        return [(-a * d, -b * d), (0, 0), (a * d, b * d)]
    if value == 4:
        return [(-d, -d), (-d, d), (d, -d), (d, d)]
    if value == 5:
        return [(-d, -d), (-d, d), (d, -d), (d, d), (0, 0)]
    pts = [(-d, -d), (-d, 0), (-d, d), (d, -d), (d, 0), (d, d)]
    return [(q, p) for p, q in pts] if six_rows else pts


def cap_points(r, h, top, n_around=28, n_rings=7):
    """Points of a spherical dimple of opening radius r and depth h (along -z from z = 0), extended up to
    z = top: the convex hull is the boolean cutter."""
    R = (r * r + h * h) / (2 * h)
    zc = R - h
    pts = []
    a0 = math.asin(min(1.0, r / R))
    for i in range(n_rings + 1):
        a = a0 * i / n_rings
        rr, z = R * math.sin(a), zc - R * math.cos(a)
        k = 1 if i == 0 else n_around
        for j in range(k):
            t = 2 * math.pi * j / k
            pts.append((rr * math.cos(t), rr * math.sin(t), z))
    for j in range(n_around):
        t = 2 * math.pi * j / n_around
        pts.append((r * math.cos(t), r * math.sin(t), top))
    return pts


def die_materials(st, idx):
    """Body and pip materials of one die style."""
    b = st["body"]
    kind = b["kind"]
    m = bpy.data.materials.new(f"body{idx}")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    L = nt.links.new
    col = b["color"]
    p.inputs["Roughness"].default_value = b.get("rough", 0.3)
    p.inputs["IOR"].default_value = 1.5
    if kind == "opaque":
        p.inputs["Base Color"].default_value = (*col, 1)
        p.inputs["Subsurface Weight"].default_value = b.get("sss", 0.1)
        p.inputs["Subsurface Radius"].default_value = (0.3, 0.2, 0.15)
        p.inputs["Subsurface Scale"].default_value = 0.5
    elif kind == "pearl":
        p.inputs["Base Color"].default_value = (*col, 1)
        p.inputs["Subsurface Weight"].default_value = 0.3
        p.inputs["Subsurface Scale"].default_value = 0.6
        p.inputs["Coat Weight"].default_value = b["vein"]["coat"] if b.get("vein") else 0.6
        nz = node(nt, "ShaderNodeTexNoise", (-900, 300))
        vein = b.get("vein")
        nz.inputs["Scale"].default_value = vein["scale"] if vein else b.get("swirl_scale", 1.5)
        nz.inputs["Detail"].default_value = 2.0 if vein else 3.0
        nz.inputs["Distortion"].default_value = vein["distortion"] if vein else 2.0
        ramp = node(nt, "ShaderNodeValToRGB", (-600, 300))
        ramp.color_ramp.elements[0].color = (*col, 1)
        ramp.color_ramp.elements[1].color = (*b.get("color2", [min(1, c * 1.6 + 0.1) for c in col]), 1)
        if vein:
            # Marble: soft lighter bands where the noise crosses 0.5, body colour elsewhere.
            w = vein["width"]
            e = ramp.color_ramp.elements
            e[0].position, e[1].position = 0.5 - w, 0.5
            e3 = e.new(0.5 + w)
            e3.color = (*col, 1)
        L(nz.outputs["Fac"], ramp.inputs["Fac"])
        L(ramp.outputs["Color"], p.inputs["Base Color"])
    elif kind == "translucent":
        p.inputs["Base Color"].default_value = (*[min(1.0, c * 1.2 + 0.05) for c in col], 1)
        p.inputs["Transmission Weight"].default_value = 1.0
        p.inputs["Roughness"].default_value = b.get("rough", 0.05)
        vol = node(nt, "ShaderNodeVolumeAbsorption", (0, -300))
        vol.inputs["Color"].default_value = (*col, 1)
        vol.inputs["Density"].default_value = b.get("density", 1.5)
        out_vol = vol.outputs["Volume"]
        if b.get("scatter", 0) > 0:
            # Milky resin: light scattered inside the body, which then glows softly instead of showing the table.
            sc = node(nt, "ShaderNodeVolumeScatter", (0, -500))
            sc.inputs["Color"].default_value = (*[min(1.0, c * 0.5 + 0.5) for c in col], 1)
            sc.inputs["Density"].default_value = b["scatter"]
            sc.inputs["Anisotropy"].default_value = 0.3
            add = node(nt, "ShaderNodeAddShader", (200, -400))
            L(vol.outputs["Volume"], add.inputs[0])
            L(sc.outputs["Volume"], add.inputs[1])
            out_vol = add.outputs["Shader"]
        L(out_vol, nt.nodes["Material Output"].inputs["Volume"])
        if b.get("shadow_pass"):
            # Refractive caustics are off, so the table under a glass die gets no light and is seen black through
            # it. Shadow rays cross the surface as a tinted transparent shader instead (absorption still applies).
            lp = node(nt, "ShaderNodeLightPath", (-300, 500))
            tr = node(nt, "ShaderNodeBsdfTransparent", (0, 400))
            tr.inputs["Color"].default_value = (*[c ** 0.5 for c in col], 1)
            mix = node(nt, "ShaderNodeMixShader", (300, 300))
            L(lp.outputs["Is Shadow Ray"], mix.inputs["Fac"])
            L(p.outputs["BSDF"], mix.inputs[1])
            L(tr.outputs["BSDF"], mix.inputs[2])
            L(mix.outputs["Shader"], nt.nodes["Material Output"].inputs["Surface"])
    elif kind == "wood":
        tc = node(nt, "ShaderNodeTexCoord", (-1200, 0))
        mp = node(nt, "ShaderNodeMapping", (-1000, 0))
        s = b.get("tex_scale", 0.4)
        mp.inputs["Scale"].default_value = (s, s, s)
        mp.inputs["Rotation"].default_value = tuple(math.radians(x) for x in b.get("tex_rot", [0, 0, 0]))
        L(tc.outputs["Object"], mp.inputs["Vector"])
        t = node(nt, "ShaderNodeTexImage", (-700, 0))
        t.image = bpy.data.images.load(b["tex"])
        t.projection = "BOX"
        t.projection_blend = 0.2
        L(mp.outputs["Vector"], t.inputs["Vector"])
        hsv = node(nt, "ShaderNodeHueSaturation", (-300, 0))
        hsv.inputs["Value"].default_value = b.get("value", 1.0)
        L(t.outputs["Color"], hsv.inputs["Color"])
        L(hsv.outputs["Color"], p.inputs["Base Color"])
        p.inputs["Roughness"].default_value = b.get("rough", 0.5)
    elif kind == "metal":
        p.inputs["Base Color"].default_value = (*col, 1)
        p.inputs["Metallic"].default_value = 1.0
        p.inputs["Roughness"].default_value = b.get("rough", 0.3)
    # Wear: scuffed, rougher and lighter edges (pointiness), fine scratches.
    wear = st.get("wear", 0.0)
    if wear > 0 and kind != "translucent":
        geo = node(nt, "ShaderNodeNewGeometry", (-900, -500))
        ramp = node(nt, "ShaderNodeValToRGB", (-700, -500))
        ramp.color_ramp.elements[0].position = 0.5
        ramp.color_ramp.elements[1].position = 0.56
        L(geo.outputs["Pointiness"], ramp.inputs["Fac"])
        mx = node(nt, "ShaderNodeMath", (-450, -500), operation="MULTIPLY")
        mx.inputs[1].default_value = wear
        L(ramp.outputs["Color"], mx.inputs[0])
        ad = node(nt, "ShaderNodeMath", (-250, -500), operation="ADD")
        ad.inputs[1].default_value = p.inputs["Roughness"].default_value
        L(mx.outputs[0], ad.inputs[0])
        L(ad.outputs[0], p.inputs["Roughness"])
        nz = node(nt, "ShaderNodeTexNoise", (-700, -800))
        nz.inputs["Scale"].default_value = 60.0
        nz.inputs["Detail"].default_value = 8.0
        bump = node(nt, "ShaderNodeBump", (-250, -800))
        bump.inputs["Strength"].default_value = 0.15 * wear
        bump.inputs["Distance"].default_value = 0.002
        L(nz.outputs["Fac"], bump.inputs["Height"])
        L(bump.outputs["Normal"], p.inputs["Normal"])

    pc = st["pip"]
    pm = bpy.data.materials.new(f"pip{idx}")
    pm.use_nodes = True
    pnt = pm.node_tree
    pp = pnt.nodes["Principled BSDF"]
    pp.inputs["Base Color"].default_value = (*pc["color"], 1)
    pp.inputs["Roughness"].default_value = pc.get("rough", 0.4)
    if pc.get("metal"):
        pp.inputs["Metallic"].default_value = 1.0
    loss = pc.get("paint_loss", 0.0)
    if loss > 0:
        # Paint worn off some pips: the body colour shows through in patches.
        nz = node(pnt, "ShaderNodeTexNoise", (-900, 200))
        nz.inputs["Scale"].default_value = 3.0
        nz.inputs["Detail"].default_value = 4.0
        ramp = node(pnt, "ShaderNodeValToRGB", (-600, 200))
        ramp.color_ramp.elements[0].position = 1.0 - loss
        ramp.color_ramp.elements[1].position = min(1.0, 1.0 - loss + 0.06)
        L2 = pnt.links.new
        L2(nz.outputs["Fac"], ramp.inputs["Fac"])
        mix = node(pnt, "ShaderNodeMix", (-300, 200), data_type="RGBA")
        mix.inputs["A"].default_value = (*pc["color"], 1)
        mix.inputs["B"].default_value = (*[c * 0.85 for c in b["color"]], 1)
        L2(ramp.outputs["Color"], mix.inputs["Factor"])
        L2(mix.outputs["Result"], pp.inputs["Base Color"])
    one = None
    if st.get("one_color"):
        one = principled(f"one{idx}", st["one_color"], pc.get("rough", 0.4))
    return m, pm, one


def build_die(st, idx, mats):
    """Mesh of one die (size in units), pips cut by one boolean (materials transferred from the cutters).
    Returns the object (origin at its centre, not yet placed)."""
    size = st["size_mm"] * S
    h = size / 2
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=size)
    bev = st["bevel_frac"] * size
    if bev > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges) + list(bm.verts), offset=bev, segments=st.get("bevel_seg", 6),
                        affect="EDGES", profile=0.5)
    me = bpy.data.meshes.new(f"die{idx}")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(f"die{idx}", me)
    bpy.context.collection.objects.link(ob)
    body, pipm, onem = mats
    me.materials.append(body)
    me.materials.append(pipm)
    if onem:
        me.materials.append(onem)
    # Large flat faces stay flat-shaded, bevel faces are smooth.
    for f in me.polygons:
        n = f.normal
        f.use_smooth = max(abs(n.x), abs(n.y), abs(n.z)) < 0.999
    # Cutters.
    vals = face_values(st["chirality"])
    pip = st["pip"]
    d = st.get("pip_spread", 0.52)
    cut_bm = bmesh.new()
    pip_faces = {}
    jit = float(pip.get("jitter", 0.0))
    jrng = np.random.default_rng(int(pip.get("seed", idx)))
    for axis, val in vals.items():
        n, u, v = face_frame(axis)
        r = pip["radius_frac"] * h
        depth = pip["depth_mm"] * S
        if val == 1 and st.get("one_scale"):
            r *= st["one_scale"]
            depth *= min(1.6, st["one_scale"])
        for (a, b2) in pip_layout(val, d, st.get("diag", True), st.get("six_rows", False)):
            rp, dp = r, depth
            if jit > 0:
                # Moulding and drilling are not exact: each pip off its ideal place, size and depth.
                a, b2 = a + jrng.normal(0, 0.035 * jit), b2 + jrng.normal(0, 0.035 * jit)
                rp = r * (1 + float(np.clip(jrng.normal(0, 0.08 * jit), -0.2, 0.2)))
                dp = depth * (1 + float(np.clip(jrng.normal(0, 0.2 * jit), -0.4, 0.4)))
            c = n * h + u * (a * h) + v * (b2 * h)
            tmp = bmesh.new()
            vs = [tmp.verts.new(p) for p in cap_points(rp, max(dp, 0.004 * S), 0.6 * S)]
            bmesh.ops.convex_hull(tmp, input=vs)
            # Orient: local z -> face normal n.
            R = Matrix((u, v, n)).transposed().to_4x4()
            bmesh.ops.transform(tmp, matrix=Matrix.Translation(c) @ R, verts=tmp.verts)
            mtmp = bpy.data.meshes.new("t")
            tmp.to_mesh(mtmp)
            tmp.free()
            off = len(cut_bm.verts)
            cut_bm.from_mesh(mtmp)
            bpy.data.meshes.remove(mtmp)
            pip_faces.setdefault(val, 0)
            pip_faces[val] += 1
    cme = bpy.data.meshes.new(f"cut{idx}")
    cut_bm.to_mesh(cme)
    cut_bm.free()
    cob = bpy.data.objects.new(f"cut{idx}", cme)
    bpy.context.collection.objects.link(cob)
    cme.materials.append(pipm)
    if onem:
        # Material of the 1-pip cutter: assign per face by position (the 1 lies on the +z face).
        cme.materials.append(onem)
        for f in cme.polygons:
            if f.center.z > h * 0.5 and abs(f.center.x) < h * 0.5 and abs(f.center.y) < h * 0.5:
                f.material_index = 1
    mod = ob.modifiers.new("pips", "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.object = cob
    mod.solver = "EXACT"
    mod.material_mode = "TRANSFER"
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.modifier_apply(modifier="pips")
    bpy.data.objects.remove(cob)
    bpy.data.meshes.remove(cme)
    for f in me.polygons:
        if f.material_index > 0:
            f.use_smooth = True
    return ob


# ---------------------------------------------------------------------------------------------------------------
# Surroundings

def tex_reader(nt, scfg, mp, tc):
    """Returns img(name, noncolor) -> colour socket of a texture of scfg["tex_dir"] (None if absent). With
    scfg["anti_repeat"] (dict: rot_deg, off, mask_tiles, scale2), each map is read twice, the second time rotated,
    offset and rescaled, and the two reads are mixed by a low-frequency noise mask, so that the tiling of the
    photographed texture does not show as a repeating pattern."""
    L = nt.links.new
    ar = scfg.get("anti_repeat")
    mask = mp2 = None
    if ar:
        s = 1.0 / (scfg["scale_mm"] * S)
        mp2 = node(nt, "ShaderNodeMapping", (-1000, -600))
        L(tc.outputs["Object"], mp2.inputs["Vector"])
        s2 = s * ar.get("scale2", 1.0)
        mp2.inputs["Scale"].default_value = (s2, s2, s2)
        mp2.inputs["Rotation"].default_value = (0, 0, math.radians(scfg.get("rot_deg", 0) + ar["rot_deg"]))
        mp2.inputs["Location"].default_value = (ar["off"][0], ar["off"][1], 0)
        nz = node(nt, "ShaderNodeTexNoise", (-1000, -900))
        L(tc.outputs["Object"], nz.inputs["Vector"])
        nz.inputs["Scale"].default_value = 1.0 / (scfg["scale_mm"] * S * ar.get("mask_tiles", 0.7))
        nz.inputs["Detail"].default_value = 3.0
        mr = node(nt, "ShaderNodeMapRange", (-800, -900))
        mr.inputs["From Min"].default_value = 0.42
        mr.inputs["From Max"].default_value = 0.58
        L(nz.outputs["Fac"], mr.inputs["Value"])
        mask = mr.outputs["Result"]

    def img(name, noncolor):
        path = os.path.join(scfg["tex_dir"], name)
        if not os.path.exists(path):
            return None
        im = bpy.data.images.load(path, check_existing=True)
        if noncolor:
            im.colorspace_settings.name = "Non-Color"
        t = node(nt, "ShaderNodeTexImage", (-700, 0))
        t.image = im
        L(mp.outputs["Vector"], t.inputs["Vector"])
        if not ar:
            return t.outputs["Color"]
        t2 = node(nt, "ShaderNodeTexImage", (-700, -600))
        t2.image = im
        L(mp2.outputs["Vector"], t2.inputs["Vector"])
        mx = node(nt, "ShaderNodeMix", (-500, -300), data_type="RGBA")
        L(mask, mx.inputs["Factor"])
        L(t.outputs["Color"], mx.inputs["A"])
        L(t2.outputs["Color"], mx.inputs["B"])
        return mx.outputs["Result"]
    return img


def tone_mottle(nt, scfg, tc, col):
    """Low-frequency tone variation over a textured surface (uneven light, wear, stains); scfg["tone_mottle"] is
    its strength (0 = none). Returns the colour socket to use."""
    k = scfg.get("tone_mottle", 0.0)
    if not k:
        return col
    nz = node(nt, "ShaderNodeTexNoise", (-500, 500))
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    nz.inputs["Scale"].default_value = 1.0 / (scfg.get("mottle_mm", 250.0) * S)
    nz.inputs["Detail"].default_value = 4.0
    mr = node(nt, "ShaderNodeMapRange", (-350, 500))
    mr.inputs["To Min"].default_value = 1.0 - k
    mr.inputs["To Max"].default_value = 1.0 + k * 0.5
    nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
    mx = node(nt, "ShaderNodeMix", (-200, 400), data_type="RGBA", blend_type="MULTIPLY")
    mx.inputs["Factor"].default_value = 1.0
    nt.links.new(col, mx.inputs["A"])
    cm = node(nt, "ShaderNodeCombineColor", (-250, 600))
    for i in range(3):
        nt.links.new(mr.outputs["Result"], cm.inputs[i])
    nt.links.new(cm.outputs["Color"], mx.inputs["B"])
    return mx.outputs["Result"]


def surface_material(scfg):
    m = bpy.data.materials.new("surface")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    L = nt.links.new
    kind = scfg["kind"]
    if kind == "tex":
        tc = node(nt, "ShaderNodeTexCoord", (-1200, 0))
        mp = node(nt, "ShaderNodeMapping", (-1000, 0))
        L(tc.outputs["Object"], mp.inputs["Vector"])
        s = 1.0 / (scfg["scale_mm"] * S)
        mp.inputs["Scale"].default_value = (s, s, s)
        mp.inputs["Rotation"].default_value = (0, 0, math.radians(scfg.get("rot_deg", 0)))
        mp.inputs["Location"].default_value = (scfg.get("off", [0, 0])[0], scfg.get("off", [0, 0])[1], 0)

        img = tex_reader(nt, scfg, mp, tc)
        d = img("diff.jpg", False)
        if d:
            hsv = node(nt, "ShaderNodeHueSaturation", (-300, 200))
            hsv.inputs["Value"].default_value = scfg.get("value", 1.0)
            hsv.inputs["Saturation"].default_value = scfg.get("sat", 1.0)
            hsv.inputs["Hue"].default_value = scfg.get("hue", 0.5)
            L(d, hsv.inputs["Color"])
            L(tone_mottle(nt, scfg, tc, hsv.outputs["Color"]), p.inputs["Base Color"])
        r = img("rough.jpg", True)
        if r:
            mm = node(nt, "ShaderNodeMath", (-300, -100), operation="MULTIPLY")
            mm.inputs[1].default_value = scfg.get("roughness_mul", 1.0)
            L(r, mm.inputs[0])
            L(mm.outputs[0], p.inputs["Roughness"])
        n = img("nor.jpg", True)
        if n:
            nm = node(nt, "ShaderNodeNormalMap", (-300, -400))
            nm.inputs["Strength"].default_value = scfg.get("normal_strength", 1.0)
            L(n, nm.inputs["Color"])
            L(nm.outputs["Normal"], p.inputs["Normal"])
    elif kind == "felt" and scfg.get("tex_dir"):
        # Felt or cloth of a given colour: the weave of a photographed cloth texture (luminance, normal map)
        # recoloured, instead of a procedural noise.
        tc = node(nt, "ShaderNodeTexCoord", (-1200, 0))
        mp = node(nt, "ShaderNodeMapping", (-1000, 0))
        L(tc.outputs["Object"], mp.inputs["Vector"])
        sc_ = 1.0 / (scfg["scale_mm"] * S)
        mp.inputs["Scale"].default_value = (sc_, sc_, sc_)
        mp.inputs["Rotation"].default_value = (0, 0, math.radians(scfg.get("rot_deg", 0)))
        img = tex_reader(nt, scfg, mp, tc)
        bw = node(nt, "ShaderNodeRGBToBW", (-500, 200))
        L(img("diff.jpg", False), bw.inputs["Color"])
        mul = node(nt, "ShaderNodeMath", (-350, 200), operation="MULTIPLY")
        mul.inputs[1].default_value = scfg.get("weave_gain", 2.0)
        L(bw.outputs["Val"], mul.inputs[0])
        mix = node(nt, "ShaderNodeMix", (-200, 200), data_type="RGBA", blend_type="MULTIPLY")
        mix.inputs["Factor"].default_value = scfg.get("weave", 0.8)
        mix.inputs["A"].default_value = (*scfg["color"], 1)
        L(mul.outputs[0], mix.inputs["B"])
        L(tone_mottle(nt, scfg, tc, mix.outputs["Result"]), p.inputs["Base Color"])
        p.inputs["Roughness"].default_value = scfg.get("rough", 0.9)
        p.inputs["Sheen Weight"].default_value = scfg.get("sheen", 0.4)
        p.inputs["Sheen Roughness"].default_value = 0.5
        tn = img("nor.jpg", True)
        if tn:
            nm = node(nt, "ShaderNodeNormalMap", (-300, -300))
            nm.inputs["Strength"].default_value = scfg.get("normal_strength", 1.0)
            L(tn, nm.inputs["Color"])
            L(nm.outputs["Normal"], p.inputs["Normal"])
    else:
        # felt (fibrous, sheen) or paper (smooth, matte, slight fibre noise)
        p.inputs["Base Color"].default_value = (*scfg["color"], 1)
        p.inputs["Roughness"].default_value = scfg.get("rough", 0.9 if kind == "felt" else 0.75)
        if kind == "felt":
            p.inputs["Sheen Weight"].default_value = 0.6
            p.inputs["Sheen Roughness"].default_value = 0.5
        nz = node(nt, "ShaderNodeTexNoise", (-700, -300))
        nz.inputs["Scale"].default_value = scfg.get("noise_scale", 400.0 if kind == "felt" else 150.0)
        nz.inputs["Detail"].default_value = 10.0
        bump = node(nt, "ShaderNodeBump", (-300, -300))
        bump.inputs["Strength"].default_value = scfg.get("bump", 0.4 if kind == "felt" else 0.08)
        bump.inputs["Distance"].default_value = 0.01
        L(nz.outputs["Fac"], bump.inputs["Height"])
        L(bump.outputs["Normal"], p.inputs["Normal"])
        # Low-frequency tone variation (lighting of a real cloth or sheet is never perfectly even).
        nz2 = node(nt, "ShaderNodeTexNoise", (-900, 200))
        nz2.inputs["Scale"].default_value = 0.08
        mix = node(nt, "ShaderNodeMix", (-300, 200), data_type="RGBA", blend_type="MULTIPLY")
        mix.inputs["Factor"].default_value = scfg.get("mottle", 0.15)
        mix.inputs["A"].default_value = (*scfg["color"], 1)
        L(nz2.outputs["Color"], mix.inputs["B"])
        L(mix.outputs["Result"], p.inputs["Base Color"])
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


def add_box(name, center_mm, size_mm, mat=None, passive=True, visible=True, friction=0.5, restitution=0.3):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=P(center_mm))
    o = bpy.context.active_object
    o.name = name
    o.scale = (size_mm[0] * S, size_mm[1] * S, size_mm[2] * S)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if mat:
        o.data.materials.append(mat)
    if passive:
        bpy.ops.rigidbody.object_add(type="PASSIVE")
        o.rigid_body.collision_shape = "BOX"
        o.rigid_body.friction = friction
        o.rigid_body.restitution = restitution
        o.rigid_body.collision_margin = 0.01
    if not visible:
        o.hide_render = True
    return o


# ---------------------------------------------------------------------------------------------------------------
# Truth

def die_truth(ob, st, cam, sc):
    """Top face, tilt, projected top-face corners and centre, 2D box of the evaluated mesh (pixels)."""
    w, h = sc.render.resolution_x, sc.render.resolution_y
    M = ob.matrix_world
    R = M.to_3x3().normalized()
    vals = face_values(st["chirality"])
    best = sorted(((((R @ Vector(FACE_AXES[a])).z), a) for a in vals), reverse=True)
    top_axis = best[0][1]
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, best[0][0]))))

    def px(p):
        v = world_to_camera_view(sc, cam, p)
        return [v.x * w, (1 - v.y) * h, v.z]
    half = st["size_mm"] * S / 2
    n, u, v = face_frame(top_axis)
    corners = [px(M @ (n * half + u * (a * half) + v * (b * half))) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    centre = px(M @ (n * half))
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    co = np.empty(len(ev.data.vertices) * 3, np.float32)
    ev.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)[::4]
    pts = [px(M @ Vector(c)) for c in co]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    hull = convex_hull([(p[0], p[1]) for p in pts])
    return dict(value=vals[top_axis], top_axis=top_axis, tilt_deg=round(tilt, 2),
                second_value=vals[best[1][1]], cocked=bool(tilt > 8.0),
                top_corners=[[round(c[0], 2), round(c[1], 2)] for c in corners],
                top_centre=[round(centre[0], 2), round(centre[1], 2)],
                box=[round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)],
                hull=[[round(x, 1), round(y, 1)] for x, y in hull],
                depth_mm=round(centre[2] / S, 1),
                pos_mm=[round(x / S, 2) for x in M.translation])


def convex_hull(points):
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


# ---------------------------------------------------------------------------------------------------------------
# Scene

def look_at(cam, pos, tgt, roll_deg, up_hint=(0, 1, 0)):
    f = (tgt - pos).normalized()
    up = Vector(up_hint)
    up = (up - f * up.dot(f))
    if up.length < 1e-6:
        up = Vector((1, 0, 0)) - f * f.x
    up.normalize()
    right = f.cross(up).normalized()
    up = right.cross(f).normalized()
    Rm = Matrix((right, up, -f)).transposed()
    cam.rotation_euler = Rm.to_euler()
    cam.rotation_euler.rotate_axis("Z", math.radians(roll_deg))
    cam.location = pos


def frame_camera(cfg, sc, cam, dice):
    """Place the camera like a user pointing the device at the dice: aim at the centre of the dice, at the
    distance where their spread fills `fill` of the frame width (or height when tighter)."""
    cc = cfg["camera"]
    pts = [d.matrix_world.translation for d in dice]
    cx = sum(p.x for p in pts) / len(pts)
    cy = sum(p.y for p in pts) / len(pts)
    size = max(st["size_mm"] for st in [x["style"] for x in cfg["dice"]]) * S
    tgt = Vector((cx + cc.get("aim_err_mm", [0, 0])[0] * S, cy + cc.get("aim_err_mm", [0, 0])[1] * S, size / 2))
    el = math.radians(cc["elev_deg"])
    az = math.radians(cc["az_deg"])
    dirv = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    w, h = cfg["res"]
    fov_w = 2 * math.atan(cc["sensor_mm"] / 2 / cc["focal_mm"])
    fov_h = 2 * math.atan(cc["sensor_mm"] * h / w / 2 / cc["focal_mm"])
    # Iterate: distance such that every die (with margin) projects within the fill fraction.
    dist = 30.0
    for _ in range(6):
        look_at(cam, tgt + dirv * dist, tgt, cc.get("roll_deg", 0), up_hint=(-dirv.x, -dirv.y, 0))
        bpy.context.view_layer.update()
        mx = 0.0
        for p in pts:
            for dx in (-size, size):
                for dy in (-size, size):
                    v = world_to_camera_view(sc, cam, Vector((p.x + dx, p.y + dy, p.z)))
                    mx = max(mx, abs(v.x - 0.5) * 2, abs(v.y - 0.5) * 2)
        if mx <= 0:
            break
        dist *= mx / cc["fill"]
        dist = min(max(dist, cc.get("min_dist_mm", 100) * S), cc.get("max_dist_mm", 600) * S)
    look_at(cam, tgt + dirv * dist, tgt, cc.get("roll_deg", 0), up_hint=(-dirv.x, -dirv.y, 0))
    cam.data.dof.use_dof = cc.get("fstop", 0) > 0
    if cam.data.dof.use_dof:
        cam.data.dof.aperture_fstop = cc["fstop"]
        cam.data.dof.focus_distance = dist + cc.get("focus_err_mm", 0) * S
    return dist / S, tgt


def simulate(cfg, dice, sc):
    ph = cfg["phys"]
    rw = sc.rigidbody_world
    rw.substeps_per_frame = ph.get("substeps", 20)
    rw.solver_iterations = ph.get("iterations", 30)
    sc.gravity = (0, 0, -981.0)
    n = ph.get("frames", 120)
    sc.frame_start, sc.frame_end = 1, n
    rw.point_cache.frame_start, rw.point_cache.frame_end = 1, n
    prev = None
    rest_at = None
    for f in range(1, n + 1):
        sc.frame_set(f)
        cur = [d.matrix_world.copy() for d in dice]
        if prev is not None:
            mv = max(max((a.translation - b.translation).length for a, b in zip(cur, prev)),
                     max(max(abs(x - y) for x, y in zip(sum(map(list, a.to_3x3()), []), sum(map(list, b.to_3x3()), [])))
                         for a, b in zip(cur, prev)) * 2.0)
            if mv < 2e-4 and f > 20:
                rest_at = rest_at or f
                if f - rest_at > 6:
                    break
            else:
                rest_at = None
        prev = cur
    # Freeze the final poses (drop the simulation so that the render uses these transforms).
    mats = [d.matrix_world.copy() for d in dice]
    for d in dice:
        bpy.context.view_layer.objects.active = d
        d.select_set(True)
    bpy.ops.rigidbody.objects_remove()
    for d, m in zip(dice, mats):
        d.matrix_world = m
    return f, rest_at is not None


def world_verts(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    co = np.empty(len(ev.data.vertices) * 3, np.float32)
    ev.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(ob.matrix_world)
    return co @ M[:3, :3].T + M[:3, 3]


def cock_die(cfg, dice):
    """Cocked die: after the throw, die j is tilted by angle_deg and leant against its nearest neighbour i (its
    raised edge on i's side face, its other edge on the table). The physics of the throw does not produce
    such dice often enough for training and evaluation; the pose is built geometrically."""
    ck = cfg.get("cock")
    if not ck or len(dice) < 2:
        return None
    j = ck.get("die", len(dice) - 1)
    pj = np.array(dice[j].matrix_world.translation)
    d2 = [np.linalg.norm((np.array(o.matrix_world.translation) - pj)[:2]) if k != j else 1e9 for k, o in enumerate(dice)]
    i = int(np.argmin(d2))
    pi_ = np.array(dice[i].matrix_world.translation)
    u = (pj - pi_)[:2]
    u = u / max(np.linalg.norm(u), 1e-6)
    u3 = np.array([u[0], u[1], 0.0])
    z0 = world_verts(dice[j])[:, 2].min()
    base = dice[j].matrix_world.copy()
    th = math.radians(ck["angle_deg"])
    axis = Vector((-u[1], u[0], 0.0))
    best = None
    for sgn in (1, -1):
        R = Matrix.Rotation(sgn * th, 4, axis)
        T = Matrix.Translation(base.translation)
        dice[j].matrix_world = T @ R @ Matrix.Translation(-base.translation) @ base
        bpy.context.view_layer.update()
        v = world_verts(dice[j])
        low = v[v[:, 2] < v[:, 2].min() + 0.02]
        # The edge on the table must be the far one (away from i).
        score = float((low[:, :3] @ u3).mean() - (v @ u3).mean())
        if best is None or score > best[0]:
            best = (score, dice[j].matrix_world.copy())
    dice[j].matrix_world = best[1]
    bpy.context.view_layer.update()
    v = world_verts(dice[j])
    vi = world_verts(dice[i])
    face_i = float((vi @ u3).max())
    near_j = float((v @ u3).min())
    shift = u3 * (face_i + 0.03 - near_j)
    shift[2] = z0 - v[:, 2].min()
    dice[j].matrix_world = Matrix.Translation(Vector(shift)) @ dice[j].matrix_world
    bpy.context.view_layer.update()
    # Reject when the moved die overlaps a third die (bounding circles).
    pj2 = np.array(dice[j].matrix_world.translation)
    for k, o in enumerate(dice):
        if k in (i, j):
            continue
        if np.linalg.norm((np.array(o.matrix_world.translation) - pj2)[:2]) < 0.9 * cfg["dice"][k]["style"]["size_mm"] * S:
            dice[j].matrix_world = base
            bpy.context.view_layer.update()
            return None
    return dict(die=j, on=i, angle_deg=ck["angle_deg"])


# ---------------------------------------------------------------------------------------------------------------
# Clutter at the frame edges

def image_to_table(sc, cam, u, v, z=0.0):
    """World point of the table plane z (units) seen at normalised image coordinates (u right, v up, 0-1)."""
    fr = cam.data.view_frame(scene=sc)   # corners in camera space: top-right, bottom-right, bottom-left, top-left
    xs = [c.x for c in fr]
    ys = [c.y for c in fr]
    p = Vector((min(xs) + u * (max(xs) - min(xs)), min(ys) + v * (max(ys) - min(ys)), fr[0].z))
    o = cam.matrix_world.translation
    d = (cam.matrix_world.to_3x3() @ p).normalized()
    if d.z > -1e-3:
        return None
    t = (z - o.z) / d.z
    return o + d * t


def plastic(name, color, rough=0.4, coat=0.0):
    m = principled(name, color, rough)
    if coat:
        m.node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = coat
    return m


def clutter_object(it):
    """Builds one clutter object at the origin (base on z = 0); returns (root object, footprint radius in units)."""
    k = it["kind"]
    if k == "prop":
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=it["path"])
        obs = [o for o in bpy.data.objects if o not in before]
        tops = [o for o in obs if o.parent is None]
        if it.get("pick") is not None and len(tops) > 1:
            # Model holding a set of objects (notepads, cups, books): keep one of them.
            keep = tops[it["pick"] % len(tops)]
            for o in tops:
                if o is not keep:
                    for c in [o] + list(o.children_recursive):
                        bpy.data.objects.remove(c, do_unlink=True)
            obs = [keep] + list(keep.children_recursive)
            tops = [keep]
        meshes = [o for o in obs if o.type == "MESH"]
        root = bpy.data.objects.new("clutter", None)
        bpy.context.collection.objects.link(root)
        for o in tops:
            o.parent = root
        root.scale = (100.0, 100.0, 100.0)   # glTF metres -> 1 unit = 1 cm

        def bounds():
            bpy.context.view_layer.update()
            pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
            return (Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
                    Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))))
        lo, hi = bounds()
        if not it.get("upright"):
            # Tools modelled in any orientation: lay them on their flattest side.
            d = hi - lo
            small = min(range(3), key=lambda i: d[i])
            if small == 0:
                root.rotation_euler = Euler((0, math.radians(90), 0))
            elif small == 1:
                root.rotation_euler = Euler((math.radians(90), 0, 0))
            lo, hi = bounds()
        if it.get("long_mm"):
            # Real size: the longest horizontal extent of the object (model scales are not reliable).
            f = it["long_mm"] * S / max(hi.x - lo.x, hi.y - lo.y, 1e-6)
            root.scale = (100.0 * f,) * 3
            lo, hi = bounds()
        pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
        lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
        hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
        c = (lo + hi) / 2
        root.location -= Vector((c.x, c.y, lo.z))
        holder = bpy.data.objects.new("clutter_h", None)
        bpy.context.collection.objects.link(holder)
        root.parent = holder
        return holder, max(hi.x - lo.x, hi.y - lo.y) / 2
    if k in ("token", "numcard"):
        # Printed distractors: a disc or a card with a number and dots in ink (text and disc objects on top).
        base = dict(it, kind="coin" if k == "token" else "card")
        ob, rad = clutter_object(base)
        if k == "token":
            pbsdf = ob.children[0].data.materials[0].node_tree.nodes["Principled BSDF"]
            pbsdf.inputs["Metallic"].default_value = 0.0
            pbsdf.inputs["Roughness"].default_value = 0.6
            top = it["length_mm"]
            size = it["radius_mm"] * 0.9
        else:
            top = it["size_mm"][2]
            size = 14.0
        ink = principled("ink", it["ink"], 0.5)
        cu = bpy.data.curves.new("txt", "FONT")
        cu.body = it["text"]
        cu.size = size * S
        cu.align_x, cu.align_y = "CENTER", "CENTER"
        cu.extrude = 0.02 * S
        t = bpy.data.objects.new("txt", cu)
        bpy.context.collection.objects.link(t)
        t.data.materials.append(ink)
        rng = np.random.default_rng(len(it["text"]) * 7 + it.get("dots", 0))
        if k == "token":
            t.location = Vector((0, 0.15 * size * S, (top + 0.03) * S))
            dots = [(dx * 1.6, -0.55 * size) for dx in np.arange(it.get("dots", 0)) - (it.get("dots", 0) - 1) / 2]
            dr = 0.06 * size
        else:
            w, h = it["size_mm"][0], it["size_mm"][1]
            t.location = Vector((-w * 0.36 * S, h * 0.38 * S, (top + 0.03) * S))
            t.scale = (0.5, 0.5, 1)
            dots = [(float(rng.uniform(-0.3, 0.3) * w), float(rng.uniform(-0.3, 0.3) * h)) for _ in range(it.get("dots", 0))]
            dr = 4.0
        t.parent = ob
        for dx, dy in dots:
            bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=dr * S, depth=0.04 * S,
                                                location=(dx * S, dy * S, (top + 0.02) * S))
            d = bpy.context.active_object
            d.data.materials.append(ink)
            d.parent = ob
        return ob, rad
    if k in ("card", "paper", "box"):
        w, h, t = it["size_mm"]
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        o = bpy.context.active_object
        o.scale = (w * S, h * S, t * S)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        if it.get("bevel_mm"):
            bv = o.modifiers.new("bv", "BEVEL")
            bv.width = it["bevel_mm"] * S
            bv.segments = 3
        o.location.z = t * S / 2
        if k == "paper" or (k == "card" and not it.get("back")):
            m = surface_material(dict(kind="paper", color=it["color"], mottle=0.05, bump=0.04))
        else:
            m = plastic("cl", it["color"], it.get("rough", 0.5), it.get("coat", 0.0))
            if k == "card":
                # Card back: a fine two-tone pattern.
                nt = m.node_tree
                ck = node(nt, "ShaderNodeTexChecker", (-500, 0))
                ck.inputs["Scale"].default_value = it.get("pattern", 60.0)
                ck.inputs["Color1"].default_value = (*it["color"], 1)
                ck.inputs["Color2"].default_value = (0.85, 0.85, 0.82, 1)
                nt.links.new(ck.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
        o.data.materials.append(m)
        return o, math.hypot(w, h) / 2 * S
    if k in ("pen", "coin"):
        r_, ln = it["radius_mm"], it["length_mm"]
        bpy.ops.mesh.primitive_cylinder_add(vertices=24 if k == "coin" else 6 if it.get("hex") else 20,
                                            radius=r_ * S, depth=ln * S)
        o = bpy.context.active_object
        bv = o.modifiers.new("bv", "BEVEL")
        bv.width = min(r_, ln) * 0.15 * S
        bv.segments = 2
        if k == "pen":
            o.rotation_euler = Euler((0, math.radians(90), 0))
            o.location.z = r_ * S
            m = plastic("cl", it["color"], it.get("rough", 0.35), 0.3)
        else:
            o.location.z = ln * S / 2
            m = principled("coin", it["color"], it.get("rough", 0.3))
            m.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 1.0
        o.data.materials.append(m)
        for f in o.data.polygons:
            f.use_smooth = True
        root = bpy.data.objects.new("clutter_h", None)
        bpy.context.collection.objects.link(root)
        o.parent = root
        return root, max(r_, ln / 2) * S
    if k == "cube":
        # Pipless cube (game piece, blank die): bevelled box, base on z = 0.
        a_ = it["size_mm"]
        bpy.ops.mesh.primitive_cube_add(size=a_ * S)
        o = bpy.context.active_object
        o.location.z = a_ * S / 2
        bv = o.modifiers.new("bv", "BEVEL")
        bv.width = a_ * it.get("bevel", 0.08) * S
        bv.segments = 3
        o.data.materials.append(plastic("cl", it["color"], it.get("rough", 0.4), 0.2))
        for f in o.data.polygons:
            f.use_smooth = True
        root = bpy.data.objects.new("clutter_c", None)
        bpy.context.collection.objects.link(root)
        o.parent = root
        return root, a_ * 0.71 * S
    if k == "pawn":
        # Game pawn: a cylinder body and a round head.
        r_, h_ = it["radius_mm"], it["height_mm"]
        m = plastic("cl", it["color"], it.get("rough", 0.35), 0.2)
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=r_ * S, depth=h_ * 0.6 * S)
        body = bpy.context.active_object
        body.location.z = h_ * 0.3 * S
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=r_ * 0.7 * S)
        head = bpy.context.active_object
        head.location.z = (h_ * 0.6 + r_ * 0.5) * S
        root = bpy.data.objects.new("clutter_p", None)
        bpy.context.collection.objects.link(root)
        for o in (body, head):
            o.data.materials.append(m)
            for f in o.data.polygons:
                f.use_smooth = True
            o.parent = root
        return root, r_ * S
    if k == "cable":
        cu = bpy.data.curves.new("cable", "CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth = it["radius_mm"] * S
        cu.bevel_resolution = 3
        sp = cu.splines.new("BEZIER")
        pts = it["points_mm"]
        sp.bezier_points.add(len(pts) - 1)
        for bp, p in zip(sp.bezier_points, pts):
            bp.co = Vector((p[0] * S, p[1] * S, it["radius_mm"] * S))
            bp.handle_left_type = bp.handle_right_type = "AUTO"
        o = bpy.data.objects.new("cable", cu)
        bpy.context.collection.objects.link(o)
        o.data.materials.append(plastic("cl", it["color"], it.get("rough", 0.45)))
        ext = max(math.hypot(p[0], p[1]) for p in pts)
        return o, ext * S
    return None, 0


def add_clutter(cfg, sc, cam, dice):
    """Everyday objects on the table at the frame edges (props, cards, paper, pens, coins, cables), each placed at
    a drawn image position near a border (often cut by the frame), on the table plane, never over a die."""
    items = cfg.get("clutter") or []
    if not items:
        return []
    dpos = [(d.matrix_world.translation.copy(), cfg["dice"][i]["style"]["size_mm"] * S) for i, d in enumerate(dice)]
    z0 = 0.0
    if cfg.get("tray"):
        z0 = 3.0 * S
    elif cfg.get("sheet"):
        z0 = 0.06 * S
    placed = []
    for it in items:
        ob, rad = clutter_object(it)
        if ob is None:
            continue
        ok = False
        u, v = it["uv"]
        for step in range(12):
            w = image_to_table(sc, cam, u, v, z0)
            if w is None:
                break
            clear = all((Vector((w.x, w.y)) - Vector((p.x, p.y))).length > rad * it.get("overlap", 0.75) + s * it.get("near_gap", 0.9)
                        for p, s in dpos)
            if clear:
                ok = True
                break
            # Push the object further out of the frame, away from the image centre.
            u, v = 0.5 + (u - 0.5) * 1.08, 0.5 + (v - 0.5) * 1.08
        if not ok:
            for o in [ob] + list(ob.children_recursive):
                bpy.data.objects.remove(o, do_unlink=True)
            continue
        ob.location = Vector((w.x, w.y, z0 + ob.location.z))
        ob.rotation_euler = Euler((0, 0, math.radians(it.get("rot_deg", 0))))
        if it.get("on_top"):
            ob.location.z += it["on_top"] * S
        placed.append(dict(kind=it["kind"], name=it.get("name", it["kind"]), uv=[round(u, 3), round(v, 3)]))
    return placed


def build_scene(cfg):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = setup_render(cfg)
    bpy.ops.rigidbody.world_add()
    ph = cfg["phys"]
    # Table (or sheet) top at z = 0.
    smat = surface_material(cfg["surface"])
    add_box("table", [0, 0, -10], [3000, 3000, 20], smat, friction=ph["friction"], restitution=ph["restitution"])
    if cfg.get("sheet"):
        # Sheet of paper or cloth lying on the table under the dice (render only: its thickness is negligible).
        sh = cfg["sheet"]
        o = add_box("sheet", [sh.get("off_mm", [0, 0])[0], sh.get("off_mm", [0, 0])[1], 0.025],
                    [sh["size_mm"][0], sh["size_mm"][1], 0.05], surface_material(sh["material"]), passive=False)
        o.rotation_euler.z = math.radians(sh.get("rot_deg", 0))
    tr = cfg.get("tray")
    if tr:
        tm = principled("tray", tr["color"], tr.get("rough", 0.5))
        iw, ih = tr["inner_mm"]
        wt, ht = tr["wall_mm"], tr["height_mm"]
        add_box("tray_floor", [0, 0, 1.5], [iw + 2 * wt, ih + 2 * wt, 3], surface_material(tr["felt"]),
                friction=ph["friction"], restitution=ph["restitution"])
        for nm, c, s in (("wN", [0, ih / 2 + wt / 2, ht / 2], [iw + 2 * wt, wt, ht]),
                         ("wS", [0, -ih / 2 - wt / 2, ht / 2], [iw + 2 * wt, wt, ht]),
                         ("wE", [iw / 2 + wt / 2, 0, ht / 2], [wt, ih, ht]),
                         ("wW", [-iw / 2 - wt / 2, 0, ht / 2], [wt, ih, ht])):
            add_box(nm, c, s, tm, friction=0.4, restitution=0.4)
    world(cfg["world"])
    for lname in ("lamp", "lamp2"):
        if not cfg.get(lname):
            continue
        lc = cfg[lname]
        ld = bpy.data.lights.new(lname, "SPOT" if lc.get("spot") else "AREA")
        if lc.get("spot"):
            ld.spot_size = math.radians(lc.get("spot_deg", 80))
            ld.spot_blend = 0.6
            ld.shadow_soft_size = lc["size_mm"] * S / 2
        elif lc.get("rect_mm"):
            # Window: a large rectangle far away.
            ld.shape = "RECTANGLE"
            ld.size, ld.size_y = lc["rect_mm"][0] * S, lc["rect_mm"][1] * S
        else:
            ld.shape = "DISK"
            ld.size = lc["size_mm"] * S
        # Power in watts at metre scale; with 1 unit = 1 cm the inverse-square law needs x 1e4.
        ld.energy = lc["power_w"] * 1e4
        ld.color = blackbody_color(lc["kelvin"])
        lo = bpy.data.objects.new(lname, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = P(lc["pos_mm"])
        aim = P(lc.get("aim_mm", [0, 0, 0])) - lo.location
        lo.rotation_euler = aim.to_track_quat("-Z", "Y").to_euler()

    # Dice.
    dice = []
    styles = {}
    for i, dc in enumerate(cfg["dice"]):
        st = dc["style"]
        key = json.dumps(st, sort_keys=True)
        if key not in styles:
            styles[key] = (die_materials(st, len(styles)), None)
        mats = styles[key][0]
        ob = build_die(st, i, mats)
        if len(ob.data.vertices) < 8 and st["pip"].get("jitter"):
            # The exact boolean rarely fails on jittered pips (empty mesh): rebuild with regular pips.
            bpy.data.objects.remove(ob, do_unlink=True)
            st = json.loads(json.dumps(st))
            st["pip"]["jitter"] = 0.0
            ob = build_die(st, i, mats)
        ob.pass_index = i + 1
        dr = dc["drop"]
        pl = dr.get("place")
        if pl:
            # Direct placement: the chosen face up, bottom face on the table (or on the sheet), random yaw, optional
            # small tilt about a horizontal axis (the die then rests on one bottom edge). No rigid body.
            axis = next(a for a, v in face_values(st["chirality"]).items() if v == pl["top_value"])
            q = (Quaternion((1, 0, 0), math.pi) if axis == "-z"
                 else Vector(FACE_AXES[axis]).rotation_difference(Vector((0, 0, 1))))
            q = Quaternion((0, 0, 1), math.radians(pl["yaw_deg"])) @ q
            t = math.radians(pl.get("tilt_deg", 0.0))
            if t > 0:
                td = math.radians(pl.get("tilt_dir_deg", 0.0))
                q = Quaternion((math.cos(td), math.sin(td), 0), t) @ q
            half = st["size_mm"] / 2
            z = half * (math.cos(t) + math.sin(t)) + (0.05 if cfg.get("sheet") else 0.0)
            ob.rotation_euler = q.to_euler("XYZ")
            ob.location = P([pl["pos_mm"][0], pl["pos_mm"][1], z])
            dice.append(ob)
            continue
        ob.location = P(dr["pos_mm"])
        if dr.get("quat"):
            # Uniform random orientation (Euler angles drawn uniformly are not uniform over rotations and bias
            # the resting faces of gentle releases).
            ob.rotation_euler = Quaternion(dr["quat"]).to_euler("XYZ")
        else:
            ob.rotation_euler = Euler([math.radians(a) for a in dr["rot_deg"]])
        bpy.context.view_layer.objects.active = ob
        bpy.ops.rigidbody.object_add(type="ACTIVE")
        rb = ob.rigid_body
        rb.collision_shape = "CONVEX_HULL" if st["bevel_frac"] > 0.06 else "BOX"
        rb.collision_margin = 0.004
        rb.mass = dc.get("mass_g", 4.0) / 1000.0
        rb.friction = ph["friction"]
        rb.restitution = ph["restitution"]
        rb.linear_damping = ph["lin_damp"]
        rb.angular_damping = ph["ang_damp"]
        dice.append(ob)
    # Initial velocities: keyframe-animated for the first two frames, then handed to the solver.
    for ob, dc in zip(dice, cfg["dice"]):
        dr = dc["drop"]
        if dr.get("place"):
            continue
        rb = ob.rigid_body
        rb.kinematic = True
        ob.keyframe_insert("location", frame=1)
        ob.keyframe_insert("rotation_euler", frame=1)
        dt = 1.0 / sc.render.fps
        ob.location = ob.location + P(dr["vel_mm_s"]) * dt
        ob.rotation_euler = Euler([a + math.radians(w) * dt for a, w in zip(ob.rotation_euler, dr["angvel_deg_s"])])
        ob.keyframe_insert("location", frame=2)
        ob.keyframe_insert("rotation_euler", frame=2)
        rb.keyframe_insert("kinematic", frame=2)
        rb.kinematic = False
        rb.keyframe_insert("kinematic", frame=3)
    return sc, dice


def render_index(cfg, sc):
    """Second, cheap render: every object emits its pass index (0 for the surroundings), 1 sample, no filter, no
    denoising. Blender 5 writes only the Combined pass to a multilayer EXR without a compositor, so the object
    index mask is rendered this way. Output OUT.idx.exr (R = index)."""
    m = bpy.data.materials.new("index")
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    info = node(nt, "ShaderNodeObjectInfo", (-400, 0))
    em = node(nt, "ShaderNodeEmission", (-200, 0))
    nt.links.new(info.outputs["Object Index"], em.inputs["Strength"])
    em.inputs["Color"].default_value = (1, 1, 1, 1)
    nt.links.new(em.outputs["Emission"], nt.nodes["Material Output"].inputs["Surface"])
    vl = bpy.context.view_layer
    vl.material_override = m
    for o in bpy.data.objects:
        if o.type == "LIGHT":
            o.hide_render = True
        if o.type == "MESH" and not o.visible_camera:
            o.hide_render = True
    sc.world = None
    c = sc.cycles
    c.samples, c.use_adaptive_sampling, c.use_denoising = 1, False, False
    c.max_bounces = 0
    sc.render.filter_size = 0.01
    st = sc.render.image_settings
    try:
        st.media_type = "IMAGE"
    except (AttributeError, TypeError):
        pass
    st.file_format = "OPEN_EXR"
    st.color_depth = "32"
    st.color_mode = "RGB"
    st.exr_codec = "ZIP"
    sc.view_settings.view_transform = "Standard"
    sc.render.filepath = cfg["out"] + ".idx.exr"
    bpy.ops.render.render(write_still=True)


def render_scene(cfg):
    t0 = time.time()
    sc, dice = build_scene(cfg)
    t1 = time.time()
    placed_all = all(dc["drop"].get("place") for dc in cfg["dice"])
    if placed_all:
        frames, at_rest = 0, True   # direct placement: no simulation
    else:
        frames, at_rest = simulate(cfg, dice, sc)
    for ob in dice:
        ob.animation_data_clear()
    cocked = cock_die(cfg, dice)
    t2 = time.time()
    cc = cfg["camera"]
    cd = bpy.data.cameras.new("cam")
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = cc["sensor_mm"]
    cd.lens = cc["focal_mm"]
    cd.clip_start = 0.5
    cd.clip_end = 2000.0
    cam = bpy.data.objects.new("cam", cd)
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    if frames > 0:
        sc.frame_set(frames)
    dist, tgt = frame_camera(cfg, sc, cam, dice)
    if cfg.get("occluder"):
        oc = cfg["occluder"]
        mat = principled("occ", oc.get("color", (0.03, 0.03, 0.03)), 0.5)
        fwd = (tgt - cam.location).normalized()
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        o = bpy.context.active_object
        o.scale = (oc["size_mm"][0] * S, oc["size_mm"][1] * S, 8 * S)
        o.rotation_euler = cam.rotation_euler
        o.location = cam.location - fwd * 0.6
        o.data.materials.append(mat)
        o.visible_camera = False
        if oc.get("hand"):
            # Hand and forearm of the user above the device: shadows and reflections only.
            bpy.ops.mesh.primitive_cube_add(size=1.0)
            a = bpy.context.active_object
            a.scale = (90 * S, 300 * S, 60 * S)
            a.rotation_euler = cam.rotation_euler
            a.location = cam.location - fwd * 3.0 + Vector(oc.get("hand_off_mm", [0, 120, 40])) * S
            a.data.materials.append(principled("skin", (0.55, 0.38, 0.3), 0.5))
            a.visible_camera = False
    bpy.context.view_layer.update()
    placed = add_clutter(cfg, sc, cam, dice)
    bpy.context.view_layer.update()
    truth = [die_truth(ob, cfg["dice"][i]["style"], cam, sc) for i, ob in enumerate(dice)]
    sc.render.filepath = cfg["out"] + ".exr"
    lock = None
    if LOCK:
        import fcntl
        lock = open(LOCK, "a")
        fcntl.flock(lock, fcntl.LOCK_EX)
    t3 = time.time()
    bpy.ops.render.render(write_still=True)
    if lock:
        lock.close()
    t4 = time.time()
    render_index(cfg, sc)
    out = dict(id=cfg["id"], res=cfg["res"], tags=cfg.get("tags", {}), cocked_pose=cocked, clutter=placed, dice=truth, frames=frames, at_rest=at_rest,
               camera=dict(dist_mm=round(dist, 1), pos_mm=[round(x / S, 2) for x in cam.location],
                           target_mm=[round(x / S, 2) for x in tgt], **cc),
               timing=dict(build=round(t1 - t0, 2), sim=round(t2 - t1, 2), render=round(t4 - t3, 2)))
    json.dump(out, open(cfg["out"] + ".json", "w"))
    print(f"SCENE_DONE {cfg['id']} dice {len(dice)} frames {frames} rest {at_rest} build {t1 - t0:.1f}s "
          f"sim {t2 - t1:.1f}s render {t4 - t3:.1f}s", flush=True)
    if cfg.get("save_blend"):
        bpy.ops.wm.save_as_mainfile(filepath=cfg["save_blend"])


def main():
    import argparse
    ap = argparse.ArgumentParser(prog="scene_dice.py")
    ap.add_argument("batch")
    ap.add_argument("--assets", default=None, help="asset folder (fetch_assets.py) for the @assets/ paths")
    ap.add_argument("--device", default=None, help="Cycles device: OPTIX, CUDA, HIP, METAL, ONEAPI or CPU")
    ap.add_argument("--path-map", default=None, help="FROM=TO: rewrite absolute paths written on another machine")
    ap.add_argument("--overwrite", action="store_true", help="render scenes whose output already exists")
    ap.add_argument("--lock", default=None,
                    help="hold an exclusive lock on this file during each render (several processes sharing one GPU)")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    global LOCK
    LOCK = a.lock
    if a.device:
        os.environ["CYCLES_DEVICE"] = a.device.upper()
    txt = open(a.batch).read()
    if a.path_map:
        src, dst = a.path_map.split("=", 1)
        txt = txt.replace(src, dst)
    set_dir = os.path.dirname(os.path.dirname(os.path.abspath(a.batch)))
    txt = txt.replace('"@set/', json.dumps(set_dir + "/")[:-1])
    if "@assets/" in txt:
        if not a.assets:
            raise SystemExit("the batch has @assets/ paths: give --assets ASSETS")
        txt = txt.replace('"@assets/', json.dumps(os.path.abspath(a.assets) + "/")[:-1])
    batch = json.loads(txt)
    for cfg in batch["scenes"]:
        if os.path.exists(cfg["out"] + ".json") and not (a.overwrite or batch.get("overwrite")):
            continue
        try:
            render_scene(cfg)
        except Exception as e:   # one bad scene must not stop the batch
            import traceback
            traceback.print_exc()
            print(f"SCENE_FAIL {cfg['id']} {e}", flush=True)


main()
