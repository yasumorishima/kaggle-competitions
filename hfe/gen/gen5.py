"""Fifth batch of candidate HFE images: photo-like 3D scenes (rendered with Blender's Cycles through the
`bpy` package) of a toy with a clear front lying on a labelled floor, seen from a low oblique camera.
The mechanism is the one behind the public cannon-on-a-compass item: the toy's true heading on the
floor differs from its direction in the image plane. Subjects here are different: a clock-face rug
with only some numerals painted, a ring of lettered toy blocks, and a toy car at a road junction.

Every function returns (PIL image, gold). The gold comes from the scene construction (the heading is
set to exactly the target's angle); the Blender side also projects all markers into the image and
returns that in `LAST_META` for checking.

The renderer runs in a separate Python 3.13 interpreter that has the `bpy` wheel (PyPI) installed;
set HFE_BPY to its python executable. This file is both the 3.11 front end and the Blender script
(`<bpy-python> gen5.py --blender spec.json out.png`)."""
import json, math, os, subprocess, sys, tempfile

BPY = os.environ.get("HFE_BPY", "/tmp/claude-0/-home-user-kaggle-competitions/e14dc4c1-b1cc-5b07-bb7b-e4b5776308f1/scratchpad/data/hfe/venv313/bin/python")
LAST_META = {}
DRY = False  # True: build the scene and return only the projections (LAST_META), no render
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _render(spec):
    from PIL import Image
    global LAST_META
    spec = dict(spec, dry=DRY)
    with tempfile.TemporaryDirectory() as td:
        sp, out = os.path.join(td, "spec.json"), os.path.join(td, "out.png")
        json.dump(spec, open(sp, "w"))
        r = subprocess.run([BPY, os.path.abspath(__file__), "--blender", sp, out], capture_output=True, text=True)
        if spec.get("dry"):
            LAST_META = json.load(open(out + ".json"))
            return None
        if r.returncode or not os.path.exists(out):
            raise RuntimeError("render failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
        im = Image.open(out).convert("RGB"); im.load()
        LAST_META = json.load(open(out + ".json"))
    return im


def _cam(az, el, dist, lens, W=1100, H=800, look=(0, 0, 0)):
    return dict(az=az, el=el, dist=dist, lens=lens, W=W, H=H, look=list(look))


# ---------------- family A: clock-face rug, only 12/3/6/9 painted ----------------
def clock(hour, a12=90.0, toy="arrow", az=-60.0, el=22.0, dist=5.6, lens=45, numerals=(12, 3, 6, 9), samples=64, seed=0):
    """A round rug painted like a clock face (12 tick marks, only `numerals` written). A toy lies in
    the middle with its front pointing exactly at the tick of `hour`. `a12` = world angle of 12 o'clock,
    camera at azimuth `az`, elevation `el` (90 = straight above)."""
    spec = dict(kind="clock", hour=hour, a12=a12, toy=toy, numerals=list(numerals), seed=seed, samples=samples,
                cam=_cam(az, el, dist, lens))
    return _render(spec), str(hour)


# ---------------- family B: ring of lettered toy blocks ----------------
def ring(target, n=8, letters="ABCDEFGHJKLM", toy="car", rot=0.0, az=-60.0, el=20.0, dist=4.6, lens=40,
         pos=(0.0, 0.0), samples=64, seed=0):
    """n lettered toy blocks stand on a ring on a wooden floor; a toy at `pos` faces block number
    `target` (index into the ring). Gold = that block's letter."""
    L = list(letters[:n])
    spec = dict(kind="ring", target=target, n=n, letters=L, toy=toy, rot=rot, pos=list(pos), seed=seed,
                samples=samples, cam=_cam(az, el, dist, lens))
    return _render(spec), L[target]


# ---------------- family C: toy car at a junction of lettered roads ----------------
def junction(target, angles=(10, 95, 160, 230, 300), letters="ABCDE", az=-30.0, el=16.0, dist=6.0, lens=40,
             samples=64, seed=0):
    """Roads leave a junction at world `angles`; each ends at a signpost with a letter. A toy car sits
    in the junction facing road `target`. Gold = that road's letter."""
    spec = dict(kind="junction", target=target, angles=list(angles), letters=list(letters[:len(angles)]), seed=seed,
                samples=samples, cam=_cam(az, el, dist, lens))
    return _render(spec), letters[target]


# =====================================================================================
# Blender side
# =====================================================================================
def _bl_main(spec, out):
    import bpy, bmesh
    from mathutils import Vector
    from bpy_extras.object_utils import world_to_camera_view
    import random
    rnd = random.Random(spec.get("seed", 0))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"
    sc.cycles.samples = spec.get("samples", 64); sc.cycles.use_denoising = True
    cam = spec["cam"]
    sc.render.resolution_x, sc.render.resolution_y = cam["W"], cam["H"]
    sc.view_settings.view_transform = "Standard"
    font = bpy.data.fonts.load(FONT) if os.path.exists(FONT) else None
    coll = sc.collection
    D2R = math.radians

    # ---- materials ----
    def mat(name, col, rough=0.5, emit=None, emit_s=0.0, metal=0.0):
        m = bpy.data.materials.new(name); m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = rough
        b.inputs["Metallic"].default_value = metal
        if emit:
            b.inputs["Emission Color"].default_value = (*emit, 1); b.inputs["Emission Strength"].default_value = emit_s
        return m

    def tex_mat(name, c1, c2, scale=(1, 1, 1), kind="noise", nscale=8.0, rough=0.6, bump=0.3, wave=False):
        m = bpy.data.materials.new(name); m.use_nodes = True
        nt = m.node_tree; N = nt.nodes; Lk = nt.links
        b = N["Principled BSDF"]; b.inputs["Roughness"].default_value = rough
        tc = N.new("ShaderNodeTexCoord"); mp = N.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = scale
        Lk.new(tc.outputs["Object"], mp.inputs["Vector"])
        if wave:
            t = N.new("ShaderNodeTexWave"); t.inputs["Scale"].default_value = nscale; t.inputs["Distortion"].default_value = 6.0
            t.inputs["Detail"].default_value = 3.0
        else:
            t = N.new("ShaderNodeTexNoise"); t.inputs["Scale"].default_value = nscale; t.inputs["Detail"].default_value = 6.0
        Lk.new(mp.outputs["Vector"], t.inputs["Vector"])
        cr = N.new("ShaderNodeValToRGB")
        cr.color_ramp.elements[0].color = (*c1, 1); cr.color_ramp.elements[1].color = (*c2, 1)
        Lk.new(t.outputs["Fac"], cr.inputs["Fac"]); Lk.new(cr.outputs["Color"], b.inputs["Base Color"])
        bp = N.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = bump
        Lk.new(t.outputs["Fac"], bp.inputs["Height"]); Lk.new(bp.outputs["Normal"], b.inputs["Normal"])
        return m

    def obj_from(data, name, m=None, parent=None):
        ob = bpy.data.objects.new(name, data); coll.objects.link(ob)
        if m is not None:
            ob.data.materials.append(m)
        if parent is not None:
            ob.parent = parent
        return ob

    def box(name, half, loc, m, rotz=0.0, parent=None, bevel=0.0):
        me = bpy.data.meshes.new(name); bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=2.0); bmesh.ops.scale(bm, vec=Vector(half), verts=bm.verts)
        bm.to_mesh(me); bm.free()
        ob = obj_from(me, name, m, parent); ob.location = loc; ob.rotation_euler = (0, 0, rotz)
        if bevel:
            md = ob.modifiers.new("bv", "BEVEL"); md.width = bevel; md.segments = 3
        for p in me.polygons:
            p.use_smooth = bool(bevel)
        return ob

    def cyl(name, r, depth, loc, m, rot=(0, 0, 0), parent=None, seg=48):
        me = bpy.data.meshes.new(name); bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r, depth=depth)
        bm.to_mesh(me); bm.free()
        ob = obj_from(me, name, m, parent); ob.location = loc; ob.rotation_euler = rot
        return ob

    def sphere(name, r, loc, m, parent=None):
        me = bpy.data.meshes.new(name); bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=r); bm.to_mesh(me); bm.free()
        for p in me.polygons:
            p.use_smooth = True
        ob = obj_from(me, name, m, parent); ob.location = loc
        return ob

    def prism(name, pts, h, z0, m, parent=None):
        me = bpy.data.meshes.new(name); bm = bmesh.new()
        vs = [bm.verts.new((x, y, z0)) for x, y in pts]
        f = bm.faces.new(vs)
        ext = bmesh.ops.extrude_face_region(bm, geom=[f])
        bmesh.ops.translate(bm, vec=(0, 0, h), verts=[v for v in ext["geom"] if isinstance(v, bmesh.types.BMVert)])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me); bm.free()
        return obj_from(me, name, m, parent)

    def text(body, loc, rot, size, m, extrude=0.002):
        cu = bpy.data.curves.new("txt", "FONT"); cu.body = body; cu.size = size
        cu.align_x = "CENTER"; cu.align_y = "CENTER"; cu.extrude = extrude
        if font:
            cu.font = font
        ob = obj_from(cu, "txt_" + body, m); ob.location = loc; ob.rotation_euler = rot
        return ob

    def empty(name, loc, rotz):
        e = bpy.data.objects.new(name, None); coll.objects.link(e); e.location = loc; e.rotation_euler = (0, 0, rotz)
        return e

    # ---- toys (front = local +X) ----
    def toy_car(loc, head, body_col=(0.75, 0.05, 0.04), s=1.0):
        e = empty("car", loc, D2R(head))
        red = mat("carbody", body_col, 0.3); glass = mat("glass", (0.05, 0.08, 0.12), 0.08)
        blk = mat("tyre", (0.02, 0.02, 0.02), 0.8); hub = mat("hub", (0.8, 0.8, 0.8), 0.3, metal=1.0)
        lamp = mat("lamp", (1, 0.95, 0.7), 0.2, emit=(1, 0.9, 0.6), emit_s=3.0)
        tail = mat("tail", (0.9, 0.05, 0.05), 0.3, emit=(1, 0.05, 0.05), emit_s=1.0)
        box("body", (0.28 * s, 0.13 * s, 0.055 * s), (0, 0, 0.105 * s), red, parent=e, bevel=0.02 * s)
        prof = [(-0.22, 0.0), (0.08, 0.0), (-0.01, 0.095), (-0.18, 0.095)]  # side profile (x, z-0.16): sloped windscreen at the front
        cab = prism("cabin", [(x * s, z * s) for x, z in prof], 0.21 * s, -0.105 * s, glass, parent=e)
        cab.rotation_euler = (D2R(90), 0, 0); cab.location = (0, 0, 0.155 * s)
        cab.scale = (1, 1, 1)
        box("roof", (0.09 * s, 0.11 * s, 0.01 * s), (-0.095 * s, 0, 0.255 * s), red, parent=e, bevel=0.006 * s)
        box("grille", (0.006 * s, 0.07 * s, 0.018 * s), (0.282 * s, 0, 0.085 * s), blk, parent=e)
        box("bumperF", (0.012 * s, 0.13 * s, 0.012 * s), (0.29 * s, 0, 0.06 * s), hub, parent=e, bevel=0.005 * s)
        for y in (-0.085, 0.085):
            sphere("head", 0.028 * s, (0.27 * s, y * s, 0.12 * s), lamp, parent=e)
            box("tail", (0.006 * s, 0.025 * s, 0.014 * s), (-0.283 * s, y * s, 0.125 * s), tail, parent=e)
        for x in (-0.17, 0.17):
            for y in (-0.13, 0.13):
                cyl("wheel", 0.06 * s, 0.045 * s, (x * s, y * s, 0.06 * s), blk, rot=(D2R(90), 0, 0), parent=e)
                cyl("hubcap", 0.03 * s, 0.05 * s, (x * s, y * s, 0.06 * s), hub, rot=(D2R(90), 0, 0), parent=e)
        return e

    def toy_arrow(loc, head, col=(0.95, 0.65, 0.05), s=1.0):
        e = empty("arrow", loc, D2R(head))
        m = mat("arrowpaint", col, 0.45)
        pts = [(-0.36, -0.045), (0.10, -0.045), (0.10, -0.12), (0.36, 0.0), (0.10, 0.12), (0.10, 0.045), (-0.36, 0.045)]
        prism("arrowbody", [(x * s, y * s) for x, y in pts], 0.045, 0.0, m, parent=e)
        return e

    def toy_torch(loc, head, s=1.0):
        e = empty("torch", loc, D2R(head))
        bodym = mat("torchbody", (0.05, 0.15, 0.55), 0.35); chrome = mat("torchhead", (0.92, 0.75, 0.1), 0.35)
        lens = mat("lens", (1, 1, 0.85), 0.05, emit=(1, 0.95, 0.75), emit_s=4.0)
        r = 0.04 * s
        cyl("tbody", r, 0.42 * s, (-0.06 * s, 0, r), bodym, rot=(0, D2R(90), 0), parent=e)
        me = bpy.data.meshes.new("thead"); bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=r, radius2=1.6 * r, depth=0.12 * s); bm.to_mesh(me); bm.free()
        ob = obj_from(me, "thead", chrome, e); ob.location = (0.21 * s, 0, 1.6 * r); ob.rotation_euler = (0, D2R(90), 0)
        cyl("tlens", 1.5 * r, 0.01 * s, (0.272 * s, 0, 1.6 * r), lens, rot=(0, D2R(90), 0), parent=e)
        return e

    def wood_mat(seed):
        m = bpy.data.materials.new("wood"); m.use_nodes = True
        nt = m.node_tree; N = nt.nodes; Lk = nt.links
        b = N["Principled BSDF"]; b.inputs["Roughness"].default_value = 0.35
        tc = N.new("ShaderNodeTexCoord"); mp = N.new("ShaderNodeMapping"); mp.inputs["Rotation"].default_value = (0, 0, D2R(25 + 40 * (seed % 3)))
        Lk.new(tc.outputs["Object"], mp.inputs["Vector"])
        br = N.new("ShaderNodeTexBrick"); br.inputs["Scale"].default_value = 1.0
        br.inputs["Brick Width"].default_value = 1.6; br.inputs["Row Height"].default_value = 0.2; br.inputs["Mortar Size"].default_value = 0.004
        br.inputs["Color1"].default_value = (0.42, 0.24, 0.11, 1); br.inputs["Color2"].default_value = (0.55, 0.34, 0.17, 1)
        br.inputs["Mortar"].default_value = (0.12, 0.07, 0.04, 1); br.offset = 0.37
        Lk.new(mp.outputs["Vector"], br.inputs["Vector"])
        mp2 = N.new("ShaderNodeMapping"); mp2.inputs["Scale"].default_value = (12, 1.2, 1); mp2.inputs["Rotation"].default_value = mp.inputs["Rotation"].default_value
        Lk.new(tc.outputs["Object"], mp2.inputs["Vector"])
        nz = N.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 3.0; nz.inputs["Detail"].default_value = 8.0
        Lk.new(mp2.outputs["Vector"], nz.inputs["Vector"])
        mix = N.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"; mix.inputs["Factor"].default_value = 0.45
        Lk.new(br.outputs["Color"], mix.inputs[6]); Lk.new(nz.outputs["Color"], mix.inputs[7])
        Lk.new(mix.outputs[2], b.inputs["Base Color"])
        bp = N.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.15
        Lk.new(br.outputs["Fac"], bp.inputs["Height"]); Lk.new(bp.outputs["Normal"], b.inputs["Normal"])
        return m

    TOY_S = dict(arrow=1.6, torch=1.6, car=1.3)
    AXIS_H = dict(arrow=0.025, torch=0.07, car=0.17)  # height of the toy's visible axis above the floor (at the scale used on the clock)
    TOYS = dict(car=toy_car, arrow=toy_arrow, torch=toy_torch)

    # ---- camera ----
    az, el = D2R(cam["az"]), D2R(cam["el"])
    look = Vector(cam["look"])
    if cam["el"] >= 89.9:
        cpos = look + Vector((0, 0, cam["dist"]))
    else:
        cpos = look + cam["dist"] * Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    cd = bpy.data.cameras.new("cam"); cd.lens = cam["lens"]
    co = obj_from(cd, "cam"); co.location = cpos
    if cam["el"] >= 89.9:
        co.rotation_euler = (0, 0, az + D2R(90))  # image "up" = away from the camera azimuth
    else:
        co.rotation_euler = (look - cpos).to_track_quat("-Z", "Y").to_euler()
    sc.camera = co
    away = cam["az"] + 90.0  # text rotation so glyph-up points away from the camera

    # ---- light and world ----
    sd = bpy.data.lights.new("sun", "SUN"); sd.energy = 2.6; sd.angle = D2R(6)
    so = obj_from(sd, "sun"); so.rotation_euler = (D2R(40), D2R(10), D2R(cam["az"] + 140))
    ad = bpy.data.lights.new("fill", "AREA"); ad.energy = 300; ad.size = 4
    ao = obj_from(ad, "fill"); ao.location = cpos * 1.2 + Vector((0, 0, 2)); ao.rotation_euler = (look - ao.location).to_track_quat("-Z", "Y").to_euler()
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.75, 0.78, 0.82, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6

    ink = mat("ink", (0.03, 0.03, 0.03), 0.6)
    marks = {}  # name -> world point on the floor, projected later

    kind = spec["kind"]
    if kind in ("clock", "ring"):
        floor = box("floor", (25, 25, 0.01), (0, 0, -0.01), wood_mat(spec.get("seed", 0)))

    if kind == "clock":
        RR = 2.0  # rug radius; large next to the toy so the toy's height hardly shifts its line in the image
        cyl("rim", RR, 0.010, (0, 0, 0.005), mat("rim", (0.12, 0.25, 0.5), 0.9), seg=128)
        cyl("rugin", RR - 0.07, 0.003, (0, 0, 0.0115), tex_mat("rug", (0.86, 0.82, 0.72), (0.93, 0.9, 0.82), nscale=60, rough=0.95, bump=0.5), seg=128)
        a12 = spec["a12"]
        for h in range(12):
            a = D2R(a12 - 30 * h)
            big = h % 3 == 0
            ln, wd = (0.3, 0.05) if big else (0.18, 0.026)
            rt = RR - 0.2; rc = rt - ln / 2 + 0.09
            box(f"tick{h}", (ln / 2, wd, 0.0015), (rc * math.cos(a), rc * math.sin(a), 0.0135), ink, rotz=a)
            marks[f"tick{h}"] = (rt * math.cos(a), rt * math.sin(a), 0.014)
            if (h or 12) in spec["numerals"]:
                rn = RR - 0.62
                text(str(h or 12), (rn * math.cos(a), rn * math.sin(a), 0.0135), (0, 0, D2R(away)), 0.5, ink)  # upright for the viewer (no 6/9 mix-up)
        cyl("pivot", 0.03, 0.01, (0, 0, 0.017), ink)
        TOYS[spec["toy"]]((0, 0, 0.0125), a12 - 30 * spec["hour"], s=TOY_S.get(spec["toy"], 1.0))
        tgt = f"tick{spec['hour'] % 12}"
        heading = a12 - 30 * spec["hour"]; origin = (0, 0)

    elif kind == "ring":
        n = spec["n"]; R = 1.5; bs = 0.11
        cols = [(0.85, 0.15, 0.12), (0.12, 0.45, 0.85), (0.1, 0.6, 0.25), (0.95, 0.7, 0.1), (0.55, 0.25, 0.7), (0.95, 0.45, 0.1)]
        rug = cyl("rug", 1.0, 0.012, (0, 0, 0.006), tex_mat("rug", (0.55, 0.12, 0.1), (0.7, 0.25, 0.15), nscale=40, rough=0.95, bump=0.5), seg=128)
        white = mat("letter", (0.96, 0.96, 0.94), 0.5)
        for i in range(n):
            a = spec["rot"] + i * 360 / n; ar = D2R(a)
            x, y = R * math.cos(ar), R * math.sin(ar)
            phi = math.degrees(math.atan2(cpos.y - y, cpos.x - x))
            m = mat(f"blk{i}", cols[i % len(cols)], 0.45)
            box(f"blk{i}", (bs, bs, bs), (x, y, bs), m, rotz=D2R(phi), bevel=0.012)
            fx, fy = x + (bs + 0.0015) * math.cos(D2R(phi)), y + (bs + 0.0015) * math.sin(D2R(phi))
            text(spec["letters"][i], (fx, fy, bs), (D2R(90), 0, D2R(phi + 90)), 0.19, white)
            if cam["el"] > 50:
                text(spec["letters"][i], (x, y, 2 * bs + 0.001), (0, 0, D2R(away)), 0.19, white)
            marks[f"blk{i}"] = (x, y, 0.0)
            marks[f"lab{i}"] = (x, y, bs)
        a = spec["rot"] + spec["target"] * 360 / n
        ox, oy = spec["pos"]
        tx, ty = R * math.cos(D2R(a)), R * math.sin(D2R(a))
        heading = math.degrees(math.atan2(ty - oy, tx - ox)); origin = (ox, oy)
        TOYS[spec["toy"]]((ox, oy, 0.0125), heading)
        tgt = f"blk{spec['target']}"

    elif kind == "junction":
        grass = box("grass", (10, 10, 0.01), (0, 0, -0.01), tex_mat("grass", (0.12, 0.28, 0.06), (0.25, 0.42, 0.12), nscale=30, rough=0.9, bump=0.6))
        asphalt = tex_mat("asphalt", (0.12, 0.12, 0.13), (0.22, 0.22, 0.23), nscale=80, rough=0.85, bump=0.4)
        paint = mat("paint", (0.95, 0.95, 0.9), 0.6)
        L = 2.4; hw = 0.32
        cyl("hub", 0.62, 0.012, (0, 0, 0.008), asphalt, seg=96)
        wood = mat("post", (0.45, 0.3, 0.15), 0.7); board = mat("board", (0.95, 0.85, 0.2), 0.5)
        for i, a in enumerate(spec["angles"]):
            ar = D2R(a); c, s_ = math.cos(ar), math.sin(ar)
            box(f"road{i}", (L / 2, hw, 0.006), ((L / 2) * c, (L / 2) * s_, 0.006), asphalt, rotz=ar)
            for k in range(4):
                d0 = 0.7 + k * 0.36
                box("dash", (0.09, 0.015, 0.0012), (d0 * c, d0 * s_, 0.0125), paint, rotz=ar)
            px, py = (L + 0.05) * c, (L + 0.05) * s_
            pr = D2R(a + 90); ox_, oy_ = 0.0, 0.0
            box(f"post{i}", (0.025, 0.025, 0.28), (px, py, 0.28), wood)
            phi = math.degrees(math.atan2(cpos.y - py, cpos.x - px))
            box(f"board{i}", (0.02, 0.2, 0.15), (px, py, 0.62), board, rotz=D2R(phi), bevel=0.01)
            text(spec["letters"][i], (px + 0.022 * math.cos(D2R(phi)), py + 0.022 * math.sin(D2R(phi)), 0.62), (D2R(90), 0, D2R(phi + 90)), 0.24, ink)
            if cam["el"] > 50:  # painted letters only in the view from above (foreshortened ones are misread)
                text(spec["letters"][i], ((L - 0.28) * c, (L - 0.28) * s_, 0.0125), (0, 0, D2R(away)), 0.3, paint)
            marks[f"road{i}"] = ((L - 0.2) * c, (L - 0.2) * s_, 0.0)
            marks[f"lab{i}"] = (px, py, 0.62)
        heading = spec["angles"][spec["target"]]; origin = (0, 0)
        toy_car((0, 0, 0.014), heading, body_col=(0.1, 0.3, 0.75))
        tgt = f"road{spec['target']}"

    # ---- project for checking ----
    bpy.context.view_layer.update()
    W, H = cam["W"], cam["H"]
    def proj(p):
        v = world_to_camera_view(sc, co, Vector(p))
        return [round(v.x * W, 1), round((1 - v.y) * H, 1)]
    hr = D2R(heading)
    meta = dict(kind=kind, heading=heading, target=tgt, proj={k: proj(v) for k, v in marks.items()},
                origin=proj((origin[0], origin[1], 0.0)), nose=proj((origin[0] + 0.4 * math.cos(hr), origin[1] + 0.4 * math.sin(hr), 0.0)))
    # image-plane angle of the toy (0 = image right, counter-clockwise positive)
    ox_, oy_ = meta["origin"]; nx, ny = meta["nose"]
    meta["img_angle"] = round(math.degrees(math.atan2(-(ny - oy_), nx - ox_)), 1)
    # angular gap in the world between the target and the nearest other marker, seen from the toy
    gaps = []
    for k, p in marks.items():
        if k == tgt or not k.rstrip("0123456789") == tgt.rstrip("0123456789"):
            continue
        b = math.degrees(math.atan2(p[1] - origin[1], p[0] - origin[0]))
        gaps.append(abs((b - heading + 180) % 360 - 180))
    meta["min_gap_deg"] = round(min(gaps), 1) if gaps else None
    # image-plane checks: distance (px) from the toy's image ray to every other target-class base point
    # ahead of the toy, and the smallest distance between two label points (overlap of labels)
    pre = tgt.rstrip("0123456789"); P = meta["proj"]
    dx, dy = nx - ox_, ny - oy_; nn = math.hypot(dx, dy) or 1.0; dx, dy = dx / nn, dy / nn
    rg = []
    for k, (u, v) in P.items():
        if k.rstrip("0123456789") != pre or k == tgt:
            continue
        t = (u - ox_) * dx + (v - oy_) * dy
        if t > 0:
            rg.append(abs(-(u - ox_) * dy + (v - oy_) * dx))
    meta["ray_gap_px"] = round(min(rg), 1) if rg else None
    tu, tv = P[tgt]; meta["target_perp_px"] = round(abs(-(tu - ox_) * dy + (tv - oy_) * dx), 1)
    labs = [v for k, v in P.items() if k.startswith("lab")]
    meta["label_min_px"] = round(min(math.hypot(a[0] - b[0], a[1] - b[1]) for i, a in enumerate(labs) for b in labs[i + 1:]), 1) if len(labs) > 1 else None
    if kind == "clock":
        # how far the toy's visible (raised) axis lands from the target tick, as a share of the gap to the next tick
        h = AXIS_H.get(spec["toy"], 0.05); tp = marks[tgt]
        up = proj((tp[0], tp[1], tp[2] + h)); off = math.hypot(up[0] - tu, up[1] - tv)
        meta["axis_shift_share"] = round(off / meta["ray_gap_px"], 2) if meta["ray_gap_px"] else None
    meta["in_frame"] = all(0 <= u <= W and 0 <= v <= H for u, v in P.values())
    if not spec.get("dry"):
        sc.render.filepath = out
        bpy.ops.render.render(write_still=True)
    json.dump(meta, open(out + ".json", "w"))


if __name__ == "__main__" and "--blender" in sys.argv:
    i = sys.argv.index("--blender")
    _bl_main(json.load(open(sys.argv[i + 1])), sys.argv[i + 2])
elif __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    jobs = dict(
        clock_hard=lambda: clock(2, a12=90, toy="arrow", az=-80, el=18),
        clock_ctrl=lambda: clock(2, a12=90, toy="arrow", az=-90, el=90, dist=5.0),
        ring_hard=lambda: ring(3, n=8, toy="car", rot=10, az=-120, el=16),
        ring_ctrl=lambda: ring(3, n=8, toy="car", rot=10, az=-90, el=90, dist=6.0),
        junction_hard=lambda: junction(1, angles=(10, 95, 160, 230, 300), az=-115, el=16),
        junction_ctrl=lambda: junction(1, angles=(10, 95, 160, 230, 300), az=-90, el=90, dist=9.0),
        torch_hard=lambda: ring(5, n=12, toy="torch", rot=5, az=40, el=14),
    )
    only = sys.argv[2:] or list(jobs)
    for k in only:
        im, g = jobs[k]()
        im.save(f"{out}/{k}.png")
        print(k, "gold", g, json.dumps({x: LAST_META[x] for x in ("img_angle", "min_gap_deg", "heading")}))
