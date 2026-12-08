"""Sixth batch of candidate HFE images: photo-like 3D scenes (Blender Cycles through the `bpy` package)
that need careful COUNTING of many small things that partly overlap or partly hide each other.
The mechanism is the one behind the public items the frontier models still fail (counting in a
photo-like scene with clutter / partial occlusion); the subjects are different: coins on a table,
stacks of poker chips, a heap of pencils, bottles on a shelf in two rows.

Every function returns (PIL image, gold). The gold comes from the scene construction, and the
Blender side checks it with a visibility pass: rays are cast from the camera through every second
pixel; for every counted object it records how many pixels it covers in the scene ("vis") and how
many it would cover if it were alone ("alone"). `LAST_META["vis"]` holds those numbers (full-
resolution pixels) and `LAST_META["ok"]` says whether every counted object passes the threshold.

The renderer runs in a separate Python 3.13 interpreter that has the `bpy` wheel (PyPI) installed;
set HFE_BPY to its python executable. This file is both the 3.11 front end and the Blender script
(`<bpy-python> gen6.py --blender spec.json out.png`). Helpers are copied from gen5.py."""
import json, math, os, subprocess, sys, tempfile

BPY = os.environ.get("HFE_BPY", "/tmp/claude-0/-home-user-kaggle-competitions/e14dc4c1-b1cc-5b07-bb7b-e4b5776308f1/scratchpad/data/hfe/venv313/bin/python")
LAST_META = {}
DRY = False  # True: build the scene and run only the visibility pass (LAST_META), no render


def _render(spec):
    from PIL import Image
    global LAST_META
    spec = dict(spec, dry=DRY)
    with tempfile.TemporaryDirectory() as td:
        sp, out = os.path.join(td, "spec.json"), os.path.join(td, "out.png")
        json.dump(spec, open(sp, "w"))
        r = subprocess.run([BPY, os.path.abspath(__file__), "--blender", sp, out], capture_output=True, text=True)
        if r.returncode or not os.path.exists(out + ".json"):
            raise RuntimeError("render failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
        LAST_META = json.load(open(out + ".json"))
        if spec.get("dry"):
            return None
        im = Image.open(out).convert("RGB"); im.load()
    return im


def _cam(az, el, dist, lens, W=1100, H=800, look=(0, 0, 0)):
    return dict(az=az, el=el, dist=dist, lens=lens, W=W, H=H, look=list(look))


# ---------------- family A: coins on a table, partly overlapping ----------------
def coins(n, overlap=True, metals=("silver", "gold", "copper"), spread=0.42, az=-90.0, el=55.0, dist=2.3, lens=50,
          min_free=0.5, min_pairs=10, cloth=(0.12, 0.16, 0.25), samples=48, seed=0):
    """n coins (radius 0.08-0.12) on a table. overlap=True: clustered, many coins rest partly on others,
    each coin keeps at least `min_free` of its face uncovered seen from above; overlap=False: no coin
    touches another (control). Gold = n."""
    spec = dict(kind="coins", n=n, overlap=overlap, metals=list(metals), spread=spread, min_free=min_free,
                min_pairs=min_pairs, cloth=list(cloth), seed=seed, samples=samples, cam=_cam(az, el, dist, lens))
    return _render(spec), str(n)


# ---------------- family B: stacks of poker chips ----------------
def chips(counts, colors=("red", "blue", "white", "green", "black"), jitter=0.012, az=-90.0, el=18.0, dist=3.6, lens=55,
          samples=48, seed=0):
    """Stacks of poker chips in a loose row on green felt; stack i has counts[i] chips, neighbouring
    chips in a stack never share a colour. Gold = the largest count (must be unique)."""
    assert sorted(counts)[-1] > sorted(counts)[-2]
    spec = dict(kind="chips", counts=list(counts), colors=list(colors), jitter=jitter, seed=seed, samples=samples,
                cam=_cam(az, el, dist, lens, look=(0, 0, 0.18)))
    return _render(spec), str(max(counts))


# ---------------- family C: a heap of pencils ----------------
def pencils(n, heap=True, colors=("yellow",), az=-90.0, el=55.0, dist=3.4, lens=50, samples=48, seed=0):
    """n pencils on a table. heap=True: dropped in a heap, many crossing (each pencil keeps both ends
    and >= 75% of its length uncovered seen from above); heap=False: lying side by side (control).
    Gold = n."""
    spec = dict(kind="pencils", n=n, heap=heap, colors=list(colors), seed=seed, samples=samples,
                cam=_cam(az, el, dist, lens))
    return _render(spec), str(n)


# ---------------- family D: bottles on a shelf, two rows ----------------
def shelf(front, back, colors=("green",), two_rows=True, behind=0, az=-90.0, el=8.0, dist=3.6, lens=45, samples=48, seed=0):
    """A wooden shelf with `front` short bottles in the front row and `back` tall bottles in the back
    row, the back ones standing in the gaps but partly hidden. two_rows=False puts all of them in one
    spaced row (control). Gold = front + back."""
    spec = dict(kind="shelf", front=front, back=back, colors=list(colors), two_rows=two_rows, behind=behind, seed=seed,
                samples=samples, cam=_cam(az, el, dist, lens, look=(0, 0, 0.42)))
    return _render(spec), str(front + back)


# =====================================================================================
# Blender side
# =====================================================================================
def _bl_main(spec, out):
    import bpy, bmesh
    from mathutils import Vector, Matrix
    from bpy_extras.object_utils import world_to_camera_view
    import random
    rnd = random.Random(spec.get("seed", 0))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"
    sc.cycles.samples = spec.get("samples", 48); sc.cycles.use_denoising = True
    cam = spec["cam"]
    sc.render.resolution_x, sc.render.resolution_y = cam["W"], cam["H"]
    sc.view_settings.view_transform = "Standard"
    coll = sc.collection
    D2R = math.radians
    GROUPS = {}  # counted object id -> list of mesh objects

    def tag(ob, gid):
        if gid:
            GROUPS.setdefault(gid, []).append(ob)
        return ob

    # ---- materials ----
    def mat(name, col, rough=0.5, metal=0.0, coat=0.0):
        m = bpy.data.materials.new(name); m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = rough
        b.inputs["Metallic"].default_value = metal
        if coat:
            b.inputs["Coat Weight"].default_value = coat
        return m

    def tex_mat(name, c1, c2, scale=(1, 1, 1), nscale=8.0, rough=0.6, bump=0.3, metal=0.0):
        m = bpy.data.materials.new(name); m.use_nodes = True
        nt = m.node_tree; N = nt.nodes; Lk = nt.links
        b = N["Principled BSDF"]; b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
        tc = N.new("ShaderNodeTexCoord"); mp = N.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = scale
        Lk.new(tc.outputs["Object"], mp.inputs["Vector"])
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

    def box(name, half, loc, m, rotz=0.0, parent=None, bevel=0.0, gid=None):
        me = bpy.data.meshes.new(name); bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=2.0); bmesh.ops.scale(bm, vec=Vector(half), verts=bm.verts)
        bm.to_mesh(me); bm.free()
        ob = obj_from(me, name, m, parent); ob.location = loc; ob.rotation_euler = (0, 0, rotz)
        if bevel:
            md = ob.modifiers.new("bv", "BEVEL"); md.width = bevel; md.segments = 3
        for p in me.polygons:
            p.use_smooth = bool(bevel)
        return tag(ob, gid)

    def cone(name, r1, r2, depth, loc, m, rot=(0, 0, 0), parent=None, seg=48, bevel=0.0, smooth=True, gid=None):
        me = bpy.data.meshes.new(name); bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r1, radius2=r2, depth=depth)
        bm.to_mesh(me); bm.free()
        ob = obj_from(me, name, m, parent); ob.location = loc; ob.rotation_euler = rot
        if bevel:
            md = ob.modifiers.new("bv", "BEVEL"); md.width = bevel; md.segments = 3; md.limit_method = "ANGLE"
        if smooth:
            for p in me.polygons:
                p.use_smooth = len(p.vertices) == 4
        return tag(ob, gid)

    def cyl(name, r, depth, loc, m, **kw):
        return cone(name, r, r, depth, loc, m, **kw)

    def empty(name, loc, rot):
        e = bpy.data.objects.new(name, None); coll.objects.link(e); e.location = loc; e.rotation_euler = rot
        return e

    def wood_mat(seed, light=False):
        m = bpy.data.materials.new("wood"); m.use_nodes = True
        nt = m.node_tree; N = nt.nodes; Lk = nt.links
        b = N["Principled BSDF"]; b.inputs["Roughness"].default_value = 0.35
        tc = N.new("ShaderNodeTexCoord"); mp = N.new("ShaderNodeMapping"); mp.inputs["Rotation"].default_value = (0, 0, D2R(25 + 40 * (seed % 3)))
        Lk.new(tc.outputs["Object"], mp.inputs["Vector"])
        br = N.new("ShaderNodeTexBrick"); br.inputs["Scale"].default_value = 1.0
        br.inputs["Brick Width"].default_value = 1.6; br.inputs["Row Height"].default_value = 0.2; br.inputs["Mortar Size"].default_value = 0.004
        c1, c2 = ((0.62, 0.45, 0.27), (0.7, 0.52, 0.32)) if light else ((0.42, 0.24, 0.11), (0.55, 0.34, 0.17))
        br.inputs["Color1"].default_value = (*c1, 1); br.inputs["Color2"].default_value = (*c2, 1)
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

    # ---- camera ----
    az, el = D2R(cam["az"]), D2R(cam["el"])
    look = Vector(cam["look"])
    cpos = look + cam["dist"] * Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    cd = bpy.data.cameras.new("cam"); cd.lens = cam["lens"]
    co = obj_from(cd, "cam"); co.location = cpos
    co.rotation_euler = (look - cpos).to_track_quat("-Z", "Y").to_euler()
    sc.camera = co

    # ---- light and world (soft) ----
    sd = bpy.data.lights.new("sun", "SUN"); sd.energy = 2.2; sd.angle = D2R(12)
    so = obj_from(sd, "sun"); so.rotation_euler = (D2R(35), D2R(8), D2R(cam["az"] + 140))
    ad = bpy.data.lights.new("fill", "AREA"); ad.energy = 260; ad.size = 4
    ao = obj_from(ad, "fill"); ao.location = cpos * 1.2 + Vector((0, 0, 2)); ao.rotation_euler = (look - ao.location).to_track_quat("-Z", "Y").to_euler()
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.75, 0.78, 0.82, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6

    kind = spec["kind"]
    meta = dict(kind=kind)
    thr_frac, thr_px = 0.4, 300  # pass: visible share of the object's own silhouette, and visible full-res pixels

    # ---------------------------------------------------------------- coins
    if kind == "coins":
        c0 = spec["cloth"]
        box("table", (25, 25, 0.01), (0, 0, -0.01), tex_mat("cloth", c0, [min(1, 1.35 * q + 0.03) for q in c0], nscale=220, rough=0.95, bump=0.35))
        n = spec["n"]; T = 0.012
        METAL = dict(silver=((0.78, 0.78, 0.76), (0.62, 0.62, 0.6)), gold=((0.85, 0.66, 0.3), (0.7, 0.52, 0.22)),
                     copper=((0.72, 0.4, 0.25), (0.55, 0.3, 0.18)))
        sizes = [0.085, 0.1, 0.115]

        def free_share(cs, i):  # share of coin i's face not covered by later coins (top view)
            x, y, r = cs[i][:3]; tot = fr = 0
            for a in range(0, 360, 20):
                for f in (0.15, 0.4, 0.62, 0.82, 0.96):
                    px, py = x + f * r * math.cos(D2R(a)), y + f * r * math.sin(D2R(a)); tot += 1
                    if not any(math.hypot(px - c[0], py - c[1]) < c[2] for c in cs[i + 1:]):
                        fr += 1
            return fr / tot

        best = None
        for attempt in range(4000):
            cs = []
            ok = True
            for i in range(n):
                r = rnd.choice(sizes)
                for _ in range(300):
                    if spec["overlap"] and cs and rnd.random() < 0.8:
                        c = rnd.choice(cs); d = rnd.uniform(0.95, 1.35) * (r + c[2]) * 0.6; a = rnd.uniform(0, 2 * math.pi)
                        x, y = c[0] + d * math.cos(a), c[1] + d * math.sin(a)
                    else:
                        x, y = rnd.uniform(-1, 1) * spec["spread"], rnd.uniform(-1, 1) * spec["spread"] * 0.75
                    if math.hypot(x / spec["spread"], y / (spec["spread"] * 0.75)) > 1.0:
                        continue
                    trial = cs + [(x, y, r)]
                    if not spec["overlap"]:
                        if any(math.hypot(x - c[0], y - c[1]) < r + c[2] + 0.03 for c in cs):
                            continue
                    else:
                        # no near-concentric overlaps, every earlier coin keeps enough of its face
                        if any(math.hypot(x - c[0], y - c[1]) < 0.75 * max(r, c[2]) for c in cs):
                            continue
                        if any(free_share(trial, j) < spec["min_free"] for j in range(len(cs))):
                            continue
                    cs.append((x, y, r)); break
                else:
                    ok = False; break
            if not ok:
                continue
            pairs = sum(1 for i in range(n) for j in range(i) if math.hypot(cs[i][0] - cs[j][0], cs[i][1] - cs[j][1]) < cs[i][2] + cs[j][2])
            if spec["overlap"] and pairs < spec["min_pairs"]:
                continue
            lv_ = []
            for i in range(n):
                lv_.append(1 + max((lv_[j] for j in range(i) if math.hypot(cs[i][0] - cs[j][0], cs[i][1] - cs[j][1]) < cs[i][2] + cs[j][2]), default=-1))
            if max(lv_) > 2:
                continue
            best = (cs, pairs); break
        assert best, "no coin layout"
        cs, pairs = best
        meta["overlap_pairs"] = pairs
        meta["top_free_share"] = [round(free_share(cs, i), 2) for i in range(n)]
        lev = []
        for i, (x, y, r) in enumerate(cs):
            under = [j for j in range(i) if math.hypot(x - cs[j][0], y - cs[j][1]) < r + cs[j][2]]
            lv = 1 + max((lev[j] for j in under), default=-1); lev.append(lv)
            # tilt a little towards the coins it rests on
            tilt = (0.0, 0.0)
            if under:
                ux = sum(cs[j][0] for j in under) / len(under) - x; uy = sum(cs[j][1] for j in under) / len(under) - y
                nn = math.hypot(ux, uy) or 1.0; tl = D2R(rnd.uniform(2.0, 4.0))
                tilt = (-uy / nn * tl, ux / nn * tl)  # rotate so the side towards the support is raised
            z = lv * T + T / 2 + (0.004 if under else 0.0)
            met = METAL[spec["metals"][i % len(spec["metals"])] if len(spec["metals"]) > 1 else spec["metals"][0]]
            m = tex_mat(f"coin{i}", met[0], met[1], nscale=40, rough=0.28, bump=0.15, metal=1.0)
            ob = cyl(f"coin{i}", r, T, (x, y, z), m, rot=(tilt[0], tilt[1], 0), seg=64, bevel=0.003, gid=f"coin{i}")
            cyl(f"rim{i}", r * 0.86, T + 0.0016, (0, 0, 0), m, seg=64, parent=ob, gid=f"coin{i}")  # raised face
        meta["levels"] = lev
        count_prefix = "coin"

    # ---------------------------------------------------------------- chips
    elif kind == "chips":
        felt = tex_mat("felt", (0.03, 0.25, 0.1), (0.05, 0.32, 0.13), nscale=120, rough=0.95, bump=0.4)
        box("table", (25, 25, 0.01), (0, 0, -0.01), felt)
        COL = dict(red=(0.7, 0.04, 0.04), blue=(0.04, 0.12, 0.6), white=(0.88, 0.88, 0.85), green=(0.05, 0.45, 0.12),
                   black=(0.03, 0.03, 0.03), yellow=(0.9, 0.7, 0.05))
        R, T = 0.19, 0.034
        counts = spec["counts"]; k = len(counts)
        gap = spec.get("gap", 0.5)  # centre-to-centre distance of neighbouring stacks (chip diameter 0.38)
        span = (k - 1) * gap
        mats = {c: mat("chip_" + c, COL[c], 0.45, coat=0.3) for c in spec["colors"]}
        inlay = mat("inlay", (0.9, 0.87, 0.78), 0.5)
        tall = counts.index(max(counts))
        band_px = []
        for s_, cnt in enumerate(counts):
            sx = -span / 2 + s_ * gap + rnd.uniform(-0.03, 0.03) * (gap >= 0.5); sy = rnd.uniform(-0.12, 0.12) * (1 if s_ % 2 else -1)
            prev = None
            for c in range(cnt):
                col = rnd.choice([q for q in spec["colors"] if q != prev] or list(spec["colors"])); prev = col  # one colour only: all chips the same
                x, y = sx + rnd.uniform(-1, 1) * spec["jitter"], sy + rnd.uniform(-1, 1) * spec["jitter"]
                z = T / 2 + c * T
                gid = f"chip{c}" if s_ == tall else None
                ob = cyl(f"s{s_}c{c}", R, T * 0.985, (x, y, z), mats[col], rot=(0, 0, rnd.uniform(0, 6.28)), seg=64, bevel=0.004, gid=gid)
                cone(f"s{s_}c{c}i", R * 0.7, R * 0.7, T * 0.985 + 0.002, (0, 0, 0), inlay, parent=ob, seg=64)  # inlay ring on top / bottom faces
            # projected thickness of one chip at the front of this stack
        meta["tallest_stack"] = tall
        count_prefix = "chip"
        thr_frac, thr_px = 0.0, 150  # a chip in a stack shows only its side band; the pass is by band height and pixels

    # ---------------------------------------------------------------- pencils
    elif kind == "pencils":
        box("table", (25, 25, 0.01), (0, 0, -0.01), wood_mat(spec["seed"], light=True))
        n = spec["n"]; L = 1.3; r = 0.026
        PCOL = dict(yellow=(0.92, 0.68, 0.05), red=(0.7, 0.05, 0.04), blue=(0.05, 0.2, 0.6), green=(0.05, 0.4, 0.12),
                    black=(0.04, 0.04, 0.04))

        def seg_dist(p, q, a, b):  # exact min distance between segments pq and ab
            def pd(x, a, b):
                ax, ay = b[0] - a[0], b[1] - a[1]; ll = ax * ax + ay * ay
                u = 0.0 if ll == 0 else max(0.0, min(1.0, ((x[0] - a[0]) * ax + (x[1] - a[1]) * ay) / ll))
                return math.hypot(x[0] - a[0] - u * ax, x[1] - a[1] - u * ay)
            def cr(o, a, b):
                return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
            if p != q and a != b and cr(p, q, a) * cr(p, q, b) < 0 and cr(a, b, p) * cr(a, b, q) < 0:
                return 0.0
            return min(pd(p, a, b), pd(q, a, b), pd(a, p, q), pd(b, p, q))

        def ends(p):
            x, y, a = p; c, s_ = math.cos(a), math.sin(a)
            return (x - L / 2 * c, y - L / 2 * s_), (x + L / 2 * c, y + L / 2 * s_)

        sq = math.sqrt(max(n, 11) / 11)  # heap area grows with the number of pencils
        if spec["heap"]:
            for attempt in range(5000):
                ps = []; fail = False
                for i in range(n):
                    for _ in range(400):
                        p = (rnd.uniform(-0.45, 0.45) * sq, rnd.uniform(-0.3, 0.3) * sq, rnd.uniform(0, math.pi))
                        e0, e1 = ends(p); okp = True
                        for q in ps:
                            f0, f1 = ends(q)
                            d = seg_dist(e0, e1, f0, f1)
                            da = abs((p[2] - q[2] + math.pi / 2) % math.pi - math.pi / 2)
                            if d < 2.5 * r and da < D2R(25):  # nearly parallel and touching: would read as one
                                okp = False; break
                            if d < 2.2 * r:
                                # crossing: both pencils' ends must stay clear of the other one
                                if min(seg_dist(e0, e0, f0, f1), seg_dist(e1, e1, f0, f1), seg_dist(f0, f0, e0, e1), seg_dist(f1, f1, e0, e1)) < 0.12:
                                    okp = False; break
                            elif d < 4 * r:  # nearly touching without crossing: ambiguous
                                okp = False; break
                        if okp:
                            ps.append(p); break
                    else:
                        fail = True; break
                if fail:
                    continue
                # crossings count and stacking levels
                cross = [[j for j in range(i) if seg_dist(*ends(ps[i]), *ends(ps[j])) < 2.2 * r] for i in range(n)]
                if sum(len(c) for c in cross) < n:  # want a real heap: about one crossing per pencil
                    continue
                lev = []
                for i in range(n):
                    lev.append(1 + max((lev[j] for j in cross[i]), default=-1))
                if max(lev) > 3:
                    continue
                break
            else:
                raise RuntimeError("no pencil heap")
            meta["crossings"] = sum(len(c) for c in cross)
        else:
            a0 = rnd.uniform(-0.15, 0.15)
            ps = [(-0.02 * math.sin(a0) + (i - (n - 1) / 2) * 0.085 * -math.sin(a0) + rnd.uniform(-0.06, 0.06) * math.cos(a0),
                   (i - (n - 1) / 2) * 0.085 * math.cos(a0) + rnd.uniform(-0.06, 0.06) * math.sin(a0), a0) for i in range(n)]
            lev = [0] * n
        wood = mat("pwood", (0.85, 0.65, 0.42), 0.7); lead = mat("lead", (0.06, 0.06, 0.07), 0.4)
        ferr = mat("ferrule", (0.75, 0.72, 0.6), 0.3, metal=1.0); eras = mat("eraser", (0.85, 0.4, 0.45), 0.8)
        pm = {c: mat("paint_" + c, PCOL[c], 0.35, coat=0.4) for c in spec["colors"]}
        for i, (x, y, a) in enumerate(ps):
            z = r + lev[i] * 2 * r * 0.95
            e = empty(f"pencil{i}", (x, y, z), (0, 0, a))
            # local +X = tip; body along X
            col = spec["colors"][i % len(spec["colors"])] if len(spec["colors"]) > 1 else spec["colors"][0]
            Lb = L * 0.80; xb = -L / 2 + 0.06 * L + Lb / 2
            g = f"pencil{i}"; Y = (0, D2R(90), 0)
            cyl("body", r, Lb, (xb, 0, 0), pm[col], rot=Y, seg=6, smooth=False, parent=e, gid=g)
            xe = xb + Lb / 2
            cone("wood", r * 0.93, r * 0.28, 0.11 * L, (xe + 0.055 * L, 0, 0), wood, rot=Y, parent=e, gid=g)
            cone("lead", r * 0.28, r * 0.03, 0.03 * L, (xe + 0.11 * L + 0.015 * L, 0, 0), lead, rot=Y, parent=e, gid=g)
            xf = -L / 2 + 0.02 * L
            cyl("ferrule", r * 1.02, 0.04 * L, (xf + 0.02 * L, 0, 0), ferr, rot=Y, parent=e, gid=g)
            cyl("eraser", r * 0.95, 0.03 * L, (xf - 0.005 * L, 0, 0), eras, rot=Y, parent=e, gid=g, bevel=0.004)
        meta["levels"] = lev
        count_prefix = "pencil"
        thr_frac = 0.6

    # ---------------------------------------------------------------- shelf
    elif kind == "shelf":
        wall = tex_mat("wall", (0.82, 0.8, 0.74), (0.88, 0.86, 0.8), nscale=30, rough=0.9, bump=0.2)
        box("wall", (6, 0.01, 4), (0, 0.6, 2), wall)
        box("floor", (6, 6, 0.01), (0, 0, -1.2), mat("floor", (0.3, 0.28, 0.26), 0.8))
        BCOL = dict(green=(0.05, 0.22, 0.07), brown=(0.28, 0.12, 0.03), blue=(0.04, 0.1, 0.35), white=(0.85, 0.85, 0.82),
                    amber=(0.5, 0.25, 0.04))
        bm_ = {c: mat("bottle_" + c, BCOL[c], 0.12, coat=0.6) for c in spec["colors"]}
        capm = mat("cap", (0.75, 0.72, 0.65), 0.3, metal=1.0)
        lab = mat("label", (0.92, 0.88, 0.76), 0.8)
        nf, nb = spec["front"], spec["back"]
        Wd = 0.31 * max(nf, nb) + 0.4 if spec["two_rows"] else 0.27 * (nf + nb) + 0.3
        box("board", (Wd / 2, 0.42, 0.025), (0, 0.18, -0.025), wood_mat(spec["seed"], light=True), bevel=0.006)

        def bottle(gid, x, y, h, r, col, z0=0.0):
            # body, shoulder, neck, cap, paper label without text
            hb = 0.62 * h
            cyl("body", r, hb, (x, y, z0 + hb / 2), bm_[col], seg=48, bevel=0.01, gid=gid)
            cone("shoulder", r, r * 0.38, 0.16 * h, (x, y, z0 + hb + 0.08 * h), bm_[col], seg=48, gid=gid)
            cyl("neck", r * 0.38, 0.16 * h, (x, y, z0 + hb + 0.16 * h + 0.08 * h), bm_[col], seg=32, gid=gid)
            cyl("cap", r * 0.43, 0.06 * h, (x, y, z0 + h - 0.03 * h), capm, seg=32, bevel=0.004, gid=gid)
            cyl("label", r * 1.006, 0.3 * hb, (x, y, z0 + 0.45 * hb), lab, seg=48, gid=gid)

        k = 0
        if spec["two_rows"]:
            pf = (Wd - 0.4) / nf
            xs_f = [-Wd / 2 + 0.2 + pf * (i + 0.5) + rnd.uniform(-0.03, 0.03) for i in range(nf)]
            pb = (Wd - 0.4) / nb
            xs_b = [-Wd / 2 + 0.2 + pb * (i + 0.5) + rnd.uniform(-0.04, 0.04) for i in range(nb)]
            # `behind` back bottles stand (almost) right behind a front bottle: only their upper part shows
            # (aligned along the camera's line of sight: the back row is farther away, so scale x)
            cy = cpos.y; par = (0.27 - cy) / (-0.1 - cy)
            for i in rnd.sample(range(nb), nb):
                if sum(1 for xb in xs_b if min(abs(xb - xf * par) for xf in xs_f) < 0.03) >= spec["behind"]:
                    break
                xf = min(xs_f, key=lambda q: abs(q * par - xs_b[i])) * par + rnd.uniform(-0.02, 0.02)
                if all(abs(xf - xs_b[j]) > 0.2 for j in range(nb) if j != i):
                    xs_b[i] = xf
            meta["behind"] = sum(1 for xb in xs_b if min(abs(xb - xf * par) for xf in xs_f) < 0.03)
            RZ = 0.12  # the back row stands on a wooden step, so even a bottle right behind a front one shows its upper half
            box("step", (Wd / 2, 0.15, RZ / 2), (0, 0.3, RZ / 2), wood_mat(spec["seed"] + 1, light=True), bevel=0.006)
            for x in xs_b:
                bottle(f"bottle{k}", x, 0.27, rnd.uniform(0.66, 0.72), 0.085, spec["colors"][k % len(spec["colors"])], z0=RZ); k += 1
            for x in xs_f:
                bottle(f"bottle{k}", x, -0.1, rnd.uniform(0.46, 0.52), 0.095, spec["colors"][k % len(spec["colors"])]); k += 1
        else:
            n = nf + nb; p = (Wd - 0.3) / n
            hs = [rnd.uniform(0.74, 0.8)] * nb + [rnd.uniform(0.46, 0.52)] * nf
            rnd.shuffle(hs)
            for i in range(n):
                tall = hs[i] > 0.6
                bottle(f"bottle{k}", -Wd / 2 + 0.15 + p * (i + 0.5), 0.05, hs[i], 0.085 if tall else 0.095, spec["colors"][k % len(spec["colors"])]); k += 1
        count_prefix = "bottle"

    # ---- visibility pass: cast a ray through every second pixel ----
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    W, H = cam["W"], cam["H"]; ST = 2
    fr = cd.view_frame(scene=sc)  # top-right, bottom-right, bottom-left, top-left (camera space)
    tr, br_, bl, tl = [Vector(v) for v in fr]
    R3 = co.matrix_world.to_3x3()
    o = co.matrix_world.translation.copy()

    def ray(px, py):  # pixel centre (px right, py down) -> world direction
        u, v = (px + 0.5) / W, 1 - (py + 0.5) / H
        return (R3 @ (bl + u * (br_ - bl) + v * (tl - bl))).normalized()

    # one BVH of all world-space triangles (Scene.ray_cast rebuilds its trees on every call: far too slow)
    from mathutils.bvhtree import BVHTree
    gid_of = {}
    for g, obs in GROUPS.items():
        for ob in obs:
            gid_of[ob.name] = g
    allv, allp, owner = [], [], []
    gv, gp = {g: [] for g in GROUPS}, {g: [] for g in GROUPS}
    for ob in sc.objects:
        if ob.type not in ("MESH", "FONT"):
            continue
        ev = ob.evaluated_get(dg); me = ev.to_mesh(); M = ob.matrix_world
        vs = [M @ v.co for v in me.vertices]; g = gid_of.get(ob.name)
        base = len(allv); allv += vs
        gb = len(gv[g]) if g else 0
        if g:
            gv[g] += vs
        for p in me.polygons:
            allp.append([base + i for i in p.vertices]); owner.append(g)
            if g:
                gp[g].append([gb + i for i in p.vertices])
        ev.to_mesh_clear()
    tree = BVHTree.FromPolygons(allv, allp)
    vis = {g: 0 for g in GROUPS}
    for py in range(0, H, ST):
        for px in range(0, W, ST):
            loc, nrm, idx, dist = tree.ray_cast(o, ray(px, py))
            if idx is not None and owner[idx]:
                vis[owner[idx]] += 1
    alone = {}
    for g in GROUPS:
        t1 = BVHTree.FromPolygons(gv[g], gp[g])
        us, vs = [], []
        for v in gv[g]:
            p = world_to_camera_view(sc, co, v); us.append(p.x * W); vs.append((1 - p.y) * H)
        x0, x1 = max(0, int(min(us)) - 2), min(W, int(max(us)) + 3)
        y0, y1 = max(0, int(min(vs)) - 2), min(H, int(max(vs)) + 3)
        cnt = 0
        for py in range(y0 - y0 % ST, y1, ST):
            for px in range(x0 - x0 % ST, x1, ST):
                if t1.ray_cast(o, ray(px, py))[2] is not None:
                    cnt += 1
        alone[g] = cnt
    S2 = ST * ST
    V = {g: [vis[g] * S2, alone[g] * S2, round(vis[g] / alone[g], 2) if alone[g] else 0.0] for g in sorted(GROUPS, key=lambda s: int(s.lstrip("abcdefghijklmnopqrstuvwxyz")))}
    meta["vis"] = V
    meta["n_counted"] = len(V)
    meta["min_frac"] = min(v[2] for v in V.values())
    meta["min_px"] = min(v[0] for v in V.values())
    if kind == "chips":
        # visible band height of every chip of the tallest stack: front edge (towards the camera) bottom/top
        cd2 = Vector((cpos.x, cpos.y, 0)).normalized()
        bands = []
        for g, obs in GROUPS.items():
            ob = obs[0]; c = ob.matrix_world.translation
            f = c + cd2 * R
            a = world_to_camera_view(sc, co, Vector((f.x, f.y, c.z - T / 2))); b = world_to_camera_view(sc, co, Vector((f.x, f.y, c.z + T / 2)))
            bands.append(round((a.y - b.y) * -H, 1))
        meta["min_band_px"] = min(bands)
        meta["ok"] = meta["min_px"] >= thr_px and meta["min_band_px"] >= 6
    else:
        meta["ok"] = meta["min_frac"] >= thr_frac and meta["min_px"] >= thr_px
    meta["thr"] = [thr_frac, thr_px]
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
        coins_hard=lambda: coins(13, overlap=True, seed=1),
        coins_ctrl=lambda: coins(13, overlap=False, spread=0.6, seed=1),
        chips_hard=lambda: chips((8, 13, 10, 11), seed=1),
        pencils_hard=lambda: pencils(11, heap=True, seed=1),
        pencils_ctrl=lambda: pencils(11, heap=False, seed=1),
        shelf_hard=lambda: shelf(6, 6, seed=1),
        shelf_ctrl=lambda: shelf(6, 6, two_rows=False, dist=5.0, seed=1),
    )
    only = sys.argv[2:] or list(jobs)
    for k in only:
        im, g = jobs[k]()
        im.save(f"{out}/{k}.png")
        print(k, "gold", g, json.dumps({x: LAST_META.get(x) for x in ("ok", "n_counted", "min_frac", "min_px", "min_band_px", "overlap_pairs", "crossings")}), flush=True)
