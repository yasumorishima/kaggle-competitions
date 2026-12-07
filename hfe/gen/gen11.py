"""Eleventh batch of candidate HFE images: busy, photo-like scenes (30-60 everyday objects with realistic
materials, soft shadows, no depth of field, mild lens perspective) and plain single-skill questions whose
answer needs one SMALL DETAIL among the clutter. Lead from the public items the frontier models still fail
(442, 450: photo-like busy scenes with small details); rounds 3-10 showed that clean renders get solved.

  mugs     - kitchen counter: "How many of the mugs have their handle pointing to the left?"
             Gold = mugs whose handle projects clearly to the image left (checked on the projection).
  scissors - messy desk: "How many pairs of scissors are on the desk?" Some lie partly under papers.
             Gold = number of scissors; each keeps >= 35% of its own silhouette and a visible handle ring.
  shelf    - toy shelf, 4 shelves: "Which shelf has the most red items?" Gold = the shelf with the unique
             largest number of red items; every red item is >= 50% visible (orange / pink items as near colours).
  drawer   - tool chest with many drawers and tools on top: "Which drawer is slightly open?" Gold = its
             number counted from the top; the side strip of the open drawer is visible (ray count).

All randomness is drawn on the front end; the Blender side builds the objects it is given and reports a
visibility pass (rays through every second pixel; per counted group: visible pixels, pixels when alone, and
the share) plus projected 2D points in LAST_META. Renderer: Blender `bpy` in a separate Python 3.13
(HFE_BPY, as gen6/gen9/gen10). This file is the front end and the Blender script (`--blender spec.json out.png`)."""
import json, math, os, random, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen6  # noqa: E402  (interpreter path, camera spec)

LAST_META = {}
DRY = False  # True: build the scene and run only the checks (LAST_META), no render; returns None
COL = dict(red=(0.72, 0.03, 0.03), orange=(0.95, 0.32, 0.02), pink=(0.95, 0.4, 0.55), yellow=(0.9, 0.72, 0.03),
           green=(0.05, 0.42, 0.1), blue=(0.03, 0.12, 0.6), lightblue=(0.3, 0.55, 0.85), purple=(0.3, 0.06, 0.45),
           white=(0.86, 0.86, 0.84), cream=(0.85, 0.78, 0.6), grey=(0.4, 0.4, 0.42), black=(0.03, 0.03, 0.03),
           brown=(0.3, 0.14, 0.05), teal=(0.03, 0.35, 0.35), steel=(0.7, 0.7, 0.72), kraft=(0.55, 0.38, 0.2))
NONRED = ["orange", "pink", "yellow", "green", "blue", "lightblue", "purple", "white", "cream", "grey", "black", "brown", "teal"]


def _render(spec):
    from PIL import Image
    global LAST_META
    spec = dict(spec, dry=DRY)
    with tempfile.TemporaryDirectory() as td:
        sp, out = os.path.join(td, "spec.json"), os.path.join(td, "out.png")
        json.dump(spec, open(sp, "w"))
        r = subprocess.run([gen6.BPY, os.path.abspath(__file__), "--blender", sp, out], capture_output=True, text=True)
        if r.returncode or not os.path.exists(out + ".json"):
            raise RuntimeError("render failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
        LAST_META = json.load(open(out + ".json"))
        if DRY:
            return None
        im = Image.open(out).convert("RGB"); im.load()
    return im


# ------------------------------------------------------------------ clutter on a surface
def _place(rnd, objs, n, region, kinds, keep=(), tries=400):
    """Add n clutter objects with footprint radius rad inside region (x0, x1, y0, y1) without overlapping
    the footprints already in objs or `keep` circles (x, y, r)."""
    x0, x1, y0, y1 = region
    for _ in range(n):
        k = rnd.choice(kinds)
        o = _clutter(rnd, k)
        for _t in range(tries):
            x, y = rnd.uniform(x0 + o["rad"], x1 - o["rad"]), rnd.uniform(y0 + o["rad"], y1 - o["rad"])
            if all(math.hypot(x - q["x"], y - q["y"]) > o["rad"] + q["rad"] + 0.01 for q in objs) and \
               all(math.hypot(x - c[0], y - c[1]) > o["rad"] + c[2] for c in keep):
                o["x"], o["y"] = x, y; objs.append(o); break
    return objs


def _clutter(rnd, k):
    c = lambda pool=NONRED: rnd.choice(pool)
    rz = rnd.uniform(0, 360)
    if k == "can":
        r = rnd.uniform(0.033, 0.04); return dict(t="cyl", r=r, h=rnd.uniform(0.1, 0.13), col=c(), metal_top=True, rad=r, rz=rz)
    if k == "jar":
        r = rnd.uniform(0.04, 0.055); return dict(t="jar", r=r, h=rnd.uniform(0.09, 0.15), col=c(["cream", "brown", "yellow", "orange", "green"]), lid=c(["white", "steel", "black", "green", "blue"]), rad=r, rz=rz)
    if k == "bottle":
        r = rnd.uniform(0.03, 0.04); return dict(t="bottle", r=r, h=rnd.uniform(0.22, 0.3), col=c(["green", "brown", "teal", "white", "blue"]), rad=r, rz=rz)
    if k == "box":
        a, b = rnd.uniform(0.04, 0.09), rnd.uniform(0.03, 0.06)
        return dict(t="box", hx=a, hy=b, hz=rnd.uniform(0.02, 0.12), col=c(), rad=math.hypot(a, b), rz=rz)
    if k == "fruit":
        r = rnd.uniform(0.03, 0.042); return dict(t="ball", r=r, col=c(["orange", "yellow", "green"]), stem=True, rad=r, rz=rz)
    if k == "plate":
        r = rnd.uniform(0.09, 0.12); return dict(t="plate", r=r, col=c(["white", "cream", "lightblue"]), rad=r, rz=rz)
    if k == "bowl":
        r = rnd.uniform(0.06, 0.08); return dict(t="bowl", r=r, col=c(["white", "cream", "blue", "green"]), rad=r, rz=rz)
    if k == "pen":
        L = rnd.uniform(0.13, 0.15); return dict(t="pen", L=L, col=c(["blue", "black", "white", "green", "yellow"]), rad=L / 2, rz=rz, flat=True)
    if k == "book":
        a, b = rnd.uniform(0.07, 0.11), rnd.uniform(0.1, 0.14)
        return dict(t="box", hx=a, hy=b, hz=rnd.uniform(0.006, 0.02), col=c(), rad=math.hypot(a, b), rz=rz, flat=True)
    if k == "pad":
        a = rnd.uniform(0.035, 0.04); return dict(t="box", hx=a, hy=a, hz=rnd.uniform(0.004, 0.01), col=c(["yellow", "pink", "lightblue", "green"]), rad=a * 1.42, rz=rz, flat=True)
    if k == "tape":
        return dict(t="tape", r=0.04, col=c(["white", "grey", "brown"]), rad=0.045, rz=rz)
    if k == "stapler":
        return dict(t="box", hx=0.075, hy=0.02, hz=0.025, col=c(["black", "grey", "blue"]), rad=0.08, rz=rz, bevel=0.008)
    if k == "cup":
        r = rnd.uniform(0.035, 0.042); return dict(t="cup", r=r, h=rnd.uniform(0.09, 0.11), col=c(["white", "grey", "black", "blue", "green"]), rad=r, rz=rz)
    if k == "ball":
        r = rnd.uniform(0.03, 0.05); return dict(t="ball", r=r, col=c(), rad=r, rz=rz)
    if k == "block":
        a = rnd.uniform(0.025, 0.04); return dict(t="box", hx=a, hy=a, hz=a, col=c(), rad=a * 1.42, rz=rz, bevel=0.003)
    if k == "car":
        return dict(t="car", col=c(), rad=0.06, rz=rz)
    if k == "tool":  # screwdriver / wrench-like long thing lying flat
        L = rnd.uniform(0.16, 0.24); return dict(t="tool", L=L, col=c(["red", "yellow", "black", "blue", "orange"]), rad=L / 2, rz=rz, flat=True)
    raise KeyError(k)


def _camera(az, el, dist, lens=35, W=1280, H=960, look=(0, 0, 0)):
    return gen6._cam(az, el, dist, lens, W=W, H=H, look=look)


# ------------------------------------------------------------------ A. mugs on a kitchen counter
def mugs(dirs, n_clutter=36, seed=0, samples=64, el=38.0, dist=1.55, spread=(0.62, 0.36), hide=True, lens=35):
    """dirs: handle direction per mug, 'L' (image left), 'R' (image right) or 'B' (away from the camera:
    the handle hides behind the mug - a distractor that is neither). Gold = number of 'L'."""
    rnd = random.Random(seed)
    objs = []
    sx, sy = spread
    for i, d in enumerate(dirs):
        r = rnd.uniform(0.038, 0.045)
        base = dict(L=180.0, R=0.0, B=90.0)[d] + (rnd.uniform(-22, 22) if d != "B" else rnd.uniform(-6, 6))
        o = dict(t="mug", r=r, h=rnd.uniform(0.085, 0.1), col=rnd.choice(["white", "red", "blue", "yellow", "green", "cream", "teal", "grey", "black", "orange"]),
                 yaw=base, gid=f"mug{i}", dir=d, rad=r + 0.035)
        for _ in range(500):
            x, y = rnd.uniform(-sx, sx), rnd.uniform(-sy, sy)
            if all(math.hypot(x - q["x"], y - q["y"]) > o["rad"] + q["rad"] + 0.02 for q in objs):
                o["x"], o["y"] = x, y; objs.append(o); break
        else:
            raise RuntimeError("no mug spot")
        if d == "B":  # straight away from the camera (ground-plane direction from the camera), +-4 deg
            cy = 0.02 - dist * math.cos(math.radians(el))
            o["yaw"] = math.degrees(math.atan2(o["y"] - cy, o["x"])) + rnd.uniform(-4, 4)
    kinds = ["can", "jar", "bottle", "box", "fruit", "plate", "bowl", "cup", "jar", "bottle", "fruit"]
    _place(rnd, objs, n_clutter, (-sx - 0.08, sx + 0.08, -sy - 0.06, sy + 0.12), kinds)
    spec = dict(kind="mugs", objs=objs, seed=seed, samples=samples, surface="counter",
                cam=_camera(-90.0, el, dist, lens=lens, look=(0, 0.02, 0.02)))
    im = _render(spec)
    return im, str(sum(1 for d in dirs if d == "L"))


# ------------------------------------------------------------------ B. scissors on a messy desk
def scissors(n, covered, n_clutter=40, n_papers=6, seed=0, samples=64, el=50.0, dist=1.6, lens=35, spread=(0.6, 0.38)):
    """n scissors lying on a desk; the first `covered` of them get a sheet of paper laid partly over them
    (blades or one side hidden). Other clutter: pens, books, pads, tape, stapler, cups, papers."""
    rnd = random.Random(seed)
    objs = []
    sx, sy = spread
    for i in range(n):
        o = dict(t="scissors", L=rnd.uniform(0.17, 0.21), open=rnd.uniform(4, 22), col=rnd.choice(["red", "orange", "black", "blue", "green", "yellow"]),
                 gid=f"sc{i}", rz=rnd.uniform(0, 360), rad=0.1)
        for _ in range(500):
            x, y = rnd.uniform(-sx, sx), rnd.uniform(-sy, sy)
            if all(math.hypot(x - q["x"], y - q["y"]) > o["rad"] + q["rad"] + 0.03 for q in objs):
                o["x"], o["y"] = x, y; objs.append(o); break
        else:
            raise RuntimeError("no scissors spot")
    papers = []
    for i in range(covered):  # a sheet whose edge crosses the scissors' middle
        s = objs[i]; a = rnd.uniform(0, 2 * math.pi); off = rnd.uniform(0.1, 0.13)
        # the sheet rests on the scissors (1.6 cm up at the scissors' centre) and slopes down to the desk at its far edge
        hz = 0.016; tilt = math.degrees(math.atan2(hz, off + 0.105))
        papers.append(dict(t="paper", x=s["x"] + off * math.cos(a), y=s["y"] + off * math.sin(a), rz=math.degrees(a),
                           z=hz * 0.105 / (off + 0.105) + 0.001 * i, tilt=tilt, col=rnd.choice(["white", "white", "cream", "lightblue"]), rad=0.0))
    for i in range(n_papers - covered):
        papers.append(dict(t="paper", x=rnd.uniform(-sx, sx), y=rnd.uniform(-sy, sy), rz=rnd.uniform(0, 360), z=0.0005 + 0.0008 * i,
                           col=rnd.choice(["white", "cream", "white"]), rad=0.0, under=True))
    kinds = ["pen", "pen", "pen", "book", "pad", "tape", "stapler", "cup", "box", "pen", "pad", "book"]
    keep = [(s["x"], s["y"], 0.11) for s in objs] + [(p["x"], p["y"], 0.05) for p in papers if not p.get("under")]
    _place(rnd, objs, n_clutter, (-sx - 0.1, sx + 0.1, -sy - 0.08, sy + 0.12), kinds, keep=keep)
    spec = dict(kind="scissors", objs=objs + papers, seed=seed, samples=samples, surface="desk",
                cam=_camera(-90.0, el, dist, lens=lens, look=(0, 0.02, 0.0)))
    im = _render(spec)
    return im, str(n)


# ------------------------------------------------------------------ C. toy shelf, which shelf has most red items
SHELF_NAMES = ["top", "second", "third", "bottom"]


def shelf(reds, others, seed=0, samples=64, el=6.0, dist=2.25, lens=35, near=True):
    """A bookcase with 4 shelves (top to bottom); shelf s holds reds[s] red toys and others[s] toys of
    other colours (orange / pink included when near=True), shuffled along the shelf, some in a second row.
    Gold = name of the shelf with the unique most red items."""
    assert len(reds) == 4 and sorted(reds)[-1] > sorted(reds)[-2]
    rnd = random.Random(seed)
    objs = []; Wd = 1.1
    kinds = ["ball", "block", "car", "cup", "box", "jar", "can", "bottle", "block", "ball"]
    for s in range(4):
        z0 = 0.06 + (3 - s) * 0.36  # top of shelf board s
        cols = ["red"] * reds[s] + [rnd.choice(NONRED if near else [q for q in NONRED if q not in ("orange", "pink")]) for _ in range(others[s])]
        rnd.shuffle(cols)
        # positions: front row and back row, left to right
        xs = []
        n = len(cols); fr = n // 2 + 1  # back-row items stand in the gaps between front-row items
        for j in range(n):
            row = 0 if j < fr else 1
            jj = j if row == 0 else j - fr
            x = -Wd / 2 + 0.07 + (Wd - 0.14) * (jj + (0.5 if row == 0 else 1.0)) / fr + rnd.uniform(-0.012, 0.012)
            xs.append((x, -0.07 if row == 0 else 0.07))
        for j, col in enumerate(cols):
            o = _clutter(rnd, rnd.choice(kinds)); o["col"] = col
            if o["t"] == "bottle": o["h"] = min(o["h"], 0.24)
            if o["t"] == "jar": o["lid"] = col
            o["x"], o["y"] = xs[j][0], xs[j][1]; o["z0"] = z0
            o["gid"] = f"s{s}_{j}" + ("_red" if col == "red" else "")
            objs.append(o)
    spec = dict(kind="shelf", objs=objs, seed=seed, samples=samples, surface="shelf", Wd=Wd,
                cam=_camera(-90.0, el, dist, lens=lens, look=(0, 0, 0.72), W=1000, H=1150))
    im = _render(spec)
    best = max(range(4), key=lambda s: reds[s])
    return im, SHELF_NAMES[best]


# ------------------------------------------------------------------ D. tool chest, which drawer is open
def drawers(heights, open_i, open_m, seed=0, samples=64, az=-62.0, el=22.0, dist=2.2, lens=35, n_top=14, n_floor=14):
    """A tool chest of len(heights) drawers (heights from the top, m), drawer open_i (0 = top) pulled out by
    open_m. Tools and boxes on top of the chest and on the floor in front. Gold = open_i + 1."""
    rnd = random.Random(seed)
    top = []
    Wc, Dc = 0.7, 0.45
    _place(rnd, top, n_top, (-Wc / 2 + 0.02, Wc / 2 - 0.02, -Dc / 2 + 0.02, Dc / 2 - 0.02), ["tool", "tool", "box", "can", "tape", "jar", "tool", "box"])
    floor = []
    _place(rnd, floor, n_floor, (-0.9, 0.9, -0.85, -0.3), ["box", "can", "tool", "bottle", "jar", "box", "tape"])
    spec = dict(kind="drawers", heights=list(heights), open_i=open_i, open_m=open_m, Wc=Wc, Dc=Dc, top=top, floor=floor,
                seed=seed, samples=samples, surface="floor", handle=rnd.choice(["steel", "black"]),
                chest=rnd.choice(["red", "blue", "grey", "green"]),
                cam=_camera(az, el, dist, lens=lens, look=(0, 0, sum(heights) / 2 + 0.08), W=1000, H=1150))
    im = _render(spec)
    return im, str(open_i + 1)


# =====================================================================================
# Blender side
# =====================================================================================
def _bl_main(spec, out):
    import bpy, bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from bpy_extras.object_utils import world_to_camera_view
    rnd = random.Random(spec.get("seed", 0))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"
    sc.cycles.samples = spec.get("samples", 64); sc.cycles.use_denoising = True
    cam = spec["cam"]
    sc.render.resolution_x, sc.render.resolution_y = cam["W"], cam["H"]
    sc.view_settings.view_transform = "Standard"
    coll = sc.collection
    D2R = math.radians
    GROUPS = {}
    MATS = {}

    def tag(ob, gid):
        if gid:
            GROUPS.setdefault(gid, []).append(ob)
        return ob

    def mat(col, rough=0.45, metal=0.0, coat=0.0, noise=0.0, nscale=60.0, key=None):
        key = key or (tuple(col), rough, metal, coat, noise, nscale)
        if key in MATS:
            return MATS[key]
        m = bpy.data.materials.new("m"); m.use_nodes = True
        nt = m.node_tree; b = nt.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = rough
        b.inputs["Metallic"].default_value = metal
        if coat:
            b.inputs["Coat Weight"].default_value = coat
        if noise:
            t = nt.nodes.new("ShaderNodeTexNoise"); t.inputs["Scale"].default_value = nscale; t.inputs["Detail"].default_value = 6.0
            cr = nt.nodes.new("ShaderNodeValToRGB")
            cr.color_ramp.elements[0].color = (*[q * 0.85 for q in col], 1); cr.color_ramp.elements[1].color = (*[min(1, q * 1.12) for q in col], 1)
            nt.links.new(t.outputs["Fac"], cr.inputs["Fac"]); nt.links.new(cr.outputs["Color"], b.inputs["Base Color"])
            bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = noise * 0.5
            nt.links.new(t.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
        MATS[key] = m
        return m

    def C(name):
        return COL[name]

    def mk(me, m, loc, rot=(0, 0, 0), parent=None, gid=None):
        ob = bpy.data.objects.new("o", me); coll.objects.link(ob)
        ob.data.materials.append(m)
        if parent is not None:
            ob.parent = parent
        ob.location = loc; ob.rotation_euler = rot
        return tag(ob, gid)

    def box(half, loc, m, rot=(0, 0, 0), bevel=0.0, parent=None, gid=None):
        me = bpy.data.meshes.new("b"); bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=2.0); bmesh.ops.scale(bm, vec=Vector(half), verts=bm.verts)
        bm.to_mesh(me); bm.free()
        ob = mk(me, m, loc, rot, parent, gid)
        if bevel:
            md = ob.modifiers.new("bv", "BEVEL"); md.width = bevel; md.segments = 3
            for p in me.polygons:
                p.use_smooth = True
        return ob

    def cone(r1, r2, depth, loc, m, rot=(0, 0, 0), seg=48, bevel=0.0, parent=None, gid=None, smooth=True):
        me = bpy.data.meshes.new("c"); bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r1, radius2=r2, depth=depth)
        bm.to_mesh(me); bm.free()
        ob = mk(me, m, loc, rot, parent, gid)
        if bevel:
            md = ob.modifiers.new("bv", "BEVEL"); md.width = bevel; md.segments = 2; md.limit_method = "ANGLE"
        if smooth:
            for p in me.polygons:
                p.use_smooth = len(p.vertices) == 4
        return ob

    def cyl(r, depth, loc, m, **kw):
        return cone(r, r, depth, loc, m, **kw)

    def sphere(r, loc, m, parent=None, gid=None, scale=(1, 1, 1)):
        me = bpy.data.meshes.new("s"); bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=r)
        bm.to_mesh(me); bm.free()
        for p in me.polygons:
            p.use_smooth = True
        ob = mk(me, m, loc, (0, 0, 0), parent, gid); ob.scale = scale
        return ob

    def torus(R, r, loc, m, rot=(0, 0, 0), parent=None, gid=None, scale=(1, 1, 1)):
        me = bpy.data.meshes.new("t"); bm = bmesh.new()
        S, s_ = 32, 12
        rows = []
        for i in range(S):
            a = 2 * math.pi * i / S; row = []
            for j in range(s_):
                b = 2 * math.pi * j / s_
                row.append(bm.verts.new(((R + r * math.cos(b)) * math.cos(a), (R + r * math.cos(b)) * math.sin(a), r * math.sin(b))))
            rows.append(row)
        for i in range(S):
            for j in range(s_):
                bm.faces.new((rows[i][j], rows[(i + 1) % S][j], rows[(i + 1) % S][(j + 1) % s_], rows[i][(j + 1) % s_]))
        bm.to_mesh(me); bm.free()
        for p in me.polygons:
            p.use_smooth = True
        ob = mk(me, m, loc, rot, parent, gid); ob.scale = scale
        return ob

    def empty(loc, rotz=0.0, z=0.0):
        e = bpy.data.objects.new("e", None); coll.objects.link(e); e.location = (loc[0], loc[1], z); e.rotation_euler = (0, 0, D2R(rotz))
        return e

    # ---- generic object builder (local origin at the footprint centre on the surface) ----
    def build(o, z0=0.0):
        t = o["t"]; g = o.get("gid"); col = C(o["col"]) if "col" in o else None
        e = empty((o["x"], o["y"]), o.get("rz", 0.0), z0 + o.get("z", 0.0))
        if t == "cyl":
            cyl(o["r"], o["h"], (0, 0, o["h"] / 2), mat(col, 0.35, coat=0.4), parent=e, gid=g, bevel=0.003)
            cyl(o["r"] * 0.92, 0.004, (0, 0, o["h"] + 0.001), mat(C("steel"), 0.25, metal=1.0), parent=e, gid=g)
        elif t == "jar":
            cyl(o["r"], o["h"] * 0.86, (0, 0, o["h"] * 0.43), mat(col, 0.3, coat=0.5), parent=e, gid=g, bevel=0.006)
            cyl(o["r"] * 1.03, o["h"] * 0.14, (0, 0, o["h"] * 0.93), mat(C(o["lid"]), 0.35, metal=0.6 if o["lid"] == "steel" else 0.0), parent=e, gid=g, bevel=0.003)
        elif t == "bottle":
            h, r = o["h"], o["r"]; m = mat(col, 0.12, coat=0.6)
            cyl(r, 0.6 * h, (0, 0, 0.3 * h), m, parent=e, gid=g, bevel=0.006)
            cone(r, r * 0.38, 0.15 * h, (0, 0, 0.675 * h), m, parent=e, gid=g)
            cyl(r * 0.38, 0.2 * h, (0, 0, 0.85 * h), m, parent=e, gid=g)
            cyl(r * 0.43, 0.05 * h, (0, 0, 0.975 * h), mat(C("steel"), 0.3, metal=1.0), parent=e, gid=g)
            cyl(r * 1.005, 0.25 * h, (0, 0, 0.3 * h), mat(C("cream"), 0.8), parent=e, gid=g)
        elif t == "box":
            box((o["hx"], o["hy"], o["hz"]), (0, 0, o["hz"]), mat(col, 0.55, noise=0.3, nscale=40), parent=e, gid=g, bevel=o.get("bevel", 0.002))
        elif t == "ball":
            sphere(o["r"], (0, 0, o["r"]), mat(col, 0.4, coat=0.3), parent=e, gid=g)
            if o.get("stem"):
                cyl(0.003, 0.015, (0, 0, 2 * o["r"] + 0.004), mat(C("brown"), 0.8), parent=e, gid=g)
        elif t == "plate":
            r = o["r"]; m = mat(col, 0.2, coat=0.6)
            cone(r * 0.6, r, 0.018, (0, 0, 0.009), m, parent=e, gid=g, bevel=0.002)
        elif t == "bowl":
            r = o["r"]; m = mat(col, 0.2, coat=0.6)
            cone(r * 0.55, r, 0.055, (0, 0, 0.0275), m, parent=e, gid=g, bevel=0.003)
            cone(r * 0.45, r * 0.93, 0.045, (0, 0, 0.034), mat(C("white"), 0.2), parent=e, gid=g)  # inside, seen from above
        elif t == "pen":
            L = o["L"]; Y = (0, D2R(90), 0)
            cyl(0.0045, L * 0.85, (-L * 0.05, 0, 0.0045), mat(col, 0.3, coat=0.4), rot=Y, parent=e, gid=g, seg=12)
            cone(0.0045, 0.001, L * 0.1, (L * 0.425, 0, 0.0045), mat(C("steel"), 0.3, metal=1.0), rot=Y, parent=e, gid=g, seg=12)
        elif t == "tape":
            torus(0.03, 0.012, (0, 0, 0.012), mat(col, 0.5), parent=e, gid=g, scale=(1, 1, 1.0))
        elif t == "cup":
            cone(o["r"] * 0.8, o["r"], o["h"], (0, 0, o["h"] / 2), mat(col, 0.25, coat=0.5), parent=e, gid=g)
            cyl(o["r"] * 0.9, 0.003, (0, 0, o["h"] - 0.004), mat((0.12, 0.06, 0.03), 0.2), parent=e, gid=g)
        elif t == "car":
            m = mat(col, 0.3, coat=0.5)
            box((0.05, 0.022, 0.014), (0, 0, 0.026), m, parent=e, gid=g, bevel=0.004)
            box((0.026, 0.019, 0.012), (-0.005, 0, 0.051), m, parent=e, gid=g, bevel=0.004)
            for wx in (-0.032, 0.032):
                for wy in (-0.022, 0.022):
                    cyl(0.012, 0.008, (wx, wy, 0.012), mat(C("black"), 0.7), rot=(D2R(90), 0, 0), parent=e, gid=g)
        elif t == "tool":
            L = o["L"]; Y = (0, D2R(90), 0)
            cyl(0.012, L * 0.4, (-L * 0.3, 0, 0.012), mat(col, 0.4, coat=0.3), rot=Y, parent=e, gid=g, seg=16)
            cyl(0.0035, L * 0.6, (L * 0.2, 0, 0.012), mat(C("steel"), 0.25, metal=1.0), rot=Y, parent=e, gid=g, seg=12)
        elif t == "paper":
            box((0.105, 0.1485, 0.0003), (0, 0, 0.0003), mat(C(o["col"]), 0.85, noise=0.1, nscale=300), parent=e, gid=g,
                rot=(0, D2R(o.get("tilt", 0.0)), 0))
        elif t == "mug":
            r, h = o["r"], o["h"]; m = mat(col, 0.22, coat=0.6)
            e.rotation_euler = (0, 0, D2R(o["yaw"]))
            cyl(r, h, (0, 0, h / 2), m, parent=e, gid=g, bevel=0.003)
            cyl(r * 0.9, 0.002, (0, 0, h - 0.008), mat((0.1, 0.05, 0.02), 0.15), parent=e, gid=g)  # coffee / dark inside
            # handle: a ring in the vertical plane through the radial (+x local) direction
            torus(0.027, 0.0065, (r + 0.012, 0, h * 0.52), m, rot=(D2R(90), 0, 0), parent=e, gid=g + "h", scale=(0.85, 1.25, 1))
        elif t == "scissors":
            L = o["L"]; op = D2R(o["open"]) / 2; steel = mat(C("steel"), 0.22, metal=1.0); pm = mat(col, 0.35, coat=0.4)
            for sgn in (-1, 1):
                a = sgn * op
                # blade from the pivot towards +x, handle ring towards -x on the other side
                bl = box((L * 0.27, 0.0075, 0.0012), (L * 0.27 * math.cos(a), L * 0.27 * math.sin(a), 0.003 + 0.0026 * (sgn > 0)), steel,
                         rot=(0, 0, a), parent=e, gid=g)
                ha = -sgn * op + math.pi
                hx, hy = 0.075 * math.cos(ha), 0.075 * math.sin(ha)
                torus(0.024, 0.0055, (hx, hy, 0.0055), pm, parent=e, gid=g, scale=(1.25, 0.85, 1), rot=(0, 0, ha))
                box((0.02, 0.004, 0.003), (0.03 * math.cos(ha), 0.03 * math.sin(ha), 0.0045), pm, rot=(0, 0, ha), parent=e, gid=g)
            cyl(0.005, 0.009, (0, 0, 0.005), steel, parent=e, gid=g)
        else:
            raise KeyError(t)
        return e

    # ---- camera ----
    az, el = D2R(cam["az"]), D2R(cam["el"]); look = Vector(cam["look"])
    cpos = look + cam["dist"] * Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    cd = bpy.data.cameras.new("cam"); cd.lens = cam["lens"]; cd.clip_start = 0.01
    co = bpy.data.objects.new("cam", cd); coll.objects.link(co); co.location = cpos
    co.rotation_euler = (look - cpos).to_track_quat("-Z", "Y").to_euler(); sc.camera = co

    # ---- soft light: a large area light (window) + a weak soft sun + world ----
    ad = bpy.data.lights.new("win", "AREA"); ad.size = 2.0
    ao = bpy.data.objects.new("win", ad); coll.objects.link(ao)
    ao.location = look + Vector((-1.6, -1.0, 2.0)); ao.rotation_euler = (look - ao.location).to_track_quat("-Z", "Y").to_euler()
    ad.energy = 8 * (ao.location - look).length ** 2
    sd = bpy.data.lights.new("sun", "SUN"); sd.energy = 0.9; sd.angle = D2R(14)
    so = bpy.data.objects.new("sun", sd); coll.objects.link(so); so.rotation_euler = (D2R(38), D2R(6), D2R(cam["az"] + 135))
    ad2 = bpy.data.lights.new("fill", "AREA"); ad2.size = 2.5
    ao2 = bpy.data.objects.new("fill", ad2); coll.objects.link(ao2)
    ao2.location = cpos + Vector((0.6, 0, 0.8)); ao2.rotation_euler = (look - ao2.location).to_track_quat("-Z", "Y").to_euler()
    ad2.energy = 2.5 * (ao2.location - look).length ** 2
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.85, 0.85, 0.88, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.3

    kind = spec["kind"]; meta = dict(kind=kind)
    surf = spec["surface"]
    if surf == "counter":
        box((3, 3, 0.02), (0, 0, -0.02), mat((0.42, 0.4, 0.37), 0.3, noise=0.8, nscale=90))
        box((3, 0.01, 2), (0, 0.62, 1.0), mat((0.9, 0.9, 0.88), 0.4, noise=0.2, nscale=10))  # tiled wall
    elif surf == "desk":
        box((3, 3, 0.02), (0, 0, -0.02), mat((0.5, 0.33, 0.18), 0.4, noise=0.9, nscale=6))
        box((3, 0.01, 2), (0, 0.75, 1.0), mat((0.8, 0.8, 0.76), 0.9))
    elif surf == "floor":
        box((5, 5, 0.01), (0, 0, -0.01), mat((0.42, 0.38, 0.33), 0.7, noise=0.5, nscale=8))
        box((5, 0.01, 3), (0, 0.6, 1.5), mat((0.82, 0.8, 0.75), 0.9))
    elif surf == "shelf":
        box((5, 5, 0.01), (0, -0.2, -0.01), mat((0.42, 0.38, 0.33), 0.7, noise=0.5, nscale=8))
        box((5, 0.01, 3), (0, 0.35, 1.5), mat((0.82, 0.84, 0.86), 0.9))

    projections = {}
    if kind in ("mugs", "scissors"):
        for o in spec["objs"]:
            e = build(o)
            if o.get("t") == "mug":
                projections[o["gid"]] = dict(dir=o["dir"], c=(o["x"], o["y"], o["h"] * 0.52),
                                             hnd=(o["x"] + (o["r"] + 0.035) * math.cos(D2R(o["yaw"])), o["y"] + (o["r"] + 0.035) * math.sin(D2R(o["yaw"])), o["h"] * 0.52))
    elif kind == "shelf":
        Wd = spec["Wd"]; wood = mat((0.62, 0.45, 0.28), 0.5, noise=0.8, nscale=5)
        Hc = 0.06 + 4 * 0.36
        box((0.02, 0.2, Hc / 2), (-Wd / 2 - 0.02, 0, Hc / 2), wood); box((0.02, 0.2, Hc / 2), (Wd / 2 + 0.02, 0, Hc / 2), wood)
        box((Wd / 2 + 0.04, 0.005, Hc / 2), (0, 0.2, Hc / 2), mat((0.55, 0.4, 0.25), 0.6, noise=0.5, nscale=5))
        for s in range(5):
            zt = 0.06 + s * 0.36
            box((Wd / 2, 0.2, 0.012), (0, 0, zt - 0.012), wood, bevel=0.003)
        for o in spec["objs"]:
            build(o, z0=o["z0"])
    elif kind == "drawers":
        hs = spec["heights"]; Wc, Dc = spec["Wc"], spec["Dc"]; Hc = sum(hs) + 0.03 * 2 + 0.006 * (len(hs) - 1)
        body = mat(C(spec["chest"]), 0.35, coat=0.4, metal=0.2)
        foot = 0.06
        box((Wc / 2, Dc / 2, Hc / 2), (0, 0, foot + Hc / 2), body, bevel=0.006)
        for fx in (-Wc / 2 + 0.05, Wc / 2 - 0.05):
            for fy in (-Dc / 2 + 0.05, Dc / 2 - 0.05):
                cyl(0.025, foot, (fx, fy, foot / 2), mat(C("black"), 0.6))
        hm = mat(C(spec["handle"]), 0.25, metal=1.0 if spec["handle"] == "steel" else 0.0)
        dm = mat([q * 0.95 for q in C(spec["chest"])], 0.32, coat=0.4, metal=0.2)
        inner = mat((0.08, 0.08, 0.09), 0.6)
        z = foot + Hc - 0.03
        for i, h in enumerate(hs):
            zc = z - h / 2
            pull = spec["open_m"] if i == spec["open_i"] else 0.0
            yf = -Dc / 2 - 0.006 - pull
            g = "drawer_open" if i == spec["open_i"] else None
            box((Wc / 2 - 0.035, 0.008, h / 2 - 0.003), (0, yf, zc), dm, bevel=0.003)
            if pull:
                # drawer box behind the front: sides visible over the pulled length
                for sx in (-1, 1):
                    box((0.004, pull / 2 + 0.01, h / 2 - 0.012), (sx * (Wc / 2 - 0.039), yf + 0.008 + pull / 2, zc - 0.006), dm, gid=g)
                box((Wc / 2 - 0.045, pull / 2 + 0.01, 0.003), (0, yf + 0.008 + pull / 2, zc + h / 2 - 0.02), inner, gid=g)
            box((Wc / 2 * 0.55, 0.008, 0.006), (0, yf - 0.02, zc + h * 0.15), hm, bevel=0.003)
            for sx in (-1, 1):
                box((0.006, 0.012, 0.006), (sx * Wc / 2 * 0.5, yf - 0.012, zc + h * 0.15), hm)
            z -= h + 0.006
        for o in spec["top"]:
            build(o, z0=foot + Hc)
        for o in spec["floor"]:
            build(o)
        meta["chest_top"] = foot + Hc

    # ---- visibility pass ----
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    W, H = cam["W"], cam["H"]; ST = 2
    tr, br_, bl, tl = [Vector(v) for v in cd.view_frame(scene=sc)]
    R3 = co.matrix_world.to_3x3(); o_ = co.matrix_world.translation.copy()

    def ray(px, py):
        u, v = (px + 0.5) / W, 1 - (py + 0.5) / H
        return (R3 @ (bl + u * (br_ - bl) + v * (tl - bl))).normalized()

    gid_of = {ob.name: g for g, obs in GROUPS.items() for ob in obs}
    allv, allp, owner = [], [], []
    gv, gp = {g: [] for g in GROUPS}, {g: [] for g in GROUPS}
    for ob in sc.objects:
        if ob.type != "MESH":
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
            loc, nrm, idx, dist = tree.ray_cast(o_, ray(px, py))
            if idx is not None and owner[idx]:
                vis[owner[idx]] += 1
    alone = {}
    for g in GROUPS:
        t1 = BVHTree.FromPolygons(gv[g], gp[g])
        us, vs_ = [], []
        for v in gv[g]:
            p = world_to_camera_view(sc, co, v); us.append(p.x * W); vs_.append((1 - p.y) * H)
        x0, x1 = max(0, int(min(us)) - 2), min(W, int(max(us)) + 3)
        y0, y1 = max(0, int(min(vs_)) - 2), min(H, int(max(vs_)) + 3)
        cnt = 0
        for py in range(y0 - y0 % ST, y1, ST):
            for px in range(x0 - x0 % ST, x1, ST):
                if t1.ray_cast(o_, ray(px, py))[2] is not None:
                    cnt += 1
        alone[g] = cnt
    S2 = ST * ST
    meta["vis"] = {g: [vis[g] * S2, alone[g] * S2, round(vis[g] / alone[g], 2) if alone[g] else 0.0] for g in sorted(GROUPS)}
    pj = {}
    for g, d in projections.items():
        a = world_to_camera_view(sc, co, Vector(d["c"])); b = world_to_camera_view(sc, co, Vector(d["hnd"]))
        pj[g] = dict(dir=d["dir"], dx=round((b.x - a.x) * W, 1), dy=round((a.y - b.y) * H, 1))
    meta["proj"] = pj
    if not spec.get("dry"):
        sc.render.filepath = out
        bpy.ops.render.render(write_still=True)
    json.dump(meta, open(out + ".json", "w"))


if __name__ == "__main__" and "--blender" in sys.argv:
    i = sys.argv.index("--blender")
    _bl_main(json.load(open(sys.argv[i + 1])), sys.argv[i + 2])
elif __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    jobs = dict(mugs=lambda: mugs("LRLBRLRL", seed=1, samples=16), scissors=lambda: scissors(4, 2, seed=1, samples=16),
                shelf=lambda: shelf((3, 5, 4, 2), (9, 8, 9, 10), seed=1, samples=16),
                drawers=lambda: drawers((0.07, 0.07, 0.09, 0.09, 0.12, 0.12, 0.16), 3, 0.015, seed=1, samples=16))
    for k in sys.argv[2:] or list(jobs):
        im, g = jobs[k](); im.save(f"{out}/{k}.png")
        print(k, "gold", g, json.dumps({x: y for x, y in LAST_META.items() if x != "vis"})[:600], flush=True)
        print("  vis", json.dumps({x: y for x, y in LAST_META["vis"].items()})[:900], flush=True)
