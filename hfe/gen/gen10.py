"""Tenth batch of candidate HFE images: four mechanisms that are NOT counting a stack (rounds 7-9 found
that only tall-stack counting breaks two frontier models, and GPT never). Photo-like Blender renders:

  cables  - following one cable through a tangle: same-colour cables run from a power strip to coloured
            devices, crossing over / under each other. "Which device is the leftmost plug connected to?"
            Gold = the construction graph (plug i -> device perm[i]).
  sheets  - stacking order: coloured sheets of paper dropped one at a time, overlapping.
            "Which sheet is at the bottom?" Gold = the first sheet; the front end checks (top-down grid,
            exact for flat sheets) that every other sheet visibly lies on some sheet and the first one on none.
  sizes   - size constancy: balls / boxes on a floor of square tiles at different distances; the one that
            is really the largest looks the smallest in the picture. Gold = largest real size.
  shadows - contact from shadows: balls in sunlight, all but one in the air; only the shadows tell which
            one touches the ground. Gold = the resting ball.

All randomness is drawn on the front end; the Blender side builds what it is given and reports checks
in LAST_META (visibility by ray casts). Renderer: Blender `bpy` in a separate Python 3.13 (HFE_BPY, as
gen6/gen9). This file is the front end and the Blender script (`--blender spec.json out.png`)."""
import json, math, os, random, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen6  # noqa: E402  (interpreter path, camera spec)

LAST_META = {}
COLS = dict(red=(0.75, 0.03, 0.03), blue=(0.03, 0.12, 0.65), green=(0.04, 0.45, 0.1), yellow=(0.9, 0.72, 0.03),
            white=(0.88, 0.88, 0.86), orange=(0.95, 0.3, 0.02), purple=(0.3, 0.05, 0.45), pink=(0.95, 0.35, 0.55),
            black=(0.02, 0.02, 0.02), brown=(0.3, 0.13, 0.04))


def _render(spec):
    from PIL import Image
    global LAST_META
    with tempfile.TemporaryDirectory() as td:
        sp, out = os.path.join(td, "spec.json"), os.path.join(td, "out.png")
        json.dump(spec, open(sp, "w"))
        r = subprocess.run([gen6.BPY, os.path.abspath(__file__), "--blender", sp, out], capture_output=True, text=True)
        if r.returncode or not os.path.exists(out + ".json"):
            raise RuntimeError("render failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
        LAST_META = json.load(open(out + ".json"))
        LAST_META["front"] = spec.get("front", {})
        im = Image.open(out).convert("RGB"); im.load()
    return im


# =====================================================================================
# A. cables
# =====================================================================================
def _catmull(pts, step=0.004):
    import numpy as np
    P = np.array(pts, float)
    P = np.vstack([P[0] * 2 - P[1], P, P[-1] * 2 - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        m = max(2, int(np.linalg.norm(p2 - p1) / step))
        for t in np.linspace(0, 1, m, endpoint=False):
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return np.array(out)


def _arclen(A):
    import numpy as np
    return np.concatenate([[0], np.cumsum(np.linalg.norm(A[1:] - A[:-1], axis=1))])


def _cross(A, B, self_=False):
    """Crossings of polylines A, B: list of (arc on A, arc on B, sin of crossing angle)."""
    import numpy as np
    p = A[:-1][:, None, :]; r = (A[1:] - A[:-1])[:, None, :]
    q = B[:-1][None, :, :]; s = (B[1:] - B[:-1])[None, :, :]
    rxs = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]; qp = q - p
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qp[..., 0] * s[..., 1] - qp[..., 1] * s[..., 0]) / rxs
        u = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / rxs
    ok = (rxs != 0) & (t >= 0) & (t < 1) & (u >= 0) & (u < 1)
    la, lb = _arclen(A), _arclen(B); sa, sb = np.linalg.norm(r[:, 0], axis=1), np.linalg.norm(s[0], axis=1)
    out = []
    for i, j in zip(*np.nonzero(ok)):
        if self_ and j <= i + 2:
            continue
        out.append((la[i] + t[i, j] * sa[i], lb[j] + u[i, j] * sb[j], abs(rxs[i, j]) / (sa[i] * sb[j])))
    return out


def cables(n, seed=0, hard=True, target=0, min_cross=6, min_target=3, K=5, samples=64, W=1100, H=900, R=0.005):
    """n black cables from a power strip (near the camera, plugs left to right) to n coloured boxes at the far
    side. hard: cables wander and cross (>= min_cross crossings, the asked cable >= min_target); else no
    crossings. Gold = colour of the box the plug `target` (0 = leftmost) leads to."""
    import numpy as np
    rnd = random.Random(seed)
    names = ["red", "blue", "green", "yellow", "white", "orange"][:n]
    rnd.shuffle(names)
    px = [(i - (n - 1) / 2) * 0.075 for i in range(n)]
    dx = [(j - (n - 1) / 2) * 0.21 for j in range(n)]
    why = {}
    for att in range(3000):
        # hard: a braid. Row 0 keeps the plug order; between rows 1-2 disjoint pairs of neighbouring cables swap
        # slots. At each row a cable runs straight ahead for a moment, so every crossing is between two cables
        # running diagonally in opposite directions (crossing angle about 60 degrees).
        K_ = K if hard else 3
        ys = np.linspace(-0.28, 0.36, K_)
        slots = [(k - (n - 1) / 2) * 0.84 / (n - 1) for k in range(n)]
        order = list(range(n))  # order[s] = cable in slot s
        rows = [dict((c, s_) for s_, c in enumerate(order))]
        for k in range(1, K_ if hard else 0):
            used = set()
            for _ in range(rnd.choice([1, 2, 2])):
                cand = [p for p in range(n - 1) if p not in used and p + 1 not in used]
                if not cand:
                    break
                p = rnd.choice(cand); order[p], order[p + 1] = order[p + 1], order[p]; used |= {p, p + 1}
            rows.append(dict((c, s_) for s_, c in enumerate(order)))
        perm = [rows[-1][i] for i in range(n)] if hard else list(range(n))
        if hard and perm[target] == target:
            continue
        ctrl = []
        for i in range(n):
            c = [(px[i], -0.47), (px[i], -0.42)]
            for k in range(K_):
                if hard:
                    x = slots[rows[k][i]] + rnd.uniform(-0.03, 0.03); y = ys[k] + rnd.uniform(-0.02, 0.02)
                else:
                    x = px[i] + (dx[perm[i]] - px[i]) * (k + 1) / (K_ + 1) + rnd.uniform(-0.03, 0.03); y = ys[k]
                c += [(x, y - 0.022), (x + rnd.uniform(-0.01, 0.01), y + 0.022)]
            ctrl.append(c + [(dx[perm[i]], 0.43), (dx[perm[i]], 0.49)])
        paths = [_catmull(c, step=0.01) for c in ctrl]
        if any(abs(P[:, 0]).max() > 0.64 for P in paths):
            why['out'] = why.get('out', 0) + 1; continue
        bad = False; X = {}  # (i, j) -> crossings
        for i in range(n):
            if _cross(paths[i], paths[i], self_=True):
                bad = True; break
            for j in range(i + 1, n):
                c = _cross(paths[i], paths[j])
                if any(sn < math.sin(math.radians(35)) for _, _, sn in c):
                    bad = True; break
                X[(i, j)] = c
            if bad:
                break
        if bad:
            why['angle/self'] = why.get('angle/self', 0) + 1; continue
        tot = sum(len(c) for c in X.values())
        if hard and tot < min_cross or not hard and tot:
            why['tot'] = why.get('tot', 0) + 1; continue
        per = {i: [] for i in range(n)}  # arc positions of crossings on each cable
        for (i, j), c in X.items():
            for a, b, _ in c:
                per[i].append(a); per[j].append(b)
        if hard and len(per[target]) < min_target:
            why['target'] = why.get('target', 0) + 1; continue
        if any(abs(a - b) < 0.07 for v in per.values() for k, a in enumerate(sorted(v)) for b in sorted(v)[k + 1:k + 2]):
            why['spacing'] = why.get('spacing', 0) + 1; continue
        if any(a < 0.1 or a > _arclen(paths[i])[-1] - 0.1 for i, v in per.items() for a in v):
            why['ends'] = why.get('ends', 0) + 1; continue
        # cables may come close only at a crossing
        for (i, j), c in X.items():
            A, B = paths[i], paths[j]; la, lb = _arclen(A), _arclen(B)
            d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)
            I, J = np.nonzero(d < 0.03)
            for a_, b_ in zip(I, J):
                if not any(abs(la[a_] - a) < 0.05 and abs(lb[b_] - b) < 0.05 for a, b, _ in c):
                    bad = True; break
            if bad:
                break
        if bad:
            why['close'] = why.get('close', 0) + 1; continue
        break
    else:
        raise RuntimeError("no cable layout %s" % why)
    # dense polylines for the render; crossings recomputed on them
    paths = [_catmull(c) for c in ctrl]
    X = {(i, j): _cross(paths[i], paths[j]) for i in range(n) for j in range(i + 1, n)}
    per = {i: [] for i in range(n)}
    for (i, j), c in X.items():
        for a, b, _ in c:
            per[i].append(a); per[j].append(b)
    # heights: at every crossing one cable (random) passes over the other
    zs = [np.full(len(P), R) for P in paths]
    for (i, j), c in X.items():
        for a, b, _ in c:
            over, s0 = (i, a) if rnd.random() < 0.5 else (j, b)
            L = _arclen(paths[over]); dd = np.abs(L - s0)
            w = np.where(dd < 0.012, 1.0, np.where(dd < 0.045, np.cos((dd - 0.012) / 0.033 * math.pi / 2) ** 2, 0.0))
            zs[over] = zs[over] + 2 * R * w
    cabs = [[[float(x), float(y), float(z)] for (x, y), z in zip(P, Z)] for P, Z in zip(paths, zs)]
    cam = gen6._cam(-90.0, 58.0, 1.62, 35, W=W, H=H, look=(0, 0.0, 0))
    front = dict(perm=perm, names=names, crossings=sum(len(c) for c in X.values()), target_crossings=len(per[target]))
    spec = dict(kind="cables", cables=cabs, plugs=px, devs=dx, names=names, perm=perm, R=R, seed=seed, samples=samples, cam=cam, front=front)
    return _render(spec), names[perm[target]]


# =====================================================================================
# B. sheets
# =====================================================================================
def _sheet_grid(sh, step=0.002, ext=0.42):
    """Top-down grid: index of the top sheet at each point and, per (upper, lower) pair, the number of grid
    points where the upper sheet is the top one and the lower sheet lies under it."""
    import numpy as np
    g = np.arange(-ext, ext, step); X, Y = np.meshgrid(g, g)
    inside = []
    for s in sh:
        c, sn = math.cos(math.radians(s["rot"])), math.sin(math.radians(s["rot"]))
        u = (X - s["x"]) * c + (Y - s["y"]) * sn; v = -(X - s["x"]) * sn + (Y - s["y"]) * c
        inside.append((abs(u) <= s["w"] / 2) & (abs(v) <= s["h"] / 2))
    top = np.full(X.shape, -1)
    for k, m in enumerate(inside):
        top[m] = k
    vis = [int((top == k).sum()) for k in range(len(sh))]
    ev = {}
    for k in range(len(sh)):
        for j in range(k):
            e = int(((top == k) & inside[j]).sum())
            if e:
                ev[(k, j)] = e
    return vis, ev


def sheets(names, seed=0, hard=True, samples=64, W=1000, H=1000, spread=(0.2, 0.15)):
    """Sheets of paper (A5) in the given colours dropped in order names[0] (bottom) ... names[-1] (top).
    Checks: every sheet but the first lies visibly on another one (>= 25 cm^2 of it shows over that sheet), the first
    sheet is covered by >= 2 sheets; hard: the first sheet keeps at least the median visible area.
    Gold = names[0]."""
    rnd = random.Random(seed)
    n = len(names)
    for att in range(50000):
        sh = [dict(x=rnd.uniform(-1, 1) * spread[0], y=rnd.uniform(-1, 1) * spread[1], rot=rnd.uniform(0, 180), w=0.148, h=0.21) for _ in range(n)]
        vis, ev = _sheet_grid(sh)
        if min(vis) < 1200:  # every sheet shows >= 48 cm^2 (grid point = 0.04 cm^2)
            continue
        on = {k: [j for (a, j), e in ev.items() if a == k and e >= 625] for k in range(n)}
        if any(not on[k] for k in range(1, n)):
            continue
        under0 = [k for (k, j), e in ev.items() if j == 0 and e >= 625]
        if len(under0) < (2 if n > 3 else 1):
            continue
        if hard and sorted(vis).index(vis[0]) < n // 2:
            continue
        if hard and sorted(vis)[-1] == vis[0]:
            continue
        break
    else:
        raise RuntimeError("no sheet layout")
    for s, c in zip(sh, names):
        s["col"] = c
    front = dict(vis_cm2=[round(v * 0.04, 1) for v in vis], on={names[k]: [names[j] for j in on[k]] for k in range(n)})
    cam = gen6._cam(-90.0, 72.0, 0.78, 35, W=W, H=H, look=(0, 0, 0))
    spec = dict(kind="sheets", sheets=sh, seed=seed, samples=samples, cam=cam, front=front)
    return _render(spec), names[0]


# =====================================================================================
# C. sizes (size constancy on a tiled floor)
# =====================================================================================
def sizes(objs, shape="ball", samples=64, W=1100, H=800, seed=0):
    """objs: list of (colour, x, y, size). Camera 1.5 m above the floor looking along +y; 0.5 m tiles.
    Gold = colour of the largest real size (must exceed the next by >= 20%)."""
    s = sorted(o[3] for o in objs)
    assert s[-1] >= 1.2 * s[-2]
    cam = gen6._cam(-90.0, 16.0, 4.7, 35, W=W, H=H, look=(0, 4.5, 0.2))
    big = max(objs, key=lambda o: o[3])
    spec = dict(kind="sizes", objs=[list(o) for o in objs], shape=shape, seed=seed, samples=samples, cam=cam)
    return _render(spec), big[0]


# =====================================================================================
# D. shadows (contact from shadows)
# =====================================================================================
def shadows(balls, sun=(200.0, 38.0), samples=64, W=1100, H=800, seed=0, cam_el=11.0):
    """balls: list of (colour, x, y, radius, height of the bottom above the ground). Exactly one has height 0.
    sun = (azimuth the light comes FROM, elevation) in degrees. Gold = colour of the resting ball."""
    rest = [b for b in balls if b[4] == 0]
    assert len(rest) == 1
    cam = gen6._cam(-90.0, cam_el, 4.6, 40, W=W, H=H, look=(0, 3.2, 0.15))
    spec = dict(kind="shadows", balls=[list(b) for b in balls], sun=list(sun), seed=seed, samples=samples, cam=cam)
    return _render(spec), rest[0][0]


# =====================================================================================
# Blender side
# =====================================================================================
def _bl_main(spec, out):
    import bpy, bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from bpy_extras.object_utils import world_to_camera_view
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"
    sc.cycles.samples = spec.get("samples", 64); sc.cycles.use_denoising = True
    cam = spec["cam"]
    sc.render.resolution_x, sc.render.resolution_y = cam["W"], cam["H"]
    sc.view_settings.view_transform = "Standard"
    coll = sc.collection
    D2R = math.radians
    kind = spec["kind"]
    meta = dict(kind=kind)

    def mat(name, col, rough=0.5, metal=0.0, coat=0.0, noise=0.0, nscale=60.0):
        m = bpy.data.materials.new(name); m.use_nodes = True
        nt = m.node_tree; b = nt.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = rough
        b.inputs["Metallic"].default_value = metal
        if coat:
            b.inputs["Coat Weight"].default_value = coat
        if noise:
            t = nt.nodes.new("ShaderNodeTexNoise"); t.inputs["Scale"].default_value = nscale; t.inputs["Detail"].default_value = 4.0
            bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = noise
            nt.links.new(t.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
        return m

    def checker(name, c1, c2, tile, rough=0.35):
        m = bpy.data.materials.new(name); m.use_nodes = True
        nt = m.node_tree; b = nt.nodes["Principled BSDF"]; b.inputs["Roughness"].default_value = rough
        tc = nt.nodes.new("ShaderNodeTexCoord"); ck = nt.nodes.new("ShaderNodeTexChecker")
        ck.inputs["Color1"].default_value = (*c1, 1); ck.inputs["Color2"].default_value = (*c2, 1); ck.inputs["Scale"].default_value = 1.0 / tile
        nt.links.new(tc.outputs["Object"], ck.inputs["Vector"]); nt.links.new(ck.outputs["Color"], b.inputs["Base Color"])
        return m

    def obj(me, name, m, loc, rot=(0, 0, 0)):
        ob = bpy.data.objects.new(name, me); coll.objects.link(ob)
        if m:
            ob.data.materials.append(m)
        ob.location = loc; ob.rotation_euler = rot
        return ob

    def box(name, half, loc, m, rotz=0.0, bevel=0.0, seg=3):
        me = bpy.data.meshes.new(name); bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=2.0); bmesh.ops.scale(bm, vec=Vector(half), verts=bm.verts)
        bm.to_mesh(me); bm.free()
        ob = obj(me, name, m, loc, (0, 0, rotz))
        if bevel:
            md = ob.modifiers.new("bv", "BEVEL"); md.width = bevel; md.segments = seg
        return ob

    def sphere(name, r, loc, m):
        me = bpy.data.meshes.new(name); bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=32, radius=r)
        bm.to_mesh(me); bm.free()
        for p in me.polygons:
            p.use_smooth = True
        return obj(me, name, m, loc)

    def cyl(name, r, depth, loc, m, rot=(0, 0, 0)):
        me = bpy.data.meshes.new(name); bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=r, radius2=r, depth=depth)
        bm.to_mesh(me); bm.free()
        for p in me.polygons:
            p.use_smooth = len(p.vertices) == 4
        return obj(me, name, m, loc, rot)

    # ---- camera ----
    az, el = D2R(cam["az"]), D2R(cam["el"]); look = Vector(cam["look"])
    cpos = look + cam["dist"] * Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    cd = bpy.data.cameras.new("cam"); cd.lens = cam["lens"]; cd.clip_start = 0.01; cd.clip_end = 200
    co = bpy.data.objects.new("cam", cd); coll.objects.link(co); co.location = cpos
    co.rotation_euler = (look - cpos).to_track_quat("-Z", "Y").to_euler(); sc.camera = co
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bpy.context.view_layer.update()  # camera matrix for world_to_camera_view

    def sun(az_from, el_, energy, angle):
        d = Vector((math.cos(D2R(el_)) * math.cos(D2R(az_from)), math.cos(D2R(el_)) * math.sin(D2R(az_from)), math.sin(D2R(el_))))
        sd = bpy.data.lights.new("sun", "SUN"); sd.energy = energy; sd.angle = D2R(angle)
        so = bpy.data.objects.new("sun", sd); coll.objects.link(so); so.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        return d

    def fill(energy_k):
        ad = bpy.data.lights.new("fill", "AREA"); ad.energy = energy_k * cam["dist"] ** 2; ad.size = cam["dist"]
        ao = bpy.data.objects.new("fill", ad); coll.objects.link(ao)
        ao.location = cpos * 1.1 + Vector((cam["dist"] * 0.3, 0, cam["dist"] * 0.4)); ao.rotation_euler = (look - ao.location).to_track_quat("-Z", "Y").to_euler()

    if kind == "cables":
        sun(150, 55, 2.0, 12); fill(10)
        bg.inputs["Color"].default_value = (0.8, 0.8, 0.82, 1); bg.inputs["Strength"].default_value = 0.4
        box("floor", (20, 20, 0.01), (0, 0, -0.01), mat("floor", (0.55, 0.38, 0.22), 0.55, noise=0.15, nscale=25))
        R = spec["R"]; n = len(spec["plugs"])
        cm = mat("cable", (0.015, 0.015, 0.015), 0.35, coat=0.2)
        strip_w = (n - 1) * 0.075 + 0.16
        box("strip", (strip_w / 2, 0.03, 0.02), (0.0, -0.53, 0.02), mat("strip", (0.85, 0.85, 0.83), 0.4), bevel=0.006)
        box("switch", (0.012, 0.01, 0.006), (-strip_w / 2 + 0.03, -0.53, 0.042), mat("sw", (0.8, 0.05, 0.03), 0.3), bevel=0.002)
        pm = mat("plug", (0.05, 0.05, 0.05), 0.4)
        for i, x in enumerate(spec["plugs"]):
            box(f"plug{i}", (0.016, 0.018, 0.014), (x, -0.49, 0.03), pm, bevel=0.004)
        for j, x in enumerate(spec["devs"]):
            c = spec["names"][j]
            box(f"dev{j}", (0.07, 0.05, 0.045), (x, 0.545, 0.045), mat(f"dev{j}", COLS[c], 0.4, coat=0.3), bevel=0.008)
        cab_objs = []
        for i, pts in enumerate(spec["cables"]):
            cu = bpy.data.curves.new(f"cable{i}", "CURVE"); cu.dimensions = "3D"
            cu.bevel_depth = R; cu.bevel_resolution = 4; cu.use_fill_caps = True
            sp = cu.splines.new("POLY"); sp.points.add(len(pts) - 1)
            for k, (x, y, z) in enumerate(pts):
                sp.points[k].co = (x, y, z, 1)
            ob = bpy.data.objects.new(f"cable{i}", cu); coll.objects.link(ob); ob.data.materials.append(cm)
            cab_objs.append(ob)
    elif kind == "sheets":
        sun(160, 60, 2.2, 8); fill(8)
        bg.inputs["Color"].default_value = (0.8, 0.8, 0.82, 1); bg.inputs["Strength"].default_value = 0.4
        box("table", (20, 20, 0.01), (0, 0, -0.01), mat("table", (0.3, 0.3, 0.31), 0.5, noise=0.15, nscale=25))
        for k, s in enumerate(spec["sheets"]):
            box(f"sheet{k}", (s["w"] / 2, s["h"] / 2, 0.0004), (s["x"], s["y"], 0.0005 + k * 0.0011), mat(f"p{k}", COLS[s["col"]], 0.8, noise=0.05, nscale=300),
                rotz=D2R(s["rot"]))
    elif kind == "sizes":
        sun(210, 50, 2.5, 6); fill(4)
        bg.inputs["Color"].default_value = (0.75, 0.8, 0.88, 1); bg.inputs["Strength"].default_value = 0.6
        box("floor", (40, 40, 0.01), (0, 0, -0.01), checker("tiles", (0.75, 0.74, 0.7), (0.25, 0.25, 0.27), 0.5))
        box("wall", (40, 0.05, 6), (0, 14, 6), mat("wall", (0.8, 0.78, 0.74), 0.9))
        rnd = random.Random(spec["seed"])
        app = []
        for c, x, y, s in spec["objs"]:
            m = mat(c, COLS[c], 0.4, coat=0.2)
            if spec["shape"] == "ball":
                sphere(c, s / 2, (x, y, s / 2), m)
            else:
                box(c, (s / 2, s / 2, s / 2), (x, y, s / 2), m, rotz=D2R(rnd.uniform(-20, 20)), bevel=0.01)
            a = world_to_camera_view(sc, co, Vector((x - s / 2, y, s / 2))); b = world_to_camera_view(sc, co, Vector((x + s / 2, y, s / 2)))
            app.append(round((b.x - a.x) * cam["W"], 1))
        meta["apparent_px"] = app
    elif kind == "shadows":
        d = sun(spec["sun"][0], spec["sun"][1], 4.0, 1.0); fill(1.5)
        bg.inputs["Color"].default_value = (0.6, 0.72, 0.9, 1); bg.inputs["Strength"].default_value = 0.5
        box("ground", (40, 40, 0.01), (0, 0, -0.01), mat("ground", (0.55, 0.47, 0.33), 0.9, noise=0.3, nscale=40))
        info = []
        for c, x, y, r, h in spec["balls"]:
            sphere(c, r, (x, y, h + r), mat(c, COLS[c], 0.35, coat=0.3))
            zc = h + r
            shc = Vector((x - zc * d.x / d.z, y - zc * d.y / d.z, 0.0))
            a = world_to_camera_view(sc, co, Vector((x, y, h))); b = world_to_camera_view(sc, co, shc)
            info.append(dict(c=c, bottom_px=[round(a.x * cam["W"]), round((1 - a.y) * cam["H"])], shadow_px=[round(b.x * cam["W"]), round((1 - b.y) * cam["H"])],
                             shadow_xy=[round(shc.x, 3), round(shc.y, 3)]))
        meta["balls"] = info

    # ---- checks by ray casts ----
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    allv, allp, owner = [], [], []
    for ob in sc.objects:
        if ob.type not in ("MESH", "CURVE"):
            continue
        ev = ob.evaluated_get(dg); me = ev.to_mesh(); M = ob.matrix_world
        base = len(allv); allv += [M @ v.co for v in me.vertices]
        for p in me.polygons:
            allp.append([base + i for i in p.vertices]); owner.append(ob.name)
        ev.to_mesh_clear()
    tree = BVHTree.FromPolygons(allv, allp)
    o = co.matrix_world.translation.copy()

    def first_hit(p):
        v = p - o; loc, nrm, idx, dist = tree.ray_cast(o, v.normalized())
        return (owner[idx], dist, v.length) if idx is not None else (None, None, v.length)

    def in_frame(p):
        q = world_to_camera_view(sc, co, p)
        return 0.02 < q.x < 0.98 and 0.02 < q.y < 0.98 and q.z > 0

    if kind == "cables":
        R = spec["R"]; fr = []
        for i, pts in enumerate(spec["cables"]):
            okc = tot = 0
            for (x, y, z) in pts[::3]:
                p = Vector((x, y, z + R * 0.9)); tot += 1
                h = first_hit(p)
                if h[0] == f"cable{i}" and in_frame(p):
                    okc += 1
            fr.append(round(okc / tot, 3))
        meta["visible_frac"] = fr
        meta["ok"] = min(fr) >= 0.85
    elif kind == "sheets":
        W, H = cam["W"], cam["H"]
        tr, br_, bl, tl = [Vector(v) for v in cd.view_frame(scene=sc)]; R3 = co.matrix_world.to_3x3()
        cnt = {}
        for py in range(0, H, 2):
            for px in range(0, W, 2):
                u, v = (px + 0.5) / W, 1 - (py + 0.5) / H
                loc, nrm, idx, dist = tree.ray_cast(o, (R3 @ (bl + u * (br_ - bl) + v * (tl - bl))).normalized())
                if idx is not None:
                    cnt[owner[idx]] = cnt.get(owner[idx], 0) + 4
        meta["vis_px"] = [cnt.get(f"sheet{k}", 0) for k in range(len(spec["sheets"]))]
        allin = all(in_frame(Vector((s["x"], s["y"], 0))) for s in spec["sheets"])
        meta["ok"] = min(meta["vis_px"]) >= 2000 and allin
    elif kind == "sizes":
        okv = []
        for c, x, y, s in spec["objs"]:
            p = Vector((x, y, s / 2)); h = first_hit(p)
            okv.append(h[0] == c and in_frame(p))
        meta["ok"] = all(okv)
    elif kind == "shadows":
        okv = []
        for (c, x, y, r, hgt), inf in zip(spec["balls"], meta["balls"]):
            p = Vector((x, y, hgt + r)); s = Vector((*inf["shadow_xy"], 0.0005))
            okv.append(first_hit(p)[0] == c and first_hit(s)[0] == "ground" and in_frame(p) and in_frame(s))
        meta["shadow_visible"] = okv
        meta["ok"] = all(okv)
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    json.dump(meta, open(out + ".json", "w"))


if __name__ == "__main__" and "--blender" in sys.argv:
    i = sys.argv.index("--blender")
    _bl_main(json.load(open(sys.argv[i + 1])), sys.argv[i + 2])
elif __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    jobs = dict(cables=lambda: cables(5, seed=1, samples=16), sheets=lambda: sheets(["red", "orange", "yellow", "green", "blue", "purple", "white"], seed=1, samples=16),
                sizes=lambda: sizes([("red", -0.7, 2.3, 0.3), ("blue", 0.6, 4.0, 0.4), ("yellow", -0.1, 6.6, 0.56)], samples=16),
                shadows=lambda: shadows([("red", -0.6, 2.4, 0.11, 0.18), ("blue", 0.3, 3.0, 0.09, 0.0), ("yellow", 0.9, 2.2, 0.08, 0.12), ("green", -0.1, 4.0, 0.13, 0.25)], samples=16))
    for k in sys.argv[2:] or list(jobs):
        im, g = jobs[k](); im.save(f"{out}/{k}.png")
        print(k, "gold", g, json.dumps({x: v for x, v in LAST_META.items() if x not in ("balls",)})[:600], json.dumps(LAST_META.get("balls"))[:600], flush=True)
