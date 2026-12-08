"""Ninth batch of candidate HFE images: ONE tall stack of everyday things seen from the side, where the
items have VARYING thickness, so the count cannot be read off as stack height / item thickness.
Round 8 left candidate 1 (tall uniform poker-chip stacks): two frontier models miss, one gets every draw
right, probably by dividing height by chip thickness. Here: a pile of books, a stack of plates (flat and
deep plates mixed), a stack of folded towels, a stack of coins (two thicknesses), poker chips (thin and
thick chips interleaved irregularly).

All randomness (thickness, colour, offsets) is drawn on the front end; the Blender side only builds the
items it is given, so the gold is len(items). The Blender side also measures every counted item: its
visible pixels (rays through every second pixel, as in gen6) and the projected height of its front band.
`LAST_META["ok"]` says whether every item passes. Renderer: Blender `bpy` in a separate Python 3.13
(HFE_BPY, same as gen6). This file is the front end and the Blender script (`--blender spec.json out.png`)."""
import json, math, os, random, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen6  # noqa: E402  (shared: interpreter path, camera spec)

LAST_META = {}

# colour palettes (linear RGB); neighbours in a stack never share a colour and avoid the previous two
BOOK = [(0.45, 0.03, 0.03), (0.03, 0.07, 0.3), (0.04, 0.25, 0.08), (0.75, 0.55, 0.05), (0.02, 0.3, 0.3),
        (0.25, 0.12, 0.04), (0.45, 0.45, 0.45), (0.8, 0.25, 0.02), (0.22, 0.05, 0.3), (0.03, 0.03, 0.03),
        (0.75, 0.7, 0.55), (0.6, 0.15, 0.3)]
PLATE = [(0.9, 0.9, 0.88), (0.04, 0.1, 0.4), (0.75, 0.55, 0.1), (0.2, 0.5, 0.25), (0.6, 0.18, 0.08)]
TOWEL = [(0.8, 0.1, 0.1), (0.9, 0.88, 0.82), (0.05, 0.2, 0.55), (0.9, 0.7, 0.1), (0.1, 0.45, 0.2), (0.25, 0.25, 0.27),
         (0.85, 0.4, 0.55), (0.1, 0.5, 0.6)]
METAL = dict(gold=(0.85, 0.62, 0.25), silver=(0.8, 0.8, 0.78), copper=(0.75, 0.38, 0.22))
CHECKER = [(0.55, 0.03, 0.02), (0.025, 0.025, 0.025), (0.85, 0.75, 0.55), (0.35, 0.17, 0.07)]  # red, black, cream, brown
CHIP = [(0.7, 0.04, 0.04), (0.04, 0.12, 0.6), (0.88, 0.88, 0.85), (0.05, 0.45, 0.12), (0.03, 0.03, 0.03), (0.9, 0.7, 0.05)]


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
        im = Image.open(out).convert("RGB"); im.load()
    return im


def _colours(rnd, pal, n, avoid=2):
    out = []
    for i in range(n):
        out.append(rnd.choice([c for c in range(len(pal)) if c not in out[len(out) - avoid:]]))
    return out


def _frame(height, width, el=12.0, lens=60, W=900, H=1200, margin=1.45, look_z=None):
    """Camera from the front (-y), distance chosen so the stack (height x width) fills the frame."""
    sens = 36.0  # sensor fit AUTO: the 36 mm sensor spans the larger image side
    tv = (sens / 2 / lens) * (min(1, H / W)); th = (sens / 2 / lens) * (min(1, W / H))
    dist = max(height * margin / 2 / tv, width * margin / 2 / th) + width * 0.3
    return gen6._cam(-90.0, el, dist, lens, W=W, H=H, look=(0, 0, height / 2 if look_z is None else look_z))


def _items(rnd, n, thick, pal, jxy, jrot, avoid=2):
    cols = _colours(rnd, pal, n, avoid)
    return [dict(t=thick(i), col=cols[i], dx=rnd.uniform(-jxy, jxy), dy=rnd.uniform(-jxy, jxy) * 0.5,
                 rot=rnd.uniform(-jrot, jrot)) for i in range(n)]


def books(n, seed=0, el=12.0, samples=64):
    """A pile of n books lying flat, spines towards the camera, thickness 2-7.5 cm, widths vary."""
    rnd = random.Random(seed)
    it = _items(rnd, n, lambda i: rnd.choice([rnd.uniform(0.02, 0.032), rnd.uniform(0.03, 0.05), rnd.uniform(0.05, 0.075)]), BOOK, 0.035, 6.0)
    for x in it:
        x["w"], x["d"] = rnd.uniform(0.42, 0.62), rnd.uniform(0.3, 0.4)
    h = sum(x["t"] for x in it)
    return _render(dict(kind="books", items=it, seed=seed, samples=samples, cam=_frame(h, 0.66, el=el, margin=1.25))), str(n)


def plates(n, seed=0, el=8.0, samples=64):
    """A stack of n plates, flat plates (step 1.3 cm) and deep plates (step 2.6 cm) mixed irregularly."""
    rnd = random.Random(seed)
    it = _items(rnd, n, lambda i: 0.013 if rnd.random() < 0.55 else 0.026, PLATE, 0.005, 0.0)
    for x in it:
        x["h"] = 0.028 if x["t"] < 0.02 else 0.055
    h = sum(x["t"] for x in it) + 0.04
    return _render(dict(kind="plates", items=it, seed=seed, samples=samples, cam=_frame(h, 0.42, el=el, margin=1.25))), str(n)


def towels(n, seed=0, el=12.0, samples=64):
    """A stack of n folded towels: thin tea towels to thick bath towels (2-7 cm)."""
    rnd = random.Random(seed)
    it = _items(rnd, n, lambda i: rnd.choice([rnd.uniform(0.02, 0.03), rnd.uniform(0.04, 0.07)]), TOWEL, 0.02, 3.0)
    h = sum(x["t"] for x in it)
    return _render(dict(kind="towels", items=it, seed=seed, samples=samples, cam=_frame(h, 0.6, el=el, margin=1.25))), str(n)


def coins(n, seed=0, el=12.0, samples=64):
    """A stack of n coins, thin (1.0) and thick (1.8) mixed irregularly, neighbouring coins of different metals."""
    rnd = random.Random(seed)
    it = _items(rnd, n, lambda i: 0.010 if rnd.random() < 0.5 else 0.018, list(METAL), 0.006, 0.0, avoid=1)
    h = sum(x["t"] for x in it)
    return _render(dict(kind="coins", items=it, seed=seed, samples=samples, cam=_frame(h, 0.24, el=el))), str(n)


def chips(counts, seed=0, el=16.0, samples=64, W=900, H=1200):
    """Poker-chip stacks; thin (2.2) and thick (4.0) chips interleaved irregularly. Gold = the largest
    count; that stack is also clearly the highest. One stack: 'How many chips are in this stack?'"""
    rnd = random.Random(seed)
    stacks = []
    for c in counts:
        stacks.append(_items(rnd, c, lambda i: 0.022 if rnd.random() < 0.5 else 0.040, CHIP, 0.01, 0.0))
    hs = [sum(x["t"] for x in s) for s in stacks]
    k = counts.index(max(counts))
    assert len(counts) == 1 or sorted(counts)[-1] > sorted(counts)[-2] and all(hs[k] > hs[j] + 0.06 for j in range(len(counts)) if j != k), hs
    width = 0.5 * (len(counts) - 1) + 0.4
    cam = _frame(max(hs), width, el=el, W=W, H=H, margin=1.2)
    return _render(dict(kind="chips", stacks=stacks, tall=k, seed=seed, samples=samples, cam=cam)), str(max(counts))


def checkers(n, colors=(0, 1), seed=0, el=10.0, W=900, H=1300, margin=1.15, samples=64):
    """One stack of n draughts / checkers pieces (all the same size: 33 mm across, 8 mm thick, rounded edges),
    colours alternating in the given order (indices into CHECKER), on a light wooden table. Gold = n."""
    rnd = random.Random(seed)
    it = [dict(t=0.008, col=colors[i % len(colors)], dx=rnd.uniform(-0.0012, 0.0012), dy=rnd.uniform(-0.0006, 0.0006), rot=0.0)
          for i in range(n)]
    h = sum(x["t"] for x in it)
    return _render(dict(kind="checkers", items=it, seed=seed, samples=samples, cam=_frame(h, 0.036, el=el, lens=60, W=W, H=H, margin=margin))), str(n)


def checker_stacks(counts, colors=(0, 1), gap=0.042, seed=0, el=12.0, W=1100, H=900, margin=1.15, samples=64):
    """Several stacks of checker pieces in a loose row (centre distance `gap`, pieces 33 mm across), colours
    alternating within each stack. Gold = the largest count, which must lead the next one by >= 3 pieces."""
    srt = sorted(counts); assert srt[-1] - srt[-2] >= 3, counts
    rnd = random.Random(seed); k = len(counts); span = (k - 1) * gap
    stacks = [[dict(t=0.008, col=colors[i % len(colors)], dx=rnd.uniform(-0.0012, 0.0012), dy=rnd.uniform(-0.0006, 0.0006), rot=0.0)
               for i in range(c)] for c in counts]
    offs = [(-span / 2 + j * gap, rnd.uniform(-0.006, 0.006)) for j in range(k)]
    h = max(counts) * 0.008
    cam = _frame(h, span + 0.036, el=el, lens=60, W=W, H=H, margin=margin)
    return _render(dict(kind="checkers", stacks=stacks, offsets=offs, tall=counts.index(max(counts)), seed=seed, samples=samples, cam=cam)), str(max(counts))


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
    BANDS = {}  # gid -> (world z bottom, world z top, front point x, y) of its visible front band

    def tag(ob, gid):
        if gid:
            GROUPS.setdefault(gid, []).append(ob)
        return ob

    def mat(name, col, rough=0.5, metal=0.0, coat=0.0, noise=0.0, nscale=60.0):
        m = bpy.data.materials.new(name); m.use_nodes = True
        nt = m.node_tree; b = nt.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = rough
        b.inputs["Metallic"].default_value = metal
        if coat:
            b.inputs["Coat Weight"].default_value = coat
        if noise:  # fabric / paper grain as bump only (colour stays flat, so edges stay clean)
            t = nt.nodes.new("ShaderNodeTexNoise"); t.inputs["Scale"].default_value = nscale; t.inputs["Detail"].default_value = 4.0
            bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = noise
            nt.links.new(t.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
        return m

    def obj(me, name, m, loc, rotz=0.0, gid=None):
        ob = bpy.data.objects.new(name, me); coll.objects.link(ob)
        ob.data.materials.append(m); ob.location = loc; ob.rotation_euler = (0, 0, rotz)
        return tag(ob, gid)

    def box(name, half, loc, m, rotz=0.0, bevel=0.0, seg=3, gid=None):
        me = bpy.data.meshes.new(name); bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=2.0); bmesh.ops.scale(bm, vec=Vector(half), verts=bm.verts)
        bm.to_mesh(me); bm.free()
        ob = obj(me, name, m, loc, rotz, gid)
        if bevel:
            md = ob.modifiers.new("bv", "BEVEL"); md.width = bevel; md.segments = seg
            for p in me.polygons:
                p.use_smooth = True
        return ob

    def cone(name, r1, r2, depth, loc, m, rotz=0.0, seg=64, bevel=0.0, gid=None):
        me = bpy.data.meshes.new(name); bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r1, radius2=r2, depth=depth)
        bm.to_mesh(me); bm.free()
        ob = obj(me, name, m, loc, rotz, gid)
        if bevel:
            md = ob.modifiers.new("bv", "BEVEL"); md.width = bevel; md.segments = 3; md.limit_method = "ANGLE"
        for p in me.polygons:
            p.use_smooth = len(p.vertices) == 4
        return ob

    # ---- camera, light, world, table ----
    az, el = D2R(cam["az"]), D2R(cam["el"]); look = Vector(cam["look"])
    cpos = look + cam["dist"] * Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    cd = bpy.data.cameras.new("cam"); cd.lens = cam["lens"]; cd.clip_start = 0.01
    co = bpy.data.objects.new("cam", cd); coll.objects.link(co); co.location = cpos
    co.rotation_euler = (look - cpos).to_track_quat("-Z", "Y").to_euler(); sc.camera = co
    sd = bpy.data.lights.new("sun", "SUN"); sd.energy = 1.6; sd.angle = D2R(15)
    so = bpy.data.objects.new("sun", sd); coll.objects.link(so); so.rotation_euler = (D2R(40), D2R(10), D2R(cam["az"] + 130))
    ad = bpy.data.lights.new("fill", "AREA"); ad.energy = 12 * cam["dist"] ** 2; ad.size = cam["dist"]
    ao = bpy.data.objects.new("fill", ad); coll.objects.link(ao)
    ao.location = cpos * 1.1 + Vector((cam["dist"] * 0.3, 0, cam["dist"] * 0.4)); ao.rotation_euler = (look - ao.location).to_track_quat("-Z", "Y").to_euler()
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.8, 0.8, 0.82, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.35
    kind = spec["kind"]
    tablec = dict(books=(0.45, 0.28, 0.15), plates=(0.55, 0.42, 0.3), towels=(0.5, 0.35, 0.22), coins=(0.12, 0.2, 0.15), chips=(0.03, 0.25, 0.1), checkers=(0.62, 0.45, 0.26))[kind]
    box("table", (30, 30, 0.01), (0, 0, -0.01), mat("table", tablec, 0.6, noise=0.2, nscale=30))
    box("wall", (30, 0.01, 30), (0, 3.0 + cam["dist"] * 0.2, 0), mat("wall", (0.78, 0.76, 0.72), 0.9))
    meta = dict(kind=kind)

    def front_band(gid, x, y, z0, z1, r):
        BANDS[gid] = (z0, z1, x, y - r)

    if kind == "books":
        cream = mat("pages", (0.86, 0.82, 0.7), 0.9, noise=0.15, nscale=400)
        z = 0.0
        for i, b in enumerate(spec["items"]):
            g = f"item{i}"; t = b["t"]; W_, D_ = b["w"], b["d"]; x, y, rz = b["dx"], b["dy"], D2R(b["rot"])
            cm = mat(f"cover{i}", BOOK[b["col"]], 0.45, coat=0.15, noise=0.1, nscale=120)
            e = bpy.data.objects.new(f"book{i}", None); coll.objects.link(e); e.location = (x, y, z); e.rotation_euler = (0, 0, rz)
            ct = 0.0035
            parts = [box("cb", (W_ / 2, D_ / 2, ct / 2), (0, 0, ct / 2), cm, bevel=0.001, gid=g),
                     box("ct", (W_ / 2, D_ / 2, ct / 2), (0, 0, t - ct / 2), cm, bevel=0.001, gid=g),
                     box("sp", (W_ / 2, 0.004, t / 2), (0, -D_ / 2 + 0.002, t / 2), cm, bevel=min(0.004, t * 0.2), gid=g),
                     box("pg", (W_ / 2 - 0.006, D_ / 2 - 0.006, t / 2 - ct), (0, 0.001, t / 2), cream, gid=g)]
            for p in parts:
                p.parent = e
            front_band(g, x, y, z, z + t, D_ / 2)
            z += t + 0.0004
    elif kind == "plates":
        # each plate's rim sits one step (its own nesting depth) above the rim below; a plate's lower body
        # disappears inside the plate below it, as in a real nested stack
        R = 0.2; prev = 0.0
        for i, p in enumerate(spec["items"]):
            g = f"item{i}"; h = p["h"]; x, y = p["dx"], p["dy"]
            m = mat(f"plate{i}", PLATE[p["col"]], 0.25, coat=0.5)
            rim = h if i == 0 else prev + p["t"]
            cone("plate", R * 0.55, R, h, (x, y, rim - h / 2), m, bevel=0.002, gid=g)
            cone("rim", R + 0.0025, R + 0.0025, 0.0035, (x, y, rim - 0.0018), mat(f"rim{i}", (0.06, 0.06, 0.08), 0.4), gid=g)
            front_band(g, x, y, (prev if i else 0.0), rim, R)
            prev = rim
        meta["top"] = prev
    elif kind == "towels":
        z = 0.0
        for i, t_ in enumerate(spec["items"]):
            g = f"item{i}"; t = t_["t"]; x, y, rz = t_["dx"], t_["dy"], D2R(t_["rot"])
            m = mat(f"towel{i}", TOWEL[t_["col"]], 0.95, noise=1.0, nscale=150)
            box("towel", (0.28, 0.2, t / 2), (x, y, z + t / 2), m, rotz=rz, bevel=t * 0.45, seg=6, gid=g)
            front_band(g, x, y, z, z + t, 0.2)
            z += t
    elif kind == "coins":
        z = 0.0
        for i, c in enumerate(spec["items"]):
            g = f"item{i}"; t = c["t"]; x, y = c["dx"], c["dy"]
            m = mat(f"coin{i}", list(METAL.values())[c["col"]], 0.32, metal=1.0)
            cone("coin", 0.1, 0.1, t * 0.97, (x, y, z + t / 2), m, rotz=rnd.uniform(0, 6.28), bevel=0.0012, gid=g)
            front_band(g, x, y, z, z + t, 0.1)
            z += t
    elif kind == "checkers":
        # flat cylinders with rounded edges: the seam between two pieces shows as a dark groove.
        # One stack (items) or several (stacks + offsets); only the tallest stack (index tall) is counted.
        R = 0.0165
        stacks = spec.get("stacks") or [spec["items"]]; offs = spec.get("offsets") or [(0.0, 0.0)]; tall = spec.get("tall", 0)
        for s_, st in enumerate(stacks):
            ox, oy = offs[s_]; z = 0.0
            for i, c in enumerate(st):
                g = f"item{i}" if s_ == tall else None; t = c["t"]; x, y = ox + c["dx"], oy + c["dy"]
                m = mat(f"chk{s_}_{i}", CHECKER[c["col"]], 0.35, coat=0.4)
                cone("chk", R, R, t * 0.99, (x, y, z + t / 2), m, rotz=rnd.uniform(0, 6.28), bevel=0.0011, gid=g)
                cone("face", R * 0.72, R * 0.72, t * 0.99 + 0.0004, (x, y, z + t / 2), m, gid=g)  # shallow raised ring on the faces
                if g:
                    front_band(g, x, y, z, z + t, R)
                z += t
    elif kind == "chips":
        R = 0.19; inlay = mat("inlay", (0.9, 0.87, 0.78), 0.5)
        k = len(spec["stacks"]); span = (k - 1) * 0.5
        for s_, st in enumerate(spec["stacks"]):
            sx = -span / 2 + s_ * 0.5; sy = rnd.uniform(-0.1, 0.1) * (1 if s_ % 2 else -1) if k > 1 else 0.0
            z = 0.0
            for c, ch in enumerate(st):
                t = ch["t"]; g = f"item{c}" if s_ == spec["tall"] else None
                ob = cone(f"s{s_}c{c}", R, R, t * 0.97, (sx + ch["dx"], sy + ch["dy"], z + t / 2), mat(f"c{s_}_{c}", CHIP[ch["col"]], 0.45, coat=0.3),
                          rotz=rnd.uniform(0, 6.28), bevel=0.003, gid=g)
                il = cone(f"s{s_}c{c}i", R * 0.7, R * 0.7, t * 0.97 + 0.002, (0, 0, 0), inlay)
                il.parent = ob
                if g:
                    front_band(g, sx + ch["dx"], sy + ch["dy"], z, z + t, R)
                z += t

    # ---- visibility: rays through every second pixel (as gen6) and projected front band height ----
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    W, H = cam["W"], cam["H"]; ST = 2
    tr, br_, bl, tl = [Vector(v) for v in cd.view_frame(scene=sc)]
    R3 = co.matrix_world.to_3x3(); o = co.matrix_world.translation.copy()

    def ray(px, py):
        u, v = (px + 0.5) / W, 1 - (py + 0.5) / H
        return (R3 @ (bl + u * (br_ - bl) + v * (tl - bl))).normalized()

    gid_of = {ob.name: g for g, obs in GROUPS.items() for ob in obs}
    allv, allp, owner = [], [], []
    for ob in sc.objects:
        if ob.type != "MESH":
            continue
        ev = ob.evaluated_get(dg); me = ev.to_mesh(); M = ob.matrix_world
        base = len(allv); allv += [M @ v.co for v in me.vertices]
        for p in me.polygons:
            allp.append([base + i for i in p.vertices]); owner.append(gid_of.get(ob.name))
        ev.to_mesh_clear()
    tree = BVHTree.FromPolygons(allv, allp)
    vis = {g: 0 for g in GROUPS}
    for py in range(0, H, ST):
        for px in range(0, W, ST):
            loc, nrm, idx, dist = tree.ray_cast(o, ray(px, py))
            if idx is not None and owner[idx]:
                vis[owner[idx]] += 1
    bands = {}
    for g, (z0, z1, x, y) in BANDS.items():
        a = world_to_camera_view(sc, co, Vector((x, y, z0))); b = world_to_camera_view(sc, co, Vector((x, y, z1)))
        bands[g] = round((b.y - a.y) * H, 1)
    order = sorted(GROUPS, key=lambda s: int(s[4:]))
    meta["vis_px"] = [vis[g] * ST * ST for g in order]
    meta["band_px"] = [bands[g] for g in order]
    meta["n_counted"] = len(order)
    meta["min_px"] = min(meta["vis_px"]); meta["min_band_px"] = min(meta["band_px"])
    meta["ok"] = meta["min_px"] >= 400 and meta["min_band_px"] >= 7
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    json.dump(meta, open(out + ".json", "w"))


if __name__ == "__main__" and "--blender" in sys.argv:
    i = sys.argv.index("--blender")
    _bl_main(json.load(open(sys.argv[i + 1])), sys.argv[i + 2])
elif __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    jobs = dict(books=lambda: books(26, seed=1), plates=lambda: plates(24, seed=1), towels=lambda: towels(22, seed=1),
                coins=lambda: coins(25, seed=1), chips=lambda: chips((26,), seed=1))
    for k in sys.argv[2:] or list(jobs):
        im, g = jobs[k](); im.save(f"{out}/{k}.png")
        print(k, "gold", g, json.dumps({x: LAST_META.get(x) for x in ("ok", "n_counted", "min_px", "min_band_px")}), flush=True)
