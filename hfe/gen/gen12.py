"""Twelfth batch: candidates for a SECOND family that should break all three frontier models, GPT included.

Why GPT solved every counting image (rounds 6-11, family 1): it counts tall stacks band by band and answers
tersely and exactly. On the public items, GPT fails in two other ways:
  (1) premise acceptance - when the prompt names a count that is close to the true one and the count is hard
      (public 442: "which box contains six keys?" -> "Box 4" although it holds 4), it answers the premise
      instead of checking it. With easy counts (round 4) it does check.
  (2) schema override - a default mechanical / geometric schema replaces what the picture shows
      (public 486: a pulley on the back of a belt; 450: a skewed compass; 266: chairs assumed symmetric).
Candidates here:
  A  chips_fp  - a near-miss false premise on hard stack counts (Blender, gen6 chips): "which stack has exactly
                 N chips?" where no stack has N (one stack has N+1). Control: the same wording with easy counts.
  B  belt      - a serpentine belt (car-engine style, flat drawing): pulleys inside the loop turn with the
                 driver, pulleys pressed on the BACK of the belt turn the other way. Gold from the belt geometry.
  C  gears     - a gear train drawn flat; one variant has a gear that does not touch its neighbour (gap), so it
                 does not turn. Gold from the mesh graph.
Every function returns (PIL image, gold, meta). Belts and gears are drawn with matplotlib (no external images)."""
import math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------- A: false premise on hard stack counts
def chips_fp(counts, colors, el=18.0, W=1100, H=800, margin=1.3, seed=0, samples=64, gap=0.5):
    """Stacks of poker chips (gen6 Blender scene, framed as family 1). Returns the image and the counts."""
    import gen6, gen9
    h = max(counts) * 0.034; width = gap * (len(counts) - 1) + 0.45
    cam = gen9._frame(h, width, el=el, lens=55, W=W, H=H, margin=margin)
    spec = dict(kind="chips", counts=list(counts), colors=list(colors), jitter=0.012, seed=seed, samples=samples, cam=cam)
    if gap != 0.5:
        spec["gap"] = gap
    im = gen6._render(spec)
    return im, list(counts), gen6.LAST_META


# ---------------------------------------------------------------- B: serpentine belt
def _tangent(c1, r1, c2, r2):
    """Belt segment from pulley 1 to pulley 2. r are SIGNED radii: + = pulley on the left of the travel
    direction (inside a loop run counter-clockwise), - = on the right (pressed on the back of the belt).
    Returns the two tangent points."""
    dx, dy = c2[0] - c1[0], c2[1] - c1[1]; D = math.hypot(dx, dy); th = math.atan2(dy, dx)
    ph = th - math.asin((r2 - r1) / D)
    nl = (-math.sin(ph), math.cos(ph))
    p1 = (c1[0] - r1 * nl[0], c1[1] - r1 * nl[1]); p2 = (c2[0] - r2 * nl[0], c2[1] - r2 * nl[1])
    return p1, p2


def belt(pulleys, driver, cw=True, size=(1300, 1000), seed=0, title=None):
    """pulleys: list of (label, x, y, r, side) in the order the belt runs COUNTER-CLOCKWISE; side +1 = the
    pulley is inside the loop (ribbed face of the belt), -1 = the belt runs over its back (idler / tensioner).
    The driver (side +1) turns clockwise if cw. Gold for every pulley: inside pulleys turn like the driver,
    back-side pulleys the other way."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Wedge
    import numpy as np
    from PIL import Image
    n = len(pulleys)
    sgn = {p[0]: p[4] for p in pulleys}
    assert sgn[driver] == 1
    # belt travel is CCW in our parametrisation; the driver (inside) turns CCW with it. If the driver turns
    # clockwise, the whole belt runs the other way: inside pulleys clockwise, back-side pulleys counter-clockwise.
    gold = {}
    for lab, s in sgn.items():
        same = (s == 1)
        gold[lab] = ("clockwise" if cw else "counter-clockwise") if same else ("counter-clockwise" if cw else "clockwise")
    segs = []
    for i in range(n):
        a, b = pulleys[i], pulleys[(i + 1) % n]
        segs.append(_tangent((a[1], a[2]), a[3] * a[4], (b[1], b[2]), b[3] * b[4]))
    # path: for pulley i, arc from end of segment i-1 to start of segment i
    pts = []
    meta = dict(wrap={})
    for i in range(n):
        lab, x, y, r, s = pulleys[i]
        pin = segs[i - 1][1]; pout = segs[i][0]
        a0 = math.atan2(pin[1] - y, pin[0] - x); a1 = math.atan2(pout[1] - y, pout[0] - x)
        if s == 1:  # CCW around the pulley
            sweep = (a1 - a0) % (2 * math.pi)
        else:
            sweep = -((a0 - a1) % (2 * math.pi))
        meta["wrap"][lab] = round(math.degrees(abs(sweep)), 1)
        meta.setdefault("mid", {})[lab] = (x + r * math.cos(a0 + sweep / 2), y + r * math.sin(a0 + sweep / 2))
        k = max(8, int(abs(sweep) / 0.03))
        for t in np.linspace(0, 1, k):
            a = a0 + sweep * t
            pts.append((x + r * math.cos(a), y + r * math.sin(a)))
    pts.append(pts[0])
    # sanity: every pulley is wrapped by a real arc, the belt does not cross itself
    for lab, w in meta["wrap"].items():
        assert 12 <= w <= 300, (lab, w)
    P = np.array(pts)
    segs_xy = [(P[i], P[i + 1]) for i in range(len(P) - 1)]
    def inter(p, q, u, v):
        d = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return (d(p, q, u) * d(p, q, v) < 0) and (d(u, v, p) * d(u, v, q) < 0)
    m = len(segs_xy); crossings = 0
    for i in range(0, m, 3):
        for j in range(i + 3, m, 3):
            if j >= m - 2 and i == 0: continue
            if inter(*segs_xy[i], *segs_xy[j]): crossings += 1
    meta["crossings"] = crossings
    assert crossings == 0, crossings
    # every pulley keeps clear of the belt it does not touch and of the other pulleys
    for i, (lab, x, y, r, s) in enumerate(pulleys):
        for j, (lab2, x2, y2, r2, s2) in enumerate(pulleys):
            if j > i: assert math.hypot(x - x2, y - y2) > r + r2 + 0.25, (lab, lab2)
    # draw
    W, H = size
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_aspect("equal"); ax.axis("off")
    fig.patch.set_facecolor("#eceae4")
    xs = [p[1] for p in pulleys]; ys = [p[2] for p in pulleys]; R = max(p[3] for p in pulleys)
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    span = max(max(xs) - min(xs), (max(ys) - min(ys)) * W / H) / 2 + R + 1.3
    ax.set_xlim(cx - span, cx + span); ax.set_ylim(cy - span * H / W, cy + span * H / W)
    ax.plot(P[:, 0], P[:, 1], color="#1b1b1b", lw=11, solid_capstyle="round", zorder=3)
    for lab, x, y, r, s in pulleys:
        ax.add_patch(Circle((x, y), r, facecolor="#a3a7ac", edgecolor="#3b3d40", lw=2.5, zorder=2))
        ax.add_patch(Circle((x, y), r * 0.72, facecolor="none", edgecolor="#6c7075", lw=1.5, zorder=4))
        for k in range(5):
            a = 2 * math.pi * k / 5 + 0.3
            ax.plot([x + 0.18 * r * math.cos(a), x + 0.62 * r * math.cos(a)], [y + 0.18 * r * math.sin(a), y + 0.62 * r * math.sin(a)], color="#55595e", lw=2, zorder=4)
        ax.add_patch(Circle((x, y), r * 0.16, facecolor="#2e3033", edgecolor="none", zorder=5))
    # labels: next to the pulley, on the side away from the belt for back-side pulleys, on the belt side
    # (outside the loop) for the others
    for lab, x, y, r, s in pulleys:
        mx, my = meta["mid"][lab]
        ang = math.atan2(my - y, mx - x) + (math.pi if s == -1 else 0.0)
        d = r + 0.5
        ax.text(x + d * math.cos(ang), y + d * math.sin(ang), lab, fontsize=30, fontweight="bold", ha="center", va="center", color="#111", zorder=6,
                bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec="#111", lw=1.5))
    fig.canvas.draw()
    im = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
    plt.close(fig)
    meta["gold_all"] = gold
    return im, gold, meta


# ---------------------------------------------------------------- C: gear train
def _gear_poly(x, y, N, m, phase):
    import numpy as np
    rp = m * N / 2; ra = rp + m; rd = rp - 1.25 * m
    pts = []
    for k in range(N):
        a = phase + 2 * math.pi * k / N; p = 2 * math.pi / N
        for frac, rr in ((-0.5, rd), (-0.27, rd), (-0.15, ra), (0.15, ra), (0.27, rd), (0.5, rd)):
            pts.append((x + rr * math.cos(a + frac * p), y + rr * math.sin(a + frac * p)))
    return np.array(pts)


def gears(spec, links, driver, cw=True, m=0.12, size=(1300, 1000), gap_pairs=()):
    """spec: list of (label, N teeth, x, y) - positions are only hints; each gear in `links` (child, parent)
    is placed on the pitch-circle distance from its parent along the hinted direction (plus 4 modules of
    clearance for pairs in gap_pairs, so the teeth do not touch). Gold: turn direction by mesh parity, or
    'does not turn' for gears not connected to the driver."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Circle
    from matplotlib.path import Path
    from PIL import Image
    import numpy as np
    G = {lab: dict(N=N, x=x, y=y, phase=0.0) for lab, N, x, y in spec}
    order = [spec[0][0]] + [c for c, p in links]
    adj = {lab: set() for lab in G}
    for c, p in links:
        gc, gp = G[c], G[p]
        rp, rc = m * gp["N"] / 2, m * gc["N"] / 2
        th = math.atan2(gc["y"] - gp["y"], gc["x"] - gp["x"])
        d = rp + rc + (4.0 * m if (c, p) in gap_pairs or (p, c) in gap_pairs else 0)
        gc["x"], gc["y"] = gp["x"] + d * math.cos(th), gp["y"] + d * math.sin(th)
        # phase so that a gap of the child faces a tooth of the parent along the centre line
        dp = (th - gp["phase"]) % (2 * math.pi / gp["N"])
        gc["phase"] = th + math.pi + math.pi / gc["N"] + dp * gp["N"] / gc["N"]
        if not ((c, p) in gap_pairs or (p, c) in gap_pairs):
            adj[c].add(p); adj[p].add(c)
    # check: meshing pairs have overlapping addendum circles; no other pair comes within 1.5 modules
    meta = dict(pairs={})
    labs = list(G)
    polys = {l: _gear_poly(G[l]["x"], G[l]["y"], G[l]["N"], m, G[l]["phase"]) for l in labs}
    for i, a in enumerate(labs):
        for b in labs[i + 1:]:
            ga, gb = G[a], G[b]
            d = math.hypot(ga["x"] - gb["x"], ga["y"] - gb["y"]); pitch = m * (ga["N"] + gb["N"]) / 2
            meshed = b in adj[a]
            # tooth interference: points of one polygon strictly inside the other
            pa, pb = Path(polys[a]), Path(polys[b])
            inside = int(pa.contains_points(polys[b]).sum() + pb.contains_points(polys[a]).sum())
            meta["pairs"][a + b] = dict(d=round(d, 3), pitch=round(pitch, 3), meshed=meshed, inside=inside)
            if meshed:
                assert abs(d - pitch) < 1e-6 and inside == 0, (a, b, inside)
            else:
                assert d - pitch >= 2.2 * m - 1e-6 and inside == 0, (a, b, d - pitch)
    # gold by BFS parity
    gold = {l: "does not turn" for l in G}
    gold[driver] = "clockwise" if cw else "counter-clockwise"
    seen = {driver: 0}; q = [driver]
    while q:
        u = q.pop(0)
        for v in adj[u]:
            if v not in seen:
                seen[v] = seen[u] + 1; q.append(v)
                gold[v] = ("clockwise" if cw else "counter-clockwise") if seen[v] % 2 == 0 else ("counter-clockwise" if cw else "clockwise")
    # draw
    W, H = size
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_aspect("equal"); ax.axis("off")
    fig.patch.set_facecolor("#f1efe9")
    xs = [g["x"] for g in G.values()]; ys = [g["y"] for g in G.values()]
    R = max(m * g["N"] / 2 + m for g in G.values())
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    span = max(max(xs) - min(xs), (max(ys) - min(ys)) * W / H) / 2 + R + 0.3
    ax.set_xlim(cx - span, cx + span); ax.set_ylim(cy - span * H / W, cy + span * H / W)
    cols = ["#c9a24a", "#9aa7b4", "#b87a4b", "#8fa58a", "#b9a3c4", "#c98d8d", "#a9b8c9", "#d0b98a"]
    for i, l in enumerate(labs):
        g = G[l]
        ax.add_patch(Polygon(polys[l], closed=True, facecolor=cols[i % len(cols)], edgecolor="#2a2a2a", lw=1.6, zorder=2))
        rp = m * g["N"] / 2
        ax.add_patch(Circle((g["x"], g["y"]), rp * 0.18 + 0.05, facecolor="#2a2a2a", zorder=3))
        ax.text(g["x"], g["y"] + rp * 0.45, l, fontsize=30, fontweight="bold", ha="center", va="center", zorder=4,
                bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec="#111", lw=1.4))
    fig.canvas.draw()
    im = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
    plt.close(fig)
    meta["gold_all"] = gold
    return im, gold, meta
