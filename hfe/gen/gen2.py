"""Second batch of candidate HFE images (harder perception, still quick for a person)."""
import math, random
from PIL import Image, ImageDraw
from gen import SS, S, canvas, done, ctext, font, COL

INK = (30, 30, 30)


def poly(d, pts, fill, w):
    d.line([(x * SS, y * SS) for x, y in pts], fill=fill, width=w * SS, joint="curve")


# ---------- strings: several same-coloured strings, crossings only at clear angles ----------
def _bez(p0, p1, p2, p3, n=160):
    out = []
    for k in range(n + 1):
        t = k / n
        out.append(((1 - t) ** 3 * p0[0] + 3 * (1 - t) ** 2 * t * p1[0] + 3 * (1 - t) * t * t * p2[0] + t ** 3 * p3[0],
                    (1 - t) ** 3 * p0[1] + 3 * (1 - t) ** 2 * t * p1[1] + 3 * (1 - t) * t * t * p2[1] + t ** 3 * p3[1]))
    return out


def _clear(curves, min_angle=38, min_gap=26):
    """True when every pair of curves is either far apart or crossing at a steep angle."""
    for i in range(len(curves)):
        for j in range(i + 1, len(curves)):
            a, b = curves[i], curves[j]
            for ka in range(4, len(a) - 4, 2):
                for kb in range(4, len(b) - 4, 2):
                    if abs(a[ka][0] - b[kb][0]) < min_gap and abs(a[ka][1] - b[kb][1]) < min_gap:
                        if math.hypot(a[ka][0] - b[kb][0], a[ka][1] - b[kb][1]) < min_gap:
                            t1 = math.atan2(a[ka + 2][1] - a[ka - 2][1], a[ka + 2][0] - a[ka - 2][0])
                            t2 = math.atan2(b[kb + 2][1] - b[kb - 2][1], b[kb + 2][0] - b[kb - 2][0])
                            ang = abs(math.degrees(t1 - t2)) % 180
                            ang = min(ang, 180 - ang)
                            if ang < min_angle:
                                return False
    return True


def strings(n=6, seed=0, tops=("Ava", "Ben", "Cleo", "Dan", "Eve", "Finn", "Gus"), prizes=("kite", "ball", "book", "drum", "doll", "boat", "bear")):
    rnd = random.Random(seed)
    W = 170 * n + 60
    xs = [115 + i * 170 for i in range(n)]
    for _ in range(4000):
        perm = list(range(n)); rnd.shuffle(perm)
        if sum(1 for i in range(n) if perm[i] == i) > 0:
            continue
        curves = [_bez((xs[i], 105), (xs[i] + rnd.uniform(-260, 260), rnd.uniform(240, 420)), (xs[perm[i]] + rnd.uniform(-260, 260), rnd.uniform(420, 600)), (xs[perm[i]], 705)) for i in range(n)]
        if all(40 < x < W - 40 for c in curves for x, _ in c) and _clear(curves):
            break
    else:
        raise RuntimeError("no clear layout")
    im, d = canvas(W, 810)
    f = font(28)
    for i in range(n):
        d.rounded_rectangle(S(xs[i] - 62, 40, xs[i] + 62, 105), radius=12 * SS, fill=(225, 232, 245), outline=INK, width=3 * SS)
        ctext(d, (xs[i], 72), tops[i], f)
        d.rounded_rectangle(S(xs[i] - 62, 705, xs[i] + 62, 770), radius=12 * SS, fill=(255, 244, 200), outline=INK, width=3 * SS)
        ctext(d, (xs[i], 737), prizes[i], f)
    for c in curves:
        poly(d, c, (40, 40, 40), 5)
    return done(im), {tops[i]: prizes[perm[i]] for i in range(n)}


# ---------- spot the difference ----------
SHAPES = ("circle", "square", "triangle", "diamond")


def _shape(d, kind, cx, cy, r, col):
    if kind == "circle":
        d.ellipse(S(cx - r, cy - r, cx + r, cy + r), fill=col, outline=INK, width=3 * SS)
    elif kind == "square":
        d.rectangle(S(cx - r, cy - r, cx + r, cy + r), fill=col, outline=INK, width=3 * SS)
    elif kind == "triangle":
        d.polygon(S(cx, cy - r, cx + r, cy + r, cx - r, cy + r), fill=col, outline=INK)
    else:
        d.polygon(S(cx, cy - r, cx + r, cy, cx, cy + r, cx - r, cy), fill=col, outline=INK)


def spotdiff(cols=7, rows=6, seed=0, change="colour"):
    rnd = random.Random(seed)
    names = ["red", "blue", "green", "yellow", "purple", "orange"]
    g = [[(rnd.choice(SHAPES), rnd.choice(names)) for _ in range(cols)] for _ in range(rows)]
    r0, c0 = rnd.randrange(rows), rnd.randrange(cols)
    k, col = g[r0][c0]
    g2 = [row[:] for row in g]
    g2[r0][c0] = (k, rnd.choice([n for n in names if n != col])) if change == "colour" else (rnd.choice([s for s in SHAPES if s != k]), col)
    cell = 78
    pw, ph = cols * cell + 60, rows * cell + 70
    im, d = canvas(pw * 2 + 40, ph + 20, (255, 255, 255))
    f = font(24)
    for p, grid in enumerate((g, g2)):
        ox = 20 + p * (pw + 20)
        d.rectangle(S(ox - 8, 6, ox + pw - 12, ph + 8), outline=(150, 150, 150), width=2 * SS)
        for c in range(cols):
            ctext(d, (ox + 50 + c * cell + cell / 2 - 10, 30), "ABCDEFGH"[c], f)
        for r in range(rows):
            ctext(d, (ox + 16, 60 + r * cell + cell / 2 - 5), str(r + 1), f)
            for c in range(cols):
                kk, cc = grid[r][c]
                _shape(d, kk, ox + 50 + c * cell + cell / 2 - 10, 60 + r * cell + cell / 2 - 5, 27, COL[cc])
    return done(im), "ABCDEFGH"[c0] + str(r0 + 1)


# ---------- maze with three exits ----------
def maze(n=11, seed=0):
    rnd = random.Random(seed)
    while True:
        # spanning tree by randomized DFS
        open_e = set()
        seen = {(0, 0)}
        st = [(0, 0)]
        par = {}
        while st:
            x, y = st[-1]
            nb = [(x + dx, y + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)) if 0 <= x + dx < n and 0 <= y + dy < n and (x + dx, y + dy) not in seen]
            if not nb:
                st.pop(); continue
            c = rnd.choice(nb)
            seen.add(c); par[c] = (x, y); open_e.add(frozenset(((x, y), c))); st.append(c)
        start = (n // 2, n // 2)
        exits = {"A": (rnd.randrange(1, n - 1), 0), "B": (n - 1, rnd.randrange(1, n - 1)), "C": (rnd.randrange(1, n - 1), n - 1)}

        def path(a):
            p = [a]
            while p[-1] in par:
                p.append(par[p[-1]])
            return p

        def route(a, b):
            pa, pb = path(a), path(b)
            sb = set(pb)
            i = next(k for k, v in enumerate(pa) if v in sb)
            j = pb.index(pa[i])
            return pa[:i + 1] + pb[:j][::-1]
        good = rnd.choice("ABC")
        keep = route(start, exits[good])
        keep_e = {frozenset(e) for e in zip(keep, keep[1:])}
        ok = True
        for k, e in exits.items():
            if k == good:
                continue
            r = route(start, e)
            cand = [frozenset(x) for x in zip(r, r[1:]) if frozenset(x) not in keep_e]
            # cut far from both ends so the dead end is not visible at a glance
            cand = cand[2:-2]
            if not cand:
                ok = False; break
            open_e.discard(rnd.choice(cand))
        if ok and len(keep) >= n + 4:
            break
    cell = 56
    off = 70
    im, d = canvas(n * cell + 2 * off, n * cell + 2 * off, (255, 255, 255))
    f = font(34)

    def wall(x1, y1, x2, y2):
        d.line(S(off + x1 * cell, off + y1 * cell, off + x2 * cell, off + y2 * cell), fill=INK, width=5 * SS)
    gaps = {"A": ("top", exits["A"][0]), "B": ("right", exits["B"][1]), "C": ("bottom", exits["C"][0])}
    for i in range(n):
        if gaps["A"][1] != i: wall(i, 0, i + 1, 0)
        if gaps["C"][1] != i: wall(i, n, i + 1, n)
        wall(0, i, 0, i + 1)
        if gaps["B"][1] != i: wall(n, i, n, i + 1)
    for x in range(n):
        for y in range(n):
            if x + 1 < n and frozenset(((x, y), (x + 1, y))) not in open_e: wall(x + 1, y, x + 1, y + 1)
            if y + 1 < n and frozenset(((x, y), (x, y + 1))) not in open_e: wall(x, y + 1, x + 1, y + 1)
    ctext(d, (off + exits["A"][0] * cell + cell / 2, off - 34), "A", f, (200, 40, 40))
    ctext(d, (off + n * cell + 34, off + exits["B"][1] * cell + cell / 2), "B", f, (200, 40, 40))
    ctext(d, (off + exits["C"][0] * cell + cell / 2, off + n * cell + 34), "C", f, (200, 40, 40))
    sx, sy = off + start[0] * cell + cell / 2, off + start[1] * cell + cell / 2
    d.ellipse(S(sx - 15, sy - 15, sx + 15, sy + 15), fill=(40, 110, 220))
    return done(im), good


# ---------- scattered arrows: count one direction ----------
def scatter_arrows(n=34, seed=0):
    rnd = random.Random(seed)
    im, d = canvas(1000, 700, (250, 250, 250))
    pos, dirs = [], []
    D = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
    for _ in range(n):
        for _ in range(3000):
            x, y = rnd.uniform(60, 940), rnd.uniform(60, 640)
            if all(math.hypot(x - a, y - b) > 86 for a, b in pos):
                break
        pos.append((x, y))
        k = rnd.choice(list(D)); dirs.append(k)
        dx, dy = D[k]
        col = COL[rnd.choice(["red", "blue", "green", "purple", "orange"])]
        x1, y1, x2, y2 = x - dx * 26, y - dy * 26, x + dx * 22, y + dy * 22
        d.line(S(x1, y1, x2, y2), fill=col, width=8 * SS)
        px, py = -dy, dx
        d.polygon(S(x2 + dx * 12, y2 + dy * 12, x2 - dx * 12 + px * 15, y2 - dy * 12 + py * 15, x2 - dx * 12 - px * 15, y2 - dy * 12 - py * 15), fill=col)
    return done(im), {k: dirs.count(k) for k in D}


# ---------- analog clock ----------
def clockface(h=7, m=43):
    im, d = canvas(640, 640)
    c, r = 320, 280
    d.ellipse(S(c - r, c - r, c + r, c + r), fill=(255, 255, 255), outline=INK, width=8 * SS)
    f = font(42)
    for i in range(60):
        a = math.radians(i * 6 - 90)
        r1 = 250 if i % 5 == 0 else 264
        d.line(S(c + r1 * math.cos(a), c + r1 * math.sin(a), c + 276 * math.cos(a), c + 276 * math.sin(a)), fill=INK, width=(5 if i % 5 == 0 else 2) * SS)
    for i in range(1, 13):
        a = math.radians(i * 30 - 90)
        ctext(d, (c + 212 * math.cos(a), c + 212 * math.sin(a)), str(i), f)
    for ang, ln, w in ((h % 12 * 30 + m * 0.5, 135, 13), (m * 6, 225, 7)):
        a = math.radians(ang - 90)
        d.line(S(c - 22 * math.cos(a), c - 22 * math.sin(a), c + ln * math.cos(a), c + ln * math.sin(a)), fill=INK, width=w * SS)
    d.ellipse(S(c - 12, c - 12, c + 12, c + 12), fill=INK)
    return done(im), f"{h}:{m:02d}"


# ---------- beads on a spiral string ----------
def spiral(n=32, seed=0):
    rnd = random.Random(seed)
    names = ["red", "blue", "green", "yellow", "purple", "orange", "pink"]
    im, d = canvas(820, 820, (245, 245, 240))
    pts, th, cols = [], 0.0, []
    r0, k = 52, 16.5
    for i in range(n):
        r = r0 + k * th
        pts.append((410 + r * math.cos(th), 410 + r * math.sin(th)))
        th += 50 / r
    line = []
    t = 0.0
    while t <= th:
        r = r0 + k * t
        line.append((410 + r * math.cos(t), 410 + r * math.sin(t))); t += 0.03
    poly(d, line, (120, 120, 120), 3)
    prev = None
    for i, (x, y) in enumerate(pts):
        c = rnd.choice([q for q in names if q != prev]); prev = c; cols.append(c)
        d.ellipse(S(x - 20, y - 20, x + 20, y + 20), fill=COL[c], outline=INK, width=3 * SS)
    # a knot (black square) marks the inner end
    x, y = 410 + (r0 - 34) * math.cos(-0.6), 410 + (r0 - 34) * math.sin(-0.6)
    d.rectangle(S(x - 12, y - 12, x + 12, y + 12), fill=INK)
    return done(im), cols


# ---------- matching cards: exactly two cards are identical ----------
def cards(n=8, seed=0):
    rnd = random.Random(seed)
    names = ["red", "blue", "green", "yellow"]

    def card():
        return tuple(rnd.choice(names) for _ in range(9))
    base = card()
    deck = [base]
    while len(deck) < n - 1:
        c = list(base)
        for i in rnd.sample(range(9), rnd.choice([1, 2])):
            c[i] = rnd.choice([q for q in names if q != c[i]])
        c = tuple(c)
        if c not in deck:
            deck.append(c)
    twin = rnd.randrange(1, n - 1)
    deck.append(deck[twin])
    order = list(range(n)); rnd.shuffle(order)
    deck = [deck[i] for i in order]
    pair = sorted(i + 1 for i, c in enumerate(deck) if deck.count(c) == 2)
    im, d = canvas(1000, 560, (60, 90, 70))
    f = font(30)
    for i, c in enumerate(deck):
        ox, oy = 30 + (i % 4) * 242, 20 + (i // 4) * 270
        d.rounded_rectangle(S(ox, oy, ox + 214, oy + 250), radius=14 * SS, fill=(255, 255, 255), outline=INK, width=3 * SS)
        ctext(d, (ox + 107, oy + 26), str(i + 1), f)
        for k, col in enumerate(c):
            cx, cy = ox + 47 + (k % 3) * 60, oy + 82 + (k // 3) * 60
            d.ellipse(S(cx - 22, cy - 22, cx + 22, cy + 22), fill=COL[col], outline=INK, width=2 * SS)
    return done(im), pair


# ---------- long shelf ----------
def longshelf(n=30, seed=0):
    rnd = random.Random(seed)
    names = list(COL)
    im, d = canvas(1200, 300, (245, 240, 230))
    d.rectangle(S(20, 250, 1180, 268), fill=(110, 75, 45))
    x, cols, prev = 40, [], None
    for _ in range(n):
        c = rnd.choice([q for q in names if q != prev]); prev = c; cols.append(c)
        w, h = rnd.randint(28, 44), rnd.randint(150, 215)
        d.rectangle(S(x, 250 - h, x + w, 250), fill=COL[c], outline=INK, width=3 * SS)
        x += w + 1
    return done(im), cols
