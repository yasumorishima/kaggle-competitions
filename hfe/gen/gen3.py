"""Third batch of candidate HFE images. Each one uses a mechanism the frontier models still
miss on the public set (reading a tilt, binding an attribute to one letter inside a word,
taking another person's left and right), on subjects the public families do not use."""
import math, random
from gen import SS, S, canvas, done, ctext, font

INK = (30, 30, 30)
RED = (214, 40, 40)
GREEN = (30, 150, 70)
BLUE = (40, 90, 200)
ORANGE = (235, 140, 20)


def _rot(pts, ang, cx, cy):
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in pts]


def _pg(d, pts, **kw):
    d.polygon([(x * SS, y * SS) for x, y in pts], **kw)


# ---------- torch on the floor: which toy is it pointing at ----------
def torch(n=8, target=3, off=0.0, seed=0):
    """A torch lies in the middle of a rug, pointing at one of n lettered toys on a ring.
    `off` rotates the whole ring so the toys do not sit on the compass points."""
    rnd = random.Random(seed)
    W = 900; c = W // 2; R = 360
    im, d = canvas(W, W)
    d.ellipse(S(c - 300, c - 300, c + 300, c + 300), fill=(236, 228, 210), outline=(190, 175, 150), width=4 * SS)
    letters = list("ABCDEFGHJK"[:n]); rnd.shuffle(letters)
    f = font(40)
    angs = [off + i * 360 / n for i in range(n)]
    for a, L in zip(angs, letters):
        x, y = c + R * math.cos(math.radians(a)), c + R * math.sin(math.radians(a))
        d.ellipse(S(x - 44, y - 44, x + 44, y + 44), fill=(255, 255, 255), outline=INK, width=4 * SS)
        ctext(d, (x, y), L, f)
    a = angs[target]
    body = [(-95, -24), (35, -24), (35, 24), (-95, 24)]
    head = [(35, -24), (70, -42), (95, -42), (95, 42), (70, 42), (35, 24)]
    _pg(d, _rot(body, a, c, c), fill=(70, 80, 95), outline=INK)
    _pg(d, _rot(head, a, c, c), fill=(245, 205, 60), outline=INK)
    _pg(d, _rot([(-60, -9), (-30, -9), (-30, 9), (-60, 9)], a, c, c), fill=RED)
    return done(im), letters[target]


# ---------- one red letter in each word ----------
def redletters(words, idx, color=RED):
    """Stacked words; in each word exactly one letter is red. Gold = the red letters, top to bottom."""
    f = font(64)
    W = 760; H = 110 * len(words) + 80
    im, d = canvas(W, H, bg=(255, 255, 255))
    for r, (w, k) in enumerate(zip(words, idx)):
        widths = [d.textlength(ch, font=f) / SS for ch in w]
        gap = 10
        x = (W - sum(widths) - gap * (len(w) - 1)) / 2
        y = 95 + r * 110
        for j, ch in enumerate(w):
            d.text(((x + widths[j] / 2) * SS, y * SS), ch, font=f, fill=color if j == k else INK, anchor="mm")
            x += widths[j] + gap
    return done(im), "".join(w[k] for w, k in zip(words, idx))


# ---------- letter tiles on a fridge ----------
def tiles(rows, cols_of, pick="green"):
    """Rows of coloured letter tiles. Gold = the letters on tiles of colour `pick`, in reading order."""
    pal = {"green": GREEN, "red": RED, "blue": BLUE, "orange": ORANGE}
    n = max(len(r) for r in rows)
    W = 96 * n + 120; H = 120 * len(rows) + 90
    im, d = canvas(W, H, bg=(238, 240, 243))
    f = font(52)
    out = []
    for r, (w, cs) in enumerate(zip(rows, cols_of)):
        x0 = (W - 96 * len(w)) / 2
        for j, (ch, cn) in enumerate(zip(w, cs)):
            x, y = x0 + 96 * j + 48, 105 + 120 * r
            d.rounded_rectangle(S(x - 41, y - 46, x + 41, y + 46), radius=12 * SS, fill=pal[cn], outline=INK, width=3 * SS)
            ctext(d, (x, y), ch, f, fill=(255, 255, 255))
            if cn == pick:
                out.append(ch)
    return done(im), "".join(out)


# ---------- whose left: a person seen from above ----------
def _person(d, cx, cy, face, col=(60, 110, 200)):
    """Top view: shoulders, head, and a nose/cap peak on the facing side. face in degrees, 0 = right, 90 = down."""
    sh = [(-22, -58), (22, -58), (30, 0), (22, 58), (-22, 58), (-30, 0)]
    _pg(d, _rot(sh, face, cx, cy), fill=col, outline=INK)
    hx, hy = cx, cy
    d.ellipse(S(hx - 30, hy - 30, hx + 30, hy + 30), fill=(240, 205, 170), outline=INK, width=3 * SS)
    _pg(d, _rot([(24, -20), (58, 0), (24, 20)], face, cx, cy), fill=(200, 40, 40), outline=INK)


def whoseleft(face=215, seed=0, things=("lamp", "plant", "door", "sofa")):
    """Four labelled things sit ahead, behind, left and right of a person. Gold = dict side -> thing."""
    rnd = random.Random(seed)
    W = 900; c = W // 2; R = 310
    im, d = canvas(W, W)
    names = list(things); rnd.shuffle(names)
    f = font(34)
    g = {}
    # screen y points down, so the person's right hand is at face + 90 on screen
    for side, da in (("ahead", 0), ("right", 90), ("behind", 180), ("left", 270)):
        a = math.radians(face + da)
        x, y = c + R * math.cos(a), c + R * math.sin(a)
        d.rounded_rectangle(S(x - 80, y - 38, x + 80, y + 38), radius=12 * SS, fill=(255, 250, 225), outline=INK, width=3 * SS)
        ctext(d, (x, y), names[len(g)], f)
        g[side] = names[len(g)]
    _person(d, c, c, face)
    return done(im), g


# ---------- round table: who sits on someone's left ----------
def table(names=("Ana", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus"), who=0, off=0.0, seed=0):
    """People sit round a table facing the centre. Gold = dict with the neighbour on `who`'s left and right."""
    rnd = random.Random(seed)
    ns = list(names); rnd.shuffle(ns)
    n = len(ns)
    W = 900; c = W // 2; R = 300
    im, d = canvas(W, W)
    d.ellipse(S(c - 185, c - 185, c + 185, c + 185), fill=(205, 170, 125), outline=INK, width=4 * SS)
    f = font(32)
    for i, nm in enumerate(ns):
        a = off + i * 360 / n
        x, y = c + R * math.cos(math.radians(a)), c + R * math.sin(math.radians(a))
        _person(d, x, y, a + 180, col=(90, 140, 110))
        lx, ly = c + (R + 95) * math.cos(math.radians(a)), c + (R + 95) * math.sin(math.radians(a))
        ctext(d, (lx, ly), nm, f)
    i = ns.index(names[who])
    # seat angle grows clockwise on screen; a person facing the centre has the next clockwise seat on their left
    return done(im), {"left": ns[(i + 1) % n], "right": ns[(i - 1) % n], "who": names[who]}


if __name__ == "__main__":
    import sys, os
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for name, (im, g) in {
        "torch_skew": torch(8, 3, off=11.0, seed=1), "torch_axis": torch(8, 2, off=0.0, seed=2),
        "red": redletters(["PLANET", "MARKET", "WINDOW", "BASKET", "GARDEN"], [2, 4, 3, 1, 4]),
        "tiles": tiles(["BREAD", "MILKY", "ONION"], [["red", "green", "red", "blue", "green"], ["blue", "red", "green", "orange", "red"], ["green", "blue", "red", "red", "green"]]),
        "left": whoseleft(215, 1), "table": table(who=0, off=13, seed=3),
    }.items():
        im.save(f"{out}/{name}.png"); print(name, g)
