"""Candidate HFE task images, drawn as plain shapes (no AI-generated images).
Every image has an exact answer known by construction. Used both on the cloud container
(to look at the images) and inside the Kaggle test kernel (to ask the models)."""
import math, random
from PIL import Image, ImageDraw, ImageFont

SS = 2  # supersampling


def font(size):
    import matplotlib, os
    p = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans-Bold.ttf")
    return ImageFont.truetype(p, size * SS)


def canvas(w, h, bg=(250, 248, 242)):
    im = Image.new("RGB", (w * SS, h * SS), bg)
    return im, ImageDraw.Draw(im)


def done(im):
    return im.resize((im.width // SS, im.height // SS), Image.LANCZOS)


def S(*v):
    return [x * SS for x in v] if len(v) > 1 else v[0] * SS


def ctext(d, xy, s, f, fill=(20, 20, 20)):
    d.text((xy[0] * SS, xy[1] * SS), s, font=f, fill=fill, anchor="mm")


# ---------- A. swapped numbers on familiar objects ----------
def clock(swap=(4, 8), hands=(10, 10)):
    im, d = canvas(700, 700)
    c, r = 350, 300
    d.ellipse(S(c - r, c - r, c + r, c + r), fill=(255, 255, 255), outline=(30, 30, 30), width=8 * SS)
    f = font(46)
    lab = {i: i for i in range(1, 13)}
    lab[swap[0]], lab[swap[1]] = swap[1], swap[0]
    for i in range(1, 13):
        a = math.radians(i * 30 - 90)
        ctext(d, (c + 245 * math.cos(a), c + 245 * math.sin(a)), str(lab[i]), f)
        d.line(S(c + 280 * math.cos(a), c + 280 * math.sin(a), c + 296 * math.cos(a), c + 296 * math.sin(a)), fill=(30, 30, 30), width=5 * SS)
    hh, mm = hands
    for ang, ln, w in ((hh % 12 * 30 + mm * 0.5, 150, 12), (mm * 6, 215, 7)):
        a = math.radians(ang - 90)
        d.line(S(c, c, c + ln * math.cos(a), c + ln * math.sin(a)), fill=(30, 30, 30), width=w * SS)
    d.ellipse(S(c - 12, c - 12, c + 12, c + 12), fill=(30, 30, 30))
    return done(im), f"{min(swap)} and {max(swap)}"


def keypad(swap=(5, 8)):
    im, d = canvas(520, 700, (40, 44, 52))
    keys = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "*", "0", "#"]
    i, j = keys.index(str(swap[0])), keys.index(str(swap[1]))
    keys[i], keys[j] = keys[j], keys[i]
    f = font(60)
    for n, k in enumerate(keys):
        x, y = 100 + (n % 3) * 160, 110 + (n // 3) * 160
        d.rounded_rectangle(S(x - 62, y - 62, x + 62, y + 62), radius=22 * SS, fill=(235, 235, 238))
        ctext(d, (x, y), k, f)
    return done(im), f"{min(swap)} and {max(swap)}"


def calendar(swap=(17, 24), start=2, days=30, title="JUNE"):
    im, d = canvas(840, 660, (255, 255, 255))
    f, fs = font(34), font(26)
    d.rectangle(S(0, 0, 840, 90), fill=(190, 40, 50))
    ctext(d, (420, 46), title, font(44), (255, 255, 255))
    for k, w in enumerate(["SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"]):
        ctext(d, (60 + k * 120, 125), w, fs, (90, 90, 90))
    lab = {i: i for i in range(1, days + 1)}
    lab[swap[0]], lab[swap[1]] = swap[1], swap[0]
    for i in range(1, days + 1):
        p = start + i - 1
        x, y = 60 + (p % 7) * 120, 200 + (p // 7) * 90
        d.rectangle(S(x - 60, y - 45, x + 60, y + 45), outline=(200, 200, 200), width=2 * SS)
        ctext(d, (x, y), str(lab[i]), f)
    return done(im), f"{min(swap)} and {max(swap)}"


def tape(swap=(6, 9), n=14):
    im, d = canvas(1200, 260)
    d.rectangle(S(30, 70, 1170, 190), fill=(250, 214, 60), outline=(40, 40, 40), width=4 * SS)
    f = font(34)
    lab = {i: i for i in range(1, n + 1)}
    lab[swap[0]], lab[swap[1]] = swap[1], swap[0]
    for i in range(0, n * 2 + 1):
        x = 70 + i * 38
        d.line(S(x, 70, x, 110 if i % 2 == 0 else 92), fill=(30, 30, 30), width=4 * SS)
        if i % 2 == 0 and i > 0:
            ctext(d, (x, 148), str(lab[i // 2]), f)
    return done(im), f"{min(swap)} and {max(swap)}"


# ---------- B. ruler: object does not start at zero ----------
def ruler(a=3, b=11.5, obj=(200, 90, 40), n=15):
    im, d = canvas(1200, 330)
    x0, st = 70, 70
    d.rectangle(S(40, 170, 1160, 290), fill=(236, 222, 190), outline=(60, 50, 30), width=4 * SS)
    f = font(30)
    for i in range(0, n * 10 + 1):
        x = x0 + i * st / 10
        ln = 44 if i % 10 == 0 else (30 if i % 5 == 0 else 18)
        d.line(S(x, 170, x, 170 + ln), fill=(30, 30, 30), width=(3 if i % 10 == 0 else 2) * SS)
        if i % 10 == 0:
            ctext(d, (x, 244), str(i // 10), f)
    ctext(d, (1110, 272), "cm", font(22))
    xa, xb = x0 + a * st, x0 + b * st
    d.rectangle(S(xa, 96, xb - 46, 140), fill=obj, outline=(30, 30, 30), width=3 * SS)
    d.polygon(S(xb - 46, 96, xb, 118, xb - 46, 140), fill=(230, 200, 150), outline=(30, 30, 30))
    d.polygon(S(xb - 14, 111, xb, 118, xb - 14, 125), fill=(30, 30, 30))
    d.rectangle(S(xa, 96, xa + 26, 140), fill=(235, 130, 150), outline=(30, 30, 30), width=3 * SS)
    v = b - a
    return done(im), (f"{v:g} cm")


# ---------- C. tangled cords ----------
def cords(perm=(2, 0, 3, 1), seed=0, names=("lamp", "fan", "radio", "kettle")):
    rnd = random.Random(seed)
    im, d = canvas(1000, 760)
    f = font(30)
    n = len(perm)
    xs = [140 + i * 240 for i in range(n)]
    for i in range(n):
        d.rounded_rectangle(S(xs[i] - 85, 30, xs[i] + 85, 100), radius=14 * SS, fill=(225, 232, 245), outline=(30, 30, 30), width=3 * SS)
        ctext(d, (xs[i], 65), names[i], f)
        d.rounded_rectangle(S(xs[i] - 55, 660, xs[i] + 55, 730), radius=10 * SS, fill=(255, 255, 255), outline=(30, 30, 30), width=3 * SS)
        ctext(d, (xs[i], 695), str(i + 1), f)
    for i in rnd.sample(range(n), n):
        p0, p3 = (xs[i], 100), (xs[perm[i]], 660)
        p1 = (rnd.uniform(60, 940), rnd.uniform(250, 420))
        p2 = (rnd.uniform(60, 940), rnd.uniform(380, 560))
        pts = []
        for k in range(201):
            t = k / 200
            x = (1 - t) ** 3 * p0[0] + 3 * (1 - t) ** 2 * t * p1[0] + 3 * (1 - t) * t * t * p2[0] + t ** 3 * p3[0]
            y = (1 - t) ** 3 * p0[1] + 3 * (1 - t) ** 2 * t * p1[1] + 3 * (1 - t) * t * t * p2[1] + t ** 3 * p3[1]
            pts.append((x * SS, y * SS))
        d.line(pts, fill=(35, 35, 35), width=6 * SS, joint="curve")
    return done(im), {names[i]: perm[i] + 1 for i in range(n)}


# ---------- D. pile of paper sheets ----------
COL = {"red": (214, 60, 60), "blue": (60, 110, 210), "green": (70, 165, 90), "yellow": (240, 205, 60),
       "purple": (150, 90, 190), "orange": (240, 140, 50), "pink": (240, 150, 190), "brown": (140, 95, 60)}


def pile(order=("green", "red", "yellow", "blue", "purple"), seed=0):
    """order = bottom to top. Each sheet overlaps the one below it."""
    rnd = random.Random(seed)
    im, d = canvas(900, 700, (120, 90, 60))
    cx, cy = rnd.uniform(330, 570), rnd.uniform(280, 420)
    for name in order:
        ang = rnd.uniform(-35, 35)
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
        sh = Image.new("RGBA", (300 * SS, 210 * SS), COL[name] + (255,))
        ImageDraw.Draw(sh).rectangle([0, 0, 300 * SS - 1, 210 * SS - 1], outline=(30, 30, 30), width=4 * SS)
        sh = sh.rotate(ang, expand=True, resample=Image.BICUBIC)
        layer.paste(sh, (int(cx * SS - sh.width / 2), int(cy * SS - sh.height / 2)), sh)
        im.paste(layer, (0, 0), layer)
        a = rnd.uniform(0, 2 * math.pi)
        r = rnd.uniform(90, 140)
        cx = min(700, max(200, cx + r * math.cos(a)))
        cy = min(540, max(160, cy + r * math.sin(a)))
    return done(im), list(order)


# ---------- E. bookshelf: n-th book from one side ----------
def shelf(rows=3, per=13, seed=0):
    rnd = random.Random(seed)
    im, d = canvas(1000, 760, (245, 240, 230))
    names = list(COL)
    grid = []
    for r in range(rows):
        y0 = 40 + r * 235
        d.rectangle(S(40, y0 + 200, 960, y0 + 218), fill=(110, 75, 45))
        x = 70
        row = []
        prev = None
        for b in range(per):
            c = rnd.choice([n for n in names if n != prev])
            prev = c
            w, h = rnd.randint(44, 74), rnd.randint(140, 195)
            d.rectangle(S(x, y0 + 200 - h, x + w, y0 + 200), fill=COL[c], outline=(30, 30, 30), width=3 * SS)
            row.append(c)
            x += w + 2
        grid.append(row)
    return done(im), grid


# ---------- F. tally marks ----------
def tally(groups=(5, 5, 4, 5, 3, 5, 5, 2), seed=0):
    """A group of 5 = four strokes and a diagonal; smaller groups are plain strokes."""
    rnd = random.Random(seed)
    im, d = canvas(1000, 420, (252, 250, 240))
    x, y = 60, 60
    for g in groups:
        if x > 820:
            x, y = 60, y + 180
        n = 4 if g == 5 else g
        for k in range(n):
            xx = x + k * 26 + rnd.uniform(-3, 3)
            d.line(S(xx, y + rnd.uniform(-5, 5), xx + rnd.uniform(-5, 5), y + 110 + rnd.uniform(-5, 5)), fill=(25, 25, 60), width=6 * SS)
        if g == 5:
            d.line(S(x - 16, y + 95, x + 3 * 26 + 16, y + 15), fill=(25, 25, 60), width=6 * SS)
        x += 4 * 26 + 70
    return done(im), sum(groups)


# ---------- G. follow the arrows on a grid ----------
def arrows(n=6, steps=11, seed=0):
    """Every square has one arrow. Start on the marked square and follow the arrows.
    Returns the label (column letter + row number) of the square reached after the walk
    ends on the star square."""
    rnd = random.Random(seed)
    D = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}
    while True:
        g = [[rnd.choice("UDLR") for _ in range(n)] for _ in range(n)]
        x, y = rnd.randrange(n), rnd.randrange(n)
        sx, sy = x, y
        seen = [(x, y)]
        ok = True
        for _ in range(steps):
            dx, dy = D[g[y][x]]
            x, y = x + dx, y + dy
            if not (0 <= x < n and 0 <= y < n) or (x, y) in seen:
                ok = False
                break
            seen.append((x, y))
        if ok:
            break
    ex, ey = x, y
    cell = 96
    im, d = canvas(n * cell + 110, n * cell + 110, (255, 255, 255))
    f = font(30)
    for i in range(n):
        ctext(d, (80 + i * cell + cell / 2, 40), "ABCDEFGH"[i], f)
        ctext(d, (40, 80 + i * cell + cell / 2), str(i + 1), f)
    for yy in range(n):
        for xx in range(n):
            x0, y0 = 80 + xx * cell, 80 + yy * cell
            fill = (255, 236, 170) if (xx, yy) == (sx, sy) else ((255, 255, 255) if (xx, yy) != (ex, ey) else (255, 255, 255))
            d.rectangle(S(x0, y0, x0 + cell, y0 + cell), fill=fill, outline=(60, 60, 60), width=3 * SS)
            cx, cy = x0 + cell / 2, y0 + cell / 2
            if (xx, yy) == (ex, ey):
                pts = []
                for k in range(10):
                    r = 30 if k % 2 == 0 else 13
                    a = math.radians(k * 36 - 90)
                    pts += [(cx + r * math.cos(a)) * SS, (cy + r * math.sin(a)) * SS]
                d.polygon(pts, fill=(230, 60, 60))
                continue
            dx, dy = D[g[yy][xx]]
            x1, y1, x2, y2 = cx - dx * 26, cy - dy * 26, cx + dx * 26, cy + dy * 26
            d.line(S(x1, y1, x2, y2), fill=(30, 30, 30), width=7 * SS)
            px, py = -dy, dx
            d.polygon(S(x2 + dx * 8, y2 + dy * 8, x2 - dx * 14 + px * 14, y2 - dy * 14 + py * 14, x2 - dx * 14 - px * 14, y2 - dy * 14 - py * 14), fill=(30, 30, 30))
    return done(im), dict(start="ABCDEFGH"[sx] + str(sy + 1), end="ABCDEFGH"[ex] + str(ey + 1), steps=steps)


# ---------- H. dice: total of the pips ----------
PIPS = {1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)], 4: [(-1, -1), (1, -1), (-1, 1), (1, 1)],
        5: [(-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)], 6: [(-1, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (1, 1)]}


def dice(vals=(3, 5, 6, 2, 4, 6, 5, 3, 1), seed=0, colors=((255, 255, 255),)):
    rnd = random.Random(seed)
    im, d = canvas(1000, 700, (40, 110, 70))
    pos = []
    for v in vals:
        for _ in range(400):
            x, y = rnd.uniform(110, 890), rnd.uniform(110, 590)
            if all((x - a) ** 2 + (y - b) ** 2 > 185 ** 2 for a, b in pos):
                break
        pos.append((x, y))
        col = rnd.choice(colors)
        die = Image.new("RGBA", (130 * SS, 130 * SS), (0, 0, 0, 0))
        dd = ImageDraw.Draw(die)
        dd.rounded_rectangle([0, 0, 130 * SS - 1, 130 * SS - 1], radius=20 * SS, fill=col + (255,), outline=(20, 20, 20), width=4 * SS)
        for px, py in PIPS[v]:
            cx, cy = (65 + px * 36) * SS, (65 + py * 36) * SS
            dd.ellipse([cx - 12 * SS, cy - 12 * SS, cx + 12 * SS, cy + 12 * SS], fill=(20, 20, 20))
        die = die.rotate(rnd.uniform(0, 90), expand=True, resample=Image.BICUBIC)
        im.paste(die, (int(x * SS - die.width / 2), int(y * SS - die.height / 2)), die)
    return done(im), sum(vals)


# ---------- I. overlapping coins ----------
def coins(n=14, seed=0):
    rnd = random.Random(seed)
    im, d = canvas(900, 640, (60, 80, 120))
    pos = []
    for k in range(n):
        for _ in range(2000):
            x, y = rnd.uniform(90, 810), rnd.uniform(90, 550)
            dist = [math.hypot(x - a, y - b) for a, b in pos]
            # may overlap, but never hide more than about a third of another coin
            if all(q > 78 for q in dist) and (k < 3 or min(dist) < 150):
                break
        pos.append((x, y))
        r = 62
        d.ellipse(S(x - r, y - r, x + r, y + r), fill=(214, 170, 60), outline=(90, 60, 10), width=5 * SS)
        d.ellipse(S(x - r + 14, y - r + 14, x + r - 14, y + r - 14), outline=(150, 110, 30), width=3 * SS)
    return done(im), n
