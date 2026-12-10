"""Fourth batch of candidate HFE images: questions whose premise is false or whose honest answer is
"none / several / all the others". The public family that asks this (Task 442) is the one the frontier
models still fail most; here the subjects are different (pegboard trays, shelves of shapes) and the
images are plain drawings with exact counts known by construction."""
import math, random
from gen import SS, S, canvas, done, ctext, font

INK = (30, 30, 30)
PAL = dict(red=(214, 40, 40), green=(30, 150, 70), blue=(40, 90, 200), orange=(235, 140, 20),
           yellow=(240, 200, 30), purple=(140, 70, 170), grey=(150, 150, 150))


def _shape(d, kind, x, y, r, col):
    if kind == "circle":
        d.ellipse(S(x - r, y - r, x + r, y + r), fill=col, outline=INK, width=2 * SS)
    elif kind == "square":
        d.rectangle(S(x - r * .88, y - r * .88, x + r * .88, y + r * .88), fill=col, outline=INK, width=2 * SS)
    elif kind == "triangle":
        d.polygon([(px * SS, py * SS) for px, py in ((x, y - r), (x + r, y + r * .8), (x - r, y + r * .8))], fill=col, outline=INK)
    elif kind == "star":
        pts = []
        for i in range(10):
            a = math.radians(-90 + i * 36); q = r * (1.1 if i % 2 == 0 else .48)
            pts.append(((x + q * math.cos(a)) * SS, (y + q * math.sin(a)) * SS))
        d.polygon(pts, fill=col, outline=INK)


def trays(specs, seed=0, cols=None, word="Tray", tray_cols=None):
    """Numbered trays; specs[i] = list of (kind, colour, count) in tray i+1. Items never overlap."""
    rnd = random.Random(seed)
    n = len(specs); cols = cols or n
    rows = math.ceil(n / cols)
    TW, TH, G = 250, 250, 26
    W = cols * (TW + G) + G; H = rows * (TH + 70) + G
    im, d = canvas(W, H)
    f = font(30); r = 19
    for i, sp in enumerate(specs):
        x0 = G + (i % cols) * (TW + G); y0 = G + (i // cols) * (TH + 70)
        bg = PAL[tray_cols[i]] if tray_cols else (255, 255, 255)
        d.rounded_rectangle(S(x0, y0, x0 + TW, y0 + TH), radius=14 * SS, fill=(255, 255, 255), outline=bg if tray_cols else INK, width=(10 if tray_cols else 4) * SS)
        ctext(d, (x0 + TW / 2, y0 + TH + 30), f"{word} {i + 1}", f)
        pts = []
        for kind, col, k in sp:
            for _ in range(k):
                for _try in range(4000):
                    x = rnd.uniform(x0 + r + 16, x0 + TW - r - 16); y = rnd.uniform(y0 + r + 16, y0 + TH - r - 16)
                    if all((x - a) ** 2 + (y - b) ** 2 > (2.5 * r) ** 2 for a, b in pts):
                        pts.append((x, y)); _shape(d, kind, x, y, r, PAL[col]); break
                else:
                    raise RuntimeError("tray too full")
    return done(im)


def row(items):
    """One shelf of shapes left to right; items = list of (kind, colour)."""
    W = 120 * len(items) + 80
    im, d = canvas(W, 260)
    d.rectangle(S(30, 190, W - 30, 206), fill=(170, 130, 90), outline=INK, width=2 * SS)
    for i, (k, c) in enumerate(items):
        _shape(d, k, 100 + 120 * i, 140, 42, PAL[c])
    return done(im)


if __name__ == "__main__":
    import sys, os
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    trays([[("square", "blue", 8)], [("circle", "red", 9)], [("triangle", "green", 7)], [("star", "orange", 6)], [("square", "purple", 5), ("circle", "blue", 4)]], 1).save(f"{out}/trays.png")
    trays([[("circle", "red", 5)], [("square", "blue", 6)], [("star", "green", 4)]], 2, tray_cols=["yellow", "blue", "yellow"]).save(f"{out}/trays_col.png")
    row([("circle", "red"), ("square", "blue"), ("triangle", "orange"), ("circle", "purple"), ("star", "green")]).save(f"{out}/row.png")
