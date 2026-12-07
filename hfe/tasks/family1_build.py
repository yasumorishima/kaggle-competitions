import sys, os; sys.path.insert(0, "../gen")
import gen6, gen9, build
# Family test of candidate 1 ("count the items in a tall side-viewed stack"), as it would be submitted:
# seed + 3 variants that change the surface (object, count, colours, viewpoint, one vs several stacks) but keep the
# one skill, plus one plain control per object type. 6 draws per image at temperature 1.0, as the organizer
# scores a family (6 draws, family pass^4). Fresh renders with the gen6 / gen9 Blender code.
# Evidence: rounds 8a / 9a (two-colour chip stacks 24-28 and nested plates 24 broke Gemini and Sonnet 3/3).
# HFEF1_SAVE=<dir> writes each PNG and its visibility numbers (a saved render is reused); HFEF1_ONLY=id,id limits;
# HFEF1_NOBUILD=1 renders only.
import base64, io, json, random
from PIL import Image
def _png(im, colors=256):
    buf = io.BytesIO(); im.convert("RGB").quantize(colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG).save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
build.png = _png
T = []
SAVE = os.environ.get("HFEF1_SAVE")
ONLY = set(filter(None, os.environ.get("HFEF1_ONLY", "").split(",")))
Q = dict(chip1="How many poker chips are in this stack?",
         chipT="Poker chips are stacked on the table. How many chips are in the tallest stack?",
         plates="How many plates are in this stack?")


def chips(counts, colors, el=18.0, W=1100, H=800, margin=1.3, seed=0, samples=64):
    """gen6 poker chips (uniform 3.4 cm chips; with two colours neighbours always differ), camera framed so
    the stacks fill the picture (chips larger on screen than in round 8)."""
    h = max(counts) * 0.034; width = 0.5 * (len(counts) - 1) + 0.45
    cam = gen9._frame(h, width, el=el, lens=55, W=W, H=H, margin=margin)
    im = gen6._render(dict(kind="chips", counts=list(counts), colors=list(colors), jitter=0.012, seed=seed, samples=samples, cam=cam))
    return im, str(max(counts)), gen6.LAST_META


def plates(n, seed=0, col=None):
    """gen9 nested plates (flat and deep mixed); col=<palette index> makes them all one colour."""
    if col is None:
        im, g = gen9.plates(n, seed=seed)
        return im, g, gen9.LAST_META
    rnd = random.Random(seed)
    it = gen9._items(rnd, n, lambda i: 0.013 if rnd.random() < 0.55 else 0.026, gen9.PLATE, 0.005, 0.0)
    for x in it:
        x["h"] = 0.028 if x["t"] < 0.02 else 0.055; x["col"] = col
    h = sum(x["t"] for x in it) + 0.04
    im = gen9._render(dict(kind="plates", items=it, seed=seed, samples=64, cam=gen9._frame(h, 0.42, el=8.0, margin=1.25)))
    return im, str(n), gen9.LAST_META


def add(i, q, fn, *a, **kw):
    if ONLY and i not in ONLY: return
    if SAVE and os.path.exists(f"{SAVE}/{i}.png") and os.path.exists(f"{SAVE}/{i}.json"):  # reuse a checked render
        im = Image.open(f"{SAVE}/{i}.png").convert("RGB"); m = json.load(open(f"{SAVE}/{i}.json")); gold = m["gold"]
    else:
        im, gold, meta = fn(*a, **kw)
        m = dict(meta, gold=gold)
    assert m["ok"] and m["n_counted"] == int(gold), (i, m.get("min_px"), m.get("min_band_px"))
    if SAVE:
        os.makedirs(SAVE, exist_ok=True); im.save(f"{SAVE}/{i}.png"); json.dump(m, open(f"{SAVE}/{i}.json", "w"))
        print(i, gold, "min_px", m["min_px"], "band", m.get("min_band_px"), flush=True)
    T.append(dict(id=i, image=im, gold=gold, prompt=Q[q] + " Answer briefly with a number."))


# ---- the family (4 items) ----
add("f1", "chipT", chips, (19, 26, 21, 16), ("blue", "white"), seed=111)                     # seed: tallest of four, two colours
add("f2", "chip1", chips, (26,), ("red",), seed=112, W=900, H=1200, el=16.0, margin=1.25)     # one stack, one colour
add("f3", "chipT", chips, (21, 28, 23), ("black", "yellow"), seed=113, el=22.0)               # tallest of three, other colours, higher view
add("f4", "plates", plates, 24, seed=114)                                                     # nested plates, mixed colours and depths
# ---- plain controls (one per object type) ----
add("c1", "chip1", chips, (9,), ("red",), seed=115, W=900, H=1200, el=16.0, margin=1.6)
add("c2", "plates", plates, 9, seed=116)

if os.environ.get("HFEF1_NOBUILD"): sys.exit(0)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 6; slug = sys.argv[2] if len(sys.argv) > 2 else "hfe-family-1a"
print(build.build(slug, f"Family test: counting the items in a tall side-viewed stack (seed + 3 variants + 2 controls, {n} draws per image).", T, n, slug.replace("hfe-", "").replace("-", "") + ".py", max_tokens=12000))
for x in T: print(x["id"], x["gold"])
