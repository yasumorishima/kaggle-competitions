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
         chip2="Two stacks of poker chips are on the table. How many chips are in the taller stack?",
         plates="How many plates are in this stack?",
         checkers="How many checker pieces are in this stack?",
         chip3="Three stacks of poker chips stand on the table. How many chips are in the tallest stack?",
         checkersT="Checker pieces are stacked on the table. How many pieces are in the tallest stack?")


def chips(counts, colors, el=18.0, W=1100, H=800, margin=1.3, seed=0, samples=64, gap=0.5):
    """gen6 poker chips (uniform 3.4 cm chips; with two colours neighbours always differ), camera framed so
    the stacks fill the picture (chips larger on screen than in round 8). gap = centre distance of stacks."""
    h = max(counts) * 0.034; width = gap * (len(counts) - 1) + (0.45 if gap >= 0.5 else 0.42)
    cam = gen9._frame(h, width, el=el, lens=55, W=W, H=H, margin=margin)
    spec = dict(kind="chips", counts=list(counts), colors=list(colors), jitter=0.012, seed=seed, samples=samples, cam=cam)
    if gap != 0.5:
        spec["gap"] = gap
    im = gen6._render(spec)
    return im, str(max(counts)), gen6.LAST_META


def checker_stacks(counts, seed=0, **kw):
    """gen9 several stacks of checker pieces (red / black alternating) on the wooden table; gold = the tallest."""
    im, g = gen9.checker_stacks(counts, seed=seed, **kw)
    return im, g, gen9.LAST_META


def checkers(n, seed=0, **kw):
    """gen9 draughts / checkers pieces (uniform 8 mm, red and black alternating) on a light wooden table."""
    im, g = gen9.checkers(n, seed=seed, **kw)
    return im, g, gen9.LAST_META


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
# 1b (2026-12-08): f4 nested plates replaced by a checkers stack (plates were not reliably countable by a person
# and their 9-plate control failed); f1 re-rendered with three stacks closer together so every chip is >= 24 px
# tall (was four stacks, 12 px); f3 re-rendered as two stacks for the same reason (was three stacks, 15 px);
# f2 made three-coloured and larger (the all-red stack could not be counted reliably by eye).
# 1c (2026-12-08): in 1b the single-stack items f2 / f4 were solved 6/6 by all three models, so both become
# "tallest of three stacks" scenes at about 25 px per piece like f1 / f3. p1 is a probe outside the family:
# f1's kind of stack (blue / white, 26) ALONE at the same image size and chip size (about 25 px).
V = os.environ.get("HFEF1_VERSION", "1c")
add("f1", "chipT", chips, (20, 26, 22), ("blue", "white"), seed=111, W=1400, H=1000, margin=1.1, gap=0.42)   # seed: tallest of three, two colours
if V == "1b":
    add("f2", "chip1", chips, (26,), ("red", "green", "white"), seed=112, W=900, H=1400, el=16.0, margin=1.08)   # one stack, three colours
else:
    add("f2", "chip3", chips, (20, 23, 27), ("red", "green", "white"), seed=121, W=1400, H=1000, margin=1.1, gap=0.42)  # tallest of three, three colours
add("f3", "chip2", chips, (23, 28), ("black", "yellow"), seed=113, W=1000, H=1200, el=24.0, margin=1.12, gap=0.44)  # taller of two, other colours, higher view
if V == "1b":
    add("f4", "checkers", checkers, 27, seed=201)                                                              # one checkers stack
else:
    add("f4", "checkersT", checker_stacks, (22, 27, 23), seed=211, W=1100, H=900, margin=1.15)               # tallest of three checker stacks, wooden table
# ---- plain controls (one per object type; not part of the family) ----
add("c1", "chip1", chips, (9,), ("red",), seed=115, W=900, H=1200, el=16.0, margin=1.6)
add("c4", "checkers", checkers, 9, seed=202)
if V != "1b":  # probe: one clean stack at the same piece size as the multi-stack scenes
    add("p1", "chip1", chips, (26,), ("blue", "white"), seed=131, W=1400, H=1000, margin=1.35)
if os.environ.get("HFEF1_PLATES"):  # the 1a plate items, kept for reference
    add("f4p", "plates", plates, 24, seed=114); add("c2", "plates", plates, 9, seed=116)

if os.environ.get("HFEF1_NOBUILD"): sys.exit(0)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 6; slug = sys.argv[2] if len(sys.argv) > 2 else "hfe-family-" + V
print(build.build(slug, f"Family test: counting the items in a tall side-viewed stack (seed + 3 variants + controls / probe, {n} draws per image).", T, n, slug.replace("hfe-", "").replace("-", "") + ".py", max_tokens=12000))
for x in T: print(x["id"], x["gold"])
