import sys, os; sys.path.insert(0, "../gen")
import gen6, build
# Renders with Blender (bpy) in a separate Python 3.13 interpreter; set HFE_BPY to it (see gen6.py).
# HFE6_SAVE=<dir> also writes each item's PNG (and the visibility numbers) there for looking at.
import base64, io, json
from PIL import Image
def _png(im, colors=256):  # photo-like renders: octree palette with dithering keeps colours (build.png's 128-colour median cut turns purple grey)
    buf = io.BytesIO(); im.convert("RGB").quantize(colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG).save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
build.png = _png
T = []
SAVE = os.environ.get("HFE6_SAVE")
ONLY = set(filter(None, os.environ.get("HFE6_ONLY", "").split(",")))  # HFE6_ONLY=k1,p1: build only these items
def add(i, r, prompt):
    if ONLY and i not in ONLY: return
    im, gold = r()
    m = gen6.LAST_META
    # the gold comes from the scene; every counted object must also be clearly visible from the camera
    assert m["ok"] and m["n_counted"] == int(gold), (i, m.get("min_frac"), m.get("min_px"))
    if SAVE:
        os.makedirs(SAVE, exist_ok=True); im.save(f"{SAVE}/{i}.png")
        json.dump(m, open(f"{SAVE}/{i}.json", "w"))
        print(i, gold, "min_frac", m["min_frac"], "min_px", m["min_px"], "band", m.get("min_band_px"), flush=True)
    T.append(dict(id=i, image=im, gold=gold, prompt=prompt + " Answer briefly with a number."))

COIN = "How many coins are on the table?"
CHIP = "Poker chips are stacked on the table. How many chips are in the tallest stack?"
PEN = "How many pencils are there?"
BOT = "How many bottles are on the shelf?"

# coins: clustered with partial overlaps (every coin shows at least 40% of itself; see the json) / control spread out
add("k1", lambda: gen6.coins(13, seed=1), COIN)
add("k2", lambda: gen6.coins(15, metals=("silver",), seed=5), COIN)
add("k0", lambda: gen6.coins(13, overlap=False, spread=0.6, seed=1), COIN)
# poker chip stacks seen from a low angle; the tallest stack is at least 3 chips taller than any other
add("p1", lambda: gen6.chips((8, 14, 10, 11), seed=1), CHIP)
add("p2", lambda: gen6.chips((12, 9, 16, 13), colors=("red", "white"), seed=2), CHIP)
add("p0", lambda: gen6.chips((3, 6, 4), seed=1), CHIP)
# pencils dropped in a heap (both ends of every pencil visible) / control side by side
add("n1", lambda: gen6.pencils(11, seed=1), PEN)
add("n2", lambda: gen6.pencils(13, seed=5, dist=3.8), PEN)
add("n0", lambda: gen6.pencils(11, heap=False, seed=1), PEN)
# bottles in two rows, the back row on a step and partly hidden / control one row
add("s1", lambda: gen6.shelf(7, 6, behind=3, seed=2), BOT)
add("s2", lambda: gen6.shelf(8, 8, colors=("brown", "amber"), behind=4, seed=4, dist=4.2), BOT)
add("s0", lambda: gen6.shelf(7, 6, two_rows=False, dist=5.0, seed=2), BOT)

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1; slug = sys.argv[2] if len(sys.argv) > 2 else "hfe-screen-6a"
print(build.build(slug, f"Screening of counting partly overlapping or partly hidden objects in photo-like 3D scenes ({n} draws per image).", T, n, slug.replace("hfe-", "").replace("-", "") + ".py", max_tokens=6000))
for x in T: print(x["id"], x["gold"])
