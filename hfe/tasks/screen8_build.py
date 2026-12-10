import sys, os; sys.path.insert(0, "../gen")
import gen6, build
# Round 8: round 7 showed GPT 36/36 on alternating colours up to 22 chips (Gemini failed 6 of 10 images in all 3 draws).
# Here: stacks of ONE colour (only the edge lines separate chips) and taller two-colour stacks (24-28).
# Renders with Blender (bpy) as in screen6_build.py. HFE8_SAVE=<dir> writes each PNG and its visibility numbers.
import base64, io, json
from PIL import Image
def _png(im, colors=256):
    buf = io.BytesIO(); im.convert("RGB").quantize(colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG).save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
build.png = _png
T = []
SAVE = os.environ.get("HFE8_SAVE")
ONLY = set(filter(None, os.environ.get("HFE8_ONLY", "").split(",")))
CHIP = "Poker chips are stacked on the table. How many chips are in the tallest stack?"
def add(i, counts, **kw):
    if ONLY and i not in ONLY: return
    im, gold = gen6.chips(counts, **kw)
    m = gen6.LAST_META
    assert m["ok"] and m["n_counted"] == int(gold), (i, m.get("min_px"), m.get("min_band_px"))
    if SAVE:
        os.makedirs(SAVE, exist_ok=True); im.save(f"{SAVE}/{i}.png"); json.dump(m, open(f"{SAVE}/{i}.json", "w"))
        print(i, gold, "min_px", m["min_px"], "band", m.get("min_band_px"), flush=True)
    T.append(dict(id=i, image=im, gold=gold, prompt=CHIP + " Answer briefly with a number."))

RW = ("red", "white")
add("m0", (5, 8, 6), colors=("red",), seed=21)                      # control: one colour, short
add("m1", (11, 15, 12, 9), colors=("red",), seed=22)
add("m2", (13, 10, 17, 14), colors=("white",), seed=23)
add("m3", (16, 12, 13, 19), colors=("blue",), seed=24, dist=4.0)
add("m4", (14, 18, 15, 11), colors=("black",), seed=25, dist=4.0)
add("m5", (12, 16, 13), colors=("yellow",), seed=26)
add("m6", (17, 21, 18, 14), colors=("red",), seed=27, dist=4.4)
add("h1", (19, 24, 20, 16), colors=RW, seed=28, dist=5.0)
add("h2", (21, 17, 26, 22), colors=("blue", "white"), seed=29, dist=5.4)
add("h3", (23, 28, 24, 19), colors=RW, seed=30, dist=5.8)
add("h4", (20, 25, 21, 17), seed=31, dist=5.2)                       # five colours
add("h5", (22, 18, 27, 23), colors=("black", "yellow"), seed=32, dist=5.6)

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1; slug = sys.argv[2] if len(sys.argv) > 2 else "hfe-screen-8a"
print(build.build(slug, f"Screening: counting the chips in the tallest of several poker-chip stacks in photo-like 3D scenes ({n} draws per image).", T, n, slug.replace("hfe-", "").replace("-", "") + ".py", max_tokens=6000))
for x in T: print(x["id"], x["gold"])
