import sys, os; sys.path.insert(0, "../gen")
import gen6, build
# Round 7: only the family that failed in round 6 (hfe-screen-6a p2: 2 of 3 frontier models miscounted a 16-chip stack):
# stacks of poker chips seen from a low angle, tallest stack 15-22 chips, in several colour sets. Controls: short stacks.
# Renders with Blender (bpy) as in screen6_build.py. HFE7_SAVE=<dir> writes each PNG and its visibility numbers.
import base64, io, json
from PIL import Image
def _png(im, colors=256):
    buf = io.BytesIO(); im.convert("RGB").quantize(colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG).save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
build.png = _png
T = []
SAVE = os.environ.get("HFE7_SAVE")
ONLY = set(filter(None, os.environ.get("HFE7_ONLY", "").split(",")))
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
add("c0", (4, 7, 5), seed=3)                                    # control: short stacks
add("c1", (9, 6, 12, 8), colors=RW, seed=4)                     # control: two colours, 12
add("t1", (12, 9, 16, 13), colors=RW, seed=2)                   # the round-6 failure, unchanged
add("t2", (11, 17, 13, 9), colors=RW, seed=7)
add("t3", (15, 12, 10, 13), colors=("blue", "white"), seed=8)
add("t4", (13, 18, 14, 10), seed=9)                             # five colours
add("t5", (10, 14, 19, 15), colors=("black", "yellow"), seed=10, dist=4.0)
add("t6", (16, 12, 20, 14), colors=RW, seed=11, dist=4.2)
add("t7", (17, 21, 13, 16), seed=12, dist=4.4)
add("t8", (18, 14, 22, 17), colors=("green", "white"), seed=13, dist=4.6)
add("t9", (15, 11, 12), colors=("red", "white", "blue"), seed=14)
add("t10", (13, 17, 14, 12, 10), colors=RW, seed=15, dist=4.0)

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1; slug = sys.argv[2] if len(sys.argv) > 2 else "hfe-screen-7a"
print(build.build(slug, f"Screening: counting the chips in the tallest of several poker-chip stacks in photo-like 3D scenes ({n} draws per image).", T, n, slug.replace("hfe-", "").replace("-", "") + ".py", max_tokens=6000))
for x in T: print(x["id"], x["gold"])
