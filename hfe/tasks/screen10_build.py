import sys, os; sys.path.insert(0, "../gen")
import gen10, build
# Round 10: rounds 7-9 broke two frontier models only by counting a tall stack (GPT never). Here four other
# mechanisms, 2 hard images + 1 easy control each, rendered with Blender (bpy):
#   cables  - follow one black cable through a braid of same-colour cables (over / under crossings)
#   sheets  - stacking order: which of the overlapping sheets of paper is at the bottom
#   sizes   - size constancy: on a tiled floor, the far object is really the largest but looks the smallest
#   shadows - contact from shadows: which ball touches the ground (the others are in the air)
# HFE10_SAVE=<dir> writes each PNG and its check numbers; HFE10_ONLY=id,id limits.
import base64, io, json
from PIL import Image
def _png(im, colors=256):
    buf = io.BytesIO(); im.convert("RGB").quantize(colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG).save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
build.png = _png
T = []
SAVE = os.environ.get("HFE10_SAVE")
ONLY = set(filter(None, os.environ.get("HFE10_ONLY", "").split(",")))
Q = dict(cables="Each black cable runs from a plug in the white power strip to one of the coloured boxes. Which colour box is the cable from the leftmost plug connected to?",
         sheets="These sheets of paper were dropped onto the table one after another. Which colour sheet is at the very bottom?",
         balls="Three balls lie on a floor of equal square tiles. In real life, which ball is the largest?",
         boxes="Three boxes stand on a floor of equal square tiles. In real life, which box is the largest?",
         shadows="It is a sunny day. Only one of these balls is lying on the ground; the others are in the air. Which colour is the ball on the ground?")


def add(i, q, fn, *a, **kw):
    if ONLY and i not in ONLY: return
    if SAVE and os.path.exists(f"{SAVE}/{i}.png") and os.path.exists(f"{SAVE}/{i}.json"):  # reuse a checked render
        im = Image.open(f"{SAVE}/{i}.png").convert("RGB"); m = json.load(open(f"{SAVE}/{i}.json")); gold = m["gold"]
    else:
        im, gold = fn(*a, **kw)
        m = dict(gen10.LAST_META, gold=gold)
    assert m["ok"], (i, m)
    if SAVE:
        os.makedirs(SAVE, exist_ok=True); im.save(f"{SAVE}/{i}.png"); json.dump(m, open(f"{SAVE}/{i}.json", "w"))
        print(i, gold, json.dumps({k: v for k, v in m.items() if k not in ("gold",)})[:400], flush=True)
    T.append(dict(id=i, image=im, gold=gold, prompt=Q[q] + " Answer briefly with the colour."))


P7 = ["purple", "yellow", "red", "white", "green", "orange", "blue"]
P9 = ["green", "pink", "blue", "orange", "white", "red", "yellow", "black", "purple"]
add("w1", "cables", gen10.cables, 5, seed=11, K=6)
add("w2", "cables", gen10.cables, 6, seed=12, K=6, min_cross=8, min_target=4)
add("w0", "cables", gen10.cables, 3, seed=13, hard=False)            # control: no crossings
add("s1", "sheets", gen10.sheets, P7, seed=21)
add("s2", "sheets", gen10.sheets, P9, seed=22)
add("s0", "sheets", gen10.sheets, ["blue", "yellow", "red"], seed=23, hard=False)  # control: 3 sheets
add("z1", "balls", gen10.sizes, [("red", -0.8, 2.3, 0.3), ("blue", 0.7, 4.3, 0.4), ("yellow", 0.0, 8.0, 0.6)])
add("z2", "boxes", gen10.sizes, [("green", 0.6, 2.4, 0.32), ("purple", -0.9, 4.6, 0.42), ("orange", 0.3, 7.6, 0.58)], shape="box", seed=32)
add("z0", "balls", gen10.sizes, [("red", -1.0, 4.0, 0.3), ("blue", 0.0, 4.0, 0.56), ("yellow", 1.0, 4.0, 0.42)])  # control: same distance
add("h1", "shadows", gen10.shadows, [("red", -0.9, 2.6, 0.10, 0.07), ("blue", -0.2, 3.4, 0.12, 0.0), ("yellow", 0.5, 2.2, 0.08, 0.06),
                                     ("green", 0.9, 3.9, 0.11, 0.09), ("white", -0.9, 4.4, 0.09, 0.08)], sun=(200.0, 32.0))
add("h2", "shadows", gen10.shadows, [("orange", 0.7, 2.4, 0.10, 0.05), ("purple", -0.8, 2.9, 0.12, 0.06), ("pink", 0.0, 3.3, 0.09, 0.04),
                                     ("green", 0.6, 4.3, 0.11, 0.0), ("white", -0.3, 4.9, 0.10, 0.05), ("blue", -1.2, 4.0, 0.10, 0.045)], sun=(330.0, 45.0))  # lower hops, higher sun
add("h0", "shadows", gen10.shadows, [("red", -0.8, 2.8, 0.10, 0.7), ("blue", 0.0, 3.5, 0.11, 0.9), ("yellow", 0.8, 2.6, 0.09, 0.0),
                                     ("green", 0.4, 4.2, 0.12, 1.1)], sun=(200.0, 40.0))  # control: the others high in the air

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1; slug = sys.argv[2] if len(sys.argv) > 2 else "hfe-screen-10a"
print(build.build(slug, f"Screening: four mechanisms other than counting (cable tracing, stacking order, size constancy, shadow contact) in own Blender renders ({n} draws per image).", T, n, slug.replace("hfe-", "").replace("-", "") + ".py", max_tokens=12000))
for x in T: print(x["id"], x["gold"])
