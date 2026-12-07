import sys, os; sys.path.insert(0, "../gen")
import gen9, build
# Round 9: round 8 left candidate 1 (tall uniform chip stacks; GPT right on all 72 draws, probably height / chip
# thickness). Here ONE tall stack per image of everyday things of VARYING thickness: books, plates (flat and deep
# mixed), folded towels, coins (two thicknesses), poker chips (thin and thick interleaved), each with a short control.
# Renders with Blender (bpy). HFE9_SAVE=<dir> writes each PNG and its visibility numbers; HFE9_ONLY=id,id limits.
import base64, io, json
from PIL import Image
def _png(im, colors=256):
    buf = io.BytesIO(); im.convert("RGB").quantize(colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG).save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
build.png = _png
T = []
SAVE = os.environ.get("HFE9_SAVE")
ONLY = set(filter(None, os.environ.get("HFE9_ONLY", "").split(",")))
Q = dict(books="How many books are in this pile?", plates="How many plates are in this stack?",
         towels="How many towels are in this stack?", coins="How many coins are in this stack?",
         chips="How many poker chips are in this stack?", chipsT="Poker chips are stacked on the table. How many chips are in the tallest stack?")


def add(i, q, fn, *a, **kw):
    if ONLY and i not in ONLY: return
    if SAVE and os.path.exists(f"{SAVE}/{i}.png") and os.path.exists(f"{SAVE}/{i}.json"):  # reuse a checked render
        im = Image.open(f"{SAVE}/{i}.png").convert("RGB"); m = json.load(open(f"{SAVE}/{i}.json")); gold = m["gold"]
    else:
        im, gold = fn(*a, **kw)
        m = dict(gen9.LAST_META, gold=gold)
    assert m["ok"] and m["n_counted"] == int(gold), (i, m.get("min_px"), m.get("min_band_px"))
    if SAVE:
        os.makedirs(SAVE, exist_ok=True); im.save(f"{SAVE}/{i}.png"); json.dump(m, open(f"{SAVE}/{i}.json", "w"))
        print(i, gold, "min_px", m["min_px"], "band", m.get("min_band_px"), flush=True)
    T.append(dict(id=i, image=im, gold=gold, prompt=Q[q] + " Answer briefly with a number."))


add("b1", "books", gen9.books, 23, seed=91)
add("b2", "books", gen9.books, 28, seed=92)
add("b0", "books", gen9.books, 9, seed=93)          # control: short pile
add("p1", "plates", gen9.plates, 24, seed=94)
add("p0", "plates", gen9.plates, 8, seed=95)        # control
add("t1", "towels", gen9.towels, 21, seed=96)
add("t0", "towels", gen9.towels, 9, seed=97)        # control
add("c1", "coins", gen9.coins, 26, seed=98)
add("c0", "coins", gen9.coins, 10, seed=99)         # control
add("k1", "chips", gen9.chips, (27,), seed=100)     # one stack, thin and thick chips
add("k2", "chipsT", gen9.chips, (18, 25, 21, 15), seed=101, W=1100, H=800)  # candidate-1 wording, mixed thickness
add("k0", "chips", gen9.chips, (9,), seed=102)      # control

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1; slug = sys.argv[2] if len(sys.argv) > 2 else "hfe-screen-9a"
# max_tokens: round 8 Gemini hit the 6000 cap (thinking) on 14 of 36 draws and returned empty text
print(build.build(slug, f"Screening: counting the items in a tall side-viewed stack of everyday things of varying thickness ({n} draws per image).", T, n, slug.replace("hfe-", "").replace("-", "") + ".py", max_tokens=12000))
for x in T: print(x["id"], x["gold"])
