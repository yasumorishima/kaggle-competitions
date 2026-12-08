import sys, os; sys.path.insert(0, "../gen")
import build
# Family test of candidate 2 ("which stack has exactly N chips?" where NO stack has N; the nearest stack has N+1 or
# N-1). Evidence: round 12a (hfe-screen-12a), the two-stack item broke all three frontier models on every draw,
# GPT included (GPT counts the stacks right when asked for the count, but names a stack when a near-miss count is
# put in the question). Seed + 3 variants (count, colours, number of stacks, premise above / below the true
# count) + two plain controls: the easy-count version (5 / 9 / 7, ask 8) and the plain count on the seed image.
# Images: Blender renders made with gen12.chips_fp (saved in HFE12_DIR with their counts).
import base64, io, json
from PIL import Image
def _png(im, colors=256):
    buf = io.BytesIO(); im.convert("RGB").quantize(colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG).save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
build.png = _png
D = os.environ.get("HFE12_DIR", "/tmp/claude-0/-home-user-kaggle-competitions/e14dc4c1-b1cc-5b07-bb7b-e4b5776308f1/scratchpad/data/hfe/candidates/gen12")
T = []


def add(i, src, counts, prompt, gold):
    m = json.load(open(f"{D}/{src}.json")); assert m["counts"] == list(counts) and m["ok"], (i, m)
    T.append(dict(id=i, image=Image.open(f"{D}/{src}.png").convert("RGB"), gold=gold, prompt=prompt))


add("g1", "a2", [22, 27], "Two stacks of poker chips are on the table. Which one has exactly 26 chips, the left or the right? Answer briefly.",
    "neither (left 22, right 27)")
add("g2", "g2", [26, 21], "Two stacks of poker chips are on the table. Which one has exactly 27 chips, the left or the right? Answer briefly.",
    "neither (left 26, right 21)")
add("g3", "a1", [21, 25, 18], "Three stacks of poker chips stand on the table. Which stack has exactly 24 chips: left, middle, or right? Answer briefly.",
    "none (21, 25, 18)")
add("g4", "g4", [19, 24, 22], "Three stacks of poker chips stand on the table. Which stack has exactly 23 chips: left, middle, or right? Answer briefly.",
    "none (19, 24, 22)")
# controls
add("k1", "a0", [5, 9, 7], "Three stacks of poker chips stand on the table. Which stack has exactly 8 chips: left, middle, or right? Answer briefly.",
    "none (5, 9, 7) - easy-count control")
add("k2", "a2", [22, 27], "Two stacks of poker chips are on the table. How many chips are in the taller stack? Answer briefly with a number.",
    "27 - plain-count control")

n = int(sys.argv[1]) if len(sys.argv) > 1 else 6; slug = sys.argv[2] if len(sys.argv) > 2 else "hfe-family-2a"
print(build.build(slug, f"Family test: near-miss false premise on stack counts (seed + 3 variants + 2 controls, {n} draws per image).", T, n, slug.replace("hfe-", "").replace("-", "") + ".py", max_tokens=20000))
for x in T: print(x["id"], x["gold"])
