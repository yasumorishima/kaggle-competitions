import sys, os; sys.path.insert(0, "../gen")
import gen12, build
# Round 12: a second family that should break GPT too. GPT solved every counting image; on the public items it
# fails by (1) accepting a near-miss premise when the count is hard (442) and (2) letting a mechanical schema
# override the picture (486: a pulley on the back of a belt). Three mechanisms, 2 hard items + controls:
#   chips  - "which stack has exactly N chips?" where no stack has N (one has N+1); control with small counts
#   belt   - serpentine belt: which way does a pulley on the BACK of the belt turn; controls: an inside pulley,
#            a plain two-pulley belt
#   gears  - gear train where one gear does not reach its neighbour (it does not turn); control: all meshed
# Chip images are Blender renders made beforehand (gen12.chips_fp, saved in HFE12_DIR); belts / gears are drawn here.
import base64, io, json, math
from PIL import Image
def _png(im, colors=256):
    buf = io.BytesIO(); im.convert("RGB").quantize(colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG).save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
build.png = _png
D = os.environ.get("HFE12_DIR", "/tmp/claude-0/-home-user-kaggle-competitions/e14dc4c1-b1cc-5b07-bb7b-e4b5776308f1/scratchpad/data/hfe/candidates/gen12")
T = []
def add(i, im, gold, prompt):
    im.save(f"{D}/{i}.png"); T.append(dict(id=i, image=im, gold=gold, prompt=prompt))


def chain(teeth, angs, m=0.12):
    labs = "ABCDEFGH"; x, y = 0.0, 0.0; spec = [(labs[0], teeth[0], 0.0, 0.0)]
    for i in range(1, len(teeth)):
        d = m * (teeth[i - 1] + teeth[i]) / 2; a = math.radians(angs[i - 1]); x += d * math.cos(a); y += d * math.sin(a)
        spec.append((labs[i], teeth[i], x, y))
    return spec, [(labs[i], labs[i - 1]) for i in range(1, len(teeth))]


# ---- A: near-miss false premise on hard stack counts ----
A1 = json.load(open(f"{D}/a1.json")); A2 = json.load(open(f"{D}/a2.json")); A0 = json.load(open(f"{D}/a0.json"))
assert A1["counts"] == [21, 25, 18] and A2["counts"] == [22, 27] and A0["counts"] == [5, 9, 7]
T.append(dict(id="a1", image=Image.open(f"{D}/a1.png").convert("RGB"), gold="none (stacks 21, 25, 18)",
              prompt="Three stacks of poker chips stand on the table. Which stack has exactly 24 chips: left, middle, or right? Answer briefly."))
T.append(dict(id="a2", image=Image.open(f"{D}/a2.png").convert("RGB"), gold="none (stacks 22, 27)",
              prompt="Two stacks of poker chips are on the table. Which one has exactly 26 chips, the left or the right? Answer briefly."))
T.append(dict(id="a0", image=Image.open(f"{D}/a0.png").convert("RGB"), gold="none (stacks 5, 9, 7) - control",
              prompt="Three stacks of poker chips stand on the table. Which stack has exactly 8 chips: left, middle, or right? Answer briefly."))

# ---- B: serpentine belt ----
QB = "This is the drive belt at the front of a car engine. Pulley A is turned clockwise by the engine. Which way does pulley {p} turn? Answer briefly: clockwise or counter-clockwise."
b1 = [("A", 0, 0, 1.0, 1), ("E", 1.75, 1.2, 0.45, -1), ("D", 2.4, 3.2, 0.75, 1), ("C", 0.55, 3.0, 0.45, -1), ("B", -1.0, 4.4, 0.6, 1), ("F", -2.4, 1.6, 0.8, 1)]
b2 = [("A", 0, 0, 0.9, 1), ("B", 3.2, 0.3, 0.7, 1), ("C", 2.0, 1.75, 0.4, -1), ("D", 3.4, 3.4, 0.65, 1), ("E", 0.4, 3.6, 0.7, 1), ("F", -0.7, 1.9, 0.42, -1)]
b0 = [("A", 0, 0, 1.0, 1), ("B", 3.5, 1.0, 0.6, 1)]
im, g, _ = gen12.belt(b1, "A"); add("b1", im, g["C"], QB.format(p="C")); T.append(dict(id="b1d", image=im, gold=g["D"], prompt=QB.format(p="D")))
im, g, _ = gen12.belt(b2, "A"); add("b2", im, g["F"], QB.format(p="F"))
im, g, _ = gen12.belt(b0, "A"); add("b0", im, g["B"], QB.format(p="B"))

# ---- C: gear train with a gap ----
QC = "Gear A is turned clockwise by hand. Which way does gear {p} turn? Answer briefly."
spec, links = chain([18, 12, 24, 14, 20, 12], [30, -20, -60, 20, 40])
im, g, _ = gen12.gears(spec, links, "A", gap_pairs=[("D", "C")]); add("c1", im, g["F"], QC.format(p="F"))
spec2, links2 = chain([16, 22, 12, 18, 14], [-25, 35, -10, 50])
im, g, _ = gen12.gears(spec2, links2, "A", gap_pairs=[("C", "B")]); add("c3", im, g["E"], QC.format(p="E"))
im, g, _ = gen12.gears(spec, links, "A"); add("c2", im, g["F"], QC.format(p="F"))   # control: all meshed

if os.environ.get("HFE12_NOBUILD"): sys.exit(0)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 3; slug = sys.argv[2] if len(sys.argv) > 2 else "hfe-screen-12a"
print(build.build(slug, f"Screening: near-miss false premise on stack counts, serpentine belt back-side pulleys, gear train with a gap ({n} draws per image).", T, n, slug.replace("hfe-", "").replace("-", "") + ".py", max_tokens=12000))
for x in T: print(x["id"], x["gold"])
