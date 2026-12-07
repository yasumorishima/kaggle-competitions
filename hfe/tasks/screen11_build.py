import sys, os; sys.path.insert(0, "../gen")
import gen11, build
# Round 11: busy, photo-like scenes (30-60 everyday objects, realistic materials, soft shadows, no depth of field,
# mild lens perspective) with plain single-skill questions whose answer needs ONE SMALL DETAIL among clutter.
# Lead: public items 442 / 450 (busy photo-like scenes) still fail; rounds 3-10 showed clean renders get solved.
# Four mechanisms x (2 hard + 1 easy control), rendered with Blender (bpy):
#   mugs     - how many mugs have their handle pointing to the left (counter with ~36 other objects)
#   scissors - how many pairs of scissors on a messy desk (some partly under papers)
#   shelf    - which of 4 toy shelves has the most red items (orange / pink as near colours)
#   drawer   - which drawer of a tool chest is slightly open (tools on top and on the floor)
# HFE11_SAVE=<dir> writes each PNG and its check numbers (a saved render is reused); HFE11_ONLY=id,id limits;
# HFE11_NOBUILD=1 renders only.
import base64, io, json
from PIL import Image
def _png(im, colors=256):
    buf = io.BytesIO(); im.convert("RGB").quantize(colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG).save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
build.png = _png
T = []
SAVE = os.environ.get("HFE11_SAVE")
ONLY = set(filter(None, os.environ.get("HFE11_ONLY", "").split(",")))
Q = dict(mugs="How many of the mugs have their handle pointing to the left? Answer briefly with a number.",
         scissors="How many pairs of scissors are on the desk? Answer briefly with a number.",
         shelf="Which shelf has the most red items? Answer briefly: top, second, third, or bottom.",
         drawer="One drawer of the tool chest is slightly open. Which one? Answer briefly with its number, counting from the top (1 = top drawer).")


def check(kind, m, gold):
    """Gold from construction, verified on the visibility pass. Raises if an item is not clearly visible."""
    v = m["vis"]
    if kind == "mugs":
        for g, p in m["proj"].items():
            body, hnd = v[g], v.get(g + "h", [0, 0, 0])
            assert body[2] >= 0.4 and body[0] >= 800, (g, body)
            if p["dir"] in "LR":
                assert hnd[0] >= 150 and hnd[2] >= 0.35, (g, "handle", hnd)
                assert abs(p["dx"]) >= 25 and abs(p["dx"]) >= 1.5 * abs(p["dy"]), (g, p)
                assert (p["dx"] < 0) == (p["dir"] == "L"), (g, p)
            else:  # handle straight away from the camera: must not read as left or right
                assert abs(p["dx"]) <= 12, (g, p)
        assert sum(1 for p in m["proj"].values() if p["dir"] == "L") == int(gold)
    elif kind == "scissors":
        sc = [g for g in v if g.startswith("sc")]
        assert len(sc) == int(gold)
        for g in sc:
            assert v[g][2] >= 0.35 and v[g][0] >= 700, (g, v[g])
    elif kind == "shelf":
        for g, x in v.items():
            if g.endswith("_red"):
                assert x[2] >= 0.5 and x[0] >= 300, (g, x)
    elif kind == "drawer":
        assert v["drawer_open"][0] >= 150, v["drawer_open"]


def add(i, q, fn, *a, **kw):
    if ONLY and i not in ONLY: return
    if SAVE and os.path.exists(f"{SAVE}/{i}.png") and os.path.exists(f"{SAVE}/{i}.json"):  # reuse a checked render
        im = Image.open(f"{SAVE}/{i}.png").convert("RGB"); m = json.load(open(f"{SAVE}/{i}.json")); gold = m["gold"]
    else:  # dry checks over a few seeds; render the first layout that passes
        seed0 = kw.pop("seed", 0)
        for k in range(16):
            gen11.DRY = True
            _, gold = fn(*a, seed=seed0 + 100 * k, **kw)
            try:
                check(q, dict(gen11.LAST_META), gold); break
            except AssertionError as e:
                print(i, "seed", seed0 + 100 * k, "fails", str(e)[:150], flush=True)
        else:
            raise RuntimeError(f"{i}: no layout passes")
        gen11.DRY = False
        im, gold = fn(*a, seed=seed0 + 100 * k, **kw)
        m = dict(gen11.LAST_META, gold=gold, seed=seed0 + 100 * k)
    check(q, m, gold)
    if SAVE:
        os.makedirs(SAVE, exist_ok=True); im.save(f"{SAVE}/{i}.png"); json.dump(m, open(f"{SAVE}/{i}.json", "w"))
        print(i, gold, flush=True)
    T.append(dict(id=i, image=im, gold=gold, prompt=Q[q]))


# mugs: L = handle to the image left, R = right, B = away from the camera (handle hidden, neither)
add("u1", "mugs", gen11.mugs, "LRLBRLRLRB", n_clutter=40, seed=11)
add("u2", "mugs", gen11.mugs, "RLLRBLRLLR", n_clutter=38, seed=12, el=34.0)
add("u0", "mugs", gen11.mugs, "LRL", n_clutter=4, seed=13, spread=(0.4, 0.2), dist=1.2)          # control: 3 mugs, little clutter
# scissors: (n, how many partly covered by paper)
add("x1", "scissors", gen11.scissors, 5, 3, n_clutter=44, seed=21)
add("x2", "scissors", gen11.scissors, 6, 4, n_clutter=48, n_papers=8, seed=22)
add("x0", "scissors", gen11.scissors, 2, 0, n_clutter=4, n_papers=1, seed=23, spread=(0.4, 0.25), dist=1.2)  # control
# shelf: red items per shelf (top..bottom), other items per shelf
add("r1", "shelf", gen11.shelf, (3, 4, 5, 4), (10, 9, 8, 9), seed=31)
add("r2", "shelf", gen11.shelf, (5, 4, 3, 4), (8, 10, 11, 9), seed=32)
add("r0", "shelf", gen11.shelf, (1, 0, 5, 1), (3, 4, 2, 4), seed=33, near=False)                   # control
# drawer: heights from the top, open drawer index, pull (m)
H8 = (0.06, 0.06, 0.07, 0.07, 0.08, 0.08, 0.1, 0.12)
add("d1", "drawer", gen11.drawers, H8, 4, 0.014, seed=41)
add("d2", "drawer", gen11.drawers, (0.05, 0.05, 0.05, 0.06, 0.06, 0.07, 0.07, 0.09, 0.11), 2, 0.012, seed=42, az=-115.0)
add("d0", "drawer", gen11.drawers, (0.09, 0.09, 0.12, 0.15), 1, 0.12, seed=43, n_top=3, n_floor=3)  # control: wide open, 4 drawers

if os.environ.get("HFE11_NOBUILD"): sys.exit(0)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 3; slug = sys.argv[2] if len(sys.argv) > 2 else "hfe-screen-11a"
print(build.build(slug, f"Screening: one small detail in a busy photo-like scene (mug handles, scissors under papers, red items per shelf, slightly open drawer; {n} draws per image).", T, n, slug.replace("hfe-", "").replace("-", "") + ".py", max_tokens=12000))
for x in T: print(x["id"], x["gold"])
