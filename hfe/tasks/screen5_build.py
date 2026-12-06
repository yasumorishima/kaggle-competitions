import sys, os; sys.path.insert(0, "../gen")
import gen5, build
# Renders with Blender (bpy) in a separate Python 3.13 interpreter; set HFE_BPY to it (see gen5.py).
# HFE5_SAVE=<dir> also writes each item's PNG there for looking at.
import base64, io
from PIL import Image
def _png(im, colors=256):  # photo-like renders: octree palette with dithering keeps colours (build.png's 128-colour median cut turns purple grey)
    buf = io.BytesIO(); im.convert("RGB").quantize(colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG).save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
build.png = _png
T = []
SAVE = os.environ.get("HFE5_SAVE")
ONLY = set(filter(None, os.environ.get("HFE5_ONLY", "").split(",")))  # HFE5_ONLY=c1,r1: build only these items
def add(i, r, prompt):
    if ONLY and i not in ONLY: return
    r = r()
    im, gold = r
    if SAVE:
        os.makedirs(SAVE, exist_ok=True); im.save(f"{SAVE}/{i}.png"); print(i, gold, gen5.LAST_META.get("img_angle"), gen5.LAST_META.get("ray_gap_px"), flush=True)
    T.append(dict(id=i, image=im, gold=gold, prompt=prompt + " Answer briefly."))

CLK = "A toy {t} lies in the middle of a clock-face rug on the floor, {f} pointing exactly at one of the twelve hour marks. Which hour does it point to? Answer with a number from 1 to 12."
ARW, CAR, TRC = ("arrow", "its arrowhead"), ("car", "its front"), ("torch (flashlight)", "its lamp end")
RNG = "Lettered toy blocks stand in a ring on the floor. The toy {t} on the floor points, {f} first, exactly at one of the blocks. Which block does it point at? Answer with the letter."
JCT = "A toy car is in the middle of a road junction. If it drives straight ahead, which lettered road does it go into? Answer with the letter."
J1 = (10, 95, 160, 230, 300); J2 = (35, 110, 185, 250, 320)

# clock-face rug: only 12, 3, 6 and 9 are written; low oblique camera (hard) and straight above (control)
# hard ones: the toy lies exactly left-right in the image while it points one hour off 3 or 9
add("c1", lambda: gen5.clock(2, a12=90, toy="arrow", az=-60, el=20), CLK.format(t=ARW[0], f=ARW[1]))
add("c2", lambda: gen5.clock(10, a12=60, toy="arrow", az=-150, el=20), CLK.format(t=ARW[0], f=ARW[1]))
add("c3", lambda: gen5.clock(7, a12=150, toy="torch", az=-150, el=24), CLK.format(t=TRC[0], f=TRC[1]))
add("c0", lambda: gen5.clock(2, a12=90, toy="arrow", az=-90, el=90, dist=8.0), CLK.format(t=ARW[0], f=ARW[1]))
add("c0b", lambda: gen5.clock(7, a12=150, toy="torch", az=-90, el=90, dist=8.0), CLK.format(t=TRC[0], f=TRC[1]))
# ring of eight lettered blocks
add("r1", lambda: gen5.ring(3, n=8, toy="car", rot=10, az=75, el=20, dist=5.0), RNG.format(t="car", f="front"))
add("r2", lambda: gen5.ring(1, n=8, toy="torch", rot=-15, az=-60, el=24, dist=5.0), RNG.format(t="torch (flashlight)", f="lamp end"))
add("r3", lambda: gen5.ring(6, n=8, toy="arrow", rot=22, pos=(0.35, -0.25), az=0, el=20, dist=5.0), RNG.format(t="arrow", f="arrowhead"))
add("r0", lambda: gen5.ring(3, n=8, toy="car", rot=10, az=-90, el=90, dist=6.0), RNG.format(t="car", f="front"))
# road junction with five lettered roads (signs at the road ends; painted letters only in the view from above)
add("j1", lambda: gen5.junction(1, angles=J1, az=-30, el=16, dist=7.0), JCT)
add("j2", lambda: gen5.junction(1, angles=J2, letters="EDACB", az=160, el=16, dist=7.0), JCT)
add("j0", lambda: gen5.junction(1, angles=J1, az=-90, el=90, dist=9.0), JCT)

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1; slug = sys.argv[2] if len(sys.argv) > 2 else "hfe-screen-5a"
print(build.build(slug, f"Screening of 3D toys on a labelled floor seen from a low oblique camera ({n} draws per image).", T, n, slug.replace("hfe-", "").replace("-", "") + ".py", max_tokens=6000))
for x in T: print(x["id"], x["gold"])
