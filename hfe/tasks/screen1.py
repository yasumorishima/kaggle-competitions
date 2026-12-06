# %%
import base64, io, json
import kaggle_benchmarks as kbench
from kaggle_benchmarks.content_types import images

import math, random
from PIL import Image, ImageDraw, ImageFont

SS = 2  # supersampling


def font(size):
    import matplotlib, os
    p = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans-Bold.ttf")
    return ImageFont.truetype(p, size * SS)


def canvas(w, h, bg=(250, 248, 242)):
    im = Image.new("RGB", (w * SS, h * SS), bg)
    return im, ImageDraw.Draw(im)


def done(im):
    return im.resize((im.width // SS, im.height // SS), Image.LANCZOS)


def S(*v):
    return [x * SS for x in v] if len(v) > 1 else v[0] * SS


def ctext(d, xy, s, f, fill=(20, 20, 20)):
    d.text((xy[0] * SS, xy[1] * SS), s, font=f, fill=fill, anchor="mm")


# ---------- B. ruler: object does not start at zero ----------
def ruler(a=3, b=11.5, obj=(200, 90, 40), n=15):
    im, d = canvas(1200, 330)
    x0, st = 70, 70
    d.rectangle(S(40, 170, 1160, 290), fill=(236, 222, 190), outline=(60, 50, 30), width=4 * SS)
    f = font(30)
    for i in range(0, n * 10 + 1):
        x = x0 + i * st / 10
        ln = 44 if i % 10 == 0 else (30 if i % 5 == 0 else 18)
        d.line(S(x, 170, x, 170 + ln), fill=(30, 30, 30), width=(3 if i % 10 == 0 else 2) * SS)
        if i % 10 == 0:
            ctext(d, (x, 244), str(i // 10), f)
    ctext(d, (1110, 272), "cm", font(22))
    xa, xb = x0 + a * st, x0 + b * st
    d.rectangle(S(xa, 96, xb - 46, 140), fill=obj, outline=(30, 30, 30), width=3 * SS)
    d.polygon(S(xb - 46, 96, xb, 118, xb - 46, 140), fill=(230, 200, 150), outline=(30, 30, 30))
    d.polygon(S(xb - 14, 111, xb, 118, xb - 14, 125), fill=(30, 30, 30))
    d.rectangle(S(xa, 96, xa + 26, 140), fill=(235, 130, 150), outline=(30, 30, 30), width=3 * SS)
    v = b - a
    return done(im), (f"{v:g} cm")



ITEMS = [("ruler0", 3, 11.5), ("ruler1", 2.3, 9.7), ("ruler2", 4.6, 13.2), ("ruler3", 1.8, 6.4), ("zero0", 0, 8.5), ("zero1", 0, 7.4)]
PROMPT = "How long is the pencil, in centimetres? Answer with the number only."
N = 4


@kbench.task(name="hfe-screen-1", description="Screening: read the length of a pencil that does not start at the zero mark of a ruler (4 draws per image).")
def hfe_screen_1(llm) -> dict:
    out = {}
    for name, a, b in ITEMS:
        im, gold = ruler(a, b)
        buf = io.BytesIO(); im.save(buf, "PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        ans = []
        for k in range(N):
            try:
                with kbench.chats.new(f"{name}-{k}"):
                    ans.append(str(llm.prompt(PROMPT, image=images.from_base64(b64, format="png"))))
            except Exception as e:
                ans.append("ERR " + repr(e)[:200])
        out[name] = {"gold": f"{b - a:g}", "answers": ans}
    print("RESULT_JSON " + json.dumps(out))
    return out


hfe_screen_1.run(kbench.llm)
