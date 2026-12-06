import re, sys, gen, ask
def has(*words):
    return lambda a: all(re.search(r"(?<![\w.])" + re.escape(str(w)) + r"(?![\w]|\.\d)", a.lower()) for w in words)
def ends(v):
    return lambda a: re.sub(r"[\s.*]+$", "", a).lower().endswith(str(v).lower())
T = []
for i, (a, b) in enumerate([(3, 11.5), (2.3, 9.7), (4.6, 13.2), (1.8, 6.4)]):
    im, g = gen.ruler(a, b); v = f"{b - a:g}"
    T.append(dict(id=f"ruler{i}", image=im, gold=v, ok=has(v), prompt="How long is the pencil, in centimetres? Answer with the number only."))
for i in range(3):
    im, g = gen.arrows(seed=i)
    T.append(dict(id=f"arrows{i}", image=im, gold=g, ok=None, prompt=f"Start on the yellow square and move one square at a time, always in the direction of the arrow in the square you are on. How many moves does it take to reach the red star? Answer with the number only."))
    T[-1]["gold"] = g["steps"]; T[-1]["ok"] = ends(g["steps"])
for i, vals in enumerate([(3, 5, 6, 2, 4, 6, 5, 3, 1), (6, 6, 5, 4, 5, 3, 6, 2, 4, 5)]):
    im, g = gen.dice(vals, seed=i)
    T.append(dict(id=f"dice{i}", image=im, gold=g, ok=ends(g), prompt="What is the total number of dots showing on all the dice? Answer with the number only."))
for i, n in enumerate([14, 17]):
    im, g = gen.coins(n, seed=i)
    T.append(dict(id=f"coins{i}", image=im, gold=g, ok=ends(g), prompt="How many coins are on the table? Answer with the number only."))
for i, (perm, names) in enumerate([((3, 5, 0, 2, 1, 4), ("lamp", "fan", "radio", "kettle", "toaster", "clock"))]):
    def cords6(perm=perm, names=names, seed=5):
        import random, math
        from PIL import Image
        im, g = gen.cords(perm[:4], seed, names[:4]); return im, g
    im, g = gen.cords((2, 3, 0, 1), seed=7); T.append(dict(id="cords7", image=im, gold=g["radio"], ok=ends(g["radio"]), prompt="Each appliance is plugged into one of the numbered sockets. Which socket is the radio plugged into? Answer with the number only."))
    im, g = gen.cords((1, 3, 0, 2), seed=11); T.append(dict(id="cords11", image=im, gold=g["kettle"], ok=ends(g["kettle"]), prompt="Each appliance is plugged into one of the numbered sockets. Which socket is the kettle plugged into? Answer with the number only."))
if len(sys.argv) > 4:
    import os; os.makedirs(sys.argv[4], exist_ok=True)
    for t in T: t["image"].save(f"{sys.argv[4]}/{t['id']}.png"); print(t["id"], t["gold"])
    sys.exit()
ask.run(T, sys.argv[2].split(","), int(sys.argv[3]), sys.argv[1])
