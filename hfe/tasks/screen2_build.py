import sys; sys.path.insert(0, "../gen")
import gen2, build
T = []
for s, who in ((1, "Dan"), (2, "Cleo")):
    im, g = gen2.strings(6, s); T.append(dict(id=f"strings{s}", image=im, gold=g[who], prompt=f"Each child holds one end of a string, and the other end is tied to a prize. Which prize is {who}'s string tied to? Answer with the prize only."))
for s, ch in ((1, "colour"), (2, "shape")):
    im, g = gen2.spotdiff(seed=s, change=ch); T.append(dict(id=f"spot{s}", image=im, gold=g, prompt="The two panels are identical except for one square. Which square is different? Answer with its column letter and row number only, for example B4."))
for s in (1, 2):
    im, g = gen2.maze(seed=s); T.append(dict(id=f"maze{s}", image=im, gold=g, prompt="Starting from the blue dot, which exit (A, B or C) can be reached without crossing a wall? Answer with the letter only."))
for s, k in ((1, "left"), (2, "up")):
    im, g = gen2.scatter_arrows(seed=s); T.append(dict(id=f"scat{s}", image=im, gold=g[k], prompt=f"How many arrows point {'to the left' if k == 'left' else 'up'}? Answer with the number only."))
for h, m in ((7, 43), (10, 8)):
    im, g = gen2.clockface(h, m); T.append(dict(id=f"clock{h}", image=im, gold=g, prompt="What time does the clock show? Answer in the form H:MM only."))
for s, k in ((1, 15), (2, 22)):
    im, g = gen2.spiral(seed=s); T.append(dict(id=f"spiral{s}", image=im, gold=g[k - 1], prompt=f"The beads are threaded on a string that starts at the black square in the middle. Counting along the string from the black square, what colour is bead number {k}? Answer with the colour only."))
for s in (1, 2):
    im, g = gen2.cards(seed=s); T.append(dict(id=f"cards{s}", image=im, gold=f"{g[0]} and {g[1]}", prompt="Exactly two of these cards are identical. Which two? Answer with the two card numbers only."))
for s, k in ((1, 13), (2, 17)):
    im, g = gen2.longshelf(seed=s); T.append(dict(id=f"long{s}", image=im, gold=g[-k], prompt=f"What colour is book number {k} counting from the right-hand end of the shelf? Answer with the colour only."))
print(build.build("hfe-screen-2", "Screening of mixed visual tasks (3 draws per image).", T, 3, "screen2.py"))
for t in T: print(t["id"], t["gold"])
