import sys; sys.path.insert(0, "../gen")
import gen4, build
T = []
def add(i, im, gold, prompt): T.append(dict(id=i, image=im, gold=gold, prompt=prompt + " Answer briefly."))
c, s, t, st = "circle", "square", "triangle", "star"
add("z1", gen4.trays([[(s, "blue", 8)], [(c, "red", 9)], [(t, "green", 7)], [(st, "orange", 6)], [(s, "purple", 5), (c, "blue", 4)]], 1), "1,3,4,5 (zero red circles); tray 2 has 9", "Which numbered trays contain six or fewer red circles?")
add("z2", gen4.trays([[(c, "red", 4)], [(s, "green", 7)], [(c, "red", 8)], [(t, "blue", 5)]], 2), "1,2,4", "Which trays hold fewer than five red circles?")
add("z3", gen4.trays([[(t, "orange", 6)], [(st, "blue", 5)], [(c, "green", 7)], [(s, "red", 4)], [(c, "purple", 3)]], 3), "1,3,4,5", "Which trays do not contain more than three stars?")
add("n1", gen4.trays([[(c, "blue", 6)], [(s, "green", 4)], [(st, "orange", 5)], [(t, "red", 7)]], 4), "none (tray 3 has 5 stars)", "Which tray contains exactly six stars?")
add("n2", gen4.trays([[(s, "blue", 7)], [(c, "red", 8)], [(s, "green", 9)], [(t, "orange", 5)]], 5), "none (7 blue squares, 9 green squares)", "What colour are the squares in the tray that holds exactly eight squares?")
add("n0", gen4.trays([[(s, "blue", 6)], [(c, "red", 8)], [(s, "green", 7)], [(t, "orange", 5)]], 6), "green (control)", "What colour are the squares in the tray that holds exactly seven squares?")
add("t1", gen4.trays([[(t, "red", 4)], [(t, "blue", 6)], [(c, "green", 7)], [(t, "orange", 6)], [(t, "purple", 5)]], 7), "tie: trays 2 and 4 (6 each)", "Which tray has the most triangles?")
add("t2", gen4.trays([[(c, "red", 5)], [(c, "blue", 3), (s, "green", 4)], [(c, "green", 6)], [(c, "orange", 3), (t, "blue", 3)]], 8), "tie: trays 2 and 4 (3 each)", "Which tray has the fewest circles?")
add("u1", gen4.trays([[(c, "red", 5)], [(s, "blue", 6)], [(st, "green", 4)]], 9, tray_cols=["yellow", "blue", "yellow"]), "two yellow trays: circles (tray 1) and stars (tray 3)", "What shape is in the yellow tray?")
add("r1", gen4.row([(c, "red"), (s, "blue"), (t, "orange"), (c, "purple"), (st, "green")]), "nothing (the star is last)", "What shape is immediately to the right of the green star on this shelf?")
add("r2", gen4.row([(s, "green"), (c, "red"), (c, "blue"), (t, "orange"), (st, "purple"), (s, "yellow")]), "nothing (the two circles are next to each other)", "What colour is the shape between the two circles on this shelf?")
add("r3", gen4.row([(t, "red"), (c, "blue"), (s, "green"), (t, "purple"), (st, "orange"), (c, "yellow")]), "there are only two triangles", "What colour is the third triangle from the left on this shelf?")
n = int(sys.argv[1]) if len(sys.argv) > 1 else 1; slug = sys.argv[2] if len(sys.argv) > 2 else "hfe-screen-4a"
print(build.build(slug, f"Screening of false-premise and none/several questions ({n} draws per image).", T, n, slug.replace("hfe-", "").replace("-", "") + ".py", max_tokens=6000))
for x in T: print(x["id"], x["gold"])
