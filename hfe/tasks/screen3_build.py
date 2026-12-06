import sys; sys.path.insert(0, "../gen")
import gen3, build
T = []
for name, (n, t, off, s) in dict(torch1=(8, 3, 11.0, 1), torch2=(8, 6, -14.0, 4), torch0=(8, 2, 0.0, 2)).items():
    im, g = gen3.torch(n, t, off, s); T.append(dict(id=name, image=im, gold=g, prompt="A torch lies in the middle of a round rug. Its yellow end is the end the light comes out of. Which lettered toy is the torch pointing at? Answer with the letter only."))
for name, (ws, ix) in dict(red1=(["PLANET", "MARKET", "WINDOW", "BASKET", "GARDEN"], [2, 4, 3, 1, 4]), red2=(["CANDLE", "BUTTON", "PENCIL", "ROCKET", "SILVER", "TICKET"], [3, 1, 4, 2, 0, 3])).items():
    im, g = gen3.redletters(ws, ix); T.append(dict(id=name, image=im, gold=g, prompt="In each word exactly one letter is red. Write the red letters in order from the top word to the bottom word. Answer with the letters only."))
C = dict(tiles1=(["BREAD", "MILKY", "ONION"], [["red", "green", "red", "blue", "green"], ["blue", "red", "green", "orange", "red"], ["green", "blue", "red", "red", "green"]]),
         tiles2=(["CHAIRS", "POCKET", "LAUNDRY"], [["blue", "green", "red", "orange", "green", "blue"], ["green", "red", "blue", "green", "orange", "red"], ["red", "orange", "green", "blue", "red", "green", "blue"]]))
for name, (rows, cs) in C.items():
    im, g = gen3.tiles(rows, cs); T.append(dict(id=name, image=im, gold=g, prompt="These are letter magnets on a fridge. Write the letters on the green magnets in reading order (left to right, top row first). Answer with the letters only."))
for name, (face, s, side) in dict(left1=(215, 1, "left"), left2=(140, 2, "right"), left0=(270, 3, "left")).items():
    im, g = gen3.whoseleft(face, s); T.append(dict(id=name, image=im, gold=g[side], prompt=f"This is a room seen from above. The person in the middle is looking the way the red peak of their cap points. Which thing is directly on the person's own {side}-hand side? Answer with the thing only."))
for name, (who, off, s, side) in dict(table1=(0, 13.0, 3, "left"), table2=(2, -9.0, 5, "right")).items():
    im, g = gen3.table(who=who, off=off, seed=s); T.append(dict(id=name, image=im, gold=g[side], prompt=f"Seven friends sit round a table, seen from above. Everyone faces the middle of the table. Who is sitting next to {g['who']} on {g['who']}'s own {side}-hand side? Answer with the name only."))
import sys as _s
n = int(_s.argv[1]) if len(_s.argv) > 1 else 3; slug = _s.argv[2] if len(_s.argv) > 2 else "hfe-screen-3"
print(build.build(slug, f"Screening of tilt, per-letter and viewpoint tasks ({n} draws per image).", T, n, slug.replace("hfe-", "").replace("-", "") + ".py", max_tokens=6000))
for t in T: print(t["id"], t["gold"])
