"""python3 -I to_txt.py puzzles.csv pool.csv out.txt [ids...] -> plain-text input for rederive/exact (own tools)."""
import csv, json, sys
csv.field_size_limit(1 << 30)
P = {r["id"]: r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig"))}
S = {r["id"]: json.loads(r["program"]) for r in csv.DictReader(open(sys.argv[2], encoding="utf-8-sig"))}
ids = sys.argv[4:] or sorted(P)
with open(sys.argv[3], "w") as f:
    for k in ids:
        s = json.loads(P[k]["starting_values"]); t = sorted(set(json.loads(P[k]["targets"]))); pr = S[k]
        f.write(f"{k} {P[k]['value_limit']} {len(s)} {len(t)} {len(pr)}\n{' '.join(map(str, s))}\n{' '.join(map(str, t))}\n")
        for op, i, j, d in pr: f.write(f"{op} {i} {j} {d}\n")
