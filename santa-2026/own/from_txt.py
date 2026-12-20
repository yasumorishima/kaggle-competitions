"""python3 -I from_txt.py better.txt out.csv -> CSV (id,program) that tools/merge.py reads (only improved puzzles)."""
import csv, json, sys
rows = []
for ln in open(sys.argv[1]):
    p = ln.split()
    if len(p) < 2: continue
    k, n = p[0], int(p[1]); a = p[2:]
    prog = [[a[i], int(a[i + 1]), int(a[i + 2]), int(a[i + 3])] for i in range(0, 4 * n, 4)]
    rows.append((k, json.dumps(prog, separators=(",", ":"))))
with open(sys.argv[2], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "program"]); w.writerows(rows)
print(len(rows), "programs")
