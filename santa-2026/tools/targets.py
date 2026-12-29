"""Puzzles where another team published a shorter LENGTH than our pool (own code, 12-29).

usage: python3 -I targets.py POOL.csv LENGTHS_DIR OUT.txt

Some teams publish only the number of instructions per puzzle (no programs). A published length below ours proves that
a shorter program exists, so these puzzles are where search time pays (idea read in goodpjw2008's "Gap-Guided GPU
Rebuild" description; this code is ours). Every *.csv under LENGTHS_DIR with an id column and a length column
(len / length / instructions / n) is read as data only. Writes the ids, largest gap first, and prints a summary.
"""
import csv, glob, json, os, sys

csv.field_size_limit(1 << 30)
pool_f, ldir, out = sys.argv[1:4]
pool = {r["id"]: len(json.loads(r["program"])) for r in csv.DictReader(open(pool_f, encoding="utf-8-sig"))}
best, files = {}, 0
for f in glob.glob(os.path.join(ldir, "**", "*.csv"), recursive=True):
    try:
        rd = csv.DictReader(open(f, encoding="utf-8-sig"))
        cols = {c.lower().strip(): c for c in (rd.fieldnames or [])}
        ic = cols.get("id")
        lc = next((cols[c] for c in ("len", "length", "instructions", "n_instructions", "n", "num_instructions") if c in cols), None)
        if not ic or not lc or "program" in cols: continue
        rows = 0
        for r in rd:
            k = r[ic].strip()
            try: v = int(float(r[lc]))
            except (TypeError, ValueError): continue
            if k in pool and 0 < v < best.get(k, 10 ** 9): best[k] = v
            rows += 1
        files += rows >= 900
    except Exception:
        continue
gap = {k: pool[k] - v for k, v in best.items() if v < pool[k]}
ids = sorted(gap, key=lambda k: (-gap[k], k))
open(out, "w").write("".join(k + "\n" for k in ids))
print(f"targets (published length below our pool): {len(ids)} puzzles, {sum(gap.values())} instructions, from {files} length files")
