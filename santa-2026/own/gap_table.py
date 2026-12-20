"""python3 -I gap_table.py puzzles.csv pool.csv -> per-class table of pool length vs lower bounds (own analysis).

proven LB  = (#targets not in start) + (k - 1), where k is the fewest steps after which ANY target can exist:
             with every value <= M (M = max(start, 2)), one step gives <= M^2, so k steps give <= M^(2^k).
count est. = heuristic (not a proof): bits of the target set / bits one instruction can choose (op, 2 operands, dest
             among 48 registers). Only says what a typical random instance needs; real programs are ~2.5x above it.
"""
import csv, json, math, sys, collections
csv.field_size_limit(1 << 30)
P = {r["id"]: r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig"))}
S = {r["id"]: json.loads(r["program"]) for r in csv.DictReader(open(sys.argv[2], encoding="utf-8-sig"))}
C = collections.defaultdict(lambda: [0, 0, 0, 0, 0.0])
rows = []
for k, r in P.items():
    s = json.loads(r["starting_values"]); t = set(json.loads(r["targets"])) - set(s)
    need = len(t); n = len(S[k]); M = max(max(s), 2); tmin = min(t)
    kk = 1
    while M ** (2 ** kk) < tmin: kk += 1
    lb = need + kk - 1
    nt = len(t); cls = "tiny(<=4)" if nt <= 4 else "small(6-18)" if nt <= 18 else "large(28-32)"
    mag = math.log10(max(t)); mb = "<1e6" if mag < 6 else "1e6-1e9" if mag < 9 else "1e9-1e13" if mag < 13 else "1e13-1e16" if mag < 16 else ">=1e16"
    bits = sum(math.log2(max(2, x)) for x in t) - math.lgamma(nt + 1) / math.log(2)
    est = bits / math.log2(4 * 48 ** 3)
    rows.append((n - lb, k, n, lb))
    for key in [(cls, mb), (cls, "all"), ("ALL", "all")]:
        c = C[key]; c[0] += 1; c[1] += n; c[2] += need; c[3] += lb; c[4] += est
print("| class | magnitude | puzzles | pool len | targets | proven LB | len - LB | count est. (heuristic) | len/target |")
print("|---|---|---|---|---|---|---|---|---|")
for key in sorted(C):
    c = C[key]; print(f"| {key[0]} | {key[1]} | {c[0]} | {c[1]} | {c[2]} | {c[3]} | {c[1]-c[3]} | {c[4]:.0f} | {c[1]/c[2]:.2f} |")
opt = [r for r in rows if r[0] == 0]
print(f"puzzles proven optimal by LB: {len(opt)} ({sum(r[2] for r in opt)} instructions)")
