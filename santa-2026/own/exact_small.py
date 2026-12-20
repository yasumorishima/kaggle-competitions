"""Own exact search: fewest helper (non-target) instructions for a puzzle, by iterative deepening on the helper budget.
Every target that can be made in one step is made at once (always safe when registers are not the limit), so the
search branches only on helper values. Proves optimality (or finds shorter programs) for puzzles with few helpers.
usage: python3 -I exact_small.py puzzles.csv pool.csv MAX_HELPERS SECONDS [ids...]
"""
import csv, json, sys, time
csv.field_size_limit(1 << 30)
P = {r["id"]: r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig"))}
S = {r["id"]: json.loads(r["program"]) for r in csv.DictReader(open(sys.argv[2], encoding="utf-8-sig"))}
HMAX, SEC = int(sys.argv[3]), float(sys.argv[4]); ids = sys.argv[5:] or sorted(P)

def steps(vals, L):
    vs = sorted(vals)
    for i, a in enumerate(vs):
        for b in vs[i:]:
            for v, op, x, y in ((a + b, "+", a, b), (b - a, "-", b, a), (a * b, "*", a, b)):
                if 1 <= v <= L: yield v, (op, x, y)
            if b % a == 0: yield b // a, ("/", b, a)

class TO(Exception): pass

def solve(start, T, L, h, deadline):
    seen = set()
    def closure(vals, trace):
        vals = set(vals); trace = list(trace); ch = True
        while ch:
            ch = False
            for v, how in list(steps(vals, L)):
                if v in T and v not in vals: vals.add(v); trace.append((v, how)); ch = True
        return vals, trace
    def rec(vals, trace, h):
        if time.time() > deadline: raise TO
        if T <= vals: return trace
        if h == 0: return None
        key = (frozenset(vals), h)
        if key in seen: return None
        seen.add(key)
        for v, how in steps(vals, L):
            if v in vals or v in T: continue
            nv, nt = closure(vals | {v}, trace + [(v, how)])
            r = rec(nv, nt, h - 1)
            if r is not None: return r
        return None
    v0, t0 = closure(set(start), [])
    return rec(v0, t0, h)

for k in ids:
    s = json.loads(P[k]["starting_values"]); T = set(json.loads(P[k]["targets"])) - set(s); L = int(P[k]["value_limit"])
    cur = len(S[k]); need = len(T); hcur = cur - need
    dl = time.time() + SEC; res = "?"
    try:
        for h in range(0, min(hcur, HMAX + 1)):
            tr = solve(s, T, L, h, dl)
            if tr is not None: res = f"SHORTER {need + h} < {cur}"; print(k, res, json.dumps(tr)); break
        else:
            res = f"OPTIMAL {cur}" if hcur <= HMAX + 1 else f"no program with <= {HMAX} helpers (cur helpers {hcur})"
    except TO:
        res = f"timeout at h={h}"
    print(k, "targets", need, "len", cur, res, flush=True)
