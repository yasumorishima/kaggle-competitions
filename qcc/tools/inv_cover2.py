"""Min-cost pebble cover from the dense scan (own code, 12-09). Pebble (q, a, r): erase q after its touch a, recompute
at r (end of a site), covers the sites inside (a, r). Cost: affine 0, quadratic 1 (lb) or rank/2 of the fit (ub),
deg3+ 2 (lb) or --big N. Exact interval DP. usage: inv_cover2.py rscan.pkl skipfile mode [--big N]"""
import sys, pickle
segs, out = pickle.load(open(sys.argv[1], 'rb')); skip = set(int(v) for v in open(sys.argv[2]).read().split(','))
mode = sys.argv[3]; big = int(sys.argv[5]) if len(sys.argv) > 5 else 2
need = [k for k, (s, e) in enumerate(segs) if int(s) not in skip]; pos = {k: j for j, k in enumerate(need)}
iv = []
for (q, a, b, r), (kind, v) in out.items():
    js = sorted(pos[k] for k, (s, e) in enumerate(segs) if a < s and e <= r and k in pos)
    if not js: continue
    if kind == 'nonfunc': continue
    c = {'affine': 0, 'quad': 1 if mode == 'lb' else v, 'deg3+': big}[kind]
    iv.append((js[0], js[-1], c, (q, a, r, kind)))
N = len(need); INF = 10 ** 9; best = [INF] * (N + 1); best[0] = 0; how = [None] * (N + 1)
for j in range(1, N + 1):
    for lo, hi, c, k in iv:
        if lo <= j - 1 <= hi and best[lo] + c < best[j]: best[j] = best[lo] + c; how[j] = (lo, k, c)
if best[N] >= INF:
    g = next(j for j in range(1, N + 1) if best[j] >= INF); print('not coverable at site', segs[need[g - 1]]); sys.exit()
j = N; ch = []
while j > 0: lo, k, c = how[j]; ch.append((k, c, j - lo)); j = lo
print('needed', N, 'pebbles', len(ch), 'total cost', best[N], 'deg3+ pebbles', sum(1 for k, c, n in ch if k[3] == 'deg3+'))
for k, c, n in ch[::-1]: print(' ', k, 'cost', c, 'sites', n)
