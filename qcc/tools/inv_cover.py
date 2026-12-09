"""Cheapest set of pebbling windows covering the 36-live sites of invsqrt (own code, 12-09). Each window covers a
contiguous run of sites, so the min-cost cover is an exact interval DP. Costs per window: lower bound (min fitting
degree - 1; 0 if affine; unknown -> UNK) and upper bound (inv_mcub; unknown -> inf).
usage: inv_cover.py live.pkl snapsrc.kmx wscan.pkl [wscan2.pkl ...] --skip site_starts_file --unk N"""
import sys, pickle, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
args = sys.argv[1:]; unk = 1; skip = set(); dall = None; mode = 'lb'
if '--degall' in args: i = args.index('--degall'); dall = pickle.load(open(args[i + 1], 'rb')); mode = args[i + 2]; del args[i:i + 3]
if '--unk' in args: i = args.index('--unk'); unk = int(args[i + 1]); del args[i:i + 2]
if '--skip' in args: i = args.index('--skip'); skip = set(int(v) for v in open(args[i + 1]).read().split(',')); del args[i:i + 2]
d = pickle.load(open(args[0], 'rb')); cnt = d['cnt']
m = cnt == 36; idx = np.flatnonzero(np.diff(np.concatenate([[0], m.astype(int), [0]]))); segs = list(zip(idx[::2], idx[1::2]))
need = [k for k, (s, e) in enumerate(segs) if int(s) not in skip]
opts = {}
for p in args[2:]:
    Wn, res = pickle.load(open(p, 'rb'))
    ins = {(q, a, b): i for q, a, b, i in Wn}
    for q, a, b, r, c, S, deg in res:
        if S is None: continue
        lbv = (0 if deg <= 1 else deg - 1) if deg is not None else (unk if len(S) > 12 else 6)
        if dall is not None:
            kind, v = dall[(q, a, b, r)]
            lbv = {'affine': 0, 'quad': 1 if mode == 'lb' else v, 'deg3+': 2}[kind]
        k = (q, a, b)
        if k not in opts or lbv < opts[k][0]: opts[k] = (lbv, r, len(S), deg, ins[k])
# DP over needed sites in order
pos = {k: j for j, k in enumerate(need)}; N = len(need)
iv = []
for k, (lbv, r, ns, deg, ins) in opts.items():
    js = sorted(pos[s] for s in ins if s in pos)
    if js: iv.append((js[0], js[-1], lbv, k))
INF = 10 ** 9; best = [INF] * (N + 1); best[0] = 0; how = [None] * (N + 1)
# best[j] = min cost to cover needed sites 0..j-1
for j in range(1, N + 1):
    for lo, hi, c, k in iv:
        if lo <= j - 1 <= hi and best[lo] + c < best[j]: best[j] = best[lo] + c; how[j] = (lo, k, c)
j = N; chosen = []
if best[N] >= INF: print('not coverable: first gap at needed site', next(j for j in range(1, N + 1) if best[j] >= INF)); sys.exit()
while j > 0:
    lo, k, c = how[j]; chosen.append((k, c)); j = lo
print('needed sites', N, 'windows', len(iv), 'min total lower-bound cost', best[N])
for k, c in chosen[::-1]: print(' ', k, 'cost>=', c, 'support', opts[k][2], 'deg', opts[k][3], 'sites', len(opts[k][4]))
