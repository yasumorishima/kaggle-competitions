"""Dense recompute-time scan for pebbling (own code, 12-09): for idle windows (q, a, b) with >= MINS sites, test at
r = the end of each covered site whether q is affine / quadratic / deg3+ in all other live qubits. A pebble (q, a, r)
then covers the sites inside (a, r). usage: inv_rscan.py in.kmx live.pkl MINS nsample out.pkl"""
import sys, pickle, itertools, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
import inv_fsupport as F, inv_fanf as A, inv_mcub as M
kmx, livep, mins, ns, outp = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
d = pickle.load(open(livep, 'rb')); cnt = d['cnt']; ops = d['ops']
m = cnt == 36; idx = np.flatnonzero(np.diff(np.concatenate([[0], m.astype(int), [0]]))); segs = list(zip(idx[::2], idx[1::2]))
touch = {q: [i for i, (o, Aa, c) in enumerate(ops) if f'q{q}' in Aa] for q in range(36)}
jobs = []
for q in range(36):
    t = touch[q]
    for a, b in zip(t, t[1:]):
        ins = [k for k, (s, e) in enumerate(segs) if a < s and e <= b]
        if len(ins) >= mins: jobs += [(q, a, b, int(segs[k][1])) for k in ins]
times = sorted(set(j[3] for j in jobs)); print('jobs', len(jobs), 'times', len(times), flush=True)
out = {}; rng = np.random.default_rng(5)
def kind(st, q):
    live = [k for k in range(36) if k != q and st[k].any() and not st[k].all()]
    if not st[q].any() or st[q].all(): return ('affine', 0)
    sub = rng.choice(st.shape[1], min(st.shape[1], 2500), replace=False)
    X = st[live][:, sub].astype(np.uint8); y = st[q][sub].astype(np.uint8)
    lin = np.vstack([np.ones(len(sub), np.uint8), X]).T
    if A.gf2solve(lin, y) is not None: return ('affine', 0)
    pairs = list(itertools.combinations(range(len(live)), 2))
    P = np.array([X[i] & X[j] for i, j in pairs], np.uint8).T
    sol = A.gf2solve(np.hstack([lin, P]), y)
    if sol is None: return ('deg3+', 2)
    B = np.zeros((len(live), len(live)), np.uint8)
    for (i, j), s in zip(pairs, sol[lin.shape[1]:]):
        if s: B[i, j] = B[j, i] = 1
    return ('quad', max(1, M.gf2rank(B) // 2))
for c0 in range(0, len(times), 200):
    chunk = set(times[c0:c0 + 200]); snaps = F.snapshots(kmx, sorted(chunk), ns)
    for q, a, b, r in [j for j in jobs if j[3] in chunk]:
        out[(q, a, b, r)] = kind(snaps[r], q)
    del snaps
    print('done', c0 + 200, flush=True)
pickle.dump((segs, out), open(outp, 'wb'))
from collections import Counter; print(Counter(v[0] for v in out.values()))
