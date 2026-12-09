"""Scan pebbling windows of invsqrt (own code, 12-09): for each idle window (q, a, b) covering >= MINS 36-live sites,
at a few recompute times r between the window's last site and b, find a minimal support of q among the other live
qubits and the lowest fitting GF(2) degree. usage: inv_wscan.py in.kmx live.pkl MINS nsample out.pkl"""
import sys, pickle, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
import inv_fsupport as F, inv_fanf as A
kmx, livep, mins, ns, outp = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
only = set(int(v) for v in sys.argv[6].split(',')) if len(sys.argv) > 6 else None   # site start times to cover
d = pickle.load(open(livep, 'rb')); cnt = d['cnt']; ops = d['ops']
m = cnt == 36; idx = np.flatnonzero(np.diff(np.concatenate([[0], m.astype(int), [0]]))); segs = list(zip(idx[::2], idx[1::2]))
touch = {q: [i for i, (o, Aa, c) in enumerate(ops) if f'q{q}' in Aa] for q in range(36)}
W = []
for q in range(36):
    t = touch[q]
    for a, b in zip(t, t[1:]):
        ins = [k for k, (s, e) in enumerate(segs) if a < s and e <= b]
        if len(ins) >= mins and (only is None or any(int(segs[k][0]) in only for k in ins)): W.append((q, a, b, ins))
jobs = []
for q, a, b, ins in W:
    last = segs[ins[-1]][1]
    rs = sorted(set([last, b])) if only is not None else sorted(set([last, (last + b) // 2, b]))
    jobs += [(q, a, b, r) for r in rs]
print('windows', len(W), 'jobs', len(jobs), flush=True)
res = []
alltimes = sorted(set(r for *_, r in jobs))
for c0 in range(0, len(alltimes), 250):
  chunk = set(alltimes[c0:c0 + 250])
  snaps = F.snapshots(kmx, sorted(chunk), ns)
  for q, a, b, r in [j for j in jobs if j[3] in chunk]:
    st = snaps[r]; best = None
    if st[q].any():
        live = [k for k in range(36) if k != q and st[k].any()]
        for order in (live, live[::-1], [k for k in live if k >= 22] + [k for k in live if k < 22]):
            S = F.minsupport(st, q, order)
            if S is None: break
            if best is None or len(S) < len(best): best = S
    deg = None
    if best is not None and len(best) <= 12:
        deg, anf = A.fit(A.table(st, q, best), len(best), 6)
    res.append((q, a, b, r, int(cnt[r]), best, deg))
    print(q, a, b, r, 'cnt', cnt[r], 'support', None if best is None else len(best), best if best is not None and len(best) <= 12 else '', 'deg', deg, flush=True)
  del snaps
pickle.dump((W, res), open(outp, 'wb'))
