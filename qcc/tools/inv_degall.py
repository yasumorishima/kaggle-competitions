"""Rigorous-ish lower bound for pebbling costs (own code, 12-09): at each scanned (q, window, r), is q affine / quadratic
in ALL other live qubits (sampled lanes)? Any representation is a polynomial in those, so not-quadratic => degree >= 3
=> at least 2 ANDs to recompute; quadratic => >= 1 (exact cost rank/2); affine => 0.
usage: inv_degall.py in.kmx nsample out.pkl wscan.pkl [...]"""
import sys, pickle, itertools, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
import inv_fsupport as F, inv_fanf as A
kmx, ns, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
jobs = set()
for p in sys.argv[4:]:
    Wn, res = pickle.load(open(p, 'rb'))
    for q, a, b, r, c, S, deg in res:
        if S is not None: jobs.add((q, a, b, r))
jobs = sorted(jobs, key=lambda j: j[3]); times = sorted(set(j[3] for j in jobs))
print('jobs', len(jobs), flush=True)
out = {}; rng = np.random.default_rng(3)
for c0 in range(0, len(times), 200):
    chunk = set(times[c0:c0 + 200]); snaps = F.snapshots(kmx, sorted(chunk), ns)
    for q, a, b, r in [j for j in jobs if j[3] in chunk]:
        st = snaps[r]; live = [k for k in range(36) if k != q and st[k].any() and not st[k].all()]
        sub = rng.choice(st.shape[1], min(st.shape[1], 2500), replace=False)
        X = st[live][:, sub].astype(np.uint8); y = st[q][sub].astype(np.uint8)
        lin = np.vstack([np.ones(len(sub), np.uint8), X]).T
        if A.gf2solve(lin, y) is not None: lbv = ('affine', 0)
        else:
            P = np.array([X[i] & X[j] for i, j in itertools.combinations(range(len(live)), 2)], np.uint8).T
            sol = A.gf2solve(np.hstack([lin, P]), y)
            if sol is None: lbv = ('deg3+', 2)
            else:
                B = np.zeros((len(live), len(live)), np.uint8)
                for (i, j), s in zip(itertools.combinations(range(len(live)), 2), sol[lin.shape[1]:]):
                    if s: B[i, j] = B[j, i] = 1
                import inv_mcub as M
                lbv = ('quad', max(1, M.gf2rank(B) // 2))   # rank/2 of this particular fit (an upper bound for the quadratic's cost)
        out[(q, a, b, r)] = lbv
        print(q, a, b, r, 'lb', lbv, flush=True)
    del snaps
pickle.dump(out, open(outp, 'wb'))
