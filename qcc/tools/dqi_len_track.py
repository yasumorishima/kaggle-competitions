"""Find qubits that hold a function of the Berlekamp-Massey length L_n (after step n) over passing lanes, at each
snapshot of dqi_stage_snap.py, and report the first step n at which a failing lane breaks such a qubit (our analysis code).
Also prints the BM trajectory (L_n and the discrepancy d_n) of each failing lane next to the passing lanes' range.
usage: python dqi_len_track.py <snap.pkl> <host dir>"""
import os, sys, pickle
import numpy as np
D = pickle.load(open(sys.argv[1], 'rb')); H = sys.argv[2]
sys.path[:0] = [os.path.join(H, 'kickmix'), os.path.join(H, 'verifiers', 'dqi')]
import kickmix as km
import verify_submission_dqi as V
spec = V.ProblemSpecDQI.benchmark_instance(); T = V.FieldTables(km.GF2Field(spec.degree))
LOG = T.log.astype(np.int64); EXP = T.antilog.astype(np.int64); ORD = int(T.order)
def mul(a, b): return 0 if a == 0 or b == 0 else int(EXP[(LOG[a] + LOG[b]) % ORD])
def inv(a): return int(EXP[(-LOG[a]) % ORD])
def traj(S):
    C = [1]; B = [1]; L = 0; m = 1; b = 1; Ls = []; ds = []
    for n in range(len(S)):
        d = S[n]
        for i in range(1, L + 1):
            if i < len(C): d ^= mul(C[i], S[n - i])
        ds.append(d)
        if d:
            coef = mul(d, inv(b)); Tt = C[:]
            C = C + [0] * (len(B) + m - len(C))
            for i, x in enumerate(B): C[i + m] ^= mul(coef, x)
            if 2 * L <= n: L = n + 1 - L; B = Tt; b = d; m = 1
            else: m += 1
        else: m += 1
        Ls.append(L)
    return Ls, ds
lanes = D['lanes']; NL = len(lanes); P = range(3, NL)
TR = [traj([int(x) for x in l[1]]) for l in lanes]
for f in range(3):
    Ls, ds = TR[f]
    zeros = [n for n, d in enumerate(ds) if d == 0]
    print(f'fail lane {f}: final L {Ls[-1]}, steps with d=0 {zeros}, L_n {Ls}')
pz = [sum(1 for d in TR[l][1] if d == 0) for l in P]
print('passing lanes: number of d=0 steps', sorted(pz))
for t in sorted(D['snaps']):
    q = D['snaps'][t]; found = []
    for qq, v in q.items():
        pv = [(v >> l) & 1 for l in P]
        if all(x == pv[0] for x in pv): continue
        for n in range(len(TR[0][0])):
            mp = {}; ok = True
            for l, bit in zip(P, pv):
                if mp.setdefault(TR[l][0][n], bit) != bit: ok = False; break
            if ok and len(mp) > 1:
                br = [f for f in range(3) if TR[f][0][n] in mp and mp[TR[f][0][n]] != (v >> f) & 1]
                found.append((n, qq, br)); break
    if found:
        print(f'op {t}: {len(found)} qubits hold f(L_n); steps n {sorted(set(n for n, _, _ in found))[:12]}; broken by fail lanes',
              sorted(set((n, tuple(br)) for n, _, br in found if br))[:10], flush=True)
