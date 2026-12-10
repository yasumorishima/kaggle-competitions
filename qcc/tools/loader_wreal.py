# own code (12-10, kaggle-notes #42): realise the word changes of a type-B loader solution from loader_wsynth.py
# (cheap rows of the free banks; loader k's delta at row r changes by D, i.e. batches k..14 of row r XOR D) and pick,
# per bank, the realisation with the least error_1 increase (h1' fixed: only one-body rows change).
#   * Word bits 5 and 6 are forbidden: every later loader reads b5/b6 (b5^b6 is the static feature that gives the
#     nonlinear low functions; checked 12-10 by flipping one bit of row 7 in batches 1..14 -> loaders 2..14 fail for
#     b5/b6, only loader 1 fails for b0..b4).
#   * The solution set per row is affine (W (delta (x) e) = W R_b, 20 eqs in 30 Z-coordinates, minus 10 for b5/b6
#     -> 2^5 = 32 choices); all are scored with the verifier's error_1 formula (eigenvector matching).
# usage (python3.13, host dir in $QCC_HOST; LOADER_MPARITY as in loader_wsynth.py):
#   python3.13 -I loader_wreal.py score <submission.npz> <out.pkl> <found.pkl ...>      per-bank best rows, combined de1
#   python3.13 -I loader_wreal.py apply <submission.npz> <out.npz> <score.pkl>:<found.pkl> ...  npz with the new words
# results (12-10, maoxin123 v4 loaders + atakanaldemir npz = c12b): with all 16 cheap rows de1 = 2,300-2,700e-6 (banks
#   3/5 cost 570-730e-6 each); with cheap rows 7,14,23,39,55,62,71 only (|lambda| <= 0.0028) k1 95 is still found and
#   de1 = 481e-6 (k1), 288e-6 (k5). chem_slp.py (damped restore) brings k1's 481e-6 back to error_1 <= 0.02 for
#   lambda_eff +699 uHa (break-even 7,300 uHa per CCX).
import sys, os, pickle, itertools, numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loader_wsynth as ws
H = os.environ.get('QCC_HOST', '/tmp/claude-0/-home-user-kaggle-competitions/e14dc4c1-b1cc-5b07-bb7b-e4b5776308f1/scratchpad/qcc/host')
FORB = {5, 6}
class E1:
    def __init__(s, npz):
        sys.path[:0] = [os.path.join(H, 'kickmix'), os.path.join(H, 'verifiers')]
        from dfthcsos.verify import load_inputs
        from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
        s.rec = reconstruct_u_vectors
        inp = load_inputs(npz); P = np.load(npz); s.words = P['angle_words']; s.edges = P['tree_edges']
        w, W, Sm, beta_1 = inp.w, inp.W, inp.S, inp.beta_1; ref = inp.ref
        oei, tei = np.asarray(ref['oei'], float), np.asarray(ref['tei'], float); eta = int(ref['electrons'])
        N = oei.shape[0]; s.N = N; R, B, C = w.shape
        u = s.vrows(s.words); U = u[N:].reshape(R, B, N)
        X = np.einsum('rbc,rbp,rbq->rcpq', w, U, U)
        A = oei - 0.5 * np.einsum('prrq->pq', tei) - 0.5 * eta * Sm + beta_1 * np.eye(N)
        s.h1p = A - np.einsum('rc,rcpq->pq', W, X); s.lam, s.E = np.linalg.eigh(s.h1p); s.v = u[:N].copy()
    def vrows(s, wr):
        u = s.rec(wr / 64, s.edges); return u / np.linalg.norm(u, axis=1, keepdims=True)
    def e1(s, v):
        ov = np.abs(v @ s.E); ri, ci = linear_sum_assignment(-ov); m = np.empty(s.N, int); m[ri] = ci
        F = np.einsum('j,jp,jq->pq', s.lam[m], v, v) - s.h1p; return float(np.sqrt(np.sum(F * F)))
def affine(fbm, Wr, b, e):
    rhs = (Wr @ fbm.Rb[b]) % 2; M = fbm.colmat(Wr, e)
    extra = [np.array([(ws.ZB[i] >> p) & 1 for i in range(ws.NZ)], np.uint8) for p in range(35) if p % 7 in FORB]
    M = np.concatenate([M, np.array(extra)]); r = np.concatenate([rhs, np.zeros(len(extra), np.uint8)])
    R_, piv = ws.rref(np.concatenate([M, r[:, None]], 1))
    if M.shape[1] in piv: return []
    d = np.zeros(M.shape[1], np.uint8)
    for i, p in enumerate(piv): d[p] = R_[i, -1]
    N = ws.null(M); out = []
    for y in range(1 << len(N)):
        dz = d.copy()
        for t in range(len(N)):
            if y >> t & 1: dz ^= N[t]
        D = 0
        for i in range(ws.NZ):
            if dz[i]: D ^= ws.ZB[i]
        out.append(D)
    return out
def rowwords(w, k, r, D, J=5):
    x = w[r].copy(); nb = w.shape[1] // J
    for j in range(J):
        m = sum(((D >> (7 * j + i)) & 1) << i for i in range(7))
        for kk in range(k, nb): x[J * kk + j] ^= m
    return x
def best_rows(ev, fbm, Wr, k):
    base = ev.e1(ev.v); out = []
    for b, Es in sorted(fbm.E.items()):
        if not ((Wr @ fbm.Rb[b]) % 2).any(): continue
        cands = []
        for e in Es:
            r = 8 * b + e.bit_length(); sols = affine(fbm, Wr, b, e)
            if not sols: continue
            V = ev.vrows(np.array([rowwords(ev.words, k, r, D) for D in sols]))
            for D, vr in zip(sols, V):
                v = ev.v.copy(); v[r] = vr; cands.append((ev.e1(v) - base, r, D))
        if not cands: return None
        cands.sort(key=lambda t: t[0]); out.append((b, cands[0], len(cands)))
    return out
if __name__ == '__main__':
    mode, src, outp = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode == 'score':
        ev = E1(src); res = {}
        for f in sys.argv[4:]:
            T = pickle.load(open(f, 'rb')); key, planes, Wr, S = T[:4]; rows = T[4] if len(T) > 4 else ws.CHEAP
            fbm = ws.FB(key, rows); k = key[2]; br = best_rows(ev, fbm, Wr, k)
            if br is None: print(f, 'unrealizable without b5/b6'); continue
            w2 = ev.words.copy()
            for b, (de, r, D), nc in br: w2[r] = rowwords(w2, k, r, D)
            tot = ev.e1(ev.vrows(w2[:ev.N])) - ev.e1(ev.v)
            print(os.path.basename(f), 'k', k, [(b, r, round(de * 1e6, 1)) for b, (de, r, D), nc in br], 'combined de1 1e-6', round(tot * 1e6, 1), flush=True)
            res[f] = (k, [(b, r, D) for b, (de, r, D), nc in br], tot)
        pickle.dump(res, open(outp, 'wb'))
    elif mode == 'apply':
        P = dict(np.load(src)); w = P['angle_words'].copy()
        for spec in sys.argv[4:]:
            sc, f = spec.split(':'); k, rows, tot = pickle.load(open(sc, 'rb'))[f]
            for b, r, D in rows: w[r] = rowwords(w, k, r, D)
            print(f, k, [(r, hex(D)) for b, r, D in rows], 'de1', tot)
        P['angle_words'] = w; np.savez(outp, **P)
