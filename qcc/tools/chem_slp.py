# own code (12-04): sequential LP refit of the chemistry weights (w, W) with the angle words held fixed
# (the 15 loader circuits are unchanged). Unlike chem_wrefit.py (12-01, projected gradient on the nonzero
# pattern only), the one-norm part of Lambda is put into the LP exactly (split variables), so weights may
# leave or reach zero (the kink), and the zero pattern is free.
#   minimise lambda_eff  s.t.  error_1, error_2 <= target,  E_gap > floor
# each step: LP on the linearised smooth parts + exact |.| terms, inside a box trust region; then a
# Gauss-Newton restoration onto the active constraints; accept only if the true lambda_eff drops.
# usage: python3.13 -I chem_slp.py <host dir> <submission.npz> <out.npz> [iters] [minutes]
import sys, os, time, numpy as np
from scipy.optimize import linear_sum_assignment, linprog
from scipy import sparse as sp
H, src, outp = sys.argv[1], sys.argv[2], sys.argv[3]
ITERS = int(sys.argv[4]) if len(sys.argv) > 4 else 30
MINUTES = float(sys.argv[5]) if len(sys.argv) > 5 else 60
sys.path[:0] = [os.path.join(H, 'kickmix'), os.path.join(H, 'verifiers')]
from dfthcsos.verify import load_inputs
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
T0 = time.time()
inp = load_inputs(src); P = dict(np.load(src))
words, edges = P['angle_words'], P['tree_edges']; brot = 7
w0, W0, Sm, beta_1 = inp.w, inp.W, inp.S, inp.beta_1
ref = inp.ref; oei, tei = np.asarray(ref['oei'], float), np.asarray(ref['tei'], float)
ecore, eta, eup = float(ref['ecore']), int(ref['electrons']), float(inp.energy_upper)
N = oei.shape[0]; R, B, C = w0.shape; K = R * C; nw = w0.size; n = nw + K
u_all = reconstruct_u_vectors(words / (1 << (brot - 1)), edges)
u_all = u_all / np.linalg.norm(u_all, axis=1, keepdims=True)
v = u_all[:N]; U = u_all[N:].reshape(R, B, N)
h1_thc = oei - 0.5 * np.einsum('prrq->pq', tei)
A = h1_thc - 0.5 * eta * Sm + beta_1 * np.eye(N)
Tt = tei.copy(); dg = np.arange(N)
Tt[:, :, dg, dg] += 0.5 * Sm[:, :, None]; Tt[dg, dg, :, :] += 0.5 * Sm[None, :, :]
Tt = Tt.reshape(N * N, N * N); del tei
UU = np.einsum('rbp,rbq->rbpq', U, U).reshape(R, B, N * N)
FLOOR = 3.914898
TGT = 0.0199999999
EGM = float(os.environ.get("EGM", "1e-10"))
KINK_TOL = float(os.environ.get('KINK_TOL', '1e-6'))

def unflat(x): return x[:nw].reshape(R, B, C), x[nw:].reshape(R, C)

def evaluate(x, grad=True):
    w, W = unflat(x)
    Xf = np.einsum('rbc,rbm->rcm', w, UU).reshape(K, N * N)
    G = Xf.T @ Xf; G -= Tt
    e2 = float(np.sqrt(np.sum(G * G)))
    Xs = Xf.reshape(R, C, N, N)
    h1p = A - np.einsum('rc,rcpq->pq', W, Xs)
    lam, E = np.linalg.eigh(h1p)
    lam_h1 = float(np.sum(np.abs(lam)))
    a = np.sum(np.abs(w), axis=1); b = W + np.sum(w, axis=1)
    lam_h2 = float(0.25 * np.sum((a + np.abs(b)) ** 2))
    Lam = lam_h1 + lam_h2
    Egap = float(eup - ecore + eta * beta_1 + lam_h1 - np.sum(lam) + 0.5 * np.sum(W ** 2))
    ov = np.abs(v @ E); ri, ci = linear_sum_assignment(-ov)
    m = np.empty(N, int); m[ri] = ci
    F = np.einsum('j,jp,jq->pq', lam[m], v, v) - h1p
    e1 = float(np.sqrt(np.sum(F * F)))
    rad = Egap * (2 * Lam - Egap)
    leff = float(np.sqrt(rad)) if rad > 0 else np.inf
    o = dict(e1=e1, e2=e2, Lam=Lam, Egap=Egap, leff=leff, a=a, b=b, lam=lam)
    if not grad: return o
    kink = np.abs(lam) < KINK_TOL                   # eigenvalues sitting at 0: put |lambda_k| into the LP exactly
    Pm = (E * (np.sign(lam) * ~kink)) @ E.T         # sum |lambda_j| over the smooth ones
    q = np.einsum('jp,pq,jq->j', v, F, v); Em = E[:, m]
    g_e1_h = ((Em * q) @ Em.T - F) / e1
    def chain_h(gh):
        gX = -(W.reshape(K, 1) * gh.reshape(1, N * N))
        gW = -np.einsum('rcm,m->rc', Xs.reshape(R, C, N * N), gh.reshape(-1))
        return gX, gW
    to_w = lambda gX: np.einsum('rcm,rbm->rbc', gX.reshape(R, C, N * N), UU)
    flat = lambda gw, gW: np.concatenate([gw.ravel(), gW.ravel()])
    gX, gW = chain_h(Pm); o['g_lh1'] = flat(to_w(gX), gW)                       # smooth: sum |lambda_j|
    Pe = Pm - (E * (~kink)) @ E.T                   # (|lambda| - lambda) over the smooth ones
    gX, gW = chain_h(Pe); o['g_eg'] = flat(to_w(gX), gW + W)                     # E_gap (smooth part)
    o['kink'] = []
    for k in np.flatnonzero(kink):
        gX, gW = chain_h(np.outer(E[:, k], E[:, k])); o['kink'].append((float(lam[k]), flat(to_w(gX), gW)))
    gX, gW = chain_h(g_e1_h); o['g_e1'] = flat(to_w(gX), gW)
    o['g_e2'] = flat(to_w((2.0 / e2) * (Xf @ G)), np.zeros_like(W))
    return o

def restore(x, it=int(os.environ.get('RIT', '60'))):
    """damped Gauss-Newton onto the violated (or active) constraints; a step is kept only if the largest violation
    drops (12-10: the undamped 6-step version could not bring words changed by loader_wreal.py back to e1 <= 0.02)."""
    o = evaluate(x)
    for _ in range(it):
        vt = np.array([o['e1'] - TGT, o['e2'] - TGT, (FLOOR + 1e-7) - o['Egap']])
        if not np.any(vt > 0): return x, o
        Gt = np.stack([o['g_e1'], o['g_e2'], -o['g_eg']]); act = vt > -1e-11
        Ga = Gt[act]; step = Ga.T @ np.linalg.solve(Ga @ Ga.T, vt[act] + 2e-12)
        mv = vt.max(); done = False
        for s_ in (1.0, 0.5, 0.25, 0.1, 0.03):
            on = evaluate(x - s_ * step)
            if max(on['e1'] - TGT, on['e2'] - TGT, (FLOOR + 1e-7) - on['Egap']) < mv: x, o, done = x - s_ * step, on, True; break
        if not done: break
    return x, o

# Δb_rc = dW_rc + sum_b dw_rbc
rows = np.repeat(np.arange(K), B); idx_w = np.arange(nw).reshape(R, B, C).transpose(0, 2, 1).reshape(K, B).ravel()
Db = (sp.csr_matrix((np.ones(K * B), (rows, idx_w)), shape=(K, n)) + sp.csr_matrix((np.ones(K), (np.arange(K), nw + np.arange(K))), shape=(K, n))).tocsr()

def lp_step(x, o, delta):
    """LP in scaled steps u = d / delta in [-1, 1] (all LP numbers O(1): HiGHS tolerances are 1e-7).
    |w + d| is linear (sign(w) d) where |w| > delta; only near-zero entries get split variables."""
    w, W = unflat(x); w = w.ravel(); b = o['b'].ravel(); s = 0.5 * (o['a'] + np.abs(o['b'])).ravel()
    cL = o['Egap'] / o['leff']; cE = (o['Lam'] - o['Egap']) / o['leff']
    sw = np.repeat(s.reshape(R, 1, C), B, axis=1).ravel()
    kg = sum((gk for _, gk in o['kink']), np.zeros(n)); nk = len(o['kink'])
    c_d = cL * o['g_lh1'] + cE * o['g_eg'] - cE * kg
    smw = np.abs(w) <= delta; smb = np.abs(b) <= delta
    c_d[:nw][~smw] += cL * sw[~smw] * np.sign(w[~smw])
    Dbig = sp.diags((~smb) * np.sign(b)) @ Db
    c_d += cL * np.asarray((sp.diags(s) @ Dbig).sum(axis=0)).ravel()
    iw = np.flatnonzero(smw); ib = np.flatnonzero(smb); mw, mb = len(iw), len(ib)
    nv = n + mw + mb + nk
    c = np.concatenate([c_d * delta, cL * sw[iw] * delta, cL * s[ib] * delta, np.full(nk, (cL + cE) * delta)])
    Sw = sp.csr_matrix((np.ones(mw), (np.arange(mw), iw)), shape=(mw, n)); Sb = Db[ib]
    def blk(Ad, j, sign):   # rows Ad.u - tau_j (aux block j) <= rhs
        offs = [n, n + mw, n + mw + mb][j]; m = Ad.shape[0]
        T = sp.csr_matrix((-np.ones(m), (np.arange(m), offs + np.arange(m))), shape=(m, nv))
        return sp.hstack([sign * Ad, sp.csr_matrix((m, nv - n))]) + T
    rows_k = [sp.hstack([sp.csr_matrix(sg * gk[None]), sp.csr_matrix((1, mw + mb)), sp.csr_matrix(-np.eye(nk)[jj][None])])
              for jj, (lk, gk) in enumerate(o['kink']) for sg in (1, -1)]
    dense = lambda g, tail: sp.csr_matrix(np.concatenate([g, np.zeros(mw + mb), tail])[None])
    eg_row = -o['g_eg'] + kg
    kink_abs = sum(abs(lk) for lk, _ in o['kink'])
    A_ub = sp.vstack([blk(Sw, 0, 1), blk(Sw, 0, -1), blk(Sb, 1, 1), blk(Sb, 1, -1),
                      dense(o['g_e1'], np.zeros(nk)), dense(o['g_e2'], np.zeros(nk)), dense(eg_row, -np.ones(nk))] + rows_k, format='csr')
    b_ub = np.concatenate([-w[iw], w[iw], -b[ib], b[ib]]) / delta
    b_ub = np.concatenate([b_ub, [(TGT - o['e1'] - 1e-11) / delta, (TGT - o['e2'] - 1e-11) / delta,
                                  (o["Egap"] - kink_abs - FLOOR - EGM) / delta]
                           + [v_ / delta for lk, _ in o['kink'] for v_ in (-lk, lk)]])
    bounds = [(-1, 1)] * n + [(0, None)] * (mw + mb + nk)
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    if r.status != 0: return None, None
    const = cL * (sw[iw] @ np.abs(w[iw]) + s[ib] @ np.abs(b[ib])) + (cL + cE) * kink_abs
    return r.x[:n] * delta, float(r.fun - const)

x = np.concatenate([w0.ravel(), W0.ravel()])
t = time.time(); o = evaluate(x)
print(f"base leff={o['leff']:.9f} e1={o['e1']:.12f} e2={o['e2']:.12f} Egap={o['Egap']:.9f} Lam={o['Lam']:.6f} zeros={int((x[:nw]==0).sum())} ({time.time()-t:.1f}s)", flush=True)
print('smallest |lambda_j|', np.sort(np.abs(o['lam']))[:6], 'negatives', int((o['lam'] < 0).sum()), flush=True)
rng = np.random.default_rng(0); dr = rng.standard_normal(n) * 1e-8 * (x != 0)
o2 = evaluate(x + dr, grad=False)
print('fd e1', o2['e1'] - o['e1'], o['g_e1'] @ dr, ' e2', o2['e2'] - o['e2'], o['g_e2'] @ dr, ' Egap', o2['Egap'] - o['Egap'], o['g_eg'] @ dr, flush=True)
if o['e1'] > 0.02 or o['e2'] > 0.02:
    x, o = restore(x); print('restored base', o['leff'], o['e1'], o['e2'], flush=True)
best = (o["leff"], x.copy()); delta = float(os.environ.get("DELTA0", "2e-6"))
for it in range(ITERS):
    if time.time() - T0 > MINUTES * 60: break
    t = time.time(); d, pred = lp_step(x, o, delta)
    if d is None: print(it, 'LP failed', delta, flush=True); delta /= 3; continue
    op = evaluate(x + d, grad=False)
    print(f"   pre-restore leff={op['leff']:.9f} e1={op['e1']:.10f} e2={op['e2']:.10f} Egap={op['Egap']:.9f} Lam={op['Lam']:.6f} lam_small={np.sort(np.abs(op['lam']))[:3]}", flush=True)
    xt, ot = restore(x + d)
    ok = ot['e1'] <= 0.02 and ot['e2'] <= 0.02 and ot['Egap'] > FLOOR
    gain = o['leff'] - ot['leff']
    print(f"{it} delta={delta:.2e} pred={pred:.3e} gain={gain:.3e} leff={ot['leff']:.9f} e1={ot['e1']:.12f} e2={ot['e2']:.12f} "
          f"Egap={ot['Egap']:.6f} zeros={int((np.abs(xt[:nw])<1e-15).sum())} ok={ok} ({time.time()-t:.0f}s)", flush=True)
    if ok and gain > 0:
        x, o = xt, ot; delta *= 1.6 if gain > 0.3 * -pred else 1.0
        if o['leff'] < best[0]:
            best = (o['leff'], x.copy()); w, W = unflat(x)
            out = dict(P); out['W'] = w; out['H2_I'] = W + np.sum(w, axis=1); np.savez(outp, **out)
    else:
        delta /= 3
        if delta < 1e-9: break
print('best leff', best[0], 'from', evaluate(np.concatenate([w0.ravel(), W0.ravel()]), grad=False)['leff'])
