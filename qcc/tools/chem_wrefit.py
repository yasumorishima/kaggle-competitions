# own code: refit only the chemistry weights (w, W) with the angle words held fixed (circuits unchanged),
# minimising lambda_eff subject to error_1, error_2 <= 20 mHa and E_gap > floor. Projected gradient + restoration.
import sys, os, numpy as np, time
from scipy.optimize import linear_sum_assignment
H, base, outp = sys.argv[1], sys.argv[2], sys.argv[3]
ITERS = int(sys.argv[4]) if len(sys.argv) > 4 else 20
sys.path[:0] = [os.path.join(H, 'kickmix'), os.path.join(H, 'verifiers')]
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
d = np.load(base)
words, edges, brot = d['words'], d['edges'], int(d['brot'])
w0, W0, Sm, beta_1 = d['w'], d['W'], d['S'], float(d['beta_1'])
oei, tei, ecore, eta, eup = d['oei'], d['tei'], float(d['ecore']), int(d['electrons']), float(d['eup'])
N = oei.shape[0]; R, B, C = w0.shape; K = R * C
u_all = reconstruct_u_vectors(words / (1 << (brot - 1)), edges)
u_all = u_all / np.linalg.norm(u_all, axis=1, keepdims=True)
v = u_all[:N]; U = u_all[N:].reshape(R, B, N)
h1_thc = oei - 0.5 * np.einsum('prrq->pq', tei)
A = h1_thc - 0.5 * eta * Sm + beta_1 * np.eye(N)
Tt = tei.copy(); dg = np.arange(N)
Tt[:, :, dg, dg] += 0.5 * Sm[:, :, None]; Tt[dg, dg, :, :] += 0.5 * Sm[None, :, :]
Tt = Tt.reshape(N * N, N * N)
UU = np.einsum('rbp,rbq->rbpq', U, U).reshape(R, B, N * N)   # u u^T per (r, b)
FLOOR = 3.914898

def evaluate(w, W, grad=True):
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
    leff = float(np.sqrt(Egap * (2 * Lam - Egap)))
    out = dict(e1=e1, e2=e2, Lam=Lam, Egap=Egap, leff=leff)
    if not grad: return out
    P = (E * np.sign(lam)) @ E.T
    # gradients wrt h1p (matrices), then chain to (X, W)
    g_lamh1_h = P
    g_egap_h = P - np.eye(N)
    q = np.einsum('jp,pq,jq->j', v, F, v)
    Em = E[:, m]
    g_e1_h = ((Em * q) @ Em.T - F) / e1
    def chain_h(gh):   # d/dX (K, N*N) and d/dW (R, C) of a function of h1p with gradient gh
        gX = -(W.reshape(K, 1) * gh.reshape(1, N * N))
        gW = -np.einsum('rcm,m->rc', Xs.reshape(R, C, N * N), gh.reshape(-1))
        return gX, gW
    def to_w(gX):      # d/dw from d/dX
        return np.einsum('rcm,rbm->rbc', gX.reshape(R, C, N * N), UU)
    sa = np.sign(w); sb = np.sign(b)
    gl2_w = 0.5 * (a + np.abs(b))[:, None, :] * (sa + sb[:, None, :])
    gl2_W = 0.5 * (a + np.abs(b)) * sb
    gX, gW = chain_h(g_lamh1_h); gLam_w = to_w(gX) + gl2_w; gLam_W = gW + gl2_W
    gX, gW = chain_h(g_egap_h); gEg_w = to_w(gX); gEg_W = gW + W
    gX, gW = chain_h(g_e1_h); ge1_w = to_w(gX); ge1_W = gW
    ge2_X = (2.0 / e2) * (Xf @ G); ge2_w = to_w(ge2_X); ge2_W = np.zeros_like(W)
    # lambda_eff = sqrt(Egap (2 Lam - Egap)); d leff = [(2Lam - 2Egap) dEgap + 2 Egap dLam] / (2 leff)
    cL = Egap / leff; cE = (Lam - Egap) / leff
    gle_w = cL * gLam_w + cE * gEg_w; gle_W = cL * gLam_W + cE * gEg_W
    flat = lambda gw, gW: np.concatenate([gw.ravel(), gW.ravel()])
    out['g'] = {k: vv * MASK for k, vv in dict(leff=flat(gle_w, gle_W), e1=flat(ge1_w, ge1_W), e2=flat(ge2_w, ge2_W), negEgap=-flat(gEg_w, gEg_W)).items()}
    return out

nW = w0.size
MASK = np.concatenate([(w0 != 0).ravel(), np.ones(W0.size, bool)]).astype(float)
print('free vars', int(MASK.sum()))
def unflat(x): return x[:nW].reshape(R, B, C), x[nW:].reshape(R, C)
x = np.concatenate([w0.ravel(), W0.ravel()])
t = time.time(); o = evaluate(*unflat(x)); print('base', {k: o[k] for k in ('e1', 'e2', 'Lam', 'Egap', 'leff')}, f'{time.time()-t:.1f}s', flush=True)
# finite-difference check of the gradients along a random direction
rng = np.random.default_rng(0); dr = rng.standard_normal(x.size) * 1e-7
o2 = evaluate(*unflat(x + dr), grad=False)
for k, kk in (('leff', 'leff'), ('e1', 'e1'), ('e2', 'e2')):
    print('fd', k, (o2[kk] - o[kk]), float(o['g'][k] @ dr))
print('fd Egap', o2['Egap'] - o['Egap'], float(-o['g']['negEgap'] @ dr), flush=True)
TGT = dict(e1=0.0199999, e2=0.0199999)
best = (o['leff'], x.copy())
for it in range(ITERS):
    g = o['g']
    cons = [('e1', g['e1'], o['e1'] - TGT['e1']), ('e2', g['e2'], o['e2'] - TGT['e2']), ('negEgap', g['negEgap'], (FLOOR + 2e-9) - o['Egap'])]
    Gm = np.stack([c[1] for c in cons]); viol = np.array([c[2] for c in cons])
    M = Gm @ Gm.T
    g0 = g['leff']
    dproj = -(g0 - Gm.T @ np.linalg.solve(M, Gm @ g0))
    pred = float(g0 @ dproj)   # first-order change of leff per unit step
    # restoration to the boundary (all three active) at the trial point
    best_step = None
    for s in [1.0, 0.3, 0.1, 0.03, 0.01, 3e-3, 1e-3, 3e-4]:
        alpha = s * 1e-3 * o['leff'] / max(1e-30, -pred)  # aim for 0.1% * s change
        xt = x + alpha * dproj
        for rr in range(4):
            ot = evaluate(*unflat(xt))
            gt = ot['g']; Gt = np.stack([gt['e1'], gt['e2'], gt['negEgap']])
            vt = np.array([ot['e1'] - TGT['e1'], ot['e2'] - TGT['e2'], (FLOOR + 2e-9) - ot['Egap']])
            if np.all(vt <= 0) and np.all(vt > -1e-8): break
            xt = xt - Gt.T @ np.linalg.solve(Gt @ Gt.T, vt)
        ot = evaluate(*unflat(xt))
        print('   s', s, 'alpha', alpha, 'leff', ot['leff'], 'e1', ot['e1'], 'e2', ot['e2'], 'Egap', ot['Egap'], flush=True)
        ok = ot['e1'] <= 0.02 and ot['e2'] <= 0.02 and ot['Egap'] > FLOOR
        if ok and ot['leff'] < o['leff']:
            best_step = (s, xt, ot); break
    if best_step is None:
        print(it, 'no improving step; pred', pred, flush=True); break
    s, x, o = best_step
    print(it, f"s={s} leff={o['leff']:.9f} e1={o['e1']:.10f} e2={o['e2']:.10f} Egap={o['Egap']:.9f} Lam={o['Lam']:.6f} pred={pred:.3e}", flush=True)
    if o['leff'] < best[0]: best = (o['leff'], x.copy())
    w, W = unflat(best[1]); np.savez(outp, w=w, W=W, leff=best[0])
print('best leff', best[0])
