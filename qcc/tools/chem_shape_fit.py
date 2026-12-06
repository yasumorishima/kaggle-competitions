# own code: continuous DF-THC refit for a new shape (R, B, C), warm-started from a fitted table.
# minimise lambda_eff subject to error_2 <= tau and E_gap > floor (penalty + L-BFGS), JAX float64.
import os, sys, time, json, argparse
os.environ.setdefault('XLA_FLAGS', '--xla_cpu_multi_thread_eigen=true')
import numpy as np
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from scipy.optimize import minimize

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True)        # npz with words/edges/brot/w/W/S/beta_1/oei/tei/ecore/electrons/eup
ap.add_argument('--init', default=None)         # optional npz with U, w, W (continuous) to start from
ap.add_argument('--R', type=int); ap.add_argument('--B', type=int); ap.add_argument('--C', type=int)
ap.add_argument('--tau', type=float, default=0.02)
ap.add_argument('--rho', type=float, default=3e3)
ap.add_argument('--iters', type=int, default=500)
ap.add_argument('--fixU', action='store_true')
ap.add_argument('--e2only', action='store_true')
ap.add_argument('--e1', action='store_true')
ap.add_argument('--noise', type=float, default=0.0)
ap.add_argument('--droplast', action='store_true')  # R<R0: drop the last groups (addresses of the rest unchanged, loaders reusable)   # also constrain error_1 with the base's one-body rows held fixed
ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()

d = np.load(a.base)
oei, tei = d['oei'].astype(np.float64), d['tei'].astype(np.float64)
Sm, beta_1 = d['S'].astype(np.float64), float(d['beta_1'])
ecore, eta, eup = float(d['ecore']), int(d['electrons']), float(d['eup'])
N = oei.shape[0]
FLOOR = 3.914898
# ---- target tensor, packed symmetric representation
Tt = tei.copy(); dg = np.arange(N)
Tt[:, :, dg, dg] += 0.5 * Sm[:, :, None]; Tt[dg, dg, :, :] += 0.5 * Sm[None, :, :]
iu, ju = np.triu_indices(N); Mpk = len(iu)
Tfull = Tt.reshape(N * N, N * N)
cols = iu * N + ju; colsT = ju * N + iu
TP = Tfull[:, cols] + Tfull[:, colsT] * (iu != ju)[None, :]          # Tt P
Mm = TP[cols, :] + TP[colsT, :] * (iu != ju)[:, None]                # P^T Tt P
Dg = np.where(iu == ju, 1.0, 2.0)
TT2 = float(np.sum(Tfull * Tfull)); del TP, Tfull
h1_thc = oei - 0.5 * np.einsum('prrq->pq', tei)
A = h1_thc - 0.5 * eta * Sm + beta_1 * np.eye(N)
const_gap = eup - ecore + eta * beta_1

# ---- initial point
if a.init:
    z = np.load(a.init); U0, w0, W0 = z['U'], z['w'], z['W']
else:
    import importlib.util
    sys.path.insert(0, os.environ['QCC_VER'])
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    brot = int(d['brot'])
    u_all = reconstruct_u_vectors(d['words'] / (1 << (brot - 1)), d['edges'])
    R0, B0, C0 = d['w'].shape
    U0 = u_all[N:].reshape(R0, B0, N); w0 = d['w'].astype(np.float64); W0 = d['W'].astype(np.float64)
R0, B0, C0 = w0.shape
R, B, C = a.R or R0, a.B or B0, a.C or C0
rng = np.random.default_rng(a.seed)
# shape surgery: rho (keep the R with the largest |w| mass), b (keep the B most important per rho), c (keep/add)
if R < R0:
    keep = np.arange(R) if a.droplast else np.sort(np.argsort(-np.abs(w0).sum((1, 2)))[:R]); U0, w0, W0 = U0[keep], w0[keep], W0[keep]
elif R > R0:
    add = R - R0; idx = rng.integers(0, R0, add)
    U0 = np.concatenate([U0, U0[idx] + 0.05 * rng.standard_normal((add, B0, N))])
    w0 = np.concatenate([w0, 1e-3 * rng.standard_normal((add, B0, C0))]); W0 = np.concatenate([W0, 1e-3 * rng.standard_normal((add, C0))])
if B < B0:
    imp = np.abs(w0).sum(2)
    sel = np.sort(np.argsort(-imp, axis=1)[:, :B], axis=1)
    un = U0 / np.linalg.norm(U0, axis=2, keepdims=True)
    Uk = np.take_along_axis(U0, sel[:, :, None], 1); wk = np.take_along_axis(w0, sel[:, :, None], 1).copy()
    # least-squares reprojection: refit w of the kept vectors so each X_rc is reproduced as well as possible (Frobenius, packed with weights)
    iu_, ju_ = np.triu_indices(N); dw = np.sqrt(np.where(iu_ == ju_, 1.0, 2.0))
    for r in range(R):
        Pold = (un[r][:, iu_] * un[r][:, ju_]) * dw                 # (B0, M)
        Xold = w0[r].T @ Pold                                       # (C, M)
        ukn = Uk[r] / np.linalg.norm(Uk[r], axis=1, keepdims=True)
        Pk = (ukn[:, iu_] * ukn[:, ju_]) * dw                       # (B, M)
        sol, *_ = np.linalg.lstsq(Pk.T, Xold.T, rcond=None)         # (B, C)
        wk[r] = sol
    U0, w0 = Uk, wk
elif B > B0:
    add = B - B0
    U0 = np.concatenate([U0, rng.standard_normal((R, add, N))], 1); w0 = np.concatenate([w0, 1e-3 * rng.standard_normal((R, add, w0.shape[2]))], 1)
if C < C0:
    # drop the columns with the smallest contribution |W| + sum|w|
    imp = np.abs(W0) + np.abs(w0).sum(1)
    sel = np.sort(np.argsort(-imp, axis=1)[:, :C], axis=1)
    w0 = np.take_along_axis(w0, sel[:, None, :], 2); W0 = np.take_along_axis(W0, sel, 1)
elif C > C0:
    add = C - C0
    w0 = np.concatenate([w0, 1e-3 * rng.standard_normal((R, B, add))], 2); W0 = np.concatenate([W0, 1e-3 * rng.standard_normal((R, add))], 1)
if a.noise > 0:
    U0 = U0 + a.noise * np.linalg.norm(U0, axis=2, keepdims=True) * rng.standard_normal(U0.shape) / np.sqrt(N)
print('shape', (R, B, C), flush=True)

sys.path.insert(0, os.environ['QCC_VER'])
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors as _ruv
from scipy.optimize import linear_sum_assignment
_ua = _ruv(d['words'] / (1 << (int(d['brot']) - 1)), d['edges']); V1 = _ua[:N] / np.linalg.norm(_ua[:N], axis=1, keepdims=True)
V1j = jnp.asarray(V1)
Mj, Dj, Aj = jnp.asarray(Mm), jnp.asarray(Dg), jnp.asarray(A)
iuj, juj = jnp.asarray(iu), jnp.asarray(ju)
EPS = 1e-12
def sabs(x): return jnp.sqrt(x * x + EPS)

def h1p_of(U, w, W):
    u = U / jnp.linalg.norm(U, axis=2, keepdims=True)
    coef = jnp.einsum('rc,rbc->rb', W, w)
    return Aj - jnp.einsum('rb,rbp,rbq->pq', coef, u, u)
def e1_of(h1p, perm):
    lam, E = jnp.linalg.eigh(h1p)
    F = jnp.einsum('j,jp,jq->pq', lam[perm], V1j, V1j) - h1p
    return jnp.sqrt(jnp.sum(F * F))
def parts(U, w, W):
    u = U / jnp.linalg.norm(U, axis=2, keepdims=True)
    Q = u[:, :, iuj] * u[:, :, juj]                       # (R,B,Mpk)
    Xp = jnp.einsum('rbc,rbm->rcm', w, Q).reshape(R * C, Mpk)
    Gk = (Xp * Dj) @ Xp.T
    e2sq = jnp.sum(Gk * Gk) - 2.0 * jnp.sum(Xp * (Xp @ Mj)) + TT2
    e2 = jnp.sqrt(jnp.maximum(e2sq, 0.0))
    coef = jnp.einsum('rc,rbc->rb', W, w)
    h1p = Aj - jnp.einsum('rb,rbp,rbq->pq', coef, u, u)
    lam = jnp.linalg.eigvalsh(h1p)
    lam_h1 = jnp.sum(sabs(lam))
    lam_h2 = 0.25 * jnp.sum((jnp.sum(sabs(w), axis=1) + sabs(W + jnp.sum(w, axis=1))) ** 2)
    Lam = lam_h1 + lam_h2
    Egap = const_gap + lam_h1 - jnp.sum(lam) + 0.5 * jnp.sum(W * W)
    leff = jnp.sqrt(Egap * (2 * Lam - Egap))
    return e2, Lam, Egap, leff

nU, nw = R * B * N, R * B * C
def unpack(x):
    return x[:nU].reshape(R, B, N), x[nU:nU + nw].reshape(R, B, C), x[nU + nw:].reshape(R, C)
U0f = jnp.asarray(U0)
def loss(x, perm):
    U, w, W = unpack(x)
    if a.fixU: U = U0f
    e2, Lam, Egap, leff = parts(U, w, W)
    e1pen = a.rho * jax.nn.relu(e1_of(h1p_of(U, w, W), perm) / a.tau - 1.0) ** 2 if a.e1 else 0.0
    Fl = FLOOR + 1e-4
    Egc = jnp.maximum(Egap, Fl)
    lc = jnp.sqrt(Egc * (2 * Lam - Egc))
    pen = a.rho * (jax.nn.relu(e2 / a.tau - 1.0) ** 2) + a.rho * jax.nn.relu(Fl - Egap) ** 2
    if a.e2only: return e2 + e1pen
    return lc + pen + e1pen
vg_ = jax.jit(jax.value_and_grad(loss))
h1pj = jax.jit(lambda x: h1p_of(*unpack(x)))
def get_perm(x):
    U, w, W = unpack(x)
    h = np.asarray(h1pj(np.concatenate([np.asarray(U0f).ravel() if a.fixU else np.asarray(U).ravel(), np.asarray(w).ravel(), np.asarray(W).ravel()])))
    lam, E = np.linalg.eigh(h); ri, ci = linear_sum_assignment(-np.abs(V1 @ E)); m = np.empty(N, int); m[ri] = ci; return m
def vg(x): return vg_(x, jnp.asarray(get_perm(x)))
e1j = jax.jit(lambda x, perm: e1_of(h1p_of(*unpack(x)), perm))
def e1now(x):
    if a.fixU:
        x = np.array(x); x[:nU] = np.asarray(U0f).ravel()
    return float(e1j(x, jnp.asarray(get_perm(x))))
pj = jax.jit(lambda x: parts(*unpack(x)))
x0 = np.concatenate([U0.ravel(), w0.ravel(), W0.ravel()])
print('init e1 %.6f' % e1now(x0))
t = time.time(); r0 = [float(v) for v in pj(x0)]; print('init e2 %.6f Lam %.4f Egap %.6f leff %.5f' % tuple(r0), f'{time.time()-t:.1f}s', flush=True)
t = time.time(); vg(x0); print('grad compile+1', f'{time.time()-t:.1f}s', flush=True)
it = [0]
def f(x):
    v, g = vg(x); g = np.array(g)
    if not np.isfinite(float(v)) or not np.all(np.isfinite(g)): return 1e12, np.zeros_like(g)
    if a.fixU: g[:nU] = 0
    return float(v), g
def cb(x):
    it[0] += 1
    if it[0] % 25 == 0:
        r = [float(v) for v in pj(x)]
        print(it[0], 'e2 %.6f Lam %.4f Egap %.6f leff %.5f' % tuple(r), 'e1 %.6f' % e1now(x), f'{time.time()-t0:.0f}s', flush=True)
        U, w, W = unpack(x); np.savez(a.out, U=np.asarray(U), w=np.asarray(w), W=np.asarray(W))
t0 = time.time()
res = minimize(f, x0, jac=True, method='L-BFGS-B', callback=cb, options=dict(maxiter=a.iters, maxcor=30))
r = [float(v) for v in pj(res.x)]
print('final e2 %.6f Lam %.4f Egap %.6f leff %.5f' % tuple(r), 'e1 %.6f' % e1now(res.x), res.message, f'{time.time()-t0:.0f}s', flush=True)
U, w, W = unpack(res.x); np.savez(a.out, U=np.asarray(U), w=np.asarray(w), W=np.asarray(W), e2=r[0], Lam=r[1], Egap=r[2], leff=r[3])
