# own code (qcc-chem, kaggle-notes #3): THC-shaped (R=1, shared basis) DF-THC fit with mixed-sign weights for the
# QCC chemistry task (FeMoCo N=76), run on the TPU VM's CPU host (JAX CPU backend, float64; the TPU itself is not used
# because float64 eigh is not native on TPU). No public code. Organiser files are read from the competition input only.
# Method: error_2 = ||sum_k x_k x_k^T - T||_F in the full N^2 space through the leading eigenpairs of the packed tensor;
# Hessian-free Gauss-Newton / Levenberg-Marquardt with Jacobi-preconditioned CG; w free in sign (w = v).
# Start: CP3 (INDSCAL-type) decomposition of the leading C eigen-matrices with rank B by ALS, the THC start of
# Lee et al., PRX Quantum 2, 030305 (2021); then GN on error_2 directly.
# Refs: von Burg et al. PRR 3, 033055 (2021); Lee et al. PRX Quantum 2, 030305 (2021); Nocedal & Wright ch. 7.
import os, sys, time, json, glob
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
T0 = time.time(); BUDGET = float(os.environ.get('BUDGET_H', '8.0')) * 3600
OUT = os.environ.get('OUT_DIR', '/kaggle/working')
def log(*s): print('[%7.0fs]' % (time.time() - T0), *s, flush=True)
# ---- shape and steps
SHAPE = tuple(json.loads(os.environ.get('SHAPE', '[1, 600, 330]')))
CPIT = int(os.environ.get('CPIT', '40'))
CG, MU, RANK = 30, 1e-3, 1361
# ---- inputs
comp = os.environ.get('COMP_DIR') or sorted(glob.glob('/kaggle/input/*verifiable-quantum*') + glob.glob('/kaggle/input/*/*verifiable-quantum*'), key=len)[0]
V = os.path.join(comp, 'verifiers'); sys.path.insert(0, V); sys.path.insert(0, os.path.join(comp, 'kickmix'))
from dfthcsos.verify import load_inputs                      # organiser loader (FCIDUMP checksum + float32 rule)
def find(name):
    return os.environ.get('F_' + name.replace('.', '_')) or glob.glob('/kaggle/input/**/' + name, recursive=True)[0]
sub = np.load(os.path.join(comp, 'sample_submission/dfthcsos/submission.npz'))
inp = load_inputs({k: sub[k] for k in ('U', 'W', 'H2_I', 'H1_I', 'Hsym_lower')})
r = inp.ref; N = 76; S = inp.S
tei = np.asarray(r['tei'], np.float64)
iu, ju = np.triu_indices(N); c = np.where(iu == ju, 1.0, np.sqrt(2.0))
Tp = tei.reshape(N * N, N * N)[np.ix_(iu * N + ju, iu * N + ju)]; del tei
dpk = (iu == ju).astype(float); Spk = S[iu, ju]
Tp += 0.5 * np.outer(Spk, dpk) + 0.5 * np.outer(dpk, Spk)
Tt = Tp * c[:, None] * c[None, :]; Tt = 0.5 * (Tt + Tt.T); del Tp
TT2 = float(np.sum(Tt ** 2))
ev, Vp = np.linalg.eigh(Tt); o = np.argsort(-np.abs(ev))[:RANK]; ev, Vp = ev[o], Vp[:, o]
EV0, VP0 = ev.copy(), Vp.copy()
Vf = np.zeros((N, N, RANK)); Vf[iu, ju] = Vp / c[:, None]; Vf[ju, iu] = Vp / c[:, None]
Vr = jnp.asarray(Vf.reshape(N * N, RANK)); evr = jnp.asarray(ev); del Vf, Tt
log('reference ready, |T| %.4f' % np.sqrt(TT2))

def run_fit(U0, w0, steps, lam=0.0, tag=''):
    R, B, C = w0.shape; K = R * C; nU = R * B * N
    def split(p):
        return p[:nU].reshape(R, B, N), p[nU:].reshape(R, B, C)
    def xm(p):
        U, w = split(p); u = U / jnp.linalg.norm(U, axis=-1, keepdims=True)
        return jnp.einsum('rbp,rbc,rbq->rcpq', u, w, u).reshape(K, -1)
    @jax.jit
    def f(p):
        X = xm(p); G = X @ X.T; XV = X @ Vr
        return jnp.sum(G * G) - 2.0 * jnp.sum(evr * XV * XV) + TT2 + jnp.sum(pr(p) ** 2)
    def pr(p):   # one-norm penalty residuals: sum(pr^2) = lam * (1/4) sum_rc (sum_b |w_brc|)^2, the w part of Lambda
        _, w = split(p); return jnp.sqrt(lam / 4.0) * jnp.sum(jnp.sqrt(w * w + 1e-12), axis=1).ravel()
    fg = jax.jit(jax.value_and_grad(f))
    @jax.jit
    def gnv(p, v, mu):
        X, A = jax.jvp(xm, (p,), (v,))
        H = 4.0 * ((X @ A.T) @ X + (X @ X.T) @ A)
        _, vjp = jax.vjp(xm, p)
        out = vjp(H)[0] + mu * v
        if lam > 0:
            _, jp = jax.jvp(pr, (p,), (v,)); _, vjp2 = jax.vjp(pr, p); out = out + vjp2(jp)[0]
        return out
    @jax.jit
    def diag(p):
        U, w = split(p); X = xm(p).reshape(R, C, -1); xn = jnp.sum(X * X, -1)
        u = U / jnp.linalg.norm(U, axis=-1, keepdims=True)
        xp = jnp.einsum('rcpq,rbp,rbq->rbc', X.reshape(R, C, N, N), u, u)
        dw = 4.0 * (xn[:, None, :] + xp ** 2) + 1e-8
        du = jnp.broadcast_to((8.0 * jnp.einsum('rbc,rc->rb', w ** 2, xn) / jnp.sum(U * U, -1))[:, :, None], U.shape)
        return jnp.concatenate([du.ravel(), dw.ravel()])
    def cg(p, g, mu):
        D = diag(p); D = D + 1e-6 * jnp.max(D)
        x = jnp.zeros_like(g); r_ = -g; zr = r_ / D; d = zr; rz = jnp.vdot(r_, zr); r0 = jnp.sqrt(jnp.vdot(r_, r_))
        for i in range(CG):
            Hd = gnv(p, d, mu) + mu * D * d; al = rz / jnp.vdot(d, Hd); x = x + al * d; r_ = r_ - al * Hd
            if jnp.sqrt(jnp.vdot(r_, r_)) < 1e-4 * r0: break
            zr = r_ / D; rzn = jnp.vdot(r_, zr); d = zr + (rzn / rz) * d; rz = rzn
        return x
    v0 = w0
    p = jnp.asarray(np.concatenate([U0.ravel(), v0.ravel()])); mu = MU
    fv, g = fg(p); log('fit start shape', (R, B, C), 'e2 %.5f' % np.sqrt(max(float(fv), 0)))
    for st in range(steps):
        if time.time() - T0 > BUDGET: log('budget reached'); break
        dx = cg(p, g, mu); pn = p + dx; fn, gn = fg(pn)
        if float(fn) < float(fv): p, fv, g = pn, fn, gn; mu *= 0.5
        else: mu *= 5.0
        if st % 50 == 0 or st == steps - 1:
            U, w = split(np.asarray(p)); e2 = float(np.sqrt(max(float(fv), 0)))
            np.savez(os.path.join(OUT, 'fit_R%dB%d%s.npz' % (R, B, tag)), U=U, w=w, W=np.zeros((R, C)))
            Xe = np.asarray(xm(p)); Ge = Xe @ Xe.T; XVe = Xe @ np.asarray(Vr)
            e2t = float(np.sqrt(max(np.sum(Ge * Ge) - 2.0 * np.sum(np.asarray(evr) * XVe * XVe) + TT2, 0)))
            log('step %d obj %.5f e2 %.5f lampart %.1f mu %.1e' % (st, e2, e2t, 0.25 * float((np.abs(w).sum(1) ** 2).sum()), mu))
    U, w = split(np.asarray(p)); return U, w, float(np.sqrt(max(float(fv), 0)))

def cp_init(R, B, C):
    # leading R*C eigen-matrices, R groups of C; rank-B CP by ALS, then symmetric u and least-squares weights
    L = np.zeros((R * C, N, N))
    for k in range(R * C):
        m = np.zeros((N, N)); m[iu, ju] = np.sqrt(abs(EV0[k])) * VP0[:, k] / c; L[k] = m + m.T - np.diag(np.diag(m))
    rng = np.random.default_rng(0); kr = lambda P, Q: np.einsum('ib,jb->ijb', P, Q).reshape(-1, P.shape[1])
    U = np.zeros((R, B, N)); w = np.zeros((R, B, C))
    for r in range(R):
        Tg = L[r * C:(r + 1) * C]; M = np.einsum('cpq,cqs->ps', Tg, Tg); lam, vec = np.linalg.eigh(M)
        A = vec[:, np.argsort(-lam)[:B]] if B <= N else np.hstack([vec, rng.normal(size=(N, B - N))])
        A = A + 1e-2 * rng.normal(size=A.shape); A2 = A.copy(); T1 = Tg.transpose(1, 2, 0).reshape(N, N * C)
        for it in range(CPIT):
            Wc = np.linalg.lstsq(kr(A, A2), Tg.transpose(1, 2, 0).reshape(N * N, C), rcond=None)[0].T
            A = np.linalg.lstsq(kr(A2, Wc), T1.T, rcond=None)[0].T
            A2 = np.linalg.lstsq(kr(A, Wc), T1.T, rcond=None)[0].T
        sg = np.sign(np.sum(A * A2, 0)); sg[sg == 0] = 1
        u = A / np.linalg.norm(A, axis=0) + sg * A2 / np.linalg.norm(A2, axis=0); u /= np.linalg.norm(u, axis=0)
        w[r] = np.linalg.lstsq((u.T @ u) ** 2, np.einsum('pb,cpq,qb->bc', u, Tg, u), rcond=None)[0]; U[r] = u.T
        log('cp group %d rel.res %.4f' % (r, np.linalg.norm(np.einsum('pb,qb,bc->cpq', u, u, w[r]) - Tg) / np.linalg.norm(Tg)))
    return U, w

if os.environ.get('INIT_NPZ'):   # resume from an earlier fit of this kernel
    zi = np.load(os.environ['INIT_NPZ']); U, w = zi['U'], zi['w']
else:
    U, w = cp_init(*SHAPE); np.savez(os.path.join(OUT, 'init_R%dB%dC%d.npz' % SHAPE), U=U, w=w, W=np.zeros((SHAPE[0], SHAPE[2])))
hist = []
# stages (lambda penalty weight, steps): first plain error_2, then trade error_2 for the one-norm of w
for lam, st in json.loads(os.environ.get('STAGES', '[[0, 1200], [1e-7, 600], [3e-7, 600], [1e-6, 600], [3e-6, 20000]]')):
    U, w, e2 = run_fit(U, w, st, lam, '_lam%g' % lam); hist.append((lam, e2))
np.savez(os.path.join(OUT, 'fit_R%dB%d.npz' % w.shape[:2]), U=U, w=w, W=np.zeros(w.shape[::2]))
json.dump({'shape': SHAPE, 'stages': [[l_, e] for l_, e in hist], 'seconds': time.time() - T0}, open(os.path.join(OUT, 'summary.json'), 'w'))
log('done', hist)
