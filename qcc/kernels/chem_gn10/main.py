# own code (qcc-chem, kaggle-notes #3): staged basis reduction of an own sign-coherent DF-THC factorization for the
# QCC chemistry task (FeMoCo N=76), run on the TPU VM's CPU host (JAX CPU backend, float64; the TPU itself is not used
# because float64 eigh is not native on TPU). No public code. Organiser files are read from the competition input only.
# Method: error_2 = ||sum_k x_k x_k^T - T||_F in the full N^2 space through the leading eigenpairs of the packed tensor;
# Hessian-free Gauss-Newton / Levenberg-Marquardt with Jacobi-preconditioned CG; w = -v^2 (one sign per leaf).
# Refs: von Burg et al. PRR 3, 033055 (2021); Lee et al. PRX Quantum 2, 030305 (2021); Nocedal & Wright ch. 7.
import os, sys, time, json, glob
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
T0 = time.time(); BUDGET = float(os.environ.get('BUDGET_H', '5.8')) * 3600
OUT = os.environ.get('OUT_DIR', '/kaggle/working')
def log(*s): print('[%7.0fs]' % (time.time() - T0), *s, flush=True)
# FREE SIGN (12-26): leaf weights w are free (any sign) instead of w = -v^2; locally this converged ~3x faster per
# step at (72,36,6) and cost only +6% lambda_eff at (72,24,6).
# ---- schedule (12-26, qcc-chem2): one-at-a-time staged pruning of our (72,42,6) fit (qcc-chem-gn-1c, e2 17.57 mHa):
# first expand to C=12 leaves per group (cost +3%, big capacity gain locally), then remove TWO basis vectors per group
# (smallest sum|w|), re-fit 80 GN steps, repeat down to B=28, then GN until the budget.
# A snapshot fit_R72B<B>.npz is written for every B so the cheapest B that still meets the error budget can be picked.
SCHED = json.loads(os.environ.get('SCHED', '[["cexp", [12, 0.1]], ["fit", 80], ["prune", 40], ["fit", 80], ["prune", 38], ["fit", 80], ["prune", 36], ["fit", 80], ["prune", 34], ["fit", 80], ["prune", 32], ["fit", 80], ["prune", 30], ["fit", 80], ["prune", 28], ["fit", 20000]]'))
INAME = os.environ.get('INIT_NAME', 'fit_B42')
CG, MU, RANK = 30, 1e-3, 1361
# ---- inputs
comp = os.environ.get('COMP_DIR') or sorted(glob.glob('/kaggle/input/*verifiable-quantum*') + glob.glob('/kaggle/input/*/*verifiable-quantum*'), key=len)[0]
V = os.path.join(comp, 'verifiers'); sys.path.insert(0, V); sys.path.insert(0, os.path.join(comp, 'kickmix'))
from dfthcsos.verify import load_inputs                      # organiser loader (FCIDUMP checksum + float32 rule)
def find(name):
    return os.environ.get('F_' + name.replace('.', '_')) or glob.glob('/kaggle/input/**/' + name, recursive=True)[0]
init = os.environ.get('INIT_NPZ')
if not init:   # our own (72,42,6) fit: output of our private kernel qcc-chem-gn-1c (attached as a kernel source)
    hits = glob.glob('/kaggle/input/**/fit_B42.npz', recursive=True)
    if hits: init = hits[0]
if not init:   # own fit, committed only encrypted (RSA-OAEP-wrapped AES key; private key in the private dataset qcc-chem-key)
    import subprocess
    k = subprocess.run(['openssl', 'pkeyutl', '-decrypt', '-inkey', find('priv.pem'), '-pkeyopt', 'rsa_padding_mode:oaep',
                        '-pkeyopt', 'rsa_oaep_md:sha256', '-in', find(INAME + '.key.enc')], check=True, capture_output=True).stdout.decode().strip()
    init = '/tmp/' + INAME + '.npz'
    subprocess.run(['openssl', 'enc', '-d', '-aes-256-cbc', '-pbkdf2', '-iter', '200000', '-pass', 'pass:' + k,
                    '-in', find(INAME + '.npz.enc'), '-out', init], check=True)
z = np.load(init); U0, w0 = z['U'], z['w']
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
Vf = np.zeros((N, N, RANK)); Vf[iu, ju] = Vp / c[:, None]; Vf[ju, iu] = Vp / c[:, None]
Vr = jnp.asarray(Vf.reshape(N * N, RANK)); evr = jnp.asarray(ev); del Vf, Tt
log('reference ready, |T| %.4f' % np.sqrt(TT2))

def run_fit(U0, w0, steps):
    R, B, C = w0.shape; K = R * C; nU = R * B * N
    def split(p):
        return p[:nU].reshape(R, B, N), p[nU:].reshape(R, B, C)
    def xm(p):
        U, w = split(p); u = U / jnp.linalg.norm(U, axis=-1, keepdims=True)
        return jnp.einsum('rbp,rbc,rbq->rcpq', u, w, u).reshape(K, -1)
    @jax.jit
    def f(p):
        X = xm(p); G = X @ X.T; XV = X @ Vr
        return jnp.sum(G * G) - 2.0 * jnp.sum(evr * XV * XV) + TT2
    fg = jax.jit(jax.value_and_grad(f))
    @jax.jit
    def gnv(p, v, mu):   # float32 GN product inside CG (direction only; value/gradient/acceptance stay float64): ~1.75x faster
        p32, v32 = p.astype(jnp.float32), v.astype(jnp.float32)
        X, A = jax.jvp(xm, (p32,), (v32,))
        H = 4.0 * ((X @ A.T) @ X + (X @ X.T) @ A)
        _, vjp = jax.vjp(xm, p32)
        return vjp(H)[0].astype(jnp.float64) + mu * v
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
            np.savez(os.path.join(OUT, 'fit_R%dB%d.npz' % (R, B)), U=U, w=w, W=np.zeros((R, C)))
            log('step %d e2 %.5f mu %.1e' % (st, e2, mu))
    U, w = split(np.asarray(p)); return U, w, float(np.sqrt(max(float(fv), 0)))

U, w = U0, w0; hist = []
for op, arg in SCHED:
    if op == 'prune':
        imp = np.abs(w).sum(2); idx = np.argsort(-imp, 1)[:, :arg]
        U = np.take_along_axis(U, idx[:, :, None], 1); w = np.take_along_axis(w, idx[:, :, None], 1)
        log('pruned to B=%d' % arg)
    elif op == 'cexp':   # more leaves per group (C is nearly free in the organiser's cost model for B > 18): new leaves = small noise
        Cn, eps = arg; Rn, Bn, Cc = w.shape; rng = np.random.default_rng(0); sc = np.sqrt(np.mean(w ** 2, axis=(1, 2), keepdims=True))
        w = np.concatenate([w, eps * sc * rng.standard_normal((Rn, Bn, Cn - Cc))], 2); log('leaves expanded to', w.shape)
    elif op == 'split':
        ns, kb = arg; Rn, Bn, Cn = w.shape; cs = Cn // ns; Uo = []; wo = []
        for rr in range(Rn):
            for g in range(ns):
                wg = w[rr, :, g * cs:(g + 1) * cs]; idx = np.argsort(-np.abs(wg).sum(1))[:kb]
                Uo.append(U[rr, idx]); wo.append(wg[idx])
        U, w = np.array(Uo), np.array(wo); log('split to', w.shape)
    elif op == 'merge':
        U = U / np.linalg.norm(U, axis=2, keepdims=True); Rn, _, Cn = w.shape
        Uo = np.zeros((Rn, arg, N)); wo = np.zeros((Rn, arg, Cn))
        for rr in range(Rn):
            uu, ww = list(U[rr]), list(w[rr])
            while len(uu) > arg:
                M = np.array(uu); G = np.abs(M @ M.T); np.fill_diagonal(G, -1); i, j = np.unravel_index(np.argmax(G), G.shape)
                sg = np.sign(uu[i] @ uu[j]) or 1.0; nu = np.abs(ww[i]).sum() * uu[i] + sg * np.abs(ww[j]).sum() * uu[j]
                nu /= np.linalg.norm(nu); nw = ww[i] + ww[j]
                for kk in sorted((i, j), reverse=True): uu.pop(kk); ww.pop(kk)
                uu.append(nu); ww.append(nw)
            Uo[rr], wo[rr] = np.array(uu), np.array(ww)
        U, w = Uo, wo; log('merged to B=%d' % arg)
    else:
        U, w, e2 = run_fit(U, w, arg); hist.append((w.shape, e2))
        np.savez(os.path.join(OUT, 'fit_R%dB%d.npz' % w.shape[:2]), U=U, w=w, W=np.zeros(w.shape[::2]))
json.dump({'stages': [[list(s), e] for s, e in hist], 'seconds': time.time() - T0}, open(os.path.join(OUT, 'summary.json'), 'w'))
log('done', hist)
