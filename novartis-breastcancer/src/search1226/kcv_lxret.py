# (01-02) Component LXR: LimiX-16M with sample retrieval (GPU only). Kaggle GPU kernel that writes out-of-fold risks for seeds 100-102
# on the same folds as cv_limix.py / cv_psurv.py (RMST target and day-1095 survival target). Built with StableAI LimiX.
import time, glob
cands = glob.glob('/kaggle/input/**/train.csv', recursive=True)
ROOT = os.path.dirname(cands[0])
from sklearn.model_selection import StratifiedKFold
b, tb = load_split(ROOT, 'train'); F = build_features(b, tb); F = F.join(partB_features(b, tb, F.index))
AE = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
core = [c for c in F.columns if not c.startswith(AE) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
        and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')]
cols = [c for c in core if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
X = F[cols].values.astype(np.float32); t = b.PROGRESSDAY.values.astype(float); e = b.PROGRESS.values.astype(int); n = len(t)
print('cols', len(cols), 'n', n, flush=True)
LX = lx_setup(retrieval=True)
def risk(Xc, y, Xq):
    ys = (y - y.mean()) / y.std()
    r = LX.predict(Xc, ys, Xq, task_type='Regression')
    r = r.detach().cpu().numpy() if hasattr(r, 'detach') else r   # retrieval returns a CUDA tensor
    return -np.asarray(r, float).ravel()
for SEED in (100, 101, 102):
    o = {'lxr': np.full(n, np.nan), 'ps1095_lxr': np.full(n, np.nan)}
    for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.arange(n), e)):
        t0 = time.time()
        tau = float(np.quantile(t[tr][e[tr] == 1], 0.7))
        o['lxr'][va] = risk(X[tr], pseudo_rmst(t[tr], e[tr], tau), X[va])
        o['ps1095_lxr'][va] = risk(X[tr], pseudo_surv(t[tr], e[tr], 1095.0), X[va])
        print(SEED, 'fold', k, 's', round(time.time() - t0), flush=True)
    for key, v in o.items(): np.savez(f'/kaggle/working/{key}_{SEED}.npz', kt=v)
print('done', flush=True)
