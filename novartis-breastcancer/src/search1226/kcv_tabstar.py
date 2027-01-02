# (01-02) Component TS: TabSTAR v1 (alana89/TabSTAR, CC BY 4.0; text encoder intfloat/e5-small-v2, MIT; tabstar MIT) on GPU.
# Kaggle kernel that writes out-of-fold risks for seeds 100-102 on the same folds as cv_limix.py (own RMST pseudo-value target).
import time, glob, shutil
cands = glob.glob('/kaggle/input/**/train.csv', recursive=True); ROOT = os.path.dirname(cands[0])
tsp = os.path.dirname(os.path.dirname(sorted(glob.glob('/kaggle/input/**/tabstar/__init__.py', recursive=True))[0]))
sys.path.insert(0, tsp)
hf = sorted(glob.glob('/kaggle/input/**/hf/hub', recursive=True))[0]
shutil.copytree(os.path.dirname(hf), '/kaggle/working/hf', dirs_exist_ok=True)
os.environ['HF_HOME'] = '/kaggle/working/hf'; os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
import pandas as pd, torch
from tabstar.tabstar_model import TabSTARRegressor
from sklearn.model_selection import StratifiedKFold
b, tb = load_split(ROOT, 'train'); F = build_features(b, tb); F = F.join(partB_features(b, tb, F.index))
AE = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
core = [c for c in F.columns if not c.startswith(AE) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
        and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')]
cols = [c for c in core if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
X = F[cols].astype(float).reset_index(drop=True); t = b.PROGRESSDAY.values.astype(float); e = b.PROGRESS.values.astype(int); n = len(t)
print('cols', len(cols), 'n', n, 'cuda', torch.cuda.is_available(), flush=True)
def risk(Xc, y, Xq, seed):
    ys = (y - y.mean()) / y.std()
    kw = dict(device='cuda' if torch.cuda.is_available() else 'cpu', verbose=False)
    if 'random_state' in TabSTARRegressor.__init__.__code__.co_varnames: kw['random_state'] = seed
    m = TabSTARRegressor(**kw); m.fit(Xc.reset_index(drop=True), pd.Series(ys))
    return -np.asarray(m.predict(Xq.reset_index(drop=True)), float).ravel()
for SEED in (100, 101, 102):
    o = {'ts': np.full(n, np.nan), 'ps1095_ts': np.full(n, np.nan)}
    for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.arange(n), e)):
        t0 = time.time(); tau = float(np.quantile(t[tr][e[tr] == 1], 0.7))
        o['ts'][va] = risk(X.iloc[tr], pseudo_rmst(t[tr], e[tr], tau), X.iloc[va], SEED)
        o['ps1095_ts'][va] = risk(X.iloc[tr], pseudo_surv(t[tr], e[tr], 1095.0), X.iloc[va], SEED)
        print(SEED, 'fold', k, 's', round(time.time() - t0), flush=True)
        for key, v in o.items(): np.savez(f'/kaggle/working/{key}_{SEED}.npz', kt=v)
print('done', flush=True)
