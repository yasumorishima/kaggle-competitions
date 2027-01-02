"""(01-02) Component TS: TabSTAR v1 (alana89/TabSTAR, CC BY 4.0; code MIT; text encoder intfloat/e5-small-v2, MIT).
A pretrained text-aware tabular model lightly re-fitted (LoRA) on the registry patients, regressing the own RMST
pseudo-values on coxN's 75 columns (masked columns keep their numbered names). Same folds as cv_limix.py.
usage: cv_tabstar.py <tabstar_dir with lib/ hf/> <out.npz> <seed> [rmst|H]"""
import sys, os, time, warnings; warnings.filterwarnings('ignore')
KD = sys.argv[1]
os.environ.setdefault('HF_HOME', os.path.join(KD, 'hf'))
for p in (os.path.join(KD, 'lib'), os.path.join(KD, '..', 'nv-mitra', 'lib'),
          '/home/user/kaggle-competitions/novartis-breastcancer/src', os.path.dirname(os.path.abspath(__file__))):
    sys.path.insert(0, p)
import numpy as np, pandas as pd, torch
from tabstar.tabstar_model import TabSTARRegressor
from sklearn.model_selection import StratifiedKFold
from nvlib_n import load_split, build_features, partB_features, LONG_PREF, B_VALUE, B_LEVEL
from tabmember import pseudo_rmst
from kumomember import pseudo_surv
R = '/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'
OUT, SEED = sys.argv[2], int(sys.argv[3]); TGT = sys.argv[4] if len(sys.argv) > 4 else 'rmst'
b, tb = load_split(R, 'train'); F = build_features(b, tb); F = F.join(partB_features(b, tb, F.index))
AE = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
core = [c for c in F.columns if not c.startswith(AE) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
        and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')]
cols = [c for c in core if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
X = F[cols].astype(float).reset_index(drop=True); t = b.PROGRESSDAY.values.astype(float); e = b.PROGRESS.values.astype(int); n = len(t)
torch.set_num_threads(os.cpu_count())
def risk(Xc, y, Xq):
    ys = (y - y.mean()) / y.std()
    m = TabSTARRegressor(device='cpu', random_state=SEED, verbose=False) if 'random_state' in TabSTARRegressor.__init__.__code__.co_varnames else TabSTARRegressor(device='cpu')
    m.fit(Xc.reset_index(drop=True), pd.Series(ys)); return -np.asarray(m.predict(Xq.reset_index(drop=True)), float).ravel()
kt = np.load(OUT)['kt'] if os.path.exists(OUT) else np.full(n, np.nan)
for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.arange(n), e)):
    if not np.isnan(kt[va]).any(): continue
    y = pseudo_rmst(t[tr], e[tr], float(np.quantile(t[tr][e[tr] == 1], 0.7))) if TGT == 'rmst' else pseudo_surv(t[tr], e[tr], float(TGT))
    t0 = time.time(); kt[va] = risk(X.iloc[tr], y, X.iloc[va]); print(SEED, 'tabstar', TGT, 'fold', k, 's', round(time.time() - t0), flush=True)
    np.savez(OUT, kt=kt)
