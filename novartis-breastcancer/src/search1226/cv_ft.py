"""(12-31/01-01) Component FT: TabICL v2 regressor fine-tuned on the training fold (FinetunedTabICLRegressor, BSD-3),
on the same own RMST pseudo-values and coxN's 75 columns. Out-of-fold predictions per seed; plain TabICL is run on the
same folds as the paired control. env NV_LR = learning rate (default 1e-5). usage: cv_ft.py <weights_dir> <out.npz> <seed> [epochs=30] [folds=all]"""
import sys, os, time, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/user/kaggle-competitions/novartis-breastcancer/src')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np
from sklearn.model_selection import StratifiedKFold
from nvlib_n import load_split, build_features, partB_features, LONG_PREF, B_VALUE, B_LEVEL
from tabmember import pseudo_rmst
R = '/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'
WD, OUT, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]); EP = int(sys.argv[4]) if len(sys.argv) > 4 else 30
FOLDS = [int(x) for x in sys.argv[5].split(',')] if len(sys.argv) > 5 else list(range(5))
b, tb = load_split(R, 'train'); F = build_features(b, tb); F = F.join(partB_features(b, tb, F.index))
AE = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
core = [c for c in F.columns if not c.startswith(AE) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
        and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')]
cols = [c for c in core if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
X = F[cols].values.astype(np.float32); t = b.PROGRESSDAY.values.astype(float); e = b.PROGRESS.values.astype(int); n = len(t)
from tabicl import TabICLRegressor
from tabicl._finetune import FinetunedTabICLRegressor
CK = os.path.join(WD, 'tabicl-regressor-v2-20260212.ckpt')
plain = np.full(n, np.nan); ft = np.full(n, np.nan)
if os.path.exists(OUT):
    z = np.load(OUT); plain, ft = z['plain'], z['ft']
for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.arange(n), e)):
    if k not in FOLDS or not np.isnan(ft[va]).any(): continue
    tau = float(np.quantile(t[tr][e[tr] == 1], 0.7)); y = pseudo_rmst(t[tr], e[tr], tau).astype(np.float32)
    t0 = time.time()
    m = TabICLRegressor(model_path=CK, allow_auto_download=False, n_estimators=8, random_state=0, device='cpu').fit(X[tr], y)
    plain[va] = -m.predict(X[va]); t1 = time.time()
    f = FinetunedTabICLRegressor(epochs=EP, learning_rate=float(os.environ.get('NV_LR', '1e-5')), model_path=CK, allow_auto_download=False, device='cpu', random_state=0,
                                 n_estimators_inference=8, verbose=False)
    f.fit(X[tr], y); ft[va] = -np.asarray(f.predict(X[va]), float)
    print(SEED, 'fold', k, 'plain s', round(t1 - t0), 'ft s', round(time.time() - t1), flush=True)
    np.savez(OUT, plain=plain, ft=ft)
