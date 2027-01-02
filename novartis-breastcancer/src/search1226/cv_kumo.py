"""(01-01) Component KT: NVIDIA Kumo Tabular (weights OpenMDW-1.1, structured-data-models Apache 2.0) regressing the same
own RMST pseudo-values on coxN's 75 columns; risk = -mean of the 999 predicted quantiles. Nothing is trained.
usage: cv_kumo.py <kumo_dir with lib/ and w/> <out.npz> <seed> [size=medium] [n_est=8]"""
import sys, os, time, warnings; warnings.filterwarnings('ignore')
KD = sys.argv[1]; sys.path.insert(0, os.path.join(KD, 'lib'))
sys.path.insert(0, '/home/user/kaggle-competitions/novartis-breastcancer/src')
import numpy as np, pandas as pd, torch
import sdm, sdm.models.kumo.tabular.model as km
km.download_checkpoint = lambda **k: os.path.join(KD, 'w', k['filename'])
torch.set_grad_enabled(False)
from sklearn.model_selection import StratifiedKFold
from nvlib_n import load_split, build_features, partB_features, LONG_PREF, B_VALUE, B_LEVEL
from tabmember import pseudo_rmst
R = '/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'
OUT, SEED = sys.argv[2], int(sys.argv[3]); SIZE = sys.argv[4] if len(sys.argv) > 4 else 'medium'; NE = int(sys.argv[5]) if len(sys.argv) > 5 else 8
b, tb = load_split(R, 'train'); F = build_features(b, tb); F = F.join(partB_features(b, tb, F.index))
AE = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
core = [c for c in F.columns if not c.startswith(AE) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
        and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')]
cols = [c for c in core if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
X = F[cols].values.astype(np.float32); t = b.PROGRESSDAY.values.astype(float); e = b.PROGRESS.values.astype(int); n = len(t)
# (01-02) NV_KCAT=1: integer-valued columns with 2-5 distinct values are declared categorical (rule fixed before measuring)
STY = {f'c{j}': 'numerical' for j in range(X.shape[1])}; STY['target'] = 'numerical'
if os.environ.get('NV_KCAT') == '1':
    for j in range(X.shape[1]):
        v = X[:, j][~np.isnan(X[:, j])]; u = np.unique(v)
        if 2 <= len(u) <= 5 and np.all(u == np.round(u)): STY[f'c{j}'] = 'categorical'
    print('categorical', sum(1 for k, v in STY.items() if v == 'categorical'), 'of', X.shape[1], flush=True)
M = sdm.models.KumoTabular(task='regression', size=SIZE, device='cpu')
def kt_risk(Xc, y, Xq):
    d = pd.DataFrame(np.vstack([Xc, Xq]), columns=[f'c{j}' for j in range(Xc.shape[1])]); d['target'] = np.r_[y, np.zeros(len(Xq))]
    tab = sdm.TableTensor.from_pandas(df=d, stypes=STY, device='cpu'); nc = len(Xc)
    torch.manual_seed(0)
    out = M(x_context=tab[:nc].drop_columns('target'), y_context=tab[:nc, 'target'], x_query=tab[nc:].drop_columns('target'), num_estimators=NE)
    return -out.to_pandas().values.astype(float).mean(1)
kt = np.full(n, np.nan)
if os.path.exists(OUT): kt = np.load(OUT)['kt']
for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.arange(n), e)):
    if not np.isnan(kt[va]).any(): continue
    tau = float(np.quantile(t[tr][e[tr] == 1], 0.7)); y = pseudo_rmst(t[tr], e[tr], tau)
    t0 = time.time()
    if os.environ.get('NV_KTOP'):   # (01-02) keep the K columns with the largest univariate |C-0.5| on the training rows only
        from nvlib_n import cindex
        sc = []
        for j in range(X.shape[1]):
            v = X[tr, j]; ok = ~np.isnan(v)
            sc.append(0 if ok.sum() < 50 or np.nanstd(v) == 0 else abs(cindex(t[tr][ok], e[tr][ok], v[ok]) - 0.5))
        keep = np.argsort(sc)[::-1][:int(os.environ['NV_KTOP'])]
        globals()['STY'] = {**{f'c{i}': 'numerical' for i in range(len(keep))}, 'target': 'numerical'}
        kt[va] = kt_risk(X[tr][:, keep], y, X[va][:, keep])
    else: kt[va] = kt_risk(X[tr], y, X[va])
    print(SEED, SIZE, 'fold', k, 's', round(time.time() - t0), flush=True)
    np.savez(OUT, kt=kt)
