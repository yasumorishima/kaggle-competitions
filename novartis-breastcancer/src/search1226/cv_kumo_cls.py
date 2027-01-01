"""(01-01) Component KC (classification form of KT): Kumo Tabular classifier on "progressed by day H" (H = 365, 730, 1095;
patients censored before H are left out of the context, as in IPCW-free landmark labels); risk = mean of P(yes) over H.
Based on cv_kumo.py. (01-01) Component KT: NVIDIA Kumo Tabular (weights OpenMDW-1.1, structured-data-models Apache 2.0) regressing the same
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
M = sdm.models.KumoTabular(task='classification', size=SIZE, device='cpu')
def kc_risk(Xc, tc, ec, Xq):
    r = np.zeros(len(Xq))
    for H in (365, 730, 1095):
        use = (tc > H) | (ec == 1)
        lab = np.where((ec[use] == 1) & (tc[use] <= H), 'yes', 'no')
        d = pd.DataFrame(np.vstack([Xc[use], Xq]), columns=[f'c{j}' for j in range(Xc.shape[1])])
        d['target'] = np.r_[lab, np.full(len(Xq), 'no')].astype(object)
        st = {c: 'numerical' for c in d}; st['target'] = 'categorical'
        tab = sdm.TableTensor.from_pandas(df=d, stypes=st, device='cpu'); nc = int(use.sum())
        torch.manual_seed(0)
        p = M(x_context=tab[:nc].drop_columns('target'), y_context=tab[:nc, 'target'], x_query=tab[nc:].drop_columns('target'), num_estimators=NE)
        r += p.to_pandas()['yes'].values.astype(float) / 3
    return r
kt = np.full(n, np.nan)
if os.path.exists(OUT): kt = np.load(OUT)['kt']
for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.arange(n), e)):
    if not np.isnan(kt[va]).any(): continue
    t0 = time.time(); kt[va] = kc_risk(X[tr], t[tr], e[tr], X[va]); print(SEED, SIZE, 'fold', k, 's', round(time.time() - t0), flush=True)
    np.savez(OUT, kt=kt)
