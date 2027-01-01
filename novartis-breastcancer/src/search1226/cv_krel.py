"""(01-01) Component KRel: NVIDIA Kumo Relational (weights OpenMDW-1.1) on coxN's 75 columns plus the raw per-visit tables
linked to each patient (src/kumorel.py). Same target and folds as cv_kumo.py. Nothing is trained.
usage: cv_krel.py <kumo_dir with lib/ and wr/> <out.npz> <seed> [n_est=8] [hops=1]"""
import sys, os, time, warnings; warnings.filterwarnings('ignore')
KD = sys.argv[1]; sys.path.insert(0, os.path.join(KD, 'lib'))
sys.path.insert(0, '/home/user/kaggle-competitions/novartis-breastcancer/src')
import numpy as np, pandas as pd, torch
import tabmember; sys.modules['tabmember_shim'] = tabmember
import sdm, sdm.models.kumo.relational.model as rm
rm.download_checkpoint = lambda **k: os.path.join(KD, 'wr', k['filename'])
from kumorel import krel_risk
torch.set_grad_enabled(False)
from sklearn.model_selection import StratifiedKFold
from nvlib_n import load_split, build_features, partB_features, LONG_PREF, B_VALUE, B_LEVEL
from tabmember import pseudo_rmst
R = '/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'
OUT, SEED = sys.argv[2], int(sys.argv[3]); NE = int(sys.argv[4]) if len(sys.argv) > 4 else 8; HOPS = int(sys.argv[5]) if len(sys.argv) > 5 else 1; SIZE = 'rel'
b, tb = load_split(R, 'train'); F = build_features(b, tb); F = F.join(partB_features(b, tb, F.index))
AE = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
core = [c for c in F.columns if not c.startswith(AE) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
        and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')]
cols = [c for c in core if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
X = F[cols].values.astype(np.float32); t = b.PROGRESSDAY.values.astype(float); e = b.PROGRESS.values.astype(int); n = len(t)
M = sdm.models.KumoRelational(task='regression', device='cpu'); ids = b.USUBJID.values
kt = np.full(n, np.nan)
if os.path.exists(OUT): kt = np.load(OUT)['kt']
for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.arange(n), e)):
    if not np.isnan(kt[va]).any(): continue
    t0 = time.time(); kt[va] = krel_risk(M, ids[tr], X[tr], t[tr], e[tr], ids[va], X[va], tb, n_est=NE, hops=HOPS); print(SEED, SIZE, 'fold', k, 's', round(time.time() - t0), flush=True)
    np.savez(OUT, kt=kt)
