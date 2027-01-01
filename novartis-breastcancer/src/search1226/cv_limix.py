"""(01-01) Component LX: LimiX-16M (stable-ai/LimiX-16M, Stable AI licence v1.0 = Apache-2.0 + attribution "Built with StableAI LimiX";
inference code = github.com/limix-ldm/LimiX at 61ede97, Apache-2.0; no retrieval, no fine-tuning) regressing the same own RMST
pseudo-values (standardised) on coxN's 75 columns. Same folds as cv_kumo.py. usage: cv_limix.py <limix_dir with lib/ src/ w/> <out.npz> <seed>"""
import sys, os, time, warnings; warnings.filterwarnings('ignore')
KD = sys.argv[1]; sys.path.insert(0, os.path.join(KD, 'lib'))
sys.path.insert(0, '/home/user/kaggle-competitions/novartis-breastcancer/src')
import numpy as np, pandas as pd, torch
for _k, _v in dict(RANK='0', WORLD_SIZE='1', MASTER_ADDR='127.0.0.1', MASTER_PORT='29500').items(): os.environ[_k] = _v
sys.path.insert(0, os.path.join(KD, 'src'))
from inference.predictor import LimiXPredictor
torch.set_grad_enabled(False)
from sklearn.model_selection import StratifiedKFold
from nvlib_n import load_split, build_features, partB_features, LONG_PREF, B_VALUE, B_LEVEL
from tabmember import pseudo_rmst
R = '/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'
OUT, SEED = sys.argv[2], int(sys.argv[3]); SIZE = 'limix'
b, tb = load_split(R, 'train'); F = build_features(b, tb); F = F.join(partB_features(b, tb, F.index))
AE = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
core = [c for c in F.columns if not c.startswith(AE) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
        and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')]
cols = [c for c in core if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
if os.environ.get('NV_WIDE') == '1':  # wide columns as in coxW: masked families kept by number, no meaning given
    cols = cols + [c for c in F.columns if c.startswith(AE)] + ['SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'AEACNRIB']
    cols = [c for c in dict.fromkeys(cols) if F[c].astype(float).nunique() > 1]
X = F[cols].values.astype(np.float32); t = b.PROGRESSDAY.values.astype(float); e = b.PROGRESS.values.astype(int); n = len(t)
LX = LimiXPredictor(device=torch.device('cpu'), model_path=os.path.join(KD, 'w', os.environ.get('NV_LXCK', 'LimiX-16M.ckpt')), mix_precision=False, inference_config=os.path.join(KD, 'src', 'config', 'reg_default_noretrieval.json'))
def kt_risk(Xc, y, Xq):
    ys = (y - y.mean()) / y.std()
    return -np.asarray(LX.predict(Xc, ys, Xq, task_type='Regression'), float).ravel()
kt = np.full(n, np.nan)
if os.path.exists(OUT): kt = np.load(OUT)['kt']
for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.arange(n), e)):
    if not np.isnan(kt[va]).any(): continue
    tau = float(np.quantile(t[tr][e[tr] == 1], 0.7)); y = pseudo_rmst(t[tr], e[tr], tau)
    t0 = time.time(); kt[va] = kt_risk(X[tr], y, X[va]); print(SEED, SIZE, 'fold', k, 's', round(time.time() - t0), flush=True)
    np.savez(OUT, kt=kt)
