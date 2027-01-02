"""(01-01) Component PS: a second target for the pretrained regressors. Target = jackknife pseudo-value of the Kaplan-Meier survival
at day H (default 730) instead of the restricted mean; risk = - prediction. Model = kumo (Kumo Tabular medium), limix (LimiX-16M) or tabpfn (TabPFN v2, Built with PriorLabs-TabPFN).
Same folds as cv_kumo.py. usage: cv_psurv.py <kumo|limix> <out.npz> <seed> [H=730]"""
import sys, os, time, warnings; warnings.filterwarnings('ignore')
MODEL, OUT, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]); H = (sys.argv[4] if sys.argv[4] == 'rmst' else float(sys.argv[4])) if len(sys.argv) > 4 else 730.0
T = '/tmp/claude-0/s/189823155264/scratchpad/tasks'
sys.path.insert(0, '/home/user/kaggle-competitions/novartis-breastcancer/src')
import numpy as np, pandas as pd, torch
torch.set_grad_enabled(False)
from sklearn.model_selection import StratifiedKFold
from nvlib_n import load_split, build_features, partB_features, LONG_PREF, B_VALUE, B_LEVEL
from tabmember import pseudo_rmst
def km_at(t, e, h):
    s = 1.0
    for u in np.unique(t[(e == 1) & (t <= h)]):
        s *= 1 - np.sum((t == u) & (e == 1)) / np.sum(t >= u)
    return s
def pseudo_surv(t, e, h):
    n = len(t); full = km_at(t, e, h); m = np.ones(n, bool); out = np.empty(n)
    for i in range(n):
        m[i] = False; out[i] = n * full - (n - 1) * km_at(t[m], e[m], h); m[i] = True
    return out
if MODEL == 'kumo':
    sys.path.insert(0, T + '/nv-kumo/lib'); import sdm, sdm.models.kumo.tabular.model as km
    km.download_checkpoint = lambda **k: os.path.join(T, 'nv-kumo', 'w', k['filename'])
    M = sdm.models.KumoTabular(task='regression', size='medium', device='cpu')
    def fitpred(Xc, y, Xq):
        d = pd.DataFrame(np.vstack([Xc, Xq]), columns=[f'c{j}' for j in range(Xc.shape[1])]); d['target'] = np.r_[y, np.zeros(len(Xq))]
        tab = sdm.TableTensor.from_pandas(df=d, stypes={c: 'numerical' for c in d}, device='cpu'); nc = len(Xc); torch.manual_seed(0)
        return M(x_context=tab[:nc].drop_columns('target'), y_context=tab[:nc, 'target'], x_query=tab[nc:].drop_columns('target'), num_estimators=8).to_pandas().values.astype(float).mean(1)
elif MODEL == 'tabpfn':
    from tabpfn import TabPFNRegressor
    def fitpred(Xc, y, Xq):
        m = TabPFNRegressor(model_path=os.environ.get('NV_TPCK', '/tmp/claude-0/s/189823155264/scratchpad/data/novartis/ext/w/tabpfn-v2-regressor.ckpt'), n_estimators=8, random_state=0, device='cpu', ignore_pretraining_limits=True)
        m.fit(Xc, y); return np.asarray(m.predict(Xq, output_type='mean'), float)
else:
    for k, v in dict(RANK='0', WORLD_SIZE='1', MASTER_ADDR='127.0.0.1', MASTER_PORT='29500').items(): os.environ[k] = v
    L = T + '/nv-limix'; sys.path.insert(0, L + '/lib'); sys.path.insert(0, L + '/src')
    from inference.predictor import LimiXPredictor
    M = LimiXPredictor(device=torch.device('cpu'), model_path=L + '/w/LimiX-16M.ckpt', mix_precision=False, inference_config=L + '/src/config/reg_default_noretrieval.json')
    def fitpred(Xc, y, Xq):
        return np.asarray(M.predict(Xc, (y - y.mean()) / y.std(), Xq, task_type='Regression'), float).ravel()
R = '/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'
b, tb = load_split(R, 'train'); F = build_features(b, tb); F = F.join(partB_features(b, tb, F.index))
AE = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
core = [c for c in F.columns if not c.startswith(AE) and not c.startswith('B_') and not c.endswith(('_n', 'lastday')) and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')]
cols = [c for c in core if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
if os.environ.get('NV_WIDE') == '1':  # wide columns as in coxW: masked families kept by number, no meaning given
    cols = cols + [c for c in F.columns if c.startswith(AE)] + ['SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'AEACNRIB']
    cols = [c for c in dict.fromkeys(cols) if F[c].astype(float).nunique() > 1]
X = F[cols].values.astype(np.float32); t = b.PROGRESSDAY.values.astype(float); e = b.PROGRESS.values.astype(int); n = len(t)
kt = np.load(OUT)['kt'] if os.path.exists(OUT) else np.full(n, np.nan)
for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.arange(n), e)):
    if not np.isnan(kt[va]).any(): continue
    t0 = time.time(); y = pseudo_rmst(t[tr], e[tr], float(np.quantile(t[tr][e[tr] == 1], 0.7))) if H == 'rmst' else pseudo_surv(t[tr], e[tr], H); kt[va] = -fitpred(X[tr], y, X[va])
    print(SEED, MODEL, 'fold', k, 's', round(time.time() - t0), flush=True); np.savez(OUT, kt=kt)
