"""(01-02) Component RPT: sap-rpt-1-oss (formerly ConTextTab; SAP, Apache-2.0 code and weights; sentence embedder
all-MiniLM-L6-v2, Apache-2.0) regressing the own targets on coxN's 75 columns. Masked columns keep their numbered names;
no meaning is given. Same folds as cv_limix.py. usage: cv_rpt.py <rpt_dir with lib/ src/repo/ w/> <out.npz> <seed> [rmst|H]"""
import sys, os, time, warnings; warnings.filterwarnings('ignore')
KD = sys.argv[1]
for p in (os.path.join(KD, 'lib'), os.path.join(KD, '..', 'nv-mitra', 'lib'), os.path.join(KD, 'src', 'repo'),
          '/home/user/kaggle-competitions/novartis-breastcancer/src', os.path.dirname(os.path.abspath(__file__))):
    sys.path.insert(0, p)
os.environ['HF_HUB_OFFLINE'] = '1'
import numpy as np, pandas as pd, torch
import transformers
_W = os.path.join(KD, 'w')
for _c in (transformers.AutoModel, transformers.AutoTokenizer):       # local copy of the sentence embedder
    _f = _c.from_pretrained.__func__
    _c.from_pretrained = classmethod(lambda cls, name, *a, _f=_f, **k: _f(cls, os.path.join(_W, 'minilm') if 'MiniLM' in str(name) else name, *a, **k))
import types
_te = types.ModuleType('torcheval.metrics.functional'); _te.r2_score = None   # training metric only; this torch has no jit.script
for _m in ('torcheval', 'torcheval.metrics'): sys.modules[_m] = types.ModuleType(_m)
sys.modules['torcheval.metrics.functional'] = _te
import sap_rpt_oss.rpt as rpt
rpt.hf_hub_download = lambda repo_id, filename, **k: os.path.join(_W, filename)
from sap_rpt_oss import SAP_RPT_OSS_Regressor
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
    m = SAP_RPT_OSS_Regressor(max_context_size=2048, bagging=1)
    m.fit(Xc.reset_index(drop=True), pd.Series(y)); return -np.asarray(m.predict(Xq.reset_index(drop=True)), float).ravel()   # align y with the rows
kt = np.load(OUT)['kt'] if os.path.exists(OUT) else np.full(n, np.nan)
for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.arange(n), e)):
    if not np.isnan(kt[va]).any(): continue
    y = pseudo_rmst(t[tr], e[tr], float(np.quantile(t[tr][e[tr] == 1], 0.7))) if TGT == 'rmst' else pseudo_surv(t[tr], e[tr], float(TGT))
    t0 = time.time(); kt[va] = risk(X.iloc[tr], y, X.iloc[va]); print(SEED, 'rpt', TGT, 'fold', k, 's', round(time.time() - t0), flush=True)
    np.savez(OUT, kt=kt)
