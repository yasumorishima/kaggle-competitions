"""Build main.py: a Kaggle CPU script (not a submission) that computes the leave-one-therapy-group-out predictions of
the two TabPFN members (coxG/coxN RMST member = tabmember variant g, and coxK's IPCW 12-month member K12) for the
3-group LOGO validation (premenopausal / postmenopausal fulvestrant partner / postmenopausal rest = AI partner).
Writes logo_tab.npz (G_real, G_sim, K_real, K_sim; index = load_split order). Own code embedded as strings.
usage: python3 build.py <out_main.py>"""
import json, os, sys
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src')
files = {k: open(os.path.join(S, k)).read() for k in ('nvlib.py', 'autocv.py', 'tabmember.py')}
T = '''# Leave-one-therapy-group-out predictions of the TabPFN members (validation only, not a submission). Own code embedded;
# TabPFN v2 wheels and weights from the private dataset yasunorim/nv-tabpfn (Built with PriorLabs-TabPFN, Prior Labs License 1.1).
import glob, os, subprocess, sys, time
FILES = ''' + json.dumps(files) + '''
for k, v in FILES.items():
    open(k, 'w').write(v)
w = sorted(glob.glob('/kaggle/input/**/tabpfn-2.2.1-*.whl', recursive=True)); WD = os.path.dirname(w[0])
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps'] + glob.glob(WD + '/*.whl'), check=True)
root = os.path.dirname(glob.glob('/kaggle/input/**/train.csv', recursive=True)[0])
ck = os.path.dirname(glob.glob('/kaggle/input/**/tabpfn-v2-regressor.ckpt', recursive=True)[0])
sys.path.insert(0, os.getcwd())
import numpy as np, torch
torch.set_num_threads(4)
from autocv import Data, columns, recipe
from tabmember import tab_risk
def km_censor(t, e):
    o = np.argsort(t, kind='stable'); ts = t[o]; c = (1 - e[o]).astype(float); u, first = np.unique(ts, return_index=True)
    risk = len(ts) - first; d = np.add.reduceat(c, first); S = np.cumprod(1 - d / risk); Sm = np.r_[1.0, S[:-1]]
    return lambda s: Sm[np.searchsorted(u, s, 'left').clip(0, len(u) - 1)]
def k12_risk(Xtr, ttr, etr, Xvas, wd, tau=365.0, seed=0):
    from tabpfn import TabPFNRegressor
    ttr = np.asarray(ttr, float); etr = np.asarray(etr, int); G = km_censor(ttr, etr)
    y = np.zeros(len(ttr)); m = (etr == 1) & (ttr <= tau); y[m] = 1 / np.maximum(G(ttr[m]), 0.05)
    mm = TabPFNRegressor(model_path=os.path.join(wd, 'tabpfn-v2-regressor.ckpt'), n_estimators=8, random_state=seed, device='cpu', ignore_pretraining_limits=True)
    mm.fit(np.asarray(Xtr, np.float32), y)
    return [np.asarray(mm.predict(np.asarray(X, np.float32), output_type='mean')) for X in Xvas]
D = Data(root); r = recipe({'kappa': 0.5, 'members': ['cox', 'wb', 'gb', 'rsf']})
FR, FS = D.frames(r['late']); cols = columns(FR, r); n = len(D.t)
pre = (D.base['MENOSTAT'] == 1).values; fulv = (~pre) & (D.base['THERAPY1'] == 1).values
grp = np.where(pre, 0, np.where(fulv, 1, 2))
out = {k: np.full(n, np.nan) for k in ('G_real', 'G_sim', 'K_real', 'K_sim')}
for g in range(3):
    tr, va = np.where(grp != g)[0], np.where(grp == g)[0]; t0 = time.time()
    Xs = [FR[cols].values[va], FS[cols].values[va]]
    out['G_real'][va], out['G_sim'][va] = tab_risk(FR[cols].values[tr], D.t[tr], D.e[tr], Xs, ck)
    out['K_real'][va], out['K_sim'][va] = k12_risk(FR[cols].values[tr], D.t[tr], D.e[tr], Xs, ck)
    print('group', g, len(tr), len(va), round(time.time() - t0), 's', flush=True)
out['grp'] = grp
np.savez('logo_tab.npz', **out)
for k in FILES: os.remove(k)
'''
open(sys.argv[1], 'w').write(T)
