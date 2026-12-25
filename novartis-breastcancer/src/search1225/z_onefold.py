# one training fold: inner 3-fold C over a wide lambda grid, and the linear CoxPrior for reference
import sys, os; sys.argv = ['x', '/home/user/kaggle-competitions/novartis-breastcancer/src', '/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x']
os.environ['NV_WORK'] = '.'
sys.path.insert(0, sys.argv[1])
import numpy as np
src = open(sys.argv[1] + '/cv_gam.py').read().split('def one(job)')[0]
exec(src)
from gamcox import GamCox, _cidx
from sklearn.model_selection import StratifiedKFold
tr, va = next(StratifiedKFold(5, shuffle=True, random_state=100).split(np.arange(n), e))
cols = columns(FR); p = L.Prep().fit(FR.iloc[tr][cols]); names = p.names()
pen, sg = L.prior_penalty(names, 0.5, 3.0); m0 = 0.5 * L.pub_prior_mean(names, p.sd)
X = p.transform(FR.iloc[tr][cols]); tt, ee = t[tr], e[tr]
fold = np.random.default_rng(100).permutation(len(tt)) % 3
def inner(fn):
    cs = []
    for f in range(3):
        a, b = fold != f, fold == f
        cs.append(_cidx(tt[b], ee[b], fn(X[a], tt[a], ee[a]).predict(X[b])))
    return round(float(np.mean(cs)), 4)
print('linear', inner(lambda X_, t_, e_: L.CoxPrior(pen, sg, m0).fit(X_, t_, e_)))
for lam in (30, 300, 3e3, 3e4, 3e5, 3e6):
    print(lam, inner(lambda X_, t_, e_: GamCox(L.CoxPrior, pen, sg, m0, lam=lam).fit(X_, t_, e_)), flush=True)
