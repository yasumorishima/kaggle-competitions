# own4 with the Cox member replaced by member M: own - rank(LIN) + rank(M), ranks within each validation fold
import sys, numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, '/home/user/kaggle-competitions/novartis-breastcancer/src'); import nvlib_n2 as L
own_f, lin_f, mem_f, out, S0 = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
base, _ = L.load_split('/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x', 'train'); e = base['PROGRESS'].values; n = len(e)
O, Ln, M = np.load(own_f), np.load(lin_f), np.load(mem_f); res = {}
for s in (S0, S0 + 1, S0 + 2):
    for j, k in ((0, 'real'), (1, 'sim')):
        r = O[f'{j}_{s}'].copy()
        for _, va in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), e):
            rl = rankdata(Ln[f'{k}_{s}'][va]) / len(va); rm = rankdata(M[f'{k}_{s}'][va]) / len(va)
            r[va] = r[va] - rl + rm
        res[f'{j}_{s}'] = r
np.savez(out, **res); print('min own-minus-lin (should be ~ >= 3 * 1/len(va))', round(float(min((O[f'0_{s}'] - 0).min() for s in (S0,))), 4))
