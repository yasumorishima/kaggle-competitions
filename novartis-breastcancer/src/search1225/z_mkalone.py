# own block = 4 * rank(member) within each validation fold (keeps own:TabPFN = 4:2 as in coxN2)
import sys, numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, '/home/user/kaggle-competitions/novartis-breastcancer/src'); import nvlib_n2 as L
mem_f, out, S0 = sys.argv[1], sys.argv[2], int(sys.argv[3])
base, _ = L.load_split('/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x', 'train'); e = base['PROGRESS'].values; n = len(e)
M = np.load(mem_f); res = {}
for s in (S0, S0 + 1, S0 + 2):
    for j, k in ((0, 'real'), (1, 'sim')):
        r = np.empty(n)
        for _, va in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), e):
            r[va] = 4 * rankdata(M[f'{k}_{s}'][va]) / len(va)
        res[f'{j}_{s}'] = r
np.savez(out, **res)
