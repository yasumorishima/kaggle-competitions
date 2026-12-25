"""(12-25 val) Run an existing CV script with its StratifiedKFold replaced by the 3 therapy groups (leave one group out):
0 premenopausal (MENOSTAT==1), 1 postmenopausal + fulvestrant partner (THERAPY1==1), 2 the rest (aromatase-inhibitor partner).
The random_state is ignored, so every 'seed' of the script gets the same 3 folds.
usage: NV_ROOT=<data_root> python3 -I logo_patch.py <script.py> <script args...>"""
import os, sys, runpy
import numpy as np, pandas as pd
import sklearn.model_selection as ms
b = pd.read_csv(os.path.join(os.environ['NV_ROOT'], 'train.csv'))
pre = (b['MENOSTAT'] == 1).values; fulv = (~pre) & (b['THERAPY1'] == 1).values
GRP = np.where(pre, 0, np.where(fulv, 1, 2))
class LOGO3:
    def __init__(self, *a, **k): pass
    def get_n_splits(self, *a, **k): return 3
    def split(self, X, y=None, groups=None):
        assert len(X) == len(GRP), (len(X), len(GRP))
        for g in range(3):
            yield np.where(GRP != g)[0], np.where(GRP == g)[0]
ms.StratifiedKFold = LOGO3
if __name__ == '__main__':
    target = sys.argv[1]; sys.argv = sys.argv[1:]
    runpy.run_path(target, run_name='__main__')
