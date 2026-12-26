"""(12-26) Component DPT: TabDPT v1.3 (Layer 6, Apache 2.0) as one more member, on coxG's own target and columns.

New-information argument: TabPFN v2 / TabICL / SurvivalPFN are all pretrained on *synthetic* tables, so their prior is a
designed one. TabDPT is pretrained on *real* tables (OpenML, Ma et al. 2024, arXiv 2410.18164): its prior is what
real-world tabular relations look like. That is the only pretrained family whose prior comes from data we do not have.
The weights and the (vendored, two-line patched) package are parts, not own code; the target (jackknife pseudo-value of
the restricted mean PFS, tabmember.pseudo_rmst), the columns, the CV and the use in the rank average are own code.

    python dptmember.py <src_dir> <data_root> <lib_dir> <weights.safetensors> <out.npz> [seeds] [variant]
      dpt      TabDPT regressor, 8 ensemble members (feature permutations), full context, seed 0 per fold
      dptshuf<k> same model on the training target permuted over patients with rng(k) (no-information control)
Keys real_<s> / sim_<s> (risk = -prediction), like tabmember.py, so val_pair2.py reads them directly.
"""
import os
import sys
import time
import numpy as np


def dpt_risk(Xtr, ttr, etr, Xvas, lib_dir, wpath, q=0.7, seed=0, n_ens=8, shuffle=None):
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    from tabdpt import TabDPTRegressor
    try:
        from tabmember import pseudo_rmst
    except ImportError:              # in the single-file kernel tabmember.py is pasted above
        pseudo_rmst = globals()['pseudo_rmst']
    tau = float(np.quantile(np.asarray(ttr)[np.asarray(etr) == 1], q))
    y = pseudo_rmst(np.asarray(ttr, float), np.asarray(etr), tau)
    if shuffle is not None:
        y = y[np.random.default_rng(shuffle).permutation(len(y))]
    m = TabDPTRegressor(model_weight_path=wpath, device='cpu', compile=False, verbose=False)
    m.fit(np.asarray(Xtr, np.float32), np.asarray(y, np.float32))
    return [-np.asarray(m.predict(np.asarray(X, np.float32), n_ensembles=n_ens, seed=seed), float) for X in Xvas]


if __name__ == '__main__':
    import torch
    src, root, lib, wpath, out = sys.argv[1:6]
    sys.path.insert(0, src)
    torch.set_num_threads(int(os.environ.get('NV_THREADS', '2')))
    seeds = [int(s) for s in (sys.argv[6] if len(sys.argv) > 6 else '100,101,102').split(',')]
    var = sys.argv[7] if len(sys.argv) > 7 else 'dpt'
    shuf = int(var[7:]) if var.startswith('dptshuf') else None
    from autocv import Data, columns, recipe
    from sklearn.model_selection import StratifiedKFold
    D = Data(root); r = recipe({'kappa': 0.5, 'members': ['cox', 'wb', 'gb', 'rsf']})
    FR, FS = D.frames(r['late']); cols = columns(FR, r)
    n = len(D.t); res = {}
    for s in seeds:
        a, b = np.full(n, np.nan), np.full(n, np.nan)
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), D.e):
            t0 = time.time()
            a[va], b[va] = dpt_risk(FR[cols].values[tr], D.t[tr], D.e[tr], [FR[cols].values[va], FS[cols].values[va]],
                                    lib, wpath, shuffle=shuf)
            print(var, s, len(cols), 'cols', len(va), 'rows', round(time.time() - t0, 1), 's', flush=True)
        res[f'real_{s}'], res[f'sim_{s}'] = a, b
        np.savez(out, **res)
