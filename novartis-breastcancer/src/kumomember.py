"""Component KT (01-01): NVIDIA Kumo Tabular (weights OpenMDW-1.1, structured-data-models 0.4.0 Apache 2.0; private dataset
yasunorim/nv-kumo) regressing our own jackknife pseudo-values of the restricted mean PFS (tabmember.pseudo_rmst, tau = 0.7
quantile of the event times) on the same columns as the TabPFN member. Nothing is trained: the training patients are the
in-context examples. Risk = -mean of the 999 predicted quantiles."""
import os
import numpy as np


def kt_setup(kd, size='medium'):
    """install the wheel from the dataset dir kd and return a loaded model (no internet)"""
    import glob, subprocess, sys
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps'] + glob.glob(os.path.join(kd, 'structured_data_models-*.whl')), check=True)
    import torch, sdm, sdm.models.kumo.tabular.model as km
    km.download_checkpoint = lambda **k: os.path.join(kd, k['filename'].replace('/', '_'))
    torch.set_grad_enabled(False)
    return sdm.models.KumoTabular(task='regression', size=size, device='cpu')


def kt_risk(model, Xtr, ttr, etr, Xvas, q=0.7, n_est=8, seed=0):
    import pandas as pd, torch, sdm
    from tabmember_shim import pseudo_rmst  # replaced by the kernel builder (same module as the TabPFN member)
    ttr = np.asarray(ttr, float); etr = np.asarray(etr)
    y = pseudo_rmst(ttr, etr, float(np.quantile(ttr[etr == 1], q)))
    out = []
    for Xq in Xvas:
        Xc = np.asarray(Xtr, float); Xq = np.asarray(Xq, float)
        d = pd.DataFrame(np.vstack([Xc, Xq]), columns=[f'c{j}' for j in range(Xc.shape[1])]); d['target'] = np.r_[y, np.zeros(len(Xq))]
        tab = sdm.TableTensor.from_pandas(df=d, stypes={c: 'numerical' for c in d}, device='cpu'); nc = len(Xc)
        torch.manual_seed(seed)
        p = model(x_context=tab[:nc].drop_columns('target'), y_context=tab[:nc, 'target'], x_query=tab[nc:].drop_columns('target'), num_estimators=n_est)
        out.append(-p.to_pandas().values.astype(float).mean(1))
    return out
