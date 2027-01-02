"""Component KT (01-01): NVIDIA Kumo Tabular (weights OpenMDW-1.1, structured-data-models 0.4.0 Apache 2.0; private dataset
yasunorim/nv-kumo) regressing our own jackknife pseudo-values of the restricted mean PFS (tabmember.pseudo_rmst, tau = 0.7
quantile of the event times) on the same columns as the TabPFN member. Nothing is trained: the training patients are the
in-context examples. Risk = -mean of the 999 predicted quantiles."""
import os
import numpy as np


def _ckpt(kd, filename):
    import glob
    name = filename.replace('/', '_')
    c = [os.path.join(kd, name)] + sorted(glob.glob('/kaggle/input/**/' + name, recursive=True))
    return next(x for x in c if os.path.exists(x))


def kt_setup(kd, size='medium', task='regression'):
    """install the wheel from the dataset dir kd and return a loaded model (no internet)"""
    import glob, subprocess, sys
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps'] + glob.glob(os.path.join(kd, 'structured_data_models-*.whl')), check=True)
    import torch, sdm, sdm.models.kumo.tabular.model as km
    km.download_checkpoint = lambda **k: _ckpt(kd, k['filename'])
    torch.set_grad_enabled(False)
    return sdm.models.KumoTabular(task=task, size=size, device='cpu')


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


def kc_risk(model, Xtr, ttr, etr, Xvas, n_est=8, seed=0, days=(365, 730, 1095)):
    """component KC (01-01): the classifier form. For each day H, context = training patients whose status at H is known
    (progressed by H, or followed past H), label = progressed by H; risk = mean P(progressed) over the three days."""
    import pandas as pd, torch, sdm
    Xc = np.asarray(Xtr, float); ttr = np.asarray(ttr, float); etr = np.asarray(etr)
    out = []
    for Xq in Xvas:
        Xq = np.asarray(Xq, float); r = np.zeros(len(Xq))
        for H in days:
            use = (ttr > H) | (etr == 1)
            lab = np.where((etr[use] == 1) & (ttr[use] <= H), 'yes', 'no')
            d = pd.DataFrame(np.vstack([Xc[use], Xq]), columns=[f'c{j}' for j in range(Xc.shape[1])])
            d['target'] = np.r_[lab, np.full(len(Xq), 'no')].astype(object)
            st = {c: 'numerical' for c in d}; st['target'] = 'categorical'
            tab = sdm.TableTensor.from_pandas(df=d, stypes=st, device='cpu'); nc = int(use.sum())
            torch.manual_seed(seed)
            p = model(x_context=tab[:nc].drop_columns('target'), y_context=tab[:nc, 'target'], x_query=tab[nc:].drop_columns('target'), num_estimators=n_est)
            r += p.to_pandas()['yes'].values.astype(float) / len(days)
        out.append(r)
    return out


def lx_setup(retrieval=False):
    """component LX (01-01): LimiX-16M from the private dataset yasunorim/nv-limix (Built with StableAI LimiX; weights under the
    Stable AI licence v1.0, inference code github.com/limix-ldm/LimiX at 61ede97, Apache-2.0). Returns a predictor."""
    import glob, sys, zipfile, torch
    ck = sorted(glob.glob('/kaggle/input/**/LimiX-16M.ckpt', recursive=True)) or [os.environ.get('NV_LIMIX_CKPT', '')]
    d = os.path.dirname(ck[0]); code = '/kaggle/working/limix_code' if os.path.isdir('/kaggle/working') else os.path.join(d, 'code')
    ex = sorted(glob.glob(os.path.join(d, '**', 'inference', 'predictor.py'), recursive=True))
    if ex:                      # Kaggle unpacks uploaded zip files
        code = os.path.dirname(os.path.dirname(ex[0]))
    elif not os.path.isdir(os.path.join(code, 'inference')):
        zipfile.ZipFile(os.path.join(d, 'limix_code.zip')).extractall(code)
    sys.path.insert(0, code)
    for k, v in dict(RANK='0', WORLD_SIZE='1', MASTER_ADDR='127.0.0.1', MASTER_PORT='29500').items(): os.environ.setdefault(k, v)
    from inference.predictor import LimiXPredictor
    if retrieval:               # (01-02) sample retrieval needs a GPU (the predictor refuses it on CPU)
        return LimiXPredictor(device=torch.device('cuda'), model_path=ck[0], inference_config=os.path.join(code, 'config', 'reg_default_16M_retrieval.json'))
    return LimiXPredictor(device=torch.device('cpu'), model_path=ck[0], mix_precision=False, inference_config=os.path.join(code, 'config', 'reg_default_noretrieval.json'))


def lx_risk(model, Xtr, ttr, etr, Xq, q=0.7):
    """same own RMST pseudo-values as KT, standardised (the predictor expects a standardised target); risk = - prediction."""
    y = pseudo_rmst(ttr, etr, float(np.quantile(ttr[etr == 1], q))); ys = (y - y.mean()) / y.std()
    return -np.asarray(model.predict(np.asarray(Xtr, float), ys, np.asarray(Xq, float), task_type='Regression'), float).ravel()


def pseudo_surv(t, e, h=730.0):
    """component PS (01-01): jackknife pseudo-value of the Kaplan-Meier survival at day h (a second target)."""
    t = np.asarray(t, float); e = np.asarray(e)
    def km_at(tt, ee):
        s = 1.0
        for u in np.unique(tt[(ee == 1) & (tt <= h)]):
            s *= 1 - np.sum((tt == u) & (ee == 1)) / np.sum(tt >= u)
        return s
    n = len(t); full = km_at(t, e); m = np.ones(n, bool); out = np.empty(n)
    for i in range(n):
        m[i] = False; out[i] = n * full - (n - 1) * km_at(t[m], e[m]); m[i] = True
    return out


def kt_risk_y(model, Xtr, y, Xq, n_est=8, seed=0):
    """Kumo Tabular on a given target y; risk = - mean predicted quantile."""
    import pandas as pd, torch, sdm
    Xc = np.asarray(Xtr, float); Xq = np.asarray(Xq, float)
    d = pd.DataFrame(np.vstack([Xc, Xq]), columns=[f'c{j}' for j in range(Xc.shape[1])]); d['target'] = np.r_[y, np.zeros(len(Xq))]
    tab = sdm.TableTensor.from_pandas(df=d, stypes={c: 'numerical' for c in d}, device='cpu'); nc = len(Xc); torch.manual_seed(seed)
    p = model(x_context=tab[:nc].drop_columns('target'), y_context=tab[:nc, 'target'], x_query=tab[nc:].drop_columns('target'), num_estimators=n_est)
    return -p.to_pandas().values.astype(float).mean(1)


def lx_risk_y(model, Xtr, y, Xq):
    ys = (y - y.mean()) / y.std()
    return -np.asarray(model.predict(np.asarray(Xtr, float), ys, np.asarray(Xq, float), task_type='Regression'), float).ravel()
