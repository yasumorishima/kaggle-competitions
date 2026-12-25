"""Component NN (12-25): own small neural Cox model (DeepSurv-style: Faraggi & Simon 1995, Katzman 2018) as one more
non-linear member, different in kind from the GBDT and the forest (smooth interactions of all columns at once).
All code own (torch only for autograd). Settings fixed before measuring:
  input  = the TabPFN member's columns; median imputation, standardisation and clipping at +-5 fitted on the training rows;
  net    = d -> 32 (ReLU, dropout 0.2) -> 1, Adam lr 1e-3, weight decay 1e-3, full batch, Breslow partial likelihood;
  bags   = 8; each bag holds out a stratified 20% of the training rows and keeps the epoch (<= 400) with the best
           held-out partial likelihood; the 8 outputs (standardised per bag) are averaged. Risk = output."""
import numpy as np


def _cox_nll(eta, t, e):
    import torch
    o = torch.argsort(t, descending=True)
    eta, e = eta[o], e[o]
    lse = torch.logcumsumexp(eta, 0)              # ties: Breslow (risk set includes all later-or-equal times by order)
    return -((eta - lse) * e).sum() / e.sum().clamp(min=1)


def nn_risk(Xtr, ttr, etr, Xvas, seed=0, bags=8, hidden=32, epochs=400, threads=2):
    import torch
    torch.set_num_threads(threads)
    Xtr = np.asarray(Xtr, float); med = np.nanmedian(Xtr, 0); med = np.where(np.isfinite(med), med, 0.0)
    prep = lambda X: np.where(np.isnan(np.asarray(X, float)), med, np.asarray(X, float))
    Z = prep(Xtr); mu = Z.mean(0); sd = Z.std(0); sd[sd == 0] = 1
    sc = lambda X: torch.tensor(np.clip((prep(X) - mu) / sd, -5, 5), dtype=torch.float32)
    X = sc(Xtr); T = torch.tensor(np.asarray(ttr, float)); E = torch.tensor(np.asarray(etr, float))
    Xv = [sc(x) for x in Xvas]
    rng = np.random.default_rng(seed); n = len(T); outs = [np.zeros(len(x)) for x in Xvas]
    etr = np.asarray(etr)
    for b in range(bags):
        torch.manual_seed(seed * 100 + b)
        ho = np.zeros(n, bool)
        for cls in (0, 1):
            idx = np.where(etr == cls)[0]; ho[rng.choice(idx, int(round(0.2 * len(idx))), replace=False)] = True
        fi, hi = torch.tensor(np.where(~ho)[0]), torch.tensor(np.where(ho)[0])
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(), torch.nn.Dropout(0.2),
                                  torch.nn.Linear(hidden, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3)
        best, state = np.inf, None
        for ep in range(epochs):
            net.train(); opt.zero_grad()
            loss = _cox_nll(net(X[fi]).squeeze(1), T[fi], E[fi]); loss.backward(); opt.step()
            if ep % 5 == 4:
                net.eval()
                with torch.no_grad():
                    v = float(_cox_nll(net(X[hi]).squeeze(1), T[hi], E[hi]))
                if v < best:
                    best, state = v, {k: x.clone() for k, x in net.state_dict().items()}
        net.load_state_dict(state); net.eval()
        with torch.no_grad():
            ref = net(X).squeeze(1).numpy(); m0, s0 = ref.mean(), ref.std() + 1e-9
            for j, x in enumerate(Xv):
                outs[j] += (net(x).squeeze(1).numpy() - m0) / s0 / bags
    return outs


if __name__ == '__main__':
    # OOF of the member: python3 -I mlpsurv.py <src_dir> <data_root> <out.npz> [seeds=100,101,102] [folds=std|logo3]
    import sys, os, time
    sys.path.insert(0, sys.argv[1])
    from autocv import Data, columns, recipe
    from sklearn.model_selection import StratifiedKFold
    D = Data(sys.argv[2]); r = recipe({'kappa': 0.5, 'members': ['cox', 'wb', 'gb', 'rsf']})
    FR, FS = D.frames(r['late']); cols = columns(FR, r); n = len(D.t)
    seeds = [int(s) for s in (sys.argv[4] if len(sys.argv) > 4 else '100,101,102').split(',')]
    mode = sys.argv[5] if len(sys.argv) > 5 else 'std'
    res = {}
    for s in seeds:
        if mode == 'logo3':
            pre = (D.base['MENOSTAT'] == 1).values; fulv = (~pre) & (D.base['THERAPY1'] == 1).values
            g = np.where(pre, 0, np.where(fulv, 1, 2)); fl = [(np.where(g != k)[0], np.where(g == k)[0]) for k in range(3)]
        else:
            fl = list(StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), D.e))
        a, b = np.full(n, np.nan), np.full(n, np.nan)
        for tr, va in fl:
            t0 = time.time()
            a[va], b[va] = nn_risk(FR[cols].values[tr], D.t[tr], D.e[tr], [FR[cols].values[va], FS[cols].values[va]], seed=s)
            print(s, len(cols), 'cols', round(time.time() - t0, 1), 's', flush=True)
        res[f'real_{s}'], res[f'sim_{s}'] = a, b
        np.savez(sys.argv[3], **res)
