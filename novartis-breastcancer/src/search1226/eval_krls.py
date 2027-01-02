"""(01-01) Paired evaluation on the coxKRLS base (own4 zN + 2 x Kumo medium + LimiX-16M + PS Kumo + PS LimiX, fold ranks).
Each candidate file in nv-kumo/ (key 'kt', one per seed: <stem>_<seed>.npz) is added at weight 1, with a shuffled control.
NV_BASE=krls3 adds the LimiX day-1095 survival member to the base. usage: eval_krls.py seeds out.tsv stem [stem ...]
A stem written old=new (01-02) replaces that base member (same weight) instead of adding."""
import sys, os, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
R = '/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'; TK = '/tmp/claude-0/s/189823155264/scratchpad/tasks'; KD = TK + '/nv-kumo/'
b = pd.read_csv(f'{R}/train.csv'); t = b.PROGRESSDAY.values.astype(float); e = b.PROGRESS.values.astype(int); n = len(t)
pre = (b.MENOSTAT == 1).values; fulv = (~pre) & (b.THERAPY1 == 1).values; weq = np.zeros(n)
for m in (pre, fulv, ~(pre | fulv)): weq[m] = 1 / m.sum()
ev = np.where(e == 1)[0]; J = [np.where(t > t[i])[0] for i in ev]
def cw(r, w):
    num = den = 0.0
    for i, j in zip(ev, J):
        if len(j) == 0: continue
        ww = w[i] * w[j]; d = r[i] - r[j]; num += np.sum(ww * ((d > 0) + 0.5 * (d == 0))); den += np.sum(ww)
    return num / den
zN = np.load(f'{TK}/nv-coxN2/ref_oof.npz'); rng = np.random.default_rng(5); rows = []
for s in [int(x) for x in sys.argv[1].split(',')]:
    f = list(StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), e))
    def frk(v):
        o = np.empty(n)
        for _, va in f: o[va] = rankdata(v[va]) / len(va)
        return o
    L = lambda nm: frk(np.load(KD + nm)['kt'])
    S = zN[f'0_{s}'] + 2 * L(f'kt_m_{s}.npz') + L(f'lx_{s}.npz') + L(f'ps_kumo_{s}.npz') + L(f'ps_limix_{s}.npz')
    if os.environ.get('NV_BASE') == 'krls3': S = S + L(f'ps1095_limix_{s}.npz')
    WB = {'kt_m': 2.0, 'lx': 1.0, 'ps_kumo': 1.0, 'ps_limix': 1.0, 'ps1095_limix': 1.0}
    for stem in sys.argv[3:]:
        if '=' in stem:                      # replace a base member
            old, new = stem.split('='); S0 = S - WB[old] * L(f'{old}_{s}.npz'); r = WB[old] * L(f'{new}_{s}.npz'); sh = r.copy()
            for _, va in f: sh[va] = rng.permutation(sh[va])
            for nm, v in ((f'{old}->{new}', S0 + r), (f'{old}->{new} shuffled', S0 + sh)):
                rows.append(dict(seed=s, ver=nm, obs=round(cw(v, np.ones(n)) - cw(S, np.ones(n)), 4), weq=round(cw(v, weq) - cw(S, weq), 4)))
            continue
        r = L(f'{stem}_{s}.npz'); sh = r.copy()
        for _, va in f: sh[va] = rng.permutation(sh[va])
        for nm, v in ((f'+{stem}', S + r), (f'+{stem} shuffled', S + sh), (f'single {stem}', r)):
            rows.append(dict(seed=s, ver=nm, obs=round(cw(v, np.ones(n)) - (0 if nm.startswith('single') else cw(S, np.ones(n))), 4),
                             weq=round(cw(v, weq) - (0 if nm.startswith('single') else cw(S, weq)), 4)))
T = pd.DataFrame(rows); pd.set_option('display.width', 200)
print(T.pivot_table(index='ver', columns='seed', values=['obs', 'weq']).to_string()); print(T.groupby('ver')[['obs', 'weq']].agg(['mean', 'min', 'max']).round(4).to_string())
T.to_csv(sys.argv[2], sep='\t', index=False)
