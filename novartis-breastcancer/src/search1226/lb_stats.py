"""(12-31) Statistics of all public-LB submissions of novartis-breastcancer (rules: >=5 new scores -> analyse).
Input: the submissions list sorted by publicScore (unrounded order, displayed 2 decimals). Output: tables to stdout.
usage: python3 lb_stats.py <subs_sorted.json>"""
import sys, json, re, numpy as np
from scipy.stats import mannwhitneyu
subs = json.load(open(sys.argv[1]))
order = [re.match(r'\s*(cox\w+)', s.get('description') or '').group(1).rstrip(':') for s in subs if s.get('publicScore')]
rank = {v: i + 1 for i, v in enumerate(order)}; N = len(order)
print('n', N, 'order', ' > '.join(order))
# parent of each version (the version it modified) and the kind of the modification
P = {'coxA': ('cox0', 'constraint'), 'coxB': ('coxA', 'features'), 'coxC': ('coxB', 'members'), 'coxD': ('coxC', 'prior'),
     'coxF': ('coxD', 'features'), 'coxG': ('coxD', 'pretrained'), 'coxJ': ('coxG', 'features'), 'coxM': ('coxJ', 'features'),
     'coxS': ('coxG', 'trial-split'), 'coxL': ('coxG', 'prior'), 'coxK': ('coxG', 'members'), 'coxN': ('coxG', 'rule-removal'),
     'coxN2': ('coxN', 'features'), 'coxPL': ('coxN2', 'simplify'), 'coxKN': ('coxN', 'members'), 'coxWSm': ('coxN', 'members'),
     'coxHT': ('coxN', 'members'), 'coxDPT': ('coxN', 'pretrained'), 'coxRB': ('coxN', 'trial-calib'),
     'coxRBp': ('coxRB', 'trial-calib'), 'coxRBa': ('coxRB', 'trial-calib'), 'coxW': ('coxN', 'features'),
     'coxICL': ('coxN', 'pretrained'), 'coxKT': ('coxN', 'pretrained'), 'coxKR': ('coxN', 'pretrained'), 'coxKRC': ('coxKR', 'target'),
     'coxKRL': ('coxKR', 'pretrained'), 'coxKRLS': ('coxKRL', 'target'), 'coxKRLS3': ('coxKRLS', 'target')}
kinds = {}
print('\nchild vs parent (rank, lower = better)')
for c, (p, k) in P.items():
    if c in rank and p in rank:
        d = rank[c] - rank[p]; kinds.setdefault(k, []).append(d); print(f'  {c:7s} {rank[c]:2d}  parent {p:6s} {rank[p]:2d}  d {d:+d}  {k}')
print('\nby kind: mean rank change (n)')
for k, v in sorted(kinds.items(), key=lambda kv: np.mean(kv[1])): print(f'  {k:13s} {np.mean(v):+5.1f} ({len(v)})')
up = sum(1 for v in kinds.values() for d in v if d < 0); tot = sum(len(v) for v in kinds.values())
print(f'children above their parent: {up}/{tot}')
tab = [v for v in order if v not in ('cox0', 'coxA', 'coxB', 'coxC', 'coxD', 'coxF')]
non = [v for v in order if v not in tab]
u = mannwhitneyu([rank[v] for v in tab], [rank[v] for v in non], alternative='less')
print(f'\nTabPFN lineage mean rank {np.mean([rank[v] for v in tab]):.1f} (n {len(tab)}) vs before {np.mean([rank[v] for v in non]):.1f} (n {len(non)}); Mann-Whitney p {u.pvalue:.4f}')
# noise model: versions with equal true score, pairwise public difference SD 0.0036 (registry ~200 + trial ~120, correlated predictions)
rng = np.random.default_rng(0); sd = 0.0036 / np.sqrt(2)
R = rng.normal(0, sd, (20000, N)); rngs = R.max(1) - R.min(1)
print(f'pure-noise range of {N} versions: median {np.median(rngs):.4f}, 90% [{np.quantile(rngs,.05):.4f}, {np.quantile(rngs,.95):.4f}]')
# chance that a version chosen as the best of the first k stays above all of m later children (selection effect)
