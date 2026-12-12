"""Turn build.py's *_summary.json into a small per-n CSV + range table (own data only).

Usage: python3 summarize.py SUMMARY.json OUT_DIR
"""
import csv
import json
import math
import os
import sys
from collections import Counter


def main():
    d = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'per_n.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['n', 'L', 'score', 'grid_score', 'family', 'own_check_ok'])
        for e in d:
            n = e['n']
            g = math.ceil(math.sqrt(n) - 1e-12)
            w.writerow([n, f"{e['L']:.12f}", f"{e['L'] / math.sqrt(n) - 1:.9f}",
                        f'{g / math.sqrt(n) - 1:.9f}', e['family'], e['ok']])
    lines = ['range,score,grid,gain,improved_n']
    for lo in range(0, 1000, 100):
        part = d[lo:lo + 100]
        s = sum(e['L'] / math.sqrt(e['n']) - 1 for e in part)
        g = sum(math.ceil(math.sqrt(e['n']) - 1e-12) / math.sqrt(e['n']) - 1 for e in part)
        imp = sum(1 for e in part if e['L'] < math.ceil(math.sqrt(e['n']) - 1e-12) - 1e-6)
        lines.append(f'{lo + 1}-{lo + 100},{s:.4f},{g:.4f},{g - s:.4f},{imp}')
    tot = sum(e['L'] / math.sqrt(e['n']) - 1 for e in d)
    grid = sum(math.ceil(math.sqrt(e['n']) - 1e-12) / math.sqrt(e['n']) - 1 for e in d)
    lines.append(f'all,{tot:.4f},{grid:.4f},{grid - tot:.4f},'
                 f"{sum(1 for e in d if e['L'] < math.ceil(math.sqrt(e['n']) - 1e-12) - 1e-6)}")
    # gain by family (score saved vs grid)
    fam = Counter()
    cnt = Counter()
    for e in d:
        n = e['n']
        g = math.ceil(math.sqrt(n) - 1e-12) / math.sqrt(n) - 1
        s = e['L'] / math.sqrt(n) - 1
        if s < g - 1e-9:
            fam[e['family']] += g - s
            cnt[e['family']] += 1
    lines.append('')
    lines.append('family,n_count,gain_vs_grid')
    for k, v in fam.most_common():
        lines.append(f'{k},{cnt[k]},{v:.4f}')
    open(os.path.join(out, 'ranges.csv'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
