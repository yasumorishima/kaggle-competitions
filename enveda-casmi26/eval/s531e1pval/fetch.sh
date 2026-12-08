#!/bin/bash
# Fetch val_e1_summary.json / val_e1.csv of yasunorim/casmi26-s531e1-pval into a NEW empty folder and print the cap table.
#   bash fetch.sh <new empty folder>
set -e
OUT=$1; [ -n "$OUT" ] && [ ! -e "$OUT" ] || { echo "give a new folder"; exit 1; }
mkdir -p "$OUT"
curl -sS -m 120 "https://www.kaggle.com/api/v1/kernels/output?userName=yasunorim&kernelSlug=casmi26-s531e1-pval" -o "$OUT/out.json"
python3 -I - "$OUT" <<'PY'
import json, sys, subprocess, os
out = sys.argv[1]
d = json.load(open(os.path.join(out, 'out.json')))
open(os.path.join(out, 'log.txt'), 'w').write(d.get('log') or '')
for f in d.get('files') or []:
    n = f.get('fileName', '')
    if n.startswith('val_') and (n.endswith('.json') or n.endswith('.csv')):
        subprocess.run(['curl', '-sS', '-m', '300', '-L', '-o', os.path.join(out, os.path.basename(n)), f['url']], check=False)
p = os.path.join(out, 'val_e1_summary.json')
if not os.path.exists(p):
    print('no val_e1_summary.json (log tail):', (d.get('log') or '')[-800:]); sys.exit(1)
s = json.load(open(p))
print('status', s.get('status'), '| molecules', s.get('molecules'), '| weak', s.get('weak'), '| live cap15 == replay', s.get('live_cap15_equals_replay'))
print('gate_status', s.get('gate_status'), '| e1 reasons', s.get('e1_reasons'))
f = lambda v: (f"changed {v['changed']:3d} | made correct {v['made_correct']:2d} | broke {v['broke']:2d} | "
               f"MRR {v['mrr_base']:.4f}->{v['mrr_arm']:.4f} | d {v['mrr_diff_boot'][0]:+.4f} [{v['mrr_diff_boot'][1]:+.4f},{v['mrr_diff_boot'][2]:+.4f}] "
               f"| molecules {v['molecules_equiv']:+.2f}")
print('swap (post vs pre)    ', f(s['swap']))
for a, v in s['e1'].items():
    print(f'E1 {a:12s} vs post_swap', f(v))
for k, v in (s.get('e1_by_set') or {}).items():
    for a, w in v.items():
        print(f'  set {k} {a:12s}', f(w))
PY
