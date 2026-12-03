#!/bin/bash
# usage: fetch.sh <kernel slug, e.g. casmi26-e3v-cpu400> <out dir (new, empty)>
# Downloads val_ranks.csv / val_summary.json / val_arms.json of a finished e3v kernel and prints the paired fw / fwfc stats.
set -e
s=$1; d=$2; mkdir -p "$d"
curl -sS "https://www.kaggle.com/api/v1/kernels/output?userName=yasunorim&kernelSlug=$s" -o "$d/out.json"
python3 -I - "$d/out.json" "$d" <<'PY'
import json, sys, urllib.request
d = json.load(open(sys.argv[1]))
for f in d.get('files', []):
    if f['fileName'] in ('val_ranks.csv', 'val_summary.json', 'val_arms.json'):
        urllib.request.urlretrieve(f['url'], sys.argv[2] + '/' + f['fileName'])
        print('got', f['fileName'])
PY
cat "$d/val_arms.json"; echo
python3 -I "$(dirname "$0")/pair_stats.py" "$d/val_ranks.csv"
