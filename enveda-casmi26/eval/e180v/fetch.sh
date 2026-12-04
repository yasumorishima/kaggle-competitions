#!/bin/bash
# usage: fetch.sh <kernel slug, e.g. casmi26-e3v-cpu400> <out dir (new, empty)>
# Downloads val_ranks.csv / val_summary.json / val_arms.json (/ val_parts.json for e180p) of a finished e3v kernel and prints the paired
# fw / fwfc stats, and for e180p kernels each part arm against its base per GL policy.
set -e
s=$1; d=$2; mkdir -p "$d"
curl -sS "https://www.kaggle.com/api/v1/kernels/output?userName=yasunorim&kernelSlug=$s" -o "$d/out.json"
python3 -I - "$d/out.json" "$d" <<'PY'
import json, sys, urllib.request
d = json.load(open(sys.argv[1]))
for f in d.get('files', []):
    if f['fileName'] in ('val_ranks.csv', 'val_summary.json', 'val_arms.json', 'val_parts.json'):
        urllib.request.urlretrieve(f['url'], sys.argv[2] + '/' + f['fileName'])
        print('got', f['fileName'])
PY
cat "$d/val_arms.json"; echo
python3 -I "$(dirname "$0")/pair_stats.py" "$d/val_ranks.csv"
[ -f "$d/val_parts.json" ] && cat "$d/val_parts.json"
for pol in h1n1 as355; do for part in dualfp fclc sdr all; do
  if head -1 "$d/val_ranks.csv" | grep -q "val_p_${pol}_${part}"; then
    echo "== $pol $part"; python3 -I "$(dirname "$0")/pair_stats.py" "$d/val_ranks.csv" "val_p_${pol}_base" "val_p_${pol}_${part}"; fi
done; done
