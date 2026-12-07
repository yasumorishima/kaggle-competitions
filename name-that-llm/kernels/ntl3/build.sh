#!/bin/sh
# main.ipynb is built by build.py (../ntl1/base_l730.ipynb + the V1 guard cell) and kept in the repo; at run time just check it is there.
set -e
D="$(dirname "$0")"
test -s "$D/main.ipynb"
grep -q "ours (yasunorim): V1 guard" "$D/main.ipynb"
grep -q '"id": "yasunorim/ntl3-guard"' "$D/kernel-metadata.json"
