#!/bin/sh
# main.ipynb is built by build.py (../ntl1/base_l730.ipynb + the pool pin cell + the distinct pair cell) and kept in the repo; at run time just check it is there.
set -e
D="$(dirname "$0")"
test -s "$D/main.ipynb"
grep -q "ours (yasunorim): pin the Open Pool to version 19" "$D/main.ipynb"
grep -q "ours (yasunorim): distinct pair rule" "$D/main.ipynb"
grep -q '"id": "yasunorim/ntl4-pin-distinct"' "$D/kernel-metadata.json"
