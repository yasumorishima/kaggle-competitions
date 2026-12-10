#!/bin/sh
# main.ipynb is built by build.py (base_v8q.ipynb = the 0.730 v8 line + the pool pin cell + the distinct pair cell) and kept in the repo; at run time just check it is there.
set -e
D="$(dirname "$0")"
test -s "$D/main.ipynb"
grep -q "ours (yasunorim): pin the Open Pool to version 19" "$D/main.ipynb"
grep -q "ours (yasunorim): distinct pair rule" "$D/main.ipynb"
grep -q "ntl5-v8base-pin-distinct" "$D/main.ipynb"
grep -q '"id": "yasunorim/ntl5-v8base"' "$D/kernel-metadata.json"
