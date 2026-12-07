#!/bin/sh
# main.ipynb is built by build.py (../ntl1/base_l730.ipynb + the ntl-conf hold-out cells) and kept in the repo; at run time just check it is there.
set -e
D="$(dirname "$0")"
test -s "$D/main.ipynb"
grep -q "ntl-conf hold-out, part 2" "$D/main.ipynb"
grep -q '"id": "yasunorim/ntl-conf-1"' "$D/kernel-metadata.json"
