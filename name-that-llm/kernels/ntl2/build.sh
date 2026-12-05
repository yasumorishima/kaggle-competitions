#!/bin/sh
# main.ipynb is built by build.py (base_l730.ipynb + ours) and kept in the repo; at run time just check it is there.
set -e
D="$(dirname "$0")"
test -s "$D/main.ipynb"
grep -q "ours (yasunorim" "$D/main.ipynb"
