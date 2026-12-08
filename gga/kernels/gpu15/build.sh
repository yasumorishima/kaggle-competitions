#!/bin/sh
# main.ipynb in this folder = "GGA Agent 0.429+" by ozertuu (team llmcini), version 22 (Kaggle public notebook,
# Apache-2.0; saved with a credit cell as base_429.ipynb) + our parts via patch15.py (see SOURCE.txt).
#   sh build.sh rebuild   -> v15gpu: base + FP8-PLE weights (F) + start-up monitor (S) + commit guard (G)
# At run time (no arguments) there is nothing to do but check that the notebook is there.
set -e
D="$(dirname "$0")"
if [ "$1" = "rebuild" ]; then
  python3 -I "$D/patch15.py" "$D/base_429.ipynb" "$D/main.ipynb"
fi
test -s "$D/main.ipynb"
grep -q "\[ours\]" "$D/main.ipynb"
