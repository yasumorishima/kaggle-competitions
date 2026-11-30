#!/bin/sh
# main.ipynb in this folder = "GGA Agent 0.360+" by ozertuu, version 10 (Apache-2.0; credited in the notebook) + our patch.py.
# The author renamed the notebook after a weaker update, so version 10 can no longer be pulled by name; the built notebook
# is kept here (rebuild: python -I patch.py <saved v10 .ipynb> main.ipynb). Nothing to do at run time but check it is there.
set -e
test -s "$(dirname "$0")/main.ipynb"
grep -q "\[ours\]" "$(dirname "$0")/main.ipynb"
