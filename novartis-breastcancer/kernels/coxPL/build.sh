#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxPL = coxN2's files + pairlin.py.
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm.py
sed '/^from nvlib_n import/d' "$S/nvlib_n2.py" > /tmp/nvn2.py
cat "$S/nvlib_n.py" /tmp/nvn2.py "$S/pairlin.py" /tmp/tabm.py "$S/predict_coxPL.py" > "$D/main.py"
