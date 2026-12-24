#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxN uses nvlib_n.py.
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm.py
cat "$S/nvlib_n.py" /tmp/tabm.py "$S/predict_coxN.py" > "$D/main.py"
