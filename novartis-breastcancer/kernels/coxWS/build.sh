#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxWS = coxN's files with predict_coxWS.py.
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm.py
cat "$S/nvlib_n.py" /tmp/tabm.py "$S/predict_coxWS.py" > "$D/main.py"
