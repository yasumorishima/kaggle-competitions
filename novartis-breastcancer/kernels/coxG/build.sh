#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code).
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm.py
cat "$S/nvlib.py" /tmp/tabm.py "$S/predict_coxG.py" > "$D/main.py"
