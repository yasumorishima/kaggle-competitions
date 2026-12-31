#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxW = coxN on the wide panel.
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm_w.py
cat "$S/nvlib_n.py" /tmp/tabm_w.py "$S/predict_coxW.py" > "$D/main.py"
