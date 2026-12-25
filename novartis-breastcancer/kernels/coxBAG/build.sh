#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxBAG = coxN files with predict_coxBAG.py (GBDT and forest averaged over 5 seeds).
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm.py
cat "$S/nvlib_n.py" /tmp/tabm.py "$S/predict_coxBAG.py" > "$D/main.py"
