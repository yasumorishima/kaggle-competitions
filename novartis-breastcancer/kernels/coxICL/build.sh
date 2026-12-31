#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxICL = coxN's files + TabICL member.
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm_i.py
cat "$S/nvlib_n.py" /tmp/tabm_i.py "$S/predict_coxICL.py" > "$D/main.py"
