#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxKRC = coxKR + component KC, mode replace+cls.
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm_KRC.py
grep -v 'from tabmember_shim import' "$S/kumomember.py" > /tmp/ktm_KRC.py
sed 's/@KT_MODE@/replace+cls/' "$S/predict_coxKT.py" > /tmp/pred_KRC.py
cat "$S/nvlib_n.py" /tmp/tabm_KRC.py /tmp/ktm_KRC.py /tmp/pred_KRC.py > "$D/main.py"
