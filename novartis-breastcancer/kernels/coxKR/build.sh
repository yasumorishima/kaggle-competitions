#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxKR = coxN + component KT, mode replace.
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm_KR.py
grep -v 'from tabmember_shim import' "$S/kumomember.py" > /tmp/ktm_KR.py
sed 's/@KT_MODE@/replace/' "$S/predict_coxKT.py" > /tmp/pred_KR.py
cat "$S/nvlib_n.py" /tmp/tabm_KR.py /tmp/ktm_KR.py /tmp/pred_KR.py > "$D/main.py"
