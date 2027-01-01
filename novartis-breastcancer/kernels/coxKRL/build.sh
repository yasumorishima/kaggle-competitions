#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxKRL = coxKR + component LX, mode replace+limix.
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm_KRL.py
grep -v 'from tabmember_shim import' "$S/kumomember.py" > /tmp/ktm_KRL.py
sed 's/@KT_MODE@/replace+limix/' "$S/predict_coxKT.py" > /tmp/pred_KRL.py
cat "$S/nvlib_n.py" /tmp/tabm_KRL.py /tmp/ktm_KRL.py /tmp/pred_KRL.py > "$D/main.py"
