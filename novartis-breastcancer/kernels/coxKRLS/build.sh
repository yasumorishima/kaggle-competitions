#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxKRLS = coxKRL + component PS, mode replace+limix+ps.
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm_KRLS.py
grep -v 'from tabmember_shim import' "$S/kumomember.py" > /tmp/ktm_KRLS.py
sed 's/@KT_MODE@/replace+limix+ps/' "$S/predict_coxKT.py" > /tmp/pred_KRLS.py
cat "$S/nvlib_n.py" /tmp/tabm_KRLS.py /tmp/ktm_KRLS.py /tmp/pred_KRLS.py > "$D/main.py"
