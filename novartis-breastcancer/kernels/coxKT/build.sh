#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxKT = coxN + component KT, mode add.
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm_KT.py
grep -v 'from tabmember_shim import' "$S/kumomember.py" > /tmp/ktm_KT.py
sed 's/@KT_MODE@/add/' "$S/predict_coxKT.py" > /tmp/pred_KT.py
cat "$S/nvlib_n.py" /tmp/tabm_KT.py /tmp/ktm_KT.py /tmp/pred_KT.py > "$D/main.py"
