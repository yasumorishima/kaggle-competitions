#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxKRLS3T = coxKRLS + LimiX on survival at day 1095, mode replace+limix+ps+l1095.
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm_KRLS3T.py
grep -v 'from tabmember_shim import' "$S/kumomember.py" > /tmp/ktm_KRLS3T.py
sed 's/@KT_MODE@/replace+limix+ps+l1095/' "$S/predict_coxKT.py" > /tmp/pred_KRLS3T.py
cat "$S/nvlib_n.py" /tmp/tabm_KRLS3T.py /tmp/ktm_KRLS3T.py /tmp/pred_KRLS3T.py > "$D/main.py"; cat "$S/search1226/probe_trial.py" >> "$D/main.py"
