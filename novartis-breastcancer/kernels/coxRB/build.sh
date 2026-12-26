#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxRB = coxN + rbcohort.py (component RB).
# usage: sh build.sh [scope=trial|all] [pre=False|True] [out_dir]
D=$(dirname "$0"); S="$D/../../src"; SC=${1:-trial}; PRE=${2:-False}; O=${3:-$D}
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm_rb.py
sed -e "s/^RB_SCOPE = .*/RB_SCOPE = '$SC'/" -e "s/^RB_PRE = .*/RB_PRE = $PRE/" "$S/predict_coxRB.py" > /tmp/pred_rb.py
cat "$S/nvlib_n.py" "$S/rbcohort.py" /tmp/tabm_rb.py /tmp/pred_rb.py > "$O/main.py"
