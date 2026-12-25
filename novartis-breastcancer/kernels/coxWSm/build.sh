#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxWSm = coxN + grpmem.py member WS.
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm.py
sed '/^if __name__/,$d' "$S/grpmem.py" > /tmp/grpm.py
sed "s/^GRP_KIND = .*/GRP_KIND = 'WS'/" "$S/predict_coxGRP.py" > /tmp/pred_grp.py
cat "$S/nvlib_n.py" /tmp/grpm.py /tmp/tabm.py /tmp/pred_grp.py > "$D/main.py"
