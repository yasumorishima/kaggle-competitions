#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxKN = coxN's files + knnsurv.py.
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm.py
sed '/^if __name__/,$d' "$S/knnsurv.py" > /tmp/knn.py
cat "$S/nvlib_n.py" /tmp/knn.py /tmp/tabm.py "$S/predict_coxKN.py" > "$D/main.py"
