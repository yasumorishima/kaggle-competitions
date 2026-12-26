#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxDPT = coxN's files + dptmember.py.
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm.py
sed '/^if __name__/,$d' "$S/dptmember.py" > /tmp/dptm.py
cat "$S/nvlib_n.py" /tmp/tabm.py /tmp/dptm.py "$S/predict_coxDPT.py" > "$D/main.py"
