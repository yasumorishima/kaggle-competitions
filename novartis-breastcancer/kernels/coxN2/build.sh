#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxN2 uses nvlib_n.py + nvlib_n2.py.
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm.py
sed '/^from nvlib_n import/d' "$S/nvlib_n2.py" > /tmp/nvn2.py
cat "$S/nvlib_n.py" /tmp/nvn2.py /tmp/tabm.py "$S/predict_coxN2.py" > "$D/main.py"
