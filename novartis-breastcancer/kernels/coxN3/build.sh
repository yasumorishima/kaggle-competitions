#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code). coxN3 uses nvlib_n.py + nvlib_n2.py + nvlib_n3.py.
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm.py
sed '/^from nvlib_n import/d' "$S/nvlib_n2.py" > /tmp/nvn2.py
sed '/^from nvlib_n2 import/d' "$S/nvlib_n3.py" > /tmp/nvn3.py
cat "$S/nvlib_n.py" /tmp/nvn2.py /tmp/nvn3.py /tmp/tabm.py "$S/predict_coxN3.py" > "$D/main.py"
