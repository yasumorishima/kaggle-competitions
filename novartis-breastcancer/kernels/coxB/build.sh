#!/bin/sh
# Assemble the single-file Kaggle script from the repo sources (all own code).
D=$(dirname "$0"); S="$D/../../src"
cat "$S/nvlib.py" "$S/predict_coxB.py" > "$D/main.py"
