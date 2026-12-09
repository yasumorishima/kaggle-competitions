#!/bin/sh
# main.ipynb in this folder = "GGA Agent 0.429+" by ozertuu (team llmcini), version 21 (the version that scored 0.429;
# Kaggle public notebook, Apache-2.0), code cells unchanged, with a credit cell on top (see SOURCE.txt).
# Run by the GHA before the push: checks that the code cells are still byte-identical to version 21 and that
# nothing of v15gpu's FP8-PLE swap is left.
set -e
D="$(dirname "$0")"
test -s "$D/main.ipynb"
python3 -I - "$D/main.ipynb" <<'PY'
import hashlib, json, sys
nb = json.load(open(sys.argv[1], encoding="utf-8"))
code = "\n".join(c["source"] if isinstance(c["source"], str) else "".join(c["source"])
                 for c in nb["cells"] if c["cell_type"] == "code")
h = hashlib.sha256(code.encode()).hexdigest()
assert h == "b26a93515de2e5df2706961fed3087212915a0e555ee81a5842b874f05f7e574", "code cells differ from ozertuu v21: " + h
assert "fp8ple" not in code.lower()
print("gpu16: code cells = ozertuu v21 (sha256 ok)")
PY
grep -q '"ozertuu/gga-sglang-cache-builder/3"' "$D/kernel-metadata.json"
