#!/bin/sh
# main.ipynb in this folder = "GGA Agent 0.429+" by ozertuu (team llmcini), version 21 (the version that scored 0.429;
# Kaggle public notebook, Apache-2.0), code cells unchanged, with a credit cell on top and ONE added code cell of ours
# (the stuck escape, first line "# v16gpu own part", right after the QwenAgent cell; see SOURCE.txt).
# Run by the GHA before the push: checks that the public code cells are still byte-identical to version 21, that our
# cell is the reviewed one and sits before the cell that takes MODEL_AGENT = QwenAgent, and that nothing of v15gpu's
# FP8-PLE swap is left.
set -e
D="$(dirname "$0")"
test -s "$D/main.ipynb"
python3 -I - "$D/main.ipynb" <<'PY'
import hashlib, json, sys
nb = json.load(open(sys.argv[1], encoding="utf-8"))
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
cells = [src(c) for c in nb["cells"] if c["cell_type"] == "code"]
own = [i for i, s in enumerate(cells) if s.startswith("# v16gpu own part")]
assert len(own) == 1, "expected exactly one own cell, found %d" % len(own)
i = own[0]
base = cells[:i] + cells[i + 1:]
h = hashlib.sha256("\n".join(base).encode()).hexdigest()
assert h == "b26a93515de2e5df2706961fed3087212915a0e555ee81a5842b874f05f7e574", "public code cells differ from ozertuu v21: " + h
ho = hashlib.sha256(cells[i].encode()).hexdigest()
assert ho == "4f22b10f390925f3e5321855d2c3da67fcccb321e0965d69fad6aab98a600038", "own cell changed: " + ho
assert "class QwenAgent:" in cells[i - 1], "own cell must follow the QwenAgent cell"
assert any(s.startswith("MODEL_AGENT = QwenAgent") for s in cells[i + 1:]), "MODEL_AGENT cell must come after the own cell"
assert "fp8ple" not in "\n".join(cells).lower()
print("gpu16: public code cells = ozertuu v21 (sha256 ok), own cell ok (stuck escape)")
PY
grep -q '"ozertuu/gga-sglang-cache-builder/3"' "$D/kernel-metadata.json"
