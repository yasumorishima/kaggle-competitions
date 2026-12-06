#!/bin/sh
# main.ipynb in this folder = "GGA 0.399 | Thinking Coach, Fast Actor, Turn Mode" by kindasomethin, version 2
# (Apache-2.0; saved with a credit cell as base_399.ipynb) + our parts via patch14.py (see SOURCE.txt).
#   sh build.sh rebuild            -> v14gpu: base + start-up part (S) + turns auto-release (A) + clear field before typing (B), FULL_COMMIT on
#   sh build.sh rebuild --no-measure -> the same without FULL_COMMIT (the server starts only in the rerun)
# At run time (no arguments) there is nothing to do but check that the notebook is there.
set -e
D="$(dirname "$0")"
if [ "$1" = "rebuild" ]; then
  shift; FLAGS="--measure"
  for f in "$@"; do case "$f" in --no-measure) FLAGS="";; *) echo "unknown flag $f"; exit 2;; esac; done
  python3 -I "$D/patch14.py" $FLAGS "$D/base_399.ipynb" "$D/main.ipynb"
fi
test -s "$D/main.ipynb"
grep -q "\[ours\]" "$D/main.ipynb"
