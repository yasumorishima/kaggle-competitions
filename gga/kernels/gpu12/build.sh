#!/bin/sh
# main.ipynb in this folder = "GGA 0.388 | Stateful Thinking Coach + Fast Actor" by kindasomethin, version 2
# (Apache-2.0; saved with a credit cell as base_388.ipynb) + our one part via patch12.py (see SOURCE.txt).
#   sh build.sh rebuild            -> v12gpu: base + start-up part + FULL_COMMIT on (commit log shows the start-up time)
#   sh build.sh rebuild --no-measure -> the same without FULL_COMMIT (the server starts only in the rerun)
# At run time (no arguments) there is nothing to do but check that the notebook is there.
set -e
D="$(dirname "$0")"
if [ "$1" = "rebuild" ]; then
  shift; FLAGS="--measure"
  for f in "$@"; do case "$f" in --no-measure) FLAGS="";; *) echo "unknown flag $f"; exit 2;; esac; done
  python3 -I "$D/patch12.py" $FLAGS "$D/base_388.ipynb" "$D/main.ipynb"
fi
test -s "$D/main.ipynb"
grep -q "\[ours\]" "$D/main.ipynb"
