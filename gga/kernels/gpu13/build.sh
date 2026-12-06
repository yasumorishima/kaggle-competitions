#!/bin/sh
# main.ipynb in this folder = "GGA 0.388 | Stateful Thinking Coach + Fast Actor" by kindasomethin, version 2
# (Apache-2.0; saved with a credit cell as base_388.ipynb) + one part via patch13.py: alexchilton's
# "Failure Notes + Two Frames" (credited; see SOURCE.txt). FULL_COMMIT stays False as in the base.
#   sh build.sh rebuild  -> v13gpu
# At run time (no arguments) there is nothing to do but check that the notebook is there.
set -e
D="$(dirname "$0")"
if [ "$1" = "rebuild" ]; then
  python3 -I "$D/patch13.py" "$D/base_388.ipynb" "$D/main.ipynb"
fi
test -s "$D/main.ipynb"
grep -q "\[ours\]" "$D/main.ipynb"
