#!/bin/sh
# main.ipynb in this folder = "GGA Agent 0.360+" by ozertuu, version 10 (Apache-2.0; credited in the notebook) + our patch.py.
# The author renamed the notebook after a weaker update, so version 10 can no longer be pulled by name; the built notebook
# is kept here. Rebuild it from a saved pull of version 10:
#   sh build.sh rebuild base_v10.ipynb            -> v8gpu-b parts (coach ACT, screen reset on reload)
#   sh build.sh rebuild base_v10.ipynb --locate   -> v9gpu: the same + the character probe (locate_part.py)
#   sh build.sh rebuild base_v10.ipynb --fast     -> v10gpu: v9gpu + the fast layer (an open hold goes on through the
#                                                    think after a one-shot reply)
# At run time (no arguments) there is nothing to do but check that the notebook is there.
set -e
D="$(dirname "$0")"
if [ "$1" = "rebuild" ]; then
  if [ "$3" = "--fast" ]; then python3 -I "$D/patch.py" --locate --fast "$2" "$D/main.ipynb"
  elif [ "$3" = "--locate" ]; then python3 -I "$D/patch.py" --locate "$2" "$D/main.ipynb"; else python3 -I "$D/patch.py" "$2" "$D/main.ipynb"; fi
fi
test -s "$D/main.ipynb"
grep -q "\[ours\]" "$D/main.ipynb"
