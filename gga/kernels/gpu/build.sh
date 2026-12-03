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
#   sh build.sh rebuild base_v10.ipynb --fast --early -> v11gpu: v10gpu + start-up: the weight precache starts first (~45 s
#                                                    sooner) and a monitor logs memory and bytes read (no agent change)
if [ "$1" = "rebuild" ]; then
  BASE="$2"; shift 2; FLAGS=""
  for f in "$@"; do case "$f" in
    --fast) FLAGS="$FLAGS --locate --fast";; --locate) FLAGS="$FLAGS --locate";; --early) FLAGS="$FLAGS --early";;
    *) echo "unknown flag $f"; exit 2;; esac; done
  python3 -I "$D/patch.py" $FLAGS "$BASE" "$D/main.ipynb"
fi
test -s "$D/main.ipynb"
grep -q "\[ours\]" "$D/main.ipynb"
