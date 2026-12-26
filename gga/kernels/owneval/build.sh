#!/bin/sh
# main.py = kernels/sub/header.py + our gga/own/ files embedded + a driver (gga/own/build.py eval);
# eval.env (if present) says which sides, games and minutes are compared
set -e
D="$(dirname "$0")"
if [ -f "$D/eval.env" ]; then set -a; . "$D/eval.env"; set +a; fi
python3 -I "$D/../../own/build.py" eval
