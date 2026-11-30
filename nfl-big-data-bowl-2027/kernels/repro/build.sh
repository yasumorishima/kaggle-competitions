#!/bin/sh
# The kernel runs the public-notebook draft as it stands in notebook/ (one source of truth; the copy is not committed).
set -e
D=$(dirname "$0")
cp "$D/../../notebook/bdb27_public.py" "$D/bdb27_public.py"
