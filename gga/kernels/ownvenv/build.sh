#!/bin/sh
# main.py = our gga/own/serve.py embedded + the venv-builder driver (gga/own/build.py venv)
set -e
python3 -I "$(dirname "$0")/../../own/build.py" venv
