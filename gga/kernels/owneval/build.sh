#!/bin/sh
# main.py = kernels/sub/header.py + our gga/own/ files embedded + a driver (gga/own/build.py eval)
set -e
python3 -I "$(dirname "$0")/../../own/build.py" eval
