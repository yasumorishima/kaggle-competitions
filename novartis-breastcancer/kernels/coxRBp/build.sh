#!/bin/sh
# variant of coxRB (see kernels/coxRB/build.sh)
sh "$(dirname "$0")/../coxRB/build.sh" trial True "$(dirname "$0")"
