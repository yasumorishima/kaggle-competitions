#!/bin/sh
# variant of coxRB (see kernels/coxRB/build.sh): both strata, B2 + premenopausal contrasts
sh "$(dirname "$0")/../coxRB/build.sh" all True "$(dirname "$0")"
