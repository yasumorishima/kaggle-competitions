#!/bin/sh
# CV kernel for component TS (LimiX-16M with retrieval, GPU). All own code; writes OOF npz files, no submission.
D=$(dirname "$0"); S="$D/../../src"
sed '/^if __name__/,$d' "$S/tabmember.py" > /tmp/tabm_TS.py
grep -v 'from tabmember_shim import' "$S/kumomember.py" > /tmp/ktm_TS.py
cat "$S/nvlib_n.py" /tmp/tabm_TS.py /tmp/ktm_TS.py "$S/search1226/kcv_tabstar.py" > "$D/main.py"
