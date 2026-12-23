#!/bin/bash
# Rebuild the NTL out-of-fold base that every part is judged on, from what refetch.py fetched (about 7 minutes on 4 cores).
#   bash ntl_oof_base.sh SCRATCHPAD      correct when it prints cur_best 0.6016 and gain 0.0552 for "both"
set -e
S=$(realpath "$1"); D=$S/data/ntl; R=$(realpath "$(dirname "$0")/../../name-that-llm"); T=$D/dbt/in/name-that-llm/train.csv; O=$D/ntl9qlr_out1219/files/ntl9
mkdir -p "$(dirname "$T")" "$(dirname "$O")" $D/famev1210 $D/conf1212 $D/qlr4_1219 $D/qlr1219 $S/tasks/ntl
cp $D/train/x/train.csv "$T"; cp -r $D/ntl9-qlr/ntl9 "$(dirname "$O")/"; cp $D/ntl-qlr4-train/qlr/* $D/qlr4_1219/; cp $D/ntl-qlr-train/qlr/* $D/qlr1219/
cd $R/tools
python3 -I -W ignore own_famev_oof.py "$T" "$O" $D/pool_v19/ntl_open_pool.parquet $D/famev1210
python3 -I -W ignore p18_confusion.py "$T" "$O" $D/famev1210/own_famev_evidence.npz $D/conf1212/p18_confusion.json
S=$S R=$R python3 -I -W ignore ntl12_oof.py $D/ntl12-flash-train/lik $D/ntl12-glm53-train/lik $S/tasks/ntl/check.json > /dev/null
python3 -c "import json;d=json.load(open('$S/tasks/ntl/check.json'));print('cur_best',d['cur_best'],'both',d['both']['gain'],d['both']['ci'])"
