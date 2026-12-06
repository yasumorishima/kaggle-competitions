#!/bin/bash
# usage: chain.sh <task-slug> <out-dir> [models]   wait for creation, run the frontier models, fetch outputs
T=$1; O=$2; M=${3:-gemini-4-hydrogen,claude-sonnet-5-5-default,gpt-6.2-sol}; H=$(dirname "$0")
for i in $(seq 1 110); do s=$(python3 $H/kb.py get $T); case "$s" in *STATE_RUNNING*|*STATE_QUEUED*|*STATE_PENDING*|*RESOURCE_EXHAUSTED*) sleep 60;; *) break;; esac; done
case "$s" in *STATE_COMPLETED*) ;; *) echo "creation failed: ${s:0:1500}"; exit 1;; esac
python3 $H/kb.py run $T $M | head -c 300; echo; sleep 20
$H/fetch.sh $T $O
