#!/bin/bash
# usage: fetch.sh <task-slug> <out-dir>   wait for all runs of the task, then download each run's output zip
T=$1; O=$2; mkdir -p "$O"
for i in $(seq 1 100); do
  s=$(python3 "$(dirname "$0")/kb.py" call ListBenchmarkTaskRuns "{\"taskSlug\":{\"taskSlug\":\"$T\"}}")
  case "$s" in *STATE_RUNNING*|*STATE_QUEUED*|*STATE_PENDING*|*STATE_SCHEDULED*|*RESOURCE_EXHAUSTED*) sleep 60;; *) break;; esac
done
echo "$s" > "$O/runs.json"
python3 - "$O" <<'P'
import json,sys,subprocess,os
o=sys.argv[1]; d=json.load(open(o+'/runs.json'))
for r in d.get('runs',[]):
    z=f"{o}/{r['id']}_{r['modelVersionSlug']}.zip"
    c=subprocess.run(["curl","-sS","-L","-m","120","-u",":","-X","POST","-H","Content-Type: application/json","-d",json.dumps({"runId":r['id']}),"-o",z,"-w","%{http_code}","https://www.kaggle.com/api/v1/benchmarks.BenchmarkTasksApiService/DownloadBenchmarkTaskRunOutput"],capture_output=True,text=True).stdout
    print(r['id'],r['modelVersionSlug'],r['state'].split('_')[-1],'cost $%.3f'%(r.get('usage',{}).get('costNanodollars',0)/1e9),c,os.path.getsize(z) if os.path.exists(z) else 0)
P
