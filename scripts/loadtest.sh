#!/usr/bin/env bash
# Step 4: start the service with a given ranker, load-test it open-loop, stop it.
# Usage: bash scripts/loadtest.sh <ranker> <student_device> <tag> [rps levels...]
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/Scripts/activate
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 SHOPSEARCH_GPU_FRACTION=0.1
ranker=$1; sdev=$2; tag=$3; shift 3
levels=${*:-"2 5 10 20 40"}
port=8017
SHOPSEARCH_RANKER=$ranker SHOPSEARCH_STUDENT_DEVICE=$sdev uvicorn shopsearch.serve.app:app --port $port --log-level warning > "logs/server_$tag.log" 2>&1 &
srv=$!
for i in $(seq 1 120); do curl -sf "http://127.0.0.1:$port/health" > /dev/null && break; sleep 2; done
python -m shopsearch.serve.loadtest --url "http://127.0.0.1:$port" --rps $levels --seconds 20 --out "results/step4_loadtest_${tag}.md"
curl -s "http://127.0.0.1:$port/metrics" > "logs/metrics_$tag.json"
taskkill //F //T //PID "$(cat /proc/$srv/winpid)" > /dev/null 2>&1
