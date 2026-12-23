#!/usr/bin/env bash
# Version 2, item 1: runs after the queue that trains the retriever and the teacher (ret_x,
# teacher_x_train). Waits for that queue, builds v2 ranking features from the new retriever
# (skipped if already built), then the remaining GPU steps, one at a time.
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/Scripts/activate
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
while pgrep -f "gpu_queue.sh ret_x" > /dev/null 2>&1 || ps -W 2>/dev/null | grep -q "gpu_queue.sh ret_x"; do sleep 60; done
while powershell.exe -NoProfile -Command "if (Get-CimInstance Win32_Process | ? { \$_.CommandLine -like '*gpu_queue.sh ret_x*' -and \$_.CommandLine -notlike '*Get-CimInstance*' }) { exit 0 } else { exit 1 }"; do sleep 60; done
echo "$(date '+%F %T') chain: first queue done" >> logs/queue.log
if [ ! -f runs/us_v2/features_val.parquet ] || [ ! -f runs/us_v2/features_train.parquet ]; then
  SHOPSEARCH_STAGE=v2 python -m shopsearch.ranking.features --dense dense_ft_x_s0 --splits train val > logs/v2_features_x.log 2>&1
fi
SHOPSEARCH_GPU_FRACTION=0.9 STALL_SECONDS=10800 bash scripts/gpu_queue.sh teacher_x_score student_x_train student_x_score crossfit_x
