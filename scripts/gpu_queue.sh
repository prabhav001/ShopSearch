#!/usr/bin/env bash
# One GPU job at a time (the GPU is shared with another workload; concurrent jobs page or crash).
# Usage: bash scripts/gpu_queue.sh <step> [<step> ...]   (steps run in order; log: logs/queue.log)
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
source .venv/Scripts/activate
log() { echo "$(date '+%F %T') $*" >> logs/queue.log; }
for step in "$@"; do
  log "start $step"
  case "$step" in
    teacher_smoke) python -m shopsearch.ranking.teacher train --frac 0.003 > logs/teacher_smoke.log 2>&1 ;;
    teacher_train) python -m shopsearch.ranking.teacher train > logs/teacher_train.log 2>&1 ;;
    screen_*) v=${step#screen_}; bash scripts/step2b_screen.sh "$v" 0 >> logs/step2b_screen.log 2>&1 ;;
    *) log "unknown step $step"; continue ;;
  esac
  log "end $step exit=$?"
done
log "queue done"
