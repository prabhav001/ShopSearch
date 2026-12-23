#!/usr/bin/env bash
# Version 2, item 4: DeBERTa-v3-large teacher (KDD Cup 2022 winner's backbone) with field markers
# and label smoothing, same two-stage extra-data recipe as teacher_x (D34); no FGM (D38).
# Runs alongside the other v2 chains: the GPU is not shared with the WSL job while it is paused,
# and the bi-encoder jobs leave most of the GPU idle (CPU-bound).
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/Scripts/activate
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1 SHOPSEARCH_STAGE=v2 SHOPSEARCH_GPU_FRACTION=0.5
log() { echo "$(date '+%F %T') $*" >> logs/queue.log; }
log "item4: DeBERTa-v3-large teacher start"
python -m shopsearch.ranking.teacher train --name teacher_deb --base microsoft/deberta-v3-large --fields \
  --label-smoothing 0.1 --lr 1e-5 --batch 32 --max-len 128 --extra-stage1 > logs/v2_teacher_deb.log 2>&1
log "item4: trained exit=$?"
python -m shopsearch.ranking.teacher score --name teacher_deb --splits val train >> logs/v2_teacher_deb.log 2>&1
log "item4: scored exit=$?"
