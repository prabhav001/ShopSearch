#!/usr/bin/env bash
# Version 2, item 7, second attempt: negatives = mined candidates with teacher P(I) > 0.7 (D48).
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/Scripts/activate
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1 SHOPSEARCH_STAGE=v2 SHOPSEARCH_GPU_FRACTION=0.35
log() { echo "$(date '+%F %T') $*" >> logs/queue.log; }
log "item7 retry: start (P(I) > 0.7)"
python -m shopsearch.retrieval.finetune --variant teacher_mined --seed 0 --extra > logs/v2_mine_retry.log 2>&1; log "item7 retry: trained exit=$?"
python -m shopsearch.retrieval.dense --model models/v2/biencoder_teacher_mined_s0_x --name dense_ft_mined2_s0 --splits train val >> logs/v2_mine_retry.log 2>&1
python -m shopsearch.retrieval.fusion --runs bm25 dense_ft_mined2_s0 --name hybrid_ft_mined2_s0 --splits train val >> logs/v2_mine_retry.log 2>&1; log "item7 retry: done exit=$?"
