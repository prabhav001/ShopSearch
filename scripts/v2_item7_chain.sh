#!/usr/bin/env bash
# Version 2, item 7: after the item-5 chain, the teacher screens the mined negatives, then the
# retriever is retrained with teacher-filtered hard negatives (+ extra data) and evaluated.
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/Scripts/activate
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1 SHOPSEARCH_STAGE=v2 SHOPSEARCH_GPU_FRACTION=0.4
log() { echo "$(date '+%F %T') $*" >> logs/queue.log; }
while powershell.exe -NoProfile -Command "if (Get-CimInstance Win32_Process | ? { (\$_.CommandLine -like '*v2_item5_chain*' -or \$_.CommandLine -like '*v2_item1_chain*') -and \$_.CommandLine -notlike '*Get-CimInstance*' }) { exit 0 } else { exit 1 }"; do sleep 60; done
log "item7: start"
python -m shopsearch.ranking.teacher score --name teacher_x --splits mine > logs/v2_mine.log 2>&1; log "item7: mined pairs scored exit=$?"
python -m shopsearch.retrieval.finetune --variant teacher_mined --seed 0 --extra >> logs/v2_mine.log 2>&1; log "item7: retriever trained exit=$?"
python -m shopsearch.retrieval.dense --model models/v2/biencoder_teacher_mined_s0_x --name dense_ft_mined_s0 --splits train val >> logs/v2_mine.log 2>&1
python -m shopsearch.retrieval.fusion --runs bm25 dense_ft_mined_s0 --name hybrid_ft_mined_s0 --splits train val >> logs/v2_mine.log 2>&1; log "item7: done exit=$?"
