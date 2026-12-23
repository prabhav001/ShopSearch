#!/usr/bin/env bash
# Version 2, items 2 and 5 (GPU part): runs after scripts/v2_item1_chain.sh has finished.
#  1. teacher_x scores the learned filter's pool sample (item 2, D32)
#  2. student stage 1 on the extra queries only (shared start, has seen no reduced train query)
#  3. five out-of-fold students (stage 2 on 4/5 of the reduced train queries each), each scoring
#     its held-out fold and val; 4. assemble the out-of-fold scores (item 5, D36)
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/Scripts/activate
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1 SHOPSEARCH_STAGE=v2 SHOPSEARCH_GPU_FRACTION=0.9
log() { echo "$(date '+%F %T') $*" >> logs/queue.log; }
while powershell.exe -NoProfile -Command "if (Get-CimInstance Win32_Process | ? { \$_.CommandLine -like '*v2_item1_chain*' -and \$_.CommandLine -notlike '*Get-CimInstance*' }) { exit 0 } else { exit 1 }"; do sleep 60; done
log "chain5: start (item 1 chain done)"
python -m shopsearch.ranking.teacher score --name teacher_x --splits filter_pool > logs/v2_filter_pool_score.log 2>&1; log "chain5: filter pool scored exit=$?"
python -m shopsearch.ranking.student train --teacher teacher_x --extra --extra-only --seeds 0 > logs/v2_student_xpre.log 2>&1; log "chain5: extra-only stage 1 exit=$?"
for f in 0 1 2 3 4; do
  python -m shopsearch.ranking.student train --teacher teacher_x --extra --fold $f --init student_xpre_s0 --seeds 0 > logs/v2_student_f$f.log 2>&1
  python -m shopsearch.ranking.student score --fold $f --seeds 0 --splits train val >> logs/v2_student_f$f.log 2>&1
  log "chain5: fold $f exit=$?"
done
python -m shopsearch.ranking.student assemble --seeds 0 >> logs/v2_student_f4.log 2>&1; log "chain5: done exit=$?"
