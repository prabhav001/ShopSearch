#!/usr/bin/env bash
# One GPU job at a time (the GPU is shared with another workload; concurrent jobs page or stall).
# Usage: bash scripts/gpu_queue.sh <step> [<step> ...]   (steps run in order; log: logs/queue.log)
# Watchdog: a step whose log file has not changed for STALL_SECONDS is killed (process tree) and
# recorded as stalled; the queue moves on.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
export SHOPSEARCH_GPU_FRACTION=${SHOPSEARCH_GPU_FRACTION:-0.18}  # set 0.9 when the GPU is not shared
STALL_SECONDS=${STALL_SECONDS:-600}
source .venv/Scripts/activate
log() { echo "$(date '+%F %T') $*" >> logs/queue.log; }

run_watched() {  # run_watched <logfile> <command...>
  local logf=$1; shift
  "$@" >> "$logf" 2>&1 &
  local pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    sleep 30
    local age=$(( $(date +%s) - $(stat -c %Y "$logf") ))
    if [ "$age" -gt "$STALL_SECONDS" ]; then
      log "watchdog: $logf unchanged for ${age}s, killing"
      taskkill //F //T //PID "$(cat /proc/$pid/winpid)" > /dev/null 2>&1
      wait "$pid" 2>/dev/null
      return 99
    fi
  done
  wait "$pid"
}

for step in "$@"; do
  log "start $step"
  case "$step" in
    teacher_train) : > logs/teacher_train.log; run_watched logs/teacher_train.log python -m shopsearch.ranking.teacher train ;;
    teacher_score) : > logs/teacher_score.log; run_watched logs/teacher_score.log python -m shopsearch.ranking.teacher score --splits val train ;;
    student_train) : > logs/student_train.log; run_watched logs/student_train.log python -m shopsearch.ranking.student train --seeds 0 1 2 ;;
    student_score) : > logs/student_score.log; run_watched logs/student_score.log python -m shopsearch.ranking.student score --seeds 0 1 2 --splits val train ;;
    screen_*)
      v=${step#screen_}; seed=${SEED:-0}
      if [ ! -f "models/biencoder_${v}_s${seed}/train_meta.json" ]; then
        : > "logs/ft_${v}_s${seed}.log"
        run_watched "logs/ft_${v}_s${seed}.log" python -m shopsearch.retrieval.finetune --variant "$v" --seed "$seed" || { log "end $step FAILED"; continue; }
      fi
      : > "logs/enc_${v}_s${seed}.log"
      run_watched "logs/enc_${v}_s${seed}.log" python -m shopsearch.retrieval.dense --model "models/biencoder_${v}_s${seed}" --name "dense_ft_${v}_s${seed}" --splits ${SPLITS:-val} \
        && python -m shopsearch.retrieval.fusion --runs bm25 "dense_ft_${v}_s${seed}" --name "hybrid_ft_${v}_s${seed}" --splits ${SPLITS:-val} >> "logs/enc_${v}_s${seed}.log" 2>&1 ;;
    crossfit) : > logs/crossfit.log; run_watched logs/crossfit.log bash scripts/crossfit.sh ;;
    teacher_score_test) : > logs/teacher_score_test.log; run_watched logs/teacher_score_test.log python -m shopsearch.ranking.teacher score --splits test ;;
    student_score_test) : > logs/student_score_test.log; run_watched logs/student_score_test.log python -m shopsearch.ranking.student score --seeds 0 1 2 --splits test ;;
    assistant_build) : > logs/assistant_build.log; run_watched logs/assistant_build.log python -m shopsearch.assistant.evaluate build --n 200 ;;
    assistant_run) : > logs/assistant_run.log; run_watched logs/assistant_run.log python -m shopsearch.assistant.evaluate run ;;
    seeds_judged_i) for s in 1 2; do SEED=$s bash "$0" screen_judged_i; done ;;
    # ---- version 2, item 1 (full ESCI version as extra training data); outputs in runs/us_v2, models/v2
    ret_x)
      : > logs/v2_ret_x.log
      SHOPSEARCH_STAGE=v2 run_watched logs/v2_ret_x.log python -m shopsearch.retrieval.finetune --variant judged_i --seed 0 --extra \
        && SHOPSEARCH_STAGE=v2 run_watched logs/v2_ret_x.log python -m shopsearch.retrieval.dense --model models/v2/biencoder_judged_i_s0_x --name dense_ft_x_s0 --splits train val \
        && SHOPSEARCH_STAGE=v2 python -m shopsearch.retrieval.fusion --runs bm25 dense_ft_x_s0 --name hybrid_ft_x_s0 --splits train val >> logs/v2_ret_x.log 2>&1 ;;
    teacher_x_train) : > logs/v2_teacher_x_train.log; SHOPSEARCH_STAGE=v2 run_watched logs/v2_teacher_x_train.log python -m shopsearch.ranking.teacher train --name teacher_x --extra-stage1 ;;
    teacher_x_score) : > logs/v2_teacher_x_score.log; SHOPSEARCH_STAGE=v2 run_watched logs/v2_teacher_x_score.log python -m shopsearch.ranking.teacher score --name teacher_x --splits val train extra ;;
    student_x_train) : > logs/v2_student_x_train.log; SHOPSEARCH_STAGE=v2 run_watched logs/v2_student_x_train.log python -m shopsearch.ranking.student train --teacher teacher_x --extra --seeds ${SEEDS:-0} ;;
    student_x_score) : > logs/v2_student_x_score.log; SHOPSEARCH_STAGE=v2 run_watched logs/v2_student_x_score.log python -m shopsearch.ranking.student score --seeds ${SEEDS:-0} --splits val train ;;
    crossfit_x)
      : > logs/v2_crossfit_x.log
      for f in A B; do
        SHOPSEARCH_STAGE=v2 run_watched logs/v2_crossfit_x.log python -m shopsearch.retrieval.finetune --variant judged_i --seed 0 --fold $f --extra \
          && SHOPSEARCH_STAGE=v2 run_watched logs/v2_crossfit_x.log python -m shopsearch.retrieval.dense --model models/v2/biencoder_judged_i_s0_fold${f}_x --name dense_ft_x_s0_fold$f --splits train
      done ;;
    *) log "unknown step $step"; continue ;;
  esac
  log "end $step exit=$?"
done
log "queue done"
