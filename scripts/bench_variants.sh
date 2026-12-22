#!/usr/bin/env bash
# Step 4: latency of every ranker on CPU, for four student settings (text length x INT8).
cd "$(dirname "$0")/.."
source .venv/Scripts/activate
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 CUDA_VISIBLE_DEVICES=
for cfg in "128 0 len128" "64 0 len64" "128 1 len128_int8" "64 1 len64_int8"; do
  set -- $cfg
  SHOPSEARCH_STUDENT_LEN=$1 SHOPSEARCH_STUDENT_INT8=$2 python -m shopsearch.serve.bench --rankers ${RANKERS:-retrieval lgbm student} --n ${N:-200} --tag $3
done
