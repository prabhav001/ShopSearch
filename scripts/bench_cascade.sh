#!/usr/bin/env bash
# Step 4: cascade latency on CPU for K in {10, 20} and 8 / 16 intra-op threads (student at 128 tokens).
cd "$(dirname "$0")/.."
source .venv/Scripts/activate
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 CUDA_VISIBLE_DEVICES=
for cfg in "10 8" "20 8" "10 16" "20 16"; do
  set -- $cfg
  SHOPSEARCH_CASCADE_K=$1 SHOPSEARCH_THREADS=$2 python -m shopsearch.serve.bench --rankers cascade lgbm --n ${N:-200} --tag cascade_k$1_t$2
done
