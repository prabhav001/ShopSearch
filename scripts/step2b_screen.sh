#!/usr/bin/env bash
# Step 2b: train each hard-negative variant (seed 0), encode the corpus, write val runs + hybrid.
# Usage: bash scripts/step2b_screen.sh "none judged_i bm25_i bm25_unjudged" "0"
set -euo pipefail
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1
source .venv/Scripts/activate
VARIANTS=${1:-"judged_i none bm25_i bm25_unjudged"}
SEEDS=${2:-"0"}
SPLITS=${3:-"val"}
mkdir -p logs
for s in $SEEDS; do for v in $VARIANTS; do
  name=dense_ft_${v}_s${s}
  if [ ! -f models/biencoder_${v}_s${s}/train_meta.json ]; then
    python -m shopsearch.retrieval.finetune --variant "$v" --seed "$s" > logs/ft_${v}_s${s}.log 2>&1
  fi
  python -m shopsearch.retrieval.dense --model models/biencoder_${v}_s${s} --name "$name" --splits $SPLITS > logs/enc_${v}_s${s}.log 2>&1
  python -m shopsearch.retrieval.fusion --runs bm25 "$name" --name hybrid_ft_${v}_s${s} --splits $SPLITS >> logs/enc_${v}_s${s}.log 2>&1
  echo "done $v seed $s"
done; done
