#!/usr/bin/env bash
# Step 3a cross-fitting: two bi-encoders on halves of train queries, train-split runs from each.
# Run through the GPU queue (one GPU job at a time); then: python -m shopsearch.ranking.features
#   --dense dense_ft_judged_i_s0 --crossfit   and   lambdamart --train-features train_cf
set -euo pipefail
for f in A B; do
  m=models/biencoder_judged_i_s0_fold$f
  [ -f "$m/train_meta.json" ] || python -m shopsearch.retrieval.finetune --variant judged_i --seed 0 --fold $f
  python -m shopsearch.retrieval.dense --model "$m" --name dense_ft_judged_i_s0_fold$f --splits train
done
