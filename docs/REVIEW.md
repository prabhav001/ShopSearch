# Design review and improvement plan (2026-12-23)

A review of ShopSearch against the KDD Cup 2022 ESCI solutions (same dataset), the Amazon ML
Challenge 2026 entity-resolution solutions (same retrieve-then-rank shape) and 2024-2026 work on
e-commerce relevance. Expected gains below are estimates from those sources, not measurements:
every change must still be measured on val first (docs/PROGRESS.md rules).

## Where ShopSearch is weak (measured on test)

| Area | ShopSearch | Reference point | Gap |
|---|---|---|---|
| Task 1 ranking (judged products only) | 0.869 served, 0.877 teacher | KDD Cup 2022 winner 0.9043; its single mDeBERTa baseline 0.893 [1] | ~0.02-0.03 (not like-for-like: theirs is 3 locales, competition test set) |
| Retrieval recall | 69% of exact products in the top 100; 83% in the top 500 | - | 1 in 3 exact products never reaches the ranker |
| Zero-result queries | 13.6% of queries score nDCG@10 = 0; half are retrieval misses | - | misspellings, missing attributes, brand collisions |
| Negation queries | LambdaMART 0.301 < retrieval order 0.313 | - | features reward the negated word |
| Stack (LambdaMART + student) | best mean, but seeds 0.414-0.427 | OOF cross-encoder logits into a 2nd-stage GBDT [7] | trained on 15% of train only |
| Assistant | precision 36.9%, false abstention 64.3%, 24% free-text slips | - | 1.5B model, vocabulary-only checker |
| Evaluation | unjudged products count as irrelevant | LLM judges close to human agreement [9][10] | headline metric is a lower bound that penalises finding new good products |

## Mistakes and what to change, by stage

### 1. Training data: only the reduced version is used (biggest cheap win)
ShopSearch trains on the reduced Task 1 version (18.8K US train queries). The full ("large")
version of the same dataset has about 5x the queries and judgements; the KDD winner trained
Task 1 on the data of all three tasks [1]. **Fix:** add the large version's US train queries
(excluding every test query and every val query) to the training of the bi-encoder, teacher,
student and LambdaMART; keep val and test unchanged. Optionally translate es/jp queries (the
winner's translation augmentation [1]).

### 2. Teacher is under-powered
ELECTRA-base, 1 epoch, 128 tokens, one seed, fields concatenated without labels. The DeBERTa
choice was dropped only because the GPU was shared. The winner's ablation [1]: data cleaning
+ tuning +0.003, self-distillation + pseudo-labels +0.002, label smoothing +0.001,
DeBERTa-v3-large + AWP/FGM adversarial training +0.003, ensembling +0.002.
**Fix:** DeBERTa-v3-large, 2-3 epochs, input `[CLS] query [SEP] brand: .. color: .. title ..
bullets ..` with field markers, label smoothing, AWP, 3-fold out-of-fold soft labels
(self-distillation 0.7 hard + 0.3 soft), 3-model ensemble. 2025-26 alternative: fine-tune an
LLM reranker (Qwen3-Reranker-4B [5]) as the teacher and distil it into the student, as Walmart,
Meituan and Alibaba report (Alibaba evaluates on ESCI) [11][12][13].

### 3. Student and distillation
1 epoch; KD on judged pairs + 32 random unjudged candidates per query; class-distribution KL
only. **Fix:** distil on all top-100 candidates of every train query (that is what it ranks at
serving time); 2-3 epochs; add a ranking-aware distillation term (margin-MSE between candidate
pairs, or listwise KL over each query's candidates), since the student is used to order lists,
not to classify pairs.

### 4. Retrieval recall (where half of the total failures start)
* **Channels beat bigger encoders.** In the Amazon ML 2026 solutions, adding retrieval routes
  moved recall 64.5% -> 86.4% while a bigger encoder gave "no gain" [7]; a reverse-direction
  route recovered 312K pairs [8]. ShopSearch has two channels. **Add:** character n-gram TF-IDF
  (typo-tolerant: "aerial" -> "Ariel"), title-only and brand-exact BM25 channels, each with its
  own cap, fused by RRF.
* **Re-rank deeper.** Recall@500 is 0.83 vs 0.69 at 100. LambdaMART costs 0.4 ms per 100, so
  score 300-500 candidates with it and keep the cascade for the top 20.
* **Better hard negatives.** Judged-I negatives exist for only 57% of train queries. Mine hard
  negatives from the retriever's own top results and filter false negatives with the teacher
  (drop a candidate the teacher thinks is E/S) or NV-Retriever's positive-aware threshold (keep a
  negative only if its score < 95% of the positive's) [4]. This is the variant the stopped
  ablation (`bm25_unjudged`) was meant to motivate.
* **Stronger encoder where latency allows.** Qwen3-Embedding-0.6B (Matryoshka dims 32-1024,
  instruction-aware) is far stronger than BGE-small (33M) on MTEB retrieval [3]; it needs a GPU
  for the 15 ms query budget, or distil it into the small encoder.
* **Query understanding.** Spelling correction against catalogue vocabulary, and LLM query
  rewriting (MiniELM distils an LLM rewriter on ESCI [14]); entity aliases for brands and titles.

### 5. LambdaMART features
Missing the context features that won elsewhere: candidate-list statistics per query (rank and
score gaps, the student score's rank, min/median/max of model scores over the *candidate list*,
never over the judged set) - JD gained +0.008 from per-query cross-encoder statistics [2];
rival/sibling features (how this product compares with competing candidates of the same brand)
[7][8]; negation-aware overlap (do not reward a term that follows "without"/"not").

### 6. The stack is unstable because it is trained on 15% of train
**Fix:** K-fold the student (5 students on 4/5 of train each), giving out-of-fold scores for all
train queries, as the entity-resolution winners feed out-of-fold cross-encoder logits into a
second-stage GBDT [7][8]. The stack then trains on all of train; serving uses one full student.

### 7. Evaluation counts unjudged products as irrelevant
"sun dress" scores 0 although all top 5 are sundresses. **Fix:** label the unjudged products in
each system's top 10 with an LLM judge, validated first on judged pairs (agreement with the
human ESCI labels, kappa); report both the lower bound and the judged estimate, with a
prediction-powered bias correction [10]. LLM labellers are close to human agreement on
product relevance [9][15].

### 8. Assistant
1.5B local model: over-abstains (64%), invents features (24%). **Fix:** a capable model
(Claude via `SHOPSEARCH_LLM=claude`, or a 7B+ open model on a free GPU); structured output
(JSON list of `{card, reason}` where `reason` must be a span copied from the card), checked in
code; an entailment check of each sentence against its card; tune prompts on *val* requests.

### 9. Serving and the rest
* Student on CPU: try ONNX Runtime with INT8 (PyTorch dynamic INT8 gave no gain here); batch
  student calls across concurrent requests on the GPU.
* Seeds: the bi-encoder and teacher have one seed each.
* A/B simulator: add per-user click propensity (between-user variance) to make the
  interleaving comparison realistic.

## Order of work (value per GPU hour)

1. Large-version training data for all models (CPU data prep, then retrain).
2. Deeper re-ranking (300-500 candidates) + new retrieval channels + spelling correction.
3. LLM judge for unjudged results (fixes the yardstick before tuning more).
4. DeBERTa-v3-large teacher with the winner's tricks, or a Qwen3-Reranker teacher.
5. Student distilled on all candidates with a listwise term; K-fold students for the stack.
6. Teacher-filtered hard negatives; stronger embedding model.
7. Assistant on a capable model with extractive, checked answers.

## Sources

[1] Netease, 1st place KDD Cup 2022 Task 1: https://arxiv.org/abs/2208.02958
[2] JD, Some Practice for Improving the Search Results of E-commerce: https://arxiv.org/abs/2208.00108
[3] Qwen3-Embedding-0.6B: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B
[4] NV-Retriever, positive-aware hard-negative mining: https://arxiv.org/abs/2407.15831
[5] Qwen3-Reranker-0.6B: https://huggingface.co/Qwen/Qwen3-Reranker-0.6B
[6] bge-reranker-v2-m3: https://huggingface.co/BAAI/bge-reranker-v2-m3
[7] Amazon ML Challenge 2026 solutions: https://github.com/KiranPal18/Amazon_ML_2026, https://github.com/asu2304/Amazon-ML-Challenge-2026
[8] https://github.com/DSingh256/Amazon-ML-Challenge-2026, https://github.com/aasish3187/Amazon-ML-Challenge-2026, https://github.com/23f2004695/Amazon-ML-challenge-2026
[9] Retrieve, Annotate, Evaluate, Repeat (multimodal LLM annotation): https://arxiv.org/abs/2409.11860
[10] PRECISE, prediction-powered ranking estimation: https://arxiv.org/abs/2601.18777
[11] Walmart, knowledge distillation for search relevance: https://arxiv.org/abs/2505.07105
[12] Meituan, reasoning LLMs to BERT: https://arxiv.org/abs/2510.11056
[13] Alibaba, latent reasoning distillation (AliExpress, ESCI): https://arxiv.org/abs/2601.21611
[14] MiniELM, distilled LLM query rewriting (ESCI): https://arxiv.org/abs/2501.18056
[15] Automated query-product relevance labelling with LLMs (ESCI, WANDS): https://arxiv.org/abs/2502.15990
