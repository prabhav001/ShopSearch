# ShopSearch progress log

Living document: the plan, what is done, and **why** each decision was taken. Updated after every
sub-step and committed with the code it describes. Source of the plan: the *ShopSearch Build
Guide* (claude.ai doc, 2026-12-07). Numbers here are validation numbers unless marked "test".

## Status

| Step | What | Status |
|---|---|---|
| 1 | Data pipeline, splits, metrics, CIs, sanity baselines | done (2026-12-08), reproduced on the GPU PC 2026-12-22 |
| 2a | Retrieval baselines: BM25, off-the-shelf bi-encoder, hybrid (RRF) | done 2026-12-22 |
| 2b | Fine-tuned bi-encoder with hard negatives (3 seeds) | next |
| 2c | FAISS exact vs approximate index | |
| 3a | LambdaMART with hand-built features | |
| 3b | Cross-encoder teacher | |
| 3c | Distilled multi-task student (+ LambdaMART stack) | |
| 4 | FastAPI service, per-stage latency budget, load test | |
| 5 | Simulated A/B test, power analysis, team-draft interleaving | |
| 6 | Grounded shopping assistant + evaluation on human labels | |
| 7 | Final evaluation on test, breakdowns, failure cases, README | |

## Machine

GPU PC: Intel i9-14900K (24 cores / 32 threads), 128 GB RAM, NVIDIA RTX 4090 24 GB, Windows 11,
Python 3.12 venv via uv. torch 2.16.0+cu132, sentence-transformers 6.3.0, transformers 5.27.1,
bm25s 0.3.17, faiss-cpu 1.16.1, lightgbm 4.7.0.

## The plan

Each stage is reported against the previous one on the same validation queries (paired bootstrap
CI + randomization test), so every gain is attributable. Test queries are used once, in Step 7.

### Step 2: retrieval (metric: Recall@100 and @500 on E; also E+S, stated separately)
1. `retrieval/bm25.py`: bm25s over the `text` field (title | brand | color | bullets |
   description), English stopwords + Snowball stemmer. Index saved under `indexes/`.
2. `retrieval/dense.py`: encode the 482,105-product corpus with an off-the-shelf small model
   (BAAI/bge-small-en-v1.5, 384-d), exact inner-product search.
3. `retrieval/fusion.py`: reciprocal rank fusion (k = 60) of BM25 and dense top-1000 lists.
4. `retrieval/finetune.py`: SentenceTransformerTrainer + MultipleNegativesRankingLoss on train
   queries, positives = E, one hard negative = a product labelled I for that query. Variants on
   val: no hard negative / I-labelled hard negative / BM25-mined top result labelled I. 3 seeds
   for the chosen variant.
5. `retrieval/index.py`: FAISS IndexFlatIP vs HNSW (and IVF-PQ), recall lost vs p95 latency and
   memory.
6. Output: `results/step2_retrieval_us.md`; top-100/500 candidate lists for train/val written
   to `runs/` for Step 3.

### Step 3: ranking (metric: funnel nDCG@10 over top-100 candidates; Task 1 nDCG next to it)
1. `ranking/features.py`: ~30 features (BM25 per field, dense cosine, ranks in each list,
   lexical overlap, brand/colour/number match, product and query shape). No feature may use a
   judgement or example_id.
2. `ranking/lambdamart.py`: LightGBM `lambdarank`, labels E=3 S=2 C=1 I=0, early stopping on a
   slice of *train* queries (val stays untouched for model comparison), 3 seeds.
3. `ranking/cross_encoder.py`: teacher, a mid-sized encoder (DeBERTa-v3-base) fine-tuned for
   4-way ESCI classification; score = expected gain. Scores judged pairs and the unjudged
   top-100 candidates of train queries for distillation.
4. `ranking/student.py`: 6-layer MiniLM with two heads (CE on human labels, KL to teacher),
   3 seeds; then LambdaMART + student score as a stack.
5. Output: `results/step3_ranking_us.md` with nDCG@10, Task 1 nDCG, p95 latency for 100
   candidates on CPU and GPU, and the share of the teacher's gain the student keeps.

### Step 4: serving
`serve/app.py` (FastAPI): `/search`, `/health`, `/metrics`; all models loaded at start-up;
per-stage timings; budget set before measuring (p95 150 ms total). `serve/loadtest.py`: an
async client replaying a fixed val query log at increasing RPS; p50/p95 per stage and the
saturation point. Output `results/step4_serving_us.md`.

### Step 5: simulated A/B test
`experiment/` : position-based click model with stated parameters; A/B between LambdaMART and the
student on val queries; analytic power analysis (users per arm at alpha 0.05, power 0.8; MDE at a
stated traffic level) checked by simulation; team-draft interleaving and the user ratio needed
to detect the same difference. Output `results/step5_ab_us.md`.

### Step 6: grounded assistant
`assistant/`: LLM query planner (JSON, schema-validated) -> ShopSearch -> top-10 product cards ->
LLM answer citing `[product_id]` -> code post-check (cited IDs in the retrieved set, stated
brand/colour/material present in that product's text) -> regenerate once -> fallback list.
Pluggable LLM client (hosted model if an API key is set, otherwise a local open model); prompts
in versioned files; a JSONL trace per request; 20 fixed requests in CI with a mocked LLM.
Evaluation on 200 conversational rewrites of ESCI queries, graded with the human labels.

### Step 7: final evaluation
`evaluate_final.py`: every stage once on test, one funnel table (Recall@100, nDCG@10, p95),
per-query-type breakdowns (short/long, with brand, with number), five failure cases explained,
README rewritten to the guide's checklist.

## Plan review (risks found before building, and what was changed because of them)

| Risk | Consequence if ignored | Mitigation built into the plan |
|---|---|---|
| Unjudged products in the funnel count as irrelevant | Funnel nDCG@10 is a lower bound; a retriever that finds unjudged good products looks worse | Report Task 1 nDCG next to every ranker; never compare funnel numbers with published scores |
| Ranker trained on ~20 judged products per query, served on 100 retrieved candidates | Train/serve distribution shift | Feature values computed the same way for both; evaluate both protocols; try adding unjudged candidates as label 0 as a measured variant, not an assumption |
| Mined "hard negatives" are often unjudged relevant products | Fine-tuning learns to push good products down | Main variant uses only *judged* I labels as hard negatives; mined variant is measured and goes to "what did not work" if it hurts |
| Tuning on val many times overfits val | Optimistic val numbers | Early stopping uses a slice of train queries; val is only for choosing between a few named variants; test once |
| Group-relative features (e.g. score normalised within the judged set) | Leak how Amazon picked the judged set; differ between Task 1 and funnel | Only absolute or candidate-list features; feature importance reviewed for leaks |
| The teacher is expensive to train 3 times | Hours of GPU for little information | Teacher trained once (it is an offline labeller); seed variance is measured where it matters, on the served student and LambdaMART (3 seeds each). Stated as a deviation |
| GPU memory looked 18 GB used at the start (nvidia-smi) | OOM during cross-encoder training | Checked with `torch.cuda.mem_get_info`: 23.6 GB free (the 18 GB was desktop WDDM accounting). bf16 and moderate max length anyway |
| No GitHub credentials in this session | Commits cannot be pushed | Commit locally as prabhav001; push when credentials are available (see "Blockers") |
| No LLM API key in the environment | Assistant cannot call a hosted model | Pluggable client; local open model fallback; mocked LLM for CI |

## Blockers

- **GitHub push (2026-12-22):** git has no stored credentials for github.com in this session and
  the `gh` tokens for both accounts are invalid. Commits are made locally with author
  `prabhav001`. To unblock: in a terminal run `gh auth login -h github.com` (account
  prabhav001), then `gh auth setup-git`; after that `git push` works.

## Decision log

Each entry: what was decided, why, and what would change the decision.

- **D1 (2026-12-22) Commit identity.** Commits in this repo use `user.name = prabhav001` and the
  GitHub no-reply address `prabhav001@users.noreply.github.com` (repo-local config, global git
  config untouched). Why: the user asked for the repo to be updated as prabhav001; a no-reply
  address keeps a personal email out of public history.
- **D2 (2026-12-22) Progress doc lives in the repo** (`docs/PROGRESS.md`), not in a separate
  document. Why: it is versioned with the code and results it describes, so every number in it
  can be traced to a commit.
- **D3 (2026-12-22) Install `torch` with uv's `--torch-backend=auto`.** Why: it picks the CUDA
  build that matches the installed NVIDIA driver, instead of the CPU wheel PyPI serves on Windows.

- **D4 BM25 = bm25s, Lucene variant, k1 = 1.5, b = 0.75, English stopwords, Snowball stemmer,
  over the joined `text` field.** Why: bm25s is a pure numpy/scipy implementation (no Java,
  works on Windows), indexes 482K products in about 2 minutes and is the package the guide
  names. Default parameters, not tuned: BM25 is the baseline, and tuning it on val would spend
  val on the weakest system. Per-field BM25 (title, brand) is added later as ranking features.
- **D5 Off-the-shelf bi-encoder = BAAI/bge-small-en-v1.5** (33M parameters, 384-d), query
  prompt from the model card, products encoded without a prompt, max 256 tokens, fp16 on GPU.
  Why: the guide asks for a "small" E5 or BGE model; BGE-small v1.5 is a strong small retrieval
  model, and small means the query encoder fits the 15 ms serving budget on CPU later. 256
  tokens covers title + bullets for most products; encoding the corpus takes about 3 minutes.
- **D6 Exact dense search on the GPU with `torch.topk`** for building runs. Why: identical
  results to FAISS IndexFlatIP and about 1 s for 2,089 val queries; FAISS indexes are compared
  separately in Step 2c, where latency on the serving CPU is what matters.
- **D7 Hybrid = reciprocal rank fusion, k = 60, over top-1000 lists.** Why: RRF needs no score
  calibration between BM25 (unbounded) and cosine scores, has one standard parameter, and the
  guide names it. k is not tuned for the same reason as D4.
- **D8 Recall is reported on E (headline) and on E+S.** Why: the guide asks to state which; E is
  what the user asked for, E+S shows the trend holds when substitutes count.

## Results so far (validation, 2,089 queries, corpus 482,105 products)

Step 2a, retrieval baselines (mean [95% bootstrap CI over queries]):

| Retriever | R@100 E | R@500 E | R@100 E+S | nDCG@10 (retrieval order) |
|---|---|---|---|---|
| BM25 | 0.5847 [0.5688, 0.6006] | 0.7405 [0.7262, 0.7546] | 0.5045 [0.4903, 0.5185] | 0.3199 [0.3071, 0.3324] |
| BGE-small, off the shelf | 0.6162 [0.6013, 0.6309] | 0.7761 [0.7629, 0.7892] | 0.5349 [0.5213, 0.5485] | 0.3321 [0.3199, 0.3445] |
| Hybrid (RRF of the two) | 0.6635 [0.6489, 0.6779] | 0.8053 [0.7925, 0.8179] | 0.5775 [0.5635, 0.5913] | 0.3593 [0.3466, 0.3719] |

Paired against BM25: dense +0.0315 R@100 [0.0197, 0.0434], p = 0.0001; hybrid +0.0788
[0.0706, 0.0872], p = 0.0001. The two retrievers find different products, so fusing them gains
more than either alone. One third of exact products are still outside the top 100, which is the
headroom Step 2b targets.

## Work log

- 2026-12-22: Rebuilt `data/processed/us` on the GPU PC; `results/step1_*.md` came out
  byte-identical (Step 1 is reproducible across machines). 21 tests pass.
- 2026-12-22: Step 2a. `shopsearch.retrieval.{common,bm25,dense,fusion,evaluate}`. BM25 index
  (about 2 min), BGE-small corpus encoding (184 s on the 4090), train/val top-1000 runs.
