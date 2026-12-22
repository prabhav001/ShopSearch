# ShopSearch

Two-stage product search on Amazon's [Shopping Queries Dataset (ESCI)](https://github.com/amazon-science/esci-data):
fast candidate retrieval from 482K products, a learned re-ranker distilled from a cross-encoder,
a served API inside a latency budget, a simulated A/B test, and a shopping assistant that
answers only from the ranked results. Every number is measured on human relevance labels, with
95% confidence intervals, and test queries were scored once, after every choice was fixed on
validation.

**Status:** all seven build steps done (US locale). How every decision was made, including what
failed: [docs/PROGRESS.md](docs/PROGRESS.md). Commands for every step: [docs/SETUP.md](docs/SETUP.md).

## Headline results (ESCI test queries, US, 8,956 queries)

| System | Recall@100 (E) | nDCG@10 (funnel) | nDCG (Task 1) | p95 latency |
|---|---|---|---|---|
| BM25, no re-ranking | 0.581 | 0.319 | - | - |
| Hybrid retrieval (BM25 + fine-tuned bi-encoder), no re-ranking | 0.688 | 0.375 | 0.840 | 40 ms (CPU) |
| + LambdaMART (32 features) | 0.688 | 0.402 | 0.863 | 55 ms (CPU) |
| **+ distilled student on LambdaMART's top 20 (served)** | 0.688 | **0.411** | 0.869 | **68 ms** (student on GPU) |
| + LambdaMART with the student score as a feature | 0.688 | 0.418 | 0.873 | 79 ms (student on GPU) |
| Cross-encoder teacher on all 100 (offline only) | 0.688 | 0.408 | 0.877 | offline |

95% CIs, seed ranges and paired tests for every row: [results/step7_final_us.md](results/step7_final_us.md).
Every stage beats the one before it with p <= 0.0002 on test (paired randomization test).

**Two protocols.** *Funnel* (this project's headline): retrieve from the whole 482K-product
corpus, re-rank the top 100, nDCG@10; unjudged products count as irrelevant, so it is a lower
bound. *Task 1* (the ESCI paper / KDD Cup 2022 protocol): re-rank only each query's ~20 judged
products, nDCG over the list; random order already scores 0.747 there
([results/step1_sanity_us.md](results/step1_sanity_us.md)). The two are not comparable, and
neither is comparable to published leaderboard numbers without checking gains (see Step 1 below).

## Architecture

```mermaid
flowchart LR
  Q[query] --> E[query encoder<br/>BGE-small fine-tuned]
  Q --> B[BM25<br/>bm25s, top 200]
  E --> A[HNSW index<br/>FAISS, top 200]
  B --> F[RRF fusion<br/>top 100]
  A --> F
  F --> X[32 features]
  X --> L[LambdaMART<br/>re-ranks 100]
  L --> S[distilled student<br/>re-orders top 20]
  S --> R[top 10]
  T[(cross-encoder teacher<br/>ELECTRA-base, offline)] -. distils .-> S
  U[shopper request] --> P[LLM planner<br/>1-3 queries, JSON]
  P --> Q
  R --> C[product cards] --> G[LLM answer<br/>cites product ids] --> K{code checks<br/>ids, attributes}
  K -->|pass| O[answer]
  K -->|fail twice| O2[plain result list]
```

Latency budget, set before measuring (p95 150 ms per request; served configuration; one query at
a time on an i9-14900K with the student on an RTX 4090 shared with another workload):

| Stage | Budget (ms) | Measured p95 (ms) | Lever used |
|---|---|---|---|
| Query encoding (CPU) | 15 | 15.2 | small encoder (33M parameters) |
| BM25 + ANN + fusion | 25 | 18.2 + 1.9 + 4.3 | HNSW instead of exact search (33 ms p95 alone) |
| Feature building | 20 | 15.3 | precomputed per-field BM25 matrices, product features |
| Ranker | 80 | 19.0 | cascade: cross-encoder on 20 candidates, not 100 |
| Whole request | 150 | **68.0** | |

On CPU alone the cross-encoder does not fit: 951 ms p50 for 100 candidates, 100 ms for 10
([results/step4_latency_us_len128.md](results/step4_latency_us_len128.md),
[cascade timings](results/step4_latency_us_cascade_k10_t8.md)). A CPU-only deployment serves
LambdaMART (p95 55 ms); the student needs a GPU.

## Why each stage exists, and what it adds

| Stage | Why | Gain on test (paired, 95% CI) |
|---|---|---|
| BM25 | Exact terms: brands, model numbers, sizes | baseline: Recall@100 0.581 |
| Bi-encoder, fine-tuned | Semantic matches BM25 misses | +0.067 [0.061, 0.074] Recall@100 over BM25 alone |
| Hybrid (RRF) | The two retrievers find different products | +0.106 [0.102, 0.111] Recall@100 over BM25 |
| LambdaMART | Combines retrieval scores with lexical, brand, number and product signals; optimises nDCG directly | +0.028 [0.024, 0.031] nDCG@10 over retrieval order |
| Distilled student (cascade) | Reads query and product together, like the teacher, at a servable cost | +0.009 nDCG@10 over LambdaMART (CI in the final report) |

Retrieval matters most: one in three exact products is not in BM25's top 100, and the ranker
can only re-order what retrieval returns.

### Step 1: data, splits, metrics

Reduced Task 1 version, US: train 18,799 / val 2,089 (10% of ESCI train, seed 0) / test 8,956
queries (ESCI's own split), 482,105 products. Splits are by query; counts match the esci-data
README exactly or the pipeline stops. Gains E 1.0, S 0.1, C 0.01, I 0 (KDD Cup 2022; the
esci-data trec_eval script swaps S and C, so its published 0.83 uses other gains).
example_id order leaks a little label signal (+0.0064 nDCG over random, p = 0.009), so it is
never a feature ([results/step1_sanity_us.md](results/step1_sanity_us.md)).

### Step 2: retrieval ([results/step2_retrieval_us.md](results/step2_retrieval_us.md))

* BM25: bm25s, Lucene variant, default parameters (the baseline is not tuned).
* Off-the-shelf bi-encoder: BAAI/bge-small-en-v1.5 (Recall@100 0.607 on test).
* Fine-tuned: GradCache MultipleNegativesRankingLoss, batch 256, one hard negative per pair
  drawn from products *judged* irrelevant for the query, 1 epoch (Recall@100 0.649 alone).
* FAISS: HNSW (M 32, efSearch 256) keeps 98.3% of the exact top 100 at 3.0 ms p95 vs 33 ms
  for exact search (val, CPU, one query at a time).

### Step 3: ranking ([results/step3_ranking_us.md](results/step3_ranking_us.md), validation)

* LambdaMART: LightGBM lambdarank, labels E 3 / S 2 / C 1 / I 0 with `label_gain` set to the
  ESCI gains, trained on judged pairs only, 3 seeds. Dense features are **cross-fitted**: the
  fine-tuned bi-encoder scores its own training queries too well (Recall@100 0.678 on train vs
  0.654 on val), so LambdaMART learned from out-of-sample dense scores produced by two
  half-train bi-encoders (+0.0073 [0.0047, 0.0099] funnel nDCG@10 on val).
* Teacher: cross-encoder/ms-marco-electra-base fine-tuned for 4-way ESCI classification;
  score = expected gain. val Task 1 nDCG 0.874 vs 0.859 for LambdaMART.
* Student: MiniLM-L6 with two heads (cross-entropy on human labels; KL to the teacher on judged
  pairs and on 32 unjudged candidates per query), 3 seeds, 15 min each.
* What the student keeps of the teacher's gain over LambdaMART (val): alone on 100
  candidates, 6% on funnel nDCG@10 and 75% on Task 1; as the served cascade, **96%** on
  funnel nDCG@10.

### Step 4: serving ([results/step4_latency_us_gpu_student.md](results/step4_latency_us_gpu_student.md))

FastAPI (`shopsearch.serve.app`): `GET /search?q=...&k=10&debug=true` (per-stage timings),
`GET /health`, `GET /metrics` (request count, per-stage latency histograms, empty-result rate).
Everything is loaded at start-up. Load test results: [results/step4_loadtest_us.md](results/step4_loadtest_us.md).

### Step 5: simulated A/B test ([results/step5_ab_us.md](results/step5_ab_us.md))

Position-based click model (assumed, not estimated: ESCI has no clicks): examination 1/k,
click-if-examined E 0.60, S 0.30, C 0.10, I 0.02, unjudged 0.05. Control = LambdaMART,
treatment = the served cascade, users draw test queries uniformly.

| Design | Users needed (alpha 0.05, power 0.8) | Simulated power at that size |
|---|---|---|
| A/B, clicks in the top 3 (+2.0% relative lift) | 117,562 (58,781 per arm) | 0.81 |
| A/B, sessions with a click (+1.1%) | 223,230 | 0.79 |
| Team-draft interleaving, credited clicks | **45,228** | 0.77 |
| Team-draft interleaving, preference (win / loss) | 55,695 | 0.86 |

Interleaving needs **2.6x fewer users** here (3.0x for retrieval order vs LambdaMART). The
minimum detectable effect at 50,000 users per arm is 2.2% relative on clicks@3. The analytic
sample sizes are checked by simulating 1,000 experiments at each size. The simulator has no
between-user differences in click propensity, the variance interleaving removes best in real
traffic, so the 2.6x is a conservative figure.

### Step 6: grounded shopping assistant ([results/step6_assistant_us.md](results/step6_assistant_us.md))

STEP6_PLACEHOLDER

### Step 7: final evaluation ([results/step7_final_us.md](results/step7_final_us.md))

nDCG@10 (funnel) by query type, test:

| Query type | Queries | Retrieval order | LambdaMART | Served cascade | Teacher |
|---|---|---|---|---|---|
| short (1-2 words) | 1,755 | 0.331 | 0.365 | 0.365 | 0.366 |
| long (5+ words) | 2,619 | 0.382 | 0.404 | 0.419 | 0.416 |
| with a brand | 1,487 | 0.456 | 0.494 | 0.505 | 0.496 |
| with a number | 1,834 | 0.364 | 0.423 | 0.443 | 0.437 |
| with a negation | 760 | 0.313 | **0.301** | 0.327 | 0.359 |

Cross-encoders help most on long queries and negations, where reading the query and the
product together matters; LambdaMART is *worse than retrieval order* on negations, because
its lexical-overlap features reward a product that contains the negated word.

Where it fails ([results/step7_failures_us.md](results/step7_failures_us.md)): 13.6% of
test queries have an exact product but score nDCG@10 = 0, half because no exact product reached
the 100 candidates and half because none reached the top 10. Five examples, explained:

| Query | Cause |
|---|---|
| `falling skies` | Exact products are episodes whose text never names the show; the top result (the series box set) is unjudged and counts as 0 |
| `aerial backpack for girls` | Misspelled character (Ariel): neither retriever bridges it |
| `irobot mospedia` | A misspelled anime title collides with the brand iRobot: robot mops everywhere |
| `sun dress` | All top 5 are sundresses, none judged: the funnel metric's lower bound, not an error |
| `1 ear headset without microphone` | Negation, and an exact label on a headset *with* a microphone (label noise) |

## What did not work

| Tried | Result | Why |
|---|---|---|
| LambdaMART trained on judged pairs + unjudged candidates labelled I | val funnel nDCG@10 0.430 (higher!) but Task 1 0.819, *below retrieval order* | It learned which products look like ones Amazon chose to judge: more judged products in the top 10 (43.9% vs 39.1%) but fewer exact ones among them. A metric artefact of counting unjudged as 0, not better ranking |
| LambdaMART on in-sample dense features | -0.0073 funnel nDCG@10 vs cross-fitted | The bi-encoder's scores on its own training queries are too good; LambdaMART over-trusted them |
| Student on all 100 candidates | Same funnel nDCG@10 as LambdaMART on test (+0.0006, p = 0.75) | It over-rates some deep candidates; letting LambdaMART choose the top 20 first is both better and 5x cheaper |
| DeBERTa-v3-base teacher | 9.4 s/step on the shared GPU (memory paging), ~31 h per epoch | Replaced by ELECTRA-base pre-trained for relevance (0.14 s/step) |
| INT8 dynamic quantization of the student on CPU | 1,005 ms vs 951 ms fp32 for 100 candidates | No gain on this CPU |
| Student at 64 tokens of product text | Cascade gain halved (+0.0042, p = 0.19, seed 0) | Bullets matter; serving keeps 128 tokens |
| LLM rewrites of queries for the assistant evaluation (prompt v1) | 16 of 30 spot-checked rewrites added constraints ("in black size 8") | Fixed with a stricter prompt and a code filter that rejects any rewrite adding a number, colour, material or size word |

Hard-negative variants for the bi-encoder (in-batch only, highest-BM25 judged negative, top
BM25 *unjudged* negative): [results/step2_retrieval_us.md](results/step2_retrieval_us.md).

## Reproduce

See [docs/SETUP.md](docs/SETUP.md) for the numbered steps. In short:

```powershell
uv venv --python 3.12; .venv\Scripts\activate
uv pip install -r requirements.lock; uv pip install --torch-backend=auto torch; uv pip install -e . --no-deps
python -m shopsearch.download; python -m shopsearch.data --locale us           # data (Step 1)
bash scripts/gpu_queue.sh screen_judged_i teacher_train teacher_score student_train student_score  # training
python -m shopsearch.evaluate_final prepare; python -m shopsearch.evaluate_final report             # evaluation
uvicorn shopsearch.serve.app:app --port 8000                                     # the service
python -m pytest                                                                 # 52 tests
```

No demo video is included: this was built in a remote session without screen recording.

## Layout

```
src/shopsearch/
  data.py, metrics.py, stats.py   Step 1: splits, nDCG / recall, bootstrap CIs and paired tests
  retrieval/                      Step 2: bm25, dense (+ fine-tuning), fusion, FAISS index comparison
  ranking/                        Step 3: lexical matrices, candidates, features, LambdaMART,
                                  cross-encoder teacher and student, cascade
  serve/                          Step 4: pipeline, FastAPI app, latency bench, load test
  experiment/abtest.py            Step 5: click model, power analysis, team-draft interleaving
  assistant/                      Step 6: LLM clients, plan/search/answer/check, prompts, evaluation
  evaluate_final.py, failures.py  Step 7: the only code that reads test labels
  report.py                       validation tables for Steps 2-3
scripts/                          GPU queue (one GPU job at a time), benchmarks
results/                          small Markdown tables only; data, runs and models are never committed
docs/PROGRESS.md                  plan, decision log (D1-D26) and work log
```

## Resume bullets

* Search / ranking: Built two-stage product search on Amazon ESCI (30K queries, 482K
  products); a contrastively fine-tuned retriever fused with BM25 raised Recall@100 from 0.58
  to 0.69, and a cross-encoder distilled into a 6-layer student, served as a cascade over
  LambdaMART, raised nDCG@10 from 0.402 (LambdaMART) to 0.411 at 68 ms p95, keeping 96% of the
  teacher's gain.
* Applied ML / data science: Designed a simulated A/B test with a position-based click model
  and power analysis (117K users to detect a 2% lift); team-draft interleaving detected the
  same ranking gain with 2.6x fewer users.
* GenAI: ASSISTANT_BULLET
