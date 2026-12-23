# ShopSearch progress log

Living document: the plan, what is done, and **why** each decision was taken. Updated after every
sub-step and committed with the code it describes. Source of the plan: the *ShopSearch Build
Guide* (claude.ai doc, 2026-12-07). Numbers here are validation numbers unless marked "test".

## Status

| Step | What | Status |
|---|---|---|
| 1 | Data pipeline, splits, metrics, CIs, sanity baselines | done (2026-12-08), reproduced on the GPU PC 2026-12-22 |
| 2a | Retrieval baselines: BM25, off-the-shelf bi-encoder, hybrid (RRF) | done 2026-12-22 |
| 2b | Fine-tuned bi-encoder with hard negatives | done (chosen recipe, 1 seed; in-batch-only ablation done); 2 variants + 2 seeds not run (D29) |
| 2c | FAISS exact vs approximate index | done |
| 3a | LambdaMART with hand-built features (cross-fitted) | done |
| 3b | Cross-encoder teacher | done |
| 3c | Distilled multi-task student, cascade, stack | done |
| 4 | FastAPI service, per-stage latency budget, load test | done |
| 5 | Simulated A/B test, power analysis, team-draft interleaving | done (test) |
| 6 | Grounded shopping assistant + evaluation on human labels | done (200 test requests, 50 hand-checked) |
| 7 | Final evaluation on test, breakdowns, failure cases, README | done |

## Version 2 plan (from the design review, 2026-12-23)

Version 1 (above) is final and was scored once on test. Version 2 works through these changes one
at a time, in this order; evidence and sources for each are in [REVIEW.md](REVIEW.md). Rules: val,
test, the 482,105-product evaluation corpus and the metrics stay as in version 1; a change is kept
only if it wins on val (paired bootstrap CI); test is scored once more at the end of version 2.
The same table, with a status dropdown, is in the build guide.

| # | Change | Steps | Accepted when | Status |
|---|---|---|---|---|
| 1 | Train every model on the full ESCI version (~5x queries; val/test queries excluded) | 2, 3 | each retrained model beats its v1 version on val | CPU part done 2026-12-23; GPU part waits for the WSL job to pause |
| 2 | Miss audit first (done, D31), then deeper re-ranking (300-500 candidates) with a learned filter, then a typo (char n-gram) channel; brand channel dropped by the audit | 2, 3 | Recall@100 and funnel nDCG@10 up on val | audit done |
| 3 | LLM judge for unjudged top-10 products, validated on human labels, bias-corrected | 3, 7 | judge-human agreement reported; judged nDCG beside the lower bound | qwen2.5-coder:32b judge measured: kappa 0.25, too weak (D44) |
| 4 | Stronger teacher (DeBERTa-v3-large + label smoothing, AWP, OOF self-distillation, ensemble; or Qwen3-Reranker) | 3 | teacher Task 1 nDCG up on val | DeBERTa-v3-large training (D38), ~7 h |
| 5 | Student distilled on all top-100 candidates with a listwise/margin loss; 5-fold OOF students; a stacker on the cascade's top 20 (LambdaMART + student + ranks + query type), band chosen by uncertainty (AMLC 2026 winners' design) | 3 | student and stack up on val; stack seed spread narrower | stacker on 5-fold students accepted: val funnel 0.4352 (D46); listwise loss and uncertainty band not yet tried |
| 6 | LambdaMART context features (candidate-list statistics, rivals, negation-aware overlap) | 3 | funnel up on val; negation slice above retrieval order | accepted on v1 features (+0.0072 funnel, D33); negation slice barely moved |
| 7 | Retriever hard negatives mined + false negatives filtered (teacher / NV-Retriever 95%); Qwen3-Embedding-0.6B | 2 | fine-tuned Recall@100 up on val | candidates built (D40), queued |
| 8 | Assistant on a capable model, extractive JSON answers, entailment check, prompts tuned on val | 6 | false abstention and unsupported-claim rates down on val | |
| 9 | ONNX INT8 student on CPU, GPU batching, 3 seeds for bi-encoder and teacher, per-user click propensity | 3, 4, 5 | CPU cascade latency and seed intervals reported | |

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
| The GPU is shared with a WSL workload (found during 2b) that holds up to ~18 GB and runs at up to 99% | Above ~5-6 GB of our own memory, Windows pages GPU memory to system RAM and steps become 50x slower | GradCache loss for the bi-encoder, one GPU job at a time, modest batch sizes; every GPU job is checked for paging (high utilization at low power) |
| No GitHub credentials in this session | Commits cannot be pushed | Commit locally as prabhav001; push when credentials are available (see "Blockers") |
| No LLM API key in the environment | Assistant cannot call a hosted model | Pluggable client; local open model fallback; mocked LLM for CI |

## Review

2026-12-23: design review against KDD Cup 2022 ESCI and Amazon ML Challenge 2026 solutions and
2024-26 literature, with a prioritised improvement plan: [docs/REVIEW.md](REVIEW.md).

## Blockers

- **Shared GPU (2026-12-22):** a WSL virtual machine on this PC (`vmmemWSL`, ~46 GB RAM) runs its
  own GPU job, intermittently at up to 99% utilization and ~18-22 GB of VRAM. It was left alone
  (not this project's to stop). GPU steps are 2-6x slower than on an idle 4090 and only about
  5-10 GB is usable. Wall-clock times in this log are on the shared GPU.
- **GitHub push: resolved 2026-12-23.** The session had no GitHub credentials; signed in as
  prabhav001 with the GitHub CLI device flow (`gh auth login --web`, approved in a browser),
  added the `workflow` scope (`gh auth refresh -s workflow`, needed to push the CI file) and set
  git to use it (`gh auth setup-git`). The token is stored in plain text in the GitHub CLI's
  hosts.yml because Windows Credential Manager is not reachable from the session.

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

- **D9 Fine-tuning recipe: CachedMultipleNegativesRankingLoss, batch 256 (mini-batch 64),
  lr 3e-5, 1 epoch, warmup 10%, bf16, NO_DUPLICATES sampler, products cut to 128 tokens for
  training.** Why: plain MNRL at batch 256 needs ~14 GB and paged on the shared GPU (10 s/step);
  GradCache gives the same loss and gradients at <6 GB. A big batch matters because every other
  product in the batch is a negative. NO_DUPLICATES keeps a query's other E products out of its
  batch, where they would be false negatives. 128 training tokens halve the cost; titles and
  first bullets carry most of the signal. One epoch, no early stopping on val: a fixed recipe
  avoids spending val on hyper-parameter search.
- **D10 Queries without an I-labelled product keep their positives as plain pairs** (a second
  dataset trained alongside the triples). Why: only 10,657 of 18,799 train queries have an I
  label; dropping the rest would remove 42% of the positives.
- **D11 Candidate set = RRF of BM25 top-200 and dense top-200, cut to 100; rank features capped
  at 201.** Why: the service cannot afford top-1000 lists, and training, offline evaluation and
  serving must see identical rank features. Depth 200 per list covers almost all of the fused
  top 100.
- **D12 Pair-level BM25 from per-field sparse matrices** (`ranking.lexical`) instead of
  bm25s scores. Why: features are needed for judged products that retrieval never returned and
  for 100 candidates per request in under a millisecond. Same tokenizer as retrieval; scores
  equal bm25s's up to the constant (k1 + 1) factor (rank correlation 0.99 on val), which does
  not matter to a tree model.
- **D13 LambdaMART trains on judged pairs only (not judged + unjudged candidates as label 0).**
  Why, measured on val: the union variant scores higher on funnel nDCG@10 (0.430 vs 0.398) but
  *below retrieval order* on the Task 1 protocol (0.819 vs 0.836), while judged-only improves
  both (Task 1 0.861). The union model puts more judged products into the top 10 (43.9% vs
  39.1%) but fewer of them are exact (63.2% vs 65.7%): it learns which products look like
  ones Amazon chose to judge, which the funnel metric rewards because unjudged products count
  as 0. That is a metric artefact, not better ranking. LightGBM `label_gain` = ESCI gains so
  lambdas weight swaps as nDCG does.

- **D14 One GPU job at a time, through `scripts/gpu_queue.sh`, launched detached.** Why: on the
  shared GPU, two of our jobs together (plus the WSL workload) overflow GPU memory; Windows then
  pages it to system RAM and jobs slow from ~0.1 s/step to 10-30 s/step or stall. A single
  queue made every later GPU job run at full speed. CPU-only work (FAISS, features, LambdaMART,
  simulation) runs alongside it.
- **D15 Serve with HNSW (M = 32, efConstruction 200, efSearch 256).** Why, measured on val with
  one CPU query at a time (8 threads): exact IndexFlatIP costs 33 ms p95, over the 25 ms
  retrieval budget on its own; HNSW keeps 98.3% of the exact top 100 (R@100 0.646 vs 0.655)
  at 3.0 ms p95. IVF-Flat (nprobe 64) is as fast but loses more (overlap 0.96); IVF-PQ loses
  more still. Runs used for training and offline evaluation keep exact search, so model
  comparisons are not mixed with ANN error; the serving loss is reported separately.
- **D16 Teacher = cross-encoder/ms-marco-electra-base (ELECTRA-base, 110M), 128 tokens, batch
  32, lr 2e-5, 1 epoch on all 377,878 judged train pairs.** Why: the planned DeBERTa-v3-base
  ran at 9.4 s/step on the shared GPU (memory paging), i.e. ~31 hours an epoch. ELECTRA-base
  is mid-sized, lighter in memory, already trained for query-passage relevance on MS MARCO,
  and runs at 0.1 s/step here (20 min an epoch). One seed only (stated deviation, see plan
  review): it is an offline labeller; seed variance is measured on the served models.
- **D17 Click model parameters (Step 5): examination 1/k, click-if-examined E 0.60, S 0.30,
  C 0.10, I 0.02, unjudged 0.05.** Why: ESCI has no clicks, so these are stated assumptions in
  the usual PBM shape (steeply falling examination; E clearly above S above C). Unjudged
  products get a low rate because ranking unjudged items highly is what an offline lower bound
  cannot reward, and a high rate would let a ranker "win" online by promoting unjudged items.
  The analytic power formula is checked by simulating 1,000 A/B tests at the computed size.
- **D18 Assistant LLM = local Qwen/Qwen2.5-3B-Instruct (greedy) in this session; Claude
  (claude-opus-5-5 via the Anthropic SDK, structured outputs for the plan) when credentials
  are configured.** Why: no API key or `ant` login exists on this machine; the guide says the
  evaluation, not the model, is the point. A 3B model is the largest that fits the shared GPU
  comfortably. Grounding is enforced by code (citation and attribute checks), not trusted to
  the model, so a smaller model shows the checks working.

- **D19 Stack slice: 15% of train queries (2,820) are held out of student training; the
  stacked LambdaMART (student score as a feature) trains only on them.** Why: student scores on
  queries it was trained on are in-sample and over-confident; a stack trained on them would
  over-trust the feature and then meet honest scores on val, test and in the service. The
  cost is 15% less data for the student.
- **D20 Cross-fit the dense features LambdaMART trains on (2 folds of train queries).** Why,
  measured: the fine-tuned bi-encoder's R@100 is 0.678 on train queries (which it was trained
  on) vs 0.654 on val, while BM25 (0.578 / 0.585) and the off-the-shelf model (0.608 / 0.616)
  are equal on both, so its scores are inflated in-sample, and `rank_dense` already carries 41%
  of LambdaMART's gain. That is the guide's leak warning ("a feature computed using judged
  pairs"). Two extra bi-encoders, each trained on one half of the train queries, give every
  train query out-of-sample `rank_dense` / `dense_cos` and candidate lists. The served model
  stays the one trained on all train queries. Kept only if it helps on val.
- **D21 GPU queue watchdog set to 3 hours, not 10 minutes.** Why: during the external job's
  heavy phases even a 4096x4096 matmul does not finish in 2 minutes, but our jobs resume when
  the phase ends; killing them only lost work. Jobs also cap their own GPU memory
  (`SHOPSEARCH_GPU_FRACTION` = 0.18) and use gradient checkpointing (teacher peak 2.05 GB).

- **D22 Dynamic INT8 quantization of the student on CPU: rejected.** Measured (200 val queries,
  8 threads, 100 candidates): ranker stage p50 951 ms fp32 vs 1,005 ms INT8 at 128 tokens, so
  no speed-up on this CPU (PyTorch's dynamic-quantized Linear layers bring no gain here).
  Shorter product text does help: 438 ms at 64 tokens.
- **D23 Served ranker = cascade: LambdaMART re-ranks all 100 candidates (0.4 ms), then the
  student re-orders LambdaMART's top 20.** Why, measured on val (3 seeds): the cascade scores
  *higher* than the student on all 100 (funnel nDCG@10 0.4073 vs 0.4058; +0.0092
  [0.0032, 0.0152] over LambdaMART vs +0.0077 [0.0001, 0.0154]) at one fifth of the
  cross-encoder cost: LambdaMART's top 20 holds what the student needs, and the student no
  longer over-rates deep candidates. K = 10 / 20 / 30 / 50 / 100 gave 0.4041 / 0.4073 /
  0.4074 / 0.4071 / 0.4058, so 20 is the smallest K at the plateau. A student on 100
  candidates on CPU (~1 s) cannot meet any sensible budget.

- **D24 Served configuration: cascade with the student on the GPU; LambdaMART alone on a
  CPU-only host.** Why, measured (one query at a time, 200 val queries): with the student on
  the GPU, total p95 is 68 ms (ranker 19 ms) for the cascade, 66 ms for the student on all 100
  and 79 ms for the stack, all inside the 150 ms budget; on CPU the cascade is 311 ms p95
  (K = 20) or 214 ms (K = 10) and only LambdaMART fits (55 ms). 16 intra-op threads were
  slower than 8 (the CPU is shared). Among the in-budget options the cascade was chosen over
  the stack although the stack's mean is higher (val funnel 0.4186 vs 0.4119), because the
  stack's three seeds spread 0.4135-0.4271 (early stopping on only 282 queries chose 7, 305
  and 33 trees) while the cascade's spread 0.4108-0.4131; the stack is reported as a variant.
- **D25 Assistant evaluation requests: rewrite prompt v2 plus a code filter.** Why: my spot
  check of 30 v1 rewrites (Qwen2.5-1.5B) found 16 that added constraints the query never had
  ("in black size 8", "fits my 10-inch plate") or changed its meaning, which would grade the
  assistant against labels for a different request. v2 adds rules and four examples; a filter
  rejects any rewrite that adds a number, colour, material or size/price word (stemmed) and
  falls back to "I'm looking for <query>." Result: 192 of 200 kept; spot check of 30: 25
  faithful, 5 still invent a product type or a title (e.g. "tunisian 10mm" -> embroidery
  thread), which a vocabulary filter cannot see. Spot checks were done by Claude (the AI
  building the project), not by a human.
- **D26 Test was scored once,** after D13-D24 were fixed on val (`shopsearch.evaluate_final`,
  2026-12-22 23:3x). The report was regenerated afterwards only to add rows already defined
  on val (cascade) and fix labels; no model or setting changed after seeing test numbers.

- **D27 Assistant prompts v2: numbered cards, the model cites [n], code maps n to the product
  id.** Why, measured on the first 17 requests with v1: the 1.5B model wrote product titles in
  brackets instead of 10-character ids, so 8 of 17 answers had no valid citation and fell back.
  Short numbers are what small models copy reliably (as in RAG citation); the user still sees
  product ids, and an out-of-range number counts as an invalid citation. Also: a worked example
  in the prompt was copied verbatim into answers ("the Zephyr Light ... is also waterproof"),
  so the prompt now gives a format line with placeholders instead of an example sentence; and
  planned queries that add constraint words are dropped by the same code filter as D25.
- **D28 Report the hand check's 24% free-text slip rate as the assistant's main limitation
  rather than widen the checker on test.** Why: the checker vocabulary (colour, material,
  brand) is what the guide specifies and was fixed before the run; changing it after reading
  test answers would be tuning on test. The fixes (extractive answers, an entailment check, a
  larger model) are listed for the next iteration, to be developed on val requests.

- **D29 Stop the remaining bi-encoder ablations (2 hard-negative variants, 2 extra seeds).**
  Why: at 00:59 on 2026-12-23 the external GPU workload returned and `bm25_i` ran at 50 s/step
  (ETA 7.5 h); my job would also have slowed that workload by competing for GPU memory. They are
  not on the critical path (every downstream stage uses the seed-0 model chosen before they
  ran). Deviation from "3 seeds for anything trained": the bi-encoder has one seed; LambdaMART,
  the student and the stack have three. Finish with `bash scripts/gpu_queue.sh screen_bm25_i
  screen_bm25_unjudged seeds_judged_i` and `python -m shopsearch.report step2`.
  Done ablation: judged I negative vs in-batch only, +0.0048 R@100 [0.0012, 0.0084] p = 0.01,
  +0.0101 nDCG@10 [0.0069, 0.0132] p = 0.0001 (val).

- **D30 (v2 item 1) Use the full version's extra train queries, but not as a plain mix.**
  Measured: the full ESCI version adds 53,999 US train queries (973,400 judgements, 603,741
  products outside the evaluation corpus) and shares no query id or query string with our val or
  test. Its labels are 81.0% E, 13.0% S, 1.0% C, 5.0% I, against 43% E and 17% I in the reduced
  version (which keeps the harder queries). Plan: the bi-encoder takes the extra E pairs as
  positives (they are what it lacks); the teacher and student see the extra queries in a first
  stage and finish on the reduced train set (or the extra pairs get a lower weight), so their
  class probabilities stay calibrated to the hard queries the expected-gain score ranks; each
  choice is measured on val. The evaluation corpus stays at 482,105 products.

- **D31 (v2 item 2) Order of retrieval work set by the miss audit: deeper re-ranking first,
  then semantic recall, typo channel last; no brand channel.** Measured on val
  (`results/v2_item2_miss_audit_us.md`, v1 hybrid, top 100): 5,857 of 32,800 E pairs (17.9%)
  are missed. Causes: ranked out (product matches but is outranked) 61.6%, 78% of them inside
  the top 1,000; no word overlap 23.0%; numbers 6.9% (often prices, which product text lacks);
  typos 5.6% (56 queries); wrong brand 2.0%. So about half of all misses are E products already
  between ranks 100 and 1,000: re-ranking 300-500 candidates with a cheap learned filter is the
  biggest lever, as the AMLC 2026 winners' shortlist-then-filter design suggests. The first
  audit draft blamed 46% on brands because ordinary words that are also brand names ("life",
  "home") counted as brands; fixed by requiring 20+ products per brand and that the word not be
  mostly an ordinary title word.

- **D32 (v2 item 2) Depth: 300 candidates hold 80.7% of E products vs 69.9% at 100 (val,
  v2 retriever, lists cut at 500; 500 candidates: 84.5%).** Full features for 300-500
  candidates cost ~35-55 ms on CPU (budget 20 ms), so a cheap filter must cut the pool to
  100 first. First filter (LightGBM on retrieval ranks/scores, trained on *judged* pairs):
  Recall@100 0.6903 vs 0.6993 for plain RRF (-0.0090 [-0.0157, -0.0023], p = 0.01), rejected.
  Why it lost: judged pairs pit E against Amazon's near-miss I products, not against the
  random deep candidates the filter must push down; training on unjudged candidates as
  negatives instead would learn judged-likeness (the D13 trap) and inflate Recall on judged E
  without better relevance. Next: label a sample of pool candidates with the v2 teacher and
  train the filter on those labels (distillation), evaluated on val Recall@100 as here.

- **D33 (v2 item 6) Context features accepted.** LambdaMART with 15 context features
  (candidate-list gaps and z-scores, negation, brand rivals; `ranking.context`), cross-fitted
  v1 features, 3 seeds, val: funnel nDCG@10 0.4054 -> 0.4126 (+0.0072 [0.0041, 0.0103],
  p = 0.0001), Task 1 0.8594 -> 0.8634 (+0.0041 [0.0023, 0.0058], p = 0.0001). The gap of a
  product's dense score to the query's best candidate is now the top feature (43% of gain).
  The negation slice (188 val queries) moved only 0.2766 -> 0.2815: the negation features
  alone do not fix negations; the cross-encoders still do that better. Measured on v1 features
  (item 6 is independent of item 1); to be re-applied to the v2 features.
- **D34 (v2 item 1) Two-stage teacher with the extra data accepted.** Val Task 1 nDCG 0.8744
  -> 0.8790 (+0.0046 [0.0010, 0.0080], p = 0.011); funnel nDCG@10 0.4122 -> 0.4129 on each
  version's own candidates. Stage 1 (1.35M judged pairs) took 1 h 05 min, stage 2 20 min on the
  free 4090.

- **D35 (v2 item 9, preliminary) ONNX Runtime for the CPU student.** Same 200 val queries,
  8 threads, CPU busy with the GPU job's data loading: 10 candidates p50 PyTorch fp32 395 ms,
  ONNX fp32 132 ms (identical scores), ONNX INT8 104 ms (per-query Spearman 0.955 with
  PyTorch); 20 candidates 373 / 251 / 175 ms (INT8 Spearman 0.968). ONNX fp32 is a free 1.5-3x;
  INT8 needs a cascade-nDCG check before use. Absolute times to be re-measured on a quiet
  machine (`python -m shopsearch.serve.onnx_student bench`).

- **D36 (v2 item 5) Stacker on the cascade's top 20 accepted in design; to be retrained on
  5-fold students.** Following the AMLC 2026 winners' "tree + text + rank" stacker:
  LambdaMART (context features, train scores out-of-fold over 5 folds) orders the 100
  candidates, the student scores its top 20, and a LightGBM re-orders them from LambdaMART's and
  the student's scores, ranks, gaps and query type (`ranking.stacker`). Val, v1 students on the
  held-out stack slice: funnel nDCG@10 0.4233 / 0.4253 / 0.4255 for student seeds 0 / 1 / 2,
  +0.0100 / +0.0131 / +0.0133 over LambdaMART-with-context (p <= 0.001 each). With the stronger
  LambdaMART the plain cascade (student order on the top 20) is no longer significant
  (+0.0016 / +0.0029 / +0.0040): the stacker is what keeps the student's value. Early stopping
  on ~380 queries chose 139 / 46 / 3 trees: trained on only ~2,500 queries, it is still fragile,
  which the 5-fold out-of-fold students (every train query) are meant to fix.

- **D37 (v2 item 1) Student with the extra data accepted; out-of-fold students start from one
  shared extra-only stage.** The two-stage student (teacher_x labels) vs v1, seed 0, val:
  Task 1 nDCG 0.8701 -> 0.8744 (+0.0043 [0.0012, 0.0075], p = 0.008); funnel nDCG@10 0.4069 ->
  0.4116 (+0.0047 [-0.0009, 0.0102], p = 0.10) on each version's own candidates. For item 5's
  five out-of-fold students, stage 1 runs once on the extra queries only (no reduced train query,
  so no fold sees its own queries) and each fold runs stage 2 from it: ~1.5 h of GPU instead of
  ~4 h for five full two-stage runs.

- **D38 (v2 item 4) DeBERTa-v3-large teacher: field markers + label smoothing 0.1, two-stage
  extra-data recipe, lr 1e-5, batch 32, 128 tokens; no FGM.** Measured on the 4090 (shared with
  a bi-encoder job): forward+backward 0.32 s for 32 x 128 tokens, about 0.45 s per training step
  with the optimizer, so ~7 h for the two stages; FGM adds a second forward+backward (~0.8 s
  per step, ~11 h). The KDD winner's measured +0.0032 bundles the large model with AWP/FGM, so
  FGM alone is not worth +4 h now; the field-marker input and label smoothing cost nothing.
  FGM and AWP are implemented (`train_model(fgm_eps=...)`) for a later run. The winner's cheap
  "ensemble" gain is planned as the average of this teacher and teacher_x.
- **D39 GPU jobs may now run two at a time.** D14's one-job rule existed because the WSL job
  held up to 22 GB. With it paused, the bi-encoder jobs use ~2.5 GB and leave the GPU ~60% idle
  (they are limited by CPU-side tokenisation), so the DeBERTa teacher runs alongside them
  (`scripts/v2_item4_teacher.sh`), with memory caps per job. If the WSL job comes back, return
  to one job at a time.
- **D40 (v2 item 7) Mined hard negatives filtered by the teacher.** Candidates: each train
  query's top 30 from the v2 retriever (BM25 for the extra queries), minus its judged E/S/C:
  1,931,855 pairs over 72,090 queries (`retrieval.mine`). teacher_x scores them; only those
  with expected gain < 0.02 may be negatives (judged I stay eligible). Queued after item 5
  (`scripts/v2_item7_chain.sh`).

- **D41 (v2 item 4) Bug: DeBERTa-v3-large trained in fp16 weights and diverged to NaN; fixed.**
  The first DeBERTa run (16:52-19:26, ~2.5 GPU hours) had loss NaN from step 1: transformers 5
  keeps a checkpoint's stored dtype, and deberta-v3-large is stored in fp16, so AdamW updated
  fp16 weights and overflowed (ELECTRA and MiniLM are stored in fp32, which is why every earlier
  model trained). My speed benchmark checked timings, not loss values, so it did not catch it.
  Fixes: cross-encoders always load in fp32 (bf16 only for compute), and `train_model` now
  stops at the first non-finite loss. Verified: loss 1.52 -> 1.25 in 30 steps; relaunched 19:5x.
  Also: a NaN debug run started while the filter-pool scoring held most GPU memory pushed the
  GPU to 24 GB and paging; stopped after ~15 min. Check free memory before any extra GPU job.
- **D42 (v2 items 1 + 6) v2 retriever + cross-fitted LambdaMART with context features.** Val,
  3 seeds, each version on its own candidates: funnel nDCG@10 v1 0.4126 -> v2 0.4198
  (+0.0072 [0.0034, 0.0111], p = 0.0003; seeds 0.4190-0.4207); Task 1 0.8634 -> 0.8640
  (+0.0006, p = 0.59). The gain is the retriever's (more E products among the candidates).
  LambdaMART alone now scores above the v1 teacher on all 100 candidates (0.412).

- **D43 (v2 items 3, 8) LLM = qwen2.5-coder:32b on the RTX 5090 PC's Ollama server, 4,096-token
  context; Claude and any OpenAI-style API kept as options.** The user chose a local model for now
  and asked to keep provision for API keys. Three Ollama servers answered on the LAN; the user
  named the 5090 one. With the server's default large context the 32B Q4 model needed 37.6 GB and
  spilled 6.3 GB to CPU: 18 tokens/s. With `num_ctx` 4,096 (our prompts are ~1,650 tokens) it fits
  in 22 GB of VRAM: 73 tokens/s, ~1-3 s per assistant request, and it uses none of this PC's GPU.
  It returns schema-valid JSON through Ollama's `format`; its first plan was faithful ("frog candy
  dish") where the 1.5B model added constraints. Clients: `OllamaLLM`, `OpenAICompatLLM`,
  `ClaudeLLM` (`assistant.llm`); settings from env / git-ignored `.env`. Caveat: other users of
  that server who use long contexts and our 4K requests will make it reload the model (~7 s).

- **D44 (v2 item 3) The qwen2.5-coder:32b judge is too weak to fill unjudged labels; not used
  for metrics yet.** Prompt v1 (strict ESCI definitions) under-called E (recall 38% on 200 train
  pairs); prompt v2 (lenient E as annotators use it, 8 train examples) on train: accuracy 46.5%,
  kappa 0.287. Measured once on 1,000 stratified val pairs: accuracy 44.0%, kappa 0.253, judge-E
  precision 50.4% / recall 49.6% (`results/v2/v2_item3_judge_val_v2_us.md`). For scale: the
  fine-tuned teacher's class-balanced accuracy on val is 55.1% (E 69%), so ESCI labels are noisy
  for any model, but a judge that agrees with humans on E only half the time would move the
  funnel metric by its own errors. Next: a stronger general instruction model (a coder model is
  not built for this), or an API model; the harness (`shopsearch.judge`) is ready for either.

- **D45 (v2 item 2) Cheap learned filter rejected for good.** Trained on teacher_x labels of
  3,000 train queries x 500 pool candidates (1.5M pairs): Recall@100 0.6977 vs 0.6993 for RRF
  (-0.0016 [-0.0078, 0.0045], p = 0.61). With only ranks and scores as inputs it learns RRF
  again (rank_dense carries 82% of its gain). The depth gain (80.7% of E in the top 300) needs
  the full features on 300 candidates; next step for item 2 is to measure that, and its cost.
- **D46 (v2 item 5) v2 stacker accepted: funnel nDCG@10 0.4352 on val.** LambdaMART v2 with
  context (0.4207, seed 0) + stacker on its top 20 using out-of-fold students (5 folds, each
  started from one extra-data stage 1; trained on 16,981 train queries): +0.0144
  [0.0087, 0.0202], p = 0.0001. The plain cascade adds only +0.0028 (p = 0.42). Against the v1
  served system on val (0.4119) the v2 pipeline is +0.023. Fold students took ~13 min each.

- **D47 (v2 item 3) Judge model: qwen2.5:32b-instruct on the LAN's third Ollama server
  (172.16.63.231), not the coder model.** The user allowed using the other LAN servers.
  172.16.63.139 lists the same models as the 5090 PC (.68); .231 serves qwen2.5:32b-instruct
  (general instruction model) and bge-m3, fully in VRAM at 72 tokens/s with a 4K context.
  Same prompt (judge_v2): on 200 train pairs 54.5% / kappa 0.393 (coder: 46.5% / 0.287); once on
  1,000 stratified val pairs 50.8% / kappa 0.344, judge-E precision 48.0%, recall 64.0% (coder:
  44.0% / 0.253). "Fair" agreement: used only for an *estimate* of nDCG with unjudged products
  filled in, always reported next to the lower bound, never in place of it. The assistant
  (item 8) will compare both models on val requests.

- **D48 (v2 item 7) First mining run filtered out almost everything; rerun with P(I) > 0.7.**
  The teacher scored the 1,931,855 mined candidates (top 30 of the retriever, judged E/S/C
  removed): argmax E 44.8%, S 29.7%, C 6.0%, I 19.5%; median expected gain 0.39. So naive mining
  of the retriever's top results would mostly have used *relevant* products as negatives: the
  false-negative trap, measured. My first cut ("expected gain < 0.02", set without looking at
  the distribution) kept 192 candidates, so that retrain (5,531 s) was effectively the
  judged-I recipe again: val R@100 0.6763 vs 0.6743, hybrid 0.7002 vs 0.7009 (no change).
  Rerun with negatives = candidates with teacher P(I) > 0.7: 202,477 negatives over 27,910
  queries (`scripts/v2_item7_retry.sh`, started 00:21).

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

Step 2b, fine-tuned bi-encoder (BGE-small + judged I hard negatives, seed 0):

| Retriever | R@100 E | R@500 E | R@100 E+S | nDCG@10 |
|---|---|---|---|---|
| Fine-tuned bi-encoder | 0.6544 [0.6392, 0.6698] | 0.8152 [0.8021, 0.8280] | 0.5827 [0.5687, 0.5967] | 0.3598 [0.3470, 0.3726] |
| Hybrid (fine-tuned + BM25) | 0.6930 [0.6783, 0.7074] | 0.8356 [0.8235, 0.8477] | 0.6124 [0.5985, 0.6259] | 0.3751 [0.3624, 0.3877] |

Fine-tuning adds +0.038 R@100 over the off-the-shelf model; the fine-tuned hybrid is +0.108
[0.099, 0.117] over BM25. Hard-negative variants and seeds: see below when finished.

Step 3a, LambdaMART on 32 features, re-ranking the 100 candidates (3 seeds, val):

| Ranker | nDCG@10 funnel | nDCG Task 1 | nDCG@10 Task 1 |
|---|---|---|---|
| Retrieval order (RRF) | 0.3744 [0.3616, 0.3871] | 0.8364 [0.8297, 0.8427] | 0.7210 [0.7118, 0.7300] |
| LambdaMART, judged rows, seed 0 / 1 / 2 | 0.3981 / 0.3973 / 0.3990 | 0.8605 / 0.8604 / 0.8605 | 0.7627 / 0.7636 / 0.7632 |
| LambdaMART, judged + unjudged as I (seed 0) | 0.4298 | 0.8188 | 0.6848 |

Judged-only LambdaMART vs retrieval order (seed 0): funnel +0.0237 [0.0166, 0.0308], Task 1
+0.0241 [0.0201, 0.0282], both p = 0.0001.

Step 3b, cross-encoder teacher (ELECTRA-base, 1 epoch, 28 min, val):

| Ranker | nDCG@10 funnel | nDCG Task 1 | nDCG@10 Task 1 |
|---|---|---|---|
| Teacher | 0.4122 [0.3988, 0.4256] | 0.8744 [0.8683, 0.8804] | 0.7896 [0.7811, 0.7979] |
| minus LambdaMART (3-seed mean) | +0.0141 [0.0061, 0.0222], p = 0.0004 | +0.0139 [0.0094, 0.0185], p = 0.0001 | |

Step 2c, FAISS indexes for the fine-tuned embeddings (CPU, batch size 1, 8 threads, k = 100):

| Index | Param | R@100 E | Overlap@100 with exact | p50 ms | p95 ms | Size MB | Build s |
|---|---|---|---|---|---|---|---|
| Flat (exact) | - | 0.6546 | 1.000 | 31.0 | 32.8 | 706 | 0 |
| HNSW32 | efSearch 256 | 0.6459 | 0.983 | 1.9 | 3.0 | 831 | 91 |
| HNSW32 | efSearch 512 | 0.6479 | 0.992 | 3.5 | 5.5 | 831 | 91 |
| IVF-Flat 4096 | nprobe 16 | 0.5889 | 0.885 | 0.7 | 1.0 | 716 | 61 |
| IVF-Flat 4096 | nprobe 64 | 0.6269 | 0.960 | 2.2 | 2.8 | 716 | 61 |

(Full table incl. IVF-PQ and efSearch 128: `indexes/us/<name>/index_comparison.md`, copied to
`results/step2_retrieval_us.md` at the end of Step 2.)

Step 3c, distilled student (MiniLM-L6, two heads, 3 seeds, 15-17 min each, val):

| Ranker | nDCG@10 funnel | nDCG Task 1 | nDCG@10 Task 1 |
|---|---|---|---|
| Student, kd head | 0.4058 [0.3927, 0.4188] | 0.8706 [0.8645, 0.8765] | 0.7826 [0.7742, 0.7909] |
| Student, cls head | 0.4054 [0.3923, 0.4185] | 0.8707 [0.8647, 0.8766] | 0.7825 [0.7741, 0.7909] |
| Cascade: LambdaMART top 20 re-ordered by the student (kd) | 0.4073 [0.3942, 0.4206] | - | - |

Student (kd) vs LambdaMART: funnel +0.0077 [0.0001, 0.0154] p = 0.046; Task 1 +0.0101
[0.0057, 0.0147] p = 0.0001. It keeps 55% (funnel) and 73% (Task 1) of the teacher's gain
over LambdaMART, at 22M parameters vs 110M. Seed intervals are narrow (funnel 0.4035-0.4082).

Step 4 (first check, LambdaMART ranker, CPU, 100 sequential queries): p50 42.7 ms, p95 46.4 ms
end to end (encode 12.7, BM25 17.0, ANN 1.0, fusion 4.5, features 14.5, rank 0.4 ms p95).

Step 5 (simulator check, val, retrieval order vs LambdaMART): clicks@3 +5.1% relative; A/B
needs 10,050 users per arm (simulated power 0.79 at that n), team-draft interleaving 8,085
users in total (power 0.79): 2.5x fewer. The final comparison (LambdaMART vs student) is in
Step 7.

## Final results (test, 8,956 queries; full tables in results/step7_final_us.md)

| System | Recall@100 E | nDCG@10 funnel | nDCG Task 1 | p95 |
|---|---|---|---|---|
| BM25, no re-ranking | 0.5814 | 0.3189 | - | - |
| Hybrid (BM25 + fine-tuned), no re-ranking | 0.6876 | 0.3749 | 0.8395 | 40 ms CPU |
| + LambdaMART (cross-fitted) | 0.6876 | 0.4024 | 0.8626 | 55 ms CPU |
| + student on all 100 | 0.6876 | 0.4030 | 0.8737 | 66 ms (GPU student) |
| + cascade, student on LambdaMART's top 20 (served) | 0.6876 | 0.4113 | 0.8689 | 68 ms (GPU student) |
| + stack (student score as a LambdaMART feature) | 0.6876 | 0.4184 | 0.8734 | 79 ms (GPU student) |
| Teacher on all 100 (offline) | 0.6876 | 0.4076 | 0.8767 | - |

Test agrees with val on every ordering.

Step 6 (200 test requests, local Qwen2.5-1.5B): citation validity 99.0% first attempt / 100%
final; unsupported colour-material-brand 2.5% / 0%; recommendation precision 36.9% (76.2% of
judged cited products are E); correct abstention 50.9%, false abstention 64.3%; 91.5% ok first
time, 5.5% regenerated, 3.0% fallback; 2.5 s p50 / 12.8 s p95. Hand check of 50 answers: 12
contain a free-text claim the card does not support (results/step6_handcheck_us.md).

Step 4 load test (one worker): LambdaMART on CPU p95 59 ms up to 20 rps, saturates ~20 rps;
served cascade (student on GPU) p95 63 ms up to 10 rps, saturates ~16 rps; 0 errors. Simulated A/B (LambdaMART vs cascade): 117,562 users
for 80% power on clicks@3 (+2.0%), team-draft interleaving 45,228 (2.6x fewer).

## Work log

- 2026-12-23: v2 item 1, CPU part: `shopsearch.data_large` (53,999 extra train queries, 973,400
  judgements, 603,741 extra products, no overlap with val/test), BM25 top-200 lists for the extra
  queries, retriever `--extra` (952K training examples vs 164K), two-stage teacher
  (`--extra-stage1`) and `extra` scoring split, `SHOPSEARCH_TRAIN_DEVICE` for CPU smoke tests;
  smoke tests pass. Execution plan, AMLC 2026 winners' lessons and the human-input list added
  to docs/REVIEW.md.

- 2026-12-22: Rebuilt `data/processed/us` on the GPU PC; `results/step1_*.md` came out
  byte-identical (Step 1 is reproducible across machines). 21 tests pass.
- 2026-12-22: Step 2a. `shopsearch.retrieval.{common,bm25,dense,fusion,evaluate}`. BM25 index
  (about 2 min), BGE-small corpus encoding (184 s on the 4090), train/val top-1000 runs.
- 2026-12-22: Step 2b. First run stalled (GPU paging); switched to GradCache (D9). judged_i
  seed 0 trained in 28 min. Screening of the other variants running.
- 2026-12-22: Step 3a. Lexical matrices (2.5 min), features for 2.05M train / 227K val pairs
  (4 min), LambdaMART 3 seeds (30 s). Union variant tested and rejected (D13).
- 2026-12-22: GPU troubles: a second `none` run, a teacher smoke test and the FAISS query
  encoder all on the GPU together made jobs page and stall (one ran 70 min to step 262/640 and
  was stopped). Fixed by D14 and by encoding FAISS queries on the CPU. DeBERTa teacher
  replaced (D16).
- 2026-12-22: Step 6 code: `shopsearch.assistant` (LLM clients, plan/search/answer/check,
  versioned prompts) and 25 plumbing tests with a mocked LLM and a fake searcher.
- 2026-12-22 21:01-22:43: teacher trained (28 min) and scored; 3 students (15-17 min each).
- 2026-12-22 22:43-23:18: cross-fitting (2 fold bi-encoders); cross-fitted LambdaMART (D20)
  and stack; latency benchmarks (D22-D24); test runs, features and scores; final report once
  (D26); A/B on test; failure analysis (results/step7_failures_us.md).
- 2026-12-22 23:47: assistant requests v1 rejected after spot check (D25); v2 built.
- 2026-12-22 23:59: assistant run stopped after 17 requests (D27); prompts v2; 200-request run
  2026-12-23 00:02-00:20; hand check of 50 answers (D28); load tests; README completed.
- 2026-12-22: Steps 4-5 code written (pipeline, FastAPI app, A/B + interleaving simulator) and
  unit-tested; FAISS comparison running on the fine-tuned embeddings.
