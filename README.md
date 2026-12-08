# ShopSearch

Two-stage product search on Amazon's [Shopping Queries Dataset (ESCI)](https://github.com/amazon-science/esci-data):
fast candidate retrieval, an accurate re-ranker, a served API with a latency budget, a simulated
A/B test, and a shopping assistant that answers only from ranked results. Every number is measured
on human relevance labels, with 95% confidence intervals.

**Status:** Step 1 (data, splits, evaluation core) done. Setup and commands: [docs/SETUP.md](docs/SETUP.md).

| Step | What | Status |
|---|---|---|
| 1 | Data pipeline, splits, metrics, CIs, sanity baselines | done |
| 2 | Retrieval: BM25, bi-encoder, fine-tuned bi-encoder, FAISS | next |
| 3 | Ranking: LambdaMART, cross-encoder teacher, distilled student | |
| 4 | Serving: FastAPI with a per-stage latency budget | |
| 5 | Simulated A/B test and interleaving | |
| 6 | Grounded shopping assistant | |
| 7 | Final evaluation on test | |

## Data (US locale, reduced Task 1 version)

| Split | Queries | Judgements |
|---|---|---|
| train | 18,799 | 377,878 |
| val (10% of ESCI train, seed 0) | 2,089 | 41,775 |
| test (ESCI's own) | 8,956 | 181,701 |

Corpus: 482,105 US products (every product judged for some query in this version). Counts match
the esci-data README exactly; the pipeline fails if they do not. Full table:
[results/step1_data_us.md](results/step1_data_us.md).

## Two nDCG protocols

1. **Task 1 protocol** (ESCI paper, KDD Cup 2022): re-rank only the ~20 judged products of each
   query; nDCG over the whole list. Published scores use this protocol.
2. **Funnel protocol** (this project's headline): retrieve from the 482K-product corpus, re-rank
   the top 100, nDCG@10. Unjudged products count as irrelevant, so it is a lower bound and not
   comparable to published Task 1 scores.

Gains follow KDD Cup 2022: E = 1.0, S = 0.1, C = 0.01, I = 0. The esci-data baseline evaluation
script swaps S and C (S = 0.01, C = 0.1) when it calls trec_eval, so its published 0.83 uses
different gains; `metrics.ESCI_GAINS_REPO_TREC_EVAL` reproduces that mapping for comparison.

## Findings so far

| Finding | Number (US) | Source |
|---|---|---|
| Random order already scores high on the Task 1 protocol | nDCG 0.7469 [0.7439, 0.7498] on test, 5 seeds | [step1_sanity_us.md](results/step1_sanity_us.md) |
| The examples file's row order leaks a little label signal | example_id order beats random by +0.0064 [0.0017, 0.0112] nDCG on val, p = 0.009 | same |
| The reduced version keeps queries with an Exact product | 1 of 8,956 test queries has no E label | [step1_data_us.md](results/step1_data_us.md) |

So example_id and file order are never used as features, and every Task 1 score is read against
the 0.747 floor rather than 0.

## Layout

```
src/shopsearch/
  download.py   Step 1.1  fetch the dataset, verify checksums
  data.py       Step 1.2  splits by query, cleaned product text, integrity checks
  sanity.py     Step 1.3  random floor and leakage check
  metrics.py    nDCG (graded ESCI gains), Recall@k, both protocols
  stats.py      bootstrap CIs, paired tests, seed intervals
tests/          21 tests, including nDCG against scikit-learn
results/        small Markdown tables only (data, runs, models and predictions are never committed)
```
