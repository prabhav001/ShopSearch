# Setup and how to run every step

Numbered steps for the Windows laptop (CPU, PowerShell). The GPU PC uses the same steps; it only
matters from Step 2b on. Every command was run on 2026-12-08 with the versions in
`requirements.lock` (Python 3.12, polars 2.2.0, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1).

## A. Environment (once per machine)

1. Install uv if `uv --version` fails:
   `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
2. Clone and enter the repo:
   `git clone https://github.com/prabhav001/ShopSearch.git` then `cd ShopSearch`
3. Create the environment: `uv venv --python 3.12`
4. Activate it: `.venv\Scripts\activate`
5. Install the pinned dependencies, then the package itself:
   `uv pip install -r requirements.lock`
   `uv pip install --torch-backend=auto torch` (the CUDA build on a GPU PC; the lock pins the
   PyPI wheel, which is CPU-only on Windows)
   `uv pip install -e . --no-deps`
6. Run the tests: `python -m pytest` (21 tests, about 2 s). They include a check of our nDCG
   against scikit-learn's independent implementation on 600 random rankings.

## B. Data (Step 1)

7. Download the dataset (1.16 GB, checksums verified): `python -m shopsearch.download`
   To keep data off the repo drive, first run `$env:SHOPSEARCH_DATA = "D:\esci"` (same variable on
   the GPU PC, so both machines read the same layout).
8. Build splits and corpus: `python -m shopsearch.data --locale us` (about 10 s; peak memory 3.9 GB).
   It stops with an error if any count differs from the esci-data README, a query appears in two
   splits, or a judged product is missing. The printed table must match
   `results/step1_data_us.md`.
9. Run the sanity baselines: `python -m shopsearch.sanity --locale us` (about 7 s). Seeds are
   fixed, so `results/step1_sanity_us.md` must come out identical (`git diff` shows nothing).
10. Commit only what changed under `results/`, `src/`, `tests/`, `docs/`. `.gitignore` already
    excludes `data/`, `runs/`, `models/`, `predictions/`, indexes and every model or array format.

## C. Rules every later step follows

11. Tune on `val` only. `load_split("test")` raises unless called with `allow_test=True`, which
    only final-evaluation code passes.
12. Every metric is reported as mean [95% CI] with a bootstrap over queries
    (`shopsearch.stats.bootstrap_ci`). Every comparison is paired on the same queries
    (`paired_bootstrap` + `randomization_test`). Anything trained runs 3 seeds
    (`seeds_by_queries`).
13. Before using a new library, add it to `pyproject.toml`, install it, check the API against
    the installed version, then refresh the lock:
    `uv pip compile pyproject.toml --extra dev --universal --python-version 3.12 -o requirements.lock`

## D. Steps 2-7 (GPU PC; run in this order)

GPU jobs go through `scripts/gpu_queue.sh`, one at a time (on a GPU shared with other work,
two jobs at once page GPU memory and stall; see docs/PROGRESS.md, D14). CPU steps can run
alongside. All commands from the repo root with the venv active and `$env:PYTHONUTF8 = "1"`.

| # | Step | Command | Where | Time on the GPU PC |
|---|---|---|---|---|
| 14 | BM25 index + train/val runs | `python -m shopsearch.retrieval.bm25` | CPU | 4 min |
| 15 | Off-the-shelf bi-encoder | `python -m shopsearch.retrieval.dense --model BAAI/bge-small-en-v1.5 --name dense_bge` | GPU | 4 min |
| 16 | Hybrid | `python -m shopsearch.retrieval.fusion --runs bm25 dense_bge --name hybrid_bge` | CPU | 1 min |
| 17 | Fine-tune + encode (chosen recipe; other variants: `screen_none`, `screen_bm25_i`, `screen_bm25_unjudged`) | `bash scripts/gpu_queue.sh screen_judged_i`, then `python -m shopsearch.retrieval.dense --model models/biencoder_judged_i_s0 --name dense_ft_judged_i_s0 --splits train` | GPU | 25 min |
| 18 | FAISS comparison, saves the HNSW index | `python -m shopsearch.retrieval.index --name dense_ft_judged_i_s0` | CPU | 10 min |
| 19 | Per-field BM25 matrices | `python -m shopsearch.ranking.lexical` | CPU | 3 min |
| 20 | Ranking features (train, val) | `python -m shopsearch.ranking.features --dense dense_ft_judged_i_s0` | CPU | 5 min |
| 21 | Cross-fitted train features | `bash scripts/gpu_queue.sh crossfit`, then `python -m shopsearch.ranking.features --dense dense_ft_judged_i_s0 --crossfit` | GPU, CPU | 40 min |
| 22 | LambdaMART, 3 seeds | `python -m shopsearch.ranking.lambdamart --rows judged --train-features train_cf --name lgbm_judged_cf` | CPU | 1 min |
| 23 | Teacher: train, score | `bash scripts/gpu_queue.sh teacher_train teacher_score` | GPU | 40 min |
| 24 | Student, 3 seeds: train, score | `bash scripts/gpu_queue.sh student_train student_score` | GPU | 75 min |
| 25 | Stack, one call per seed s | `python -m shopsearch.ranking.lambdamart --rows judged --train-features train_cf --seeds s --extra student_kd --name lgbm_stack_cf` | CPU | 1 min |
| 26 | Validation tables | `python -m shopsearch.report step2`, `python -m shopsearch.report step3` | CPU | 2 min |
| 27 | Latency per ranker | `python -m shopsearch.serve.bench` (env `SHOPSEARCH_DENSE=dense_ft_judged_i_s0`) | CPU | 5 min |
| 28 | Service + load test | `uvicorn shopsearch.serve.app:app --port 8000`, then `python -m shopsearch.serve.loadtest` | CPU | 5 min |
| 29 | Final: test runs and features | `python -m shopsearch.evaluate_final prepare` | CPU | 6 min |
| 30 | Final: cross-encoder test scores | `bash scripts/gpu_queue.sh teacher_score_test student_score_test` | GPU | 20 min |
| 31 | Final: LambdaMART/stack scores, tables | `python -m shopsearch.evaluate_final rank`, then `... report --latency results/step4_latency_us.json` | CPU | 3 min |
| 32 | A/B simulation on test | `python -m shopsearch.experiment.abtest --split test ...` (exact call in README) | CPU | 1 min |
| 33 | Assistant: requests, run, metrics | `bash scripts/gpu_queue.sh assistant_build assistant_run` | GPU | 30 min |

Service settings are environment variables (`shopsearch.serve.pipeline.Config`):
`SHOPSEARCH_RANKER` (lgbm | student | stack | retrieval), `SHOPSEARCH_DEVICE` (cpu | cuda),
`SHOPSEARCH_DENSE`, `SHOPSEARCH_STUDENT_LEN`, `SHOPSEARCH_STUDENT_INT8`, `SHOPSEARCH_THREADS`.
The assistant's LLM is chosen by environment variables, which can also live in a git-ignored
`.env` file in the repo root (server addresses and API keys never go into the repository):

| `SHOPSEARCH_LLM` | Other settings | Use |
|---|---|---|
| `ollama` (default) | `SHOPSEARCH_OLLAMA_URL` (e.g. `http://<gpu-pc>:11434`), `SHOPSEARCH_OLLAMA_MODEL`, `SHOPSEARCH_OLLAMA_CTX` (4096) | any model on an Ollama server |
| `openai` | `SHOPSEARCH_LLM_BASE_URL`, `SHOPSEARCH_LLM_API_KEY`, `SHOPSEARCH_LLM_MODEL` | any OpenAI-style API (OpenAI, OpenRouter, Groq, Together, vLLM, LM Studio) |
| `claude` | `ant auth login` or `ANTHROPIC_API_KEY`; `uv pip install anthropic` | Claude through the Anthropic SDK |
| `local` | `SHOPSEARCH_LOCAL_LLM` (Hugging Face id) | a model run in-process with transformers |
| `mock` | - | tests |
