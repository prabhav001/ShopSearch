# Setup and Step 1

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
