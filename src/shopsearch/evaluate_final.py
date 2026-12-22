"""Step 7: score every stage once on the ESCI test queries and write the final tables.

    python -m shopsearch.evaluate_final prepare      # CPU: test runs, candidates, features
    bash scripts/gpu_queue.sh teacher_score_test student_score_test   # GPU: cross-encoder scores
    python -m shopsearch.evaluate_final rank         # CPU: LambdaMART and stack scores
    python -m shopsearch.evaluate_final report       # tables -> results/step7_final_us.md

This is the only code that passes ``allow_test=True``. Models, features and settings were all
fixed on val before it ran; nothing here is tuned.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import polars as pl

from shopsearch.data import load_split, to_markdown
from shopsearch.metrics import ndcg_per_query
from shopsearch.paths import results_dir
from shopsearch.ranking.evaluate import per_query
from shopsearch.ranking.features import features_path
from shopsearch.retrieval.common import load_run, models_dir, runs_dir
from shopsearch.retrieval.evaluate import per_query_scores
from shopsearch.stats import bootstrap_ci, paired_bootstrap, randomization_test

DENSE = "dense_ft_judged_i_s0"
SEEDS = (0, 1, 2)
LGBM = "lgbm_judged_cf"  # chosen on val (see docs/PROGRESS.md); stack = LGBM + student score
STACK = "lgbm_stack_cf"
CASCADE_K = 20


def prepare(locale: str = "us") -> None:
    from shopsearch.ranking.features import FeatureBuilder, build_split
    from shopsearch.retrieval import bm25, dense, fusion

    bm25.main(["--splits", "test", "--allow-test", "--reuse-index"])
    dense.main(
        [
            "--model",
            "BAAI/bge-small-en-v1.5",
            "--name",
            "dense_bge",
            "--splits",
            "test",
            "--device",
            "cpu",
            "--allow-test",
        ]
    )
    dense.main(
        [
            "--model",
            "models/biencoder_judged_i_s0",
            "--name",
            DENSE,
            "--splits",
            "test",
            "--device",
            "cpu",
            "--allow-test",
        ]
    )
    fusion.main(["--runs", "bm25", "dense_bge", "--name", "hybrid_bge", "--splits", "test"])
    fusion.main(["--runs", "bm25", DENSE, "--name", "hybrid_ft_judged_i_s0", "--splits", "test"])
    builder = FeatureBuilder.load(DENSE, locale)
    feats = build_split(builder, DENSE, "test", locale, allow_test=True, device="cpu")
    feats.write_parquet(features_path("test", locale))
    print("prepared test runs and features", feats.shape)


def rank(locale: str = "us") -> None:
    """LambdaMART and stack scores for the test pairs (CPU; the stack needs student test scores)."""
    import lightgbm as lgb

    from shopsearch.ranking.lambdamart import FEATURES

    feats = pl.read_parquet(features_path("test", locale))
    x = feats.select(FEATURES).to_numpy()
    for s in SEEDS:
        booster = lgb.Booster(model_file=str(models_dir() / LGBM / f"seed{s}.txt"))
        feats.select("query_id", "product_id").with_columns(
            pl.Series("score", booster.predict(x))
        ).write_parquet(runs_dir(locale) / f"lgbm_s{s}_test.parquet")
        stud = runs_dir(locale) / f"student_s{s}_test.parquet"
        if stud.exists() and (models_dir() / STACK / f"seed{s}.txt").exists():
            st = feats.select("query_id", "product_id", *FEATURES).join(
                pl.read_parquet(stud).select("query_id", "product_id", "student_kd"),
                on=["query_id", "product_id"],
                how="left",
            )
            booster = lgb.Booster(model_file=str(models_dir() / STACK / f"seed{s}.txt"))
            st.select("query_id", "product_id").with_columns(
                pl.Series("score", booster.predict(st.select(*FEATURES, "student_kd").to_numpy()))
            ).write_parquet(runs_dir(locale) / f"lgbm_stack_s{s}_test.parquet")
    print("ranked test pairs with", LGBM, "and", STACK)


def _scores(frame: pl.DataFrame, base: pl.DataFrame, col: str) -> pl.DataFrame:
    return base.join(
        frame.select("query_id", "product_id", pl.col(col).alias("score")),
        on=["query_id", "product_id"],
        how="left",
    ).with_columns(pl.col("score").fill_null(-1e9))


def ranker_frames(locale: str = "us") -> dict[str, list[pl.DataFrame]]:
    """name -> list (one per seed) of frames query_id, product_id, is_candidate, esci_label, score."""
    base = pl.read_parquet(
        features_path("test", locale),
        columns=["query_id", "product_id", "is_candidate", "esci_label", "rank_rrf"],
    )
    out: dict[str, list[pl.DataFrame]] = {
        "Hybrid, no re-ranking": [
            base.with_columns((-pl.col("rank_rrf")).cast(pl.Float64).alias("score"))
        ],
        "Hybrid + LambdaMART": [
            _scores(pl.read_parquet(runs_dir(locale) / f"lgbm_s{s}_test.parquet"), base, "score")
            for s in SEEDS
        ],
    }
    stud = [runs_dir(locale) / f"student_s{s}_test.parquet" for s in SEEDS]
    if all(p.exists() for p in stud):
        from shopsearch.ranking.cascade import cascade_scores

        casc = []
        for s, p in zip(SEEDS, stud, strict=True):
            lg = base.join(
                pl.read_parquet(runs_dir(locale) / f"lgbm_s{s}_test.parquet").select(
                    "query_id", "product_id", pl.col("score").alias("lg")
                ),
                on=["query_id", "product_id"],
                how="left",
            )
            top = (
                lg.filter(pl.col("is_candidate"))
                .sort(["query_id", "lg"], descending=[False, True])
                .group_by("query_id", maintain_order=True)
                .head(CASCADE_K)
                .select("query_id", "product_id")
            )
            top = top.join(
                pl.read_parquet(p).select(
                    "query_id", "product_id", pl.col("student_kd").alias("st")
                ),
                on=["query_id", "product_id"],
            )
            casc.append(
                cascade_scores(lg, top, CASCADE_K).select(
                    "query_id", "product_id", "is_candidate", "esci_label", "score"
                )
            )
        out["Hybrid + distilled student (all 100)"] = [
            _scores(pl.read_parquet(p), base, "student_kd") for p in stud
        ]
        out["Hybrid + LambdaMART, student on its top 20 (served)"] = casc
    stack = [runs_dir(locale) / f"lgbm_stack_s{s}_test.parquet" for s in SEEDS]
    if all(p.exists() for p in stack):
        out["Hybrid + LambdaMART with student score"] = [
            _scores(pl.read_parquet(p), base, "score") for p in stack
        ]
    t = runs_dir(locale) / "teacher_test.parquet"
    if t.exists():
        from shopsearch.ranking.crossenc import logits_to_scores

        tt = pl.read_parquet(t)
        tt = tt.with_columns(
            pl.Series(
                "score", logits_to_scores(tt.select([f"logit_{c}" for c in "ESCI"]).to_numpy())
            )
        )
        out["Hybrid + cross-encoder teacher (offline only)"] = [_scores(tt, base, "score")]
    return out


def breakdown_groups(queries: pl.DataFrame, feats: pl.DataFrame) -> dict[str, set[int]]:
    qf = feats.group_by("query_id").agg(
        pl.col("q_has_brand").first(), pl.col("q_has_num").first(), pl.col("q_has_negation").first()
    )
    q = queries.join(qf, on="query_id", how="left")
    return {
        "short (1-2 words)": set(q.filter(pl.col("n_tokens") <= 2)["query_id"].to_list()),
        "long (5+ words)": set(q.filter(pl.col("n_tokens") >= 5)["query_id"].to_list()),
        "with a brand": set(q.filter(pl.col("q_has_brand") == 1)["query_id"].to_list()),
        "with a number": set(q.filter(pl.col("q_has_num") == 1)["query_id"].to_list()),
        "with a negation": set(q.filter(pl.col("q_has_negation") == 1)["query_id"].to_list()),
        "all": set(q["query_id"].to_list()),
    }


def report(locale: str = "us", latency_path: str | None = None) -> None:
    queries, qrels = load_split("test", locale, allow_test=True)
    qids = np.sort(qrels["query_id"].unique().to_numpy())
    md = ["# Step 7: final evaluation on the ESCI test queries (US)", "",
          f"{len(qids):,} test queries, corpus 482,105 products. Every number is a mean over queries with a 95% bootstrap CI; "
          "comparisons are paired on the same queries (paired bootstrap CI of the difference, randomization-test p). "
          "Rows with several seeds report the mean over 3 training seeds; CIs are over queries of the seed-averaged scores. "
          "Generated by `python -m shopsearch.evaluate_final report`.", ""]  # fmt: skip

    # Retrieval table
    rows = []
    ret = {}
    for name, run in [("BM25", "bm25"), ("BGE-small, off the shelf", "dense_bge"), ("Hybrid (BM25 + BGE-small)", "hybrid_bge"),
                      ("Fine-tuned bi-encoder", DENSE), ("Hybrid (BM25 + fine-tuned)", "hybrid_ft_judged_i_s0")]:  # fmt: skip
        s = per_query_scores(load_run(run, "test", locale), qrels)
        ret[name] = s
        rows.append(
            {
                "retriever": name,
                **{
                    m: bootstrap_ci(s[m]).fmt()
                    for m in ("R@100 E", "R@500 E", "R@100 E+S", "nDCG@10")
                },
            }
        )
    md += ["## Retrieval (exact search, depth 1000)", "", to_markdown(pl.DataFrame(rows)), ""]
    diffs = []
    for name in list(ret)[1:]:
        a, b = ret["BM25"]["R@100 E"], ret[name]["R@100 E"]
        diffs.append(
            {
                "retriever": name,
                "R@100 E minus BM25": paired_bootstrap(a, b).fmt(),
                "p": f"{randomization_test(a, b):.4f}",
            }
        )
    md += [to_markdown(pl.DataFrame(diffs)), ""]

    # Ranking table (funnel + Task 1)
    frames = ranker_frames(locale)
    latency = json.loads(open(latency_path).read()) if latency_path else {}
    rk_rows, per = [], {}
    for name, fs in frames.items():
        mats = [per_query(f, qrels) for f in fs]
        avg = {m: np.mean([x[m] for x in mats], axis=0) for m in mats[0]}
        per[name] = avg
        row = {"system": name}
        for m in ("nDCG@10 funnel", "nDCG Task 1", "nDCG@10 Task 1"):
            row[m] = bootstrap_ci(avg[m]).fmt()
            if len(mats) > 1:
                row[m] += (
                    f" (seeds {min(np.mean(x[m]) for x in mats):.4f}-{max(np.mean(x[m]) for x in mats):.4f})"
                )
        row["p95 latency ms"] = latency.get(name, "-")
        rk_rows.append(row)
    md += ["## Ranking the 100 hybrid candidates", "",
           "Funnel: nDCG@10 over the re-ranked top 100, unjudged products count as irrelevant (a lower bound). "
           "Task 1: re-rank each query's ~20 judged products (the published protocol; random order scores 0.747).", "",
           to_markdown(pl.DataFrame(rk_rows)), ""]  # fmt: skip
    names = list(per)
    cmp_rows = []
    for a, b in zip(names[:-1], names[1:], strict=True):
        for m in ("nDCG@10 funnel", "nDCG Task 1"):
            cmp_rows.append({"comparison": f"{b} vs {a}", "metric": m, "difference [95% CI]": paired_bootstrap(per[a][m], per[b][m]).fmt(),
                             "p": f"{randomization_test(per[a][m], per[b][m]):.4f}"})  # fmt: skip
    md += ["Each stage against the previous row:", "", to_markdown(pl.DataFrame(cmp_rows)), ""]

    # One funnel table (the guide's headline)
    bm25_run = load_run("bm25", "test", locale)
    bm25_ndcg = ndcg_per_query(bm25_run, qrels, k=10)["ndcg"].to_numpy()
    hyb_r100 = ret["Hybrid (BM25 + fine-tuned)"]["R@100 E"]
    funnel = [
        {
            "system": "BM25, no re-ranking",
            "Recall@100 E": bootstrap_ci(ret["BM25"]["R@100 E"]).fmt(),
            "nDCG@10": bootstrap_ci(bm25_ndcg).fmt(),
            "p95 ms": latency.get("BM25, no re-ranking", "-"),
        }
    ]
    for name in names:
        funnel.append(
            {
                "system": name,
                "Recall@100 E": bootstrap_ci(hyb_r100).fmt(),
                "nDCG@10": bootstrap_ci(per[name]["nDCG@10 funnel"]).fmt(),
                "p95 ms": latency.get(name, "-"),
            }
        )
    md += ["## The whole funnel", "", to_markdown(pl.DataFrame(funnel)), ""]

    # Breakdowns
    feats = pl.read_parquet(
        features_path("test", locale),
        columns=["query_id", "q_has_brand", "q_has_num", "q_has_negation"],
    )
    groups = breakdown_groups(queries, feats)
    qid_list = qids.tolist()
    br_rows = []
    for g, ids in groups.items():
        mask = np.array([q in ids for q in qid_list])
        row = {"query type": g, "queries": int(mask.sum())}
        for name in names:
            row[name] = f"{np.mean(per[name]['nDCG@10 funnel'][mask]):.4f}"
        br_rows.append(row)
    md += ["## nDCG@10 (funnel) by query type", "", to_markdown(pl.DataFrame(br_rows)), ""]

    out = results_dir() / f"step7_final_{locale}.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    # Failure-case candidates for manual analysis (not committed as a table; read and explained by hand)
    final = (
        "Hybrid + LambdaMART, student on its top 20 (served)"
        if "Hybrid + LambdaMART, student on its top 20 (served)" in per
        else names[-1]
    )
    f = pl.DataFrame({"query_id": qid_list, "ndcg": per[final]["nDCG@10 funnel"], "r100": hyb_r100})
    f = f.join(queries.select("query_id", "query", "n_E"), on="query_id").sort("ndcg")
    f.write_parquet(runs_dir(locale) / "failure_candidates_test.parquet")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Final evaluation on test (Step 7)")
    p.add_argument("cmd", choices=["prepare", "rank", "report"])
    p.add_argument("--latency", default=None, help="JSON: system name -> p95 ms")
    args = p.parse_args(argv)
    if args.cmd == "prepare":
        prepare()
    elif args.cmd == "rank":
        rank()
    else:
        report(latency_path=args.latency)
    return 0


if __name__ == "__main__":
    sys.exit(main())
