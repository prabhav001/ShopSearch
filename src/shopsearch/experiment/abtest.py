"""Step 5: a simulated A/B test and team-draft interleaving between two rankers.

    python -m shopsearch.experiment.abtest --control models/lgbm_judged/val_scores_seed0.parquet \
        --treatment runs/us/student_s0_val.parquet --treatment-col student_kd --split val

Click model (position-based model, PBM). A user examines position k (1..10) with probability
theta_k = 1 / k and clicks an examined product with probability alpha(label):
E 0.60, S 0.30, C 0.10, I 0.02, unjudged 0.05. These are assumptions, not estimates: ESCI has no
click logs. Unjudged products get a low click rate because most top-ranked unjudged products in
ESCI's sampling are not exact matches; the value is stated so it can be varied.

A/B: each simulated user is assigned to one arm, issues a query drawn uniformly from the split,
sees that arm's top 10 and clicks per the PBM. Metrics per user: clicks in the top 3, and
"session with at least one click" (binary).

Power: users per arm for a two-sided test at alpha = 0.05 and power 0.8,
n = 2 (z_{0.975} + z_{0.8})^2 sigma^2 / delta^2, with delta and sigma from exact per-query
expectations; checked by simulating many A/B tests at that n. MDE at a stated traffic level.

Interleaving (team draft, Radlinski et al. 2008): each user sees one list merged from both
rankers; each click is credited to the ranker that contributed the product. Per-user outcome
d = clicks credited to treatment - clicks credited to control; test mean(d) = 0. Users needed:
n = ((z_{0.975} + z_{0.8}) sigma_d / mu_d)^2, also checked by simulation.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy import stats as sps

from shopsearch.data import load_split, to_markdown

THETA = 1.0 / np.arange(1, 11)
ALPHA_CLICK = {"E": 0.60, "S": 0.30, "C": 0.10, "I": 0.02, None: 0.05}
Z = sps.norm.ppf(0.975) + sps.norm.ppf(0.80)
TOP = 10


@dataclass
class Lists:
    """Per query: product ids and click probabilities of the top 10 (padded with prob 0)."""

    qids: np.ndarray
    pids: list[list[str]]
    attract: dict[str, float]  # (qid, pid) key -> alpha, built lazily


def top10(scores: pl.DataFrame, col: str = "score") -> dict[int, list[str]]:
    s = scores.filter(pl.col("is_candidate")) if "is_candidate" in scores.columns else scores
    s = (
        s.sort(["query_id", col, "product_id"], descending=[False, True, False])
        .group_by("query_id", maintain_order=True)
        .head(TOP)
        .group_by("query_id", maintain_order=True)
        .agg(pl.col("product_id"))
    )
    return dict(zip(s["query_id"].to_list(), s["product_id"].to_list(), strict=True))


def alpha_lookup(qrels: pl.DataFrame) -> dict[tuple[int, str], float]:
    return {
        (q, p): ALPHA_CLICK[lab]
        for q, p, lab in qrels.select("query_id", "product_id", "esci_label").iter_rows()
    }


def alpha_matrix(lists: dict[int, list[str]], qids: list[int], alpha: dict) -> np.ndarray:
    m = np.zeros((len(qids), TOP))
    for i, q in enumerate(qids):
        for k, p in enumerate(lists.get(q, [])[:TOP]):
            m[i, k] = alpha.get((q, p), ALPHA_CLICK[None])
    return m


def ab_moments(a: np.ndarray) -> dict[str, tuple[float, float]]:
    """Mean and variance per user (query drawn uniformly) of both metrics, exactly under the PBM.

    a: (n_queries, 10) click probabilities given examination.
    """
    p = a * THETA  # click probability at each position, clicks independent given the query
    top3_mean_q = p[:, :3].sum(1)
    top3_var_q = (p[:, :3] * (1 - p[:, :3])).sum(1)
    any_q = 1 - np.prod(1 - p, axis=1)
    # Law of total variance over the query draw.
    top3 = (top3_mean_q.mean(), top3_var_q.mean() + top3_mean_q.var())
    anyc = (any_q.mean(), any_q.mean() * (1 - any_q.mean()))
    return {"clicks@3": top3, "any click": anyc}


def ab_sample_size(m_c: tuple[float, float], m_t: tuple[float, float]) -> float:
    delta = m_t[0] - m_c[0]
    var = m_c[1] + m_t[1]
    return float("inf") if delta == 0 else Z**2 * var / delta**2


def simulate_ab(a_c: np.ndarray, a_t: np.ndarray, n: int, n_tests: int, rng) -> dict[str, float]:
    """Share of simulated A/B tests (n users per arm) that reject H0 at 5% (two-sided z-test)."""
    rej = {"clicks@3": 0, "any click": 0}
    for _ in range(n_tests):
        res = {}
        for arm, a in (("c", a_c), ("t", a_t)):
            q = rng.integers(0, a.shape[0], n)
            clicks = rng.random((n, TOP)) < (a[q] * THETA)
            res[arm] = (clicks[:, :3].sum(1), clicks.any(1).astype(float))
        for j, m in enumerate(("clicks@3", "any click")):
            x, y = res["c"][j], res["t"][j]
            z = (y.mean() - x.mean()) / np.sqrt(x.var(ddof=1) / n + y.var(ddof=1) / n)
            rej[m] += abs(z) > sps.norm.ppf(0.975)
    return {m: v / n_tests for m, v in rej.items()}


def team_draft(la: list[str], lb: list[str], rng) -> tuple[list[str], list[int]]:
    """Team-draft interleaving of two lists; returns merged top 10 and team (0 = A, 1 = B)."""
    out, team, seen = [], [], set()
    ia = ib = 0
    na = nb = 0
    while len(out) < TOP and (ia < len(la) or ib < len(lb)):
        pick_a = na < nb or (na == nb and rng.random() < 0.5)
        if pick_a and ia >= len(la):
            pick_a = False
        if not pick_a and ib >= len(lb):
            pick_a = True
        src, idx = (la, ia) if pick_a else (lb, ib)
        while idx < len(src) and src[idx] in seen:
            idx += 1
        if pick_a:
            ia = idx + 1
        else:
            ib = idx + 1
        if idx < len(src):
            out.append(src[idx])
            seen.add(src[idx])
            team.append(0 if pick_a else 1)
            if pick_a:
                na += 1
            else:
                nb += 1
    return out, team


def interleave_moments(
    lc: dict[int, list[str]],
    lt: dict[int, list[str]],
    qids: list[int],
    alpha: dict,
    rng,
    draws: int = 20,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Mean and variance per user of d = credited(treatment) - credited(control).

    Team-draft is random, so `draws` interleavings per query are averaged. Returns also the
    per-(query, draw) click-probability and team matrices used by the simulation.
    """
    probs = np.zeros((len(qids), draws, TOP))
    sign = np.zeros((len(qids), draws, TOP))
    for i, q in enumerate(qids):
        for r in range(draws):
            merged, team = team_draft(lc.get(q, []), lt.get(q, []), rng)
            for k, (p, t) in enumerate(zip(merged, team, strict=True)):
                probs[i, r, k] = alpha.get((q, p), ALPHA_CLICK[None]) * THETA[k]
                sign[i, r, k] = 1.0 if t == 1 else -1.0
    mean_ir = (probs * sign).sum(-1)
    var_ir = (probs * (1 - probs)).sum(-1)  # sign^2 = 1
    mu = mean_ir.mean()
    var = var_ir.mean() + mean_ir.var()
    return float(mu), float(var), probs, sign


def interleaving_outcomes(
    probs: np.ndarray, sign: np.ndarray, n: int, rng
) -> dict[str, np.ndarray]:
    """Per-user outcomes for n simulated users: credited-click difference and preference
    (+1 treatment wins, -1 control wins, 0 tie)."""
    nq, nd, _ = probs.shape
    qi = rng.integers(0, nq, n)
    di = rng.integers(0, nd, n)
    clicks = rng.random((n, TOP)) < probs[qi, di]
    d = (clicks * sign[qi, di]).sum(1)
    return {"credited clicks": d, "preference": np.sign(d)}


def simulate_interleaving(
    probs: np.ndarray, sign: np.ndarray, n: int, n_tests: int, rng, outcome: str
) -> float:
    rej = 0
    for _ in range(n_tests):
        d = interleaving_outcomes(probs, sign, n, rng)[outcome]
        sd = d.std(ddof=1)
        z = d.mean() / (sd / np.sqrt(n)) if sd > 0 else 0.0
        rej += abs(z) > sps.norm.ppf(0.975)
    return rej / n_tests


def run(
    control: pl.DataFrame,
    treatment: pl.DataFrame,
    qrels: pl.DataFrame,
    traffic_per_arm: int = 50_000,
    n_tests: int = 400,
    seed: int = 0,
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    qids = sorted(qrels["query_id"].unique().to_list())
    alpha = alpha_lookup(qrels)
    lc, lt = top10(control), top10(treatment)
    a_c, a_t = alpha_matrix(lc, qids, alpha), alpha_matrix(lt, qids, alpha)
    mc, mt = ab_moments(a_c), ab_moments(a_t)
    rows = []
    for m in ("clicks@3", "any click"):
        n = ab_sample_size(mc[m], mt[m])
        mde = Z * np.sqrt((mc[m][1] + mt[m][1]) / traffic_per_arm)
        power = (
            simulate_ab(a_c, a_t, int(np.ceil(n)), n_tests, rng)[m]
            if np.isfinite(n) and n < 2e6
            else float("nan")
        )
        rows.append(
            {
                "metric": m,
                "control mean": f"{mc[m][0]:.4f}",
                "treatment mean": f"{mt[m][0]:.4f}",
                "relative lift %": round(100 * (mt[m][0] - mc[m][0]) / mc[m][0], 2),
                "users per arm (80% power)": int(np.ceil(n)) if np.isfinite(n) else None,
                "total users": int(2 * np.ceil(n)) if np.isfinite(n) else None,
                "simulated power at that n": round(power, 3),
                f"MDE at {traffic_per_arm:,}/arm (abs)": f"{float(mde):.4f}",
                "MDE (relative %)": round(100 * float(mde) / mc[m][0], 2),
            }
        )
    ab = pl.DataFrame(rows)
    mu, var, probs, sign = interleave_moments(lc, lt, qids, alpha, rng)
    big = interleaving_outcomes(probs, sign, 400_000, rng)  # moments of the preference outcome
    il_rows = [
        {
            "design": "A/B, clicks@3 (users in both arms)",
            "users needed": rows[0]["total users"],
            "simulated power": rows[0]["simulated power at that n"],
        },
        {
            "design": "A/B, any click (users in both arms)",
            "users needed": rows[1]["total users"],
            "simulated power": rows[1]["simulated power at that n"],
        },
    ]
    n_ils = {}
    for outcome, (m_, v_) in {
        "credited clicks": (mu, var),
        "preference": (float(big["preference"].mean()), float(big["preference"].var())),
    }.items():
        n_il = Z**2 * v_ / m_**2 if m_ != 0 else float("inf")
        n_ils[outcome] = n_il
        power_il = (
            simulate_interleaving(probs, sign, int(np.ceil(n_il)), n_tests, rng, outcome)
            if n_il < 2e6
            else float("nan")
        )
        il_rows.append(
            {
                "design": f"team-draft interleaving, {outcome}",
                "users needed": int(np.ceil(n_il)),
                "simulated power": round(power_il, 3),
            }
        )
    il = pl.DataFrame(il_rows)
    best_ab = min(r["total users"] for r in rows if r["total users"])
    best_il = min(n_ils.values())
    info = {
        "interleaving_mean_d": mu,
        "treatment_win_minus_loss": float(big["preference"].mean()),
        "tie_share": float((big["preference"] == 0).mean()),
        "reduction_vs_best_ab": best_ab / np.ceil(best_il),
        "n_queries": len(qids),
    }
    return ab, il, info


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Simulated A/B test and interleaving (Step 5)")
    p.add_argument("--control", required=True)
    p.add_argument("--control-col", default="score")
    p.add_argument("--treatment", required=True)
    p.add_argument("--treatment-col", default="score")
    p.add_argument("--split", default="val")
    p.add_argument(
        "--features", default=None, help="features parquet for is_candidate (if scores lack it)"
    )
    p.add_argument("--traffic", type=int, default=50_000)
    p.add_argument("--tests", type=int, default=400)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    _, qrels = load_split(args.split, allow_test=args.split == "test")

    def load(path, col):
        df = pl.read_parquet(path)
        if "is_candidate" not in df.columns:
            f = pl.read_parquet(args.features, columns=["query_id", "product_id", "is_candidate"])
            df = df.join(f, on=["query_id", "product_id"])
        return df.rename({col: "score"}) if col != "score" else df

    ab, il, info = run(
        load(args.control, args.control_col),
        load(args.treatment, args.treatment_col),
        qrels,
        args.traffic,
        args.tests,
    )
    md = "\n".join(
        [
            to_markdown(ab),
            "",
            to_markdown(il),
            "",
            f"Interleaving needs {info['reduction_vs_best_ab']:.1f}x fewer users than the better A/B metric. "
            f"Treatment wins minus losses per interleaved user: {info['treatment_win_minus_loss']:.4f}; ties: {info['tie_share']:.1%}. "
            f"Queries: {info['n_queries']:,}.",
        ]
    )
    print(md)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(md + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
