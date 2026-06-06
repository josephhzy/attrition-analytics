"""Closed-loop simulation script (stochastic).

IMPORTANT: OUTCOME_PROBS is a hand-parameterized multinomial derived
from hypothesized intervention retention rates. Running N seeds
measures the sampling variance of these hypothesized rates, NOT the
empirical effectiveness of interventions. A production loop would
replace OUTCOME_PROBS with rates estimated from actual
post-intervention outcomes.

Reproduces — and quantifies the noise around — the walkthrough in
``evaluation/LOOP_SIMULATION.md``.

A fixed-totals variant (hard-coding 30 retained / 12 resigned / 8 open
and asserting the ledger matches) would be a reproducibility test, not
a simulation: it would confirm the plumbing works but would say nothing
about how sensitive the intervention-level retention rates are to
sampling noise.

This script draws fresh outcomes per simulation from the documented
per-intervention retention probabilities, aggregates across ``N``
simulations, and reports mean ± std for the totals. It also computes a
per-simulation net value using the same assumption table as
``evaluation/NET_VALUE_ASSUMPTIONS.md`` so the dollar figure carries the
simulation variance as well.

Run with:

    py scripts/loop_simulation.py                 # default: seed=42, n=100
    py scripts/loop_simulation.py --seed 0 --n-simulations 500

Writes per-simulation results to
``artifacts/loop_simulation_summary.csv``. Still writes a representative
``artifacts/ledger_demo.csv`` from the first simulation (seed + 0) so the
ledger-walkthrough artefact continues to exist.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from hds.serving.intervention_log import InterventionLog  # noqa: E402

ARTIFACTS_DIR = REPO_ROOT / "artifacts"
SCORED_PATH = ARTIFACTS_DIR / "test_scored.parquet"
LEDGER_PATH = ARTIFACTS_DIR / "ledger_demo.csv"
SUMMARY_PATH = ARTIFACTS_DIR / "loop_simulation_summary.csv"

# Reference date for the simulated quarter.
SIM_START = pd.Timestamp("2024-06-01")
SIM_QUARTER_END = SIM_START + pd.DateOffset(months=3)

# The intervention distribution documented in LOOP_SIMULATION.md Step 2.
# Sum = 50 flags.
INTERVENTION_PLAN: tuple[tuple[str, int], ...] = (
    ("compensation review", 12),
    ("wellbeing check-in", 14),
    ("career-development conversation", 9),
    ("career conversation (internal-job-seeking)", 7),
    ("stay-interview (default)", 5),
    ("team-health conversation", 3),
)

# Per-intervention outcome probabilities. Derived from the Step 3
# outcome plan in LOOP_SIMULATION.md:
#   compensation review: 8 retained, 2 resigned, 2 open out of 12
#   wellbeing check-in:  9/3/2 out of 14, etc.
# Expressed as (p_retained, p_resigned, p_open) so rows sum to 1.
OUTCOME_PROBS: dict[str, tuple[float, float, float]] = {
    "compensation review": (8 / 12, 2 / 12, 2 / 12),
    "wellbeing check-in": (9 / 14, 3 / 14, 2 / 14),
    "career-development conversation": (6 / 9, 2 / 9, 1 / 9),
    "career conversation (internal-job-seeking)": (3 / 7, 3 / 7, 1 / 7),
    "stay-interview (default)": (2 / 5, 2 / 5, 1 / 5),
    "team-health conversation": (2 / 3, 0 / 3, 1 / 3),
}

# Net-value accounting (mirrors evaluation/NET_VALUE_ASSUMPTIONS.md).
COST_PER_REVIEW = 150.0
COST_PER_REGRETTABLE_ATTRITION = 30_000.0
INTERVENTION_SUCCESS_RATE = 0.25  # fraction of retentions attributable to HR action


def select_top_50_flags(scored_path: Path) -> pd.DataFrame:
    """Pick the 50 highest-scoring FLAG==1 rows."""
    if not scored_path.exists():
        raise FileNotFoundError(
            f"Expected {scored_path}. Run `hds demo` or `hds train` first to "
            f"produce the scored test frame."
        )
    df = pd.read_parquet(scored_path)
    flagged = df[df["FLAG"] == 1].copy()
    if len(flagged) < 50:
        raise ValueError(
            f"Only {len(flagged)} flagged employees found — need at least 50. "
            f"Expand the test window or lower the percentile in config."
        )
    flagged = flagged.sort_values("SCORE", ascending=False).head(50).copy()
    flagged["AS_OF_DATE"] = SIM_START
    return flagged


def build_intervention_assignment() -> list[str]:
    """Return the 50-row intervention allocation from INTERVENTION_PLAN."""
    plan: list[str] = []
    for intervention, count in INTERVENTION_PLAN:
        plan.extend([intervention] * count)
    assert len(plan) == 50
    return plan


def draw_outcomes(assignments: list[str], rng: np.random.Generator) -> list[str]:
    """Draw one (closed_retained / closed_resigned / open) status per row.

    Each row's outcome is an independent multinomial draw from the
    per-intervention probability mass function in OUTCOME_PROBS. Across
    many simulations this reproduces the documented totals in
    expectation, with real sampling variance.
    """
    statuses: list[str] = []
    labels = ("closed_retained", "closed_resigned", "open")
    for intervention in assignments:
        probs = OUTCOME_PROBS[intervention]
        draw = rng.choice(labels, p=probs)
        statuses.append(draw)
    return statuses


def simulate_once(
    flagged: pd.DataFrame,
    assignments: list[str],
    rng: np.random.Generator,
    *,
    write_ledger: bool = False,
) -> dict[str, float]:
    """Run a single quarterly cycle and return summary stats.

    Writes the on-disk ledger only when ``write_ledger`` is True — we use
    that on the first simulation so the ledger-walkthrough artefact in
    ``artifacts/ledger_demo.csv`` continues to exist.
    """
    statuses = draw_outcomes(assignments, rng)

    retained = sum(s == "closed_retained" for s in statuses)
    resigned = sum(s == "closed_resigned" for s in statuses)
    still_open = sum(s == "open" for s in statuses)
    assert retained + resigned + still_open == len(statuses)

    # Per-intervention retention rate across closed cases only.
    per_intervention: dict[str, float] = {}
    for interv in set(assignments):
        rows = [s for s, a in zip(statuses, assignments) if a == interv]
        closed = [s for s in rows if s != "open"]
        if closed:
            per_intervention[interv] = sum(s == "closed_retained" for s in closed) / len(closed)

    # Net value — same cost parameters as NET_VALUE_ASSUMPTIONS.md ($150/review,
    # $30K attrition cost, 25% intervention-success rate), but a different base.
    # The capacity curve computes:  tp * success_rate * cost  where tp = all
    # model true-positives flagged at a given capacity (105 at 10%).
    # Here the base is `retained` = employees the stochastic draw showed as
    # closed_retained in this 50-flag batch (~30 on average).  The success rate
    # then asks: of those observed-retained employees, how many are retained
    # *because* HR intervened?  The two formulas are not directly comparable:
    # the capacity curve applies the success rate prospectively to all flagged
    # TPs; the simulation applies it retrospectively to the subset already
    # observed as retained.  The lower dollar figure (~$217K vs $669K) reflects
    # the smaller batch size and this conditional base, not a different model.
    closed_cases = retained + resigned
    review_cost = 50 * COST_PER_REVIEW
    # Attribute success only to observed retentions, weighted by the
    # intervention-success-rate assumption.
    attrition_cost_avoided = retained * INTERVENTION_SUCCESS_RATE * COST_PER_REGRETTABLE_ATTRITION
    net_value = attrition_cost_avoided - review_cost

    out: dict[str, float] = {
        "retained": float(retained),
        "resigned": float(resigned),
        "open": float(still_open),
        "closed_cases": float(closed_cases),
        "review_cost": review_cost,
        "attrition_cost_avoided": attrition_cost_avoided,
        "net_value": net_value,
    }
    # Capture a few per-intervention retention rates as simulation
    # features so the caller can summarise their variance.
    for interv, rate in per_intervention.items():
        out[f"retention_rate__{interv}"] = rate

    if write_ledger:
        _persist_ledger(flagged, assignments, statuses, rng)

    return out


def _persist_ledger(
    flagged: pd.DataFrame,
    assignments: list[str],
    statuses: list[str],
    rng: np.random.Generator,
) -> None:
    """Write one simulation to ``artifacts/ledger_demo.csv``.

    Keeps the ledger-walkthrough artefact reproducible: Step 1 records
    flags, Step 2 assigns interventions, Step 3 closes outcomes.
    """
    if LEDGER_PATH.exists():
        LEDGER_PATH.unlink()
    flagged = flagged.copy()
    flagged["SUGGESTED_INTERVENTION"] = "stay-interview (pre-assignment)"
    ledger = InterventionLog(path=LEDGER_PATH)
    ledger.record_flags(flagged, owner="hrbp_team", today=SIM_START.date())
    for log_id, intervention in enumerate(assignments, start=1):
        ledger.update_intervention(
            log_id=log_id,
            assigned_intervention=intervention,
            owner="hrbp_team",
            notes="Simulated Q1 assignment",
        )
    outcome_dates = pd.to_datetime(
        SIM_START + pd.to_timedelta(rng.integers(14, 90, size=len(assignments)), unit="D")
    )
    for log_id, status, outcome_date in zip(
        range(1, len(assignments) + 1), statuses, outcome_dates
    ):
        if status == "open":
            continue
        retained = status == "closed_retained"
        ledger.close_outcome(
            log_id=log_id,
            retained=retained,
            outcome_date=outcome_date.date(),
            notes="Simulated outcome",
        )


def run_simulations(seed: int, n_simulations: int) -> pd.DataFrame:
    """Run ``n_simulations`` independent quarterly cycles.

    Each simulation uses ``rng = default_rng(seed + i)`` so the full
    sweep is reproducible from one top-level seed.
    """
    flagged = select_top_50_flags(SCORED_PATH)
    assignments = build_intervention_assignment()

    records: list[dict[str, float]] = []
    for i in range(n_simulations):
        rng = np.random.default_rng(seed + i)
        record = simulate_once(
            flagged,
            assignments,
            rng,
            write_ledger=(i == 0),
        )
        record["seed"] = seed + i
        records.append(record)
    return pd.DataFrame(records)


def print_summary(summary_df: pd.DataFrame, seed: int, n_simulations: int) -> None:
    """Pretty-print the aggregated summary."""
    core_cols = ("retained", "resigned", "open", "net_value")
    mean = summary_df[list(core_cols)].mean()
    std = summary_df[list(core_cols)].std(ddof=1)

    print()
    print(f"=== Stochastic loop simulation: {n_simulations} seeds (base seed = {seed}) ===")
    print(f"retained   : {mean['retained']:.1f} ± {std['retained']:.1f}")
    print(f"resigned   : {mean['resigned']:.1f} ± {std['resigned']:.1f}")
    print(f"still open : {mean['open']:.1f} ± {std['open']:.1f}")
    print(f"net value  : ${mean['net_value']:,.0f} ± ${std['net_value']:,.0f}")
    print()
    print(
        f"Across {n_simulations} seeds: "
        f"retained={mean['retained']:.1f}±{std['retained']:.1f}, "
        f"resigned={mean['resigned']:.1f}±{std['resigned']:.1f}, "
        f"net_value=${mean['net_value']:,.0f} ± ${std['net_value']:,.0f}"
    )

    # Per-intervention retention rates (if any simulation populated them).
    retention_cols = [c for c in summary_df.columns if c.startswith("retention_rate__")]
    if retention_cols:
        print()
        print("Per-intervention retention rate (mean ± std across seeds):")
        for c in sorted(retention_cols):
            series = summary_df[c].dropna()
            if series.empty:
                continue
            label = c.replace("retention_rate__", "")
            print(
                f"  {label:<46} {series.mean() * 100:5.1f}% ± "
                f"{series.std(ddof=1) * 100:4.1f}%  "
                f"(n={len(series)})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Stochastic closed-loop simulation. Aggregates retained / "
            "resigned / open / net-value totals across N seeded runs."
        )
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base RNG seed. Simulation i uses seed + i (default: 42).",
    )
    parser.add_argument(
        "--n-simulations",
        type=int,
        default=100,
        help="Number of independent simulations to run (default: 100).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=SUMMARY_PATH,
        help=(
            "Where to write the per-simulation summary CSV "
            f"(default: {SUMMARY_PATH.relative_to(REPO_ROOT)})."
        ),
    )
    args = parser.parse_args()

    summary_df = run_simulations(args.seed, args.n_simulations)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(args.output, index=False)

    print_summary(summary_df, args.seed, args.n_simulations)
    print()
    print(f"Per-simulation results: {args.output}")
    print(f"Representative ledger  : {LEDGER_PATH}")


if __name__ == "__main__":
    main()
