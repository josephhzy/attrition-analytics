"""Regenerate ``artifacts/fairness.csv`` from ``artifacts/test_scored.parquet``.

Used whenever the fairness audit logic (``src/hds/modeling/fairness.py``)
changes its reported metric set (e.g. adding FPR alongside the existing
precision / recall / flag-rate columns).

Run with:
    py scripts/regenerate_fairness.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from hds.modeling.fairness import fairness_report  # noqa: E402

SCORED_PATH = REPO_ROOT / "artifacts" / "test_scored.parquet"
OUT_PATH = REPO_ROOT / "artifacts" / "fairness.csv"

DEFAULT_SUBGROUPS = ("GRADE_BAND", "TENURE_BAND", "GENDER")
DEFAULT_PERCENTILE = 0.9


def main() -> None:
    if not SCORED_PATH.exists():
        raise FileNotFoundError(f"Missing {SCORED_PATH}. Run `hds demo` or `hds train` first.")
    df = pd.read_parquet(SCORED_PATH)
    report = fairness_report(
        df,
        y_true_col="LABEL",
        score_col="SCORE",
        subgroups=list(DEFAULT_SUBGROUPS),
        percentile=DEFAULT_PERCENTILE,
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUT_PATH, index=False)

    print(f"Wrote {OUT_PATH} with {len(report)} rows.")
    print()
    print("FPR by subgroup (sanity check):")
    cols = ["subgroup", "value", "n", "flag_rate", "recall", "fpr", "status"]
    print(report[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
