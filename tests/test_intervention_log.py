"""Tests for the InterventionLog ledger (record_flags, close_outcome, outcome_summary)."""

from __future__ import annotations

import pandas as pd
import pytest

from hds.serving.intervention_log import InterventionLog


def _flagged_df(flag_values: list[int]) -> pd.DataFrame:
    """Build a minimal scored DataFrame with the given FLAG values."""
    n = len(flag_values)
    return pd.DataFrame(
        {
            "EMPLOYEE_ID": [f"E{i}" for i in range(n)],
            "AS_OF_DATE": pd.to_datetime(["2024-06-01"] * n),
            "SCORE": [0.7 + 0.01 * i for i in range(n)],
            "FLAG": flag_values,
        }
    )


# ---------------------------------------------------------------------------
# record_flags
# ---------------------------------------------------------------------------
def test_record_flags_appends_only_flagged_rows(tmp_path):
    """Only rows with FLAG=1 are written; all newly appended rows have STATUS='open'."""
    ledger_path = tmp_path / "ledger.csv"
    log = InterventionLog(ledger_path)

    scored = _flagged_df([1, 1, 0])
    result = log.record_flags(scored)

    assert len(result) == 2, f"Expected 2 rows, got {len(result)}"
    assert (result["STATUS"] == "open").all(), "All newly recorded rows must have STATUS='open'"


# ---------------------------------------------------------------------------
# outcome_summary — retention_rate excludes open rows
# ---------------------------------------------------------------------------
def test_close_outcome_retention_rate_excludes_open(tmp_path):
    """Retention rate counts only closed rows, not open ones.

    Setup: 3 flags recorded, 2 closed (1 retained + 1 resigned), 1 left open.
    Expected retention_rate = 1 retained / 2 closed = 0.5, not 1/3.
    """
    ledger_path = tmp_path / "ledger.csv"
    log = InterventionLog(ledger_path)

    # Record 3 flagged employees — LOG_IDs will be 1, 2, 3.
    scored = _flagged_df([1, 1, 1])
    log.record_flags(scored)

    # Close two: first retained, second resigned.
    log.close_outcome(log_id=1, retained=True)
    log.close_outcome(log_id=2, retained=False)
    # LOG_ID=3 stays open.

    summary = log.outcome_summary()
    # All fall in the same "unassigned" category since no intervention was assigned.
    assert len(summary) == 1, f"Expected 1 summary row, got {len(summary)}"
    row = summary.iloc[0]
    assert row["closed_count"] == 2, f"Expected 2 closed, got {row['closed_count']}"
    assert row["retained_count"] == 1, f"Expected 1 retained, got {row['retained_count']}"
    assert abs(row["retention_rate"] - 0.5) < 1e-9, (
        f"Expected retention_rate=0.5, got {row['retention_rate']}"
    )


# ---------------------------------------------------------------------------
# close_outcome — STATUS written correctly
# ---------------------------------------------------------------------------
def test_close_outcome_sets_correct_status(tmp_path):
    """After close_outcome(retained=True), the ledger row must have STATUS='closed_retained'."""
    ledger_path = tmp_path / "ledger.csv"
    log = InterventionLog(ledger_path)

    scored = _flagged_df([1])
    log.record_flags(scored)

    log.close_outcome(log_id=1, retained=True)

    ledger = log.read()
    row = ledger[ledger["LOG_ID"] == 1].iloc[0]
    assert row["STATUS"] == "closed_retained", (
        f"Expected STATUS='closed_retained', got {row['STATUS']!r}"
    )
