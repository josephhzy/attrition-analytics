"""Tests for the leakage-safe group-stratified splitter."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hds.modeling.split import StratifiedGroupKFold, time_based_split


def test_no_group_overlap_between_folds():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(200), 6)
    y = rng.binomial(1, 0.1, size=groups.size)
    X = np.zeros_like(y)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    for train_idx, test_idx in cv.split(X, y, groups):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        assert train_groups.isdisjoint(test_groups)


def test_positive_rate_is_reasonably_balanced():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(400), 5)
    y = rng.binomial(1, 0.1, size=groups.size)
    X = np.zeros_like(y)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=1)
    rates = [y[test_idx].mean() for _, test_idx in cv.split(X, y, groups)]
    assert max(rates) - min(rates) < 0.1  # within 10 pp — loose but meaningful


def test_time_based_split_excludes_overlapping_employees():
    df = pd.DataFrame(
        {
            "EMPLOYEE_ID": ["A", "A", "B", "B", "C"],
            "AS_OF_DATE": pd.to_datetime(
                ["2023-01-01", "2024-04-01", "2023-06-01", "2024-08-01", "2023-02-01"]
            ),
        }
    )
    parts = time_based_split(
        df,
        date_column="AS_OF_DATE",
        train_range=("2023-01-01", "2024-03-01"),
        test_months=3,
        out_of_time_range=("2024-07-01", "2100-01-01"),
        remove_overlap_employees=True,
    )
    assert "A" not in set(parts["train"]["EMPLOYEE_ID"])
    assert "B" not in set(parts["train"]["EMPLOYEE_ID"])
    assert "C" in set(parts["train"]["EMPLOYEE_ID"])


def test_time_based_split_retains_overlap_employees_when_flag_false():
    df = pd.DataFrame(
        {
            "EMPLOYEE_ID": ["A", "A", "B", "B", "C"],
            "AS_OF_DATE": pd.to_datetime(
                ["2023-01-01", "2024-04-01", "2023-06-01", "2024-08-01", "2023-02-01"]
            ),
        }
    )
    parts = time_based_split(
        df,
        date_column="AS_OF_DATE",
        train_range=("2023-01-01", "2024-03-01"),
        test_months=3,
        out_of_time_range=("2024-07-01", "2100-01-01"),
        remove_overlap_employees=False,
    )
    # Employee A has a row in the train window (2023-01-01) and in the test window
    # (2024-04-01). With remove_overlap_employees=False, the train-window row must
    # NOT be dropped.
    assert "A" in set(parts["train"]["EMPLOYEE_ID"])
    # Employee C appears only in the train window — must also be present.
    assert "C" in set(parts["train"]["EMPLOYEE_ID"])
