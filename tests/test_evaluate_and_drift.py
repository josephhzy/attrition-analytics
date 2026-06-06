"""Tests for evaluation metrics, PSI and suppression."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hds.modeling.evaluate import (
    binarise_at_percentile,
    metrics_at_percentile,
    threshold_sweep,
)
from hds.monitoring.drift import psi
from hds.serving.suppression import append_contact_log, apply_suppression


def test_binarise_at_percentile_flags_top_slice():
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    preds, threshold = binarise_at_percentile(scores, 0.9)
    assert preds.sum() == 1  # top 10 %
    assert threshold == np.quantile(scores, 0.9)


def test_metrics_and_threshold_sweep_have_expected_shape():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.1, size=500)
    scores = rng.random(size=500) + y * 0.3  # positives biased upward
    m = metrics_at_percentile(y, scores, 0.9)
    assert m.precision > y.mean()   # precision must beat random on biased data
    assert 0 < m.recall <= 1.0      # at least one true positive must be recovered
    sweep = threshold_sweep(y, scores, [0.7, 0.8, 0.9])
    assert list(sweep["percentile"]) == [0.7, 0.8, 0.9]
    # Lift must be >= 1 at a useful threshold for this constructed data
    assert sweep.loc[sweep["percentile"] == 0.9, "lift"].iloc[0] >= 1.0


def test_psi_zero_when_distributions_identical():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    assert psi(ref, ref) < 1e-10


def test_psi_positive_when_shifted():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    shifted = rng.normal(loc=1.0, size=5000)
    assert psi(ref, shifted) > 0.25


def test_apply_suppression_marks_recent_contacts():
    scored = pd.DataFrame(
        {
            "EMPLOYEE_ID": ["A", "B", "C"],
            "SUP_ID": ["S1", "S2", "S3"],
            "FLAG": [1, 1, 0],
        }
    )
    history = pd.DataFrame(
        {
            "EMPLOYEE_ID": ["A"],
            "SUP_ID": ["S1"],
            "CONTACT_DATE": [pd.Timestamp("2024-05-15")],
        }
    )
    out = apply_suppression(scored, history, asof=pd.Timestamp("2024-06-01"))
    decisions = dict(zip(out["EMPLOYEE_ID"], out["CONTACT_DECISION"]))
    assert decisions["A"] == "suppress_recent_contact"
    assert decisions["B"] == "contact"
    assert decisions["C"] == "not_flagged"


def test_apply_suppression_scope_employee():
    """scope='employee' branch in _build_keys is exercised."""
    scored = pd.DataFrame(
        {
            "EMPLOYEE_ID": ["A", "B"],
            "FLAG": [1, 1],
        }
    )
    history = pd.DataFrame(
        {
            "EMPLOYEE_ID": ["A"],
            "CONTACT_DATE": [pd.Timestamp("2024-05-15")],
        }
    )
    out = apply_suppression(
        scored, history, asof=pd.Timestamp("2024-06-01"), scope="employee"
    )
    decisions = dict(zip(out["EMPLOYEE_ID"], out["CONTACT_DECISION"]))
    assert decisions["A"] == "suppress_recent_contact"
    assert decisions["B"] == "contact"


def test_apply_suppression_no_sup_id_column():
    """employee_supervisor scope falls back gracefully when SUP_ID absent."""
    scored = pd.DataFrame(
        {
            "EMPLOYEE_ID": ["A", "B"],
            "FLAG": [1, 0],
        }
    )
    out = apply_suppression(scored, pd.DataFrame(), asof=pd.Timestamp("2024-06-01"))
    assert set(out["CONTACT_DECISION"]) <= {"contact", "not_flagged"}


def test_append_contact_log_no_sup_id_does_not_raise():
    """append_contact_log must not KeyError when SUP_ID is absent.

    Regression guard: suppression.py line 62 hard-selects
    ['EMPLOYEE_ID', 'SUP_ID'] with no fallback. Fix: conditionally include
    SUP_ID only when present:
        cols = ['EMPLOYEE_ID'] + (['SUP_ID'] if 'SUP_ID' in scored.columns else [])
    """
    scored = pd.DataFrame(
        {
            "EMPLOYEE_ID": ["A"],
            "FLAG": [1],
            "CONTACT_DECISION": ["contact"],
        }
    )
    history = pd.DataFrame(columns=["EMPLOYEE_ID", "CONTACT_DATE"])
    result = append_contact_log(history, scored)
    assert "A" in result["EMPLOYEE_ID"].values
