"""Smoke test — full pipeline on a small synthetic dataset."""

from __future__ import annotations

from datetime import date

import pandas as pd

from hds.config import Config, SplitConfig
from hds.data.synthetic import generate
from hds.orchestrator import run_scoring, run_training


def _tiny_config() -> Config:
    return Config(
        scenario="test",
        random_state=0,
        data_filter={"COUNTRY": "SG"},
        split=SplitConfig(
            train_range=(date(2023, 1, 1), date(2023, 9, 1)),
            test_months=2,
            out_of_time_range=(date(2023, 11, 1), date(2100, 1, 1)),
            remove_overlap_employees=True,
        ),
    )


def test_training_and_scoring_round_trip():
    cfg = _tiny_config()
    dataset = generate(n_employees=600, months=12, seed=0)
    result = run_training(cfg, dataset=dataset)

    assert result.metrics_test["flag_count"] > 0
    assert 0.0 <= result.metrics_test["precision"] <= 1.0
    assert not result.threshold_sweep.empty

    asof = pd.Timestamp(dataset.employees["AS_OF_DATE"].max())
    scored = run_scoring(cfg, result.model, dataset=dataset, asof=asof)
    assert {"SCORE", "FLAG", "TOP_RISK_DRIVERS", "SUGGESTED_INTERVENTION"} <= set(scored.columns)

    assert scored["SCORE"].between(0, 1).all(), "SCORE must be in [0, 1]"
    assert scored["FLAG"].isin([0, 1]).all(), "FLAG must be 0 or 1"
    flagged = scored[scored["FLAG"] == 1]
    if not flagged.empty:
        assert flagged["TOP_RISK_DRIVERS"].str.len().gt(0).all(), "flagged rows must have non-empty TOP_RISK_DRIVERS"
    assert scored["SUGGESTED_INTERVENTION"].str.len().gt(0).all(), "SUGGESTED_INTERVENTION must be non-empty for all rows"
