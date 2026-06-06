"""Tests for the estimator-comparison sweep."""

from __future__ import annotations

from datetime import date

from hds.config import Config, ModelConfig, SplitConfig
from hds.data.preprocess import preprocess_employee_table
from hds.data.synthetic import generate
from hds.features.engineer import default_feature_columns, engineer_features
from hds.modeling.compare import compare_estimators, default_estimator_specs
from hds.modeling.split import time_based_split


def _cfg() -> Config:
    return Config(
        scenario="compare-test",
        random_state=0,
        data_filter={"COUNTRY": "SG"},
        split=SplitConfig(
            train_range=(date(2023, 1, 1), date(2023, 9, 1)),
            test_months=2,
            out_of_time_range=(date(2023, 11, 1), date(2100, 1, 1)),
            remove_overlap_employees=False,
        ),
        model=ModelConfig(type="logistic_regression"),
    )


def test_default_slate_contains_required_families():
    specs = default_estimator_specs(_cfg())
    names = {s.name for s in specs}
    # These four are always present — no optional-dep gating.
    assert {
        "logistic_regression",
        "logistic_regression_calibrated",
        "random_forest",
        "hist_gradient_boosting",
    } <= names


def test_compare_estimators_returns_sorted_table():
    cfg = _cfg()
    dataset = generate(n_employees=400, months=10, seed=0)
    employees = preprocess_employee_table(dataset.employees)
    engineered = engineer_features(employees)
    split = time_based_split(
        engineered,
        date_column="AS_OF_DATE",
        train_range=(cfg.split.train_range[0], cfg.split.train_range[1]),
        test_months=cfg.split.test_months,
        out_of_time_range=(
            cfg.split.out_of_time_range[0],
            cfg.split.out_of_time_range[1],
        ),
        remove_overlap_employees=False,
    )
    features = default_feature_columns(engineered)

    table = compare_estimators(split["train"], split["test"], features, cfg)
    assert len(table) >= 4
    assert set(["estimator", "auc", "brier", "lift", "fit_seconds"]) <= set(table.columns)
    # Table is sorted descending on AUC; NaNs allowed anywhere.
    aucs = table["auc"].dropna().tolist()
    assert aucs == sorted(aucs, reverse=True)
