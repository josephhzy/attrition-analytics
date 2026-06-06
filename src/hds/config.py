"""Typed configuration loader.

All runtime behaviour of the pipeline is driven by a YAML file so that runs
are fully reproducible. The schema below validates the file on load.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator


def _parse_date(v: Any) -> date:
    if isinstance(v, date):
        return v
    if isinstance(v, str):
        return datetime.fromisoformat(v).date()
    raise TypeError(f"cannot parse {v!r} as date")


class SplitConfig(BaseModel):
    train_range: tuple[date, date]
    test_months: int = 3
    out_of_time_range: tuple[date, date]
    remove_overlap_employees: bool = False

    @field_validator("train_range", "out_of_time_range", mode="before")
    @classmethod
    def _coerce_range(cls, v: Any) -> tuple[date, date]:
        if not (isinstance(v, (list, tuple)) and len(v) == 2):
            raise ValueError("date range must be [start, end]")
        return (_parse_date(v[0]), _parse_date(v[1]))


class HorizonConfig(BaseModel):
    lookahead_months: int = 3


class FeatureSelectionConfig(BaseModel):
    correlation_threshold: float = 0.9
    drop_near_constant: bool = True
    max_features: int = 40
    # Reserved for a future multi-method selection harness; not currently wired into the pipeline.
    methods: list[str] = Field(default_factory=lambda: ["random_forest"])


class ModelConfig(BaseModel):
    type: str = "logistic_regression"
    # Reserved for a future hyperparameter-tuning extension; not currently consumed by the pipeline.
    optimise_metric: str = "roc_auc"
    class_weight: str | None = "balanced"
    C: float = 1.0
    max_iter: int = 1000


class ThresholdConfig(BaseModel):
    percentile: float = 0.90
    evaluation_percentiles: list[float] = Field(default_factory=lambda: [0.7, 0.8, 0.85, 0.9, 0.95])


class ContactSuppressionConfig(BaseModel):
    enabled: bool = True
    lookback_months: int = 3
    scope: str = "employee_supervisor"


class DriftConfig(BaseModel):
    psi_bins: int = 10
    warn_threshold: float = 0.10
    alert_threshold: float = 0.25


class FairnessConfig(BaseModel):
    subgroups: list[str] = Field(default_factory=list)


class SyntheticConfig(BaseModel):
    """Controls the behaviour of ``hds.data.synthetic.generate``.

    Only consulted when the pipeline is run on synthetic data; ignored
    when a real dataset is passed in.
    """

    autocorr_alpha: float = 0.0


class Config(BaseModel):
    """Root configuration object."""

    scenario: str = "default"
    random_state: int = 42
    label_name: str = "LABEL"
    identifier_columns: list[str] = Field(
        default_factory=lambda: ["EMPLOYEE_ID", "AS_OF_DATE", "ASOF_MONTH"]
    )
    data_filter: dict[str, Any] = Field(default_factory=dict)

    split: SplitConfig
    horizon: HorizonConfig = Field(default_factory=HorizonConfig)
    feature_selection: FeatureSelectionConfig = Field(default_factory=FeatureSelectionConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    threshold: ThresholdConfig = Field(default_factory=ThresholdConfig)
    contact_suppression: ContactSuppressionConfig = Field(default_factory=ContactSuppressionConfig)
    drift: DriftConfig = Field(default_factory=DriftConfig)
    fairness: FairnessConfig = Field(default_factory=FairnessConfig)
    synthetic: SyntheticConfig = Field(default_factory=SyntheticConfig)


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML config file."""
    with open(path) as f:
        data = yaml.safe_load(f)
    return Config.model_validate(data)
