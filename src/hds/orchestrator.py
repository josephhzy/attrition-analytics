"""High-level orchestrator — the top-level API used by the CLI and tests.

:func:`run_training` wires together data loading, preprocessing, feature
engineering, splitting, fitting and evaluation. It returns a
:class:`TrainingResult` with everything downstream steps (dashboard,
reports) need to function.

:func:`run_scoring` re-uses a previously fitted model to score new
month(s) of data and produce reason codes plus recommendations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from hds.config import Config
from hds.data.preprocess import preprocess_all
from hds.data.synthetic import HRDataset, generate
from hds.features.engineer import default_feature_columns, engineer_features
from hds.modeling import capacity as cap
from hds.modeling import evaluate, explain, fairness
from hds.modeling.pipeline import FittedModel, fit
from hds.modeling.split import time_based_split
from hds.serving.predict import score_frame
from hds.serving.recommend import recommend


@dataclass
class TrainingResult:
    """Bundle returned by :func:`run_training`."""

    model: FittedModel
    features: list[str]
    training_frame: pd.DataFrame
    test_frame: pd.DataFrame
    oot_frame: pd.DataFrame | None
    metrics_test: dict[str, float]
    metrics_oot: dict[str, float] | None
    threshold_sweep: pd.DataFrame
    fairness: pd.DataFrame
    monthly: pd.DataFrame
    capacity_curve: pd.DataFrame


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def prepare_dataset(cfg: Config, dataset: HRDataset | None = None) -> pd.DataFrame:
    """Clean, engineer features and return a model-ready frame."""
    if dataset is None:
        country = cfg.data_filter.get("COUNTRY", "SG")
        dataset = generate(
            country=country,
            seed=cfg.random_state,
            autocorr_alpha=cfg.synthetic.autocorr_alpha,
        )
    cleaned = preprocess_all(dataset.employees, recognition=dataset.recognition, intranet=dataset.intranet)
    engineered = engineer_features(
        cleaned["employees"],
        recognition=cleaned.get("recognition"),
        intranet=cleaned.get("intranet"),
    )
    return engineered


def run_training(
    cfg: Config,
    dataset: HRDataset | None = None,
) -> TrainingResult:
    df = prepare_dataset(cfg, dataset=dataset)

    split = time_based_split(
        df,
        date_column="AS_OF_DATE",
        train_range=(cfg.split.train_range[0], cfg.split.train_range[1]),
        test_months=cfg.split.test_months,
        out_of_time_range=(cfg.split.out_of_time_range[0], cfg.split.out_of_time_range[1]),
        remove_overlap_employees=cfg.split.remove_overlap_employees,
    )
    train_df, test_df, oot_df = split["train"], split["test"], split["out_of_time"]

    features = default_feature_columns(df)
    model = fit(train_df, features, cfg)

    test_scored = score_frame(model, test_df, percentile=cfg.threshold.percentile)
    test_metrics = evaluate.summarise(
        test_scored[cfg.label_name].to_numpy(),
        test_scored["SCORE"].to_numpy(),
        cfg.threshold.percentile,
    )
    sweep = evaluate.threshold_sweep(
        test_scored[cfg.label_name].to_numpy(),
        test_scored["SCORE"].to_numpy(),
        cfg.threshold.evaluation_percentiles,
    )
    monthly = evaluate.monthly_breakdown(
        test_scored,
        y_true_col=cfg.label_name,
        score_col="SCORE",
        percentile=cfg.threshold.percentile,
    )

    oot_metrics = None
    oot_scored = None
    if not oot_df.empty:
        oot_scored = score_frame(model, oot_df, percentile=cfg.threshold.percentile)
        oot_metrics = evaluate.summarise(
            oot_scored[cfg.label_name].to_numpy(),
            oot_scored["SCORE"].to_numpy(),
            cfg.threshold.percentile,
        )

    capacity_df = cap.capacity_curve(
        test_scored[cfg.label_name].to_numpy(),
        test_scored["SCORE"].to_numpy(),
    )

    fairness_df = fairness.fairness_report(
        test_scored,
        y_true_col=cfg.label_name,
        score_col="SCORE",
        subgroups=cfg.fairness.subgroups,
        percentile=cfg.threshold.percentile,
    )

    return TrainingResult(
        model=model,
        features=features,
        training_frame=train_df,
        test_frame=test_scored,
        oot_frame=oot_scored,
        metrics_test=test_metrics,
        metrics_oot=oot_metrics,
        threshold_sweep=sweep,
        fairness=fairness_df,
        monthly=monthly,
        capacity_curve=capacity_df,
    )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def run_scoring(
    cfg: Config,
    model: FittedModel,
    dataset: HRDataset | None = None,
    asof: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Score a single ``AS_OF_DATE`` and attach reason codes + recommendations."""
    df = prepare_dataset(cfg, dataset=dataset)
    if asof is not None:
        asof_ts = pd.Timestamp(asof)
        df = df[df["AS_OF_DATE"] == asof_ts]
        if df.empty:
            raise ValueError(f"no rows found for AS_OF_DATE == {asof_ts}")

    scored = score_frame(model, df, percentile=cfg.threshold.percentile)
    expl = explain.explain(model, scored)
    reasons = explain.reason_codes(expl, scored)
    with_reco = recommend(reasons)
    keep_cols = [
        "EMPLOYEE_ID",
        "AS_OF_DATE",
        "SUP_ID",
        "GRADE_BAND",
        "DEPARTMENT",
        "SCORE",
        "FLAG",
    ]
    available = [c for c in keep_cols if c in scored.columns]
    if "SUP_ID" not in available:
        raise ValueError(
            "SUP_ID is missing from the scored frame; suppression keys would be "
            "silently malformed. Ensure preprocess_all preserves SUP_ID."
        )
    return scored[available].merge(with_reco, on=["EMPLOYEE_ID", "AS_OF_DATE"], how="left")


# ---------------------------------------------------------------------------
# Artefact paths
# ---------------------------------------------------------------------------
def artefacts_dir(root: str | Path = "artifacts") -> Path:
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    return path
