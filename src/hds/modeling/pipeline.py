"""Modelling pipeline — encode, scale, select, train.

The pipeline is intentionally assembled from vanilla scikit-learn
components so the whole object is picklable and inspectable. No PyCaret,
no auto-ML — those conveniences hide exactly the bits (leakage guards,
threshold policy, fairness) that matter for HR use cases.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hds.config import Config


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def split_numeric_categorical(
    df: pd.DataFrame, candidate_columns: Iterable[str]
) -> tuple[list[str], list[str]]:
    """Partition ``candidate_columns`` into numeric and categorical lists."""
    numeric, categorical = [], []
    for col in candidate_columns:
        if col not in df.columns:
            continue
        if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique(dropna=True) > 2:
            numeric.append(col)
        else:
            categorical.append(col)
    return numeric, categorical


def drop_correlated(df: pd.DataFrame, columns: list[str], threshold: float = 0.9) -> list[str]:
    """Remove one of each pair of features correlated above ``threshold``.

    The column list is iterated in order, so earlier entries survive. This
    keeps behaviour deterministic.
    """
    if len(columns) < 2:
        return columns
    corr = df[columns].corr(numeric_only=True).abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    drop = {col for col in upper.columns if any(upper[col] > threshold)}
    return [c for c in columns if c not in drop]


def drop_near_constant(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """Remove columns that are effectively single-valued."""
    return [c for c in columns if df[c].nunique(dropna=True) >= 2]


# ---------------------------------------------------------------------------
# Pipeline assembly
# ---------------------------------------------------------------------------
def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Create the column-transformer that encodes inputs for the estimator."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _make_estimator(cfg: Config) -> object:
    """Build the sklearn-compatible estimator referenced by config.

    Supported model families:

    * ``logistic_regression`` — explainable linear baseline with
      well-behaved probabilities. A practical first choice for
      decision-support systems where interpretability matters.
    * ``random_forest`` — non-parametric baseline that captures
      interactions without much tuning.
    * ``lightgbm`` — gradient-boosted tree ensemble. Higher accuracy on
      most tabular HR datasets; pair with ``TreeExplainer`` in
      :mod:`hds.modeling.explain`. Requires the ``hds[gbm]`` extra.
    """
    match cfg.model.type:
        case "logistic_regression":
            return LogisticRegression(
                C=cfg.model.C,
                max_iter=cfg.model.max_iter,
                class_weight=cfg.model.class_weight,
                solver="liblinear",
                random_state=cfg.random_state,
            )
        case "random_forest":
            return RandomForestClassifier(
                n_estimators=300,
                class_weight=cfg.model.class_weight,
                random_state=cfg.random_state,
                n_jobs=-1,
            )
        case "lightgbm":
            try:
                from lightgbm import LGBMClassifier
            except ImportError as err:
                raise ImportError(
                    "lightgbm is not installed. Install with `pip install hds[gbm]`."
                ) from err
            return LGBMClassifier(
                n_estimators=400,
                learning_rate=0.05,
                num_leaves=31,
                class_weight=cfg.model.class_weight,
                random_state=cfg.random_state,
                n_jobs=-1,
                verbose=-1,
            )
        case other:
            raise ValueError(f"unsupported model type: {other!r}")


def build_pipeline(
    df: pd.DataFrame,
    feature_columns: list[str],
    cfg: Config,
) -> tuple[Pipeline, list[str], list[str]]:
    """Return a fitted-ready ``Pipeline`` plus the resolved column lists.

    Feature selection is performed by an embedded
    :class:`SelectFromModel` wrapper around a random forest — this gives a
    stable, non-parametric ranking without requiring the training frame to
    be passed separately to a standalone selector.
    """
    fs = cfg.feature_selection

    # Coarse filter first — correlation + near-constant removal.
    columns = list(feature_columns)
    if fs.drop_near_constant:
        columns = drop_near_constant(df, columns)
    numeric, categorical = split_numeric_categorical(df, columns)
    numeric = drop_correlated(df, numeric, threshold=fs.correlation_threshold)

    preprocessor = build_preprocessor(numeric, categorical)

    # After the preprocessor, the effective feature count is len(numeric) plus
    # the expansion of categorical one-hot columns. We do not know the final
    # dimension until fit time, but a safe lower bound is len(numeric) +
    # len(categorical). Cap max_features at that lower bound so the selector
    # never asks for more columns than the input can possibly provide
    # (sklearn raises ValueError otherwise on small synthetic datasets).
    effective_max = min(fs.max_features, len(numeric) + len(categorical))
    selector = SelectFromModel(
        RandomForestClassifier(
            n_estimators=200,
            class_weight=cfg.model.class_weight,
            random_state=cfg.random_state,
            n_jobs=-1,
        ),
        max_features=max(effective_max, 1),
        threshold=-np.inf,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("select", selector),
            ("model", _make_estimator(cfg)),
        ]
    )
    return pipeline, numeric, categorical


# ---------------------------------------------------------------------------
# Fit / predict convenience
# ---------------------------------------------------------------------------
@dataclass
class FittedModel:
    """Everything required to re-score a month and produce explanations."""

    pipeline: Pipeline
    numeric_features: list[str]
    categorical_features: list[str]
    training_features: list[str]  # columns passed into the pipeline
    label_name: str
    threshold_percentile: float

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.training_features]
        return self.pipeline.predict_proba(X)[:, 1]

    def save(self, path: str | Path) -> None:
        joblib.dump(self, Path(path))

    @classmethod
    def load(cls, path: str | Path) -> FittedModel:
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"expected FittedModel, got {type(obj).__name__}")
        return obj


def fit(
    df: pd.DataFrame,
    feature_columns: list[str],
    cfg: Config,
) -> FittedModel:
    """Fit the pipeline on ``df`` and return a :class:`FittedModel`."""
    pipeline, numeric, categorical = build_pipeline(df, feature_columns, cfg)
    training_features = numeric + categorical
    X = df[training_features]
    y = df[cfg.label_name].astype(int)
    pipeline.fit(X, y)
    return FittedModel(
        pipeline=pipeline,
        numeric_features=numeric,
        categorical_features=categorical,
        training_features=training_features,
        label_name=cfg.label_name,
        threshold_percentile=cfg.threshold.percentile,
    )
