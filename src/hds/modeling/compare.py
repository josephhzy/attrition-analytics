"""Side-by-side comparison of candidate estimators.

Logistic Regression was chosen on grounds of interpretability, calibration
and operational simplicity — not because it won on raw AUC.
:func:`compare_estimators` runs a principled, fixed slate of model families
so the selection rationale is auditable.

Why these seven:

* ``logistic_regression`` — interpretable linear baseline; class weights
  handle imbalance. Common default in HR decision-support for auditability reasons.
* ``logistic_regression_calibrated`` — identical but wrapped in
  :class:`~sklearn.calibration.CalibratedClassifierCV` so we can see
  whether calibration changes ranking or only Brier score.
* ``random_forest`` — non-parametric bagged-trees baseline with
  ``class_weight="balanced"``.
* ``balanced_random_forest`` — bagged trees that under-sample the
  majority class inside each tree. Included for imbalance-aware bagged-tree coverage.
  Requires the ``hds[imbalanced]`` extra.
* ``rusboost`` — AdaBoost with random under-sampling. Included for
  imbalance-aware boosting coverage. Requires ``hds[imbalanced]``.
* ``hist_gradient_boosting`` — sklearn's in-core boosted-trees
  implementation. No extra dependencies, handles missing values.
* ``lightgbm`` — industry-default gradient booster. Usually wins on
  tabular data but gives up interpretability. Requires ``hds[gbm]``.

Unavailable optional models are silently skipped — we report what we
ran, not what we couldn't.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np  # noqa: F401  — type annotations in _evaluate_one; with PEP 563 these are strings at runtime but numpy is needed if annotations are ever inspected via typing.get_type_hints()
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hds.config import Config
from hds.modeling.evaluate import summarise
from hds.modeling.pipeline import split_numeric_categorical


@dataclass
class EstimatorSpec:
    """A candidate for the sweep."""

    name: str
    family: str
    factory: Callable[..., Any]  # returns a fresh sklearn-compatible estimator
    notes: str


# ---------------------------------------------------------------------------
# Estimator slate — one representative per family. See module docstring
# for the rationale behind the selection.
# ---------------------------------------------------------------------------
def default_estimator_specs(cfg: Config) -> list[EstimatorSpec]:
    seed = cfg.random_state
    cw = cfg.model.class_weight

    specs: list[EstimatorSpec] = [
        EstimatorSpec(
            name="logistic_regression",
            family="linear",
            factory=lambda: LogisticRegression(
                C=cfg.model.C,
                max_iter=cfg.model.max_iter,
                class_weight=cw,
                solver="liblinear",
                random_state=seed,
            ),
            notes="interpretable linear baseline; well-calibrated natively",
        ),
        EstimatorSpec(
            name="logistic_regression_calibrated",
            family="linear + calibration",
            factory=lambda: CalibratedClassifierCV(
                LogisticRegression(
                    C=cfg.model.C,
                    max_iter=cfg.model.max_iter,
                    class_weight=cw,
                    solver="liblinear",
                    random_state=seed,
                ),
                method="isotonic",
                cv=3,
            ),
            notes="isotonic-calibrated LogReg; sanity-check ranking vs Brier",
        ),
        EstimatorSpec(
            name="random_forest",
            family="bagged trees",
            factory=lambda: RandomForestClassifier(
                n_estimators=300,
                class_weight=cw,
                random_state=seed,
                n_jobs=-1,
            ),
            notes="non-parametric baseline",
        ),
        EstimatorSpec(
            name="hist_gradient_boosting",
            family="boosted trees (sklearn)",
            factory=lambda: HistGradientBoostingClassifier(
                max_iter=400,
                learning_rate=0.05,
                class_weight=cw,
                random_state=seed,
            ),
            notes="boosted trees from sklearn core; no extra deps; handles NaN",
        ),
    ]

    # Optional imblearn models — included if the extra is installed.
    try:
        from imblearn.ensemble import (
            BalancedRandomForestClassifier,
            RUSBoostClassifier,
        )

        specs.extend(
            [
                EstimatorSpec(
                    name="balanced_random_forest",
                    family="imbalance-aware bagged trees",
                    factory=lambda: BalancedRandomForestClassifier(
                        n_estimators=300,
                        random_state=seed,
                        n_jobs=-1,
                        sampling_strategy="auto",
                        replacement=True,
                        bootstrap=False,
                    ),
                    notes="imbalance-aware bagged trees; randomly under-samples the majority class inside each tree",
                ),
                EstimatorSpec(
                    name="rusboost",
                    family="imbalance-aware boosting",
                    factory=lambda: RUSBoostClassifier(
                        n_estimators=200,
                        random_state=seed,
                    ),
                    notes="AdaBoost with random under-sampling; strong on severely imbalanced data",
                ),
            ]
        )
    except ImportError:
        pass

    # Optional LightGBM — included if the extra is installed.
    try:
        from lightgbm import LGBMClassifier

        specs.append(
            EstimatorSpec(
                name="lightgbm",
                family="boosted trees (external)",
                factory=lambda: LGBMClassifier(
                    n_estimators=400,
                    learning_rate=0.05,
                    num_leaves=31,
                    class_weight=cw,
                    random_state=seed,
                    n_jobs=-1,
                    verbose=-1,
                ),
                notes="industry-default GBM; usually wins on raw AUC",
            )
        )
    except ImportError:
        pass

    return specs


# ---------------------------------------------------------------------------
# Preprocessing — kept identical to the production pipeline so
# comparisons reflect the actual deployable numbers.
# ---------------------------------------------------------------------------
def _build_preprocessor(
    df: pd.DataFrame, feature_columns: list[str]
) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric, categorical = split_numeric_categorical(df, feature_columns)
    transformer = ColumnTransformer(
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
    return transformer, numeric, categorical


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def compare_estimators(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
    cfg: Config,
    specs: list[EstimatorSpec] | None = None,
) -> pd.DataFrame:
    """Fit each estimator on ``train`` and evaluate on ``test``.

    Parameters
    ----------
    train, test
        Disjoint employee-month frames. Must contain the label column
        referenced by ``cfg.label_name``.
    feature_columns
        Candidate feature list, same as used by the production pipeline.
    cfg
        Project config — supplies seed, class-weight, threshold
        percentile.
    specs
        Override the slate. Defaults to :func:`default_estimator_specs`.

    Returns
    -------
    pd.DataFrame
        One row per estimator with columns: ``estimator``, ``family``,
        ``auc``, ``brier``, ``precision``, ``recall``,
        ``f1``, ``lift``, ``flag_count``, ``fit_seconds``, ``notes``.

    Notes
    -----
    Cross-seed AUC standard deviation is deliberately omitted. Deterministic
    estimators (LogReg, calibrated LogReg, LightGBM with fixed data) produce
    identical AUCs across seeds, so a shipped ``auc_sd`` column would be 0.0
    for those rows and non-zero for bagging-based rows — a shipped 0.0 reads
    as broken even when it is mathematically correct. Seed stability is better
    assessed via a cross-fold harness in a dedicated evaluation run rather than
    bolted onto the comparison table.
    """
    specs = specs if specs is not None else default_estimator_specs(cfg)
    label = cfg.label_name
    percentile = cfg.threshold.percentile

    # Shared preprocessor — fit once on train, re-used across estimators.
    preprocessor, _, _ = _build_preprocessor(train, feature_columns)
    preprocessor.fit(train[feature_columns])
    X_train = preprocessor.transform(train[feature_columns])
    X_test = preprocessor.transform(test[feature_columns])
    y_train = train[label].to_numpy().astype(int)
    y_test = test[label].to_numpy().astype(int)

    rows: list[dict[str, object]] = []
    for spec in specs:
        try:
            row = _evaluate_one(spec, X_train, y_train, X_test, y_test, percentile)
        except Exception as exc:  # pragma: no cover — defensive
            row = {
                "estimator": spec.name,
                "family": spec.family,
                "notes": f"failed: {exc.__class__.__name__}: {exc}",
            }
        rows.append(row)

    df = pd.DataFrame(rows)
    preferred = [
        "estimator",
        "family",
        "auc",
        "brier",
        "precision",
        "recall",
        "f1",
        "lift",
        "flag_count",
        "fit_seconds",
        "notes",
    ]
    cols = [c for c in preferred if c in df.columns] + [c for c in df.columns if c not in preferred]
    return df[cols].sort_values("auc", ascending=False, ignore_index=True)


def _evaluate_one(
    spec: EstimatorSpec,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    percentile: float,
) -> dict[str, object]:
    """Fit the estimator once and return a row of metrics."""
    estimator = spec.factory()
    start = time.perf_counter()
    estimator.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    probs = estimator.predict_proba(X_test)[:, 1]

    op = summarise(y_test, probs, percentile)
    try:
        brier = float(brier_score_loss(y_test, probs))
    except ValueError:
        brier = float("nan")

    return {
        "estimator": spec.name,
        "family": spec.family,
        "auc": op["auc"],
        "brier": brier,
        "precision": op["precision"],
        "recall": op["recall"],
        "f1": op["f1"],
        "lift": op["lift"],
        "flag_count": int(op["flag_count"]),
        "fit_seconds": round(fit_seconds, 3),
        "notes": spec.notes,
    }


__all__ = [
    "EstimatorSpec",
    "compare_estimators",
    "default_estimator_specs",
]
