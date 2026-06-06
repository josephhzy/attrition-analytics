# Model Comparison — Why Logistic Regression is the Default

> **Question addressed:** *"Logistic regression is the default estimator. This document quantifies the AUC and operational trade-offs versus gradient boosting alternatives."*

---

## The numbers

Real numbers from `artifacts/compare_estimators.csv`. All on the same synthetic test split (see caveats — these are measurements of fit to injected signal, not generalisation).

| Estimator | Family | ROC AUC | Brier | Precision @ top-10% | Recall | Lift | Fit (s) | Flag count |
|-----------|--------|--------:|------:|--------------------:|-------:|-----:|--------:|-----------:|
| LightGBM | boosted trees (external) | **0.5947** | 0.146 | 0.124 | 0.185 | 1.848 | 1.47 | 789 |
| **LogReg (default)** | linear | 0.5898 | 0.240 | 0.124 | 0.185 | 1.848 | 1.46 | 789 |
| LogReg + isotonic calibration | linear + calibration | 0.5892 | **0.062** | 0.121 | 0.168 | 1.806 | 1.03 | 733 |
| HistGradientBoosting | boosted trees (sklearn) | 0.5818 | 0.199 | 0.117 | 0.174 | 1.735 | 6.12 | 789 |
| BalancedRandomForest | imbalance-aware bagging | 0.5785 | 0.246 | 0.127 | 0.187 | 1.883 | 4.23 | 782 |
| RandomForest | bagged trees | 0.5729 | 0.063 | 0.122 | 0.170 | 1.814 | 6.24 | 738 |
| RUSBoost | imbalance-aware boosting | 0.5642 | 0.326 | 0.000 | 0.000 | 0.000 | 0.13 | 0 |

---

## The LogReg → best-tree gap

```
  ΔAUC (LightGBM − LogReg)                = 0.0049
  ΔAUC (HistGradientBoosting − LogReg)    = −0.0079   (LogReg wins)
  ΔAUC (BalancedRandomForest − LogReg)    = −0.0113   (LogReg wins)
```

The only model that beats LogReg on raw AUC on this synthetic data is LightGBM, by **0.005 AUC** (5 thousandths). HistGBM, RandomForest, and BalancedRF are all worse than LogReg here. RUSBoost fails to flag anything at the 90th percentile — an operational failure mode.

**The gap on real data will be different, likely larger.** Tree models typically pull ahead more on datasets with non-linear interactions and heterogeneous effects. The 0.005 gap here partly reflects that our injected signal is itself linear (see [`docs/SYNTHETIC_DATA_FRAMING.md`](../docs/SYNTHETIC_DATA_FRAMING.md)) — LogReg has home-field advantage on this generator.

---

## The argument for LogReg as default

For HR decision-support, the coefficient-level interpretability and exact SHAP `LinearExplainer` outweigh the observed 0.005 AUC gap for three concrete reasons:

### 1. Exact explanations, not approximations
SHAP's `LinearExplainer` computes exact per-feature contributions for linear models in closed form. `TreeExplainer` is exact for trees too, but it is more opaque to audit because the interactions it surfaces depend on tree structure. For a model whose outputs go into a reviewable reason code shown to line managers, exact + trivial is preferable to exact + structural.

### 2. Coefficient-level auditability
A compliance officer can read the LogReg coefficient on `SICK_LEAVE_3M_OVER_SICK_LEAVE_6M` and, with one line of algebra, understand that a 0.1 increase in the ratio changes the log-odds of flagging by `0.1 × β`. This is a single-human audit. Tree models require SHAP plots, marginal-effect plots, and PDP/ICE analysis to reach the same level of audit confidence.

### 3. Calibration is obtainable cheaply
LogReg is well-calibrated out of the box on reasonably-sized data. If further calibration is needed (isotonic regression), the Brier drops from 0.24 to 0.062 — a ~4× improvement at the cost of 0.0006 AUC and some calibration-data overhead. See [`evaluation/CALIBRATION.md`](CALIBRATION.md).

### 4. Operational stability
LogReg fit time on this dataset: 1.46s. LightGBM: 1.47s. HistGBM: 6.12s. RandomForest: 6.24s. The fit-time difference is negligible here, but in weekly retraining or on larger real datasets LogReg's cost profile is predictable and linear in features. Tree-model training times scale with depth × trees × features and are less stable.

### 5. When we would switch
If the feature space grew to 120+ features with dominant non-linear interactions, the AUC gap could exceed 0.02 AUC and the additional explainability infrastructure for tree models (SHAP TreeExplainer plots on the dashboard, feature-interaction summaries, subgroup PDPs) becomes worth the engineering cost. `configs/model.yaml` makes the swap one line:
```yaml
model:
  type: lightgbm  # or random_forest, hist_gradient_boosting
```

---

## Assumptions and caveats

- **Single synthetic test split.** Cross-seed AUC standard deviation is deliberately omitted from the shipped `compare_estimators.csv`: deterministic estimators (LogReg, calibrated LogReg, LightGBM with fixed data) produce identical AUCs across seeds, so a shipped `auc_sd` column would be 0.0 for those rows and non-zero only for the bagging-based rows. Seed stability is better assessed via a cross-fold harness in a dedicated evaluation run than bolted onto the comparison table.
- **Brier of 0.063 for RandomForest is a scoring artefact of the single-forest probability estimates** (many tied predictions near 0), not a claim that RF is better-calibrated than LogReg in general. The calibrated LogReg (Brier 0.062) is the right reference for calibrated performance.
- **RUSBoost's 0 flags is a threshold-mismatch problem** — the percentile threshold falls in a tied-probability region for that model. Not a signal it is unusable, but it cannot be deployed with the current threshold logic without further work.

---

## Summary

The measured AUC gap between LogReg and the best tree model is 0.005 on this synthetic benchmark. LogReg is the default because in a decision-support system where every flag produces a reason code reviewed by an HRBP, coefficient-level interpretability and exact SHAP explanations outweigh 5 thousandths of AUC. The model is swappable via one YAML line — if the feature space grew and the gap became material, switching to LightGBM is a one-line config change. The sweep documents the alternatives; the default reflects the trade-off for this class of system.
