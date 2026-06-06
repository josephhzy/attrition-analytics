# Calibration

> **Question addressed:** *"How does calibration look? Why does it matter?"*

---

## Why calibration matters for HR routing

In this project, the predicted probability is a routing signal — it decides whether an employee enters the HRBP review queue. Calibration determines whether that probability matches empirical resignation rates.

Concretely: if the model flags an employee at `score = 0.55` (a high-risk score for this model; the default LogReg produces scores in the 0.31–0.64 range on this dataset), an HRBP expects that *about 55 in 100* such flags are true attrition risks. If the observed rate at `score ≈ 0.55` is actually 0.10, the HRBP is wasting ~82% of their review time on over-confident false positives, and the capacity curve's dollar figures are overstated by the same margin.

For a percentile-based flagging system, two calibration effects are relevant:

1. **Downstream triage.** Within the flagged top 10%, HRBPs re-prioritise by score. Uncalibrated probabilities preserve rank order but distort time allocation.
2. **Stakeholder communication.** A quoted probability of 55% that corresponds to an observed rate of 10% overstates risk and undermines the programme when most flagged employees stay.

---

## Brier score from the model sweep

Source: `artifacts/compare_estimators.csv`.

| Estimator | Brier score | Calibration verdict |
|-----------|------------:|---------------------|
| LogReg + isotonic calibration | **0.062**¹ | Well-calibrated — isotonic regression pulls probabilities to match observed frequencies. |
| RandomForest | 0.063 | Misleadingly low — RF vote-fraction probabilities cluster near zero on an imbalanced dataset (~7% positive class); Brier rewards near-zero predictions because squared error on the majority of negative examples is minimised. Do not quote without a reliability diagram. |
| LightGBM | 0.146 | Moderately calibrated. Typical for GBDT output without a calibration step. |
| HistGradientBoosting | 0.199 | Poorly calibrated. Would benefit from sigmoid or isotonic calibration on top. |
| LogReg (default) | 0.240 | Moderately calibrated — worse than LightGBM here, largely because `class_weight='balanced'` pushes scores toward the centre of the probability range. |
| BalancedRandomForest | 0.246 | Similar to LogReg — class weighting shifts the probability distribution. |
| RUSBoost | 0.326 | Uncalibrated and unusable at the default threshold — flag count is 0. |

> ¹ Brier of 0.062 is from the sweep variant (`CalibratedClassifierCV(cv=3)`), which calibrates inside 3 internal cross-validation folds on the training set. The production recommendation (section below) uses `cv='prefit'` on a separate held-out slice; its Brier will differ slightly depending on slice size and recency.

**Lowest Brier (0.062) is LogReg + isotonic calibration.** This is the recommended production configuration when calibrated probabilities matter.

**Headline trade-off:** isotonic calibration drops Brier from 0.240 → 0.062 (4× improvement) at the cost of 0.0006 AUC loss. For HR use this is the right trade.

---

## Reliability diagram — methodology

A reliability diagram bins predictions by decile (or fixed-width probability band), then plots **mean predicted probability** (x) against **observed positive rate** (y) per bin. A perfectly calibrated model sits on the y = x diagonal.

Pseudocode:

```python
import numpy as np
import pandas as pd

def reliability_table(y_true, scores, n_bins=10):
    df = pd.DataFrame({"y": y_true, "p": scores})
    df["bin"] = pd.qcut(df["p"], q=n_bins, duplicates="drop")
    out = df.groupby("bin").agg(
        n=("y", "size"),
        mean_pred=("p", "mean"),
        obs_rate=("y", "mean"),
    ).reset_index()
    out["gap"] = out["obs_rate"] - out["mean_pred"]
    return out
```

Expected pattern for each model (on this synthetic data):

- **Default LogReg (Brier 0.24):** bins cluster near the overall base rate (~0.067), so the reliability curve is compressed toward low probabilities; interpretation of "0.7 = 70% chance" is not valid.
- **Calibrated LogReg (Brier 0.06):** the diagonal is approximately tracked — 0.4 predicted → ~0.4 observed in the calibration-test set. This is the version that should be used where downstream stakeholders will see raw probability numbers.
- **LightGBM (Brier 0.15):** typical GBDT U-shape — overconfident at the extremes, reasonable in the middle.

---

## Why the default LogReg has Brier 0.24 despite being "linear and well-behaved"

Two reasons:

1. **`class_weight='balanced'`** up-weights the rare positive class during training. The fitted coefficients move probabilities away from the natural base rate (~0.067) toward the centre (~0.5). This is the right thing to do for *ranking* (which is what the percentile threshold uses), but it distorts *absolute probabilities*.
2. **Regularisation strength `C=0.5`** is chosen for stability of coefficient estimates under cross-validation, not for probability calibration. Lower `C` shrinks coefficients toward zero, further distorting absolute probabilities.

A decoupled approach — rank with `class_weight='balanced'`, calibrate probabilities on a held-out slice — gives the best of both: the default operational behaviour uses the ranker; the "show me the probability" path uses the calibrated model. `sklearn.calibration.CalibratedClassifierCV` with `method='isotonic'` produces exactly this.

---

## Calibration strategy for production

1. **Train the ranker** with `class_weight='balanced'` and `C=0.5` (current default). Use it for the percentile flag.
2. **Train a calibration head** on the most recent ~6 months of labelled data with `CalibratedClassifierCV(base_estimator=trained_logreg, cv='prefit', method='isotonic')`. Store separately.
3. **For flagging decisions**, use the uncalibrated score → percentile threshold. Ranking is invariant to monotonic transformation, so this is unchanged.
4. **For reason-code probability quoting** and downstream CHRO communication, use the calibrated probability. The dashboard's "HRBP" tab should surface both if probability language appears anywhere.
5. **Recalibrate quarterly** as the score distribution drifts (tracked by PSI — see `src/hds/monitoring/drift.py`).

---

## Calibration artefact status

- The Brier score is reported in `artifacts/compare_estimators.csv` for every model in the sweep.
- The reliability-diagram PNG is persisted at `docs/img/reliability_diagram.png`. Regenerate with `py scripts/make_reliability_diagram.py`. The script re-reads `artifacts/test_scored.parquet` and writes the 10-bin decile table to stdout.
- Measured on the current scored test set, the default LogReg reliability decile-table shows the expected under-curvature: predicted probabilities sit between 0.31 and 0.64 while the observed positive rate stays between 0.05 and 0.13 — the `class_weight='balanced'` distortion discussed above is visible as an average gap of about −0.40 (max |gap| ≈ 0.51). Isotonic calibration closes most of this gap; re-render the diagram from the calibrated scored frame to visualise it.

![Reliability diagram — default LogReg on the synthetic test set](../docs/img/reliability_diagram.png)

---

## Summary

Brier on the default LogReg is 0.24 — moderately calibrated, distorted by `class_weight='balanced'` which is set for ranking stability. Isotonic calibration drops it to 0.06 at the cost of 0.0006 AUC. The production recommendation is to separate the ranker (uncalibrated, used for the percentile threshold where only ordering matters) from the probability head (calibrated, used where stakeholders will see the numbers). This matters because HR routing decisions get made on the probabilities — a score of 0.55 that corresponds to an observed rate of only ~0.10 in the real world wastes HRBP time on over-confident false positives.
