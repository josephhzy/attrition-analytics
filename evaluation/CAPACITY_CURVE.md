# Capacity Curve

> **Question addressed:** *"Show me the capacity curve. Where does net value peak? What are the diminishing returns?"*

The capacity curve is the main artefact that translates classification metrics into HRBP review hours and net dollar value.

Inputs from `artifacts/capacity_curve.csv`. Assumptions in [`NET_VALUE_ASSUMPTIONS.md`](NET_VALUE_ASSUMPTIONS.md).

---

## The curve

| Review capacity (%) | Employees reviewed | True positives | False positives | Precision | Captured resigners (%) | Review cost | Attrition cost avoided | **Net value** |
|--------------------:|-------------------:|---------------:|----------------:|----------:|-----------------------:|------------:|-----------------------:|--------------:|
| 2% | 158 | 33 | 125 | 20.9% | 6.2% | $23,700 | $247,500 | **$223,800** |
| 5% | 394 | 57 | 337 | 14.5% | 10.8% | $59,100 | $427,500 | **$368,400** |
| 10% | 788 | 105 | 683 | 13.3% | 19.8% | $118,200 | $787,500 | **$669,300** |
| 15% | 1,183 | 142 | 1,041 | 12.0% | 26.8% | $177,450 | $1,065,000 | **$887,550** |
| 20% | 1,577 | 179 | 1,398 | 11.4% | 33.8% | $236,550 | $1,342,500 | **$1,105,950** |

ASCII chart of net value vs review capacity:

```
 Net value ($M)
  1.2 |                                                    x  (20%)
  1.0 |                               
  0.9 |                                   x  (15%)         
  0.7 |                   x  (10%)                          
  0.5 |                               
  0.4 |       x  (5%)                                      
  0.3 |                               
  0.2 |   x  (2%)                                           
  0.0 +------+------+------+------+------+------+------+--
        2%    5%    10%   15%    20%    25%    30%
                       HRBP daily review capacity
```

---

## Where the curve peaks (within the evaluated range)

**On this synthetic benchmark the curve is monotonically increasing up to 20% — no interior peak is observed.** Net value at 20% capacity (~$1.1M) is higher than at 10% (~$669K). Two things to note:

1. **The evaluated range stops at 20%.** The curve would eventually plateau and then decline as the marginal true-positive rate falls below the break-even point (`tp_marginal × 0.25 × $30,000 = k_marginal × $150`, i.e. once the precision on the marginal review falls below ~2%). On this synthetic data the model keeps producing above-2%-precision true positives up to the 20th percentile, so no peak is visible.
2. **The operationally meaningful peak is set by HRBP capacity, not by the curve.** Even if $1.11M at 20% capacity is economically better than $669K at 10% capacity, if the HRBP team can only physically review 10% of headcount per month, the 20% number is inaccessible. The curve is the supply side; HRBP headcount is the demand side.

---

## Diminishing returns — marginal analysis

Marginal net value per additional 5% of capacity:

| From → To | ΔEmployees reviewed | ΔTrue positives | ΔReview cost | ΔAvoided | ΔNet value | $ net value per extra reviewer |
|-----------|--------------------:|----------------:|-------------:|---------:|-----------:|-------------------------------:|
| 2% → 5% | 236 | 24 | $35,400 | $180,000 | +$144,600 | $612 per extra review |
| 5% → 10% | 394 | 48 | $59,100 | $360,000 | +$300,900 | $764 per extra review |
| 10% → 15% | 395 | 37 | $59,250 | $277,500 | +$218,250 | $552 per extra review |
| 15% → 20% | 394 | 37 | $59,100 | $277,500 | +$218,400 | $554 per extra review |

Observations:

- **Marginal net value per extra review peaks at 5%→10%** at $764/extra-review. Below 5% the small capacity under-captures; above 10% each additional review earns less because the incremental precision drops.
- **After 10%, each additional 5% of capacity adds ~$218K in net value** — still positive, but at about 72% of the 5%→10% marginal rate.
- **Below 5% capacity, under-review is costly.** The 2% capacity point captures only 6% of resigners and earns only $224K — a fraction of what even a modestly-resourced HRBP team can unlock.

---

## How to read the curve

**Below the peak (under-review):** HRBP team is not staffed to cover the population the model is flagging. Symptoms in this regime: a significant fraction of high-risk flags never gets contacted; HRBPs triage by intuition; the ledger shows many `open` entries that age into `closed_resigned` without intervention.

**Near the peak (well-sized):** HRBP capacity matches the top tier of flags where precision is highest. Review is focused. The intervention ledger shows most flags closing to `closed_retained` or `closed_resigned` with a short latency.

**Above the peak (waste):** HRBP team is reviewing flags whose marginal precision is below break-even. Symptoms: review-fatigue complaints from HRBPs, a rising rate of "no action taken — low perceived risk" notes in the ledger, false positive rate visible on the capacity curve itself.

On this synthetic data no explicit peak is visible within 0–20%. The implied recommendation is to run at 10–15% capacity — the regime where marginal net value per reviewer stays above $550.

---

## Methodology

From `src/hds/modeling/capacity.py`:

```python
def capacity_curve(
    y_true, scores,
    capacities_pct=(0.02, 0.05, 0.10, 0.15, 0.20),
    cost_per_review=150.0,
    cost_per_regrettable_attrition=30_000.0,
    intervention_success_rate=0.25,
) -> pd.DataFrame:
```

Per capacity point:

1. Rank all scored employees by predicted risk descending.
2. Take the top `k = round(n × pct)` employees.
3. Count `tp = Σ y_true[top_k]` and `fp = k − tp`.
4. Compute `review_cost = k × cost_per_review`.
5. Compute `avoided = tp × intervention_success_rate × cost_per_regrettable_attrition`.
6. `net_value = avoided − review_cost`.
7. Report `captured_resigners_pct = tp / total_resigners_in_population`.

The function is a vectorised NumPy / pandas routine — no ML model coupling. Any scored frame with `y_true` and `scores` can be fed in.

---

## Running the curve on your own parameters

```python
from hds.modeling.capacity import capacity_curve

curve = capacity_curve(
    y_true=test_df["LABEL"].values,
    scores=test_df["SCORE"].values,
    capacities_pct=(0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30),
    cost_per_review=200.0,                          # adjust for your workforce
    cost_per_regrettable_attrition=50_000.0,        # adjust for your salary base
    intervention_success_rate=0.30,                 # adjust after ledger calibration
)
print(curve.to_string(index=False))
```

---

## Status of the plot

The artefact lives as a CSV (`artifacts/capacity_curve.csv`). A matplotlib / Streamlit rendering of the curve is available in the Leadership dashboard tab. The static PNG export ships at `docs/img/capacity_curve.png` — regenerate with `py scripts/make_capacity_curve.py`. The script produces a two-panel chart: net value vs capacity (with review cost and avoided cost on the same axes) and marginal $ per extra reviewer between successive capacity points.

![Capacity curve and marginal net value per extra reviewer](../docs/img/capacity_curve.png)

---

## Summary

On this synthetic benchmark the net value is monotonically increasing up to 20% review capacity — no interior peak. The marginal value per extra reviewer peaks at the 5%→10% transition at $764 per extra review, and stays positive but at ~72% of that rate through 20%. A production deployment would size HRBP capacity at 10–15% of headcount under the synthetic cost assumptions in NET_VALUE_ASSUMPTIONS.md ($150/review, $30K attrition cost, 25% success rate) — real deployment sizing requires calibrating these three parameters from actual workforce data. If the intervention success rate were 10% instead of 25%, the entire curve shifts down by ~60% and the peak moves toward higher capacity — which is why measuring that rate from the intervention ledger is the most important real-data validation step.
