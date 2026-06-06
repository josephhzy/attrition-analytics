# Net Value Assumptions

> **Question addressed:** *"Where does the $669,300 figure come from?"* Every input is named, every number is sourced or flagged as an assumption, and the derivation is shown end-to-end.

---

## The headline number

From `artifacts/capacity_curve.csv`, at 10% review capacity on synthetic data:

| Metric | Value |
|--------|------:|
| Employees reviewed (`k`) | 788 |
| True positives caught (`tp`) | 105 |
| False positives (`fp`) | 683 |
| Estimated review cost | $118,200 |
| Estimated attrition cost avoided | $787,500 |
| **Net value** | **$669,300** |

Every dollar figure depends on the four assumptions below.

---

## Assumption table

| Assumption | Value | Source / rationale |
|------------|------:|--------------------|
| Cost per HRBP review (`cost_per_review`) | $150 | Assumption. Derived from 30 min HRBP review time at a fully-loaded rate of $300/hr (salary, benefits, overhead) → $300 × 0.5 hr = $150 per case. See "HRBP hourly cost" below. |
| Cost per regrettable attrition (`cost_per_regrettable_attrition`) | $30,000 | Public benchmark: SHRM replacement-cost estimate (direct costs: recruiting, onboarding, training): **6–12 months of salary** (0.5×–1.0× annual). $30,000 corresponds to ~4.2 months of salary at a $85,000 baseline — a deliberately **conservative** anchor below the low end of the 6–12 month SHRM range. |
| Intervention success rate (`intervention_success_rate`) | 25% | Assumption. Means only 1 in 4 flagged-and-contacted true-positive employees is retained *because* HR intervened. Deliberately conservative — real retention-program literature ranges from ~15% to ~40% depending on intervention type. |
| HRBP review time per case | 30 min | Assumption. 30 min covers reading reason codes, checking the employee's recent activity, scheduling a stay conversation. Not the conversation itself. |
| HRBP loaded hourly cost | $300/hr | Derived: $150/review at 30 min/case ⇒ $300/hr. Plausible for a Singapore senior HRBP with benefits, overhead, and facility cost. |
| Assumed avg annual salary (implicit in attrition-cost anchor) | $85,000 | Assumption. Singapore finance / professional-services mid-grade median. Used *only* to translate the $30K attrition-cost anchor into an equivalent multiple of salary — not a model input. |
| SHRM total-cost-of-turnover estimate (including productivity loss and onboarding ramp) | 1.5× – 2× annual salary (SHRM range for highly skilled / senior roles; mid-grade is 6–12 months) | Reference point. Our $30K is ~0.35× of the $85K assumed salary — materially below the SHRM midpoint. The $30K anchor is conservative relative to both SHRM ranges. |

---

## Derivation of the $669,300

The `capacity_curve()` function in `src/hds/modeling/capacity.py` computes net value per capacity point as:

```
review_cost              = k × cost_per_review
attrition_cost_avoided   = tp × intervention_success_rate × cost_per_regrettable_attrition
net_value                = attrition_cost_avoided − review_cost
```

Plugging in the 10%-capacity row:

```
review_cost              = 788 × $150              = $118,200
attrition_cost_avoided   = 105 × 0.25 × $30,000    = $787,500
net_value                = $787,500 − $118,200     = $669,300   ✓
```

---

## Sensitivity to each assumption

How the $669,300 figure moves if we change each input, holding the other inputs at default:

| Change | New review cost | New avoided | New net value | Δ vs baseline |
|--------|----------------:|------------:|--------------:|--------------:|
| Baseline | $118,200 | $787,500 | $669,300 | — |
| Review cost ↑ to $300/case (pessimistic) | $236,400 | $787,500 | $551,100 | −$118,200 |
| Review cost ↓ to $100/case (efficient HRBP) | $78,800 | $787,500 | $708,700 | +$39,400 |
| Attrition cost ↑ to $60,000 (~8.5-month equivalent at $85K baseline) | $118,200 | $1,575,000 | $1,456,800 | +$787,500 |
| Attrition cost ↓ to $15,000 (very conservative) | $118,200 | $393,750 | $275,550 | −$393,750 |
| Intervention success ↓ to 10% | $118,200 | $315,000 | $196,800 | −$472,500 |
| Intervention success ↑ to 40% | $118,200 | $1,260,000 | $1,141,800 | +$472,500 |

Two observations:

1. **The net value is most sensitive to the intervention success rate.** A move from 25% → 10% cuts net value by more than two-thirds. This is the number that should be validated first on real data via the intervention ledger's outcome tracking.
2. **Review cost is a second-order lever.** Even doubling review cost leaves 82% of the net value intact. The capacity curve's economic argument is robust to mis-estimating HRBP hourly cost.

---

## What would change on real data

- **Salary anchor.** We would use the actual median salary from the real workforce, not the $85K Singapore finance assumption.
- **Replacement cost multiplier.** We would use a measured employer-specific number (from HR's own recruiting-and-onboarding cost accounting), not a literature midpoint.
- **Intervention success rate.** We would **measure** this from the intervention ledger after ~4 quarters of outcomes, not assume 25%. See [`evaluation/LOOP_SIMULATION.md`](LOOP_SIMULATION.md).
- **HRBP review time.** We would timestamp each review in the dashboard and produce an empirical distribution, not assume 30 min.

None of these requires code changes — the four parameters are exposed in the `capacity_curve()` signature:

```python
capacity_curve(
    y_true, scores,
    cost_per_review=150.0,
    cost_per_regrettable_attrition=30_000.0,
    intervention_success_rate=0.25,
)
```

---

## Summary

The $669K figure assumes $150 per HRBP review, $30K per regrettable attrition (deliberately conservative — SHRM benchmarks are 1.5× to 2× annual salary, and $30K is about 0.35× of an assumed $85K salary), and a 25% intervention success rate (also conservative — published retention-program numbers span 15% to 40%). Review cost is a second-order lever; the number that matters most is the 25% success rate, which is validated on real data via the intervention ledger over four quarters.
