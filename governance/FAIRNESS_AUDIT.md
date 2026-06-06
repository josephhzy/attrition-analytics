# Fairness Audit

**All numbers in this document are measured on synthetic data.** They are evidence that the audit pipeline works end-to-end, not claims about the fairness of a real deployed system. See [`docs/SYNTHETIC_DATA_FRAMING.md`](../docs/SYNTHETIC_DATA_FRAMING.md).

---

## What the audit measures

Source: `src/hds/modeling/fairness.py`. For each configured subgroup (`GRADE_BAND`, `TENURE_BAND`, `GENDER` in the default config), the audit computes:

| Metric | Why it matters |
|--------|---------------|
| n (subgroup size) | Subgroups below 30 are tagged `unstable` — noisy metrics must not be reported to leadership as if they were reliable. |
| AUC | Per-subgroup ranking quality. A large gap (e.g. 0.60 for one subgroup, 0.50 for another) suggests the model separates one group better than another. |
| Precision @ top-10% (global threshold) | Of the employees in this subgroup that the model flagged, what fraction were true positives? |
| Recall @ top-10% | Of the true-positive employees in this subgroup, what fraction did the model catch? |
| F1 | Balanced summary. |
| Lift | Subgroup's precision divided by subgroup's base rate. Subgroup-adjusted model utility. |
| Flag rate | Fraction of the subgroup flagged. This is the **disparate impact** signal. |
| Flag-rate ratio vs overall | Subgroup flag rate ÷ overall flag rate. 1.0 means parity; > 1.2 means "flagged at 1.2× the overall rate." |
| FPR (false positive rate) | Fraction of the subgroup's *true negatives* that the model flagged. FPR parity is the third leg of the fairness trio (demographic parity, equal opportunity, FPR parity / predictive equality). |
| Status | `ok` if ratio ∈ [0.8, 1.2]; `flag_rate_high`/`flag_rate_low` outside; `unstable` if n < 30. |

---

## Why a **global** threshold, not per-subgroup thresholds

The choice between a global threshold and per-subgroup thresholds is the central design decision in this audit.

**If** each subgroup used its own 90th-percentile threshold, every subgroup's flag rate would be ~10% *by construction*. You would never detect disparate impact because the audit would be mechanically blind to it.

**Using the global threshold** preserves the disparate impact signal: if a subgroup has a higher fraction of risk-driver-positive members, more of that subgroup ends up above the global threshold. The audit reports that differential explicitly as `flag_ratio_vs_overall`.

What the audit does *not* do:

- It does **not** silently adjust the threshold per-subgroup to equalise flag rates. That would be masking, not fixing.
- It does **not** automatically drop features that correlate with subgroup membership. That decision requires human review — some correlations are legitimate predictors (performance band correlates with grade), others are proxy-driven.

The output is **diagnostic, not remedial**. When a subgroup fires `flag_rate_high`, a human investigates whether the driver is a legitimate signal, a proxy for a protected attribute, or a data quality issue.

---

## Measured fairness metrics — synthetic data

Source: `artifacts/fairness.csv`. These numbers describe the model's behaviour on the synthetic test set — they are illustrative of the audit pipeline, not of any real workforce.

### By `GRADE_BAND`

| Grade | n | AUC | Precision | Recall (TPR) | FPR | F1 | Flag rate | Flag ratio | Status |
|-------|--:|----:|----------:|-------------:|----:|---:|----------:|-----------:|--------|
| Analyst | 3,438[^n] | 0.599 | 0.145 | 0.211 | 0.092 | 0.172 | 10.0% | 1.00 | **ok** |
| Leadership | 392 | 0.671 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0% | 0.00 | **flag_rate_low** |
| Mid | 1,864 | 0.554 | 0.138 | 0.074 | 0.028 | 0.096 | 3.1% | 0.31 | **flag_rate_low** |
| Officer | 2,190 | 0.583 | 0.122 | 0.294 | 0.167 | 0.172 | 17.6% | 1.76 | **flag_rate_high** |

Leadership AUC of 0.671 reflects within-subgroup ranking quality (threshold-independent); the 0% flag rate is because the synthetic generator's Leadership logit shift (−0.3) suppresses scores enough that no Leadership employee clears the global 90th-percentile threshold — the model ranks them correctly but never flags any at this cutpoint.

[^n]: v1 Analyst n = 3,438; v2 Analyst n = 3,500 (`artifacts/fairness_v2.csv`). Both runs use `random_state: 42`, but the v2 generator (`autocorr_alpha = 0.8`) produces correlated attrition draws instead of i.i.d. ones. That changes *which* employees resign in *which* month, which changes the active-employee population that lands in the test window, which changes each subgroup's row count. The difference is a side-effect of the DGP change, not a bug.

Leadership at 0% flag rate and Officer at 1.76× overall are both flagged. The synthetic generator's `GRADE` logit shifts `{Leadership: −0.3, Officer: +0.2}` are directly driving this — the audit is correctly surfacing a by-construction disparity. The FPR column tells the same story more sharply: Officer's FPR of 16.7% is ~5.9× Mid's (2.8%) and ~1.8× Analyst's (9.2%). That is a material predictive-parity gap — not a calibration gap, but a flag-rate gap across the *non-resigners* in each grade band.

### By `TENURE_BAND`

| Tenure | n | AUC | Precision | Recall (TPR) | FPR | F1 | Flag rate | Flag ratio | Status |
|--------|--:|----:|----------:|-------------:|----:|---:|----------:|-----------:|--------|
| <1y | 252 | 0.638 | 0.231 | 0.417 | 0.231 | 0.297 | 25.8% | 2.58 | **flag_rate_high** |
| 1-3y | 744 | 0.632 | 0.144 | 0.333 | 0.146 | 0.201 | 15.9% | 1.58 | **flag_rate_high** |
| 3-7y | 1,720 | 0.537 | 0.100 | 0.189 | 0.130 | 0.131 | 13.4% | 1.34 | **flag_rate_high** |
| 7-15y | 3,370 | 0.577 | 0.153 | 0.170 | 0.074 | 0.161 | 8.1% | 0.81 | **ok** |
| 15y+ | 1,798 | 0.586 | 0.078 | 0.108 | 0.055 | 0.091 | 5.7% | 0.57 | **flag_rate_low** |

Short-tenure employees are flagged 1.58–2.58× the overall rate. This matches the synthetic generator's U-shaped tenure logit (`< 2y: +0.4`, `> 15y: −0.3`). On real data this would trigger feature-audit questions: is tenure-band a legitimate signal (new joiners have genuinely higher departure rates — churn is highest in the first 2 years in most workforces) or a proxy (short tenure correlates with age, which may be a protected attribute)? The FPR spread (5.5% for 15y+ up to 23.1% for <1y) confirms the same disparity on non-resigners: a false positive in the <1y bucket is over 4× more likely than in the 15y+ bucket.

### By `GENDER`

| Gender | n | AUC | Precision | Recall (TPR) | FPR | F1 | Flag rate | Flag ratio | Status |
|--------|--:|----:|----------:|-------------:|----:|---:|----------:|-----------:|--------|
| F | 4,546 | 0.587 | 0.139 | 0.214 | 0.099 | 0.169 | 10.7% | 1.07 | **ok** |
| M | 3,338 | 0.591 | 0.123 | 0.175 | 0.084 | 0.144 | 9.0% | 0.90 | **ok** |

Both within ±10% of parity on flag rate, and the FPR gap (F 9.9% vs M 8.4%) is 0.015 absolute — about 18% relative. Gender is not an injected driver in the synthetic generator, so this is expected and reassuring as an audit sanity check — the pipeline does not produce large gender-based flag-rate or FPR differentials when the data-generating process doesn't encode them.

---

## The three standard fairness metrics, spelled out

The audit's `flag_rate` and `flag_ratio_vs_overall` correspond to **demographic parity** — the per-subgroup share of flags.

Two other standard fairness metrics can be computed from the same scored frame plus labels:

### Equal opportunity (TPR parity)

```
TPR_subgroup = TP_subgroup / (TP_subgroup + FN_subgroup)
```

Measures: of the true positives in subgroup X, what fraction did we flag? Equal opportunity = equal TPR across subgroups. Read from the `recall` column above:

- GRADE_BAND: recall ranges 0.00 (Leadership) to 0.29 (Officer) — large gap, driven by Leadership's 0 flags.
- TENURE_BAND: recall ranges 0.11 (15y+) to 0.42 (<1y) — short-tenure employees are caught more readily.
- GENDER: recall 0.21 (F) vs 0.18 (M) — within 3 points, small gap.

### False positive rate parity (predictive equality)

```
FPR_subgroup = FP_subgroup / (FP_subgroup + TN_subgroup)
```

Computed by `src/hds/modeling/fairness.py` (see the `fpr` column in `subgroup_metrics`) and persisted in the `fpr` column of `artifacts/fairness.csv`. Regenerate with `py scripts/regenerate_fairness.py`.

On the synthetic test set:

| Subgroup axis | FPR range | Largest gap | Gap interpretation |
|---------------|-----------|-------------|---------------------|
| GRADE_BAND | 0.000 (Leadership) – 0.167 (Officer) | 0.167 absolute | Officer non-resigners are flagged at ~5.9× the Mid-grade rate; Leadership's 0 FPR is a knock-on of the 0 flag rate. |
| TENURE_BAND | 0.055 (15y+) – 0.231 (<1y) | 0.176 absolute | A <1y non-resigner is over 4× more likely to be flagged than a 15y+ non-resigner. Matches the generator's tenure logit. |
| GENDER | 0.084 (M) – 0.099 (F) | 0.015 absolute | Within 18% relative — the "no injected gender signal" expectation holds. |

In an HR system, an FPR gap means that non-resigning members of the over-flagged subgroup are more likely to be contacted about retention. That is a concrete procedural-fairness cost (time spent in a retention conversation they did not need) that is invisible from the flag-rate or precision columns alone. The audit surfaces that gap; the remediation decision (feature-audit, threshold adjustment, or no-op because the FPR difference reflects genuine base-rate differences) stays with the governance review.

---

## Status code semantics

The `status` column is not a pass/fail verdict. It is a triage signal:

| Status | Action |
|--------|--------|
| `ok` | No immediate action. |
| `flag_rate_high` | Investigate: is the driver legitimate (a real risk signal in this subgroup) or proxy-driven (a model input that correlates with protected attributes)? |
| `flag_rate_low` | Investigate: is the model failing to detect real risk in this subgroup (false negatives that will resign anyway)? Or is the base rate genuinely lower? |
| `unstable` | Subgroup too small for reliable metrics (n < 30). Exclude from leadership reporting. |

---

## Mitigation strategy (hypothetical — not invoked here)

When a subgroup fires `flag_rate_high`, the response is a feature audit, not a threshold adjustment:

1. Compute SHAP contribution breakdown **within** the flagged subgroup. Which features are driving the flag?
2. Correlate those features with the subgroup indicator. Strongly correlated features are proxies; loosely correlated features are legitimate.
3. If the driver is a proxy:
   - Option A — drop the proxy feature.
   - Option B — reweight the loss to penalise subgroup disparity (requires a fairness-aware training loop, not currently built).
   - Option C — post-hoc threshold adjustment (explicit, documented, and governance-approved — **not** silently applied).
4. If the driver is legitimate — document it, review with compliance, proceed.

**None of this is automatic.** The audit surfaces the disparity; humans decide what to do.

---

## Mitigation pathway

### Why these disparities exist

The FPR disparities (Officer ≫ Mid on GRADE_BAND; <1y ≫ 15y+ on TENURE_BAND) are not accidents of the fit — they are by-construction. The synthetic generator deliberately injects grade- and tenure-correlated attrition: a `GRADE` logit shift `{Leadership: −0.3, Officer: +0.2}` and a U-shaped tenure logit (`<2y: +0.4`, `>15y: −0.3`). The model is doing its job: it recovers signal that the data-generating process wrote in. The audit's role is to make that recovery visible, not to pretend it isn't happening.

### What mitigation would look like in real deployment

On a real (non-synthetic) deployment, the mitigation stack would be:

- **(a) Calibrate flags per grade / tenure band.** Isotonic regression per subgroup so that a `SCORE = 0.60` in the Officer band maps to the same empirical resignation probability as a `SCORE = 0.60` in the Mid band. This is a calibration adjustment, not a threshold shift — the global flag-rate threshold stays intact, but each subgroup's flags are better-aligned with ground-truth risk. Done explicitly, logged, and governance-approved.
- **(b) Audit downstream HRBP actions for disparate outcomes.** The `fpr` gap measures who the *model* flags disproportionately. The downstream question is who the *HRBP* then contacts, which intervention they assign, and what the retention outcome is. The intervention ledger (`hds.serving.intervention_log`) records per-employee outcomes. Linking it back to subgroup fairness metrics would require joining ledger rows with demographic data — this monitoring path is scoped but not currently built.
- **(c) Constrained optimisation at training time.** If `fpr` parity is a hard requirement, re-train the model under a fairness-aware objective — e.g. a penalty on subgroup FPR gaps (Zafar et al.), adversarial de-biasing of the subgroup indicator, or a reduction-to-classification approach (Agarwal et al.'s `fairlearn`). This changes the ranking, so the AUC / capacity-curve economics have to be re-audited afterwards. Not currently wired.

### The synthetic-data constraint

On synthetic data you cannot know which disparities are real signal versus spurious artefacts of the generator. Officer's elevated FPR might, on real data, be a legitimate consequence of genuinely higher Officer-grade attrition, *or* it might be a proxy encoding for an underlying protected attribute that happens to correlate with grade. The generator tells us which it is here (legitimate: grade is a deliberate attrition-logit input), but that visibility disappears the moment you switch to real data. That is the honest reason the audit stops at **diagnostic** — silent remediation on synthetic data would be learning the wrong lesson for deployment.

---

## Summary

The audit reports demographic parity via flag_rate, equal opportunity via recall, FPR parity via the persisted `fpr` column, and subgroup AUC for ranking quality. The global threshold is the key design choice — per-subgroup quantiles would mask disparate impact mechanically. On synthetic data the audit correctly surfaces the by-construction grade and tenure disparities injected by the generator (Officer FPR is ~5.9× Mid's; the <1y tenure band has FPR 0.231 vs 0.055 for 15y+), and correctly shows near-parity on gender (F 9.9% vs M 8.4%, a 0.015-absolute gap) where the generator does not inject any signal. Status codes are triage signals, not pass/fail verdicts — when a subgroup fires `flag_rate_high`, the next step is a feature audit, not a silent threshold adjustment.
