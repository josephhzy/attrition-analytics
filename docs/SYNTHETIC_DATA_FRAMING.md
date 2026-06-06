# Synthetic Data Framing

> **Bottom line:** Any AUC, precision, or dollar figure reported in this repository is a measurement of how well the model recovers signal that the synthetic data generator deliberately injected. It is not evidence of real-world predictive lift.

This document spells out exactly what the synthetic data injects, why that makes the reported metrics partly tautological, what a real-data validation would look like, and the concrete next step.

---

## 1. What signal is deliberately injected

The generator lives in `src/hds/data/synthetic.py`. At each monthly snapshot it computes a per-employee logit and samples a resignation event with `p = sigmoid(logit)`. The logit is a hand-tuned linear combination of the following drivers:

| Driver | Source column | Effect on logit |
|--------|---------------|-----------------|
| Sick-leave acceleration | `(SICK_LEAVE_3M / SICK_LEAVE_6M) − 0.5` | `× +3.5` — recent sick-leave share above baseline raises risk |
| Training decline | `0.5 − (TRAINING_HRS_3M / TRAINING_HRS_6M)` | `× +2.5` — falling recent training raises risk |
| Grade | `GRADE ∈ {Leadership, Mid, Analyst, Officer}` | `{−0.3, −0.1, +0.1, +0.2}` — junior grades slightly higher |
| Tenure | `EMP_LENGTH_YRS < 2` / `> 15` | `+0.4` / `−0.3` — U-shaped |
| Performance band | `(3 − PERF_BAND) × 0.15` | `× 1.5` — lower performance raises risk |
| Internal job apps | `INTERNAL_JOB_APPS_6M` | `× 2.0` — each application adds measurable risk |
| Baseline | `log(monthly_rate / (1 − monthly_rate))` | constant — calibrates the ~7% 3-month-forward base rate |

**What this means for our metrics:**

- A model that latches onto `SICK_LEAVE_3M / SICK_LEAVE_6M`, `TRAINING_HRS_3M / TRAINING_HRS_6M`, `PERF_BAND`, and `INTERNAL_JOB_APPS_6M` will achieve above-random AUC *by construction*.
- The observed 0.59 AUC (LogReg) is roughly what you would expect from a linear model fitted to a noisy linear generator — it is confirming the generator works, not that the pipeline has learned a transferable pattern.
- **Features the generator ignores (e.g. everything in `intranet`, most peer-comparison features, most network features) contribute essentially zero real signal.** Any predictive value the model extracts from those comes from correlations between the ignored features and the injected drivers.

---

## 2. Why AUC on this data is a measurement of fit to injection

The key property of synthetic data is that the data-generating process is exactly known. Three consequences:

**(a) Signal floor is a known quantity.** A model with access to the six injected drivers and no noise can in principle reproduce the logit exactly. The observed 0.59 AUC is therefore an upper-bound proxy for how much of the injected signal the feature pipeline + model have actually captured — with a lot of slack due to noise in the ~7% base rate and the fact that many snapshots are drawn per employee.

**(b) Any ranking improvement comes from recovering injection, not from learning new information.** A gradient booster that beats LogReg by 0.005 AUC on this data is recovering nonlinear combinations of the same injected drivers slightly better. It is not uncovering features the generator did not put in.

**(c) External generalisation is undefined.** Nothing in the synthetic generator is calibrated against a real population. The 3.5× coefficient on sick-leave momentum is a number we picked to produce "a modest AUC"; the real-world coefficient could be 0.1 or 10. The *pipeline* is transferable; the *coefficients* and *metrics* are not.

The standard objection — *"Any AUC on synthetic data is tautological"* — is correct in the strong sense: we are measuring our fit to our own injection. It is partly wrong only in a narrow sense: the pipeline's correctness, numerical stability, and end-to-end composability *are* testable on synthetic data, and that is what the reported metrics genuinely verify.

---

## 2b. Why the AUC ceiling on this generator is ~0.60, not ~0.75

The reported 0.59 AUC looks low if you expect an HR attrition benchmark to land in the 0.70s. It does not because the *synthetic generator itself* has a ceiling near 0.60, not because the pipeline is leaving signal on the table. Diagnosis:

**Oracle AUC (access to the true per-month logit) is 0.606.** A model with perfect knowledge of the generator's own risk formula achieves only 0.606 AUC on the 3-month LABEL. The pipeline's 0.590 AUC is therefore within ~0.016 of the theoretical Bayes-optimal ceiling for this generator — the pipeline has recovered most of the recoverable signal.

**Why the oracle is so close to 0.5.** The generator's transient drivers (`SICK_LEAVE_3M`, `TRAINING_HRS_3M`, `INTERNAL_JOB_APPS_6M`) are **resampled independently every month** — their month-to-month autocorrelation is effectively zero (measured: corr = −0.006 for `SICK_LEAVE_3M`). But the `LABEL` is a 3-month forward window. So month-*t*'s features only predict month-*t*'s Bernoulli resignation draw; the months-*t+1* and *t+2* draws that also contribute to `LABEL` are driven by freshly-sampled features the model cannot see.

The signal split is visible if you decompose:

| Logit component | std of contribution | Single-feature AUC on LABEL |
|-----------------|--------------------:|----------------------------:|
| Stable drivers (grade + tenure + perf_band) | 0.30 | 0.553 |
| Transient drivers (sick_ratio + training_ratio + job_apps) | 1.11 | 0.596 |

Most of the logit variance is in the transient drivers, but those drivers do not persist across months, so their power to predict a 3-month forward label is bounded. On a real workforce — where someone who had high sick leave last month probably also has high sick leave this month — this ceiling would be higher.

**What this means for the reported number.**

- The 0.59 AUC is **not** evidence that the pipeline is weak. It is evidence that the pipeline nearly hits the oracle ceiling the v1 generator exposes.
- Restructuring the generator to give transient drivers realistic month-over-month persistence (e.g. an AR(1) latent per employee, or persistent categorical "tilts" like "stressed / exploring") raises the oracle ceiling materially and gives the pipeline more room to demonstrate lift. **See § 2c below for the v2 generator and the measured lift.** The v1 numbers above ship intact so the two configurations are directly comparable.
- The IBM HR Analytics real-data benchmark below is the right place to get a less-ceiling-bound AUC number. On panel HR data the ceiling is typically in the 0.70–0.80 range.

---

## 2c. v2 generator — month-to-month persistence on transient drivers

**The design.** `src/hds/data/synthetic.py` exposes an `autocorr_alpha` parameter (wired through `configs/model.yaml` → `synthetic.autocorr_alpha`). When ``autocorr_alpha > 0``, each employee carries five Gaussian AR(1) latents — one for each of `SICK_LEAVE_3M`, `SICK_LEAVE_6M` increment, `TRAINING_HRS_3M`, `TRAINING_HRS_6M` increment, and `INTERNAL_JOB_APPS_6M`. The update rule per month is

```
z_t = alpha * z_{t-1} + sqrt(1 - alpha^2) * eps_t,   eps_t ~ N(0, 1)
```

and `z_t` is mapped back to the original marginal via a normal-to-gamma (or normal-to-Poisson) copula: `gamma.ppf(norm.cdf(z_t), shape, scale)`. The 6M-increment latent is additionally anti-correlated with the 3M latent (coupling 0.5, so `z_inc_adj = -0.5 * z_3m + sqrt(0.75) * z_inc`) so that the ratio `SICK_LEAVE_3M / SICK_LEAVE_6M` carries real cross-employee variation and inherits the persistence — without that coupling, fresh i.i.d. increments would wash out the ratio even while the 3M level persisted.

**Default in production config.** `configs/model.yaml` sets `synthetic.autocorr_alpha: 0.8`. The pydantic default in `Config()` stays at `0.0`, so existing unit tests that construct `Config` directly keep v1 semantics. Only a yaml-loaded run produces the v2 distribution.

**What alpha = 0.8 buys.**

| Measurement | v1 (alpha = 0) | v2 (alpha = 0.8) |
|-------------|---------------:|-----------------:|
| `SICK_LEAVE_3M` lag-1 autocorrelation | −0.005 | 0.77 |
| `TRAINING_HRS_3M` lag-1 autocorrelation | −0.006 | 0.77 |
| `SICK_LEAVE_3M / SICK_LEAVE_6M` ratio lag-1 | −0.006 | 0.78 |
| Oracle AUC (perfect logit) on 3-month LABEL | 0.606 | 0.747 |
| LogReg AUC on the same test split | 0.590 | 0.738 |
| Gap (LogReg → oracle) | 0.016 | 0.009 |
| Precision @ top-10% (LogReg) | 0.124 | 0.220 |
| Lift @ top-10% (LogReg) | 1.85 | 3.28 |
| Brier (LogReg) | 0.240 | 0.197 |
| Net value @ 10% capacity (LogReg, default $-assumptions) | $669,300 | $1,208,700 |

The pipeline tracks the ceiling on both versions (within ~0.016 on v1, within ~0.009 on v2). v2 does *not* change which features the pipeline uses, how it splits time, how fairness is audited, or how reason codes are produced — it only changes how the data-generating process produces transient signals, which lifts the Bayes-optimal ceiling the pipeline is being measured against.

**What v2 is *not*.**

- v2 is **not** evidence of real-world predictive lift. The coefficients, marginals, persistence level (alpha = 0.8), and anti-correlation (0.5) are hand-picked numbers. Real HR data has autocorrelation on some drivers and not others; v2 applies a uniform alpha to all three transient drivers.
- v2 is **not** a replacement for IBM HR Analytics validation. Synthetic data with persistence is still synthetic data. § 4 below — the real-data benchmark — is still the canonical next step.
- v2 is **not** silently applied to the v1 artefacts. `artifacts/compare_estimators.csv`, `artifacts/fairness.csv`, `artifacts/capacity_curve.csv`, and the v1 figures in the README are unchanged. v2 numbers live in `artifacts/*_v2.*` alongside them. Any reviewer can diff the two.

**What v2 is.**

- Evidence that the v1 AUC ≈ 0.60 is a data-generating-process artefact, not a pipeline limitation. The same pipeline recovers 0.74 AUC on a DGP where transient drivers persist realistically.
- A tunable knob. The `autocorr_alpha` parameter is documented, config-driven, and has a sensible default for both test code (0.0 preserves v1 behaviour) and production runs (0.8 in `configs/model.yaml`).
- A credible midpoint between "this pipeline only works because the DGP is rigged" and "we've validated on real HR data". The real-data claim still requires § 4.

---

## 3. What a real-data validation would look like

A real validation requires three things this repository does not yet have:

1. **A labelled real HR dataset.** Employees, monthly snapshots, resignation outcomes. With realistic distributional shifts — grade, tenure, compensation distributions that do not come from a hand-tuned `numpy.random.gamma`.
2. **An honest train / OOT split on real time.** Train on 2022, test on 2023, where the 2023 distribution genuinely differs from 2022 (macroeconomic conditions, hiring freezes, industry events).
3. **Outcome-tracked interventions, or a matched control group.** The capacity curve's "attrition cost avoided" term requires a counterfactual — *what would have happened if we had not intervened?* On synthetic data we fake this with a 25% intervention success rate. On real data, either the intervention ledger produces a natural experiment over time (some employees were flagged-and-contacted, some were flagged-and-not-contacted-because-of-capacity), or a propensity-matched control arm is built.

Without all three, the dollar figure in the capacity curve is a configurable illustration.

---

## 4. Proposed next step — IBM HR Analytics (Kaggle)

The cleanest public dataset for a first external validation:

- **Dataset:** [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset).
- **Shape:** 1,470 rows, 35 columns, binary `Attrition` label.
- **Limitations of this dataset:** (a) cross-sectional, not panel — only one snapshot per employee, so momentum features collapse; (b) IBM-synthesised, not actual IBM data; (c) class imbalance is 16% on the IBM set vs ~7% on ours. Still: distributions come from a different generator than ours, so a pipeline that generalises will show it.
- **What we would report:**
  - Out-of-the-box AUC from this pipeline on the IBM test split.
  - The AUC gap between the on-synthetic result (0.59) and the on-IBM result. If the pipeline is only recovering injected signal, the IBM number should be near random.
  - Feature importances on IBM vs on synthetic — to check whether the same feature families drive both.
  - A revised "Synthetic Benchmark Results" table with the IBM column appended.

**Status:** Documented, not yet executed. Running this requires downloading the IBM dataset, adapting the panel-oriented feature pipeline to a cross-sectional frame (drop momentum and rolling families, keep peer-compare / ratios / raw attributes), retraining, and writing `experiments/IBM_BENCHMARK.md`.

Running this benchmark would directly answer the "what's the AUC on real data?" question.

---

## 5. Framing notes

- **Do not overstate.** The data is synthetic; the engineering patterns — leakage-safe CV, reason-code suppression, PSI drift monitoring — are designed with production constraints in mind. The generator's injection set is documented above, and the IBM benchmark in § 4 is the path to an honest real-data number.
- **Do not quote the synthetic AUC as a performance claim.** Quote it only as evidence that the pipeline converges on the injected signal.
- **Lead with what the synthetic data lets us show and what it does not** — the can/cannot banner in the README is written precisely for this.
- **The capacity curve, the intervention ledger, the global-threshold fairness audit, and the protected-attribute screening are all design artefacts that exist and work on synthetic data in exactly the same way they would on real data.** These are the reviewable parts.
