# Attrition Analytics

**Employee Attrition Decision Support — pipeline, governance, and capacity-based evaluation**

> A monthly decision-support system that ranks employees by resignation risk, explains each flag in plain English, and suggests an intervention category — wrapped in a governance layer (protected-attribute screening, fairness audits, an intervention ledger) and a capacity-based evaluation that translates model quality into HRBP review hours and dollars. It runs on synthetic data by design (see below).

---

## What This Benchmark Can and Cannot Demonstrate

**This project runs entirely on synthetic data.** Any AUC, precision, or dollar figure below is a measurement of how well the model recovers signal that the synthetic generator deliberately injected — it is not evidence of real predictive lift. Read this section before quoting any number.

**Scope:** Singapore data only (`configs/model.yaml` sets `COUNTRY: SG`). Multi-country generation is a documented next step.

| Category | This repo demonstrates | This repo does NOT demonstrate |
|----------|------------------------|-------------------------------|
| **Engineering** | Feature engineering pipeline, leakage-safe splits, SHAP dispatch, serving layer, intervention ledger, PSI drift, fairness auditing scaffolding | |
| **Methodology** | Capacity-based evaluation (hours and dollars), quarterly revalidation loop design, protected-attribute screening, percentile thresholding, contact suppression | |
| **Performance** | Pipeline correctness (it converges on injected signal) | Generalisation to real HR data, real predictive lift, real cost savings |
| **Metrics** | How metrics are computed and reported | Representative AUC / precision / net value on a real population |

Concrete framing:
- **Synthetic AUC = fit to injection, not predictive power.** See [`docs/SYNTHETIC_DATA_FRAMING.md`](docs/SYNTHETIC_DATA_FRAMING.md).
- **Real-data validation is pending.** The next step is an external benchmark on the IBM HR Analytics Kaggle dataset (1,470 rows). Documented but not yet executed.
- **Every dollar figure below depends on configurable assumptions.** See [`evaluation/NET_VALUE_ASSUMPTIONS.md`](evaluation/NET_VALUE_ASSUMPTIONS.md).

---

## Key Components

Four components distinguish this project from a baseline ML pipeline:

### 1. Capacity-based evaluation — not AUC-based
The capacity curve translates classification metrics into HRBP review-hours and net dollar value at 2% / 5% / 10% / 15% / 20% review capacity. The peak net-value point on the capacity curve is the deployment signal for a CHRO, not where ROC AUC is highest. See [`evaluation/CAPACITY_CURVE.md`](evaluation/CAPACITY_CURVE.md).

### 2. Intervention ledger with a closed feedback loop
Every flag produces a ledger entry with four lifecycle statuses (`open`, `in_progress`, `closed_retained`, `closed_resigned`). Retention-rate summaries only count *closed* cases — open cases cannot be used to inflate the metric. A 100-seed stochastic simulation of a 50-flag quarter (`python scripts/loop_simulation.py`) lands at retained = 30.0 ± 3.2, resigned = 11.8 ± 2.7, still-open = 8.2 ± 2.3, per-batch net value = $217,800 ± $24,119 (50-flag batch, ~30 observed retentions as base — different formula and different scale from the $669,300 capacity-curve figure below; see loop_simulation.py lines 164-175). The ± uncertainty is sampling variance of a hypothesized multinomial, not a confidence interval on real intervention efficacy — on any single quarter you cannot separate "this intervention works" from "this intervention happened to work." See [`evaluation/LOOP_SIMULATION.md`](evaluation/LOOP_SIMULATION.md) for the full walkthrough.

### 3. Protected-attribute screening in the serving layer, plus global-threshold fairness audits
Gender, marital status, birth year, and generation are blocked from ever appearing in SHAP reason codes via an explicit `_SUPPRESSED_IN_REASONS` set — a governance control, not a cosmetic filter. Fairness audits use a global threshold rather than per-subgroup percentiles, so disparate impact cannot be hidden by subgroup-specific cutoffs. See [`governance/PROTECTED_ATTRIBUTES.md`](governance/PROTECTED_ATTRIBUTES.md) and [`governance/FAIRNESS_AUDIT.md`](governance/FAIRNESS_AUDIT.md) — the latter includes a "Mitigation pathway" section (per-subgroup calibration, downstream-action audit, constrained optimisation) and states the synthetic-data constraint explicitly.

### 4. Why Logistic Regression is the default
The 7-model sweep runs LogReg against LightGBM, HistGBM, Random Forest, Balanced RF, RUSBoost, and calibrated LogReg. On synthetic data the gap to LightGBM is about 0.005 AUC. For a decision-support system where every flag produces an auditable reason code, interpretability outweighs that gap. Numbers and argument in [`evaluation/MODEL_COMPARISON.md`](evaluation/MODEL_COMPARISON.md).

---

## Synthetic Benchmark Results

Not real-world predictions. These numbers measure how well each estimator recovers the signal the synthetic generator injected. v1 generator (no autocorrelation) results are below; v2 generator results follow in the next section.

From `artifacts/compare_estimators.csv`:

**v1 generator results (autocorr_alpha=0) — oracle AUC ceiling ~0.606:**

| Estimator | ROC AUC | Brier | Precision @ top-10% | Lift @ top-10% |
|-----------|--------:|------:|--------------------:|---------------:|
| LightGBM | 0.595 | 0.146 | 0.124 | 1.85 |
| **LogReg (default)** | 0.590 | 0.240 | 0.124 | 1.85 |
| LogReg + isotonic calibration | 0.589 | 0.062 | 0.121 | 1.81 |
| HistGradientBoosting | 0.582 | 0.199 | 0.117 | 1.73 |
| BalancedRandomForest | 0.578 | 0.246 | 0.127 | 1.88 |
| RandomForest | 0.573 | 0.063 | 0.122 | 1.81 |
| RUSBoost | 0.564 | 0.326 | 0.000 | 0.00 |

> **Why precision differs between tables:** precision figures above are from a fresh re-fit in the estimator sweep (`compare_estimators`), which uses StandardScaler → model without feature selection. The capacity curve and $669K headline use the persisted production-pipeline scores (`artifacts/test_scored.parquet`), which add a SelectFromModel step backed by a random forest — yielding a modestly different feature set and a higher precision (0.133 vs 0.124) at 10% capacity. Both pipelines use the same hyperparameters and training split.

**Gap between LogReg and the best tree (LightGBM): 0.005 AUC** (single-run point estimates on this fixed test split; no cross-seed confidence interval is shipped — LogReg and LightGBM are deterministic under fixed training data, so a cross-seed std on them is structurally 0). This is the number that justifies the LogReg default — we trade 0.005 AUC for exact SHAP LinearExplainer, coefficient-level auditability, and Brier 0.24 that can be pulled to 0.06 with isotonic calibration.

**Why 0.59 and not 0.75?** The synthetic generator itself caps AUC near 0.60. Oracle AUC (the AUC achievable with perfect access to the generator's true risk formula — a theoretical upper bound) measures at 0.606 — the pipeline sits within ~0.016 of the theoretical ceiling. The cap is caused by the generator resampling transient drivers (`SICK_LEAVE_3M`, `TRAINING_HRS_3M`, `INTERNAL_JOB_APPS_6M`) independently every month: lag-1 autocorrelation of `SICK_LEAVE_3M` is −0.006. A month-0 feature therefore only predicts the month-0 Bernoulli draw, not the months-1 and -2 draws that also contribute to the 3-month LABEL. On real workforce data, where behavioural signals persist, the AUC ceiling is higher. See [`docs/SYNTHETIC_DATA_FRAMING.md`](docs/SYNTHETIC_DATA_FRAMING.md) § 2b for the full decomposition.

See [`evaluation/MODEL_COMPARISON.md`](evaluation/MODEL_COMPARISON.md) for the full argument.

## v2 Synthetic Generator Results (autocorrelation on transient drivers)

**Production default (`configs/model.yaml`): v2 (`autocorr_alpha=0.8`). v1 numbers are retained for comparison only.**

The v1 ceiling is a data-generating-process artefact, not a pipeline limitation. `src/hds/data/synthetic.py` exposes an `autocorr_alpha` parameter (wired through `configs/model.yaml` → `synthetic.autocorr_alpha`) that gives each employee a Gaussian AR(1) latent per transient driver, mapped back to the original gamma / Poisson marginal via a normal copula. v2 runs use `alpha = 0.8`. The v1 data (`autocorr_alpha = 0`) is retained unchanged; v2 lives alongside it in `artifacts/*_v2.*`.

**Autocorrelation check (v1 vs v2, same seed=42):**

| Transient driver | v1 lag-1 autocorr | v2 lag-1 autocorr |
|------------------|------------------:|------------------:|
| `SICK_LEAVE_3M` | −0.005 | 0.77 |
| `TRAINING_HRS_3M` | −0.006 | 0.77 |
| `SICK_LEAVE_3M / SICK_LEAVE_6M` (ratio) | −0.006 | 0.78 |

**Oracle AUC lifts from 0.606 → 0.747.** A model with perfect access to the v2 per-month logit recovers 0.747 AUC on the 3-month forward label, up from 0.606 on v1. The ceiling moved because month-*t* features now carry real information about the months-*t+1* and *t+2* Bernoulli draws.

**v2 model metrics (same LogReg pipeline, same config, same split logic — v2 test set is 7,920 person-months vs v1's 7,884; see FAIRNESS_AUDIT.md footnote):**

| Estimator | v1 ROC AUC | **v2 ROC AUC** | v1 Brier | **v2 Brier** | v1 Prec@10% | **v2 Prec@10%** | v1 Lift@10% | **v2 Lift@10%** |
|-----------|-----------:|--------------:|---------:|------------:|------------:|----------------:|------------:|----------------:|
| **LogReg (default)** | 0.590 | **0.738** | 0.240 | **0.197** | 0.124 | **0.220** | 1.85 | **3.28** |
| LogReg + isotonic | 0.589 | 0.738 | 0.062 | 0.058 | 0.121 | 0.222 | 1.81 | 3.32 |
| BalancedRandomForest | 0.578 | 0.727 | 0.246 | 0.200 | 0.127 | 0.222 | 1.88 | 3.32 |
| HistGradientBoosting | 0.582 | 0.720 | 0.199 | 0.150 | 0.117 | 0.212 | 1.73 | 3.17 |
| RandomForest | 0.573 | 0.716 | 0.063 | 0.059 | 0.122 | 0.214 | 1.81 | 3.19 |
| LightGBM | 0.595 | 0.716 | 0.146 | 0.126 | 0.124 | 0.210 | 1.85 | 3.13 |
| RUSBoost | 0.564 | 0.629 | 0.326 | 0.338 | 0.000 | 0.000 | 0.00 | 0.00 |

v2 numbers come from `artifacts/compare_estimators_v2.csv`; v1 sits unchanged in `artifacts/compare_estimators.csv`. The LogReg → oracle gap is ~0.009 AUC on v2 (vs ~0.016 on v1) — the pipeline sits close to the generator's Bayes-optimal ceiling under both configurations, and the v2 ceiling is where a realistic HR panel would put it.

**Capacity curve shifts accordingly.** *(v2 DGP experiment — not a performance claim; v1 remains the canonical benchmark.)* At 10% review capacity the net-value figure moves from v1's $669,300 to v2's $1,208,700 (`artifacts/capacity_curve_v2.csv`). The assumption table in [`evaluation/NET_VALUE_ASSUMPTIONS.md`](evaluation/NET_VALUE_ASSUMPTIONS.md) is unchanged — the extra dollars come from the model catching 177 TPs at top-10% vs v1's 105, not from any assumption retune.

**Scope of the v2 DGP.** The v2 generator is still a toy DGP. Its purpose is to demonstrate that the v1 0.59 AUC reflects the generator's signal ceiling, not a pipeline limitation — the pipeline recovers the recoverable signal on both versions. v2 lifts the oracle ceiling to show what the same pipeline does on a DGP with realistic behavioural persistence. The real-data validation on IBM HR Analytics remains the next step for any honest claim of real-world lift.

---

## System Overview

Built on a synthetic HR dataset (4,000 employees × 18 months, ~6.7% 3-month-forward label rate in the evaluation window (7.5% across all 18 months)), this pipeline demonstrates how Attrition Analytics would score every active employee monthly on resignation risk, explain the drivers behind each flag in plain English, and route the results into an operational workflow: HRBP review queue, contact suppression, intervention logging, and outcome tracking. Every flag produces a review task for a human; the system takes no automated action. The system covers the following stages of the retention analytics lifecycle: leakage-safe time-based splits, 34 engineered features across 5 families, 7-model comparison sweep, SHAP reason codes with protected-attribute screening, capacity-based evaluation, subgroup fairness audits, PSI drift monitoring, and a closed-loop intervention ledger that feeds outcomes back into quarterly revalidation.

---

## System Architecture

```
                     Attrition Analytics System Architecture
 ============================================================================

  Monthly HR Snapshot        Feature Engineering       Model Training
 +------------------+      +------------------+      +-------------------+
 | Employee master  |      | 34 features      |      | 7 estimator       |
 | Leave records    |----->| across 5         |----->| families swept    |
 | Training history |      | families         |      | (LogReg default)  |
 | Salary/comp      |      | (peer compare,   |      | Leakage-safe      |
 | Intranet activity|      |  momentum,       |      | time-based split  |
 | Peer recognition |      |  rolling,        |      | + grouped CV (opt.)|
 +------------------+      |  network, ratios)|      +-------------------+
         |                  +------------------+               |
         v                          |                          v
  Preprocess + Join          Data quality            +-------------------+
  (ID standardise,           profiling               | Evaluation        |
   date cleaning,            (chi², rank-order)      | - AUC + Brier     |
   dedup)                                            | - Precision@k     |
                                                     | - Capacity curve  |
                                                     | - Fairness audit  |
                                                     +-------------------+
                                                              |
                    +----------------------------------------+
                    |                                        |
                    v                                        v
          +-------------------+               +--------------------+
          | Serving           |               | Monitoring         |
          | - Score + flag    |               | - PSI drift        |
          | - SHAP reason     |               | - Monthly perf     |
          |   codes           |               | - Fairness by      |
          | - Intervention    |               |   grade, tenure,   |
          |   suggestions     |               |   gender           |
          | - Contact         |               | - Retrain trigger  |
          |   suppression     |               +--------------------+
          +-------------------+
                    |
                    v
          +-------------------+      +-------------------+
          | HRBP Review       |----->| Intervention      |
          | (human decision)  |      | Ledger            |
          |                   |      | - Action recorded |
          | Flag is a task,   |      | - Outcome tracked |
          | not a verdict     |      | - Fed back into   |
          +-------------------+      |   revalidation     |
                                     +-------------------+
```

---

## Decision Workflow

The system runs on a monthly cadence. Every prediction flows into a human review queue and every action produces a trackable outcome.

```
 ┌──────────────────────┐    ┌──────────────────────┐    ┌──────────────────────┐
 │ 1. Monthly snapshot  │ -> │ 2. Score employees   │ -> │ 3. Rank + threshold  │
 │    ingested          │    │    (risk probability) │    │    (top N% by config)│
 └──────────────────────┘    └──────────────────────┘    └──────────────────────┘
                                                                     │
                                                                     v
 ┌──────────────────────┐    ┌──────────────────────┐    ┌──────────────────────┐
 │ 6. HRBP / manager   │ <- │ 5. Suppress recent   │ <- │ 4. Reason codes +    │
 │    selects           │    │    contacts           │    │    intervention      │
 │    intervention      │    │                      │    │    suggestions       │
 └──────────────────────┘    └──────────────────────┘    └──────────────────────┘
          │
          v
 ┌──────────────────────┐    ┌──────────────────────┐    ┌──────────────────────┐
 │ 7. Intervention      │ -> │ 8. Outcome tracked   │ -> │ 9. Monthly drift +   │
 │    logged in ledger  │    │    (retained /        │    │    performance       │
 │                      │    │     resigned)         │    │    review            │
 └──────────────────────┘    └──────────────────────┘    └──────────────────────┘
```

The ledger closes the loop: every flag produces an action record, every action produces an outcome, and every outcome flows back into the quarterly review of model performance.

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/josephhzy/attrition-analytics.git
cd attrition-analytics
python -m venv .venv && source .venv/bin/activate  # Unix; on Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[all]"
```

> **Optional extras:** `hds compare` runs all 7 estimators only with `.[all]`.
> A bare `pip install -e .` silently skips LightGBM (`[gbm]`) and the
> imbalance-aware ensembles (`[imbalanced]`) — the command exits 0 but the
> output table has 4 rows, not 7.

```bash
# 2. Run the full pipeline on synthetic data
hds demo

# 3. Score a single snapshot with reason codes  (requires model from step 2)
hds predict --asof 2024-06-01

# 4. Compare 7 estimator families side by side
hds compare

# 5. Print saved monthly performance and fairness tables
hds report

# 6. Launch the role-based dashboard
streamlit run dashboard/app.py
```

A full run on the default synthetic dataset takes a couple of minutes on a laptop.

---

## Feature Engineering

Five feature families produce 34 features, each tied to a known attrition signal pattern. See [`features/FEATURE_SCOPE.md`](features/FEATURE_SCOPE.md) for a kept-vs-deferred breakdown with rationale, and [`features/NETWORK_FEATURES.md`](features/NETWORK_FEATURES.md) for the synthetic-graph caveat on network features.

| Family | Module | Signal | Example Features |
|--------|--------|--------|-----------------|
| Peer Comparison | `peer_compare.py` | How does this employee compare to peers in the same grade/department? | `salary_vs_peer_mean`, `training_vs_peers`, `sick_leave_vs_peers` |
| Momentum | `momentum.py` | Is behaviour getting better or worse? | `SICK_LEAVE_3M_OVER_SICK_LEAVE_6M`, `TRAINING_HRS_3M_OVER_TRAINING_HRS_6M` (ratio > 0.5 = accelerating; worsening direction differs by metric: high sick-leave momentum is worsening, low training momentum is worsening) |
| Rolling Windows | `rolling.py` | Sustained behavioural shifts over time | `INTRANET_SEARCHES_R3M`, `INTRANET_PAGE_VIEWS_R3M`, `INTRANET_SEARCHES_R6M` |
| Network / Recognition | `network.py` | Social signals from the peer-recognition graph | `NET_RESIGNED_NEIGHBOURS`, `NET_IN_DEGREE_CENTRALITY`, `NET_ACTIVE` |
| HR Ratios | `ratios.py` | Composite indicators | `sick_leave_mix`, `training_per_tenure_year`, `job_seeking_flag` |

---

## Modelling Strategy

The default model is Logistic Regression — chosen for interpretability and operational stability, not because it had the highest AUC. See [`evaluation/MODEL_COMPARISON.md`](evaluation/MODEL_COMPARISON.md) for the measured AUC gap against the alternatives.

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Algorithm | Logistic Regression (default) | Coefficients are directly interpretable. SHAP LinearExplainer is exact. HR and compliance can audit the model. Swappable via config. |
| Imbalance handling | Class weights (balanced) | Handles the ~7% positive-label rate (≈6.7% in the test window) without synthetic oversampling artifacts. |
| Feature selection | SelectFromModel (RF, max 40) | Caps dimensionality for stability. RF importance is less sensitive to multicollinearity than linear-model coefficients, though importance rankings can be unstable across seeds on correlated feature sets (see docs/features.md). |
| Validation | Time-based train / test / out-of-time split | Train precedes test in calendar order; no look-ahead. Default config (`remove_overlap_employees: false`) allows the same employee in both windows in different months — standard for panel data, not look-ahead leakage. A grouped CV splitter is implemented and tested but not wired into the default pipeline. |
| Threshold | Percentile-based (top N%) | "Flag the top 10% each month" keeps workload constant as score distributions drift. Not a fixed probability cutoff. |

**Model comparison:** `hds compare` benchmarks 7 estimator families on the same test set (LightGBM and the two imbalanced-learn models require the `[gbm]` and `[imbalanced]` extras; a base install runs 4 estimators). Results sorted by AUC; includes Brier score, precision, recall, lift, and training time.

---

## Evaluation Framework

The project reports four evaluation views:

| View | What It Answers | Metrics | Doc |
|------|----------------|---------|-----|
| Ranking quality | Can the model separate leavers from stayers? | ROC AUC | [`evaluation/MODEL_COMPARISON.md`](evaluation/MODEL_COMPARISON.md) |
| Operational quality | At top 10% flagged, how accurate are we? | Precision, recall, F1, lift at configurable percentile | `artifacts/threshold_sweep.csv` |
| Calibration | Are the probabilities trustworthy? | Brier score, reliability diagram | [`evaluation/CALIBRATION.md`](evaluation/CALIBRATION.md) |
| Business capacity curve | Given HRBP capacity of 5/10/15%, what's the financial outcome? | TPs captured, review cost, attrition cost avoided, net value | [`evaluation/CAPACITY_CURVE.md`](evaluation/CAPACITY_CURVE.md) |

**Capacity view — v1 generator (`autocorr_alpha: 0.0`), 10% review capacity:**

| Metric | Value |
|--------|-------|
| Employees reviewed | 788 |
| True positives caught | 105 |
| Review cost | $118,200 |
| Attrition cost avoided | $787,500 |
| Net value | $669,300 |

![Capacity curve and marginal net value per extra reviewer](docs/img/capacity_curve.png)

The dollars are only as valid as the inputs. See [`evaluation/NET_VALUE_ASSUMPTIONS.md`](evaluation/NET_VALUE_ASSUMPTIONS.md) for the full assumption table and sensitivity analysis. Reproduce the PNG with `python scripts/make_capacity_curve.py` (requires `artifacts/capacity_curve.csv` — this is the v1 artifact; `hds demo` with the default config writes `artifacts/capacity_curve_v2.csv` instead, which corresponds to the $1.21M figure in the v2 section above).

**Calibration view:** the default LogReg is uncalibrated at the top of its score range — the reliability diagram (below) shows predicted probabilities 0.30–0.64 against observed positive rates of 0.05–0.13, i.e. the model systematically over-predicts. Isotonic calibration pulls Brier from 0.240 to 0.062 at a cost of 0.0006 AUC. Dollar figures use rank-based TP counts at a percentile threshold — not raw probability cutoffs — so calibration does not alter the $669K figure; it matters only for per-employee probability communication (see [`evaluation/CALIBRATION.md`](evaluation/CALIBRATION.md)).

![Reliability diagram — default LogReg on the synthetic test set](docs/img/reliability_diagram.png)

Reproduce with `python scripts/make_reliability_diagram.py` (requires `artifacts/test_scored.parquet` — run `hds demo` or `hds train` first if on a fresh clone).

---

## Stakeholder Dashboard

Three role-based views, built in Streamlit:

| Tab | Audience | What It Shows |
|-----|----------|---------------|
| Leadership | C&B / CHRO | Aggregate risk distribution, flagged count by department and grade, capacity curve (net value by review %), model performance summary |
| HRBP | HR business partners | Flagged employee list (ranked by score), reason codes, intervention suggestions (labelled as decision support, not prescriptive recommendation). |
| Monitoring | Analytics team | Threshold sweep (precision/recall/lift), monthly performance trends, fairness subgroup table, PSI retraining threshold guidance (0.10 warn / 0.25 alert) |

Dashboard screenshots are not included in this repo — run `streamlit run dashboard/app.py` to see the live interface.

---

## Governance & Ethics

The system ships with governance defaults:

- **Human in the loop.** The system never triggers an action on its own — every flag becomes an HRBP review task.
- **Supportive interventions only.** Risk scores are for stay conversations, compensation review, and career development — not disciplinary, pay, or promotion decisions.
- **Protected attributes screened from reason codes.** Gender, marital status, and birth cohort are available for fairness monitoring but never appear in plain-English reason strings given to line managers. See [`governance/PROTECTED_ATTRIBUTES.md`](governance/PROTECTED_ATTRIBUTES.md).
- **Fairness audited every cycle.** Subgroup performance is computed on every training run. Flag-rate deltas above 20% relative to the overall rate are surfaced for review. See [`governance/FAIRNESS_AUDIT.md`](governance/FAIRNESS_AUDIT.md).
- **Contact suppression on by default.** No employee is contacted more than once per `lookback_months` per supervisor pair.
- **Regular revalidation.** PSI drift + monthly performance form a quarterly revalidation cadence. PSI >= 0.25 on any monitored feature is labelled 'alert' in the drift report, flagging it for retraining review. Automated sustained-alert detection (consecutive months above threshold) and scoping to top-N features are documented next steps, not yet implemented.
- **Data minimisation.** No free-text employee notes, no identifiers beyond pseudonymous employee ID.

---

## Serving Layer

The serving pipeline turns a scored frame into an actionable review queue:

| Component | Module | What It Does |
|-----------|--------|--------------|
| Scoring | `serving/predict.py` | Score a monthly snapshot, apply percentile threshold, produce FLAG column |
| Reason codes | `modeling/explain.py` | SHAP values translated to plain English. Protected attributes excluded. See [`docs/REASON_CODE_TRANSLATION.md`](docs/REASON_CODE_TRANSLATION.md). |
| Intervention suggestions | `serving/recommend.py` | Maps risk drivers to intervention categories: compensation review, career development, wellness support, stay interview |
| Contact suppression | `serving/suppression.py` | Tracks contact history. Blocks re-flagging the same employee to the same supervisor within the lookback window. |
| Outcome ledger | `serving/intervention_log.py` | Records intervention type, date, supervisor, eventual outcome. Feeds back into revalidation. |

---

## Monitoring

| Component | Module | Function |
|-----------|--------|----------|
| PSI drift | `monitoring/drift.py` | Population Stability Index on top features. < 0.10 = stable, 0.10–0.25 = investigate, >= 0.25 = retrain. |
| Monthly performance | `monitoring/performance.py` | Tracks AUC, precision, lift by month. Detects silent degradation. |
| Fairness subgroups | `modeling/fairness.py` | AUC, precision, recall, F1, flag rate by grade band, tenure band, gender. Status codes: `ok`, `flag_rate_high`, `flag_rate_low`, `unstable` (n < 30). |

---

## Synthetic Data

This repository ships a synthetic HR dataset so the pipeline runs end-to-end on a fresh clone. For the full honest framing of what this does and does not let us claim, see [`docs/SYNTHETIC_DATA_FRAMING.md`](docs/SYNTHETIC_DATA_FRAMING.md).

- **For reproducibility and demonstration only.** Lets a reviewer run every stage without needing real personnel data.
- **Deliberately injects learnable signal** (rising sick-leave, falling training hours, peer salary gap, internal job applications). Network features are a capability demonstration — no contagion signal is injected into the synthetic generator; see [features/NETWORK_FEATURES.md](features/NETWORK_FEATURES.md). This verifies the pipeline can detect signals — not a claim about real attrition drivers.
- **Metrics on synthetic data are illustrative.** Do not quote them as representative of real-world performance. An AUC of 0.59 on this data means "the model recovered roughly the signal we injected"; it does not mean "the model will achieve 0.59 AUC on a real workforce."
- **Effect sizes are not calibrated against any real population.** Logit coefficients are hand-tuned to produce a modest AUC.

When the pipeline is pointed at real HR data, everything downstream of the synthetic module — preprocessing, features, splits, modeling, fairness, drift, serving — applies unchanged.

---

## Limitations

- **Synthetic data.** See the can-vs-cannot banner at the top. Feature distributions and attrition patterns are simulated.
- **AUC ceiling at ~0.60 on v1 generator, ~0.75 on v2.** v1 oracle AUC (perfect knowledge of the risk logit) is 0.606. The cap comes from the generator's transient drivers being resampled independently each month — month-0 signals cannot predict months-1-or-2 draws that also contribute to the 3-month label. The pipeline recovers ~0.59 of the 0.606 oracle. v2 uses an `autocorr_alpha = 0.8` AR(1) latent per transient driver, lifting the oracle to 0.747 and the LogReg model to 0.738. Both generator versions' artefacts ship side by side. See [`docs/SYNTHETIC_DATA_FRAMING.md`](docs/SYNTHETIC_DATA_FRAMING.md) §§ 2b and 2c.
- **34 of ~135 features.** This implementation covers roughly 25% of the feature surface described in [`docs/features.md`](docs/features.md) — all 5 engineered families are present, but production feature depth is not replicated (the linked doc counts raw employee attributes as a sixth category, bringing the total to six). [`features/FEATURE_SCOPE.md`](features/FEATURE_SCOPE.md) explains why.
- **No live feedback loop in production.** Drift is detected via distributional statistics, not real-time label feedback. A simulated loop is walked through in [`evaluation/LOOP_SIMULATION.md`](evaluation/LOOP_SIMULATION.md).
- **Illustrative fairness.** Fairness diagnostics surface potential disparities on synthetic data but do not constitute a regulatory review.
- **No causal claims.** SHAP values indicate correlation, not causation. Reason codes are starting points for conversation, not diagnoses.
- **Single model default.** Logistic Regression is the default for interpretability. The comparison sweep shows alternatives, but ensemble models would need additional explainability infrastructure for production HR use.
- **Grouped CV not wired into default.** A grouped K-fold splitter (preventing the same employee from appearing in both train and test folds) is implemented and tested in `src/hds/data/split.py` but not used by the default pipeline. The default (`remove_overlap_employees: false`) allows the same employee in train and test in different months — standard practice for panel data, not look-ahead leakage, but not the strictest possible split.
- **Network features are computed on a random-edge graph with no injected team structure or attrition contagion** — they carry near-zero SHAP contribution on this synthetic data. Real-graph validation is pending. See [`features/NETWORK_FEATURES.md`](features/NETWORK_FEATURES.md).

---

## Tech Stack

| Category | Libraries |
|----------|-----------|
| Data | pandas, numpy, pyarrow |
| ML | scikit-learn, LightGBM (optional), imbalanced-learn (optional) |
| Explainability | SHAP |
| Config | Pydantic, PyYAML |
| CLI | Typer, Rich |
| Dashboard | Streamlit |
| Graph | NetworkX (peer-recognition) |
| Quality | ruff, mypy, pytest |
| Python | 3.10+ |

---

## Project Structure

```
hds/
├── configs/
│   └── model.yaml                  # thresholds, splits, feature config
├── src/hds/
│   ├── config.py                   # typed config loader
│   ├── orchestrator.py             # run_training / run_scoring
│   ├── cli.py                      # hds demo / train / predict / compare / report
│   ├── data/
│   │   ├── synthetic.py            # HR dataset generator (4k employees, 18m)
│   │   ├── preprocess.py           # ID / date standardisation, joins
│   │   └── quality.py              # data profiling (chi², rank-order)
│   ├── features/
│   │   ├── engineer.py             # orchestrator
│   │   ├── peer_compare.py         # salary / leave / training vs peers
│   │   ├── momentum.py             # 3M-over-6M ratios
│   │   ├── rolling.py              # windowed intranet activity
│   │   ├── network.py              # peer-recognition graph
│   │   └── ratios.py               # leave mix, training per tenure
│   ├── modeling/
│   │   ├── split.py                # time-based + grouped CV
│   │   ├── pipeline.py             # encode / scale / select / train
│   │   ├── evaluate.py             # ranking + operational metrics
│   │   ├── capacity.py             # business value curve
│   │   ├── explain.py              # SHAP reason codes
│   │   ├── fairness.py             # subgroup audit
│   │   └── compare.py              # 7-model sweep
│   ├── monitoring/
│   │   ├── drift.py                # PSI
│   │   └── performance.py          # monthly tracking
│   └── serving/
│       ├── predict.py              # score + flag
│       ├── recommend.py            # intervention category
│       ├── suppression.py          # contact history ledger
│       └── intervention_log.py     # outcome tracking
├── dashboard/                      # Streamlit app — Leadership / HRBP / Monitoring
├── tests/                          # pytest suite
├── notebooks/                      # exploratory EDA — reference only, not required by pipeline
├── artifacts/                      # trained model + evaluation CSVs; includes versioned v2 artifacts (*_v2.*) and simulation outputs (ledger_demo.csv, loop_simulation_summary.csv)
├── docs/
│   ├── SYNTHETIC_DATA_FRAMING.md
│   ├── REASON_CODE_TRANSLATION.md
│   ├── features.md
│   └── leadership_deck.md
├── evaluation/
│   ├── MODEL_COMPARISON.md
│   ├── CAPACITY_CURVE.md
│   ├── CALIBRATION.md
│   ├── NET_VALUE_ASSUMPTIONS.md
│   └── LOOP_SIMULATION.md
├── features/
│   ├── FEATURE_SCOPE.md
│   └── NETWORK_FEATURES.md
└── governance/
    ├── PROTECTED_ATTRIBUTES.md
    └── FAIRNESS_AUDIT.md
```

---

## Provenance

This project's design draws on public HR analytics literature (SHRM turnover-cost benchmarks, peer comparison / compa-ratio conventions, standard momentum-ratio feature engineering, PSI for drift monitoring, and published fairness-metric taxonomies). No code or data from any prior employer is included. The analytical patterns — leakage-safe grouped CV, SHAP reason codes, percentile thresholds, PSI drift, contact suppression, intervention logging — are domain-standard patterns.

---

## License

MIT. See [LICENSE](LICENSE).
