# Feature Inventory

> Auditable list of every feature the current implementation builds,
> compared against the original design's feature surface. Read this
> before quoting feature counts for this project.

The original design called for roughly ~135 features across six
categories. This implementation builds **34**. The patterns, algorithms
and their wiring are faithful; the feature count is a representative
subset, not the full surface. This document lists exactly what is and
is not here, so the gap is transparent.

---

## Summary

| Category | Original design | This implementation | Ratio |
|---|---|---|---|
| Raw employee attributes | ~30 | 12 | 40% |
| Peer comparison | ~20 | 3 | 15% |
| Momentum / short-over-long ratios | ~40 | 3 | 7.5% |
| Rolling window aggregations | ~10 | 8 | 80% |
| Network / recognition graph | ~15 | 5 | 33% |
| Time-window and mix ratios | ~20 | 3 | 15% |
| **Total** | **~135** | **34** | **~25%** |

Every category is present — no pattern is absent. What's missing is
*breadth* within each category, not categories themselves.

---

## What's implemented (all 34 features)

### Raw employee attributes — 12 features
Feature | Source
---|---
`BIRTH_YEAR` | demographics
`BASE_SALARY` | compensation
`EMP_LENGTH_YRS` | tenure
`ANNUAL_LEAVE_3M`, `ANNUAL_LEAVE_6M` | leave
`SICK_LEAVE_3M`, `SICK_LEAVE_6M` | leave
`TRAINING_HRS_3M`, `TRAINING_HRS_6M` | training
`PROMO_COUNT_24M` | promotion
`PERF_BAND` | performance
`INTERNAL_JOB_APPS_6M` | job applications

### Peer comparison (`hds.features.peer_compare`) — 3 features
Peer group: `(AS_OF_DATE, DEPARTMENT, GRADE_BAND)`.
- `BASE_SALARY_VS_PEER`
- `TRAINING_HRS_6M_VS_PEER`
- `SICK_LEAVE_6M_VS_PEER`

### Momentum / short-over-long (`hds.features.momentum`) — 3 features
- `SICK_LEAVE_3M_OVER_SICK_LEAVE_6M`
- `ANNUAL_LEAVE_3M_OVER_ANNUAL_LEAVE_6M`
- `TRAINING_HRS_3M_OVER_TRAINING_HRS_6M`

### Rolling window (`hds.features.rolling`) — 8 features
Windows: 3M, 6M, 12M on intranet activity.
- `INTRANET_SEARCHES`, `INTRANET_PAGE_VIEWS` (raw)
- `INTRANET_SEARCHES_R3M/R6M/R12M`
- `INTRANET_PAGE_VIEWS_R3M/R6M/R12M`

### Network / recognition graph (`hds.features.network`) — 5 features
Graph built from the peer-recognition log over the 12 months
prior to each snapshot.
- `NET_CONNECTIONS` — undirected neighbour count
- `NET_RESIGNED_NEIGHBOURS` — neighbours tendering resignation in last 3 months
- `NET_RESIGNED_NEIGHBOUR_RATIO`
- `NET_IN_DEGREE_CENTRALITY` — influence proxy
- `NET_ACTIVE` — has the employee participated in the peer-recognition program at all

### Compa-style ratios (`hds.features.ratios`) — 3 features
- `LEAVE_MIX_SICK_SHARE_3M`
- `TRAINING_HRS_PER_TENURE_YR`
- `JOB_SEEKING_FLAG`

---

## What the original design includes that this implementation does not

Listed not as "missing features" but as explicit scope notes. Adding
any of these is a change to `hds.features.*` plus a data-source entry
in `hds.data.synthetic` — the architecture supports it, the work is
mechanical.

### Raw attributes not modelled
The original design reads 16 HR source tables. This implementation reads an
equivalent condensed shape with a single synthetic table. Tables not
reproduced here include:
- **MILESTONE** — marriage, child, compassionate leave events
- **TRAVEL** — business travel frequency / patterns
- **CLAIMS** — expense and medical claims
- **SHARES** — stock grants / vesting status
- **AWARDS / SPECIAL AWARDS** — recognition milestones
- **PERSONNEL_ACTIONS** — transfers, secondments, job-title changes
- **BENCHMARK** — external salary benchmarks
- **SUPERVISOR** — reportee count, team attrition metrics (partial — `SUP_ID` only)

### Peer comparison — breadth
The original design computes peer ratios across ~20 metrics. This implementation
computes 3. Low-effort additions (all the raw columns above × peer-group mean)
are one-liners against `hds.features.peer_compare.add_peer_ratios`.

### Momentum — breadth and time windows
The original design computes momentum ratios across 3M/6M/1YR/18M/2YR windows
on many leave types (annual, sick, compassionate, unpaid, …) and
training types (offline / online / mandatory / non-mandatory). This implementation
computes 3M-over-6M on three signals only.

### Network — additional signals not built
- In-degree centrality percentile thresholds (e.g. "resigned neighbours
  who were in the top 25 % of influence")
- 2nd- and 3rd-order network distance signals
- "Active in the peer-recognition program in the last 3M vs 6M" split (only one
  `NET_ACTIVE` binary is computed)
- Directed graph distinguishing thanks sent vs received

### Time-window ratios — not built
The original design has families like:
- `MGR_TEAM_ATTR_6M_OVER_12M_RATIO` — team-attrition momentum
  around the employee's supervisor
- `EMP_PREV_TENURE_OVER_TOTAL_EXP_RATIO` — previous-employers / total years
  (a "job-hopper" indicator)
- `LEAVE_SICK_LATEST_OVER_6M_AVG_RATIO` — recent-vs-historical sick
  leave

### Secondary data sources — not wired
- **Intranet search text** beyond counts (original extracts topic
  signals)
- **Pulse-survey platform** engagement/satisfaction scores
- **Taleo** external job-application activity (where available)
- **Internal chatbot platform** interaction signals

### Secondary processing not replicated
- **Rejoiner handling.** The original design removes prior-stint rows when
  an employee returns after resignation. The shipped synthetic generator
  never emits rejoiners, so the handler is not exercised; the logic would
  need a dedicated module to match the original.
- **Feature-selection ensemble.** The original design averages Boruta / RFE
  rankings across `BalancedRandomForestClassifier` and `RUSBoostClassifier`
  across multiple seeds. This implementation uses `SelectFromModel` on a
  single random forest, which is simpler but higher-variance on correlated
  feature sets, where importance rankings can be unstable across seeds. On
  the current 34-feature candidate set this is acceptable, but it increases
  the probability that a trigger feature for a recommend.py rule is dropped
  after retraining — see REASON_CODE_TRANSLATION.md §stable-contract.

---

## Operational plumbing not in this repo

- **Distributed object-store** upload/download helpers (the original used an on-prem distributed storage layer not replicated here).
- **Excel multi-sheet exports** for delivering results to non-technical
  stakeholders.
- **MySQL / SQLAlchemy** connection plumbing (this rewrite reads from
  the synthetic generator — the architecture supports swapping in a
  real data source trivially; the ingestion layer is not built).
- An **automated multi-model sweep** (compare-and-tune across estimator families). Replaced with
  `hds.modeling.compare.compare_estimators` over a 7-family
  slate (see that module's docstring for the rationale).

---

## What this implementation adds beyond the original design

Capabilities included here that the original design does not call out:

- **Estimator-aware SHAP dispatch** — `LinearExplainer` / `TreeExplainer`
  / permutation fallback selected by estimator class.
- **Protected-attribute screening** in reason-code rendering
  (`hds.modeling.explain`).
- **Structured `TOP_RISK_FEATURES`** column so the intervention
  recommender matches on feature names, not free-text phrases
  (`hds.serving.recommend`) — stable only while SelectFromModel retains
  the trigger features; see REASON_CODE_TRANSLATION.md §"The stable
  contract" for the post-retrain check.
- **Global-threshold fairness metrics** with `status` codes and an
  explicit unstable-subgroup path (`hds.modeling.fairness`).
- **Capacity-based evaluation** — expected value in HRBP hours and
  dollars (`hds.modeling.capacity`).
- **Intervention-outcome ledger** (`hds.serving.intervention_log`).
- **Role-based Streamlit dashboard** (Leadership / HRBP / Monitoring).
- **7-model comparison** including calibrated LogReg,
  imbalance-aware trees and sklearn-native GBM
  (`hds.modeling.compare`).

---

## Summary

The patterns — leakage-safe CV, percentile thresholds, SHAP reason
codes, PSI drift, contact suppression, intervention logging — are all
present and exercised end-to-end. The feature count is about a quarter
of the original design; the architecture scales trivially to the full
surface. This inventory documents exactly what is built and what is not.

Keep this file current as features are added. If an item moves from "not
built" to "built", delete it from the second half and add a row to
the first.
