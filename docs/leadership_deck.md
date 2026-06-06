# Attrition Analytics — Attrition Prediction & Intervention Decision-Support
## Leadership briefing deck

> A 10-slide walkthrough for senior HR, C&B and institutional leadership.
> Each section fits on one slide.

---

## Slide 1 — The problem

Voluntary attrition is a material cost on the HR P&L.

* Replacing a mid-tenure professional typically costs **6–12 months of their
  salary** (recruiting, onboarding, lost productivity).
* For a large employer (say, 10,000 people), a **1-point reduction in annual voluntary
  attrition** can free up several million dollars per year.
* HR already knows *who resigned last month*. The gap is knowing *who will
  resign next month* in time to have a useful conversation.

---

## Slide 2 — What Attrition Analytics does

Attrition Analytics is a monthly decision-support system:

* Ingests a snapshot of the HR data estate.
* Produces a ranked list of **employees most at risk of resigning in the
  next 1–3 months**.
* Explains each flag in plain English ("salary vs peers is low; recent
  training has dropped; two close collaborators resigned in the last 3
  months").
* Suggests an intervention category (compensation review, career
  conversation, wellbeing check-in, stay interview).

Every flag goes to an HRBP or line manager for review before any action is taken.

---

## Slide 3 — The decision workflow

```
 Snapshot  →  Score  →  Rank/Flag  →  Reason codes + suggestion
                                            │
                                            v
                                    HRBP/manager review
                                            │
                                            v
                          Intervention → Outcome ledger → Drift / performance review
```

The loop closes every quarter: outcomes feed back into model performance
monitoring and feature review.

---

## Slide 4 — How the flags are produced

* Time-based train / test / out-of-time split — the model has never seen
  the months it is evaluated on.
* Each monthly evaluation uses a held-out time window the model has never
  trained on — no look-ahead into future data, and no individual employee's
  history leaks across evaluation periods.
* 34 engineered features across five patterns: peer comparison, momentum
  (short vs long windows), rolling activity, peer-recognition network
  signals, and HR-specific ratios (original design called for ~135; see
  docs/features.md for the full gap inventory).
* Feature selection uses SelectFromModel to keep the most stable signals
  before fitting the final model.

---

## Slide 5 — How performance is measured

Three complementary views:

1. **Ranking quality** — AUC.
2. **Operational quality** — precision, recall, lift, F1 at the top 10 % of
   scores. Top 10 % delivers ~1.85× lift on the v1 generator and ~3.3× on
   the v2 (autocorrelated) generator — see evaluation/MODEL_COMPARISON.md.
3. **Business capacity** — for HRBP review capacities of 5 / 10 / 15 %, the
   expected true positives captured, the review cost, and the estimated
   attrition cost avoided.

The capacity view is the one that maps directly to budget conversations.

---

## Slide 6 — How each flag is explained

For every flagged employee, HRBP receives:

* Top 3 **risk drivers** — what pushed the prediction up (e.g. rising
  sick-leave share; salary below peer mean).
* Top 3 **protective factors** — what is pulling it down (e.g. recent
  promotion; long tenure).
* A suggested intervention category.

Protected attributes (gender, marital status, age cohort) are screened out
of reason codes by design — they are available for fairness audit but are
never shown to line managers.

---

## Slide 7 — Fairness

Every run produces a subgroup performance table:

* Hit rate, precision, lift and flag rate by grade band, tenure band and
  (where available) gender.
* Any subgroup whose flag rate is more than 20 % above or below the overall
  rate (ratio outside [0.8, 1.2]) is surfaced for review.

Fairness is **diagnostic, not automated**. Material disparities prompt a
feature audit, threshold review, or feature exclusion — not a silent
model change.

---

## Slide 8 — Operational safeguards

* **Contact suppression.** No employee is contacted more than once per
  lookback window (default 3 months) per supervisor pair. This prevents
  outreach fatigue and protects employee trust.
* **Intervention ledger.** Every flag becomes a ledger entry — owner,
  suggested action, assigned action, outcome. The ledger is the source of
  truth for quarterly review.
* **Drift monitoring.** PSI is computed on every monitored feature. Any
  feature with PSI > 0.25 is labelled alert and surfaces for revalidation
  review. Scoping to top-N features is a documented next step.

---

## Slide 9 — Governance & ethics

* Human review in the loop for every action.
* **Not a performance metric.** The risk score must not be used for pay,
  promotion or disciplinary decisions.
* Data minimisation — pseudonymous IDs, no free text, no identifiers
  beyond what is needed for scoring.
* Quarterly fairness + drift review with HR leadership.
* Model card and data card are documented next steps — fairness framing
  lives in `governance/FAIRNESS_AUDIT.md`, attribute controls in
  `governance/PROTECTED_ATTRIBUTES.md`, and data-generation rationale in
  `docs/SYNTHETIC_DATA_FRAMING.md`.

---

## Slide 10 — What it takes to run

* One-off setup: ingestion plumbing, label definition sign-off, HRBP
  training on reason codes and escalation protocol.
* Monthly cost: running the pipeline is minutes of compute; the real cost
  is the HRBP time to act on flags. The capacity view sizes this precisely
  against expected value.
* Illustrative next steps if deployed on real data: (i) compensation-benchmarking integration,
  (ii) employee-survey free-text signals, (iii) manager-level aggregate
  dashboards for leadership visibility.

---

*End of deck. Sources, method details and reproducibility notes live in
the main README and the `docs/` folder.*
