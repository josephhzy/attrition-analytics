# Reason Code Translation — SHAP to HR

> This document shows concrete examples of the transform from raw SHAP output to human-readable reason text.

---

## The translation stack

```
  SHAP values                 Feature-name mapping           Rendered phrase
  (float array)               (_FRIENDLY_LABELS)             (string shown to HRBP)
 ┌────────────────┐           ┌─────────────────────┐        ┌─────────────────────────────────────┐
 │ 0.43 for       │ ──order── │ SICK_LEAVE_3M_OVER_ │ ──fmt─ │ "recent sick-leave share (3M / 6M) │
 │ SICK_LEAVE...  │           │ SICK_LEAVE_6M       │        │  raises risk (Δ=+0.43)"            │
 └────────────────┘           └─────────────────────┘        └─────────────────────────────────────┘
                                       │
                                       ▼
                              ┌──────────────────────┐
                              │ _SUPPRESSED_IN_      │
                              │ REASONS filter        │
                              │ — blocks gender,     │
                              │ marital, birth year, │
                              │ generation           │
                              └──────────────────────┘
```

> Feature names absent from `_FRIENDLY_LABELS` fall back to `name.replace('_', ' ').lower()`. When adding new engineered features, add a matching entry to `_FRIENDLY_LABELS` in `explain.py` to maintain consistent phrase quality in `TOP_RISK_DRIVERS`.

Three distinct outputs produced per employee:

| Column | Content | Contract |
|--------|---------|----------|
| `TOP_RISK_DRIVERS` | Semicolon-separated plain-English phrases — what pushes risk up. | For display on HRBP dashboard. Wording subject to change. |
| `TOP_PROTECTIVE_FACTORS` | Same structure, for negative SHAP contributions. | For display. |
| `TOP_RISK_FEATURES` | Pipe-separated raw feature names (after ColumnTransformer prefix stripping). | **Stable contract** — downstream (intervention recommender) matches on feature names, not phrases. |

This decoupling means the dashboard can be retranslated (Mandarin, Malay) without breaking the recommendation logic.

---

## Five worked examples

The examples below show the SHAP → feature-name → phrase → intervention pipeline. SHAP values are illustrative of the magnitudes the pipeline produces.

### Example 1 — salary gap, career-stage employee

**SHAP top-3 (risk-raising):**
```
+0.52  BASE_SALARY_VS_PEER
+0.31  INTERNAL_JOB_APPS_6M
+0.18  TRAINING_HRS_3M_OVER_TRAINING_HRS_6M
```

**Rendered reason string:**
```
TOP_RISK_DRIVERS:
  salary vs peer-group mean raises risk (Δ=+0.52);
  internal job applications in the last 6 months raises risk (Δ=+0.31);
  recent training share (3M / 6M) raises risk (Δ=+0.18)

TOP_RISK_FEATURES:
  BASE_SALARY_VS_PEER|INTERNAL_JOB_APPS_6M|TRAINING_HRS_3M_OVER_TRAINING_HRS_6M
```

**Intervention recommendation (from `serving/recommend.py` rules):**

Rule 1 triggers on `{BASE_SALARY_VS_PEER, BASE_SALARY}` — first match wins.
```
SUGGESTED_INTERVENTION:
  compensation review — candidate earns materially below peer group
```

**HR plain read:** "This employee earns below their grade-and-department peers, has applied to internal roles twice in the last 6 months, and recent training has dropped — schedule a compensation review."

---

### Example 2 — wellbeing decline

**SHAP top-3:**
```
+0.41  SICK_LEAVE_3M_OVER_SICK_LEAVE_6M
+0.28  SICK_LEAVE_6M_VS_PEER
+0.17  LEAVE_MIX_SICK_SHARE_3M
```

**Rendered:**
```
TOP_RISK_DRIVERS:
  recent sick-leave share (3M / 6M) raises risk (Δ=+0.41);
  sick-leave vs peers raises risk (Δ=+0.28);
  sick-leave share of total leave (3M) raises risk (Δ=+0.17)

TOP_RISK_FEATURES:
  SICK_LEAVE_3M_OVER_SICK_LEAVE_6M|SICK_LEAVE_6M_VS_PEER|LEAVE_MIX_SICK_SHARE_3M
```

**Intervention:** Rule 3 triggers on the sick-leave feature set.
```
SUGGESTED_INTERVENTION:
  wellbeing check-in — rising sick-leave pattern
```

**HR plain read:** "Sick leave has accelerated in the last 3 months both relative to the employee's own 6-month baseline and relative to peers, and sick leave now dominates this employee's leave mix — schedule a wellbeing check-in (not a performance conversation)."

---

### Example 3 — network contagion

**SHAP top-3:**
```
+0.35  NET_RESIGNED_NEIGHBOUR_RATIO
+0.22  NET_RESIGNED_NEIGHBOURS
+0.12  EMP_LENGTH_YRS
```

**Rendered:**
```
TOP_RISK_DRIVERS:
  share of neighbours who recently resigned raises risk (Δ=+0.35);
  neighbours who recently resigned raises risk (Δ=+0.22);
  tenure (years) raises risk (Δ=+0.12)

TOP_RISK_FEATURES:
  NET_RESIGNED_NEIGHBOUR_RATIO|NET_RESIGNED_NEIGHBOURS|EMP_LENGTH_YRS
```

**Intervention:** Rule 2 triggers on neighbour-resignation features.
```
SUGGESTED_INTERVENTION:
  team-health conversation — cluster of recent departures in employee's network
```

**HR plain read:** "A cluster of recent resignations has occurred among this employee's recognition-network neighbours — the pattern suggests team-level issues (workload, manager, compensation) that may apply to this employee too. Book a team-health conversation, not an individual stay interview."

> **Note — synthetic-data caveat:** On the synthetic dataset shipped with this repo, network features produce near-zero SHAP values because the peer-recognition graph is generated from uniform random edges with no network signal injected into the attrition logit (see `features/NETWORK_FEATURES.md §'What SHAP currently shows'`). This example illustrates the routing logic and the rendered output for a real-data scenario where neighbour-resignation signal is present; the trigger rarely fires on this dataset. No code changes are needed when real data arrives.

---

### Example 4 — development stall

**SHAP top-3:**
```
+0.29  TRAINING_HRS_6M_VS_PEER
+0.24  TRAINING_HRS_PER_TENURE_YR
+0.19  TRAINING_HRS_3M_OVER_TRAINING_HRS_6M
```

**Rendered:**
```
TOP_RISK_DRIVERS:
  training hours vs peers raises risk (Δ=+0.29);
  training hours per year of tenure raises risk (Δ=+0.24);
  recent training share (3M / 6M) raises risk (Δ=+0.19)

TOP_RISK_FEATURES:
  TRAINING_HRS_6M_VS_PEER|TRAINING_HRS_PER_TENURE_YR|TRAINING_HRS_3M_OVER_TRAINING_HRS_6M
```

**Intervention:** Rule 4 (compensation rule does not match — the salary feature is not in the top-3) → career-development rule triggers.
```
SUGGESTED_INTERVENTION:
  career-development conversation — training engagement has dropped
```

**HR plain read:** "Training engagement is below peers, low relative to tenure, and the recent share (3M over 6M) has dropped — the employee may feel they are not developing. Schedule a career-development conversation — training plan, role aspirations, skill goals."

---

### Example 5 — protected-attribute screening in action

This example assumes a deployment where `GENDER` has been added to the feature list by the caller (e.g. for a fairness-audit run); it does not reflect the default `default_feature_columns` path, where `GENDER` is absent and `GENDER_F` cannot appear in SHAP output.

**SHAP top-4 before filtering:**
```
+0.38  BASE_SALARY_VS_PEER
+0.27  GENDER_F                   ← must not appear in output
+0.21  INTERNAL_JOB_APPS_6M
+0.14  TRAINING_HRS_6M_VS_PEER
```

The `_allowed()` filter in `explain.py` blocks the `GENDER_F` entry:

```python
def _allowed(feature_name: str) -> bool:
    stem = _strip_prefix(feature_name)
    return not any(stem == s or stem.startswith(s + "_") for s in _SUPPRESSED_IN_REASONS)
```

The filter matches both the full stem (`GENDER`) and any OHE expansion (`GENDER_F`, `MARITAL_STATUS_DIVORCED`) by prefix match against `_SUPPRESSED_IN_REASONS`, so `GENDER`, `GENDER_F`, `GENDER_M` are all blocked. Output is rebuilt skipping the blocked entry and promoting the next-highest:

**Rendered (GENDER suppressed, next feature promoted):**
```
TOP_RISK_DRIVERS:
  salary vs peer-group mean raises risk (Δ=+0.38);
  internal job applications in the last 6 months raises risk (Δ=+0.21);
  training hours vs peers raises risk (Δ=+0.14)

TOP_RISK_FEATURES:
  BASE_SALARY_VS_PEER|INTERNAL_JOB_APPS_6M|TRAINING_HRS_6M_VS_PEER
```

**Intervention:** Rule 1 (compensation rule) triggers as in Example 1.

**Governance point:** `GENDER` is stored as a string column (`object` dtype) in the engineered frame; `default_feature_columns` returns only `is_numeric_dtype` columns, so `GENDER` is excluded by that dtype gate. A caller who passes a numeric-encoded `GENDER` (e.g. 0/1) would bypass this gate — the output suppression layer in `explain.py` is the backstop in that case. A line manager cannot cite "gender raises risk" as a driver of the flag because the output layer filters it. Fairness-audit layer separately surfaces any disparate impact this choice might create — see [`governance/FAIRNESS_AUDIT.md`](../governance/FAIRNESS_AUDIT.md).

---

## The stable contract

The five examples illustrate the three-surface design:

1. **SHAP values** are the raw model output. They are numerical contributions per feature per row.
2. **Free-text phrases** (`TOP_RISK_DRIVERS`) are what the HRBP sees. Wording can change, be translated, or localised without breaking anything downstream.
3. **Structured feature names** (`TOP_RISK_FEATURES`) are what the intervention recommender matches on. These are the stable API contract — if the rule list in `serving/recommend.py` refers to `SICK_LEAVE_3M_OVER_SICK_LEAVE_6M`, that feature name must exist in the SHAP output unchanged. This holds only when feature selection retains that feature: `TOP_RISK_FEATURES` is drawn from the post-`SelectFromModel` feature set, so any rule trigger in `recommend.py` that corresponds to a feature dropped by the selector will silently never match. This is a known operational gap — no automated check currently enforces it. A recommended next step is a post-retrain script (or CI assertion) that iterates every `Rule.triggers` set in `recommend.py` against `model.pipeline.named_steps['select'].get_support()` and raises an error if a trigger feature was dropped.

The decoupling is a deliberate reliability feature. Retranslating the dashboard does not trigger a regression test of the intervention logic.

---

## Summary

Reason codes are SHAP values filtered through a protected-attribute suppression layer, rendered via a friendly-label dictionary, and emitted in two shapes — free-text for display and structured feature names for the downstream intervention recommender. The decoupling means the dashboard can be retranslated without breaking the recommendation logic. In five typical cases — salary gap, wellbeing decline, network contagion, development stall, and protected-attribute handling — the pipeline produces the intended mapping from SHAP → phrase → intervention.
