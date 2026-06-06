# Network Features — Validity on a Synthetic Graph

> **Question addressed:** *"Network features on a synthetic peer-recognition graph are measuring synthetic homophily — what's the real-world validity story?"*

---

## The honest summary

The project builds five network features from the peer-recognition log. On the synthetic dataset this log is generated as **random directed edges** — there is no injected homophily, no simulated team structure, and no coupling between the resignation logit and the network position.

**Consequence:** on this synthetic data the network features should be *near-random*. Any predictive contribution they show in SHAP is noise or incidental correlation, not a measured signal. This is transparent and expected given the generator design.

**Real-data validation is pending.** Network features are a capability demonstration — the graph construction, centrality computation, neighbour-resignation tracking, and SHAP dispatch all work end-to-end. Whether the features are *useful* on a real workforce-recognition graph is a separate empirical question that requires a real dataset.

---

## What the features are

Source: `src/hds/features/network.py`. Built from the prior 12 months of peer-recognition events at each snapshot date.

| Feature | Definition |
|---------|-----------|
| `NET_CONNECTIONS` | Undirected neighbour count — total unique peers the employee has sent to or received from. |
| `NET_RESIGNED_NEIGHBOURS` | Raw count of neighbours whose `TENDER_DATE` falls within the last 3 months. |
| `NET_RESIGNED_NEIGHBOUR_RATIO` | `NET_RESIGNED_NEIGHBOURS / NET_CONNECTIONS` — fraction of neighbours who recently resigned. |
| `NET_IN_DEGREE_CENTRALITY` | NetworkX in-degree centrality on the directed graph — influence proxy. |
| `NET_ACTIVE` | Binary: 1 if the employee participated in the peer-recognition program (sent or received) at all in the 12M window. |

The graph is built once per snapshot date from the filtered peer-recognition log. Graph algorithms run on ~4K nodes in a few hundred milliseconds.

---

## Why these features work in principle (literature)

Attrition is known to exhibit **spatial autocorrelation on employee networks** — colleagues resign in clusters. Three mechanisms:

1. **Workload contagion.** When a neighbour resigns, their workload redistributes to the network — increased stress raises the remaining employees' attrition probability.
2. **Social proof.** Observing a trusted peer leave validates leaving as a viable option.
3. **Shared dissatisfaction.** Neighbours often share the same manager or team — the same workplace conditions that drove the neighbour's departure apply to the remaining employees.

The `NET_RESIGNED_NEIGHBOUR_RATIO` feature captures mechanism 1–3 in one number. Published HR-analytics work shows meaningful lift from this family of features on real collaboration graphs.

---

## Why these features cannot be validated on our synthetic data

Source: `_generate_recognition` in `src/hds/data/synthetic.py`.

```python
senders = rng.choice(people["EMPLOYEE_ID"], size=len(people) * 12)
receivers = rng.choice(people["EMPLOYEE_ID"], size=len(senders))
# Drop self-loops.
keep = senders != receivers
```

Three properties of this generator:

1. **Edges are uniformly sampled** — there is no team structure, no department cluster, no tenure-based affinity. Every pair of employees is equally likely to have a recognition edge.
2. **The resignation logit** (`_risk_logit` in `synthetic.py`) **does not depend on the network.** An employee's neighbours' resignation events have *zero* direct effect on the employee's own resignation probability.
3. **Any observed correlation** between `NET_RESIGNED_NEIGHBOUR_RATIO` and `LABEL` comes from the base rate — both track the overall ~7% positive-label rate, not network-specific attrition risk.

Adding network homophily to the synthetic generator would require:
- A stochastic block model (SBM) where within-team edge probability is higher than across-team.
- A team-level resignation hazard that raises monthly attrition probability for all members of a team with recent departures.
- Modifying `_risk_logit` to include a neighbour-resignation term.

None of this is currently built — it is a legitimate next step if the generator is asked to validate the network-feature family more honestly.

---

## What SHAP currently shows for network features

In the scored output on synthetic data, the top-3 SHAP drivers for flagged employees are dominated by:

- `SICK_LEAVE_3M_OVER_SICK_LEAVE_6M` (injected driver, coefficient 3.5)
- `TRAINING_HRS_3M_OVER_TRAINING_HRS_6M` (injected driver, coefficient 2.5)
- `INTERNAL_JOB_APPS_6M` (injected driver, coefficient 2.0)
- `PERF_BAND` (injected driver, coefficient 0.225)
- `EMP_LENGTH_YRS` (derived from tenure shift)

Network features (`NET_RESIGNED_NEIGHBOUR_RATIO`, `NET_IN_DEGREE_CENTRALITY`) typically appear below position 6 in SHAP rankings and with near-zero average |SHAP| values. This is the **correct** behaviour — the features are present in the pipeline, the SHAP dispatch works, but the generator does not inject network signal, so the model rightly learns to rely on the injected drivers.

---

## Real-data validation plan

Two realistic paths:

### Option A — public collaboration graph

Candidate datasets:

- **Enron email network** (Kaggle / SNAP). 150K emails between ~150 Enron employees over 5 years. No resignation labels, but the structure and timestamped edges are suitable for building peer-network features.
- **Slack / Teams exports** from open-source projects (GitHub orgs publish contribution graphs that approximate collaboration networks).

Limitations: most public graphs do not come with HR-style attrition labels. The validation is on *whether the features can be computed and show reasonable distributional properties*, not on *whether they improve attrition AUC*.

### Option B — upgraded synthetic generator

Inject network homophily and team-level attrition contagion:

1. Partition employees into stochastic blocks (teams) with intra-team edge probability `p_in = 0.3` and inter-team `p_out = 0.05`.
2. Modify `_risk_logit` to include a term `+0.5 × neighbour_resignations_3m`.
3. Re-run the pipeline. Measure whether `NET_RESIGNED_NEIGHBOUR_RATIO` now appears in the top-3 SHAP drivers and whether its inclusion measurably moves the AUC.

This is cleaner than Option A because it gives a reproducible test of the network-feature family in a setting where the ground-truth signal is known — but it is still synthetic validation, not real-world validation. Option A + Option B together is the honest validation path.

**Status:** neither option is executed. Documented here as the next step for anyone wanting to take the network-feature claim seriously.

---

## Summary

Network features on this synthetic dataset are a capability demonstration, not a measured signal. The synthetic generator samples peer-recognition edges uniformly and does not couple neighbour resignations to the target logit, so the features correctly show near-zero SHAP contribution. Real-data validation is a pending next step: the cleanest approach is to upgrade the synthetic generator with stochastic-block-model team structure plus a neighbour-resignation term in the risk logit, which gives a reproducible test of the feature family. The NetworkX machinery, the centrality computation, the 12-month lookback window, and the SHAP dispatch all work end-to-end — so when real data with labels arrives, the feature family plugs in with zero code changes.
