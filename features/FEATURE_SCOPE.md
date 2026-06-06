# Feature Scope — Kept, Deferred, Rationale

> **Question addressed:** *"The pipeline ships 34 features. The original design sketched ~135. Which families were deferred and why?"*

---

## Summary

The headline ratio is **34 of ~135 features, ~25%**. Every family is present — nothing was dropped wholesale. What is reduced is **breadth within each family**. The reduction is primarily a **complexity and scope decision for the shipped demonstration**, not a case of features that broke or that the pipeline cannot handle.

Rationale for each reduction:

- **(a) Complexity reduction / demonstration scope.** The vast majority of reductions. Adding a peer-comparison feature over an additional raw metric (e.g. `ANNUAL_LEAVE_6M_VS_PEER`) is a one-liner against `hds.features.peer_compare.add_peer_ratios` — the code supports it; it was not built because the demonstration does not need 20 peer features to make its point.
- **(b) Features that broke or would have required heavy scaffolding.** A smaller set — specifically the secondary data sources and rejoiner handling. These would require data tables that the synthetic generator does not emit.
- **(c) Simplification for interpretability.** The feature selector is a single `SelectFromModel(RandomForest)` rather than the multi-seed Boruta/RFE ensemble described in the original. At 34 candidate features the simpler selector is adequate; at 135 it would be less defensible.

Classification is in the `Reduction Type` column below.

---

## Kept vs Deferred by Family

| Family | Kept | Deferred (approx.) | Reduction Type | Rationale |
|--------|:----:|:------------------:|:--------------:|-----------|
| Raw employee attributes | 12 | ~18 | (b) | Deferred attributes live in separate HR tables (MILESTONE, TRAVEL, CLAIMS, SHARES, AWARDS, PERSONNEL_ACTIONS, BENCHMARK, full SUPERVISOR graph). Synthetic generator emits a single condensed table. Adding these requires a new synthetic-data module *per table*, not a new feature module. |
| Peer comparison | 3 | ~17 | (a) | Current peer ratios cover the three drivers known to dominate compa-ratio literature: `BASE_SALARY`, `TRAINING_HRS_6M`, `SICK_LEAVE_6M`. Adding ratios over every raw attribute (annual leave, promo count, perf band) is mechanical — one line per metric in `add_peer_ratios`. Skipped for demonstration scope. |
| Momentum (short / long ratios) | 3 | ~37 | (a) | The three 3M-over-6M ratios (sick leave, annual leave, training) cover the behavioural acceleration signal that the synthetic logit actually uses. The original uses 3M/6M/1Y/18M/2Y × many leave/training types. Adding windows is two lines per ratio in `add_momentum_ratios`. Demonstration scope. |
| Rolling window aggregations | 8 | ~2 | (a) | 3M / 6M / 12M rolling sums on intranet activity only. Real coverage would add rolling sums on leave types, training types, claims. Feature module supports any numeric column — no blocker. |
| Network / recognition graph | 5 | ~10 | (a) and (b) | Current: neighbour count, resigned-neighbour count and ratio, in-degree centrality, participation flag. Deferred: 2nd/3rd-order distance signals, directed thanks-sent-vs-received, centrality-percentile-qualified variants. (a) for the centrality variants, (b) for the directional features (requires separating sender/receiver in the peer-recognition schema beyond what the synthetic generator emits cleanly). |
| Time-window / mix ratios | 3 | ~17 | (a) and (b) | Current: sick-leave mix, training per tenure year, job-seeking flag. Deferred: supervisor-reportee attrition ratios (requires real supervisor reportee graph — (b)), job-hopper indicator from prior-employers table ((b)), vacation-count-sick-latest ratios ((a)). |
| **Total** | **34** | **~101** | | **~25% coverage** |

---

## Concrete examples of what is deferred and why

### Deferred by complexity / scope (a)

- `ANNUAL_LEAVE_6M_VS_PEER`, `PROMO_COUNT_24M_VS_PEER`, `PERF_BAND_VS_PEER` — straightforward additions to `add_peer_ratios`. Not built because the shipped demonstration makes its point with three peer ratios.
- `SICK_LEAVE_3M_OVER_SICK_LEAVE_12M`, `SICK_LEAVE_6M_OVER_SICK_LEAVE_12M`, `SICK_LEAVE_12M_OVER_SICK_LEAVE_24M` — momentum windows at longer spans. Not built because the injected synthetic signal uses 3M/6M momentum directly; adding more windows adds multicollinearity without adding predictive power on this data.
- `INTRANET_SEARCHES_R24M`, `INTRANET_PAGE_VIEWS_R24M` — rolling sums at longer horizons. Not built because the synthetic `intranet` frame is 18 months; 24M aggregates would be padded with zeros.

### Deferred by data-source gap (b)

- `MILESTONE_MARRIAGE_EVER`, `MILESTONE_CHILD_LAST_24M`, `MILESTONE_BEREAVEMENT_LAST_12M` — require a milestone events table. Synthetic generator does not emit one. Adding it is a new `_generate_milestones` function plus a feature module.
- `TRAVEL_NIGHTS_LAST_6M`, `TRAVEL_FREQUENCY_RATIO` — require a travel records table.
- `CLAIMS_COUNT_6M`, `CLAIMS_SPIKE_FLAG` — require expense / medical claim records.
- `STOCK_UNVESTED_VALUE`, `STOCK_VEST_NEXT_90D` — require shares / vesting schedule table.
- `PERSONNEL_ACTIONS_LAST_12M`, `TRANSFER_COUNT_24M` — require a personnel-action history table (not just current grade).
- `EXTERNAL_SALARY_BENCHMARK_DELTA` — requires an external benchmark feed.
- `MGR_TEAM_ATTR_6M_OVER_12M_RATIO` — requires team-level attrition rollups across all the supervisor's reportees.

### Deferred by simplification (c)

- Multi-seed Boruta / RFE selection ensemble. Current `SelectFromModel(RandomForest, max_features=40)` is simpler and adequate at 34 candidates. At 135 candidates the noise in single-pass RF importance would matter more.
- Rejoiner handling — the original strips prior-stint rows when an employee returns after resignation. Synthetic generator never produces rejoiners, so the handler is not exercised; not built because not needed here.

---

## Bottom line

- The pattern coverage is complete — every family the original design describes is exercised end-to-end in this repo.
- The breadth gap is explicit and defensible: the majority of deferred features are scope/complexity decisions (type a) — one-liner additions the pipeline already supports — while a smaller but concrete set (type b) requires new data tables the synthetic generator does not emit.
- Adding any deferred feature is mechanical in every case where the data exists.
- The simplification of the feature selector (single RF instead of multi-seed ensemble) is proportional to the candidate set size.

See [`docs/features.md`](../docs/features.md) for the full per-feature inventory.
