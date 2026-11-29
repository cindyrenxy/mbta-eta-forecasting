# Real-Time Feature Construction: Validation and Coverage

> **Experimental (publication note, 2026-11-29).** These features were built and leakage-tested only. They were **not** used by or
> evaluated in the formal modeling pipeline, and nothing here is a real-time system. "GTFS-RT first" below is the documented
> rule and is not followed at terminals ([data dictionary](../../docs/DATA_DICTIONARY.md)).

Date: 2026-11-04. Scope: feature construction and validation only. **No model was trained**, and the existing
features, predictions and models are unchanged. Data: eligible rows of weeks 2-7 (2026-08-24..2026-10-04,
12,490,850 rows). **Week 8 was not opened.** Definitions and the data dictionary are in [`README.md`](README.md).

```bash
uv run python modeling/realtime/build_realtime_features.py     # ~30 s
uv run python modeling/realtime/test_realtime_features.py -v   # 13 tests, OK
```

## 1. Features

| Feature | Definition |
|---|---|
| `dep_delay_s` | `t0 − scheduled departure at k−1`. Same service-date clock; same raw event as t0 |
| `up_resid_last_lat{L}` | `tt − baseline_cell` of the newest eligible same-instance upstream segment with `arrival + L ≤ t0` |
| `up_age_s_lat{L}` | `t0 −` that segment's arrival |
| `up_stops_back_lat{L}` | `stop_sequence −` that segment's `stop_sequence` (1 = immediately preceding segment) |
| `up_resid_mean3_lat{L}`, `up_n_mean3_lat{L}` | Mean of the up to 3 newest available upstream residuals, and how many were used |
| `up_available_lat{L}`, `up_n_available_lat{L}`, `up_status_lat{L}` | Availability flag, count, and reason when missing |

- L ∈ {0, 60} s. The 0 s scenario is ideal availability.
- The 60 s scenario is a **simulated** latency. LAMP has event times only, with no ingest timestamps.

## 2. Validation

### Synthetic tests

`test_realtime_features.py`: 13 tests, all pass. They cover:

- same-trip ordering and hand-computed values;
- the mean of only the 3 newest observations;
- multi-vehicle trips and a second trip on the same route;
- a loop that repeats a `stop_id`;
- unobserved events, which break eligibility;
- exact boundaries: zero dwell at 0 s, `arrival + 60 = t0` (included) and `+59` (excluded);
- 0 / 30 / 60 s latencies;
- a trip crossing midnight, plus the same `trip_id` / vehicle on the next service date;
- departure delay per vehicle;
- a downstream row with an erroneous early timestamp (never used);
- 30 random trips matched against the independent recomputation;
- injected leaks and duplicated rows, which the audit must flag.

### Full-data audit

`outputs/leakage_audit.csv`: 29 checks, all pass.

- **Row integrity.**
  - 12,490,850 output rows equal the input rows. No `row_id` is missing or duplicated.
  - The raw schedule join is 1:1.
  - The previous raw event's departure equals `t0_sec` on every row, so the scheduled departure comes from the
    same event as t0.
- **Provenance relative to t0, for each latency, on every row:**
  - 0 rows where the newest observation, or any observation in the mean, completed after `t0 − L`;
  - 0 observations that are not strictly upstream by `stop_sequence`;
  - 0 ages below L;
  - 0 inconsistencies between the NaN pattern and the availability flag.
- **Re-join to source rows.** The chosen observation was re-joined to its source row by instance and
  `stop_sequence`: exactly one match each (12,007,955 rows at 0 s, 11,416,512 at 60 s), and identical residual
  and arrival.
- **Scenario consistency.**
  - At 0 s, no row has an eligible upstream segment without an available one.
  - Every row's 60 s set is a subset of its 0 s set.
- **Independent recomputation.** pandas/numpy loops on 3,000 random trip instances (93,233 rows) give max abs
  difference 0 on all features in both scenarios.
- **Clock.**
  - No `|dep_delay| > 12 h`, so there is no day wrap.
  - Arrivals are monotone in `stop_sequence` within all instances.
  - 4.2% of rows have t0 after 24:00. Rows crossing midnight in either direction have continuous delays (exploration
    check: median 106 s when both t0 and the schedule are after midnight).
- **Agreement with the earlier feasibility audit** (`modeling/error_analysis`, weeks 4-7):

  | Measure | Earlier audit | This build |
  |---|---|---|
  | Immediate upstream at 0 s | 92.5% | 92.52% |
  | Any upstream at 0 s | 96.1% | 96.14% |
  | Available at 60 s | 91.4% | 91.46% |
  | Immediate at 60 s | 10.0% | 10.43% |

  The small differences at 60 s come from the boundary: the earlier audit used a strict `<`, and this build
  uses `≤`. 2.04% of rows sit exactly on the 60 s boundary.

## 3. Coverage

`outputs/coverage_by_week.csv`. Percentages are of all eligible rows.

| Weeks | Latency | Upstream available | Immediate segment (k−2→k−1) | First row (none upstream) | Not yet available | Full mean3 | Median / P90 age | Median stops back | Departure delay |
|---|---|---|---|---|---|---|---|---|---|
| 2-7 | 0 s | 96.13% | 92.43% | 3.87% | 0.00% | 88.4% | 23 / 69 s | 1 | 100% |
| 2-7 | 60 s | 91.40% | 10.20% | 3.87% | 4.74% | 83.6% | 91 / 171 s | 2 | 100% |
| 4-7 | 0 s | 96.14% | 92.52% | 3.86% | 0.00% | 88.5% | 23 / 70 s | 1 | 100% |
| 4-7 | 60 s | 91.46% | 10.43% | 3.86% | 4.69% | 83.7% | 91 / 172 s | 2 | 100% |

- **By week.**
  - Coverage is stable: 96.11-96.15% at 0 s and 91.28-91.50% at 60 s.
  - Week-to-week drift is below 0.25 percentage points, so no split has a different missingness regime.
- **By route** (`outputs/coverage_by_route.csv`, 129 routes with ≥ 20k rows):

  | Latency | Median coverage | Minimum coverage | Routes below 90% |
  |---|---|---|---|
  | 0 s | 96.4% | 81.2% | 4 |
  | 60 s | 92.1% | 63.4% | 42 |

  - The lowest routes are the Silver Line: 742 (81.2% / 63.4%), 741 (85.2% / 67.3%) and 743 (88.6% / 78.0%).
  - Their gap at 0 s is entirely "no eligible upstream" (18.8% of route 742's rows). The cause (short trips or
    unobserved tunnel stops) was not investigated.
- **What latency does.**
  - At 60 s, coverage drops only 4.7 points, but the information gets older: the immediate segment is usually
    no longer available (dwell at k−1 is mostly < 60 s).
  - The median observation moves from 1 to 2 stops back and from 23 to 91 s old.
  - Availability is not random: it depends on dwell at k−1. Rows with long dwell keep the immediate segment.
- **Distributions** (`outputs/feature_distribution.csv`):

  | Feature | Median | P10 / P90 | Mean |
  |---|---|---|---|
  | `up_resid_last_lat0` | 0 s | −12 / +24 s | +4.1 |
  | `dep_delay_s` | +186 s | −56 / +702 s | — |

  - Departure delay grows along the trip: median +58 s on first segments, +191 s on later ones.
  - 2,609 rows (243 instances, 0.02%) have `|dep_delay| > 1 h`. They are kept unmodified and are likely schedule
    or block mismatches.
- **Sanity signal** (`outputs/signal_check_weeks_2_3.csv`): Spearman correlation with the target residual
  `tt − baseline_cell`, weeks 2-3 only.

  | Feature | 0 s | 60 s |
  |---|---|---|
  | `up_resid_mean3` | 0.059 | 0.051 |
  | `up_resid_last` | 0.050 | 0.041 |
  | `dep_delay_s` | 0.028 (same in both) | |

  The marginal associations are weak but positive, and they are weaker at 60 s. This is a construction sanity
  check, not evidence of MAE gain: the target is heaped and noisy, and GBMs can use interactions such as residual
  × segment length. The predictive value is **not measured** yet.

## 4. Remaining leakage and timestamp ambiguity

1. **Event time ≠ availability time.**
   - LAMP times are post-processed estimates: GTFS-RT first, then TransitMaster.
   - Even the 0 s scenario assumes the live system would have seen the same timestamp.
   - The 60 s scenario is a constant simulated delay. Real latency is unknown and variable.
2. **Prediction trigger.** `dep_delay_s` and t0 assume the departure event triggers the prediction at its own
   event time. If the departure arrives late, part of the segment has already elapsed. This is not modeled.
3. **Row selection uses future information.** This applies to the whole dataset, not just these features:
   - Eligibility requires the target row's own arrival and `0 ≤ tt ≤ 7200`.
   - The day-level `is_complete_day` flag uses end-of-day data.
   - This affects which rows are scored, not the feature values. It must be kept in mind for any live-coverage
     claim.
4. **Distance measure.** With sequence gaps, `up_stops_back` is a sequence distance, not a count of physical
   stops. Gaps are rare: 30 instances in weeks 4-7.
5. **Outliers.** Large departure delays above 1 h are unverified.

No feature uses the target row's own arrival, stop-k events, downstream events, other vehicles, or another
service date. The audit verifies this directly on every row.

## 5. Readiness

- **Ready for model training on weeks 2-7** with the existing rolling-origin folds (weeks 4-7):
  - rows are 1:1 with `features.parquet`;
  - the values do not depend on the fold;
  - NaN is preserved;
  - all audits pass.
- **Not ready for week 8.** The table stops at week 7 by design. Extending it means changing `LAST_DATE` /
  `WEEKS` and rerunning `build_features.py` for week 8, and that should happen only after the model is frozen.
- **Not valid for multi-segment ETA as they stand.** For a downstream segment, these features depend on that
  segment's own t0. An ETA must freeze the feature state at the origin t0.

## 6. Recommendations for the next modeling session

1. **Main experiment.** Static features + `dep_delay_s` + `up_resid_last`, `up_age_s`, `up_stops_back`,
   `up_resid_mean3`, `up_n_mean3` (NaN kept).
   - Model: LightGBM residual on Baseline B, same hyperparameters as the static model.
   - Evaluation: weeks 4-7, same rows.
   - Compare against static LightGBM and Baseline B, with the paired day bootstrap.
2. **Use `_lat60` as the primary (conservative) result** and `_lat0` as the optimistic upper bound. Never mix the
   suffixes within one model. Report the 0 → 60 s gap as the value of low latency.
3. **Ablations:** departure delay only; upstream only; both. This separates the "already late" signal from the
   "current conditions on this trip" signal.
4. **Slices:**
   - `up_status` and age bins;
   - immediate vs older observation;
   - the error-analysis groups where static gains concentrated: historical median ≥ 60 s, P90 − median ≥ 40 s,
     last segment, weekday peaks, 15:00;
   - Silver Line routes, because of their low coverage.
5. **Ridge, if kept:** impute 0 plus the availability indicator, and winsorize `dep_delay_s` (training quantiles
   only).
6. **Later candidates** (not built):
   - **Dwell at k−1 and delay change since the last upstream stop.** At 60 s latency, both need the arrival at
     k−1 to be ≥ 60 s old, so they must use the same availability rule.
   - **Previous bus.** Lowest priority: often stale, and dependent on other vehicles' timing.
