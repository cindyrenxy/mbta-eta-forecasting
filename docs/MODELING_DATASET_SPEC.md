# Modeling Dataset and Feature Specification (Draft)

Last updated: 2026-10-16 (design). Status: **historical design document**, kept as a record.

> **Publication note (2026-11-29).** A static pipeline was implemented on 2026-11-04 (`modeling/`). Where this document
> differs, the code and [modeling/README.md](../modeling/README.md) are authoritative:
> - **Fallback:** implemented as segment → route × hour → global, not stop-pair → route-direction → global.
> - **Features:** `baseline_level`, `segment_id`, distance, and the Section 4D dynamic features are not in the model.
>   Upstream-residual and departure-delay features exist experimentally in `modeling/realtime/` and were not evaluated
>   in the formal pipeline.
> - **CatBoost** was planned and not implemented. Ridge, LightGBM and XGBoost were.
> - **Folds** 4-7 were used. Week 8 is reserved, with prior descriptive-EDA exposure; see the
>   [Milestone 1 report](MILESTONE_1_REPORT.md).
> - 8-week counts and quantiles quoted here (for example 16,684,541 rows, 668 s) include Week 8.
> - `eda/mbta_eda.ipynb` and the 8-week EDA tables are not published for that reason.

Related documents:
- `docs/DATA_DICTIONARY.md`: raw columns and how stop events become segments.
- `eda/mbta_eda.ipynb`: the evidence behind the choices below.

## 1. Prediction task

| Item | Decision |
|---|---|
| Unit | One eligible segment traversal: a bus moving from stop *k-1* to stop *k* on one trip |
| Prediction time `t0` | The observed departure from stop *k-1* (`prev_departure_sec`) |
| Target | `travel_time_seconds` = arrival at *k* − departure at *k-1*, in seconds |
| Primary formulation | **Residual**. Predict `target − baseline`, where `baseline` is the as-of segment × day type × time period median (Section 4C) |
| Comparison formulation | **Direct**. Predict `target` itself, with `baseline` included as a feature |
| Primary metric | MAE |
| Secondary metrics | RMSE, median AE, P90 absolute error, mean signed error (bias) |

## 2. Modeling population (row eligibility)

These rules are the same as in `eda/build_eda_tables.py` (`elig`). On 8 weeks they keep 16,684,541 rows.

1. Complete service day (`is_complete_day`).
2. Not a rail-replacement shuttle (`route_id NOT LIKE 'Shuttle%'`).
3. Not the first stop of a trip (`stop_sequence > 1` and `point_type` is not `start`).
4. Target present (`travel_time_seconds IS NOT NULL`). Missing targets are never imputed.
5. Departure at the previous stop observed (`has_prev_departure`). Otherwise the target spans several segments.
6. `0 ≤ target ≤ 7200` s.
7. ~~De-duplicate the 873 rows that share `(service_date, trip_id, stop_sequence, vehicle_label)`.~~ **Resolved (2026-11-04):** none of these rows is eligible (they have no observed times), so no de-duplication is applied. Checked in `modeling/outputs/dataset_checks.csv`.

**Rows that are kept but flagged:**
- `is_zero_target` (tt = 0): 4.0%.
- `is_long_target` (tt > 1800 s).
- `route_missing_group` (route-level target missingness: <5%, 5-10%, 10-20%, ≥20%).

The route missingness group is computed on training weeks only and is used for evaluation slices, not as a feature.

## 3. Splits and point-in-time ("as-of") rules

- Weeks run Monday to Sunday. Week 1 starts 2026-08-17.
- **Historical aggregates for a row in week *w* use eligible rows from weeks `< w` only** (expanding window).
- Week 1 has no history. It is a warm-up week and never a training row.
- **Dynamic features** use only events whose timestamp is `≤ t0` on the same service date.
- Optional latency sensitivity: use only events with timestamp `≤ t0 − 60 s`.

| Fold | Training rows | Evaluation rows | Purpose |
|---|---|---|---|
| F5 | weeks 2-4 | week 5 | Model selection (rolling origin) |
| F6 | weeks 2-5 | week 6 | Model selection |
| F7 | weeks 2-6 | week 7 | Model selection and hyperparameter tuning |
| Final | weeks 2-7 | week 8 | One-time test. No decisions are made on week 8 |

Expected rows: about 2.0-2.1M eligible rows per week. F7 trains on about 10.4M rows.

## 4. Feature specification

**Column legend**
- **Use** says which model types use the feature:
  - R = Ridge (residual target only)
  - G-res = gradient boosting with the residual target
  - G-dir = gradient boosting with the direct target
- **Stage** says when the feature enters:
  - B1 = first benchmark (essential)
  - Abl = later ablation study
  - Exp = experimental

### A. Static / spatial (known from the schedule)

| Feature | Source column(s) | Transformation | Type | Missing handling | Available at `t0` | Leakage risk | Use | Stage |
|---|---|---|---|---|---|---|---|---|
| `route_id` | `route_id` | none | categorical (152) | none | Yes | None | G-res, G-dir | B1 |
| `direction_id` | `direction_id` | none | int 0/1 | none | Yes | None | R, G | B1 |
| `segment_id` | `route_id, direction_id, previous_stop_id, stop_id` | string concatenation | categorical (~11.2k) | Unseen segment becomes its own level, or is left out for Ridge/XGBoost | Yes | Low, but high cardinality risks overfitting | G-dir (CatBoost/LightGBM); G-res in ablation | B1 (CatBoost), Abl (others) |
| `stop_sequence` | `stop_sequence` | none | int | none | Yes | None | R, G | B1 |
| `is_timepoint` | `timepoint_id` | `IS NOT NULL` | bool | none | Yes | None | R, G | B1 |
| `plan_tt` | `plan_travel_time_seconds` | none | float | GBM: NaN. Ridge: training median plus `has_plan` | Yes | None | R, G | B1 |
| `has_plan` | `plan_travel_time_seconds` | `IS NOT NULL` | bool | none | Yes | None | R, G | B1 |
| `route_pattern_typicality` | same | none | int (1-3) | none | Yes | None | G | Abl |
| `plan_stop_count` | same | none | int | none | Yes | None | G | Abl |
| `stop_pair_n_routes` | stop pair, routes | number of routes serving the stop pair in history | int | 0 if unseen | Yes (as-of) | Low | G | Abl |
| `segment_distance_m` | GTFS static `stops` | haversine between stop coordinates | float | NaN | Yes | None | R, G | Abl (needs GTFS static data; see Section 8) |

### B. Temporal (from the schedule and calendar)

| Feature | Source column(s) | Transformation | Type | Missing handling | Available at `t0` | Leakage risk | Use | Stage |
|---|---|---|---|---|---|---|---|---|
| `minute_of_day` | `plan_stop_departure_sam` | `(sam / 60) % 1440` | float | none | Yes | None | G | B1 |
| `time_period` | derived `hour` | 6 bins (early, am_peak, midday, pm_peak, evening, night) | categorical | none | Yes | None | R (one-hot), G | B1 |
| `day_type` | `service_date` | Weekday / Saturday / Sunday | categorical | none | Yes | None | R (one-hot), G | B1 |
| `dow` | `service_date` | day of week, 0-6 | int / categorical | none | Yes | None | G | B1 |
| `is_holiday` | `service_date` | holiday calendar lookup | bool | none | Yes | None (only Labor Day is in training) | R, G | B1 |
| `time_period × day_type` | derived | interaction | one-hot | none | Yes | None | R | B1 |

**Excluded on purpose:**
- `week`, `service_date`, `schedule_period`: they would let models extrapolate a trend.
- `start_time`: redundant with `minute_of_day`.

### C. Historical aggregates (as-of: weeks `< w`, eligible rows only)

| Feature | Definition | Type | Missing handling | Available at `t0` | Leakage risk | Use | Stage |
|---|---|---|---|---|---|---|---|
| `seg_median_hist` | Median target of the segment | float | Fall back to stop-pair, then route-direction, then global median | Yes | **High** if it includes week *w* or later | R, G | B1 |
| `seg_p90_hist` | 90th percentile of the segment | float | Same fallback | Yes | High (same reason) | R, G | B1 |
| `seg_n_hist` | Number of segment observations | int, `log1p` for Ridge | 0 | Yes | Low | R, G | B1 |
| `cell_median_hist` | Median of segment × day type × time period (cell) | float | If the cell has fewer than 10 rows, use `seg_median_hist` | Yes | High (same reason) | G-dir feature | B1 |
| `baseline` | `cell_median_hist` after fallback. This is the residual model's offset | float | Full fallback chain, never NULL | Yes | High (same reason) | All | B1 |
| `baseline_level` | Which fallback level `baseline` came from | categorical (cell / segment / stop pair / route-direction / global) | none | Yes | None | G; slicing | B1 |
| `seg_median_recent3w` | Segment median over weeks *w−3* to *w−1* | float | Use `seg_median_hist` | Yes | High (same reason) | R, G | Abl |
| `seg_iqr_hist` | Segment IQR | float | Use the fallback level's IQR | Yes | High (same reason) | R, G | Abl |

**Notes**
- The residual target is `target − baseline`.
- Because aggregates are as-of, a training row in week 2 sees only one week of history while the week-7 evaluation rows see six. This maturity mismatch is a known trade-off (Section 8).
- In the rolling-origin EDA check, recent-window medians were better by 0-0.13 s, and shrinkage changed MAE by less than 0.01 s. A hierarchical model is therefore not planned.

### D. Dynamic / operational (same service date, timestamps `≤ t0`)

**Definition used below.** `resid(e)` for an earlier event *e* means `tt(e) − baseline(e)`, where `baseline(e)` uses the same as-of tables as the current row.

| Feature | Source column(s) | Transformation | Type | Missing handling | Available at `t0` | Leakage risk | Use | Stage |
|---|---|---|---|---|---|---|---|---|
| `prev_bus_resid` | other vehicles on the same segment | `resid` of the latest traversal whose arrival at *k* is `≤ t0` | float | NaN (GBM). Ridge: 0 plus missing flag | Yes in principle. LAMP arrivals are reconstructed after the fact, so a live system would have latency | **Medium** | R, G | Abl (first dynamic set) |
| `prev_bus_gap_s` | same | `t0 −` that bus's arrival at *k* | float | NaN | Yes | Medium | R, G | Abl |
| `n_bus_30m` | same | traversals of the segment completed in `[t0 − 30 min, t0]` | int | 0 | Yes | Medium | G | Abl |
| `upstream_resid` | same trip, row *k-1* | `resid` of the previous segment of this trip, if that segment is eligible | float | NaN / 0 plus flag | Yes (it ended before `t0`) | Low | R, G | Abl (first dynamic set) |
| `upstream_resid_mean3` | same trip | mean of up to 3 previous segment residuals | float | NaN | Yes | Low | G | Abl |
| `dep_delay_prev_stop` | `stop_departure_seconds`, `plan_stop_departure_sam` at *k-1* | `prev_departure_sec − plan_departure_sec(k-1)` | float | NaN | Yes | Low | R (winsorized), G | Abl (first dynamic set) |
| `prev_stop_dwell` | `stopped_duration_seconds` at *k-1* | none | float | NaN | Yes | Low | G | Abl |
| `prev_stop_headway` | `route_direction_headway_seconds` at *k-1* | none | float | NaN | Yes, as long as it refers to stop *k-1* | Medium (exact definition not fully documented) | G | Exp |
| `corridor_resid_15m` | same route-direction | mean `resid` of traversals completed in `[t0 − 15 min, t0]` | float | NaN | Yes | Medium | G | Exp |

**Explicitly excluded** (not known at `t0`):
- Anything measured at stop *k* or later: arrival, departure, `stopped_duration_seconds`, `route_direction_headway_seconds`, `gtfs_*_dt`, `tm_actual_*`.
- `is_full_trip`, `stop_count`, `point_type = 'end'`.
- Timestamp-source flags. These are used for slicing only.
- Raw `latitude`/`longitude` at row *k*. These are vehicle positions, not stop coordinates.

## 5. Proposed modeling dataset schema (one row per eligible traversal)

| Group | Columns |
|---|---|
| Keys | `service_date`, `week`, `route_id`, `direction_id`, `trip_id`, `vehicle_label`, `stop_sequence`, `previous_stop_id`, `stop_id`, `segment_id` |
| Time | `t0_sec` (= `prev_departure_sec`), `plan_departure_sec` |
| Target | `target_tt`, `baseline`, `target_resid` (= `target_tt − baseline`) |
| Features | the B1 features from Section 4, plus ablation features in separate columns |
| Flags (not features) | `is_zero_target`, `is_long_target`, `has_gtfs_rt_arrival`, `has_transitmaster_arrival`, `route_missing_group`, `seg_freq_bucket`, `baseline_level` |
| Split | `fold_role` per fold (train / eval / unused) |

Storage plan: one Parquet file per evaluation fold (or per week) under `modeling/data/`, which is git-ignored.

## 6. Preprocessing

### Shared across all models

| Step | Rule |
|---|---|
| Eligibility | Section 2. Identical evaluation rows for every model and baseline |
| Missing target | Never imputed. The row is simply not in the population |
| Missing features | GBMs: NaN. Ridge: see below. A historical feature is never NULL thanks to the fallback chain |
| Outliers | Keep every row. Sensitivity run: cap the training target at the training-fold P99.9 (668 s on 8 weeks; recomputed per fold). The evaluation target is never capped |
| Zero targets | Kept. Sensitivity run: drop zeros from training only |
| Historical aggregates | As-of expanding window (Section 3), computed in DuckDB |
| Dynamic features | Window functions over the same service date with `timestamp ≤ t0` |
| Splits | Rolling-origin folds F5-F7, then the final test (Section 3) |

### Model-specific

| Model | Target | Categorical handling | Numeric handling | Notes |
|---|---|---|---|---|
| Ridge | residual | One-hot for `time_period × day_type`, `is_holiday`, `direction_id`, `has_plan`. **No** segment or route one-hot | Standardize with training-fold mean and std. `log1p(seg_n_hist)`. Winsorize dynamic features at training P1/P99. Impute missing dynamic features with 0 plus an indicator | Interpretable coefficients for the time and dynamic effects |
| LightGBM | residual and direct | `category` dtype for `route_id`, `time_period`, `day_type`; `segment_id` in ablation | No scaling. NaN handled natively | `objective='l1'` (Huber in sensitivity) |
| XGBoost | residual and direct | `enable_categorical=True` (hist) for low-cardinality categoricals; no raw `segment_id` | No scaling. NaN handled natively | `objective='reg:absoluteerror'` |
| CatBoost | residual and direct | Native `cat_features`: `route_id`, `segment_id`, `time_period`, `day_type` (ordered target statistics) | No scaling | `loss_function='MAE'` |

Every model is scored against the same baselines on the same rows. Results are reported per fold and as the mean over folds.

## 7. Evaluation slices

- Route missingness group
- Time period
- Day type
- Segment frequency bucket (`seg_n_hist`)
- Segment length bucket (`seg_median_hist` quantiles)
- Timepoint versus non-timepoint
- Timestamp source
- `baseline_level` (how many rows needed a fallback)
- Zero and long targets

## 8. Open decisions

1. **Duplicate rows.** Proposed: keep the smallest `tm_pullout_id` per `(service_date, trip_id, stop_sequence, vehicle_label)`. This affects 873 rows.
2. **Aggregate maturity.** Options:
   - Strict expanding window, with week 1 as warm-up (proposed).
   - Leave-one-week-out within the training weeks, which uses future training weeks.
   - Using only weeks 3-6 as training rows, so every row has at least 2 weeks of history.
3. **Historical aggregate granularity.** Weekly as-of (proposed; simple) or daily as-of (more realistic, more compute).
4. **`segment_id` as a raw categorical.** CatBoost only (proposed), or also LightGBM.
5. **Segment distance.** Download GTFS static stops for true coordinates (a new, small download), or drop distance (it carries weak signal: ρ = 0.25).
6. **Latency buffer for dynamic features.** None (primary) with a 60 s sensitivity run (proposed), or 60 s as the primary setting.
7. **Training on summer weeks.** Keep weeks 2-3 (summer schedule) in training (proposed). Fall-only training improved the week-7 baseline by only about 0.1 s.
8. **Compute.** Full-size GBM training (about 10M rows) should run on the Mac. Hyperparameter search uses a 20% trip-level sample of the training rows.
