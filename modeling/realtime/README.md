# Real-time features: same-trip upstream residuals and departure delay

> **Experimental (publication note, 2026-11-29).** These features were built and leakage-tested only. They were **not** used by or
> evaluated in the formal modeling pipeline, and nothing here is a real-time system. Planned for Milestone 2.

Leak-safe operational features for the segment travel-time task (predict `arrival(k) − departure(k−1)` at
`t0 = departure(k−1)`). The builder only constructs and validates the features. It trains no model and does not
touch `modeling/data/features.parquet`, the predictions or the model artifacts. Results: [`REPORT.md`](REPORT.md).

## Commands

```bash
# Prerequisite: modeling/data/features.parquet (uv run python modeling/build_features.py)
uv run python modeling/realtime/build_realtime_features.py      # ~30 s on an 8-core M-series Mac
uv run python modeling/realtime/test_realtime_features.py -v    # 13 synthetic tests, < 1 s, no real data
```

| Output | Content |
|---|---|
| `modeling/data/realtime_features.parquet` | 12,490,850 rows (weeks 2-7), 1:1 with `features.parquet` on `row_id` (git-ignored, regenerable) |
| `outputs/leakage_audit.csv` | Row-integrity, provenance and independent-recomputation checks (all must pass, or the script stops) |
| `outputs/coverage_by_week.csv` | Coverage per week, plus weeks 2-7 and 4-7 totals, per latency |
| `outputs/coverage_by_route.csv` | Coverage per route and latency (weeks 2-7) |
| `outputs/status_by_week.csv` | Row counts per availability status, week and latency |
| `outputs/feature_distribution.csv` | Non-null count, mean and quantiles of each feature (weeks 2-7) |
| `outputs/signal_check_weeks_2_3.csv` | Spearman correlation with the target residual, weeks 2-3 only (sanity check, not selection) |

Using the features: `features.parquet JOIN realtime_features.parquet USING (row_id)`, then choose **one** latency
suffix (`_lat0` or `_lat60`) per experiment. The table holds no target column.

## Inputs, population and split semantics

- Rows are exactly the eligible rows of `features.parquet` (weeks 2-7, `has_prev_departure` required, `0 ≤ tt ≤
  7200`). Every row is kept, and missing real-time values stay NULL / NaN.
- Raw files read: 2026-08-24..2026-10-04 (weeks 2-7), only for the scheduled departure at stop k−1.
  **Week 8 is never opened** (asserted in `raw_files()`; `features.parquet` itself ends at week 7).
- Upstream observations are other eligible rows of the same trip instance on the same service date. Their
  residuals use their own as-of `baseline_cell` (weeks `< w`), so nothing depends on the evaluation fold. For
  fold k, a row in week w < k has the same feature values as in any other fold. The weeks 4-7 rolling-origin
  setup is therefore unchanged.

## Timing rules

- **Trip instance:** `(service_date, trip_id, vehicle_label)`. `vehicle_label` separates multi-vehicle trips, and
  `service_date` separates trip ids that repeat every day.
- **Order:** `stop_sequence` only. `stop_id` is never used for matching, so loops that revisit a stop are safe.
- **Clock:** `t0_sec`, arrivals and `plan_stop_departure_sam` are all seconds after local midnight of
  `service_date` (service day 03:00-27:00, up to 98,158 s in the data). Comparisons therefore never cross a date
  boundary.
  - Verified: no `|dep_delay| > 12 h` (a wrap-around would show up as about ±86,400 s).
  - Delays are continuous for rows whose t0 or scheduled time is after 24:00.
  - No DST change falls in the window (DST ends 2026-11-01).
- **Upstream observation u for target row r:** an eligible row with u in the same instance and
  `u.stop_sequence < r.stop_sequence`.
- **Completion time** of u: its arrival at stop u, `u.t0_sec + u.tt`.
- **Availability at latency L:** `completion + L ≤ r.t0_sec`. The boundary is inclusive, so an event with
  completion + L = t0 counts.
- **Newest observation:** the available u with the highest `stop_sequence`.
  - Arrival times are monotone in `stop_sequence` within every instance (0 violations among eligible rows), so
    this is also the most recent observation in time.
  - The sequence condition is enforced anyway, so a timestamp error can never pull in a downstream event.

### Event time vs ingestion time

- LAMP stores **event times** only: estimated arrival and departure times, post-processed from GTFS-RT and
  TransitMaster. It has no feed, publish or ingest timestamp.
- A production system learns of an event later than it happened, and by an unknown, variable amount.
- `_lat0` is therefore an optimistic upper bound: an event is usable the moment it happens.
- `_lat60` is a **simulated** constant 60 s delay, not a measured production latency.
- Measuring real latency would need archived GTFS-RT feeds with header timestamps.

### Departure delay and the prediction trigger

- `dep_delay_s` uses only the departure event that defines t0 and the static schedule.
- It assumes that this departure event triggers the prediction. If the departure itself reached the system
  with latency L, the prediction would really be issued at `t0 + L`, after part of the segment has elapsed.
  That case is not modeled.
- `dep_delay_s` is identical in both scenarios.

## Data dictionary (`realtime_features.parquet`)

`{L}` is the latency in seconds: 0 or 60. Columns marked **meta** are provenance or diagnostics: do not use them
as model inputs.

| Column | Type | Definition | Missing |
|---|---|---|---|
| `row_id`, `week`, `service_date`, `route_id`, `direction_id`, `trip_id`, `vehicle_label`, `stop_sequence` | keys | Same values as `features.parquet` | never |
| `t0_sec` | int, meta | Prediction origin: observed departure from stop k−1, in seconds after service-date midnight | never |
| `prev_plan_departure_sec` | int, meta | Scheduled departure at stop k−1 (`plan_stop_departure_sam` of the previous raw event in the instance, the same event that defines t0) | never in weeks 2-7 |
| `dep_delay_s` | float | `t0_sec − prev_plan_departure_sec`. Positive means late. Not winsorized: 0.02% of rows (243 instances) have \|delay\| > 1 h | NULL if no schedule (0 rows) |
| `up_n_eligible_upstream` | int, meta | Number of eligible rows of the same instance with a lower `stop_sequence`, regardless of time | never |
| `up_available_lat{L}` | bool | At least one upstream observation is available at latency L | never |
| `up_status_lat{L}` | str, meta | `available`; `no_eligible_upstream` (first eligible row of the instance); `not_yet_available` (upstream rows exist, but none completed by `t0 − L`) | never |
| `up_resid_last_lat{L}` | float | `tt − baseline_cell` of the newest available upstream observation, using **that** segment's as-of cell median | NaN if unavailable |
| `up_age_s_lat{L}` | float | `t0_sec −` completion time of that observation. Always ≥ L | NaN if unavailable |
| `up_stops_back_lat{L}` | int | `stop_sequence − up_obs_stop_sequence`. A value of 1 means the immediately preceding segment (k−2 → k−1); sequence gaps make it a sequence distance | NaN if unavailable |
| `up_resid_mean3_lat{L}` | float | Mean residual of the up to 3 newest available upstream observations | NaN if unavailable |
| `up_n_mean3_lat{L}` | int | Number of observations in that mean (0-3) | 0 |
| `up_n_available_lat{L}` | int | Number of available upstream observations | 0 |
| `up_obs_stop_sequence_lat{L}` | int, meta | `stop_sequence` of the newest available observation | NULL if unavailable |
| `up_obs_arrival_sec_lat{L}` | int, meta | Completion time of the newest available observation | NULL if unavailable |
| `up_mean3_max_arrival_sec_lat{L}` | int, meta | Latest completion time among the observations in the mean, used by the audit | NULL if unavailable |

Missing handling for models: the GBMs take NaN natively. A linear model needs an indicator (`up_available_lat{L}`)
plus an imputed value (0 is the natural residual default).
