# MBTA Transit ETA Forecasting: Static Baseline and Residual Learning Evaluation — Milestone 1

Snapshot: 2026-11-29. This report consolidates existing results; no statistics were calculated for it. Labels used:
**[E]** empirical result, **[I]** interpretation, **[H]** untested hypothesis. Paths are repository-relative.

## 1. Problem Definition

Given the observed departure of a bus from stop *k-1* (origin t0), predict the travel time to stop *k*; and, for
multi-stop ETA, the arrival *h* stops ahead.

- **Target:** `travel_time_seconds` = arrival(k) - departure(k-1). Excludes dwell at *k*.
- **Segment:** `(route_id, direction_id, previous_stop_id, stop_id)`.
- **Trip instance:** `(service_date, trip_id, vehicle_label)`, ordered by `stop_sequence`.
- **Static:** features come only from the schedule, the calendar and history from earlier weeks.

Milestone 1 makes no real-time inference or deployment claim.

## 2. Dataset and Preprocessing

Source: MBTA LAMP bus stop events (see [DATA_LICENSE.md](../DATA_LICENSE.md)).

| Population | Count | Scope | Evidence |
|---|---|---|---|
| Raw stop events | 19,629,531 | 8 weeks (2026-08-17 to 2026-10-11) | `eda/outputs/expanded/download_manifest.csv` |
| Eligible rows | 16,684,541 | 8 weeks; count only, includes Week 8 | `eda/outputs/outliers/definition_checks.csv` |
| Raw stop events, weeks 1-7 | 17,161,448 | Development window | `modeling/outputs/dataset_funnel.csv` |
| Eligible rows, weeks 1-7 | 14,551,853 | Development window | `modeling/outputs/dataset_checks.csv` |
| Feature table, weeks 2-7 | 12,490,850 | Week 1 is history only | `modeling/outputs/feature_missingness.csv` |
| Evaluation rows, weeks 4-7 | 8,360,466 | 152 routes, 11,002 segments | `modeling/error_analysis/outputs/` |

Counts from different rows of this table describe different populations and should not be combined. (Earlier
documents quote 157 routes and 6,801 stops; those describe a 7-day sample.)

- **Eligibility.** Complete service day; not a shuttle route; not the first stop; observed departure at the previous
  stop; target present and within 0-7200 s. No imputation, capping or transformation. Eligibility and the complete-day
  flag use after-the-fact information: they determine *which rows are scored*, not feature values.
- **Duplicates.** 854 duplicated keys in weeks 1-7; none is eligible.
- **Timestamps.** Event times are post-processed estimates with about 5.5 s heaping; no ingest time exists.

Details: [DATA_DICTIONARY.md](DATA_DICTIONARY.md), [modeling/README.md](../modeling/README.md).

## 3. Historical Baselines and Residual Learning

| Name | Rule (median) | Fallback |
|---|---|---|
| A | segment | route × hour, then global |
| **B (primary)** | segment × day type × 6 time periods, cell ≥ 10 rows | the A chain |
| H (exploratory) | segment × day type × scheduled hour, cell ≥ 10 rows | B |

All use an expanding weekly as-of window (rows from weeks `< w`). H was introduced **after** errors on these
development weeks (the 15:00 pattern) had been inspected. It is an **exploratory diagnostic comparator**, with no
threshold search.

**LightGBM residual on B** (`lgbm_resid_cell`).

- Target `tt - baseline_cell`; prediction = `baseline_cell` + predicted residual. No clipping, no sample weights.
- Baselines for training rows come from earlier weeks, so residuals are forward-chained rather than in-sample. Week-2
  rows therefore see only one week of history while evaluation rows see 3-6 weeks.
- Objective L1, learning rate 0.1, 127 leaves, min leaf 200, feature/bagging fraction 0.9/0.8, L2 1.0, seed 42.
  Parameters are fixed and were not tuned. Rounds are selected by early stopping on the last training week, then refit.
- Features (15): `route_id`, `direction_id`, `stop_sequence`, `is_timepoint`, `plan_tt`, `minute_of_day`, `dow`,
  `day_type`, `time_period`, `is_holiday`, `baseline_seg`, `baseline_cell`, `seg_p90_hist`, `seg_n_hist`,
  `cell_n_hist`.
- Comparators evaluated: direct LightGBM, residual on A, Ridge, XGBoost (two XGBoost variants on week 7 only).
  CatBoost was planned and not implemented.

**[E]** Pooled differences among the three LightGBM variants are at most 0.007 s, with intervals containing zero
([`paired_comparisons.csv`](../modeling/error_analysis/outputs/paired_comparisons.csv)). There is no clear evidence of a
performance difference; this does not demonstrate equivalence, and residual learning is not shown to be better than
direct prediction. The primary variant has the lowest 4-week mean MAE; week 7 alone favors another
variant.

## 4. Temporal Evaluation Protocol

Expanding-window rolling origin, chronological, split by service date.

| Fold | Train weeks | Early stopping (fit / stop) | Evaluation week | Train rows | Eval rows | Rounds |
|---|---|---|---|---|---|---|
| 4 | 2-3 | 2 / 3 | 2026-09-07..09-13 | 4,130,384 | 1,989,824 | 71 |
| 5 | 2-4 | 2-3 / 4 | 2026-09-14..09-20 | 6,120,208 | 2,130,185 | 282 |
| 6 | 2-5 | 2-4 / 5 | 2026-09-21..09-27 | 8,250,393 | 2,121,789 | 1,079 |
| 7 | 2-6 | 2-5 / 6 | 2026-09-28..10-04 | 10,372,182 | 2,118,668 | 908 |

Statistics and models are refit per fold; the evaluation week is never used for fitting or stopping. All models are
scored on identical rows. Source: `modeling/outputs/training_runs_week*.csv`.

**Status of weeks 4-7.** Development/validation: used for model comparison and the choice of the primary variant.

**Status of Week 8 (2026-10-05 to 2026-10-11).**

- The feature, training, evaluation, error-analysis, ETA and diagnostics scripts limit their inputs to dates
  ≤ 2026-10-04 and assert it. No full Week 8 evaluation of the current models exists.
- Prior exposure: descriptive EDA over all 8 weeks (`eda/build_eda_tables.py`, whose week-8 outputs are not
  published), and a partial-day score on 2026-10-05 (actuals end at 14:34 local) in an earlier 7-day baseline that
  has been superseded ([eda/AUDIT_FINDINGS.md](../eda/AUDIT_FINDINGS.md)).
- **[I]** Week 8 can serve as a later one-time check only with this exposure disclosed.

## 5. Single-Segment Model Performance

Weeks 4-7 pooled, 8,360,466 identical rows, seconds **[E]**:

| Model | MAE | RMSE | Mean error | P90 AE | vs B |
|---|---|---|---|---|---|
| Baseline A | 15.2414 | 42.35 | -5.93 | 37.0 | +4.0% |
| Baseline B | 14.6565 | 41.03 | -5.20 | 35.0 | - |
| Baseline H (exploratory) | 14.6020 | 40.78 | -4.87 | - | -0.4% |
| Ridge, residual on B | 15.5332 | 40.19 | -0.54 | 35.2 | +6.0% |
| XGBoost, residual on B | 14.4420 | 40.18 | -4.36 | 34.6 | -1.46% |
| **LightGBM, residual on B** | **14.4057** | 40.01 | -4.26 | 34.6 | **-1.71%** |

Secondary, week 7: B 14.7127, LightGBM 14.4446 (-0.268 s, -1.82%), n = 2,118,668.

Tables: [`overall_metrics.csv`](../modeling/error_analysis/outputs/overall_metrics.csv),
[`model_comparison.csv`](../modeling/outputs/model_comparison.csv),
[`a_overall.csv`](../modeling/baseline_terminal_diagnostics/outputs/a_overall.csv). Full description:
[modeling/REPORT.md](../modeling/REPORT.md).

## 6. Static Multi-Horizon Forecasting

**Construction.** At the observed departure from stop *i*, sum *h* stored segment predictions and *h-1* as-of median
dwell estimates (route × direction × stop × day type × period, with fallbacks). Target: arrival(i+h) - departure(i).
Predictions are generated once, at the origin; features are schedule, calendar and history, so no realized future
intermediate event is used. This is static multi-step inference at a common origin, computed retrospectively from
stored segment predictions. It is not a deployed system.

**[E]** Complete windows, weeks 4-7:

| h | B MAE | LightGBM MAE | Diff | Approx. 95% CI | Days better | Windows | Coverage (candidates) |
|---|---|---|---|---|---|---|---|
| 1 | 14.66 | 14.41 | -1.7% | [-0.29, -0.21] | 27/28 | 8,360,466 | 88.8% |
| 3 | 40.89 | 39.40 | -3.6% | [-1.76, -1.19] | 26/28 | 7,159,632 | 81.7% |
| 5 | 62.46 | 59.41 | -4.9% | [-3.63, -2.42] | 26/28 | 6,129,786 | 75.6% |
| 10 | 113.59 | 106.06 | -6.6% | [-8.94, -5.94] | 26/28 | 4,084,434 | 62.9% |

- Both predictors underpredict: mean error at h=10 is -82.9 s (B) and -73.7 s (LightGBM).
- Windows with a missing intermediate event are dropped, so the scored population changes with *h*.
- **[I]** The relative gain grows with *h* mainly because LightGBM reduces cumulative bias; part of this offsets the
  dwell estimator's own negative bias.
- An oracle-dwell row is reported for diagnosis only and is flagged non-deployable in the CSV.

Details and all checks: [eta_evaluation/REPORT.md](../modeling/eta_evaluation/REPORT.md).

![ETA performance by horizon](../modeling/eta_evaluation/figures/eta_horizon_performance.png)

## 7. Residual Error Analysis and Statistical Reliability

Consolidated from [error_analysis/REPORT.md](../modeling/error_analysis/REPORT.md) and
[baseline_terminal_diagnostics/REPORT.md](../modeling/baseline_terminal_diagnostics/REPORT.md). Groups marked
*retrospective* use realized outcomes and cannot be applied prospectively.

- **Bias [E].** Mean error -5.20 s (B) and -4.26 s (LightGBM); median error near 0. **[I]** A property of L1 loss on a
  right-skewed target.
- **Tail [E].** P99 absolute error 125 to 119.6 s; the share within ±10 s falls from 68.3% to 67.1%.
- **Time [E].** Weekday peaks +0.347 (AM) and +0.343 s (PM) vs off-peak +0.253; the hourly baseline H beats LightGBM on
  weekday 15:00. Weekend midday gain is small (interval touches 0).
- **Segments [E].** Historical median ≥ 60 s: 15% of rows, 64% of the gain. Under 10 s: none. Of routes meeting the
  volume threshold, 119 of 120 improve.
- **Terminal segments [E].** 3.5% of rows, 31% of the gain. At terminals with both sources, the arrival follows
  TransitMaster (not GTFS-RT) on 71% of rows, contrary to the LAMP dictionary; a source-disagreement group carries much
  of the error. **[H]** Part of the terminal error is timestamp definition; there is no ground truth, so no causal
  claim is made.
- **Row level [E, retrospective].** 49.2% of rows improve and 50.8% worsen; the net gain comes from a minority of
  larger corrections.

![Terminal diagnostics](../modeling/baseline_terminal_diagnostics/figures/terminal_diagnostics.png)

**Finer historical baseline (exploratory) [E].** Moving from six time periods to scheduled hours (baseline H) changes
Baseline B by +0.054 s [-0.0004, 0.101] (17/28 days), with weekday gains and weekend losses from low cell support.
LightGBM improves on H by 0.196 s (about 1.3%). At weekday 15:00, H is better than LightGBM by 0.187 s
[0.115, 0.267], which points to within-period time-of-day structure as part of what LightGBM learns **[I]**. Details
and figures: [baseline_terminal_diagnostics/REPORT.md](../modeling/baseline_terminal_diagnostics/REPORT.md).

![Weekday gain by hour](../modeling/baseline_terminal_diagnostics/figures/weekday_hourly_gain.png)

**Statistical reliability.**

- Estimand: pooled (row-weighted) MAE difference on identical rows, Baseline B minus LightGBM, weeks 4-7.
- Method: paired day-cluster bootstrap, 28 service days, 10,000 resamples, seed 42.
- Result: +0.251 s [0.210, 0.289] for B; +0.196 s [0.168, 0.229] for H; improvement on 27/28 and 28/28 days.
- Weekly improvements over B: 0.145, 0.302, 0.280, 0.268 s (weeks 4-7).
- Limits: rows are not treated as independent, but days are treated as exchangeable while sharing a fold and
  week; 4 folds; week 4 used only 2 training weeks; one seed; no multiplicity correction across subgroups. Intervals
  are approximate and probably too narrow. No block-bootstrap sensitivity was run.

## 8. Limitations

1. Weeks 4-7 informed model choice; Week 8 was previously seen in descriptive EDA (Section 4).
2. Complete-window and observed-event selection.
3. Terminal timestamp ambiguity; event times only (latency not measurable); schedule provenance not checked against
   archived GTFS.
4. Persistent negative bias for multi-stop ETA.
5. Untuned parameters, one seed. Two XGBoost variants were run on week 7 only.
6. Dataset snapshot may change upstream.
7. Provenance: before this snapshot there was no version control. The training script was edited minutes after the GBM
   log ended (the Ridge fix described in [modeling/REPORT.md](../modeling/REPORT.md)), and the Ridge re-run has no
   published log. LightGBM round counts and parameters match the saved week-7 model files and log.
8. An earlier exploratory schedule-residual study is excluded because its code is not available; its numbers are not
   used here.

## 9. Reproducibility

Commands, resource estimates and warnings are in the [root README](../README.md) and
[modeling/README.md](../modeling/README.md). Environment: `pyproject.toml`, `uv.lock`, and
[`environment.json`](../modeling/outputs/environment.json). Aggregate results are committed; raw data, features,
predictions and models are not. `train_models.py` was executed on 2026-11-04 according to a local log; the remaining
scripts are documented as executed. No clean-environment re-run was done for this snapshot.

## 10. Future Research Directions

Planned (Milestone 2): temporal dependency modeling, same-trip upstream residuals, departure delay, lagged and rolling
features, dynamic multi-horizon forecasting, time series baselines, forecast uncertainty. The experimental features in
[modeling/realtime](../modeling/realtime/README.md) have been built and leakage-tested but **not evaluated** in the
formal pipeline. Any screen must use weeks ≤ 7.
