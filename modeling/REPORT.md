# Model Results: Static, Calendar and History Features

Date: 2026-11-04. Data: eligible segment traversals, weeks 1-7 (2026-08-17 to 2026-10-04).
**Week 8 was not read by these scripts.** All numbers come from `modeling/outputs/*.csv`; the workflow is described in
[`README.md`](README.md).

> **Publication note (2026-11-29).** Historical record of the 2026-11-04 runs. Weeks 4-7 are development/validation.
> Week 8 was exposed earlier through descriptive EDA ([Milestone 1 report](../docs/MILESTONE_1_REPORT.md)). The hourly
> baseline H, added later, narrows the gain to +0.196 s
> ([diagnostics](baseline_terminal_diagnostics/REPORT.md)). Links to `eda/outputs/expanded/` refer to tables that are
> not published because they include Week 8 statistics.

## 1. Population and missingness

- Eligibility is unchanged from the EDA (`dataset_funnel.csv`). Of 17,161,448 stop events in weeks 1-7:
  - 157,744 are on shuttle routes;
  - 572,480 are first stops of a trip;
  - 1,186,493 have no target;
  - 692,877 have a target that spans several segments (no observed departure at the previous stop);
  - 1 has a target outside 0-7200 s.

  That leaves **14,551,853 eligible rows**. Missing targets are never imputed.
- Eligibility rate (in-scope rows that are eligible):
  - by week: 88.1-89.1%;
  - by day type: weekday 88.9%, Saturday 87.5%, Sunday 88.0%;
  - by route: from 50% to 96%, with the median route at 88.6%.

  The by-week and by-route numbers come from an ad hoc weeks 1-7 audit query. The by-day-type numbers come from
  `eda/outputs/expanded/missing_representativeness.csv`, which covers all 8 weeks. Missingness is mostly a
  route-level property.
- **Duplicates.** 854 `(service_date, trip_id, stop_sequence, vehicle_label)` keys have two rows that differ
  only in `tm_pullout_id` and schedule fields. None of them is eligible, because those rows have no observed
  arrival. De-duplication is therefore a no-op for modeling, and no row was removed.
- **Feature missingness.** Only `plan_tt` (0.79%) and `seg_p90_hist` (0.06%, segments unseen in history) can be
  NULL. GBMs use NaN natively. Ridge uses training-median imputation plus a `has_plan` flag. No row is dropped
  because a feature is missing.

## 2. Model comparison

The table shows MAE and other metrics in seconds, on identical rows. "vs A / vs B" is the change in MAE against
Baseline A (segment median) and Baseline B (segment × day type × time period median). Negative means better.

**Week 7 (primary validation, 2,118,668 rows; training weeks 2-6)**

| Model | MAE | RMSE | P90 AE | vs A | vs B | Days better than B |
|---|---|---|---|---|---|---|
| Baseline A: Segment Median | 15.430 | 44.13 | 37.0 | — | +0.718 (+4.9%) | 0/7 |
| Baseline B: Segment × Day Type × Period Median | 14.713 | 42.47 | 35.0 | −0.718 (−4.7%) | — | — |
| Ridge, residual (A or B reference; identical fit) | 15.571 | 41.38 | 35.3 | +0.140 | +0.858 (+5.8%) | 0/7 |
| LightGBM, direct | 14.440 | 41.31 | 34.7 | −0.991 | −0.273 (−1.86%) | 7/7 |
| LightGBM, residual on A | **14.437** | 41.41 | 34.7 | −0.993 | −0.276 (−1.87%) | 7/7 |
| LightGBM, residual on B | 14.445 | 41.37 | 34.7 | −0.986 | −0.268 (−1.82%) | 7/7 |
| XGBoost, direct | 14.504 | 41.55 | 34.8 | −0.927 | −0.209 (−1.42%) | 7/7 |
| XGBoost, residual on A | 14.498 | 41.56 | 34.8 | −0.933 | −0.215 (−1.46%) | 7/7 |
| XGBoost, residual on B | 14.480 | 41.46 | 34.8 | −0.950 | −0.232 (−1.58%) | 7/7 |

**Rolling origin, mean over evaluation weeks 4-7 (28 days)**

| Model | MAE | vs B | Daily paired difference vs B, mean [95% CI] | Days better |
|---|---|---|---|---|
| Baseline A | 15.242 | +0.582 | +0.551 [+0.444, +0.657] | 1/28 |
| Baseline B | 14.660 | — | — | — |
| Ridge, residual | 15.534 | +0.874 | +0.876 [+0.787, +0.965] | 0/28 |
| LightGBM, direct | 14.416 | −0.243 (−1.66%) | −0.232 [−0.270, −0.194] | 28/28 |
| LightGBM, residual on A | 14.414 | −0.246 (−1.68%) | −0.234 [−0.273, −0.194] | 28/28 |
| LightGBM, residual on B | 14.410 | −0.249 (−1.70%) | −0.237 [−0.282, −0.191] | 27/28 |
| XGBoost, residual on B | 14.446 | −0.214 (−1.46%) | −0.203 [−0.241, −0.166] | 27/28 |

Notes on the table:
- **XGBoost direct and residual-on-A were run on week 7 only.** XGBoost's `reg:absoluteerror` took about
  35-55 min per model here.
- The 95% CI is a t-interval over daily differences. Days within a week are correlated, so treat it as
  approximate.
- Per-week improvement of LightGBM (residual on B) over Baseline B: −0.145 s (week 4, trained on 2 weeks),
  −0.303 s (week 5), −0.280 s (week 6), −0.268 s (week 7).

## 3. Findings

1. **The gain is consistent but modest.**
   - The best GBMs beat Baseline B by 0.21-0.28 s (1.5-1.9%) on every validation week. The only losing day in 28
     is Labor Day (2026-09-07, +0.06 s).
   - For scale, Baseline B itself beats Baseline A by 0.72 s.
   - With static, calendar and history features only, the GBMs mostly refine the median lookup. This is a real
     but small improvement.
2. **No clear evidence of a difference between direct and residual formulations** (within 0.01 s), likely because both baselines are also
   features of the direct model. LightGBM beats XGBoost by about 0.035 s, with untuned parameters (LightGBM
   leaf-wise with 127 leaves; XGBoost depth 8) and about 5× less training time.
3. **The gains concentrate where the median lookup is weakest.** Week-7 MAE change vs Baseline B (LightGBM,
   residual on B):

   | Slice | Change |
   |---|---|
   | Weekday AM peak | −0.45 s (−2.6%) |
   | Weekday PM peak | −0.39 s (−2.2%) |
   | Saturday | −0.09 s |
   | Sunday | −0.06 s |
   | Weekend midday | +0.07 / +0.08 s (slightly worse) |
   | Segments with typical time ≥ 60 s | −1.09 s (−2.7%) |
   | Segments with typical time < 10 s | 0.00 s (the 5.5 s timestamp-resolution floor) |
   | Last segment of a trip (terminal-adjacent) | −2.03 s (−4.3%), but MAE is still 45.8 s there |

   117 of 120 routes with at least 5,000 rows improve; the median route improves by 1.5%.
4. **The loss must match the metric.**
   - Ridge (squared error) predicts conditional means. It has the lowest bias (−0.8 s vs about −5 s for the
     median-type models) and a competitive RMSE (41.4). Its MAE (15.57), however, is worse than even Baseline A.
   - In the other direction, all L1 models under-predict the mean, which matters if ETAs are summed over many
     segments.
5. **Temporal generalization is stable.** No fold shows degradation.
   - The early-stopping rounds vary a lot (71-1,341). Folds 4 and 5 stop early: their holdout weeks (3 and 4)
     fall around the 2026-09-06 schedule change and Labor Day, and they have only 1-3 weeks of training rows.
   - Fold 4 also has the smallest gain.

## 4. Verification

- `dataset_checks.csv`, all checks passed:
  - eligible rows = 14,551,853;
  - the target equals arrival − previous departure on 100% of rows;
  - `previous_stop_id` equals the lagged stop on 100% of rows;
  - 0 eligible duplicate keys;
  - 0 eligible placeholder vehicle labels;
  - `row_id` is unique;
  - no NULL baselines.
- **Leakage**:
  - As-of statistics use weeks `< w` only.
  - An independent numpy recomputation of the segment median for 300 random rows matched exactly (max difference 0).
  - Week-7 baseline MAEs reproduce the EDA values exactly (15.430258 / 14.712668).
  - Early stopping uses the last training week, never the evaluation week.
  - Feature columns are asserted disjoint from target, time and row identifiers.
- **Comparable populations**: `evaluate.py` asserts that every model and baseline is scored on exactly the same
  rows of each evaluation week, with no missing predictions.
- **Week 8**: `build_features.py` only opens daily files up to 2026-10-04 and asserts `max(week) = 7`.
  `train_models.py` and `evaluate.py` assert `week <= 7`.
- **Smoke test** (`SMOKE_TEST=1`, 2% trip sample): ran end to end. Its numbers are not reported as results.
- **Fix made during this run**:
  - Problem: the first Ridge run used a float32 design matrix with a full (collinear) one-hot encoding. Week 5
    produced unstable coefficients (MAE 36.7 s for one of two mathematically equivalent variants).
  - Fix: float64 and a dropped reference level.
  - Re-run: Ridge was retrained for all weeks and its prediction columns replaced. The two variants now agree to
    within 0.005 s. GBM predictions were not affected and were not re-run.

## 5. Limitations

- Only static, calendar and history features. There are no real-time signals yet, and that is where most of the
  remaining error is expected to be explainable (hypothesis, not tested).
- Hyperparameters are fixed and conservative, not tuned. Each GBM is refit with the round count chosen on a
  holdout one week shorter.
- Weekly as-of history means week-2 training rows see one week of history while evaluation rows see 3-6 weeks.
- In the residual LightGBM (reference B), `route_id` has the largest split-gain share (31%). It is followed by
  `seg_p90_hist`, `cell_n_hist`, `baseline_cell`, `seg_n_hist`, `baseline_seg` and `minute_of_day` (8-10% each;
  `feature_importance_week7.csv`). Split gain is not the same as the MAE contribution: ablations are needed.
  `segment_id` as a raw categorical was not tried.
- A single seed was used. LAMP timestamps are reconstructed after the fact, so a live system would see t0 with
  latency.

## 6. Recommended next experiments

1. **Real-time features**, added one at a time against LightGBM (residual on B):
   - upstream residual of the same trip;
   - previous bus on the same segment (arrived ≤ t0);
   - departure delay at stop *k-1*.

   EDA showed persistence for all three (`eda/outputs/expanded/persistence_summary.csv`). Include a 60 s latency
   sensitivity run. *(Publication note: that table includes Week 8, so it must not be used to choose features;
   recompute on weeks ≤ 7.)*
2. **Ablations**:
   - without `route_id`;
   - with `segment_id` as a categorical;
   - recent-3-week segment medians;
   - training-only P99.9 target cap;
   - dropping zero targets from training.
3. A small hyperparameter search on a 20% trip sample using weeks 5-6, then confirm on week 7.
4. Only after the model is frozen: a single evaluation on week 8.
