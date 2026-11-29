# Error Analysis of the Static-Feature Models, and ETA / Real-Time Feature Feasibility

Date: 2026-11-04. Scope: rolling-origin validation weeks 4-7 (2026-09-07 to 2026-10-04), 8,360,466 eligible
segment traversals, using the saved predictions from `modeling/train_models.py`. No model was retrained.
**Week 8 was not opened.** The raw files read are 2026-09-07..10-04 only, and this is asserted in the script.

> **Publication note (2026-11-29).** Historical report. "Week 8 was not opened" refers to this script only; Week 8 has prior
> descriptive-EDA exposure. Weeks 4-7 are development/validation. See the
> [Milestone 1 report](../../docs/MILESTONE_1_REPORT.md).

```bash
uv run python modeling/error_analysis/error_analysis.py   # ~1 min; writes outputs/*.csv and figures/*.png
```

## Conventions

- `error = prediction - actual`, and `improvement = |error_B| - |error_model|`. A positive value means the model is
  better.
- Percentages are relative to Baseline B MAE in the same group.
- **Primary comparison:** Baseline B (`baseline_cell`) vs LightGBM, residual on B (`lgbm_resid_cell`), weeks 4-7,
  identical rows.
- **"Pooled"** means row-weighted over all evaluation rows. It differs slightly from the equal-week mean in
  `modeling/REPORT.md`: pooled +0.251 s vs equal-week +0.249 s (section 6).
- **Week-7-only models** (`xgb_direct`, `xgb_resid_seg`) appear only in week-7 rows. Ridge `resid_seg` and
  `resid_cell` are the same fit, so only `ridge_resid_cell` is reported.
- **Groupings** use only pre-trip information (schedule, calendar, as-of history). Tables grouped by the realized
  target or the realized Baseline B error are labelled **retrospective**: they explain errors, but they are not
  groups a deployed system could know.

### Consistency checks

All checks pass (`outputs/consistency_checks.csv`):

- Per-week MAE for all 34 model-weeks matches `modeling/outputs/model_comparison.csv`: max difference 5e-5, which
  is CSV rounding.
- The equal-weighted daily difference matches `daily_paired_summary.csv` (−0.2366).
- Week-7 trip-position slices match `metrics_by_slice.csv`.
- `row_id` and `(service_date, trip_id, vehicle_label, stop_sequence)` are unique.
- Every eligible row joins exactly one raw event.
- `minute_of_day` and `hour` are derived from the scheduled departure on 100% of rows.

## 1. Overall error distribution (Analysis A)

`outputs/overall_metrics.csv`, `signed_error_quantiles.csv`, `bias_decomposition.csv`, `error_by_bin.csv`,
`figures/error_distribution.png`.

**Weeks 4-7 pooled (8,360,466 rows).** All error columns are in seconds.

| Model | MAE | RMSE | Mean error | MedAE | P90 | P95 | P99 | ≤10 s | ≤30 s | ≤60 s | vs B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline A | 15.241 | 42.35 | −5.93 | 6.00 | 37.0 | 57.0 | 134.0 | 67.7% | 87.4% | 95.5% | −0.585 (−4.0%) |
| **Baseline B** | 14.657 | 41.03 | −5.20 | 6.00 | 35.0 | 55.0 | 125.0 | 68.3% | 88.0% | 95.8% | — |
| Ridge, residual | 15.533 | 40.19 | −0.54 | 7.17 | 35.2 | 53.6 | 123.2 | 61.6% | 87.6% | 96.0% | −0.877 (−6.0%) |
| LightGBM, direct | 14.412 | 39.98 | −4.36 | 5.81 | 34.6 | 53.4 | 119.6 | 67.1% | 88.0% | 96.0% | +0.244 (+1.67%) |
| LightGBM, residual on A | 14.410 | 40.04 | −4.36 | 5.82 | 34.6 | 53.4 | 119.6 | 67.1% | 88.0% | 96.0% | +0.247 (+1.68%) |
| **LightGBM, residual on B** | **14.406** | 40.01 | −4.26 | 5.81 | 34.6 | 53.4 | 119.6 | 67.1% | 88.0% | 96.0% | **+0.251 (+1.71%)** |
| XGBoost, residual on B | 14.442 | 40.18 | −4.36 | 5.82 | 34.6 | 53.5 | 120.3 | 67.1% | 88.0% | 96.0% | +0.215 (+1.46%) |

Week 7 alone, all models: LightGBM residual on B 14.445 vs Baseline B 14.713. XGBoost direct and residual on A
reach 14.504 and 14.498 on week 7 only.

### Tail and typical errors

**LightGBM's gains do not come at the expense of large errors. The tail shrinks the most.**

- Against Baseline B, LightGBM lowers:
  - RMSE: 41.03 → 40.01;
  - P99 absolute error: 125 → 119.6 s;
  - the share of errors above 120 s: 1.07% → 0.99%.
- The cost is at the small-error end: the share within ±10 s falls from 68.3% to 67.1%.
  - Baseline B is a median of heaped integer targets, so it matches the target *exactly* on 8.8% of rows.
  - LightGBM's continuous predictions never do.

### Signed errors and the −5 s bias

- **Both L1-type predictors are median-calibrated, not mean-calibrated.**
  - The median signed error is 0.00 s (B) and +0.05 s (LightGBM).
  - LightGBM over-predicts 50.8% of rows and under-predicts 49.2%.
  - Baseline B over-predicts 44.3%, under-predicts 46.9%, and is exact on 8.8%.
- **The negative mean error is a property of the loss and of a right-skewed target, not a LightGBM defect.**
  - The mean target is 39.7 s, but the median is 21 s.
  - A retrospective "oracle" helps here: the median of each segment × day-type × period cell, computed from the
    evaluation week's *own* targets, is not a model.
    - It has mean error −3.9 s and MAE 13.51.
    - The cell *mean* oracle has mean error 0 but a worse MAE of 14.51.
  - So minimizing MAE implies a negative mean error.
  - LightGBM's mean error (−4.26 s) is smaller in magnitude than Baseline B's (−5.20 s): it partly corrects B's
    under-prediction.
  - Ridge (squared loss) is nearly unbiased (−0.54 s) but has the worst MAE.
- **A low MAE does not mean an unbiased ETA.**
  - Mean errors add over segments.
  - A multi-stop ETA built from these segment predictions would inherit roughly the sum of per-segment mean errors.
    For example, ten segments at about −4 s each give about −40 s.
  - It would need a mean-calibrated (or quantile-specific) treatment.

### Long travel times

- **Deployment-relevant grouping** (historical segment median ≥ 60 s):
  - Baseline B has mean error −12.5 s and LightGBM −9.8 s.
  - Both under-predict the mean, as expected for median predictors on skewed segments; LightGBM is less biased.
- **Retrospective grouping** (realized tt ≥ 300 s):
  - Both under-predict by about 240-250 s.
  - Conditioning on the realized target always produces this (regression to the median), so this group should not
    be read as a model-specific failure.

## 2. Time of day and day type (Analysis B)

`outputs/by_time_group.csv`, `by_time_group_week.csv`, `time_group_day_bootstrap.csv`, `by_hour_day_class.csv`,
`by_hour_day_class_week.csv`, `figures/improvement_heatmap_hour_daytype.png`.

Definitions (from `build_features.py`):
- `day_type`: Weekday / Saturday / Sunday.
- `time_period` by scheduled hour: early 3-6, am_peak 7-9, midday 10-15, pm_peak 16-18, evening 19-21, night
  otherwise.
- Labor Day (2026-09-07) is treated separately as Holiday.
- Weekend groups: morning = early + am_peak; afternoon/evening = pm_peak + evening.

The CI column is a 95% paired day-level bootstrap of the pooled improvement, resampling that group's own days.

| Group | Rows | Trips | MAE B | MAE LGBM | Improvement | Mean error B / LGBM | Days better | 95% CI |
|---|---|---|---|---|---|---|---|---|
| Weekday AM peak | 1,192,437 | 52,601 | 17.151 | 16.804 | +0.347 (+2.0%) | −7.94 / −6.15 | 19/19 | [0.264, 0.430] |
| Weekday PM peak | 1,176,944 | 52,564 | 18.107 | 17.764 | +0.343 (+1.9%) | −7.81 / −5.96 | 19/19 | [0.280, 0.403] |
| Weekday off-peak | 3,992,654 | 167,788 | 13.844 | 13.591 | +0.253 (+1.8%) | −4.79 / −3.89 | 19/19 | [0.222, 0.283] |
| Weekend morning | 399,095 | 16,665 | 11.235 | 10.977 | +0.258 (+2.3%) | −2.24 / −2.42 | 8/8 | [0.218, 0.294] |
| Weekend midday | 589,077 | 24,112 | 13.825 | 13.757 | +0.068 (+0.5%) | −3.92 / −3.91 | 6/8 | [−0.001, 0.131] |
| Weekend afternoon/evening | 562,709 | 23,284 | 13.122 | 12.956 | +0.166 (+1.3%) | −3.56 / −3.56 | 8/8 | [0.130, 0.209] |
| Weekend night | 242,953 | 10,601 | 11.558 | 11.372 | +0.186 (+1.6%) | −2.65 / −2.88 | 8/8 | [0.139, 0.244] |
| Holiday (Labor Day, 1 day) | 204,597 | 8,053 | 13.088 | 13.150 | −0.062 (−0.5%) | +0.60 / +1.08 | 0/1 | — |

### Findings

- **Weekday vs weekend.**
  - Weekdays: +0.287 s (+1.9%), 87% of the total improvement.
  - Weekends: +0.157 s (+1.2%).
  - Labor Day is the only day that regresses. Its cells are weekday medians, and both models over-predict that day
    (mean error +0.6 / +1.1 s).
- **The peak advantage reproduces, but it is modest, and the off-peak gap is smaller than the slice table suggests.**
  - Weekday AM and PM peaks improve on all 19 weekdays, in every week. Per-week AM-peak improvement:
    +0.13 / +0.38 / +0.38 / +0.45 s for weeks 4-7.
  - The paired contrast (peak minus weekday off-peak) is +0.091 s, 95% CI [0.032, 0.150]. Peak beats off-peak on
    14 of 19 weekdays.
  - Weekday midday alone (+0.324 s) is almost as large as the peaks. The off-peak average is pulled down by the
    early, evening and night hours (+0.15 to +0.27 s).
  - No single date drives a group: the best day contributes at most 10.2% of any weekday group's improvement.
- **The largest single hour is weekday 15:00** (scheduled hour, inside the repository's "midday" period):
  - +0.81 s (+4.2%), 14.2% of the total improvement on 4.4% of rows.
  - Consistent across weeks: +0.54 / +0.87 / +0.87 / +0.90 s.
  - Baseline B under-predicts this hour most (mean error −11.2 s, vs −3.8 s at 12:00). Its 10:00-15:59 cell mixes
    15:00 traffic with late-morning traffic, and LightGBM can split on `minute_of_day`.
  - This is descriptive. The mechanism (for example, school dismissal) is a hypothesis.
- **Weekend midday is the weak spot.**
  - +0.068 s, with a CI touching 0.
  - It declines across weeks: +0.14 / +0.13 / +0.08 / −0.07 s.
  - Week-7 weekend days are the two smallest non-holiday daily gains (+0.085, +0.057 s).

## 3. Segment characteristics (Analysis C)

`outputs/by_segment_characteristics.csv`, `segment_concentration.csv`, `segments_extreme.csv`,
`figures/improvement_by_segment_history.png`. All bins use as-of history (weeks < evaluation week).

| As-of group | Rows | MAE B | Improvement | % of total gain |
|---|---|---|---|---|
| Historical median < 10 s | 1,223,070 | 4.41 | +0.025 (+0.6%) | 1.5% |
| 10-30 s | 4,482,377 | 8.73 | +0.067 (+0.8%) | 14.4% |
| 30-60 s | 1,373,360 | 19.01 | +0.292 (+1.5%) | 19.1% |
| ≥ 60 s | 1,280,539 | 40.48 | +1.055 (+2.6%) | 64.4% |
| Historical P90 − median < 10 s | 3,104,212 | ≤ 4.8 | ≈ −0.01 (−0.2 to −0.8%) | −1.6% |
| P90 − median ≥ 40 s | 1,992,927 | 35.65 | +0.932 (+2.6%) | 88.6% |
| P90 / median < 1.5 | 1,930,771 | 10.99 | +0.109 (+1.0%) | 10.0% |
| P90 / median ≥ 3 | 554,333 | 26.16 | +0.867 (+3.3%) | 22.9% |
| Segment unseen in history | 1,120 | 88.34 | +11.67 | 0.6% |

1. **Are gains concentrated in longer segments?** Yes. Segments with a historical median ≥ 60 s are 15% of rows
   and produce 64% of the gain, and the relative gain also rises with duration.
2. **Do high-variability segments benefit more?** Yes, and not only because they are longer.
   - Within the ≥ 60 s duration bin, the relative gain grows with P90/median: 1.7% → 2.1% → 4.2% → 5.8%.
   - Within 30-60 s: 0.3% → 1.4% → 1.7% → 2.8%.
3. **Are short segments limited by timestamp resolution?** The evidence is consistent with that.
   - Segments under 10 s have:
     - Baseline B MAE 4.41 s;
     - median absolute error 3 s;
     - 19.8% zero targets;
     - targets heaped at about 5.5 s steps (EDA).
   - LightGBM gains nothing there (+0.025 s). It is slightly *worse* on low-variability short segments (−0.8% for
     < 10 s with P90/median < 1.5), where the discrete median often hits the target exactly.
4. **Terminal segments.**

   | Trip position | Share of rows | Improvement | Share of gain | MAE after the model |
   |---|---|---|---|---|
   | Last segment | 3.5% | +2.26 s (+4.5%) | 31.4% | 47.7 s |
   | First segment | — | +0.49 s (+1.5%) | — | — |
   | Middle | — | +0.15 s (+1.3%) | 48.9% | — |

   - On the last segment, even historically short segments (< 10 s) have MAE of about 15 s.
   - In the raw data, `point_type = 'end'` rows always have departure = arrival. The large terminal errors are
     likely partly a timestamp-definition issue at the terminal rather than travel. This is a hypothesis; see
     also the earlier outlier investigation.

**Segment concentration** (11,002 segments):

- 6,871 segments have ≥ 400 rows (91% of rows).
  - 64.8% of them improve.
  - 22.4% improve in every week present, and 5.9% are worse in every week.
  - The median segment improvement is only +0.027 s.
- The top 1% of segments (110) deliver 52% of the net gain, and the top 10% deliver 97%. 27.5% of the top 1%
  (row-weighted) are last segments of a trip.
- The single largest contributor:
  - segment: route 28, direction 1, stop 1224 → 17861;
  - MAE 155.4 → 119.4 s;
  - 4.4% of the total gain, improving in all 4 weeks.

  The same stop pair on route 15 is also in the top 10.
- Regressing segments are individually tiny: none costs more than 0.6% of the total.

## 4. Route-level heterogeneity (Analysis D)

`outputs/by_route.csv`, `route_correlations.csv`, `by_route_period.csv`, `figures/route_improvement_vs_variability.png`.

"Sufficient" routes have ≥ 20,000 rows and ≥ 2,000 rows in every week: 120 of 152 routes, covering 96.7% of rows.

- **The improvement is broad.**
  - 119 of 120 routes improve, and 109 improve in all 4 weeks.
  - The only negative route is 714, at −0.010 s (−0.1%), which is effectively zero.
  - There are no route-level regressions of practical size.
- **Largest contributors (pooled, row-weighted):**

  | Route | Improvement | Share of total gain |
  |---|---|---|
  | 28 | +0.73 s (+3.9%) | 6.3% |
  | 116 | +0.53 s | 4.8% |
  | 15 | +0.45 s | 3.5% |
  | 23 | +0.42 s | 3.4% |
  | 743 | +1.09 s | 2.7% |

  The top 10 routes give 31% of the gain, and the top 20 give 46%.
- **Largest relative gains** on sufficient routes: 430 (+8.2%), 201, 354 and 210 (+6.2 to +6.5%). These are small
  routes (21-34k rows), so treat the ranking as indicative.
- **Small routes.** The 32 routes below the threshold (3.3% of rows) contribute 8.4% of the gain. Routes 504, 505
  and 501 gain 1.8-2.7 s each. These are not ranked as findings.
- **Variability vs benefit** (Spearman over 120 routes, descriptive):
  - The route mean of as-of (P90 − median) correlates with the improvement in seconds (ρ = 0.40) but not with the
    improvement in percent (ρ = 0.00).
  - High-variability routes gain more seconds because they have more error to remove, not because ML helps them
    proportionally more.
- **Route × rush hour.** Weekday peak improvement exceeds off-peak improvement on 84 of 120 routes, but the median
  difference is only +0.043 s.

## 5. Where LightGBM actually helps (Analysis E)

`outputs/row_improvement_bins.csv`, `row_improvement_distribution.csv`,
`improvement_by_baseline_error_retrospective.csv`.

| Per-row improvement | % rows | Contribution to MAE gain (s) | % of net gain |
|---|---|---|---|
| > +30 s | 0.32% | +0.182 | +73% |
| +5 to +30 s | 5.38% | +0.536 | +214% |
| +1 to +5 s | 17.58% | +0.408 | +163% |
| \|Δ\| < 1 s (no meaningful difference) | 55.31% | −0.002 | −1% |
| −1 to −5 s | 16.86% | −0.381 | −152% |
| −5 to −30 s | 4.39% | −0.416 | −166% |
| < −30 s | 0.15% | −0.078 | −31% |

1. **How often?**
   - 49.2% of rows improve at all and 50.8% get worse. Exact ties are essentially 0%: continuous predictions vs a
     discrete median.
   - With a 1 s threshold, 23.3% of rows are better and 21.4% are worse.
   - The median per-row improvement is −0.006 s.
2. **How large?**
   - Gross gain is +1.230 s per row and gross loss is −0.979 s. The net +0.251 s is a small difference of two large
     numbers.
   - Changes of 1-5 s nearly cancel (+0.408 vs −0.381).
   - Changes larger than 5 s do not cancel: +0.718 s from 5.7% of rows vs −0.494 s from 4.5% of rows.
3. **Many small corrections or a few large ones?** The net gain comes from the minority of larger corrections
   (> 5 s, about 10% of rows changed in either direction), and these favour LightGBM roughly 1.45 : 1. The many
   small changes are noise around zero.

**Retrospective diagnostic** (grouped by the realized Baseline B error, so this is not a deployable routing rule):

- When B is exactly right (8.8% of rows), LightGBM loses 0.80 s each, which is −28% of the net gain.
- When B over-predicts by < 10 s, LightGBM is also slightly worse.
- The gain comes from rows where B under-predicted. Each band below is ±50-57% of the net gain:

  | B under-predicted by | LightGBM better on |
  |---|---|
  | 10-30 s | 66.5% of rows |
  | 30-60 s | 70.4% |
  | 60-120 s | 75.5% |

- When B misses by > 300 s, LightGBM recovers only 17 s of a 586 s error. Static features cannot see those
  incidents.

## 6. Stability and uncertainty (Analysis F)

`outputs/daily_improvement.csv`, `paired_comparisons.csv`.

- **By week.**

  | Week | Improvement |
  |---|---|
  | 4 (trained on 2 weeks) | +0.145 s |
  | 5 | +0.302 s |
  | 6 | +0.280 s |
  | 7 | +0.268 s |

- **By day.**
  - 27 of 28 days are positive. The only negative day is Labor Day (−0.062 s).
  - The best day is 2026-09-24, at +0.394 s and 6.3% of the total gain. No date dominates.
  - Weekdays average +0.287 s per day, weekend days +0.154 s.
- **Uncertainty.** 95% paired bootstrap over the 28 validation days, 10,000 resamples:
  - Pooled (row-weighted): **+0.251 s [0.210, 0.289]**.
  - Equal-weighted daily mean: +0.237 s [0.193, 0.278]. The t-interval [0.191, 0.282] matches `evaluate.py`.
  - Equal-week mean: +0.249 s (`modeling/REPORT.md`).
- **Reconciliation.** The equal-day mean is lower than the pooled value because:
  - the 8 weekend days (about 224k rows each, +0.154 s) and the holiday (205k rows, −0.062 s) each count as one
    day;
  - the 19 weekdays have about 335k rows each and gain +0.287 s.
  The difference comes only from weighting.
- **Secondary comparisons** (weeks 4-7, pooled, day bootstrap):

  | Comparison | Difference | 95% CI | Days |
  |---|---|---|---|
  | LGBM residual on B vs LGBM direct | +0.007 s | [−0.010, 0.023] | 17/28 |
  | LGBM residual on B vs LGBM residual on A | +0.004 s | [−0.010, 0.018] | 15/28 |
  | LGBM residual on B vs XGBoost residual on B | +0.036 s | [0.022, 0.050] | 23/28 |
  | Ridge vs Baseline B | −0.877 s | — | 0/28 |

  - There is no clear evidence of a difference among the three LightGBM variants (intervals contain zero). This does
    not demonstrate equivalence.
  - LightGBM beats XGBoost by a small but consistent margin.
  - Week 7 only (7 days): XGBoost direct +0.209 and XGBoost residual on A +0.215 over B.
- **Limitations.**
  - 28 days is a small number of clusters, and days within a week share a training fold, so the intervals are
    probably too narrow.
  - Only 4 weekly folds exist, so a week-level bootstrap is not meaningful.
  - Subgroup intervals are computed separately, with no multiplicity correction.
  - Subgroup differences other than the peak vs off-peak contrast are not tested.

## 7. ETA feasibility audit (Analysis G, read-only)

`outputs/feasibility_eta.csv`. Raw events are weeks 4-7, non-shuttle: 9,749,543 rows.

1. **Can a unique trip instance be reconstructed?** Yes, with the key `(service_date, trip_id, vehicle_label)`.
   - There are 326,691 trips.
   - 2,595 trips (0.8%) are served by more than one vehicle, giving 329,359 trip instances.
   - 20 instances contain duplicated `stop_sequence` rows: the known duplicate keys, which are never eligible.
2. **Can segments be ordered unambiguously?** Yes, by `stop_sequence`.
   - 30 instances have sequence gaps.
   - 1,347 instances do not start at 1 (partial instances).
   - 1,294 instances visit a `stop_id` twice (loops), so ordering and joins must never use `stop_id`.
3. **Are intermediate arrivals and departures observed?** Yes, for 92.9% of intermediate stop events. Arrival and
   departure are always both present or both missing (0 one-sided rows).
4. **Can dwell be computed?** Yes. `stopped_duration_seconds` equals departure − arrival on every row.
5. **How clean is dwell at intermediate stops?**

   | | Timepoints | Other stops |
   |---|---|---|
   | Missing | 2.9% | 8.0% |
   | Negative | 0 | 0 |
   | Zero | 5.4% | 7.8% |
   | > 300 s | 0.14% | 0.09% |
   | > 900 s | 0.02% | 0.007% |
   | P50 / P90 / P99 | 28 / 81 / 159 s | 18 / 57 / 122 s |

   - At trip end, dwell is always 0: departure is set to arrival.
   - At trip start, dwell is layover (median 240 s) and must be excluded from ETA windows.
6. **How many trips have complete windows?** A complete window means all h segments are eligible and consecutive.
   This implies observed arrivals and departures at every intermediate stop.

   | Horizon h | % of origins with ≥ h stops ahead | % of origins with observed departure |
   |---|---|---|
   | 1 | 88.8% | 95.4% |
   | 3 | 81.7% | 87.7% |
   | 5 | 75.6% | 81.1% |
   | 10 | 62.9% | 67.5% |

   Only 42.3% of trip instances have every segment eligible.
7. **Can predictions be joined across segments without ambiguity?** Yes.
   - Eligible rows are 1:1 with `(service_date, trip_id, vehicle_label, stop_sequence)`, and every eligible row has
     a prediction.
   - Predictions exist only for eligible rows, so windows with an unobserved segment cannot be scored.
8. **Do future-segment features depend on actual future departure times?**
   - **Not for the current static models.**
     - The 15 features are route, schedule, calendar and weekly as-of history.
     - `minute_of_day`, `hour` and `time_period` come from the *scheduled* departure (verified on 100% of rows).
     - No feature uses `t0` or any observed time.
     - A stored prediction for a downstream segment is therefore exactly what the model would have output at the
       original t0.
     - Summing them is a legitimate at-t0 forecast of the *travel* part.
   - **Caveats:**
     - Dwell has no at-t0 prediction yet.
     - Scoring only complete windows selects better-observed trips, so coverage must be reported.
   - **With real-time features this breaks.** Upstream residual, previous bus and departure delay at *k−1* for a
     downstream segment depend on that segment's actual departure time. Naive aggregation of per-segment
     predictions would then leak future information. A legitimate ETA must freeze all feature state at the
     original t0.

### Recommended pilot (not implemented)

- **Windows.** Origins are observed departures at stop *i* in weeks 4-7 (week 8 only after the model is frozen).
  Horizons are h ∈ {1, 3, 5, 10}, using complete windows only.
- **Target.** `arrival(i+h) − departure(i)`. This equals the sum of segment targets plus intermediate dwells
  exactly (telescoping).
- **Prediction.** `Σ` stored segment predictions + `Σ` as-of historical median dwell, for example by
  route × direction × stop × day type × period from weeks < w.
- **Baselines.** The same construction with Baseline B segments, and the schedule (`plan_stop_departure_sam`
  differences).
- **Reporting.** MAE, mean error and P90 by horizon, plus coverage.
- **Bias.** Report mean error explicitly: per-segment median predictions accumulate a negative bias (section 1).

## 8. Real-time feature feasibility audit (Analysis H, read-only)

`outputs/feasibility_realtime.csv`. All coverage numbers refer to the 8,360,466 eligible evaluation rows.

### Data facts

- **Event time vs availability time.**
  - The raw data has only event times:
    - `*_seconds` / `*_sam` fields, which are seconds after service-date midnight;
    - `gtfs_arrival_dt`;
    - `tm_actual_arrival_dt`.
  - There is **no feed, publish or ingest timestamp** (0 such columns).
  - `stop_arrival_seconds` equals the GTFS-RT arrival on 94.8% of rows that have one. It is a post-processed
    estimate, not a record of when the information was first known.
  - Feature latency can therefore only be *simulated*, as event time + a constant or a distribution. Measuring
    real availability would need additional raw data: archived GTFS-RT feeds with header timestamps.
- **Service dates.** 4.2% of rows have `t0` after 24:00. Joins must use `service_date` plus seconds; the audit
  restricts joins to the same service date.
- **Repeated stops** affect 0.66% of eligible rows. Join on `stop_sequence` within the trip instance.
- **Other identifiers.** The trip key must include `vehicle_label`. `route_direction_headway_seconds` is computed
  by LAMP from actual events; do not use it without verifying its timing.

### Per-feature audit

The joins were verified with as-of (ASOF) joins on the strict condition `arrival < t0 − latency`.

| Feature | Coverage, latency 0 | Coverage, latency 60 s | Notes |
|---|---|---|---|
| Same-trip upstream segment residual | Immediate upstream segment eligible: 92.5%; any earlier segment: 96.1% | Some upstream segment completed before t0−60: 91.4%, but the immediate one only 10.0%; median age 92 s | 0 matches violate upstream order. Latency matters: dwell at *k−1* is usually < 60 s |
| Previous bus, same route-segment | 96.7%, but only 31.8% within 15 min (60.6% within 30 min); median age 23 min | 96.7%; 31.0% within 15 min | 0 same-instance matches. Often stale; needs an age feature |
| Previous bus, same physical stop pair (any route) | 97.7%; 47.5% within 15 min; median age 15.5 min | 46.3% within 15 min | Pooling routes roughly halves staleness |
| Departure delay at *k−1* | 100% (scheduled departure via the previous raw event of the same instance) | Same; t0 itself is the prediction time | Median delay +197 s; \|delay\| > 1 h on 0.02% of rows (inspect) |

All three features can be built from the existing raw events without future information under event-time
semantics. No additional raw data is needed for the event-time and simulated-latency experiments.

## 9. What limits the static model, and what to do next

### Evidence

- The remaining error is dominated by large, right-tail under-predictions:
  - P99 is about 120 s;
  - when Baseline B misses by > 300 s, the static model recovers only 3%.
- The tail errors sit on long, high-variability, terminal-adjacent segments and at weekday peaks and 15:00.
- LightGBM's gain comes from a minority of large corrections on exactly these rows. On short or stable segments it
  has nothing to add, because the 5.5 s timestamp resolution caps the achievable gain.
- The three LightGBM formulations and XGBoost are within 0.04 s of each other. Model class and target formulation
  are not the bottleneck.

### Hypotheses (not tested)

- The static features cannot know the current day's conditions: incidents, traffic, loads, or a bus already
  running late.
- Within-cell time-of-day structure (such as 15:00) is part of what LightGBM learns. Finer baseline cells might
  capture some of it without ML.
- Terminal-segment errors are partly a timestamp-definition artifact.

### Recommendation: implement the same-trip upstream residual first

Use the latest upstream segment of the same trip completed before `t0 − latency`, as `tt − baseline_cell`, plus
its age and the number of stops back.

- **Why it comes first:**
  - It is the only candidate that measures the *current trip's* deviation from history, which is what the static
    model lacks.
  - Coverage is 91-96%.
  - The within-trip join was verified to never match a non-upstream segment.
- **Add departure delay at *k−1* in the same step.** It costs almost nothing: 100% coverage, known exactly at t0,
  and no dependence on other vehicles.
- **Previous bus comes last.** Its information is often stale (median 23 min on the same route-segment). It also
  depends on other vehicles' event timing, which is the harder leakage case.
- **Run a latency sensitivity check (0 vs 60 s) from the start.** At 60 s latency, the immediate upstream segment
  is available for only 10% of rows.
- **Choose features on weeks ≤ 7 only.**
  - The predictive value of these features was **not** measured here.
  - `eda/outputs/expanded/persistence_summary.csv` covers all 8 weeks, including the test week, so it should not be
    used to choose between them. Recompute any such screen on weeks ≤ 7.

## 10. Limitations

- Everything is descriptive on validation weeks 4-7. No causal claims are made.
- One seed and untuned models.
- Week 4 was trained on only 2 weeks.
- Labor Day is a single day.
- Trip-position bins come from raw sequence extents. These disagree with the feature-table first/last flags on 583
  and 177 of 8.36M rows, because of partial instances.
- The "oracle" rows in `bias_decomposition.csv` use evaluation-week targets and serve only to explain the bias.
- The real-time coverage numbers assume that LAMP event times equal availability times plus the stated latency.
