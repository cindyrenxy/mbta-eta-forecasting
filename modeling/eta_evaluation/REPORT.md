# Static Multi-Stop ETA Evaluation (Pilot)

Date: 2026-11-04. Data: validation weeks 4-7 (2026-09-07 to 2026-10-04), dwell history from weeks 1-6.
**Week 8 was not read by this script.** No model was retrained, and the stored predictions were not modified. All numbers come from
`outputs/*.csv`, which `eta_evaluation.py` produces in about 2-3 min.

```bash
uv run python -m unittest discover -s modeling/eta_evaluation -v   # 13 synthetic tests, < 1 s
uv run python modeling/eta_evaluation/eta_evaluation.py
```

## 1. Definition

- **Origin.** At time t0, a bus departs stop *i* (observed departure). The trip instance is
  `(service_date, trip_id, vehicle_label)`, with stops ordered by `stop_sequence` (never by `stop_id`).
- **Target.** Arrival at the stop *h* positions later, for h ∈ {1, 3, 5, 10}. The actual time-to-arrival is
  `TTA = arrival(i+h) − departure(i)`.
- **Prediction.**
  - `Σ` stored segment predictions for *i→i+1 … i+h−1→i+h*;
  - plus `Σ` historical dwell estimates at the h−1 intermediate stops;
  - dwell at the destination is excluded.

  Because segment target = arrival(k) − departure(k−1), the actual TTA equals Σ segment targets + Σ intermediate
  dwells exactly. This holds on 100% of windows (`checks.csv`).
- **Predictors.** The same dwell estimates are used for both models.

  "Deployable at t0" below means computable from information available at t0, not that a system was deployed.

  | Predictor | Segment part | Deployable at t0 |
  |---|---|---|
  | Baseline B | `baseline_cell` (segment × day type × period median) | yes |
  | LightGBM | `lgbm_resid_cell` (residual on B, static features) | yes |
  | Schedule (reference) | `plan_stop_departure_sam(i+h) − plan_stop_departure_sam(i)` | yes |
  | Oracle dwell (diagnostic only) | either model's segments + **actual** intermediate dwell | **no** |

- **Prediction-time validity.**
  - **Segment features** (`checks.csv`):
    - All 15 model features (parsed from `train_models.py`) are schedule, calendar or weekly as-of history.
    - None of them is an observed-time column.
    - `minute_of_day`, `hour` and `time_period` equal the scheduled departure on 100% of rows.
    - Every history feature is constant within week × segment × day type × period × hour. It therefore cannot
      depend on a row's own observed times.

    A stored downstream prediction is thus exactly what the model would output at t0.
  - **Dwell estimates.** For evaluation week *w*, they use observed dwell from weeks < *w* only.

## 2. Coverage and lost windows

A **candidate** is any origin whose trip instance has a stop *h* positions later. A window is **complete** only if
all *h* segments are eligible. It is never bridged across a missing segment and never crosses a trip-instance
boundary (a vehicle swap starts a new instance).

| h | Candidates | Complete windows | % of candidates | % of observed origins | Trip instances | Feasibility audit (% / %) |
|---|---|---|---|---|---|---|
| 1 | 9,419,576 | 8,360,466 | 88.76 | 95.38 | 322,434 | 88.75 / 95.38 |
| 3 | 8,763,072 | 7,159,632 | 81.70 | 87.67 | 319,966 | 81.70 / 87.67 |
| 5 | 8,108,353 | 6,129,786 | 75.60 | 81.10 | 314,172 | 75.59 / 81.10 |
| 10 | 6,497,093 | 4,084,434 | 62.87 | 67.46 | 283,633 | 62.86 / 67.46 |

- **The feasibility findings are confirmed.**
  - Complete-window coverage agrees with the audit within 0.006 pp. The audit counted by `stop_sequence`
    arithmetic and raw duplicate rows; here, positions and collapsed duplicate keys are used.
  - The other audit statements were re-verified on weeks 1-7:
    - the instance key needs `vehicle_label`;
    - loops exist;
    - arrival and departure are never one-sided;
    - every `stop_sequence` gap is a numbering gap (`previous_stop_id` always equals the stop at the previous
      position).
- **Lost windows, by first failing reason** (`window_loss_reasons.csv`; non-exclusive counts are there too):

  | Reason (% of candidates) | h=1 | h=3 | h=5 | h=10 |
  |---|---|---|---|---|
  | Origin departure unobserved | 6.93 | 6.80 | 6.78 | 6.80 |
  | Destination arrival unobserved | 4.30 | 4.51 | 4.67 | 5.01 |
  | Intermediate stop unobserved | — | 6.98 | 12.94 | 25.32 |
  | Ambiguous duplicate `stop_sequence` (windows) | 590 | 554 | 518 | 427 |
  | Segment observed but not eligible (one 19,575 s target, route 71, 2026-10-01) | 1 | 1 | 1 | 0 |
  | Stop-chain break / dwell estimate missing | 0 | 0 | 0 | 0 |

## 3. Metrics by horizon (complete windows, weeks 4-7 pooled, identical windows for all predictors)

Error = prediction − actual, in seconds.

**MAE**

| h | Mean TTA | Schedule | Baseline B | LightGBM | LGBM − B [95% CI] | Change | Days LGBM better |
|---|---|---|---|---|---|---|---|
| 1 | 39.7 | 42.56 | 14.66 | 14.41 | −0.25 [−0.29, −0.21] | −1.7% | 27/28 |
| 3 | 168.0 | 64.70 | 40.89 | 39.40 | −1.49 [−1.76, −1.19] | −3.6% | 26/28 |
| 5 | 295.3 | 83.12 | 62.46 | 59.41 | −3.05 [−3.63, −2.42] | −4.9% | 26/28 |
| 10 | 615.1 | 120.21 | 113.59 | 106.06 | −7.53 [−8.94, −5.94] | −6.6% | 26/28 |

**RMSE, mean error and tail error** (Baseline B / LightGBM)

| h | RMSE | Mean error | P90 AE | P95 AE |
|---|---|---|---|---|
| 1 | 41.0 / 40.0 | −5.2 / −4.3 | 35.0 / 34.6 | 55.0 / 53.4 |
| 3 | 76.7 / 73.9 | −21.8 / −19.1 | 89.5 / 85.7 | 128.5 / 122.2 |
| 5 | 105.7 / 100.6 | −38.8 / −34.2 | 138.0 / 130.1 | 195.0 / 183.1 |
| 10 | 172.4 / 161.6 | −82.9 / −73.7 | 255.5 / 236.9 | 349.0 / 323.3 |

- **Uncertainty.** Overlapping windows of one trip all share a service day. The CI is therefore a paired
  bootstrap over the 28 days (10,000 resamples), which absorbs the overlap correlation. Days within a week are
  still correlated, so treat it as approximate.
  - The RMSE-difference CIs exclude 0 for every horizon, and both models' mean-error CIs lie well below 0
    (`paired_comparison_by_horizon.csv`).
  - LightGBM loses on 1-2 days per horizon. On the worst day it is worse by +0.06 s (h=1) to +2.85 s (h=10).
- **Consistency.**
  - h=1 reproduces the segment-level error analysis exactly: MAE 14.6565 / 14.4057 (checked).
  - The gain at h=10 is present in every week: −5.0, −9.5, −9.4, −6.1 s in weeks 4-7
    (`metrics_by_horizon_week.csv`).
- **Schedule.** The schedule over-predicts short windows (mean error +25 s at h=1). It is only 6% worse than
  Baseline B at h=10, because Baseline B is strongly biased low there.

## 4. Do segment gains translate into ETA gains?

`segment_to_eta_translation.csv`: segment metrics are computed on the segments inside the same windows.

| h | Segment MAE gain | h × segment gain | ETA MAE gain | Ratio |
|---|---|---|---|---|
| 1 | 0.25 s (1.7%) | 0.25 s | 0.25 s (1.7%) | 1.0 |
| 3 | 0.20 s (1.5%) | 0.59 s | 1.49 s (3.6%) | 2.5 |
| 5 | 0.19 s (1.4%) | 0.93 s | 3.05 s (4.9%) | 3.3 |
| 10 | 0.17 s (1.3%) | 1.65 s | 7.53 s (6.6%) | 4.5 |

Yes, and they grow faster than the sum of the per-segment gains. The cumulative-bias analysis below explains why.

## 5. Cumulative bias

From `cumulative_bias.csv`. Mean error splits exactly into a segment part and a dwell part.

| h | ME, B (segment + dwell) | ME, LGBM (segment + dwell) | ME % of TTA (B / LGBM) | Share under-predicted (B / LGBM) | Error SD (B / LGBM) |
|---|---|---|---|---|---|
| 1 | −5.2 (−5.2 + 0) | −4.3 (−4.3 + 0) | −13.1 / −10.7 | 0.47 / 0.49 | 40.7 / 39.8 |
| 3 | −21.8 (−13.9 − 7.9) | −19.1 (−11.1 − 7.9) | −13.0 / −11.4 | 0.61 / 0.60 | 73.5 / 71.4 |
| 5 | −38.8 (−22.7 − 16.0) | −34.2 (−18.2 − 16.0) | −13.1 / −11.6 | 0.66 / 0.65 | 98.3 / 94.7 |
| 10 | −82.9 (−45.0 − 37.8) | −73.7 (−35.9 − 37.8) | −13.5 / −12.0 | 0.73 / 0.71 | 151.2 / 143.8 |

- **Bias accumulates linearly.** The bias per segment is constant across horizons: −4.5 s for B, −3.6 s for
  LightGBM. Dwell adds −4.0 to −4.2 s per intermediate stop for both models. The cause is that both components are
  medians of right-skewed quantities: a sum of medians underestimates the sum, and under L1 loss the target is
  the median of the sum, not the sum of medians.
- **Random error grows only about as √h.**
  - Var(Σ segment errors) / (h × per-segment variance) is 1.09-1.33 for B (1.08-1.25 for LightGBM). This
    implies a mean pairwise correlation of segment errors within a window of only 0.03-0.05.
  - At h=10, |ME| (83 s) is already more than half of the error SD (151 s). Bias, not noise, increasingly drives
    MAE.
- **Why the ETA gain exceeds h × segment gain.**
  - At segment level, LightGBM's 0.9 s/segment bias reduction is hidden by noise.
  - Summed over 10 segments, it becomes a 9.2 s shift of a distribution that is mostly below zero. The shift
    translates almost directly into MAE.
- **Retrospective, non-deployable bound.** Shift each predictor by its in-sample median error per horizon.
  - h=10 MAE: B 113.6 → 101.2 s; LightGBM 106.1 → 95.9 s.
  - The shifted Baseline B (101.2 s) beats the unshifted LightGBM (106.1 s).
  - When both are shifted, LightGBM's gain shrinks from 7.5 to 5.3 s: about 30% of the h=10 gain is a level shift,
    and the rest is not.

## 6. Historical dwell estimator

- **Estimator.** As-of median of observed intermediate dwell (`departure − arrival`), looked up in this order:
  1. route × direction × stop × day type × period, if the cell has ≥ 10 rows;
  2. route × direction × stop;
  3. stop (any route);
  4. timepoint class.

  If none of these exists, the window is rejected; it is never filled with 0. No caps are applied, because
  medians are robust.
- **Terminals are excluded from history and never needed** (`dwell_history_quality.csv`):
  - The first stop is layover: median 224-299 s, and 42-50% of layovers exceed 300 s. The origin departure
    already comes after it.
  - At the last stop, departure = arrival on 99.9% of rows.
- **Intermediate history quality, per week:**
  - missing: 7.8-8.5% at non-timepoints, 2.5-3.8% at timepoints;
  - 0 negative values;
  - zero dwell: 5-9%;
  - > 300 s: 0.08-0.15%; > 900 s: ≤ 0.02%;
  - maximum: 5,000 s.
- **Fallback use and accuracy** at evaluation intermediate stops (`dwell_estimator_accuracy.csv`):

  | Level | Share | MAE | ME |
  |---|---|---|---|
  | Cell | 98.2% (95.7% in week 4, 99.5% in week 7) | 14.5 s | −4.1 s |
  | Route-stop | 1.8% | 12.5 s | −1.1 s |
  | Stop / timepoint class | 0.04% | — | — |
  | Missing | 0 | — | — |

  At the cell level the estimate averages 24.0 s against an actual mean of 28.6 s.
- **Oracle-dwell diagnostic (NON-DEPLOYABLE).** Actual dwell replaces the estimate.
  - h=10 MAE: B 113.6 → 69.0 s; LightGBM 106.1 → 63.7 s. h=3: 40.9 → 29.9 s; 39.4 → 28.8 s.
  - Dwell is a major ETA error source, and it is identical for both models.
  - With oracle dwell, the LightGBM gain at h=10 is 5.3 s instead of 7.5 s. Part of the reported gain is
    therefore LightGBM's less-negative segment bias partly offsetting the dwell estimator's negative bias.

## 7. Error by time horizon (`error_by_tta_bin.csv`)

- **Deployment-available grouping: Baseline B predicted TTA**, which is known at t0 and is the same for both
  models. LightGBM's gain grows with the predicted TTA.
  - h=10: −5.4 s (5-10 min predicted), −12.7 s (10-20 min), −24.9 s (> 20 min).
  - h=3, > 20 min predicted (1,969 windows): mean error −217 s (B) vs −88 s (LightGBM).
- **Retrospective grouping: actual TTA** (diagnostic only, conditioned on the outcome). Very long actual TTAs carry
  huge under-predictions for both models: at h=1 with actual > 20 min, ME is −1,350 s. These are holds and
  incidents that static features cannot anticipate.

## 8. Conclusion

- **Segment gains do translate into multi-stop ETA gains.** The 1.7% segment MAE gain becomes 3.6 / 4.9 / 6.6% at
  3 / 5 / 10 stops (0.25 → 7.5 s). The gain is consistent on 26-27 of 28 days and in every week.
- **The gain is real but modest in practical terms.** At 10 stops it is 1.2% of the mean TTA. Both static ETAs
  remain:
  - poor in absolute terms: MAE 106-114 s on 10-minute windows, P95 323-349 s;
  - systematically low: −12 to −13% of TTA, with 71-73% of windows under-predicted.
- **Where the gain comes from.** Mostly from reduced cumulative bias, partly by offsetting dwell bias. Better
  ranking within segments contributes less.
- **The larger levers** are bias-aware aggregation (predicting the median of the sum), dwell modeling, and
  real-time information.

## 9. Limitations (before integrating real-time models)

- **Selection on observability.**
  - Only complete windows are scored, and at h=10 they are 62.9% of candidates. Completeness requires
    intermediate observations that are only known after the fact.
  - Missingness is mostly route-level (EDA). Metrics may not represent unobserved windows.
  - Predictions exist only for eligible segments. A deployed ETA would need segment predictions for every
    scheduled segment.
- **Validation weeks, not test.** Weeks 4-7 also informed the segment-model choice, and LightGBM residual on B was
  chosen on them. This script does not read Week 8, but Week 8 has prior descriptive-EDA exposure (see the
  [Milestone 1 report](../../docs/MILESTONE_1_REPORT.md)).
- **Timestamps.** LAMP times are post-processed estimates, with about 5.5 s heaping. Availability latency at t0
  is not modeled, since the data has no feed timestamps.
- **Real-time features break naive aggregation.** Summing stored per-segment predictions is valid here only
  because the features are static. With upstream-residual, previous-bus or delay features, every downstream
  segment's features must be frozen at the origin t0. Using each segment's own k−1 departure would leak future
  information. A real-time ETA needs a separate at-t0 feature build per window. The tests' leakage cases should
  be extended to that build.
- **Bias.** Median components make the sum biased. Any bias correction must be fitted on earlier weeks only:
  the retrospective bound above is in-sample.
- **Dwell estimator.**
  - It ignores schedule adherence: early buses hold at timepoints, so dwell depends on lateness at t0, which is a
    real-time signal.
  - It ignores passenger load and the order of repeated visits in loops (the route-direction-stop key pools
    both visits).
  - History is weekly as-of.
- **Weighting and uncertainty.**
  - Overlapping windows weight long, well-observed trips more.
  - The CIs are day-clustered with only 28 clusters.

## Outputs

| File | Content |
|---|---|
| `checks.csv` | 23 data, leakage and consistency checks (all pass) |
| `coverage_by_horizon.csv`, `window_loss_reasons.csv` | candidates, complete windows, trips, loss reasons (first failing and non-exclusive) |
| `metrics_by_horizon.csv`, `metrics_by_horizon_week.csv` | MAE, RMSE, ME, P50/P90/P95 AE, counts, coverage; oracle rows flagged `deployable = False` |
| `paired_comparison_by_horizon.csv` | LGBM − B with day-cluster bootstrap CIs |
| `segment_to_eta_translation.csv`, `cumulative_bias.csv` | gain translation, bias decomposition, error correlation |
| `error_by_tta_bin.csv` | deployable (predicted TTA) and retrospective (actual TTA) groupings |
| `dwell_history_quality.csv`, `dwell_estimator_accuracy.csv` | dwell anomalies, terminal layover, fallback levels |
