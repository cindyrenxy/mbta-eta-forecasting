# Hourly Historical Baseline and Terminal-Segment Diagnostics

Date: 2026-11-04. Scope: rolling-origin validation weeks 4-7 (2026-09-07 to 2026-10-04), the same 8,360,466
eligible rows as `modeling/error_analysis/`. Saved predictions only; no model was retrained. **Week 8 was not
opened**: raw data is read through `build_features.build_eligible()` (weeks 1-7, asserted) and the weeks 4-7 files.

> **Publication note (2026-11-29).** Historical report. "Week 8 was not opened" refers to this script only; Week 8 has prior
> descriptive-EDA exposure. Weeks 4-7 are development/validation. Baseline H was
> defined after inspecting errors on these weeks and is exploratory. `AGENTS.md`, mentioned below, is a local file that is not
> published. See the
> [Milestone 1 report](../../docs/MILESTONE_1_REPORT.md).

```bash
uv run python modeling/baseline_terminal_diagnostics/diagnostics.py   # ~1.5 min; writes outputs/*.csv, figures/*.png
```

Conventions follow `modeling/error_analysis/REPORT.md`: error = prediction − actual; "gain of X over Y" =
MAE(Y) − MAE(X) on identical rows. **B** = Baseline B (`baseline_cell`), **H** = new hourly baseline,
**LGBM** = `lgbm_resid_cell` (static features). CIs are 95% paired bootstraps over service days (10,000 resamples).

All 12 consistency checks pass (`outputs/consistency_checks.csv`). Among them: the as-of cell counts and medians
recomputed from raw data reproduce Baseline B exactly (0 mismatching rows, max difference 0); the two findings under
investigation reproduce exactly (weekday 15:00: 368,709 rows, LGBM gain +0.8084 s; last segments: 291,311 rows,
31.38% of the total gain); every eligible row joins exactly one raw event.

## Part A — Historical baseline time resolution

### Baseline B audit (verified in code and data)

- Period is assigned from `hour = floor(plan_stop_departure_sam / 3600) % 24`, i.e. the **scheduled departure
  hour at stop k** (the arrival stop, not the prediction-time stop k−1). Same macro in `eda/build_eda_tables.py`
  and `modeling/build_features.py`.
- Buckets: early 3-6, am_peak 7-9, **midday 10-15**, pm_peak 16-18, evening 19-21, night 22-2.
  **15:00-15:59 is in `3_midday`** (all 478,804 hour-15 rows of weeks 4-7 carry this one period,
  `outputs/a_hour_to_period_mapping.csv`; the macro returns `3_midday` for 15 and `4_pm_peak` for 16).
- Day type: Weekday / Saturday / Sunday. Labor Day is a Weekday cell. Cell used if it has ≥ 10 history rows,
  else segment median → route × hour median → global median.

### Hourly baseline H

Segment × day type × **scheduled hour** median, as-of (eligible rows of weeks < evaluation week, week 1 included),
same ≥ 10-row threshold. A low-support hour cell falls back to **Baseline B unchanged**; this is the only
modification. No other thresholds were tried.

Coverage (share of rows served by an hour cell, `a_coverage_by_level.csv`, `a_overall.csv`): 89.0% pooled;
weekday 99.1%, **weekend 52.2%**, holiday 96.6%; by week 84.0 / 87.9 / 90.7 / 93.1% (history grows). The other
rows get B (9.0% B cell, 2.0% segment, 0.01% route-hour/global).

### Overall (weeks 4-7 pooled, identical rows; `a_overall.csv`, `a_paired_day_bootstrap.csv`)

| | MAE | RMSE | Mean error |
|---|---|---|---|
| Baseline B | 14.657 | 41.03 | −5.20 |
| Hourly baseline H | 14.602 | 40.78 | −4.87 |
| LightGBM | 14.406 | 40.01 | −4.26 |

| Comparison | Gain (s) | 95% CI | Days positive |
|---|---|---|---|
| H over B | +0.054 | [−0.0004, +0.101] | 17/28 |
| LGBM over B | +0.251 | [+0.209, +0.288] | 27/28 |
| **LGBM over H** | **+0.196** | [+0.168, +0.229] | 28/28 |

- H over B by week: −0.061 / +0.057 / +0.075 / +0.140 s (weeks 4-7). LGBM over H: +0.206 / +0.246 / +0.205 /
  +0.128 s. H improves as history accumulates. In week 7, H recovers 52% of LGBM's gain over B.
- By day class: weekday H +0.124, LGBM +0.287 (LGBM over H +0.163); **weekend H −0.151** (worse than B at every
  weekend hour), LGBM +0.157 (LGBM over H +0.308); holiday H −0.316.
  The weekend loss follows from low support: hour cells with ≥ 10 rows but few weeks of Saturday or Sunday
  history are noisier than the 6-hour B cell.

### 14:00-18:00 and the 15:00 finding (weekdays; `a_by_hour_day_class.csv`, `a_weekday_focus_hours_by_week.csv`)

| Scheduled hour | Rows | MAE B | MAE H | MAE LGBM | Gain H over B | Gain LGBM over B | LGBM over H |
|---|---|---|---|---|---|---|---|
| 14 | 337,895 | 17.841 | 17.512 | 17.404 | +0.329 | +0.437 | +0.108 |
| **15** | 368,709 | 19.407 | **18.412** | 18.599 | **+0.995** | +0.808 | **−0.187** |
| 16 | 384,046 | 19.195 | 18.958 | 18.781 | +0.237 | +0.414 | +0.177 |
| 17 | 391,216 | 19.188 | 18.972 | 18.770 | +0.216 | +0.418 | +0.202 |

- **Weekday 15:00:** H beats B by +0.995 s [0.879, 1.110] on 19/19 weekdays. LGBM's gain over B is +0.808 s.
  - H explains **123%** of LGBM's 15:00 gain.
  - LGBM is *worse* than H by 0.187 s [−0.267, −0.115]. LGBM wins on only 3/19 days and loses in every week
    (−0.36 / −0.13 / −0.04 / −0.25 s).
  - Mean error at 15:00: B −11.2 s, H −7.8 s, LGBM −7.1 s. At 10:00 B's mean error is −2.7 s: the 10-15 cell
    median is dominated by the faster late-morning hours.
- **Hours 14-17 combined:** H +0.441 s, LGBM +0.519 s. LGBM over H is only +0.077 s [0.041, 0.114] (17/19 days).
- Last segments supply 13.4% of LGBM's 15:00 gain (3.4% of the hour's rows; `a_weekday_15_by_trip_position.csv`).
- On weekdays H is slightly worse than B at 9, 11-13, 18, 20 and 23-00 (−0.01 to −0.14 s).
  Hourly resolution helps where travel time changes inside a B bucket (the 14-15 ramp into the PM peak). It costs
  a little where the bucket was already homogeneous.

`figures/weekday_hourly_gain.png` shows both gains by hour.

## Part B — Terminal (last) segments

Last segment = the segment ending at `point_type = 'end'` (and not also a first segment, as in error_analysis).
Reference groups: other timepoints (stop k is a timepoint, the closest analogue; terminals are 99.2% timepoints)
and other non-timepoints.

### Targets, history and variability (`b_distribution_by_position.csv`, `b_by_hist_median_bin.csv`)

| | Last segment | Other timepoint | Other non-timepoint |
|---|---|---|---|
| Rows (share) | 291,311 (3.5%) | 1,482,068 (17.7%) | 6,295,670 (75.3%) |
| tt P50 / mean / P90 / P99 (s) | 62 / 102 / 215 / **821** | 32 / 56 / 131 / 324 | 17 / 30 / 70 / 192 |
| tt = 0 | 6.8% | 2.6% | 4.1% |
| tt > as-of segment median + 300 s | **3.1%** | 0.2% | 0.1% |
| As-of segment median P50 / P90−median P50 | 55 / 54 s | 28 / 32 s | 17 / 10 s |
| MAE B / H / LGBM | 49.95 / 50.29 / 47.69 | 19.61 / 19.42 / 19.19 | 11.04 / 11.01 / 10.93 |
| RMSE B | 136.1 | 43.8 | 25.9 |
| Mean error B / LGBM | −27.3 / −24.5 | −6.8 / −5.2 | −3.6 / −2.9 |
| Share of total LGBM gain | 31.4% | 29.4% | 32.5% |

Terminal segments are longer and more variable, but that does not account for their error. The gap remains
within every as-of median bin. Baseline B MAE, last segment vs other timepoints:

| As-of median bin | < 10 s | 10-30 s | 30-60 s | 60-120 s | ≥ 120 s |
|---|---|---|---|---|---|
| Last segment | 15.5 | 29.5 | 35.8 | 57.8 | 97.3 |
| Other timepoints | 4.9 | 10.7 | 19.7 | 30.4 | 54.0 |

H does not help terminals (MAE 50.29 vs B 49.95).

### Event semantics (`b_event_semantics.csv`, `b_arrival_source_groups.csv`)

1. **Terminal departure is synthetic.** At `end` rows, departure = arrival and dwell = 0 on 100% of rows. This
   does not enter the target, which ends at the arrival.
2. **Schedule pads the last segment.** The median `plan_tt` is 120 s at terminals vs 60 s elsewhere. Median
   tt − plan_tt is −58 s vs −32 s. This is consistent with recovery time built into the terminal schedule.
3. **The arrival source at terminals does not follow the documented precedence (confirmed).**
   - The LAMP data dictionary says `stop_arrival_dt` "Uses `gtfs_arrival_dt` if available, then TransitMaster
     `actual_arrival_dt`", followed by an order adjustment.
   - When both sources exist, the terminal arrival equals the TransitMaster time and not the GTFS-RT time on
     **71.2%** of rows. At other timepoints this happens on 6.9% of rows.
   - The order adjustment does not explain it: the GTFS-RT arrival precedes t0 on only 0.03% of those terminal
     rows.
   - The two sources disagree by > 60 s on 12.7% of terminal rows vs 2.3% at other timepoints. GTFS − TM P05 /
     P50 / P95 is −50 / 9 / 83 s at terminals vs −2 / 8 / 31 s.
   - The project docs (`AGENTS.md`, `docs/DATA_DICTIONARY.md`) repeat the "GTFS-RT first" rule. At terminals it
     does not describe the data.
4. **A small set of terminal arrivals is impossible.**
   - Linking each trip to the same vehicle's next trip on that service date (94.8% have one; 68.2% start at the
     same stop): the median observed layover is 418 s vs 480 s scheduled.
   - 0.4% of terminal arrivals are *after* the vehicle's next-trip departure. For 70% of these, the GTFS-RT
     arrival would not be.
   - The next trip's first-stop arrival is the same timestamp as this terminal arrival on 21.3% of rows (a shared
     event).

### Where the terminal error sits (retrospective groupings)

By arrival source:

| Last-segment group | Rows | tt P50 | Excess P50 | MAE B | Share of terminal abs. error B | Share of terminal LGBM gain | Obs. / planned layover P50 |
|---|---|---|---|---|---|---|---|
| Both sources agree (≤ 60 s) | 70.7% | 57 | 1 | 30.0 | 42.4% | 64.6% | 424 / 480 |
| **TM used, TM > 60 s later than GTFS** | **3.7%** | 453 | **338** | **420.3** | **31.3%** | 21.1% | **131 / 600** |
| TM used, TM > 60 s earlier | 4.4% | 71 | 1 | 26.8 | 2.4% | 1.4% | 471 / 420 |
| GTFS only | 9.9% | 94 | 4 | 53.6 | 10.6% | 5.4% | 517 / 480 |
| TM only | 9.2% | 1 | −1 | 55.8 | 10.2% | 8.3% | 336 / 420 |

- **The "TM later" group** has these properties:
  - It is 3.7% of terminal rows, but carries 31% of terminal Baseline B absolute error.
  - 53.5% of its rows exceed their history by > 300 s.
  - Its layover is compressed (131 s observed vs 600 s planned), and 3.5% of its arrivals are after the next-trip
    departure.
  - With the GTFS-RT arrival instead, its median tt drops from 453 to 125 s, and B's MAE drops from 420 to 112 s.
- **By excess over history** (`b_excess_bins_retrospective.csv`):
  - The 3.2% of terminal rows exceeding their history by > 300 s hold 38.7% of terminal B absolute error.
  - 63% of them are "TM later" (median GTFS − TM −409 s).
  - Their observed layover is 118 s vs 660 s planned, and 4.1% are impossible.
  - At other timepoints only 0.2% of rows exceed history by > 300 s, and 4.8% of those are "TM later".
- **GTFS-RT is not uniformly better.**
  - In the "TM earlier" group, switching to GTFS-RT would raise the median tt from 71 to 178 s and B's MAE from
    26.8 to 157.8 s.
  - Overall, a GTFS-first terminal target (diagnostic only, `b_gtfs_arrival_sensitivity.csv`) changes 60% of
    terminal targets (9.0% by > 60 s).
  - It lowers terminal MAE only modestly: B 49.95 → 47.88 s, LGBM 47.69 → 45.34 s.
  - The terminal share of the total LGBM gain *rises* to 35.6%.

### Stratified comparison (`b_stratified_standardization.csv`)

The table below shows observed terminal MAE B and the MAE that non-first, non-last rows have in the same as-of
strata (direct standardization over strata with ≥ 200 reference rows).

| Strata | All last segments: observed / expected (ratio) | Sources agree ≤ 60 s (70.6% of rows) |
|---|---|---|
| As-of median bin | 49.8 / 23.8 (2.09) | 29.9 / 23.5 (1.28) |
| Median × spread (P90 − median) | 49.7 / 28.4 (1.75) | 29.7 / 27.2 (**1.09**) |
| Route × median × spread (69% coverage) | 42.4 / 24.9 (1.70) | 26.2 / 24.1 (**1.09**) |

- After conditioning on duration, variability and route, terminal rows whose two arrival sources agree are only
  about 9% harder than comparable non-terminal rows.
- The 70% excess error of all terminal rows is concentrated in rows whose arrival time is source-dependent.
- LGBM's gain is still larger than expected on the agreeing rows: 1.69 vs 0.54 s at the route level. Terminals
  carry a learnable, static pattern beyond measurement noise.
- `figures/terminal_diagnostics.png` shows the source breakdown and the standardized comparison.

### Route concentration (`b_terminal_by_route.csv`, `b_terminal_top_segments.csv`, `b_terminal_concentration.csv`)

- **The gain is concentrated; the error is not.**
  - Of 152 routes, the top 1 / 5 / 10 hold 13.9 / 37.6 / 51.4% of the terminal LGBM gain.
  - The top 10 routes hold only 27.6% of terminal Baseline B absolute error.
  - Of 421 terminal segments, the top 10 hold 47.0% of the terminal gain.
- **The largest contributor looks like a genuine pattern, not a measurement problem.**
  - Segment: route 28, direction 1, stop 1224 → 17861 (14.0% of the terminal gain, 4.4% of the total).
  - It has a low share of "TM later" rows (3.9%), and its observed layover is close to plan (375 vs 420 s).
  - The same stop pair on route 15 behaves the same way.
- **The highest-error terminal routes have high source disagreement.**
  - Routes 104, 40, 225, 426 and 50 have MAE B 124-161 s, vs 8-13 s on their non-terminal segments.
  - On these routes, 13-21% of terminal rows are "TM later".
  - Several segments ending at stop 10642 (routes 34, 39, 40, 50) have 10-34% "TM later" rows and compressed
    layovers.

## Conclusions

1. **The 15:00 improvement is fully explained by baseline time resolution.**
   - Baseline B's midday bucket spans 10:00-15:59.
   - An hourly as-of median gains +0.995 s at weekday 15:00, i.e. 123% of LGBM's +0.808 s.
   - The hourly baseline beats LGBM in that hour on 16 of 19 weekdays.
2. **The overall conclusion survives the stronger baseline, but is smaller and differently located.**
   - The hourly baseline adds only +0.054 s overall (CI touches 0). It is worse on weekends and the holiday.
   - LGBM beats it by +0.196 s [0.168, 0.229] on 28/28 days (1.3%).
   - The weekday-peak story weakens: in 14-17 LGBM's margin over H is only +0.077 s.
   - LGBM's remaining advantage is largest where H is weakest: weekend, low-support cells (+0.308 s).
3. **Terminal errors are both a confirmed data-definition problem and genuinely harder predictions.**
   - **Confirmed:**
     - At terminals, LAMP's arrival time follows TransitMaster on 71% of rows that have both sources, contrary to
       the documented GTFS-RT-first rule.
     - The two sources disagree by > 60 s 5.5 times as often as at other timepoints (12.7% vs 2.3%).
     - 0.4% of terminal arrivals are after the vehicle's next departure.
     - Rows where TM is used and is > 60 s later than GTFS-RT (3.7%) carry 31% of terminal absolute error.
   - **Not confirmed:** which source is correct. GTFS-RT ("earliest STOPPED_AT") is clearly wrong on a different
     4.4% of rows.
   - **Plausible operational explanations, not tested:**
     - holding before entering the terminal;
     - loop or busway approaches where "arrival" is ambiguous;
     - late trips cutting layover. This is consistent with the compressed layovers, but it is equally consistent
       with a late-logged TM arrival.
   - **Residual difficulty:** on source-consistent rows, terminals are only about 9% harder than comparable
     segments, but they are intrinsically longer and more variable.
4. **Implications for the real-time phase:**
   - Report every model against **both** Baseline B and the hourly baseline. Treat LGBM over H (+0.196 s) as the
     honest static gain.
   - Any refinement chosen from these validation weeks (for example hourly on weekdays and B on weekends) must be
     fixed before week 8 is opened.
   - Using H (or the hour-cell median and count) as a residual reference or feature is a candidate. Its value with
     real-time features is untested.
   - Report terminal segments as a separate slice, plus a source-agreement slice for diagnosis only. Source
     agreement uses stop-k timestamps, so it is never a feature. Headline MAE gains should be shown with and
     without last segments, because 31% of the static gain sits on 3.5% of rows with an ambiguous target.
   - Real-time features that read *other* vehicles' terminal events (previous bus, headway) inherit the terminal
     arrival ambiguity.
   - Same-trip upstream residuals never use a terminal arrival as input, because the terminal is the last segment.
   - In the ETA pilot, terminal-ending windows need a flag, and their negative bias (−27 s mean error for B on the
     last segment) will dominate trip-end ETA bias.
   - Do not redefine the target yet. If a GTFS-first terminal target is considered, it needs an external reference
     (for example archived GTFS-RT feeds or AVL pings), because neither source is uniformly plausible.

## Unresolved uncertainties

- **Ground truth.** There is no ground truth for terminal arrivals, so "TM later" rows are suspicious but not
  proven wrong. Only the 0.4% impossible orderings are definitive.
- **LAMP's selection logic.** The actual terminal selection logic in LAMP is unknown. Only its documented rule
  was checked, and the data contradicts it.
- **Next-trip linkage.** It assumes `vehicle_label` plus scheduled start order identifies the vehicle's next
  revenue trip. Shuttle and non-revenue moves are not visible.
- **Retrospective subsets.** The source-agreement subset is selected using stop-k data. The 1.09 ratio describes
  where error sits; it does not make a deployable filter. The reference group (non-terminal rows) may differ from
  terminals in unmeasured ways. The route-level strata cover only 69-74% of terminal rows.
- **Support threshold.** The hourly baseline uses one support threshold (10, as B). Its weekend weakness might
  disappear with a higher threshold or more history. This was not tuned, by design. Its improving week trend
  suggests H could be stronger when fit on 7 weeks for the test week. Untested.
- **Bootstrap.** 28 days, with days in a week sharing a training fold, so the intervals are probably too narrow.
  There is one seed and no multiplicity correction.
