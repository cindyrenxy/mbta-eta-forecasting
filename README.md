# MBTA Transit ETA Forecasting

*Large-scale transit data processing, residual learning, and multi-horizon forecasting with temporal validation.*

> Independent research project. Not an official MBTA or MassDOT system, and not affiliated with or endorsed by either.
> See [DATA_LICENSE.md](DATA_LICENSE.md).

## Project Overview

**Problem.** When a bus leaves a stop, how long until it reaches the next stop, or the 10th stop from now? Segment
travel times are short, right-skewed and noisy, and a plain historical median is already a strong predictor.

**Objective.** Measure how much a gradient-boosted model adds over strong historical baselines, using only
information that is known at the forecast origin, with chronological validation and dependence-aware uncertainty.

**Milestone 1 scope (this snapshot).** Static forecasting: schedule, calendar and historical features only. It covers
data processing, historical baselines, residual learning, rolling-origin evaluation, static multi-stop ETA, and error
analysis. It includes **no real-time inference and no production deployment**. The full write-up is in
[docs/MILESTONE_1_REPORT.md](docs/MILESTONE_1_REPORT.md).

## Key Results

### Data (three different populations)

| Population | Rows | Scope |
|---|---|---|
| Raw stop events collected | 19,629,531 | 8 weeks, 2026-08-17 to 2026-10-11 |
| Eligible development records | 14,551,853 | Weeks 1-7, after eligibility filtering |
| Evaluation records | 8,360,466 | Weeks 4-7 (152 routes, 11,002 segments) |

### Single-segment travel time (weeks 4-7, development/validation)

Four-fold expanding-window rolling origin, pooled over identical rows.

| Predictor | MAE (s) | vs Baseline B |
|---|---|---|
| Baseline B: segment × day type × period median | 14.6565 | - |
| Baseline H: segment × day type × **hour** median (exploratory diagnostic) | 14.6020 | -0.4% |
| **LightGBM, residual on B** | **14.4057** | **-1.71%** |

- LightGBM vs B: -0.251 s, approximate 95% CI [0.210, 0.289] s reduction (paired day-cluster bootstrap). Lower error
  on 27 of 28 days; the exception is Labor Day.
- LightGBM vs the stronger baseline H: -0.196 s (about 1.3%), approximate 95% CI [0.168, 0.229] s reduction.
- Secondary, week 7 only (2,118,668 rows): 14.713 s to 14.445 s (-1.82%).

Sources: [`overall_metrics.csv`](modeling/error_analysis/outputs/overall_metrics.csv),
[`paired_comparisons.csv`](modeling/error_analysis/outputs/paired_comparisons.csv),
[`a_overall.csv`](modeling/baseline_terminal_diagnostics/outputs/a_overall.csv),
[`a_paired_day_bootstrap.csv`](modeling/baseline_terminal_diagnostics/outputs/a_paired_day_bootstrap.csv),
[`model_comparison.csv`](modeling/outputs/model_comparison.csv).

### Static multi-horizon ETA (weeks 4-7, complete windows)

| Horizon (stops) | Baseline B MAE (s) | LightGBM MAE (s) | Change | Approx. 95% CI of difference (s) | Windows | Coverage of candidates |
|---|---|---|---|---|---|---|
| 1 | 14.66 | 14.41 | -1.7% | [-0.29, -0.21] | 8,360,466 | 88.8% |
| 3 | 40.89 | 39.40 | -3.6% | [-1.76, -1.19] | 7,159,632 | 81.7% |
| 5 | 62.46 | 59.41 | -4.9% | [-3.63, -2.42] | 6,129,786 | 75.6% |
| 10 | 113.59 | 106.06 | -6.6% | [-8.94, -5.94] | 4,084,434 | 62.9% |

- **Construction.** Predictions are made once, at the observed departure from the origin: the sum of stored segment
  predictions plus as-of historical median dwell at intermediate stops. No observed future intermediate event is used.
- **Complete windows only.** A window is scored only if every segment in it was observed. This is known only after the
  fact, so results describe well-observed trips.
- **Populations differ by horizon.** Compare models within a row, not percentages across rows.
- **Systematic underprediction persists.** Mean error at 10 stops is -82.9 s (B) and -73.7 s (LightGBM), about
  12-13% of the mean time to arrival.

Sources: [`metrics_by_horizon.csv`](modeling/eta_evaluation/outputs/metrics_by_horizon.csv),
[`paired_comparison_by_horizon.csv`](modeling/eta_evaluation/outputs/paired_comparison_by_horizon.csv),
[`coverage_by_horizon.csv`](modeling/eta_evaluation/outputs/coverage_by_horizon.csv).

## Architecture and Methodology

```mermaid
flowchart TD
    A[Historical MBTA LAMP stop events] --> B[Ingestion and eligibility filtering]
    B --> C[As-of historical statistics and scheduled features]
    C --> D[Historical median baseline]
    D --> E[LightGBM residual learning]
    E --> F[Rolling-origin evaluation, weeks 4-7]
    F --> G[Static multi-horizon ETA]
```

- **Segment** = `(route_id, direction_id, previous_stop_id, stop_id)`. **Target** = arrival at stop *k* minus observed
  departure from stop *k-1* (excludes dwell at *k*). **Origin t0** = the observed departure from stop *k-1*.
- **Baseline B.** Median by segment × day type × time period if the cell has at least 10 rows; otherwise segment
  median, then route × hour median, then global median (Baseline A is the chain without the cell).
- **Residual target.** `tt - baseline_B`; prediction = `baseline_B + predicted residual`. Because the baseline for a
  row comes from earlier weeks only, training residuals are out-of-sample with respect to that row's own week.
- **Features (15).** Route/direction/sequence, timepoint flag, scheduled time, calendar, and weekly as-of history.
  No feature uses an observed time from the target trip.
- **Leakage prevention.** History for week *w* uses weeks `< w` only; early stopping uses the last training week;
  models are scored on identical rows; as-of medians were recomputed independently for 300 sampled rows.

Details: [modeling/README.md](modeling/README.md), [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md).

## Key Research Findings

Empirical, on development/validation weeks:

1. **Historical baselines are strong.** LightGBM gains are small but consistent across days.
2. **Finer baselines narrow the gap.** An hourly median captures part of the gain and is better than LightGBM on
   weekday 15:00.
3. **Direct and residual LightGBM are equivalent here** (pooled differences at most 0.007 s; intervals include zero).
   The residual form is not claimed to be better than direct prediction.
4. **Gains concentrate** in longer, higher-variability segments: historical median ≥ 60 s is 15% of rows and 64% of
   the gain. Segments under 10 s show almost none.
5. **Last segments contribute disproportionately** (3.5% of rows, 31% of the gain), but arrival-timestamp sources
   disagree there, so no causal interpretation is made.
6. **Multi-horizon.** Relative MAE improvement is larger at longer horizons, while coverage falls from 88.8% to 62.9%.

### Selected figures

Where LightGBM improves on Baseline B, by as-of segment history (weeks 4-7):

![MAE improvement by segment history](modeling/error_analysis/figures/improvement_by_segment_history.png)

Weekday gain over Baseline B by scheduled hour: LightGBM vs the hourly baseline (weeks 4-7):

![Weekday gain by hour](modeling/baseline_terminal_diagnostics/figures/weekday_hourly_gain.png)

## Evaluation and Limitations

- **Development evaluation.** Weeks 4-7 (2026-09-07 to 2026-10-04) were used for model comparison and the choice of
  primary model, so the numbers above are validation results.
- **Week 8 (2026-10-05 to 2026-10-11).** Reserved for a later evaluation, and the Milestone 1 feature, training and
  evaluation scripts do not read it. It is **not free of prior exposure**: it was included in descriptive
  eight-week EDA, and part of 2026-10-05 was used to score an earlier, superseded 7-day baseline. No full Week 8
  evaluation of the current models has been done.
- **Uncertainty.** Day-cluster bootstrap over 28 days. It handles within-day dependence, but days share training
  folds and weeks, only 4 folds exist, and a single seed was used. Intervals are approximate and probably narrow.
- **Selection.** Scored ETA windows are complete windows. Eligibility depends on observed events.
- **Terminal arrivals.** Timestamp source precedence at terminals does not match the documentation; no ground truth.
- **No ingest times.** LAMP stores event times only, so availability at t0 and real-time latency cannot be measured.
- **Upstream changes.** The LAMP export can change; row counts and checks may differ when rebuilt.

## Data Acquisition and Reproduction

**Sources.** [LAMP data portal](https://performancedata.mbta.com/), bus export
[`LAMP_ALL_Bus_Events.parquet`](https://performancedata.mbta.com/lamp/tableau/bus/LAMP_ALL_Bus_Events.parquet),
[data dictionary](https://github.com/mbta/lamp/blob/main/Data_Dictionary.md).

Not in Git by design: raw data, feature tables, row-level predictions, and trained models.

**Environment.** Python >= 3.11, < 3.14 (documented runs used 3.11.14) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

**Data.** `download_or_load_sample.py --window` extracts eight weeks (about 0.6 GB).

```bash
uv run python eda/download_or_load_sample.py --window
```

> **Warning.** This command downloads **Week 8** as well. The EDA commands `eda/build_eda_tables.py`,
> `eda/investigate_segment_outliers.py`, `eda/audit_sample.py` and `eda/eda_bus_events.py` read files that include
> Week 8 or 2026-10-05. They are historical EDA, **not** a development-only pipeline.

**Development pipeline (reads weeks 1-7 only).**

```bash
uv run python modeling/build_features.py          # ~1 min
# macOS: LightGBM/XGBoost need libomp, see modeling/README.md
uv run python modeling/train_models.py            # ~3-4 h documented, 8-core M-series Mac, 6 threads
uv run python modeling/evaluate.py                # ~1 min
uv run python modeling/error_analysis/error_analysis.py
uv run python modeling/eta_evaluation/eta_evaluation.py            # ~2-3 min
uv run python modeling/baseline_terminal_diagnostics/diagnostics.py
```

These scripts regenerate the aggregate CSVs and figures under each `outputs/` and `figures/` folder. Peak memory was
not recorded; DuckDB limits are constants in the scripts. `train_models.py` was executed on 2026-11-04 (local log, not
published); the others are documented as executed and left outputs. **None has been re-run from a clean environment
for this snapshot.** `build_features.py` asserts documented row counts and baseline MAEs, so it will stop if the
upstream export has changed.

**Tests** (synthetic data, seconds):

```bash
uv run python -m unittest discover -s modeling/eta_evaluation -v
uv run python modeling/realtime/test_realtime_features.py -v
```

## Repository Structure

| Path | Content |
|---|---|
| `modeling/` | Features, training, evaluation; `outputs/` = aggregate tables |
| `modeling/error_analysis/` | Error analysis, subgroup results, figures |
| `modeling/eta_evaluation/` | Static multi-stop ETA and tests |
| `modeling/baseline_terminal_diagnostics/` | Hourly baseline H and terminal diagnostics |
| `modeling/realtime/` | **Experimental** upstream-residual and delay features; not evaluated in the formal pipeline |
| `eda/` | Extraction and historical EDA (some superseded; see [eda/README.md](eda/README.md)) |
| `docs/` | Milestone report, data dictionary, dataset specification |

## Data Attribution and License

Data provided by MassDOT / MBTA (LAMP). Terms and open questions: [DATA_LICENSE.md](DATA_LICENSE.md). The transit data
is **not** owned by or licensed by this project.

Source code: [MIT License](LICENSE), for this project's original code only; it does not apply to the transit data. The
separate MIT license of `mbta/lamp` covers that software and is not assumed to cover the exported data.

## Future Work (planned, not implemented or not evaluated)

Milestone 2: temporal dependency modeling; same-trip upstream residuals; departure delay; lagged and rolling features;
dynamic multi-horizon forecasting; time series baselines; forecast uncertainty. Any later use of Week 8 will disclose
its prior exposure.
