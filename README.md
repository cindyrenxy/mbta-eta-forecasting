# MBTA Transit ETA Forecasting

*Large-scale transit data processing, residual learning, and multi-horizon forecasting with temporal validation.*

> Independent research project. Not an official MBTA or MassDOT system, and not affiliated with or endorsed by either.
> See [DATA_LICENSE.md](DATA_LICENSE.md).

## Project Overview

This project predicts bus travel times and multi-stop arrival times (ETA) across the MBTA bus network. It collects
19.6 million historical stop events, builds a leakage-controlled feature pipeline on the seven development weeks, trains
a LightGBM model on the residual of a historical baseline, and evaluates it chronologically from single segments up to
10 stops ahead.

- **Large-scale data processing:** DuckDB pipeline producing 14.6 million eligible development records (weeks 1-7).
- **As-of feature engineering:** schedule and calendar features plus historical statistics from earlier weeks only.
- **LightGBM residual learning:** corrects a segment × day type × time period median baseline.
- **Rolling-origin validation:** four expanding-window folds, 8.4 million evaluation records.
- **Static multi-horizon ETA:** 1, 3, 5 and 10 stops ahead, predicted once at the forecast origin.
- **Statistical evaluation:** paired comparisons with day-cluster bootstrap intervals.

Milestone 1 (this release) covers static, offline forecasting. Full write-up:
[docs/MILESTONE_1_REPORT.md](docs/MILESTONE_1_REPORT.md).

## Key Results

Development weeks 4-7 (2026-09-07 to 2026-10-04); all models are scored on identical rows.

### Single-segment travel time

| | Baseline B | LightGBM (residual on B) | Improvement |
|---|---|---|---|
| MAE (s) | 14.6565 | **14.4057** | **1.71%** (0.251 s; approx. 95% CI [0.210, 0.289]) |
| RMSE (s) | 41.03 | 40.01 | 2.5% |
| P99 absolute error (s) | 125.0 | 119.6 | 4.4% |
| Mean signed error (s) | -5.20 | -4.26 | closer to 0 |

- **Lower MAE on 27 of 28 evaluation days**, over 8,360,466 records, 152 routes and 11,002 segments.
- Baseline B is the historical median by segment × day type × time period. The interval is a paired day-cluster
  bootstrap (28 days, 10,000 resamples).
- Week 7 alone: 14.713 s to 14.445 s (1.82%).
- Additional baselines, models and diagnostics, including finer-grained historical baselines:
  [technical report, Sections 5 and 7](docs/MILESTONE_1_REPORT.md#5-single-segment-model-performance).

### Multi-horizon ETA

![ETA MAE and MAE reduction by horizon](modeling/eta_evaluation/figures/eta_horizon_performance.png)

| Horizon (stops) | Baseline B MAE (s) | LightGBM MAE (s) | MAE reduction | Approx. 95% CI (s) | Days improved | Windows | Coverage |
|---|---|---|---|---|---|---|---|
| 1 | 14.66 | 14.41 | 1.7% | [0.21, 0.29] | 27/28 | 8,360,466 | 88.8% |
| 3 | 40.89 | 39.40 | 3.6% | [1.19, 1.76] | 26/28 | 7,159,632 | 81.7% |
| 5 | 62.46 | 59.41 | 4.9% | [2.42, 3.63] | 26/28 | 6,129,786 | 75.6% |
| 10 | 113.59 | 106.06 | **6.6%** | [5.94, 8.94] | 26/28 | 4,084,434 | 62.9% |

ETA = sum of segment predictions plus as-of historical median dwell at intermediate stops, with no observed future
event. Coverage is the share of candidate windows in which every segment was observed. Only these complete windows are
scored, so the evaluated population differs by horizon.

### Data

| Population | Rows | Scope |
|---|---|---|
| Raw stop events collected | 19,629,531 | 8 weeks, 2026-08-17 to 2026-10-11 |
| Eligible development records | 14,551,853 | Weeks 1-7 |
| Evaluation records | 8,360,466 | Weeks 4-7 |

Evidence: [segment metrics](modeling/error_analysis/outputs/overall_metrics.csv),
[paired comparisons](modeling/error_analysis/outputs/paired_comparisons.csv),
[all models by week](modeling/outputs/model_comparison.csv),
[ETA metrics](modeling/eta_evaluation/outputs/metrics_by_horizon.csv),
[ETA paired comparisons](modeling/eta_evaluation/outputs/paired_comparison_by_horizon.csv),
[ETA coverage](modeling/eta_evaluation/outputs/coverage_by_horizon.csv).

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

1. **Consistent predictive improvement.** LightGBM lowers MAE in all four weekly folds and on 27 of 28 days. Of the
   120 routes meeting the sample-size threshold, 119 improve.
2. **Multi-horizon forecasting.** The MAE reduction is 1.7% at 1 stop and 6.6% (7.5 s) at 10 stops, and is present in
   every evaluation week at every horizon.
3. **Longer and more challenging segments.** Segments with a historical median of at least 60 s improve by 1.055 s
   (2.6%) and contribute 64% of the total gain. The most variable of these (P90 at least 3× the median; about 28,000
   records) improve by 5.8%.
4. **Less underprediction, shorter error tails.** Mean signed error moves from -5.20 s to -4.26 s per segment and from
   -82.9 s to -73.7 s at 10 stops. P99 segment error falls from 125.0 s to 119.6 s, and P95 10-stop ETA error from
   349.0 s to 323.3 s.
5. **Dependence-aware evaluation.** Model differences are paired on identical rows and resampled by service day, so
   millions of correlated records are not treated as independent. Intervals for the MAE improvement over Baseline B
   exclude zero at every horizon.

![MAE improvement by segment history](modeling/error_analysis/figures/improvement_by_segment_history.png)

## Limitations

- **Development evaluation.** Weeks 4-7 were also used for model comparison; no final held-out evaluation has been run.
- **Week 8** (2026-10-05 to 2026-10-11) is reserved and not read by the modeling scripts, but it has prior exposure:
  descriptive EDA, and a superseded baseline scored on part of 2026-10-05.
- **Complete windows.** ETA results describe fully observed windows; both predictors still underpredict on average.
- **Bootstrap.** Days are treated as exchangeable although they share weekly folds; intervals are approximate.
- **Offline only.** No real-time inference or deployment; data timestamps are post-processed estimates.

Details, alternative baselines and data-quality diagnostics:
[technical report, Sections 7 and 8](docs/MILESTONE_1_REPORT.md#8-limitations).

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
uv run python modeling/eta_evaluation/plot_eta_horizons.py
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
