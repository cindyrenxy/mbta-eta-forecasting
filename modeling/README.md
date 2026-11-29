# Modeling: segment travel-time prediction

Predict the travel time from stop *k-1* to stop *k* at the moment the bus departs stop *k-1*.
This folder holds the feature table, the two median baselines, Ridge / LightGBM / XGBoost models and their
evaluation. Results and limitations are in [`REPORT.md`](REPORT.md).

## Workflow

| Step | Script | Main outputs | Runtime (M-series Mac, 8 cores) |
|---|---|---|---|
| 1. Eligible rows, as-of statistics, baselines, features | `build_features.py` | `data/features.parquet`, `outputs/dataset_*.csv`, `outputs/feature_missingness.csv` | ~1 min |
| 2. Model training (Ridge, LightGBM, XGBoost) | `train_models.py` | `data/predictions/week{k}.parquet`, `outputs/training_runs_week{k}.csv`, `outputs/environment.json` | ~3-4 h |
| 3. Evaluation and comparison | `evaluate.py` | `outputs/model_comparison.csv`, `outputs/daily_paired_*.csv`, `outputs/metrics_by_*.csv` | ~1 min |

```bash
uv sync
uv run python modeling/build_features.py

# macOS only: the LightGBM / XGBoost wheels need an OpenMP runtime (libomp). Either `brew install libomp`
# (arm64 Homebrew), or reuse the copy bundled with scikit-learn:
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/sklearn/.dylibs"
SMOKE_TEST=1 uv run python modeling/train_models.py   # 2% trip sample, week 7, 30 rounds -> artifacts/smoke/
uv run python modeling/train_models.py
uv run python modeling/evaluate.py
```

Further analyses of the stored predictions (no retraining): [`error_analysis/`](error_analysis/REPORT.md),
[`eta_evaluation/`](eta_evaluation/REPORT.md) (multi-stop ETA), and
[`baseline_terminal_diagnostics/`](baseline_terminal_diagnostics/REPORT.md) (exploratory hourly baseline H, terminals).
[`realtime/`](realtime/README.md) holds **experimental** features that were not evaluated in this pipeline.
`evaluate.py` imports SciPy, which is installed as a dependency of scikit-learn rather than declared directly.

`data/` (feature table, predictions) and `artifacts/` (week-7 model files, logs, smoke-test output) are
git-ignored and can be regenerated.

## Data and population

- Input: `eda/data/bus_events/YYYY-MM-DD.parquet`. Only weeks 1-7 (2026-08-17 to 2026-10-04) are read.
  **Week 8 (2026-10-05 to 2026-10-11) is reserved and is not read by this pipeline.** It is not free of prior
  exposure: descriptive 8-week EDA used it, and part of 2026-10-05 scored an earlier, superseded baseline. See
  [Milestone 1 report, Section 4](../docs/MILESTONE_1_REPORT.md).
- Unit: one segment traversal. Segment = `(route_id, direction_id, previous_stop_id, stop_id)`.
- Target `tt` = arrival at stop *k* − departure at stop *k-1* (excludes dwell at *k*). Never imputed, capped or
  transformed.
- Eligible rows (unchanged from `eda/build_eda_tables.py`): complete service day, not a `Shuttle*` route, not
  the first stop of a trip, observed departure at the previous stop, `0 <= tt <= 7200` s.
  Weeks 1-7: 14,551,853 rows; the feature table holds weeks 2-7 (12,490,850 rows) because week 1 is history only.
  The per-week funnel is in `outputs/dataset_funnel.csv`.
- Duplicates: 854 `(service_date, trip_id, stop_sequence, vehicle_label)` keys in weeks 1-7 have two rows
  (different `tm_pullout_id`), but **none of them is eligible** (no observed times on those rows), so no
  de-duplication is needed. The placeholder `vehicle_label = '____'` (283,897 rows) also never reaches the
  eligible population. Both are asserted in `outputs/dataset_checks.csv`.
- Outliers: all eligible rows are kept, with no caps or thresholds. Terminal-adjacent segments are reported as an
  evaluation slice (`trip_position`).

## Splits and leakage control

| Evaluation week | Training rows | Early-stopping fit / holdout (GBMs) | Role |
|---|---|---|---|
| 7 (2026-09-28..10-04) | weeks 2-6 | weeks 2-5 / week 6 | development/validation |
| 6, 5, 4 | weeks 2..k-1 | weeks 2..k-2 / week k-1 | development/validation (rolling origin) |
| 8 | — | — | reserved; current models not evaluated (prior EDA exposure) |

- **As-of statistics**: every row in week *w* gets historical statistics from eligible rows in weeks `< w` only
  (expanding window, weekly granularity). A row's own target, and every target of its own or later weeks, is
  therefore excluded from its features. For evaluation week *k* the statistics come from weeks `1..k-1`, which
  is exactly how the two baselines are fit.
- GBMs: the number of boosting rounds is chosen by early stopping on the last training week, then the model is
  refit on all training weeks with that number of rounds. The evaluation week is never used for fitting.
- `outputs/dataset_checks.csv` checks the target definition, row counts, duplicates, an independent numpy
  recomputation of as-of segment medians, and exact reproduction of the EDA week-7 baseline MAEs.

## Baselines (kept in every comparison)

| Baseline | Prediction (fit on weeks `< k`) | Week-7 MAE |
|---|---|---|
| A: Segment Median (`baseline_seg`) | segment median → route × hour median → global median | 15.430 s |
| B: Segment × Day Type × Time Period Median (`baseline_cell`) | cell median if the cell has ≥ 10 rows → Baseline A chain | 14.713 s |

These are the definitions in `baseline_readiness()` of `eda/build_eda_tables.py`; both MAEs reproduce the
previously reported values exactly.
Time periods are based on the scheduled departure hour: early 3-6, am peak 7-9, midday 10-15, pm peak 16-18,
evening 19-21, night 22-2.

## Features (all known at departure from stop *k-1*)

| Group | Features |
|---|---|
| Route / segment | `route_id` (categorical), `direction_id`, `stop_sequence`, `is_timepoint`, `plan_tt` (scheduled travel time) |
| Calendar | `minute_of_day` (scheduled), `dow`, `day_type`, `time_period`, `is_holiday` |
| As-of history | `baseline_seg`, `baseline_cell`, `seg_p90_hist`, `seg_n_hist`, `cell_n_hist` |

Not used as features: `segment_id` as a raw categorical (about 11k levels), real-time signals (upstream residuals,
previous bus, departure delay), and anything measured at stop *k* or later. Slicing-only flags:
`is_first_segment`, `is_last_segment`, `has_gtfs_rt_arrival`, `baseline_cell_level`.

**Missing predictor values** (`outputs/feature_missingness.csv`): only `plan_tt` (0.8% of rows) and
`seg_p90_hist` (segment unseen in history: 0.06% overall, at most 0.23% in week 3) can be NULL. The GBMs handle NaN natively. Ridge imputes
`plan_tt` with the training median and adds `has_plan`, and replaces a missing `seg_p90_hist` with
`baseline_seg`. No row is dropped because a feature is missing.

## Models

| Model | Target | Notes |
|---|---|---|
| Ridge (`ridge_resid_seg`, `ridge_resid_cell`) | `tt − baseline` | Dense float64 matrix with 27 standardized columns: day type × period one-hot (reference: Weekday midday), baselines, history stats, schedule fields. Because both baselines are regressors, the two residual references give the same fitted predictions |
| LightGBM (`lgbm_direct`, `lgbm_resid_seg`, `lgbm_resid_cell`) | `tt` or `tt − baseline` | `objective=l1`, learning rate 0.1, 127 leaves, min 200 rows per leaf, early stopping (50 rounds) |
| XGBoost (`xgb_direct`, `xgb_resid_seg`, `xgb_resid_cell`) | `tt` or `tt − baseline` | `reg:absoluteerror`, `hist`, depth 8, eta 0.1, early stopping (50 rounds). Weeks 4-6 repeat only `xgb_resid_cell` because of runtime |

Seed 42 and 6 threads. Exact parameters per run are in `outputs/training_runs_week{k}.csv`, and package versions in
`outputs/environment.json`.
