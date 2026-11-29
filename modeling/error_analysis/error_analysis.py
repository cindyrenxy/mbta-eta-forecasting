"""Error analysis of the static-feature models and read-only ETA / real-time feature feasibility audit.

Run from the repository root:
    uv run python modeling/error_analysis/error_analysis.py      (~1 min, DuckDB, no model training)

Inputs (read only, never modified):
- modeling/data/features.parquet: eligible rows with targets and as-of features (weeks 2-7).
- modeling/data/predictions/week{4..7}.parquet: saved validation predictions from train_models.py.
- modeling/outputs/model_comparison.csv, daily_paired_summary.csv, metrics_by_slice.csv: for consistency checks.
- eda/data/bus_events/YYYY-MM-DD.parquet for 2026-09-07..2026-10-04 (weeks 4-7 only): trip structure, dwell,
  scheduled times at the previous stop. Week 8 (2026-10-05..10-11) is never opened.
Outputs: modeling/error_analysis/outputs/*.csv and modeling/error_analysis/figures/*.png.

Conventions: error = prediction - actual; improvement = |error_baseline_B| - |error_model| (positive = model
better). Primary comparison: Baseline B (`baseline_cell`) vs LightGBM residual on B (`lgbm_resid_cell`), weeks 4-7.
Groupings use only information available before the trip (schedule, calendar, as-of history) unless a table is
explicitly labelled "retrospective" (grouped by realized target or realized baseline error).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy import stats  # noqa: E402


ROOT = Path(__file__).resolve().parent
MODELING_DIR = ROOT.parent
FEATURES_PATH = MODELING_DIR / "data" / "features.parquet"
PRED_DIR = MODELING_DIR / "data" / "predictions"
EXISTING_OUTPUTS = MODELING_DIR / "outputs"
RAW_DIR = MODELING_DIR.parent / "eda" / "data" / "bus_events"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = ROOT / "figures"
DUCKDB_MEMORY_LIMIT = "8GB"

EVAL_WEEKS = [4, 5, 6, 7]
EVAL_START, EVAL_END = date(2026, 9, 7), date(2026, 10, 4)  # weeks 4-7; week 8 starts 2026-10-05
BASELINE = "baseline_cell"  # Baseline B
MODEL = "lgbm_resid_cell"  # LightGBM, residual on Baseline B
# Models with predictions in all of weeks 4-7. ridge_resid_seg is identical to ridge_resid_cell (same fit).
MULTIWEEK_MODELS = ["baseline_seg", "baseline_cell", "ridge_resid_cell", "lgbm_direct", "lgbm_resid_seg",
                    "lgbm_resid_cell", "xgb_resid_cell"]
WEEK7_ONLY_MODELS = ["xgb_direct", "xgb_resid_seg"]
# Copy of train_models.py GBM_FEATURES (not imported: importing it loads LightGBM/XGBoost).
GBM_FEATURES = ["route_id", "day_type", "time_period", "direction_id", "stop_sequence", "is_timepoint", "plan_tt",
                "minute_of_day", "dow", "is_holiday", "baseline_seg", "baseline_cell", "seg_p90_hist",
                "seg_n_hist", "cell_n_hist"]

NEGLIGIBLE_S = 1.0  # |improvement| below this is "no meaningful difference" (targets heap at ~5.5 s steps)
EXACT_TIE_S = 1e-6
MIN_ROUTE_ROWS, MIN_ROUTE_ROWS_PER_WEEK = 20_000, 2_000
MIN_ROUTE_PEAK_CELL_ROWS = 2_000
MIN_SEGMENT_ROWS = 400
MIN_HEATMAP_CELL_ROWS = 5_000
BOOTSTRAP_REPS, SEED = 10_000, 42
LATENCY_S = 60
ETA_HORIZONS = [1, 3, 5, 10]

COLOR_MODEL, COLOR_BASELINE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
DIVERGING = LinearSegmentedColormap.from_list(
    "regression_to_improvement", ["#a8302f", "#e34948", "#f0efec", "#5598e7", "#104281"])

TIME_GROUP_SQL = """CASE
  WHEN is_holiday THEN 'holiday_all_day'
  WHEN day_type = 'Weekday' AND time_period = '2_am_peak' THEN 'weekday_am_peak'
  WHEN day_type = 'Weekday' AND time_period = '4_pm_peak' THEN 'weekday_pm_peak'
  WHEN day_type = 'Weekday' THEN 'weekday_offpeak'
  WHEN time_period IN ('1_early', '2_am_peak') THEN 'weekend_morning'
  WHEN time_period = '3_midday' THEN 'weekend_midday'
  WHEN time_period IN ('4_pm_peak', '5_evening') THEN 'weekend_afternoon_evening'
  ELSE 'weekend_night' END"""
DAY_CLASS_SQL = "CASE WHEN is_holiday THEN 'Holiday' WHEN day_type = 'Weekday' THEN 'Weekday' ELSE 'Weekend' END"
HIST_MEDIAN_SQL = """CASE WHEN seg_median_hist IS NULL THEN '0_unseen' WHEN seg_median_hist < 10 THEN '1_<10s'
  WHEN seg_median_hist < 30 THEN '2_10-30s' WHEN seg_median_hist < 60 THEN '3_30-60s' ELSE '4_60s+' END"""
HIST_SPREAD_SQL = """CASE WHEN seg_p90_hist IS NULL THEN '0_unseen'
  WHEN seg_p90_hist - seg_median_hist < 5 THEN '1_<5s' WHEN seg_p90_hist - seg_median_hist < 10 THEN '2_5-10s'
  WHEN seg_p90_hist - seg_median_hist < 20 THEN '3_10-20s' WHEN seg_p90_hist - seg_median_hist < 40 THEN '4_20-40s'
  ELSE '5_40s+' END"""
HIST_RATIO_SQL = """CASE WHEN seg_p90_hist IS NULL THEN '0_unseen' WHEN seg_median_hist = 0 THEN '0_median_zero'
  WHEN seg_p90_hist / seg_median_hist < 1.5 THEN '1_<1.5' WHEN seg_p90_hist / seg_median_hist < 2 THEN '2_1.5-2'
  WHEN seg_p90_hist / seg_median_hist < 3 THEN '3_2-3' ELSE '4_3+' END"""
SUPPORT_SQL = """CASE WHEN COALESCE(seg_n_hist, 0) = 0 THEN '0_unseen' WHEN seg_n_hist < 100 THEN '1_<100'
  WHEN seg_n_hist < 1000 THEN '2_100-999' WHEN seg_n_hist < 5000 THEN '3_1000-4999' ELSE '4_5000+' END"""
TRIP_POSITION_SQL = """CASE WHEN is_first_segment THEN '1_first_segment' WHEN is_last_segment THEN '5_last_segment'
  WHEN segs_from_start <= 3 THEN '2_segments_2_3' WHEN segs_to_end <= 2 THEN '4_2nd_3rd_last' ELSE '3_middle' END"""
IMPROVEMENT_BIN_SQL = f"""CASE
  WHEN imp > 30 THEN '1_improved_>30s' WHEN imp > 5 THEN '2_improved_5-30s'
  WHEN imp >= {NEGLIGIBLE_S} THEN '3_improved_1-5s' WHEN imp > -{NEGLIGIBLE_S} THEN '4_negligible_<1s'
  WHEN imp >= -5 THEN '5_worse_1-5s' WHEN imp >= -30 THEN '6_worse_5-30s' ELSE '7_worse_>30s' END"""
BASELINE_ERROR_BIN_SQL = """CASE WHEN abs_b < 5 THEN '1_<5s' WHEN abs_b < 10 THEN '2_5-10s' WHEN abs_b < 30 THEN '3_10-30s'
  WHEN abs_b < 60 THEN '4_30-60s' WHEN abs_b < 120 THEN '5_60-120s' WHEN abs_b < 300 THEN '6_120-300s'
  ELSE '7_300s+' END"""
ACTUAL_TT_BIN_SQL = """CASE WHEN tt < 10 THEN '1_<10s' WHEN tt < 30 THEN '2_10-30s' WHEN tt < 60 THEN '3_30-60s'
  WHEN tt < 120 THEN '4_60-120s' WHEN tt < 300 THEN '5_120-300s' ELSE '6_300s+' END"""


# ----------------------------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------------------------

def raw_files() -> list[str]:
    files = sorted(p for p in RAW_DIR.glob("*.parquet") if EVAL_START <= date.fromisoformat(p.stem) <= EVAL_END)
    assert len(files) == 28 and max(date.fromisoformat(Path(f).stem) for f in files) <= EVAL_END
    return [str(p) for p in files]


def load(con: duckdb.DuckDBPyConnection) -> None:
    """Tables: `raw` (weeks 4-7 stop events, non-shuttle), `e` (eligible eval rows + all predictions + errors)."""
    pred_files = [str(PRED_DIR / f"week{w}.parquet") for w in EVAL_WEEKS]
    con.execute(
        f"""
        CREATE TABLE raw AS
        SELECT service_date, route_id, direction_id, trip_id, vehicle_label, stop_sequence, stop_id, previous_stop_id,
               point_type, timepoint_id IS NOT NULL AS is_timepoint, plan_stop_departure_sam,
               stop_arrival_seconds, stop_departure_seconds, stopped_duration_seconds,
               MIN(stop_sequence) OVER inst AS inst_min_seq, MAX(stop_sequence) OVER inst AS inst_max_seq,
               LAG(plan_stop_departure_sam) OVER (PARTITION BY service_date, trip_id, vehicle_label ORDER BY stop_sequence)
                 AS prev_plan_departure_sec
        FROM read_parquet({raw_files()})
        WHERE route_id NOT LIKE 'Shuttle%'
        WINDOW inst AS (PARTITION BY service_date, trip_id, vehicle_label);

        CREATE TABLE preds AS
        SELECT CAST(regexp_extract(filename, 'week(\\d+)', 1) AS INTEGER) AS pred_week, * EXCLUDE (filename)
        FROM read_parquet({pred_files}, union_by_name = true, filename = true);

        CREATE TABLE e AS
        WITH pos AS (  -- trip-instance extent from raw events (eligible rows are joined 1:1 on this key)
          SELECT service_date, trip_id, vehicle_label, stop_sequence,
                 ANY_VALUE(inst_min_seq) AS inst_min_seq, ANY_VALUE(inst_max_seq) AS inst_max_seq,
                 ANY_VALUE(prev_plan_departure_sec) AS prev_plan_departure_sec, COUNT(*) AS n_raw
          FROM raw GROUP BY ALL
        )
        SELECT f.*, p.* EXCLUDE (row_id),
               f.stop_sequence - pos.inst_min_seq AS segs_from_start, pos.inst_max_seq - f.stop_sequence AS segs_to_end,
               pos.prev_plan_departure_sec, pos.n_raw,
               {BASELINE} - f.tt AS err_b, {MODEL} - f.tt AS err_m,
               ABS({BASELINE} - f.tt) AS abs_b, ABS({MODEL} - f.tt) AS abs_m,
               ABS({BASELINE} - f.tt) - ABS({MODEL} - f.tt) AS imp,
               {DAY_CLASS_SQL} AS day_class, {TIME_GROUP_SQL} AS time_group
        FROM read_parquet('{FEATURES_PATH}') f
        JOIN preds p USING (row_id)
        LEFT JOIN pos USING (service_date, trip_id, vehicle_label, stop_sequence)
        WHERE f.week BETWEEN {min(EVAL_WEEKS)} AND {max(EVAL_WEEKS)};
        """
    )


def q(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.execute(sql).fetchdf()


def write_csv(df: pd.DataFrame, name: str) -> None:
    path = OUTPUT_DIR / name
    df.to_csv(path, index=False, float_format="%.4f")
    print(f"wrote {path.relative_to(MODELING_DIR.parent)} ({len(df)} rows)")


# ----------------------------------------------------------------------------------------------------------------
# Consistency with existing outputs
# ----------------------------------------------------------------------------------------------------------------

def consistency_checks(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    checks = []

    def add(name: str, value, expected, ok: bool) -> None:
        checks.append({"check": name, "value": value, "expected": expected, "passed": bool(ok)})

    meta = q(con, """SELECT MAX(week) AS max_week, MAX(service_date) AS max_date, COUNT(*) AS n,
                     COUNT(DISTINCT row_id) AS n_row_id,
                     COUNT(DISTINCT (service_date, trip_id, vehicle_label, stop_sequence)) AS n_key,
                     SUM((week <> pred_week)::INT) AS week_mismatch, SUM((n_raw IS NULL)::INT) AS no_raw_match,
                     SUM((n_raw > 1)::INT) AS multi_raw_match FROM e""").iloc[0]
    add("max evaluation week", int(meta.max_week), "<= 7", meta.max_week <= 7)
    add("max service date", str(meta.max_date.date()), f"<= {EVAL_END}", meta.max_date.date() <= EVAL_END)
    add("row_id unique", int(meta.n_row_id), int(meta.n), meta.n_row_id == meta.n)
    add("(service_date, trip_id, vehicle_label, stop_sequence) unique", int(meta.n_key), int(meta.n),
        meta.n_key == meta.n)
    add("prediction file week = feature week", int(meta.week_mismatch), 0, meta.week_mismatch == 0)
    add("eligible rows matched to exactly one raw event", int(meta.no_raw_match + meta.multi_raw_match), 0,
        meta.no_raw_match + meta.multi_raw_match == 0)

    # Per-week MAE of every model equals evaluate.py's model_comparison.csv (4-decimal CSV).
    ref = pd.read_csv(EXISTING_OUTPUTS / "model_comparison.csv")
    ref = ref[ref["week"].astype(str).isin([str(w) for w in EVAL_WEEKS])]
    worst, n_compared = 0.0, 0
    for _, r in ref.iterrows():
        mae = q(con, f"SELECT AVG(ABS({r.model} - tt)) AS mae, COUNT(*) AS n FROM e "
                     f"WHERE week = {int(r.week)} AND {r.model} IS NOT NULL").iloc[0]
        assert int(mae.n) == int(r.rows), (r.model, r.week)
        worst, n_compared = max(worst, abs(mae.mae - r.mae)), n_compared + 1
    add(f"per-week MAE equals model_comparison.csv ({n_compared} model-weeks), max abs diff", worst, "< 5e-4",
        worst < 5e-4)

    # Equal-weighted daily paired difference equals daily_paired_summary.csv.
    summ = pd.read_csv(EXISTING_OUTPUTS / "daily_paired_summary.csv")
    ref_diff = summ.query("model == @MODEL and vs == 'baseline_b'")["mean_daily_diff_s"].iloc[0]
    daily = q(con, "SELECT AVG(abs_m) - AVG(abs_b) AS d FROM e GROUP BY service_date")["d"].mean()
    add("equal-weighted daily MAE difference vs daily_paired_summary.csv", daily, ref_diff,
        abs(daily - ref_diff) < 5e-4)

    # Week-7 trip-position slices equal metrics_by_slice.csv (first / last / other).
    sl = pd.read_csv(EXISTING_OUTPUTS / "metrics_by_slice.csv").query("slice == 'trip_position'")
    mine = q(con, f"""SELECT CASE WHEN is_first_segment THEN 'first_segment' WHEN is_last_segment THEN 'last_segment'
                      ELSE 'other' END AS slice_value, AVG(abs_b) AS {BASELINE}, AVG(abs_m) AS {MODEL}
                      FROM e WHERE week = 7 GROUP BY 1""").melt("slice_value", var_name="model", value_name="mine")
    merged = mine.merge(sl[["slice_value", "model", "mae"]], on=["slice_value", "model"])
    worst = (merged["mine"] - merged["mae"]).abs().max()
    add("week-7 trip_position slice MAE equals metrics_by_slice.csv", worst, "< 5e-4",
        len(merged) == 6 and worst < 5e-4)

    # Raw-derived first/last positions agree with the feature-table flags.
    pos = q(con, """SELECT SUM((is_first_segment <> (segs_from_start = 1))::INT) AS first_mismatch,
                    SUM((is_last_segment <> (segs_to_end = 0))::INT) AS last_mismatch, COUNT(*) AS n FROM e""").iloc[0]
    add("is_first_segment vs raw sequence position (mismatching rows)", int(pos.first_mismatch), "small (info)", True)
    add("is_last_segment vs raw sequence position (mismatching rows)", int(pos.last_mismatch), "small (info)", True)

    # Features used by the models are schedule/history based: minute_of_day is the scheduled time at stop k.
    sched = q(con, """SELECT SUM((ABS(minute_of_day - (plan_departure_sec / 60.0) % 1440) > 1e-6)::INT) AS bad,
                      SUM((hour <> CAST(FLOOR(plan_departure_sec / 3600) AS INTEGER) % 24)::INT) AS bad_hour
                      FROM e""").iloc[0]
    add("minute_of_day and hour derived from scheduled departure (mismatching rows)",
        int(sched.bad + sched.bad_hour), 0, sched.bad + sched.bad_hour == 0)
    add("t0_sec / tt / vehicle_label / trip_id not in model features", ",".join(GBM_FEATURES), "no observed times",
        not {"t0_sec", "tt", "trip_id", "vehicle_label", "service_date"} & set(GBM_FEATURES))

    df = pd.DataFrame(checks)
    assert df["passed"].all(), df[~df["passed"]]
    return df


# ----------------------------------------------------------------------------------------------------------------
# A. Overall error distribution
# ----------------------------------------------------------------------------------------------------------------

def overall_metrics(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, signed = [], []
    for scope, where, models in [("weeks_4_7_pooled", "TRUE", MULTIWEEK_MODELS),
                                 ("week_7", "week = 7", MULTIWEEK_MODELS + WEEK7_ONLY_MODELS)]:
        for m in models:
            r = q(con, f"""
                SELECT '{scope}' AS scope, '{m}' AS model, COUNT(*) AS rows,
                       AVG(ABS({m} - tt)) AS mae, SQRT(AVG(({m} - tt) ^ 2)) AS rmse, AVG({m} - tt) AS mean_error,
                       MEDIAN(ABS({m} - tt)) AS median_ae, QUANTILE_CONT(ABS({m} - tt), 0.90) AS p90_ae,
                       QUANTILE_CONT(ABS({m} - tt), 0.95) AS p95_ae, QUANTILE_CONT(ABS({m} - tt), 0.99) AS p99_ae,
                       100 * AVG((ABS({m} - tt) <= 10)::INT) AS pct_within_10s,
                       100 * AVG((ABS({m} - tt) <= 30)::INT) AS pct_within_30s,
                       100 * AVG((ABS({m} - tt) <= 60)::INT) AS pct_within_60s,
                       100 * AVG((ABS({m} - tt) > 120)::INT) AS pct_beyond_120s
                FROM e WHERE {where}""")
            rows.append(r)
            if scope == "weeks_4_7_pooled":
                signed.append(q(con, f"""
                    SELECT '{m}' AS model, 100 * AVG(({m} > tt)::INT) AS pct_over, 100 * AVG(({m} < tt)::INT) AS pct_under,
                           100 * AVG(({m} = tt)::INT) AS pct_exact,
                           {', '.join(f"QUANTILE_CONT({m} - tt, {p / 100}) AS err_p{p:02d}"
                                      for p in [1, 5, 10, 25, 50, 75, 90, 95, 99])}
                    FROM e"""))
    overall = pd.concat(rows, ignore_index=True)
    for scope in overall["scope"].unique():
        ref = overall.query("scope == @scope and model == @BASELINE")["mae"].iloc[0]
        sel = overall["scope"] == scope
        overall.loc[sel, "mae_improvement_vs_b_s"] = ref - overall.loc[sel, "mae"]
        overall.loc[sel, "mae_improvement_vs_b_pct"] = 100 * (ref - overall.loc[sel, "mae"]) / ref

    # Bias decomposition: a perfect conditional median under-predicts the mean of a right-skewed target.
    # The "oracle" rows are retrospective (medians of the evaluation week's own targets), not models.
    bias = q(con, f"""
        WITH oracle AS (
          SELECT *, MEDIAN(tt) OVER (PARTITION BY week, route_id, direction_id, previous_stop_id, stop_id,
                                                  day_type, time_period) AS oracle_cell_median,
                    AVG(tt) OVER (PARTITION BY week, route_id, direction_id, previous_stop_id, stop_id,
                                               day_type, time_period) AS oracle_cell_mean
          FROM e)
        SELECT AVG(tt) AS mean_target, MEDIAN(tt) AS median_target,
               {', '.join(f"AVG({m}) AS mean_pred_{m}" for m in MULTIWEEK_MODELS)},
               AVG(oracle_cell_median - tt) AS mean_error_oracle_cell_median,
               AVG(ABS(oracle_cell_median - tt)) AS mae_oracle_cell_median,
               AVG(oracle_cell_mean - tt) AS mean_error_oracle_cell_mean,
               AVG(ABS(oracle_cell_mean - tt)) AS mae_oracle_cell_mean,
               100 * AVG((tt > oracle_cell_mean)::INT) AS pct_target_above_cell_mean
        FROM oracle""").T.reset_index()
    bias.columns = ["quantity", "value_s_or_pct"]
    return overall, pd.concat(signed, ignore_index=True), bias


def error_by_bins(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    frames = []
    for binning, expr, note in [
        ("historical_segment_median", HIST_MEDIAN_SQL, "as-of, deployment-relevant"),
        ("predicted_baseline_b", HIST_MEDIAN_SQL.replace("seg_median_hist", BASELINE), "as-of, deployment-relevant"),
        ("actual_tt", ACTUAL_TT_BIN_SQL, "retrospective: grouped by realized target"),
    ]:
        for m in [BASELINE, MODEL, "ridge_resid_cell"]:
            frames.append(q(con, f"""
                SELECT '{binning}' AS binning, '{note}' AS note, {expr} AS bin, '{m}' AS model, COUNT(*) AS rows,
                       AVG(tt) AS mean_target, AVG({m}) AS mean_prediction, AVG({m} - tt) AS mean_error,
                       MEDIAN({m} - tt) AS median_error, AVG(ABS({m} - tt)) AS mae
                FROM e GROUP BY ALL"""))
    return pd.concat(frames, ignore_index=True).sort_values(["binning", "bin", "model"])


def error_histograms(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Counts of signed error (1 s bins, -120..120) and |error| (1 s bins, 0..900) for figures."""
    frames = []
    for m in [BASELINE, MODEL]:
        frames.append(q(con, f"""SELECT '{m}' AS model, 'signed' AS kind, FLOOR({m} - tt) AS bin, COUNT(*) AS n
                                 FROM e WHERE {m} - tt BETWEEN -120 AND 120 GROUP BY ALL"""))
        frames.append(q(con, f"""SELECT '{m}' AS model, 'absolute' AS kind, LEAST(FLOOR(ABS({m} - tt)), 900) AS bin,
                                 COUNT(*) AS n FROM e GROUP BY ALL"""))
    return pd.concat(frames, ignore_index=True).sort_values(["model", "kind", "bin"])


# ----------------------------------------------------------------------------------------------------------------
# Group comparison helpers (Baseline B vs LightGBM residual on B)
# ----------------------------------------------------------------------------------------------------------------

def compare_groups(con: duckdb.DuckDBPyConnection, groupings: dict[str, str], where: str = "TRUE",
                   by: list[str] | None = None, trips: bool = True) -> pd.DataFrame:
    by_sql = "".join(f", {c}" for c in by or [])
    total = q(con, f"SELECT SUM(imp) AS s FROM e WHERE {where}")["s"].iloc[0]
    frames = []
    for name, expr in groupings.items():
        trip_sql = "COUNT(DISTINCT (service_date, trip_id, vehicle_label))" if trips else "NULL"
        frames.append(q(con, f"""
            SELECT '{name}' AS grouping, {expr} AS grp{by_sql}, COUNT(*) AS rows, {trip_sql} AS trip_instances,
                   AVG(abs_b) AS mae_b, AVG(abs_m) AS mae_m, AVG(err_b) AS mean_error_b, AVG(err_m) AS mean_error_m,
                   MEDIAN(abs_b) AS median_ae_b, MEDIAN(abs_m) AS median_ae_m,
                   100 * AVG((tt = 0)::INT) AS pct_target_zero, SUM(imp) AS sum_improvement
            FROM e WHERE {where} GROUP BY ALL"""))
    df = pd.concat(frames, ignore_index=True)
    df["improvement_s"] = df["mae_b"] - df["mae_m"]
    df["improvement_pct"] = 100 * df["improvement_s"] / df["mae_b"]
    df["pct_of_total_improvement"] = 100 * df["sum_improvement"] / total
    return df.drop(columns="sum_improvement").sort_values(["grouping", "grp"] + (by or []))


def daily_sums(con: duckdb.DuckDBPyConnection, expr: str, where: str = "TRUE") -> pd.DataFrame:
    return q(con, f"""SELECT {expr} AS grp, service_date, COUNT(*) AS rows, SUM(abs_b) AS sum_abs_b,
                      SUM(abs_m) AS sum_abs_m FROM e WHERE {where} GROUP BY ALL ORDER BY grp, service_date""")


def bootstrap_days(d: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Day-level paired bootstrap of the pooled (row-weighted) and equal-day-weighted MAE improvement."""
    n, sb, sm = (d[c].to_numpy(float) for c in ["rows", "sum_abs_b", "sum_abs_m"])
    daily_imp = (sb - sm) / n
    idx = rng.integers(0, len(n), size=(BOOTSTRAP_REPS, len(n)))
    pooled = (sb[idx].sum(1) - sm[idx].sum(1)) / n[idx].sum(1)
    equal = daily_imp[idx].mean(1)
    return {
        "n_days": len(n), "days_improved": int((daily_imp > 0).sum()),
        "pooled_improvement_s": (sb.sum() - sm.sum()) / n.sum(),
        "pooled_ci95_low": np.percentile(pooled, 2.5), "pooled_ci95_high": np.percentile(pooled, 97.5),
        "equal_day_improvement_s": daily_imp.mean(),
        "equal_day_ci95_low": np.percentile(equal, 2.5), "equal_day_ci95_high": np.percentile(equal, 97.5),
        "worst_day_s": daily_imp.min(), "best_day_s": daily_imp.max(),
        "best_day_pct_of_group_improvement": 100 * ((sb - sm).max() / (sb - sm).sum()) if (sb - sm).sum() > 0
        else np.nan,
    }


# ----------------------------------------------------------------------------------------------------------------
# B. Time of day / day type
# ----------------------------------------------------------------------------------------------------------------

def time_analysis(con: duckdb.DuckDBPyConnection, rng: np.random.Generator):
    groups = compare_groups(con, {
        "day_class": "day_class", "time_group": "time_group",
        "weekday_offpeak_detail": "CASE WHEN time_group = 'weekday_offpeak' THEN time_period ELSE NULL END",
        "day_type_x_time_period": "day_class || ' ' || time_period",
    })
    groups = groups[groups["grp"].notna()]

    # Day-level bootstrap per time group, and per (time group, week).
    boot = []
    daily = daily_sums(con, "time_group")
    for grp, d in daily.groupby("grp"):
        boot.append({"time_group": grp, **bootstrap_days(d, rng)})
    by_week = compare_groups(con, {"time_group": "time_group"}, by=["week"], trips=False)

    # Paired contrast: weekday peak (AM+PM) minus weekday off-peak improvement, resampling the same weekdays.
    wk = daily_sums(con, "CASE WHEN time_group IN ('weekday_am_peak', 'weekday_pm_peak') THEN 'peak' ELSE 'offpeak' END",
                    "day_class = 'Weekday'")
    p, o = (wk[wk.grp == g].set_index("service_date") for g in ["peak", "offpeak"])
    idx = rng.integers(0, len(p), size=(BOOTSTRAP_REPS, len(p)))
    pooled = lambda x: (x["sum_abs_b"].to_numpy()[idx].sum(1) - x["sum_abs_m"].to_numpy()[idx].sum(1)) / \
        x["rows"].to_numpy()[idx].sum(1)
    diff = pooled(p) - pooled(o)
    point = ((p.sum_abs_b.sum() - p.sum_abs_m.sum()) / p.rows.sum()
             - (o.sum_abs_b.sum() - o.sum_abs_m.sum()) / o.rows.sum())
    days_peak_better = int((((p.sum_abs_b - p.sum_abs_m) / p.rows) > ((o.sum_abs_b - o.sum_abs_m) / o.rows)).sum())
    boot.append({"time_group": "contrast: weekday peak minus weekday off-peak", "n_days": len(p),
                 "days_improved": days_peak_better, "pooled_improvement_s": point,
                 "pooled_ci95_low": np.percentile(diff, 2.5), "pooled_ci95_high": np.percentile(diff, 97.5)})

    hourly = compare_groups(con, {"hour": "hour"}, by=["day_class"], trips=False)
    hourly["service_hour"] = (hourly["grp"].astype(int) - 3) % 24 + 3  # 3..26: service-day order
    hourly_week = compare_groups(con, {"hour": "hour"}, by=["day_class", "week"], trips=False)
    hourly_week = hourly_week.pivot(index=["day_class", "grp"], columns="week", values="improvement_s")
    hourly_week = hourly_week.add_prefix("improvement_s_week").reset_index().rename(columns={"grp": "hour"})
    return groups, by_week, pd.DataFrame(boot), hourly.sort_values(["day_class", "service_hour"]), hourly_week


# ----------------------------------------------------------------------------------------------------------------
# C. Segment characteristics, D. routes
# ----------------------------------------------------------------------------------------------------------------

def segment_analysis(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    char = compare_groups(con, {
        "historical_segment_median": HIST_MEDIAN_SQL, "historical_p90_minus_median": HIST_SPREAD_SQL,
        "historical_p90_over_median": HIST_RATIO_SQL, "historical_segment_rows": SUPPORT_SQL,
        "trip_position": TRIP_POSITION_SQL,
        "median_x_p90_over_median": f"({HIST_MEDIAN_SQL}) || ' | ' || ({HIST_RATIO_SQL})",
        "trip_position_x_historical_median": f"({TRIP_POSITION_SQL}) || ' | ' || ({HIST_MEDIAN_SQL})",
    }, trips=False)

    seg = q(con, """
        WITH w AS (SELECT route_id, direction_id, previous_stop_id, stop_id, week, SUM(imp) AS s FROM e GROUP BY ALL)
        SELECT e.route_id, e.direction_id, e.previous_stop_id, e.stop_id, COUNT(*) AS rows, AVG(abs_b) AS mae_b,
               AVG(abs_m) AS mae_m, SUM(imp) AS sum_improvement, ANY_VALUE(wk.weeks_improved) AS weeks_improved,
               AVG(is_last_segment::INT) AS share_last_segment, AVG(is_first_segment::INT) AS share_first_segment,
               ANY_VALUE(wk.weeks_present) AS weeks_present
        FROM e JOIN (SELECT route_id, direction_id, previous_stop_id, stop_id, SUM((s > 0)::INT) AS weeks_improved,
                            COUNT(*) AS weeks_present FROM w GROUP BY ALL) wk
          USING (route_id, direction_id, previous_stop_id, stop_id)
        GROUP BY ALL""")
    total = seg["sum_improvement"].sum()
    seg["improvement_s"] = seg["mae_b"] - seg["mae_m"]
    seg["pct_of_total_improvement"] = 100 * seg["sum_improvement"] / total
    big = seg[seg["rows"] >= MIN_SEGMENT_ROWS].sort_values("sum_improvement", ascending=False)
    pos, neg = seg[seg.sum_improvement > 0], seg[seg.sum_improvement < 0]
    ranked = seg.sort_values("sum_improvement", ascending=False)
    cum = ranked["sum_improvement"].cumsum() / total
    summary = pd.DataFrame([
        ("segments evaluated (weeks 4-7)", len(seg)),
        (f"segments with >= {MIN_SEGMENT_ROWS} rows", len(big)),
        (f"rows in segments with >= {MIN_SEGMENT_ROWS} rows, %", 100 * big.rows.sum() / seg.rows.sum()),
        (f"segments >= {MIN_SEGMENT_ROWS} rows with positive improvement, %", 100 * (big.sum_improvement > 0).mean()),
        (f"segments >= {MIN_SEGMENT_ROWS} rows improved in all weeks present, %",
         100 * (big.weeks_improved == big.weeks_present).mean()),
        (f"segments >= {MIN_SEGMENT_ROWS} rows worse in all weeks present, %", 100 * (big.weeks_improved == 0).mean()),
        ("gross improvement of improving segments, % of net total", 100 * pos.sum_improvement.sum() / total),
        ("gross loss of worsening segments, % of net total", 100 * neg.sum_improvement.sum() / total),
        ("top 1% of segments (by summed improvement), % of net total", 100 * cum.iloc[int(0.01 * len(seg)) - 1]),
        ("top 10% of segments, % of net total", 100 * cum.iloc[int(0.10 * len(seg)) - 1]),
        ("top 1% of segments: row-weighted share that are a trip's last segment, %",
         100 * np.average(ranked.head(int(0.01 * len(seg))).share_last_segment,
                          weights=ranked.head(int(0.01 * len(seg))).rows)),
        ("number of top segments needed for 50% of net total", int((cum < 0.5).sum() + 1)),
        (f"median segment improvement (segments >= {MIN_SEGMENT_ROWS} rows), s", big.improvement_s.median()),
    ], columns=["quantity", "value"])
    extremes = pd.concat([big.head(15).assign(rank_type="largest_contribution"),
                          big.tail(15).assign(rank_type="largest_regression")], ignore_index=True)
    return char, summary, extremes


def route_analysis(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    total = q(con, "SELECT SUM(imp) AS s FROM e")["s"].iloc[0]
    routes = q(con, f"""
        WITH w AS (SELECT route_id, week, COUNT(*) AS n, AVG(abs_b) - AVG(abs_m) AS imp FROM e GROUP BY ALL)
        SELECT e.route_id, COUNT(*) AS rows, COUNT(DISTINCT (service_date, trip_id, vehicle_label)) AS trip_instances,
               AVG(abs_b) AS mae_b, AVG(abs_m) AS mae_m, AVG(err_b) AS mean_error_b, AVG(err_m) AS mean_error_m,
               100 * SUM(imp) / {total} AS pct_of_total_improvement,
               AVG(seg_median_hist) AS hist_median_mean_s,
               AVG(seg_p90_hist - seg_median_hist) AS hist_p90_minus_median_mean_s,
               AVG(seg_p90_hist / NULLIF(seg_median_hist, 0)) AS hist_p90_over_median_mean,
               ANY_VALUE(w2.weeks_improved) AS weeks_improved, ANY_VALUE(w2.min_week_rows) AS min_week_rows
        FROM e JOIN (SELECT route_id, SUM((imp > 0)::INT) AS weeks_improved, MIN(n) AS min_week_rows
                     FROM w GROUP BY ALL) w2 USING (route_id)
        GROUP BY ALL""")
    routes["improvement_s"] = routes["mae_b"] - routes["mae_m"]
    routes["improvement_pct"] = 100 * routes["improvement_s"] / routes["mae_b"]
    routes["sufficient_sample"] = (routes["rows"] >= MIN_ROUTE_ROWS) & (routes["min_week_rows"] >= MIN_ROUTE_ROWS_PER_WEEK)
    routes = routes.sort_values("pct_of_total_improvement", ascending=False)

    ok = routes[routes.sufficient_sample]
    corr = []
    for x in ["hist_p90_minus_median_mean_s", "hist_p90_over_median_mean", "hist_median_mean_s", "mae_b"]:
        for y in ["improvement_s", "improvement_pct"]:
            rho, p = stats.spearmanr(ok[x], ok[y])
            corr.append({"x": x, "y": y, "n_routes": len(ok), "spearman_rho": rho, "p_value_naive": p,
                         "note": "retrospective (mae_b uses realized targets)" if x == "mae_b" else "as-of x"})

    peak = q(con, f"""
        SELECT route_id, CASE WHEN time_group IN ('weekday_am_peak', 'weekday_pm_peak') THEN 'weekday_peak'
                              WHEN day_class = 'Weekday' THEN 'weekday_offpeak' WHEN day_class = 'Weekend' THEN 'weekend'
                              ELSE 'holiday' END AS period_group,
               COUNT(*) AS rows, AVG(abs_b) AS mae_b, AVG(abs_m) AS mae_m
        FROM e GROUP BY ALL""")
    peak["improvement_s"] = peak["mae_b"] - peak["mae_m"]
    peak["improvement_pct"] = 100 * peak["improvement_s"] / peak["mae_b"]
    peak = peak[peak.route_id.isin(ok.route_id) & (peak.period_group != "holiday")]
    wide = peak.pivot(index="route_id", columns="period_group", values=["improvement_s", "rows"])
    both = wide[(wide["rows"]["weekday_peak"] >= MIN_ROUTE_PEAK_CELL_ROWS)
                & (wide["rows"]["weekday_offpeak"] >= MIN_ROUTE_PEAK_CELL_ROWS)]
    d = both["improvement_s"]["weekday_peak"] - both["improvement_s"]["weekday_offpeak"]
    corr.append({"x": "route weekday peak improvement minus off-peak improvement", "y": "count / median",
                 "n_routes": len(d), "spearman_rho": np.nan, "p_value_naive": np.nan,
                 "note": f"peak > off-peak on {(d > 0).sum()} of {len(d)} routes; median difference {d.median():.3f} s"})
    return routes, pd.DataFrame(corr), peak.sort_values(["route_id", "period_group"])


# ----------------------------------------------------------------------------------------------------------------
# E. Row-level improvement, F. stability
# ----------------------------------------------------------------------------------------------------------------

def row_level(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    total = q(con, "SELECT SUM(imp) AS s, COUNT(*) AS n FROM e").iloc[0]
    bins = q(con, f"""
        SELECT {IMPROVEMENT_BIN_SQL} AS improvement_bin, COUNT(*) AS rows, 100 * COUNT(*) / {total.n} AS pct_rows,
               AVG(imp) AS mean_improvement_s, SUM(imp) / {total.n} AS contribution_to_mae_improvement_s,
               100 * SUM(imp) / {total.s} AS pct_of_net_improvement,
               100 * AVG((ABS(imp) < {EXACT_TIE_S})::INT) AS pct_exact_tie_within_bin
        FROM e GROUP BY 1 ORDER BY 1""")
    dist = q(con, f"""
        SELECT COUNT(*) AS rows, 100 * AVG((imp > {EXACT_TIE_S})::INT) AS pct_improved_any,
               100 * AVG((imp < -{EXACT_TIE_S})::INT) AS pct_worse_any,
               100 * AVG((ABS(imp) <= {EXACT_TIE_S})::INT) AS pct_exact_tie,
               100 * AVG((imp >= {NEGLIGIBLE_S})::INT) AS pct_improved_ge_1s,
               100 * AVG((imp <= -{NEGLIGIBLE_S})::INT) AS pct_worse_ge_1s,
               SUM(imp) FILTER (WHERE imp > 0) / {total.n} AS gross_gain_s,
               SUM(imp) FILTER (WHERE imp < 0) / {total.n} AS gross_loss_s, {total.s} / {total.n} AS net_improvement_s,
               {', '.join(f"QUANTILE_CONT(imp, {p / 100}) AS imp_p{p:02d}" for p in [1, 5, 10, 25, 50, 75, 90, 95, 99])}
        FROM e""").T.reset_index()
    dist.columns = ["quantity", "value"]
    # Retrospective: grouped by the realized Baseline B error (not known at prediction time).
    by_err = q(con, f"""
        SELECT {BASELINE_ERROR_BIN_SQL} AS baseline_b_abs_error_bin,
               CASE WHEN err_b < 0 THEN 'B_underpredicted' WHEN err_b > 0 THEN 'B_overpredicted' ELSE 'B_exact' END
                 AS baseline_b_direction,
               COUNT(*) AS rows, 100 * COUNT(*) / {total.n} AS pct_rows, AVG(abs_b) AS mae_b, AVG(abs_m) AS mae_m,
               AVG(err_b) AS mean_error_b, AVG(err_m) AS mean_error_m, AVG(imp) AS mean_improvement_s,
               100 * AVG((imp > {EXACT_TIE_S})::INT) AS pct_rows_improved,
               100 * SUM(imp) / {total.s} AS pct_of_net_improvement
        FROM e GROUP BY ALL ORDER BY 1, 2""")
    return bins, dist, by_err


PAIRS = [  # (reference, candidate, scope); improvement = MAE(reference) - MAE(candidate)
    (BASELINE, MODEL, "weeks_4_7"), (BASELINE, "lgbm_direct", "weeks_4_7"), (BASELINE, "lgbm_resid_seg", "weeks_4_7"),
    (BASELINE, "xgb_resid_cell", "weeks_4_7"), (BASELINE, "ridge_resid_cell", "weeks_4_7"),
    ("baseline_seg", MODEL, "weeks_4_7"), ("lgbm_direct", MODEL, "weeks_4_7"), ("lgbm_resid_seg", MODEL, "weeks_4_7"),
    ("xgb_resid_cell", MODEL, "weeks_4_7"),
    (BASELINE, "xgb_direct", "week_7"), (BASELINE, "xgb_resid_seg", "week_7"), (BASELINE, MODEL, "week_7"),
]


def stability(con: duckdb.DuckDBPyConnection, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily = q(con, f"""SELECT week, service_date, dayname(service_date) AS weekday, ANY_VALUE(day_class) AS day_class,
                       COUNT(*) AS rows, AVG(abs_b) AS mae_b, AVG(abs_m) AS mae_m, AVG(err_b) AS mean_error_b,
                       AVG(err_m) AS mean_error_m, 100 * AVG((imp > {EXACT_TIE_S})::INT) AS pct_rows_improved
                       FROM e GROUP BY ALL ORDER BY service_date""")
    daily["improvement_s"] = daily["mae_b"] - daily["mae_m"]
    daily["improvement_pct"] = 100 * daily["improvement_s"] / daily["mae_b"]
    daily["pct_of_total_improvement"] = 100 * daily["improvement_s"] * daily["rows"] / (
        daily["improvement_s"] * daily["rows"]).sum()

    pairs = []
    for ref, cand, scope in PAIRS:
        where = "week = 7" if scope == "week_7" else "TRUE"
        d = q(con, f"""SELECT service_date, week, COUNT(*) AS rows, SUM(ABS({ref} - tt)) AS sum_abs_b,
                       SUM(ABS({cand} - tt)) AS sum_abs_m FROM e WHERE {where} GROUP BY ALL ORDER BY service_date""")
        imp = (d.sum_abs_b - d.sum_abs_m) / d.rows
        weekly = d.groupby("week")[["rows", "sum_abs_b", "sum_abs_m"]].sum()
        weekly_imp = (weekly.sum_abs_b - weekly.sum_abs_m) / weekly.rows
        t_half = stats.t.ppf(0.975, len(imp) - 1) * imp.std(ddof=1) / np.sqrt(len(imp))
        pairs.append({"reference": ref, "candidate": cand, "scope": scope, **bootstrap_days(d, rng),
                      "equal_week_improvement_s": weekly_imp.mean(),
                      **{f"week{w}_improvement_s": v for w, v in weekly_imp.items()},
                      "equal_day_t_ci95_low": imp.mean() - t_half, "equal_day_t_ci95_high": imp.mean() + t_half})
    return daily, pd.DataFrame(pairs)


# ----------------------------------------------------------------------------------------------------------------
# G. ETA feasibility, H. real-time feature feasibility (read-only audits)
# ----------------------------------------------------------------------------------------------------------------

def eta_feasibility(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    out = []

    def add(question: str, check: str, value, denominator=None, note: str = "") -> None:
        out.append({"question": question, "check": check, "value": value, "denominator": denominator, "note": note})

    inst = q(con, """
        WITH t AS (SELECT service_date, trip_id, vehicle_label, COUNT(*) AS n, COUNT(DISTINCT stop_sequence) AS nseq,
                          MIN(stop_sequence) AS mn, MAX(stop_sequence) AS mx, COUNT(DISTINCT stop_id) AS nstop
                   FROM raw GROUP BY ALL),
             v AS (SELECT service_date, trip_id, COUNT(DISTINCT vehicle_label) AS nv FROM raw GROUP BY ALL)
        SELECT (SELECT COUNT(*) FROM v) AS trips, (SELECT SUM((nv > 1)::INT) FROM v) AS trips_multi_vehicle,
               COUNT(*) AS instances, SUM((n > nseq)::INT) AS inst_dup_seq, SUM((mx - mn + 1 <> nseq)::INT) AS inst_gaps,
               SUM((mn <> 1)::INT) AS inst_not_from_seq1, SUM((nstop < nseq)::INT) AS inst_repeated_stop
        FROM t""").iloc[0]
    q1 = "1 unique trip instance"
    add(q1, "(service_date, trip_id) pairs, weeks 4-7 non-shuttle", int(inst.trips))
    add(q1, "trips served by > 1 vehicle_label", int(inst.trips_multi_vehicle), int(inst.trips),
        "trip instance key must be (service_date, trip_id, vehicle_label)")
    add(q1, "trip instances (service_date, trip_id, vehicle_label)", int(inst.instances))
    add(q1, "instances with duplicated stop_sequence rows", int(inst.inst_dup_seq), int(inst.instances),
        "known duplicate keys (different tm_pullout_id); never eligible")
    q2 = "2 unambiguous ordering"
    add(q2, "instances with gaps in stop_sequence", int(inst.inst_gaps), int(inst.instances))
    add(q2, "instances not starting at stop_sequence 1", int(inst.inst_not_from_seq1), int(inst.instances),
        "partial instances (e.g., vehicle swap mid-trip)")
    add(q2, "instances visiting a stop_id more than once", int(inst.inst_repeated_stop), int(inst.instances),
        "loops: order by stop_sequence, never by stop_id")

    inter = "stop_sequence > inst_min_seq AND stop_sequence < inst_max_seq"
    obs = q(con, f"""
        SELECT COUNT(*) AS n, SUM((stop_arrival_seconds IS NOT NULL)::INT) AS arr,
               SUM((stop_departure_seconds IS NOT NULL)::INT) AS dep,
               SUM(((stop_arrival_seconds IS NULL) <> (stop_departure_seconds IS NULL))::INT) AS one_sided,
               SUM((stopped_duration_seconds IS NOT NULL AND
                    stopped_duration_seconds <> stop_departure_seconds - stop_arrival_seconds)::INT) AS sd_mismatch
        FROM raw WHERE {inter}""").iloc[0]
    q3 = "3 intermediate arrivals/departures"
    add(q3, "intermediate stop events", int(obs.n))
    add(q3, "with observed arrival, %", 100 * obs.arr / obs.n, int(obs.n))
    add(q3, "with observed departure, %", 100 * obs.dep / obs.n, int(obs.n))
    add(q3, "arrival observed XOR departure observed", int(obs.one_sided), int(obs.n),
        "arrival and departure are missing together")
    q4 = "4 dwell = departure - arrival"
    add(q4, "stopped_duration_seconds differs from departure - arrival (rows)", int(obs.sd_mismatch), int(obs.n))

    dwell = q(con, f"""
        SELECT is_timepoint, COUNT(*) AS n, SUM((stop_arrival_seconds IS NULL)::INT) AS missing,
               SUM((d < 0)::INT) AS negative, SUM((d = 0)::INT) AS zero, SUM((d > 120)::INT) AS gt120,
               SUM((d > 300)::INT) AS gt300, SUM((d > 900)::INT) AS gt900,
               MEDIAN(d) AS p50, QUANTILE_CONT(d, 0.9) AS p90, QUANTILE_CONT(d, 0.99) AS p99
        FROM (SELECT *, stop_departure_seconds - stop_arrival_seconds AS d FROM raw WHERE {inter}) GROUP BY ALL""")
    q5 = "5 dwell distribution (intermediate stops)"
    for _, r in dwell.iterrows():
        tp = "timepoint" if r.is_timepoint else "non-timepoint"
        obs_n = r.n - r.missing
        add(q5, f"{tp}: missing, %", 100 * r.missing / r.n, int(r.n))
        for c in ["negative", "zero", "gt120", "gt300", "gt900"]:
            add(q5, f"{tp}: dwell {c}, % of observed", 100 * r[c] / obs_n, int(obs_n))
        add(q5, f"{tp}: dwell p50 / p90 / p99, s", f"{r.p50:.0f} / {r.p90:.0f} / {r.p99:.0f}", int(obs_n))
    ends = q(con, """SELECT point_type, MEDIAN(stop_departure_seconds - stop_arrival_seconds) AS p50,
                     AVG((stop_departure_seconds = stop_arrival_seconds)::INT) AS zero
                     FROM raw WHERE point_type IN ('start', 'end') AND stop_arrival_seconds IS NOT NULL GROUP BY 1""")
    for _, r in ends.iterrows():
        add(q5, f"point_type={r.point_type}: median dwell s / share zero", f"{r.p50:.0f} / {r.zero:.3f}", None,
            "terminal 'end' departure equals arrival; 'start' dwell is layover")

    # Horizon completeness: from a departure at stop i, the next h segments must all be eligible rows with
    # consecutive stop_sequence (this implies observed arrivals and departures at every intermediate stop).
    con.execute("""
        CREATE TABLE runs AS
        SELECT service_date, trip_id, vehicle_label, stop_sequence,
               MAX(stop_sequence) OVER (PARTITION BY service_date, trip_id, vehicle_label, run_key)
                 - stop_sequence + 1 AS consecutive_segments
        FROM (SELECT service_date, trip_id, vehicle_label, stop_sequence,
                     stop_sequence - ROW_NUMBER() OVER (PARTITION BY service_date, trip_id, vehicle_label
                                                        ORDER BY stop_sequence) AS run_key
              FROM e)""")
    q6 = "6 complete h-stop windows"
    for h in ETA_HORIZONS:
        r = q(con, f"""
            SELECT COUNT(*) AS origins, SUM((o.stop_departure_seconds IS NOT NULL)::INT) AS origins_dep,
                   SUM((COALESCE(r.consecutive_segments, 0) >= {h})::INT) AS complete
            FROM raw o LEFT JOIN runs r ON r.service_date = o.service_date AND r.trip_id = o.trip_id
                 AND r.vehicle_label = o.vehicle_label AND r.stop_sequence = o.stop_sequence + 1
            WHERE o.inst_max_seq - o.stop_sequence >= {h}
              AND o.service_date IN (SELECT DISTINCT service_date FROM e)""").iloc[0]
        add(q6, f"h={h}: complete windows, % of origins with >= h stops ahead", 100 * r.complete / r.origins,
            int(r.origins))
        add(q6, f"h={h}: complete windows, % of origins with observed departure", 100 * r.complete / r.origins_dep,
            int(r.origins_dep))
    full = q(con, """
        WITH t AS (SELECT service_date, trip_id, vehicle_label, MIN(inst_min_seq) AS mn, MAX(inst_max_seq) AS mx
                   FROM raw GROUP BY ALL),
             el AS (SELECT service_date, trip_id, vehicle_label, COUNT(*) AS n_elig FROM e GROUP BY ALL)
        SELECT COUNT(*) AS inst, SUM((COALESCE(n_elig, 0) = mx - mn)::INT) AS fully_observed
        FROM t LEFT JOIN el USING (service_date, trip_id, vehicle_label)""").iloc[0]
    add(q6, "trip instances with every segment eligible, %", 100 * full.fully_observed / full.inst, int(full.inst))

    q7 = "7 joining predictions across segments"
    k = q(con, """SELECT COUNT(*) AS n, COUNT(DISTINCT (service_date, trip_id, vehicle_label, stop_sequence)) AS nk,
                  SUM((lgbm_resid_cell IS NULL)::INT) AS miss FROM e""").iloc[0]
    add(q7, "eligible rows / distinct (service_date, trip_id, vehicle_label, stop_sequence)", f"{k.n} / {k.nk}",
        None, "1:1, no duplicates or ambiguous matches")
    add(q7, "eligible rows without a LightGBM prediction", int(k.miss), int(k.n),
        "predictions exist only for eligible rows; non-eligible future segments have none")
    q8 = "8 future-feature dependence"
    add(q8, "model features", ", ".join(GBM_FEATURES), None,
        "schedule, calendar and weekly as-of history only; minute_of_day/hour/time_period use the scheduled time "
        "(verified in consistency_checks.csv); no feature uses t0 or other observed times")
    return pd.DataFrame(out)


def realtime_feasibility(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    out = []

    def add(feature: str, check: str, value, denominator=None, note: str = "") -> None:
        out.append({"feature": feature, "check": check, "value": value, "denominator": denominator, "note": note})

    cols = q(con, f"SELECT column_name, column_type FROM (DESCRIBE SELECT * FROM read_parquet('{raw_files()[0]}'))")
    time_cols = cols[cols.column_type.str.contains("TIMESTAMP") | cols.column_name.str.contains("seconds|_sam|_dt")]
    avail = cols[cols.column_name.str.contains("feed|publish|receiv|ingest|updated|header|vehicle_timestamp")]
    add("all", "raw time columns", ", ".join(time_cols.column_name), None,
        "event times (seconds after service-date midnight, or local timestamps)")
    add("all", "columns recording when an event became available (feed/ingest time)", len(avail), None,
        "none: availability latency cannot be measured from this data, only simulated")
    src = q(con, f"""SELECT 100 * AVG((stop_arrival_seconds = epoch(gtfs_arrival_dt)
                                       - epoch(service_date::TIMESTAMP))::INT) AS pct
                     FROM read_parquet({raw_files()}) WHERE gtfs_arrival_dt IS NOT NULL
                       AND stop_arrival_seconds IS NOT NULL AND route_id NOT LIKE 'Shuttle%'""")["pct"].iloc[0]
    add("all", "stop_arrival_seconds equals gtfs_arrival_dt when GTFS-RT exists, %", src, None,
        "arrival times are post-processed estimates (GTFS-RT first, TransitMaster fallback)")

    base = q(con, """SELECT COUNT(*) AS n, 100 * AVG((t0_sec >= 86400)::INT) AS after_midnight,
                     100 * AVG((t0_sec < 5 * 3600)::INT) AS before_5am FROM e""").iloc[0]
    n = int(base.n)
    add("all", "eligible evaluation rows (weeks 4-7)", n)
    add("all", "rows with t0 after midnight (t0_sec >= 86400), %", base.after_midnight, n,
        "times are relative to service_date; cross-date joins need service_date + seconds")

    # Same-trip upstream segment. Immediate upstream segment (k-2 -> k-1) arrives before t0 by construction.
    up = q(con, """SELECT 100 * AVG((consecutive_prev)::INT) AS immediate, 100 * AVG((segs_elig_before > 0)::INT) AS any_
                   FROM (SELECT COALESCE(LAG(stop_sequence) OVER w = stop_sequence - 1, FALSE) AS consecutive_prev,
                                ROW_NUMBER() OVER w - 1 AS segs_elig_before
                         FROM e WINDOW w AS (PARTITION BY service_date, trip_id, vehicle_label ORDER BY stop_sequence))
                """).iloc[0]
    add("same_trip_upstream", "latency 0: immediate upstream segment eligible, %", up.immediate, n)
    add("same_trip_upstream", "latency 0: any earlier eligible segment in the same trip instance, %", up.any_, n,
        "the first segment of every trip has no upstream segment")
    asof_up = q(con, f"""
        WITH l AS (SELECT row_id, service_date, trip_id, vehicle_label, stop_sequence, t0_sec - {LATENCY_S} AS cutoff
                   FROM e),
             r AS (SELECT service_date, trip_id, vehicle_label, stop_sequence AS up_seq, t0_sec + tt AS up_arrival
                   FROM e)
        SELECT 100 * AVG((up_seq IS NOT NULL)::INT) AS coverage,
               100 * AVG(COALESCE(up_seq = stop_sequence - 1, FALSE)::INT) AS immediate,
               SUM((up_seq >= stop_sequence)::INT) AS not_upstream,
               MEDIAN(cutoff + {LATENCY_S} - up_arrival) AS median_age
        FROM l ASOF LEFT JOIN r ON l.service_date = r.service_date AND l.trip_id = r.trip_id
             AND l.vehicle_label = r.vehicle_label AND r.up_arrival < l.cutoff""").iloc[0]
    add("same_trip_upstream", f"latency {LATENCY_S}s: some upstream segment completed before t0-{LATENCY_S}, %",
        asof_up.coverage, n)
    add("same_trip_upstream", f"latency {LATENCY_S}s: the available segment is the immediate upstream one, %",
        asof_up.immediate, n)
    add("same_trip_upstream", f"latency {LATENCY_S}s: matched segment not upstream (rows)", int(asof_up.not_upstream),
        n, "sanity check; should be 0")
    add("same_trip_upstream", f"latency {LATENCY_S}s: median age of latest available segment, s", asof_up.median_age, n)

    # Previous bus on the same segment: latest eligible traversal whose arrival at stop k is before the cutoff.
    for key_name, keys in [("route_segment", ["route_id", "direction_id", "previous_stop_id", "stop_id"]),
                           ("physical_segment", ["previous_stop_id", "stop_id"])]:
        for lat in [0, LATENCY_S]:
            on = " AND ".join(f"l.{c} = r.{c}" for c in keys + ["service_date"])
            sel = ", ".join(keys)
            r = q(con, f"""
                WITH l AS (SELECT {sel}, service_date, trip_id, vehicle_label, t0_sec, t0_sec - {lat} AS cutoff FROM e),
                     r AS (SELECT {sel}, service_date, trip_id AS prev_trip, vehicle_label AS prev_vehicle,
                                  t0_sec + tt AS prev_arrival FROM e)
                SELECT 100 * AVG((prev_arrival IS NOT NULL)::INT) AS coverage,
                       100 * AVG(COALESCE(t0_sec - prev_arrival <= 900, FALSE)::INT) AS within15,
                       100 * AVG(COALESCE(t0_sec - prev_arrival <= 1800, FALSE)::INT) AS within30,
                       MEDIAN(t0_sec - prev_arrival) AS median_age,
                       SUM((prev_trip = trip_id AND prev_vehicle = vehicle_label)::INT) AS same_instance
                FROM l ASOF LEFT JOIN r ON {on} AND r.prev_arrival < l.cutoff""").iloc[0]
            f = f"previous_bus_{key_name}"
            add(f, f"latency {lat}s: previous traversal completed before t0-{lat}, %", r.coverage, n,
                "same service_date only")
            add(f, f"latency {lat}s: ... and completed within 15 / 30 min of t0, %",
                f"{r.within15:.2f} / {r.within30:.2f}", n)
            add(f, f"latency {lat}s: median age (t0 - previous arrival), s", r.median_age, n)
            add(f, f"latency {lat}s: matches from the same trip instance (loops)", int(r.same_instance), n)

    dd = q(con, """SELECT 100 * AVG((prev_plan_departure_sec IS NOT NULL)::INT) AS coverage,
                   MEDIAN(t0_sec - prev_plan_departure_sec) AS median_delay,
                   100 * AVG(COALESCE(ABS(t0_sec - prev_plan_departure_sec) > 3600, FALSE)::INT) AS gt1h FROM e""").iloc[0]
    add("departure_delay", "scheduled departure at stop k-1 available (raw LAG within trip instance), %",
        dd.coverage, n, "delay = t0 - scheduled departure at k-1; known exactly at t0")
    add("departure_delay", "median departure delay, s (plausibility only)", dd.median_delay, n)
    add("departure_delay", "|delay| > 1 h, %", dd.gt1h, n, "schedule-join or block issues; inspect before use")
    rep = q(con, """SELECT 100 * AVG((n_stop < n_seq)::INT) AS pct FROM e JOIN (
                      SELECT service_date, trip_id, vehicle_label, COUNT(DISTINCT stop_id) AS n_stop,
                             COUNT(DISTINCT stop_sequence) AS n_seq FROM raw GROUP BY ALL)
                    USING (service_date, trip_id, vehicle_label)""")["pct"].iloc[0]
    add("all", "eligible rows in trip instances that repeat a stop_id, %", rep, n,
        "join on stop_sequence within a trip instance, not on stop_id")
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------------------

def style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def figure_heatmap(hourly: pd.DataFrame) -> None:
    h = hourly[hourly.day_class.isin(["Weekday", "Weekend"])]
    hours = list(range(3, 27))
    imp = h.pivot(index="day_class", columns="service_hour", values="improvement_s").reindex(columns=hours)
    n = h.pivot(index="day_class", columns="service_hour", values="rows").reindex(columns=hours).fillna(0)
    shown = imp.where(n >= MIN_HEATMAP_CELL_ROWS)
    vmax = np.nanmax(np.abs(shown.to_numpy()))
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 4.8), height_ratios=[1.3, 1], sharex=True)
    ax.imshow(shown.to_numpy(), cmap=DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
    for i, dc in enumerate(shown.index):
        for j, hr in enumerate(hours):
            v = shown.loc[dc, hr]
            txt = "n<5k" if np.isnan(v) else f"{v:+.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    color="white" if not np.isnan(v) and abs(v) > 0.6 * vmax else INK)
    ax.set_yticks(range(len(shown.index)), shown.index)
    ax.set_title("LightGBM (residual on B) MAE improvement over Baseline B, seconds (positive = better)\n"
                 "Weeks 4-7 validation, hour of scheduled departure; Labor Day excluded", fontsize=10, loc="left")
    ax.tick_params(length=0, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    x = np.arange(len(hours))
    for k, (dc, color) in enumerate([("Weekday", COLOR_MODEL), ("Weekend", COLOR_BASELINE)]):
        ax2.bar(x + (k - 0.5) * 0.4, n.loc[dc] / 1e3, width=0.38, color=color, label=dc)
    ax2.set_ylabel("rows (thousands)", fontsize=8, color=INK)
    ax2.set_xticks(x, [f"{hr % 24:02d}" for hr in hours])
    ax2.set_xlabel("scheduled hour (service day, 03 to 02)", fontsize=8)
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    style(ax2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "improvement_heatmap_hour_daytype.png", dpi=150)
    plt.close(fig)


def figure_segments(char: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), width_ratios=[1, 1, 1.3])
    for ax, grouping, title in [(axes[0], "historical_segment_median", "By historical segment median"),
                                (axes[1], "historical_p90_over_median", "By historical P90 / median")]:
        d = char[(char.grouping == grouping) & ~char.grp.str.startswith("0_")].sort_values("grp")
        x = np.arange(len(d))
        ax.bar(x, d.improvement_s, color=COLOR_MODEL, width=0.6)
        for xi, (_, r) in zip(x, d.iterrows()):
            ax.text(xi, r.improvement_s, f"{r.improvement_s:+.2f} s\n{r.improvement_pct:+.1f}%\nn={r.rows / 1e6:.2f}M",
                    ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_xticks(x, [g.split("_", 1)[1] for g in d.grp])
        ax.set_ylim(0, d.improvement_s.max() * 1.45)
        ax.set_ylabel("MAE improvement over Baseline B (s)", fontsize=8)
        ax.set_title(title, fontsize=10, loc="left")
        style(ax)
    d = char[char.grouping == "median_x_p90_over_median"].copy()
    d[["dur", "variab"]] = d.grp.str.split(" \\| ", expand=True)
    d = d[~d.dur.str.startswith("0_") & ~d.variab.str.startswith("0_")]
    pct = d.pivot(index="dur", columns="variab", values="improvement_pct")
    rows = d.pivot(index="dur", columns="variab", values="rows")
    pct = pct.where(rows >= MIN_HEATMAP_CELL_ROWS)
    vmax = np.nanmax(np.abs(pct.to_numpy()))
    ax = axes[2]
    ax.imshow(pct.to_numpy(), cmap=DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(pct.shape[0]):
        for j in range(pct.shape[1]):
            v, nn = pct.iloc[i, j], rows.iloc[i, j]
            ax.text(j, i, "n<5k" if np.isnan(v) else f"{v:+.1f}%\n{nn / 1e3:.0f}k", ha="center", va="center",
                    fontsize=7, color="white" if not np.isnan(v) and abs(v) > 0.6 * vmax else INK)
    ax.set_xticks(range(pct.shape[1]), [c.split("_", 1)[1] for c in pct.columns])
    ax.set_yticks(range(pct.shape[0]), [c.split("_", 1)[1] for c in pct.index])
    ax.set_xlabel("historical P90 / median", fontsize=8)
    ax.set_ylabel("historical segment median", fontsize=8)
    ax.set_title("Relative improvement (%), duration x variability", fontsize=10, loc="left")
    ax.tick_params(length=0, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.suptitle("Weeks 4-7: where LightGBM (residual on B) improves on Baseline B, by as-of segment history",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "improvement_by_segment_history.png", dpi=150)
    plt.close(fig)


def figure_errors(hist: pd.DataFrame, total_rows: int) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.2))
    for m, label, color in [(BASELINE, "Baseline B", COLOR_BASELINE), (MODEL, "LightGBM, residual on B", COLOR_MODEL)]:
        s = hist[(hist.model == m) & (hist.kind == "signed")]
        ax1.step(s.bin + 0.5, 100 * s.n / total_rows, where="mid", color=color, linewidth=1.2, label=label)
        a = hist[(hist.model == m) & (hist.kind == "absolute")].sort_values("bin")
        exceed = 1 - a.n.cumsum() / total_rows
        ax2.plot(a.bin + 1, 100 * exceed, color=color, linewidth=2, label=label)
    ax1.axvline(0, color=MUTED, linewidth=0.8)
    ax1.set_xlim(-90, 60)
    ax1.set_xlabel("signed error = prediction - actual (s, 1 s bins)", fontsize=8)
    ax1.set_ylabel("% of rows", fontsize=8)
    ax1.set_title("Signed error distribution (negative = under-prediction)", fontsize=10, loc="left")
    ax2.set_yscale("log")
    ax2.set_xlim(0, 600)
    ax2.set_xlabel("absolute error threshold (s)", fontsize=8)
    ax2.set_ylabel("% of rows with |error| above threshold (log)", fontsize=8)
    ax2.set_title("Tail of absolute error", fontsize=10, loc="left")
    for ax in (ax1, ax2):
        ax.legend(frameon=False, fontsize=8)
        style(ax)
    fig.suptitle(f"Weeks 4-7 validation, {total_rows:,} identical rows", fontsize=9, x=0.01, ha="left", color=MUTED)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "error_distribution.png", dpi=150)
    plt.close(fig)


def figure_routes(routes: pd.DataFrame, corr: pd.DataFrame) -> None:
    ok = routes[routes.sufficient_sample]
    rho = corr.query("x == 'hist_p90_minus_median_mean_s'").set_index("y")["spearman_rho"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(ok.hist_p90_minus_median_mean_s, ok.improvement_s, s=ok.rows / 2e3, color=COLOR_MODEL, alpha=0.55,
               edgecolor="white", linewidth=0.8)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    for _, r in pd.concat([ok.nlargest(4, "improvement_s"), ok.nsmallest(3, "improvement_s"),
                           ok.nlargest(3, "pct_of_total_improvement")]).drop_duplicates("route_id").iterrows():
        ax.annotate(r.route_id, (r.hist_p90_minus_median_mean_s, r.improvement_s), fontsize=7, color=INK,
                    xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("route mean of as-of segment (P90 - median), s", fontsize=8)
    ax.set_ylabel("MAE improvement over Baseline B (s)", fontsize=8)
    ax.set_title(f"Routes with >= {MIN_ROUTE_ROWS:,} rows (n={len(ok)}), weeks 4-7; marker area = rows\n"
                 f"Spearman rho: {rho['improvement_s']:.2f} (seconds), {rho['improvement_pct']:.2f} (percent); descriptive",
                 fontsize=10, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "route_improvement_vs_variability.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}'; SET preserve_insertion_order = false;")
    load(con)
    write_csv(consistency_checks(con), "consistency_checks.csv")

    overall, signed, bias = overall_metrics(con)
    write_csv(overall, "overall_metrics.csv")
    write_csv(signed, "signed_error_quantiles.csv")
    write_csv(bias, "bias_decomposition.csv")
    write_csv(error_by_bins(con), "error_by_bin.csv")
    hist = error_histograms(con)

    groups, by_week, boot, hourly, hourly_week = time_analysis(con, rng)
    write_csv(groups, "by_time_group.csv")
    write_csv(by_week, "by_time_group_week.csv")
    write_csv(boot, "time_group_day_bootstrap.csv")
    write_csv(hourly, "by_hour_day_class.csv")
    write_csv(hourly_week, "by_hour_day_class_week.csv")

    char, seg_summary, seg_extremes = segment_analysis(con)
    write_csv(char, "by_segment_characteristics.csv")
    write_csv(seg_summary, "segment_concentration.csv")
    write_csv(seg_extremes, "segments_extreme.csv")

    routes, corr, route_peak = route_analysis(con)
    write_csv(routes, "by_route.csv")
    write_csv(corr, "route_correlations.csv")
    write_csv(route_peak, "by_route_period.csv")

    bins, dist, by_err = row_level(con)
    write_csv(bins, "row_improvement_bins.csv")
    write_csv(dist, "row_improvement_distribution.csv")
    write_csv(by_err, "improvement_by_baseline_error_retrospective.csv")

    daily, pairs = stability(con, rng)
    write_csv(daily, "daily_improvement.csv")
    write_csv(pairs, "paired_comparisons.csv")

    write_csv(eta_feasibility(con), "feasibility_eta.csv")
    write_csv(realtime_feasibility(con), "feasibility_realtime.csv")

    total_rows = int(overall.query("scope == 'weeks_4_7_pooled' and model == @MODEL")["rows"].iloc[0])
    figure_heatmap(hourly)
    figure_segments(char)
    figure_errors(hist, total_rows)
    figure_routes(routes, corr)
    print(f"figures in {FIG_DIR.relative_to(MODELING_DIR.parent)}")


if __name__ == "__main__":
    main()
