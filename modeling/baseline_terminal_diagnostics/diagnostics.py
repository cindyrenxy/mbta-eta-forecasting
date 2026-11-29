"""Targeted diagnostics: (A) an hourly historical baseline vs Baseline B and LightGBM, (B) terminal segments.

Run from the repository root:
    uv run python modeling/baseline_terminal_diagnostics/diagnostics.py      (~2-3 min, DuckDB, no training)

Inputs (read only, never modified):
- eda/data/bus_events/YYYY-MM-DD.parquet, weeks 1-7 only, through build_features.build_eligible() (which asserts
  that no file after 2026-10-04 is read). Needed because the hourly baseline's history includes week 1, which is not
  in the feature table. Weeks 4-7 raw files are read again for terminal-event fields. Week 8 is never opened.
- modeling/data/features.parquet (weeks 4-7 rows, Baseline B, flags) and modeling/data/predictions/week{4..7}.parquet.
- modeling/error_analysis/outputs/by_hour_day_class.csv, by_segment_characteristics.csv: consistency checks only.
Outputs: modeling/baseline_terminal_diagnostics/outputs/*.csv and figures/*.png.

Definitions:
- error = prediction - actual; gain of X over Y = MAE(Y) - MAE(X) on identical rows (positive = X better).
- Baseline B (`baseline_cell`): as-of median of segment x day type x time period (cells with >= 10 history rows),
  else segment median -> route x hour median -> global median. History = eligible rows of weeks < evaluation week.
- Hourly baseline H (`baseline_hour`, new): as-of median of segment x day type x scheduled hour, with the same
  as-of rule and the same support threshold (>= 10 rows). Low-support cells fall back to Baseline B unchanged
  (which itself falls back to segment -> route x hour -> global). This is the only modification.
- `hour` is the scheduled departure hour at stop k (`plan_stop_departure_sam`), exactly as in the feature table.
- LightGBM = `lgbm_resid_cell` (static features, residual on Baseline B), from the saved predictions.
- Day class: Labor Day (2026-09-07) = Holiday; otherwise Weekday / Weekend. Baselines treat Labor Day as a Weekday.
- Trip position: first segment (leaves the trip's first stop), last segment (ends at point_type = 'end', and not a
  first segment, as in error_analysis.py), other timepoint / other non-timepoint (by `is_timepoint` at stop k).
- Arrival source (diagnostic): the eligible row's arrival (t0 + tt) is compared with the raw GTFS-RT
  (`gtfs_arrival_dt`) and TransitMaster (`tm_actual_arrival_dt`) arrivals at stop k (both local naive timestamps).
- Tables grouped by realized quantities (tt, excess over history, arrival-source agreement) are retrospective:
  they explain errors but are not groups a deployed system could know.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent
MODELING_DIR = ROOT.parent
sys.path.insert(0, str(MODELING_DIR))
import build_features as bf  # noqa: E402  (reuses the exact eligibility definition and constants)

FEATURES_PATH = MODELING_DIR / "data" / "features.parquet"
PRED_DIR = MODELING_DIR / "data" / "predictions"
ERROR_ANALYSIS_OUTPUTS = MODELING_DIR / "error_analysis" / "outputs"
RAW_DIR = MODELING_DIR.parent / "eda" / "data" / "bus_events"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = ROOT / "figures"
WORK_DB = Path.home() / ".cache" / "mbta_baseline_terminal_work.duckdb"
DUCKDB_MEMORY_LIMIT = "8GB"

EVAL_WEEKS = [4, 5, 6, 7]
EVAL_START, EVAL_END = date(2026, 9, 7), date(2026, 10, 4)  # weeks 4-7; week 8 starts 2026-10-05
MODEL = "lgbm_resid_cell"
MIN_HOUR_CELL_ROWS = bf.MIN_CELL_ROWS  # same support rule as Baseline B
FOCUS_HOURS = [14, 15, 16, 17]  # 14:00-17:59 scheduled departure hour
SOURCE_MISMATCH_S = 60  # GTFS-RT and TransitMaster arrivals "disagree" if they differ by more than this
MIN_STRATUM_ROWS = 200  # reference (non-terminal) rows needed for a stratum to be used in standardization
BOOTSTRAP_REPS, SEED = 10_000, 42
EXPECTED_ROWS = 8_360_466  # weeks 4-7 eligible rows (error_analysis/REPORT.md)

COLOR_LGBM, COLOR_B, COLOR_HOUR = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"

MODELS = {"b": "baseline_cell", "h": "baseline_hour", "l": "lgbm"}
DAY_CLASS_SQL = "CASE WHEN is_holiday THEN 'Holiday' WHEN day_type = 'Weekday' THEN 'Weekday' ELSE 'Weekend' END"
MEDIAN_BIN_SQL = """CASE WHEN seg_median_hist < 10 THEN '1_<10s' WHEN seg_median_hist < 30 THEN '2_10-30s'
  WHEN seg_median_hist < 60 THEN '3_30-60s' WHEN seg_median_hist < 120 THEN '4_60-120s' ELSE '5_120s+' END"""
SPREAD_BIN_SQL = """CASE WHEN seg_p90_hist - seg_median_hist < 5 THEN '1_<5s'
  WHEN seg_p90_hist - seg_median_hist < 10 THEN '2_5-10s' WHEN seg_p90_hist - seg_median_hist < 20 THEN '3_10-20s'
  WHEN seg_p90_hist - seg_median_hist < 40 THEN '4_20-40s' WHEN seg_p90_hist - seg_median_hist < 80 THEN '5_40-80s'
  ELSE '6_80s+' END"""
EXCESS_BIN_SQL = """CASE WHEN excess < 0 THEN '1_<0s' WHEN excess < 30 THEN '2_0-30s' WHEN excess < 120 THEN '3_30-120s'
  WHEN excess < 300 THEN '4_120-300s' ELSE '5_300s+' END"""
SOURCE_DETAIL_SQL = f"""CASE WHEN gtfs_arr_sec IS NULL AND tm_arr_sec IS NULL THEN '0_no_source'
  WHEN tm_arr_sec IS NULL THEN '1_gtfs_only' WHEN gtfs_arr_sec IS NULL THEN '2_tm_only'
  WHEN ABS(gtfs_arr_sec - tm_arr_sec) <= {SOURCE_MISMATCH_S} THEN '3_both_agree_60s'
  WHEN arr_sec = tm_arr_sec AND tm_arr_sec > gtfs_arr_sec THEN '4_disagree_tm_used_tm_later'
  WHEN arr_sec = tm_arr_sec THEN '5_disagree_tm_used_tm_earlier'
  WHEN arr_sec = gtfs_arr_sec THEN '6_disagree_gtfs_used' ELSE '7_disagree_neither_used' END"""


def q(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.execute(sql).fetchdf()


def write_csv(df: pd.DataFrame, name: str) -> None:
    path = OUTPUT_DIR / name
    df.to_csv(path, index=False, float_format="%.4f")
    print(f"wrote {path.relative_to(MODELING_DIR.parent)} ({len(df)} rows)")


# ----------------------------------------------------------------------------------------------------------------
# Loading: eligible rows (weeks 1-7), as-of hourly statistics, evaluation table `e` (weeks 4-7)
# ----------------------------------------------------------------------------------------------------------------

def build_evaluation_table(con: duckdb.DuckDBPyConnection) -> None:
    """Create `e`: weeks 4-7 feature rows + LightGBM prediction + hourly baseline + reproduced Baseline B cell."""
    bf.build_eligible(con)  # tables `ev`, `elig` (weeks 1-7) and the period() macro of build_features.py
    seg = ", ".join(bf.SEG_KEY)
    hour_key, cell_key = seg + ", day_type, hour", ", ".join(bf.CELL_KEY)
    for w in EVAL_WEEKS:
        create = "CREATE TABLE {0} AS" if w == EVAL_WEEKS[0] else "INSERT INTO {0}"
        con.execute(
            f"""
            {create.format('stats_hour')}
            SELECT {w} AS week, {hour_key}, MEDIAN(tt) AS hour_median, COUNT(*) AS hour_n
            FROM elig WHERE week < {w} GROUP BY {hour_key};

            {create.format('stats_cell')}  -- reproduction check of Baseline B's cell statistics
            SELECT {w} AS week, {cell_key}, MEDIAN(tt) AS cell_median, COUNT(*) AS cell_n
            FROM elig WHERE week < {w} GROUP BY {cell_key};
            """
        )
    con.execute("DROP TABLE ev; DROP TABLE elig;")
    hour_join = " AND ".join(f"h.{k} = f.{k}" for k in bf.SEG_KEY + ["day_type", "hour"])
    cell_join = " AND ".join(f"c.{k} = f.{k}" for k in bf.CELL_KEY)
    pred_files = [str(PRED_DIR / f"week{w}.parquet") for w in EVAL_WEEKS]
    con.execute(
        f"""
        CREATE TABLE e AS
        SELECT f.*, p.{MODEL} AS lgbm,
               h.hour_n, h.hour_median, c.cell_n AS cell_n_check, c.cell_median AS cell_median_check,
               COALESCE(CASE WHEN h.hour_n >= {MIN_HOUR_CELL_ROWS} THEN h.hour_median END, f.baseline_cell)
                 AS baseline_hour,
               CASE WHEN h.hour_n >= {MIN_HOUR_CELL_ROWS} THEN 'hour_cell'
                    ELSE 'fallback_B_' || f.baseline_cell_level END AS hour_level,
               {DAY_CLASS_SQL.replace('is_holiday', 'f.is_holiday').replace('day_type', 'f.day_type')} AS day_class
        FROM read_parquet('{FEATURES_PATH}') f
        JOIN read_parquet({pred_files}, union_by_name = true) p USING (row_id)
        LEFT JOIN stats_hour h ON h.week = f.week AND {hour_join}
        LEFT JOIN stats_cell c ON c.week = f.week AND {cell_join}
        WHERE f.week BETWEEN {EVAL_WEEKS[0]} AND {EVAL_WEEKS[-1]};
        """
    )


def raw_files() -> list[str]:
    files = sorted(p for p in RAW_DIR.glob("*.parquet") if EVAL_START <= date.fromisoformat(p.stem) <= EVAL_END)
    assert len(files) == 28 and max(date.fromisoformat(p.stem) for p in files) <= EVAL_END
    return [str(p) for p in files]


def build_terminal_table(con: duckdb.DuckDBPyConnection) -> None:
    """Create `t`: `e` + raw stop-k fields (point type, GTFS-RT / TransitMaster arrivals) + next-trip linkage.

    The next trip is the same vehicle's next trip instance on the same service date, ordered by scheduled start.
    Observed layover = next trip's departure from its first stop - this trip's terminal arrival.
    """
    con.execute(
        f"""
        CREATE TABLE raw AS
        SELECT service_date, trip_id, vehicle_label, stop_sequence, stop_id, point_type, plan_start_time,
               plan_stop_departure_sam, stop_arrival_seconds, stop_departure_seconds, stopped_duration_seconds,
               CAST(epoch(gtfs_arrival_dt) - epoch(service_date::TIMESTAMP) AS BIGINT) AS gtfs_arr_sec,
               CAST(epoch(tm_actual_arrival_dt) - epoch(service_date::TIMESTAMP) AS BIGINT) AS tm_arr_sec
        FROM read_parquet({raw_files()})
        WHERE route_id NOT LIKE 'Shuttle%';

        CREATE TABLE nxt AS
        WITH inst AS (
          SELECT service_date, vehicle_label, trip_id, MIN(plan_start_time) AS plan_start,
                 MIN(stop_departure_seconds) FILTER (WHERE point_type = 'start') AS start_dep,
                 MIN(stop_arrival_seconds) FILTER (WHERE point_type = 'start') AS start_arr,
                 MIN(plan_stop_departure_sam) FILTER (WHERE point_type = 'start') AS plan_start_dep,
                 ANY_VALUE(stop_id) FILTER (WHERE point_type = 'start') AS start_stop
          FROM raw GROUP BY ALL
        )
        SELECT service_date, vehicle_label, trip_id,
               LEAD(trip_id) OVER w AS next_trip, LEAD(start_dep) OVER w AS next_start_dep,
               LEAD(start_arr) OVER w AS next_start_arr, LEAD(plan_start_dep) OVER w AS next_plan_start_dep,
               LEAD(start_stop) OVER w AS next_start_stop
        FROM inst WINDOW w AS (PARTITION BY service_date, vehicle_label ORDER BY plan_start, trip_id);

        CREATE TABLE t AS
        WITH j AS (
          SELECT e.*, r.point_type, r.stopped_duration_seconds, r.stop_departure_seconds AS dep_sec,
                 r.plan_stop_departure_sam AS plan_sec_k, r.gtfs_arr_sec, r.tm_arr_sec, e.t0_sec + e.tt AS arr_sec,
                 CASE WHEN e.is_first_segment THEN 'first' WHEN e.is_last_segment THEN 'last'
                      WHEN e.is_timepoint THEN 'other_timepoint' ELSE 'other_non_timepoint' END AS position,
                 e.tt - e.seg_median_hist AS excess,
                 n.next_trip IS NOT NULL AS has_next_trip, n.next_start_stop = r.stop_id AS next_same_stop,
                 n.next_start_dep - (e.t0_sec + e.tt) AS obs_layover,
                 n.next_start_dep - r.gtfs_arr_sec AS obs_layover_gtfs,
                 n.next_plan_start_dep - r.plan_stop_departure_sam AS plan_layover,
                 n.next_start_arr = e.t0_sec + e.tt AS next_start_arr_eq_arr
          FROM e
          JOIN raw r USING (service_date, trip_id, vehicle_label, stop_sequence)
          LEFT JOIN nxt n USING (service_date, vehicle_label, trip_id)
        )
        SELECT *,
               CASE WHEN gtfs_arr_sec IS NULL AND tm_arr_sec IS NULL THEN 'none'
                    WHEN arr_sec = gtfs_arr_sec THEN 'gtfs' WHEN arr_sec = tm_arr_sec THEN 'tm'
                    ELSE 'neither' END AS arrival_source,
               {SOURCE_DETAIL_SQL} AS source_detail,
               gtfs_arr_sec IS NOT NULL AND tm_arr_sec IS NOT NULL
                 AND ABS(gtfs_arr_sec - tm_arr_sec) <= {SOURCE_MISMATCH_S} AS sources_agree,
               -- Diagnostic alternative target only (the official target is unchanged): GTFS-RT arrival if present.
               CASE WHEN gtfs_arr_sec >= t0_sec THEN gtfs_arr_sec - t0_sec ELSE tt END AS tt_gtfs
        FROM j;
        """
    )


# ----------------------------------------------------------------------------------------------------------------
# Consistency checks
# ----------------------------------------------------------------------------------------------------------------

def consistency_checks(con: duckdb.DuckDBPyConnection) -> None:
    checks = []

    def add(name: str, value, expected, ok: bool) -> None:
        checks.append({"check": name, "value": value, "expected": expected, "passed": bool(ok)})

    m = q(con, f"""SELECT COUNT(*) AS n, MAX(service_date) AS max_date, MAX(week) AS max_week,
                   SUM((cell_n_check IS DISTINCT FROM NULLIF(cell_n_hist, 0))::INT) AS cell_n_mismatch,
                   MAX(ABS(cell_median_check - baseline_cell)) FILTER (WHERE cell_n_check >= {bf.MIN_CELL_ROWS})
                     AS cell_median_max_diff,
                   SUM((lgbm IS NULL OR baseline_hour IS NULL)::INT) AS null_predictions,
                   SUM((hour_n > cell_n_hist)::INT) AS hour_n_exceeds_cell_n,
                   COUNT(DISTINCT time_period) FILTER (WHERE hour = 15) AS periods_at_15,
                   ANY_VALUE(time_period) FILTER (WHERE hour = 15) AS period_at_15
                   FROM e""").iloc[0]
    add("weeks 4-7 eligible rows", int(m.n), EXPECTED_ROWS, m.n == EXPECTED_ROWS)
    add("max service date", str(m.max_date.date()), f"<= {EVAL_END}", m.max_date.date() <= EVAL_END)
    add("max evaluation week", int(m.max_week), "<= 7", m.max_week <= 7)
    add("reproduced as-of cell counts = cell_n_hist (mismatching rows)", int(m.cell_n_mismatch), 0,
        m.cell_n_mismatch == 0)
    add("reproduced as-of cell median = baseline_cell where cell used (max abs diff)", float(m.cell_median_max_diff),
        0, m.cell_median_max_diff < 1e-9)
    add("rows with a missing prediction", int(m.null_predictions), 0, m.null_predictions == 0)
    add("hour cell count never exceeds its period cell count (rows)", int(m.hour_n_exceeds_cell_n), 0,
        m.hour_n_exceeds_cell_n == 0)
    add("scheduled hour 15 maps to one time period", f"{m.periods_at_15} ({m.period_at_15})", "1 (3_midday)",
        m.periods_at_15 == 1 and m.period_at_15 == "3_midday")
    macro = con.execute("SELECT period(15), period(16), period(9), period(10)").fetchone()
    add("build_features period() macro: hours 15, 16, 9, 10", ", ".join(macro),
        "3_midday, 4_pm_peak, 2_am_peak, 3_midday", macro == ("3_midday", "4_pm_peak", "2_am_peak", "3_midday"))

    # Reproduce the two findings under investigation from the error-analysis outputs.
    ref = pd.read_csv(ERROR_ANALYSIS_OUTPUTS / "by_hour_day_class.csv")
    ref = ref[(ref.grouping == "hour") & (ref.grp.astype(str) == "15") & (ref.day_class == "Weekday")].iloc[0]
    mine = q(con, """SELECT COUNT(*) AS n, AVG(ABS(baseline_cell - tt)) - AVG(ABS(lgbm - tt)) AS gain
                     FROM e WHERE day_class = 'Weekday' AND hour = 15""").iloc[0]
    add("weekday 15:00 rows / LightGBM gain vs error_analysis", f"{int(mine.n)} / {mine.gain:.4f}",
        f"{int(ref.rows)} / {ref.improvement_s:.4f}", mine.n == ref.rows and abs(mine.gain - ref.improvement_s) < 1e-3)
    ref = pd.read_csv(ERROR_ANALYSIS_OUTPUTS / "by_segment_characteristics.csv")
    ref = ref[(ref.grouping == "trip_position") & (ref.grp == "5_last_segment")].iloc[0]
    mine = q(con, """SELECT SUM((position = 'last')::INT) AS n,
                     100 * SUM(ABS(baseline_cell - tt) - ABS(lgbm - tt)) FILTER (WHERE position = 'last')
                       / SUM(ABS(baseline_cell - tt) - ABS(lgbm - tt)) AS share,
                     COUNT(*) AS n_all FROM t""").iloc[0]
    add("eligible rows joined 1:1 to raw events", int(mine.n_all), EXPECTED_ROWS, mine.n_all == EXPECTED_ROWS)
    add("last-segment rows / share of total gain (%) vs error_analysis", f"{int(mine.n)} / {mine.share:.2f}",
        f"{int(ref.rows)} / {ref.pct_of_total_improvement:.2f}",
        mine.n == ref.rows and abs(mine.share - ref.pct_of_total_improvement) < 0.01)
    result = pd.DataFrame(checks)
    write_csv(result, "consistency_checks.csv")
    failed = result.loc[~result["passed"], "check"].tolist()
    assert not failed, f"consistency checks failed: {failed}"


# ----------------------------------------------------------------------------------------------------------------
# Part A: hourly historical baseline
# ----------------------------------------------------------------------------------------------------------------

def metric_sql() -> str:
    parts = ["COUNT(*) AS rows", "AVG((hour_level = 'hour_cell')::INT) AS share_hour_cell"]
    for k, col in MODELS.items():
        parts += [f"AVG(ABS({col} - tt)) AS mae_{k}", f"SQRT(AVG(POWER({col} - tt, 2))) AS rmse_{k}",
                  f"AVG({col} - tt) AS bias_{k}", f"MEDIAN(ABS({col} - tt)) AS medae_{k}"]
    return ", ".join(parts)


def add_gains(df: pd.DataFrame) -> pd.DataFrame:
    df["gain_h_vs_b"] = df.mae_b - df.mae_h
    df["gain_l_vs_b"] = df.mae_b - df.mae_l
    df["gain_l_vs_h"] = df.mae_h - df.mae_l
    df["share_of_lgbm_gain_explained_by_h"] = df.gain_h_vs_b / df.gain_l_vs_b
    return df


def part_a(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    mapping = q(con, """SELECT hour, time_period, COUNT(*) AS rows FROM e GROUP BY ALL ORDER BY hour""")
    write_csv(mapping, "a_hour_to_period_mapping.csv")

    overall = q(con, f"""SELECT 'weeks_4_7_pooled' AS scope, {metric_sql()} FROM e
                         UNION ALL SELECT 'week_' || week, {metric_sql()} FROM e GROUP BY week
                         UNION ALL SELECT 'day_class_' || day_class, {metric_sql()} FROM e GROUP BY day_class
                         ORDER BY scope""")
    weeks = overall[overall.scope.str.startswith("week_")]
    mean_row = weeks.drop(columns="scope").mean().to_frame().T.assign(scope="equal_week_mean")
    overall = add_gains(pd.concat([overall, mean_row], ignore_index=True))
    write_csv(overall, "a_overall.csv")

    coverage = q(con, """SELECT hour_level, COUNT(*) AS rows, COUNT(*) / SUM(COUNT(*)) OVER () AS share,
                         AVG(ABS(baseline_cell - tt)) AS mae_b, AVG(ABS(baseline_hour - tt)) AS mae_h,
                         AVG(ABS(lgbm - tt)) AS mae_l, MEDIAN(hour_n) AS median_hour_cell_rows
                         FROM e GROUP BY 1 ORDER BY 1""")
    write_csv(coverage, "a_coverage_by_level.csv")

    by_hour = add_gains(q(con, f"""SELECT day_class, hour, (hour - 3 + 24) % 24 + 3 AS service_hour, {metric_sql()}
                                   FROM e GROUP BY ALL ORDER BY day_class, service_hour"""))
    write_csv(by_hour, "a_by_hour_day_class.csv")

    focus = add_gains(q(con, f"""SELECT hour, week, {metric_sql()} FROM e
                                 WHERE day_class = 'Weekday' AND hour IN ({', '.join(map(str, FOCUS_HOURS))})
                                 GROUP BY ALL ORDER BY hour, week"""))
    write_csv(focus, "a_weekday_focus_hours_by_week.csv")

    position = q(con, """SELECT CASE WHEN is_last_segment AND NOT is_first_segment THEN 'last_segment'
                                     ELSE 'other' END AS position, COUNT(*) AS rows,
                         AVG(ABS(baseline_cell - tt)) AS mae_b, AVG(ABS(baseline_hour - tt)) AS mae_h,
                         AVG(ABS(lgbm - tt)) AS mae_l,
                         SUM(ABS(baseline_cell - tt) - ABS(lgbm - tt)) AS gain_l_sum,
                         SUM(ABS(baseline_cell - tt) - ABS(baseline_hour - tt)) AS gain_h_sum
                         FROM e WHERE day_class = 'Weekday' AND hour = 15 GROUP BY 1 ORDER BY 1""")
    for k in ["l", "h"]:
        position[f"share_of_hour_gain_{k}"] = position[f"gain_{k}_sum"] / position[f"gain_{k}_sum"].sum()
    write_csv(position, "a_weekday_15_by_trip_position.csv")
    write_csv(day_bootstrap(con), "a_paired_day_bootstrap.csv")
    return by_hour


def day_bootstrap(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """95% paired bootstrap over service days of pooled MAE gains (resampling the days of each group)."""
    groups = {
        "all_rows": "TRUE",
        "weekday_15": "day_class = 'Weekday' AND hour = 15",
        "weekday_14_to_17": f"day_class = 'Weekday' AND hour IN ({', '.join(map(str, FOCUS_HOURS))})",
    }
    comparisons = [("h", "b"), ("l", "b"), ("l", "h")]  # gain of first over second
    rng = np.random.default_rng(SEED)
    rows = []
    for name, cond in groups.items():
        daily = q(con, f"""SELECT service_date, COUNT(*) AS n, SUM(ABS(baseline_cell - tt)) AS b,
                           SUM(ABS(baseline_hour - tt)) AS h, SUM(ABS(lgbm - tt)) AS l
                           FROM e WHERE {cond} GROUP BY 1""")
        n = daily["n"].to_numpy()
        idx = rng.integers(0, len(daily), size=(BOOTSTRAP_REPS, len(daily)))
        for better, worse in comparisons:
            d = (daily[worse] - daily[better]).to_numpy()
            boot = d[idx].sum(axis=1) / n[idx].sum(axis=1)
            rows.append({"group": name, "comparison": f"{better}_vs_{worse}", "days": len(daily),
                         "gain_s": d.sum() / n.sum(), "ci_low": np.quantile(boot, 0.025),
                         "ci_high": np.quantile(boot, 0.975), "days_positive": int((d > 0).sum())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------
# Part B: terminal segments
# ----------------------------------------------------------------------------------------------------------------

def part_b(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame]:
    total_gain = q(con, "SELECT SUM(ABS(baseline_cell - tt) - ABS(lgbm - tt)) AS g FROM t").g.iloc[0]

    distribution = q(con, f"""
        SELECT position, COUNT(*) AS rows, COUNT(*) / SUM(COUNT(*)) OVER () AS share_rows,
               AVG(tt) AS tt_mean, QUANTILE_CONT(tt, 0.1) AS tt_p10, MEDIAN(tt) AS tt_p50,
               QUANTILE_CONT(tt, 0.9) AS tt_p90, QUANTILE_CONT(tt, 0.99) AS tt_p99, AVG((tt = 0)::INT) AS share_tt_0,
               MEDIAN(seg_median_hist) AS hist_median_p50, MEDIAN(seg_p90_hist - seg_median_hist) AS hist_spread_p50,
               AVG((excess > 300)::INT) AS share_tt_above_hist_median_300s,
               MEDIAN(plan_tt) AS plan_tt_p50, MEDIAN(tt - plan_tt) AS tt_minus_plan_tt_p50,
               AVG(ABS(baseline_cell - tt)) AS mae_b, AVG(ABS(baseline_hour - tt)) AS mae_h,
               AVG(ABS(lgbm - tt)) AS mae_l, SQRT(AVG(POWER(baseline_cell - tt, 2))) AS rmse_b,
               SQRT(AVG(POWER(lgbm - tt, 2))) AS rmse_l, AVG(baseline_cell - tt) AS bias_b, AVG(lgbm - tt) AS bias_l,
               MEDIAN(ABS(baseline_cell - tt)) AS medae_b,
               AVG(ABS(baseline_cell - tt)) - AVG(ABS(lgbm - tt)) AS gain_l,
               SUM(ABS(baseline_cell - tt) - ABS(lgbm - tt)) / {total_gain} AS share_of_total_gain_l
        FROM t GROUP BY 1 ORDER BY 1""")
    write_csv(distribution, "b_distribution_by_position.csv")

    by_median = q(con, f"""
        SELECT position, {MEDIAN_BIN_SQL} AS hist_median_bin, COUNT(*) AS rows, MEDIAN(tt) AS tt_p50,
               QUANTILE_CONT(tt, 0.9) AS tt_p90, MEDIAN(seg_p90_hist - seg_median_hist) AS hist_spread_p50,
               AVG((excess > 300)::INT) AS share_tt_above_hist_median_300s,
               AVG(ABS(baseline_cell - tt)) AS mae_b, AVG(ABS(lgbm - tt)) AS mae_l,
               AVG(ABS(baseline_cell - tt)) - AVG(ABS(lgbm - tt)) AS gain_l
        FROM t WHERE position IN ('last', 'other_timepoint', 'other_non_timepoint') AND seg_median_hist IS NOT NULL
        GROUP BY ALL ORDER BY 2, 1""")
    write_csv(by_median, "b_by_hist_median_bin.csv")

    semantics = q(con, f"""
        SELECT position, COUNT(*) AS rows,
               AVG((dep_sec = arr_sec)::INT) AS share_departure_eq_arrival,
               AVG((stopped_duration_seconds = 0)::INT) AS share_dwell_0,
               AVG(is_timepoint::INT) AS share_timepoint,
               AVG((gtfs_arr_sec IS NOT NULL)::INT) AS share_has_gtfs,
               AVG((tm_arr_sec IS NOT NULL)::INT) AS share_has_tm,
               AVG((arrival_source = 'gtfs')::INT) AS share_arrival_eq_gtfs,
               AVG((arrival_source = 'tm')::INT) AS share_arrival_eq_tm_not_gtfs,
               AVG((arrival_source = 'neither')::INT) AS share_arrival_eq_neither,
               AVG((arrival_source = 'tm')::INT) FILTER (WHERE gtfs_arr_sec IS NOT NULL AND tm_arr_sec IS NOT NULL)
                 AS share_tm_used_when_both,
               AVG((gtfs_arr_sec < t0_sec)::INT) FILTER (WHERE arrival_source = 'tm' AND gtfs_arr_sec IS NOT NULL)
                 AS share_gtfs_before_t0_when_tm_used,
               AVG((NOT sources_agree)::INT) FILTER (WHERE gtfs_arr_sec IS NOT NULL AND tm_arr_sec IS NOT NULL)
                 AS share_sources_disagree_60s_when_both,
               QUANTILE_CONT(gtfs_arr_sec - tm_arr_sec, 0.05) AS gtfs_minus_tm_p05,
               MEDIAN(gtfs_arr_sec - tm_arr_sec) AS gtfs_minus_tm_p50,
               QUANTILE_CONT(gtfs_arr_sec - tm_arr_sec, 0.95) AS gtfs_minus_tm_p95,
               AVG(has_next_trip::INT) AS share_has_next_trip,
               AVG(next_same_stop::INT) AS share_next_trip_starts_same_stop,
               AVG(next_start_arr_eq_arr::INT) AS share_next_start_arrival_eq_this_arrival,
               MEDIAN(obs_layover) AS obs_layover_p50, MEDIAN(plan_layover) AS plan_layover_p50,
               AVG((obs_layover < 0)::INT) FILTER (WHERE obs_layover IS NOT NULL) AS share_arrival_after_next_departure,
               AVG((obs_layover_gtfs < 0)::INT) FILTER (WHERE obs_layover < 0 AND gtfs_arr_sec IS NOT NULL)
                 AS share_of_those_gtfs_also_after_next_departure
        FROM t GROUP BY 1 ORDER BY 1""")
    # Layover / next-trip fields are only meaningful at the trip end.
    layover_cols = [c for c in semantics.columns if "next" in c or "layover" in c]
    semantics.loc[semantics.position != "last", layover_cols] = np.nan
    write_csv(semantics, "b_event_semantics.csv")

    source = q(con, f"""
        SELECT position, source_detail, COUNT(*) AS rows,
               COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY position) AS share_of_position_rows,
               MEDIAN(tt) AS tt_p50, MEDIAN(excess) AS excess_p50, AVG((excess > 300)::INT) AS share_excess_300s,
               MEDIAN(gtfs_arr_sec - tm_arr_sec) AS gtfs_minus_tm_p50,
               AVG(ABS(baseline_cell - tt)) AS mae_b, AVG(ABS(lgbm - tt)) AS mae_l,
               SUM(ABS(baseline_cell - tt)) / SUM(SUM(ABS(baseline_cell - tt))) OVER (PARTITION BY position)
                 AS share_of_position_abs_error_b,
               SUM(ABS(baseline_cell - tt) - ABS(lgbm - tt))
                 / SUM(SUM(ABS(baseline_cell - tt) - ABS(lgbm - tt))) OVER (PARTITION BY position)
                 AS share_of_position_gain_l,
               MEDIAN(tt_gtfs) AS tt_gtfs_p50, AVG(ABS(baseline_cell - tt_gtfs)) AS mae_b_vs_tt_gtfs,
               AVG(ABS(lgbm - tt_gtfs)) AS mae_l_vs_tt_gtfs,
               MEDIAN(obs_layover) AS obs_layover_p50, MEDIAN(plan_layover) AS plan_layover_p50,
               AVG((obs_layover < 0)::INT) FILTER (WHERE obs_layover IS NOT NULL) AS share_arrival_after_next_departure
        FROM t WHERE position IN ('last', 'other_timepoint') GROUP BY 1, 2 ORDER BY 1, 2""")
    layover_cols = ["obs_layover_p50", "plan_layover_p50", "share_arrival_after_next_departure"]
    source.loc[source.position != "last", layover_cols] = np.nan  # next-trip linkage only applies at trip end
    write_csv(source, "b_arrival_source_groups.csv")

    excess = q(con, f"""
        SELECT position, {EXCESS_BIN_SQL} AS excess_bin, COUNT(*) AS rows,
               COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY position) AS share_of_position_rows,
               SUM(ABS(baseline_cell - tt)) / SUM(SUM(ABS(baseline_cell - tt))) OVER (PARTITION BY position)
                 AS share_of_position_abs_error_b,
               AVG((source_detail = '4_disagree_tm_used_tm_later')::INT) AS share_tm_used_tm_later_60s,
               AVG((arrival_source = 'tm')::INT) AS share_arrival_eq_tm_not_gtfs,
               MEDIAN(gtfs_arr_sec - tm_arr_sec) AS gtfs_minus_tm_p50,
               MEDIAN(obs_layover) AS obs_layover_p50, MEDIAN(plan_layover) AS plan_layover_p50,
               AVG((obs_layover < 60)::INT) FILTER (WHERE obs_layover IS NOT NULL) AS share_obs_layover_below_60s,
               AVG((obs_layover < 0)::INT) FILTER (WHERE obs_layover IS NOT NULL) AS share_arrival_after_next_departure,
               AVG(ABS(baseline_cell - tt)) AS mae_b, AVG(ABS(lgbm - tt)) AS mae_l,
               AVG(ABS(baseline_cell - tt)) - AVG(ABS(lgbm - tt)) AS gain_l
        FROM t WHERE position IN ('last', 'other_timepoint') AND seg_median_hist IS NOT NULL
        GROUP BY 1, 2 ORDER BY 1, 2""")
    layover_cols = [c for c in excess.columns if "layover" in c or "next_departure" in c]
    excess.loc[excess.position != "last", layover_cols] = np.nan
    write_csv(excess, "b_excess_bins_retrospective.csv")

    sensitivity = q(con, f"""
        SELECT position, COUNT(*) AS rows, AVG((tt_gtfs <> tt)::INT) AS share_target_changed,
               AVG((ABS(tt_gtfs - tt) > {SOURCE_MISMATCH_S})::INT) AS share_changed_over_60s,
               AVG(tt) AS tt_mean, AVG(tt_gtfs) AS tt_gtfs_mean,
               AVG(ABS(baseline_cell - tt)) AS mae_b, AVG(ABS(lgbm - tt)) AS mae_l,
               AVG(ABS(baseline_cell - tt_gtfs)) AS mae_b_vs_tt_gtfs, AVG(ABS(lgbm - tt_gtfs)) AS mae_l_vs_tt_gtfs,
               SUM(ABS(baseline_cell - tt) - ABS(lgbm - tt)) AS gain_l_sum,
               SUM(ABS(baseline_cell - tt_gtfs) - ABS(lgbm - tt_gtfs)) AS gain_l_sum_vs_tt_gtfs
        FROM t GROUP BY 1 ORDER BY 1""")
    for col in ["gain_l_sum", "gain_l_sum_vs_tt_gtfs"]:
        sensitivity[col.replace("gain_l_sum", "share_of_total_gain")] = sensitivity[col] / sensitivity[col].sum()
    write_csv(sensitivity, "b_gtfs_arrival_sensitivity.csv")

    standardized = standardization(con)
    write_csv(standardized, "b_stratified_standardization.csv")
    route_and_segment_concentration(con, total_gain)
    return source, standardized


def standardization(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Observed terminal MAE vs the MAE that non-terminal (middle) rows have in the same as-of strata.

    Direct standardization: expected = sum over strata of terminal rows x reference MAE in that stratum, using
    strata with >= MIN_STRATUM_ROWS reference rows (coverage reported). Reference = all non-first, non-last rows.
    """
    strata = q(con, f"""
        SELECT position = 'last' AS is_last, COALESCE(sources_agree, FALSE) AS sources_agree, route_id,
               {MEDIAN_BIN_SQL} AS median_bin, {SPREAD_BIN_SQL} AS spread_bin, COUNT(*) AS n,
               SUM(ABS(baseline_cell - tt)) AS sum_b, SUM(ABS(lgbm - tt)) AS sum_l
        FROM t WHERE position <> 'first' AND seg_median_hist IS NOT NULL GROUP BY ALL""")
    levels = {"hist_median": ["median_bin"], "hist_median_x_spread": ["median_bin", "spread_bin"],
              "route_x_hist_median_x_spread": ["route_id", "median_bin", "spread_bin"]}
    subsets = {"all_terminal_rows": strata.is_last,
               "terminal_rows_sources_agree_60s": strata.is_last & strata.sources_agree}
    rows = []
    for level, keys in levels.items():
        ref = strata[~strata.is_last].groupby(keys)[["n", "sum_b", "sum_l"]].sum()
        ref = ref[ref.n >= MIN_STRATUM_ROWS]
        ref_mae_b, ref_mae_l = ref.sum_b / ref.n, ref.sum_l / ref.n
        for subset, mask in subsets.items():
            term = strata[mask].groupby(keys)[["n", "sum_b", "sum_l"]].sum()
            covered = term.join(pd.DataFrame({"ref_b": ref_mae_b, "ref_l": ref_mae_l}), how="inner")
            n = covered.n.sum()
            obs_b, obs_l = covered.sum_b.sum() / n, covered.sum_l.sum() / n
            exp_b, exp_l = (covered.n * covered.ref_b).sum() / n, (covered.n * covered.ref_l).sum() / n
            rows.append({"strata": level, "terminal_subset": subset, "terminal_rows": int(term.n.sum()),
                         "coverage": n / term.n.sum(), "strata_used": len(covered),
                         "observed_mae_b": obs_b, "expected_mae_b": exp_b, "ratio_b": obs_b / exp_b,
                         "observed_mae_l": obs_l, "expected_mae_l": exp_l,
                         "observed_gain_l": obs_b - obs_l, "expected_gain_l": exp_b - exp_l})
    return pd.DataFrame(rows)


def route_and_segment_concentration(con: duckdb.DuckDBPyConnection, total_gain: float) -> None:
    routes = q(con, f"""
        WITH other AS (SELECT route_id, AVG(ABS(baseline_cell - tt)) AS mae_b_non_terminal FROM t
                       WHERE position NOT IN ('first', 'last') GROUP BY 1)
        SELECT route_id, COUNT(*) AS terminal_rows, AVG(ABS(baseline_cell - tt)) AS mae_b,
               AVG(ABS(lgbm - tt)) AS mae_l, ANY_VALUE(o.mae_b_non_terminal) AS mae_b_non_terminal,
               SUM(ABS(baseline_cell - tt)) AS abs_error_b_sum, SUM(ABS(baseline_cell - tt) - ABS(lgbm - tt)) AS gain_l_sum,
               AVG((excess > 300)::INT) AS share_excess_300s,
               AVG((source_detail = '4_disagree_tm_used_tm_later')::INT) AS share_tm_used_tm_later_60s,
               MEDIAN(obs_layover) AS obs_layover_p50, MEDIAN(plan_layover) AS plan_layover_p50
        FROM t LEFT JOIN other o USING (route_id) WHERE position = 'last' GROUP BY 1 ORDER BY gain_l_sum DESC""")
    term_gain, term_err = routes.gain_l_sum.sum(), routes.abs_error_b_sum.sum()
    routes["share_of_terminal_gain"] = routes.gain_l_sum / term_gain
    routes["cum_share_of_terminal_gain"] = routes.share_of_terminal_gain.cumsum()
    routes["share_of_terminal_abs_error_b"] = routes.abs_error_b_sum / term_err
    routes["share_of_total_gain"] = routes.gain_l_sum / total_gain
    write_csv(routes, "b_terminal_by_route.csv")

    segments = q(con, f"""
        SELECT route_id, direction_id, previous_stop_id, stop_id, COUNT(*) AS rows, MEDIAN(tt) AS tt_p50,
               QUANTILE_CONT(tt, 0.9) AS tt_p90, AVG(ABS(baseline_cell - tt)) AS mae_b, AVG(ABS(lgbm - tt)) AS mae_l,
               SUM(ABS(baseline_cell - tt) - ABS(lgbm - tt)) AS gain_l_sum,
               AVG((source_detail = '4_disagree_tm_used_tm_later')::INT) AS share_tm_used_tm_later_60s,
               MEDIAN(gtfs_arr_sec - tm_arr_sec) AS gtfs_minus_tm_p50,
               MEDIAN(obs_layover) AS obs_layover_p50, MEDIAN(plan_layover) AS plan_layover_p50
        FROM t WHERE position = 'last' GROUP BY ALL ORDER BY gain_l_sum DESC""")
    segments["share_of_terminal_gain"] = segments.gain_l_sum / term_gain
    segments["cum_share_of_terminal_gain"] = segments.share_of_terminal_gain.cumsum()
    write_csv(segments.head(20), "b_terminal_top_segments.csv")

    summary = []
    for name, df, col in [("routes", routes, "gain_l_sum"), ("segments", segments, "gain_l_sum"),
                          ("routes_by_abs_error_b", routes.sort_values("abs_error_b_sum", ascending=False),
                           "abs_error_b_sum")]:
        share = df[col].to_numpy() / df[col].sum()
        for k in [1, 5, 10, 20]:
            summary.append({"unit": name, "top_k": k, "units_total": len(df), "share": share[:k].sum()})
    write_csv(pd.DataFrame(summary), "b_terminal_concentration.csv")


# ----------------------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------------------

def style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def figure_hourly(by_hour: pd.DataFrame) -> None:
    d = by_hour[by_hour.day_class == "Weekday"].sort_values("service_hour")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axvspan(13.5, 17.5, color=GRID, alpha=0.5, linewidth=0)
    ax.axhline(0, color=MUTED, linewidth=1)
    for col, label, color in [("gain_l_vs_b", "LightGBM (static)", COLOR_LGBM),
                              ("gain_h_vs_b", "Hourly baseline", COLOR_HOUR)]:
        ax.plot(d.service_hour, d[col], marker="o", markersize=4, linewidth=2, color=color, label=label)
    ticks = list(range(4, 27, 2))
    ax.set_xticks(ticks, [f"{h % 24:02d}" for h in ticks])
    ax.set_xlabel("Scheduled departure hour (service day)", color=INK)
    ax.set_ylabel("MAE gain over Baseline B (s)", color=INK)
    ax.set_title("Weekday MAE gain over Baseline B by hour, weeks 4-7 (shaded: 14:00-17:59)", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "weekday_hourly_gain.png", dpi=150)
    plt.close(fig)


def figure_terminal(source: pd.DataFrame, standardized: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    labels = {"1_gtfs_only": "GTFS only", "2_tm_only": "TM only", "3_both_agree_60s": "Both agree (≤60 s)",
              "4_disagree_tm_used_tm_later": "TM used, TM later", "5_disagree_tm_used_tm_earlier": "TM used, TM earlier",
              "6_disagree_gtfs_used": "GTFS used", "7_disagree_neither_used": "Neither used"}
    s = source[source.source_detail.isin(labels)]
    cats = [c for c in labels if c in set(s.source_detail)]
    x = np.arange(len(cats))
    width = 0.38
    for i, (pos, label, color) in enumerate([("last", "Last segment", COLOR_B),
                                             ("other_timepoint", "Other timepoint", MUTED)]):
        d = s[s.position == pos].set_index("source_detail").reindex(cats)
        axes[0].bar(x + (i - 0.5) * width, 100 * d.share_of_position_abs_error_b.fillna(0), width * 0.95,
                    color=color, label=label)
    axes[0].set_xticks(x, [labels[c] for c in cats], rotation=30, ha="right", fontsize=8)
    axes[0].set_ylabel("Share of the group's Baseline B absolute error (%)", color=INK, fontsize=9)
    axes[0].set_title("Arrival source at stop k (retrospective)", color=INK, fontsize=10)
    axes[0].legend(frameon=False, fontsize=9)
    style(axes[0])

    d = standardized[standardized.strata == "route_x_hist_median_x_spread"]
    names = {"all_terminal_rows": "All last segments", "terminal_rows_sources_agree_60s": "Sources agree (≤60 s)"}
    x = np.arange(len(d))
    axes[1].bar(x - 0.2, d.observed_mae_b, 0.38, color=COLOR_B, label="Observed (last segments)")
    axes[1].bar(x + 0.2, d.expected_mae_b, 0.38, color=MUTED, label="Expected from non-terminal rows")
    for xi, (o, e) in enumerate(zip(d.observed_mae_b, d.expected_mae_b)):
        axes[1].text(xi - 0.2, o, f"{o:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
        axes[1].text(xi + 0.2, e, f"{e:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
    axes[1].set_xticks(x, [names[v] for v in d.terminal_subset], fontsize=9)
    axes[1].set_ylabel("Baseline B MAE (s)", color=INK, fontsize=9)
    axes[1].set_title("Same route x hist. median x spread strata (covered rows)", color=INK, fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)
    style(axes[1])
    fig.suptitle("Last-segment errors, weeks 4-7", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "terminal_diagnostics.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DB.parent.mkdir(parents=True, exist_ok=True)
    WORK_DB.unlink(missing_ok=True)
    con = duckdb.connect(str(WORK_DB))
    con.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}'; SET preserve_insertion_order = false;")
    build_evaluation_table(con)
    build_terminal_table(con)
    consistency_checks(con)
    by_hour = part_a(con)
    source, standardized = part_b(con)
    figure_hourly(by_hour)
    figure_terminal(source, standardized)
    con.close()
    WORK_DB.unlink()


if __name__ == "__main__":
    main()
