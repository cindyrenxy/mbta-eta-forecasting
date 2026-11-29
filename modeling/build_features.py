"""Build the modeling feature table (one row per eligible segment traversal) with as-of historical statistics.

Input: eda/data/bus_events/YYYY-MM-DD.parquet. Only files up to the end of LAST_WEEK are read, so the
test week (week 8) is never opened.
Outputs:
- modeling/data/features.parquet: weeks 2..LAST_WEEK, keys + target + features + slicing flags.
- modeling/outputs/dataset_funnel.csv: eligibility funnel per week.
- modeling/outputs/feature_missingness.csv: share of NULL values per column and week.
- modeling/outputs/dataset_checks.csv: definition, duplicate, leakage and baseline-reproduction checks.

Key definitions (same as eda/build_eda_tables.py; see docs/MODELING_DATASET_SPEC.md):
- Prediction time t0 = observed departure from the previous stop k-1.
- Target tt = arrival at stop k - departure at stop k-1 (excludes dwell at k). Never imputed.
- Eligible rows: complete service day, not a shuttle route, not the first stop of a trip, observed departure
  at the previous stop, 0 <= tt <= 7200 s. No outlier caps.
- As-of statistics: a row in week w only sees eligible rows from weeks < w (expanding window), so no row's
  own target, and no validation-week target, enters its features. Week 1 is warm-up (history only).
- Baseline A (segment median): segment median -> route x hour median -> global median.
  Baseline B (segment x day type x time period median, cells with >= 10 rows) -> Baseline A chain.
  These are the definitions of baseline_readiness() in eda/build_eda_tables.py.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parent / "eda" / "data" / "bus_events"
FEATURES_PATH = ROOT / "data" / "features.parquet"
OUTPUT_DIR = ROOT / "outputs"
WORK_DB = Path.home() / ".cache" / "mbta_modeling_work.duckdb"
DUCKDB_MEMORY_LIMIT = "6GB"

WINDOW_START = date(2026, 8, 17)  # Monday of week 1
LAST_WEEK = 7  # weeks 1-6 train/history, week 7 validation; week 8 (test) is not read
HOLIDAYS = [date(2026, 9, 7)]  # Labor Day
MAX_TRAVEL_TIME_SECONDS = 7200
MIN_CELL_ROWS = 10  # Baseline B uses a segment x day type x period cell only if it has this many rows
SEG_KEY = ["route_id", "direction_id", "previous_stop_id", "stop_id"]
CELL_KEY = SEG_KEY + ["day_type", "time_period"]
N_ASOF_CHECK_ROWS = 300
SEED = 42
# Previously reported week-7 baseline MAEs (eda/outputs/expanded/baseline_readiness_validation_week.csv).
EDA_BASELINE_MAE = {"baseline_seg": 15.430257595810197, "baseline_cell": 14.71266781770433}
EDA_ELIGIBLE_ROWS_WEEKS_1_7 = 14_551_853  # eda/outputs/outliers/definition_checks.csv


def data_files() -> list[str]:
    last_date = WINDOW_START + timedelta(days=7 * LAST_WEEK - 1)
    files = sorted(p for p in DATA_DIR.glob("*.parquet") if date.fromisoformat(p.stem) <= last_date)
    assert len(files) == 7 * LAST_WEEK, f"expected {7 * LAST_WEEK} daily files, found {len(files)}"
    return [str(p) for p in files]


def build_eligible(con: duckdb.DuckDBPyConnection) -> None:
    """Create `ev` (all stop events, narrow columns) and `elig` (eligible rows, weeks 1..LAST_WEEK)."""
    files = data_files()
    holidays = ", ".join(f"DATE '{d}'" for d in HOLIDAYS)
    con.execute(
        f"""
        CREATE MACRO period(h) AS CASE
          WHEN h BETWEEN 7 AND 9 THEN '2_am_peak'
          WHEN h BETWEEN 10 AND 15 THEN '3_midday'
          WHEN h BETWEEN 16 AND 18 THEN '4_pm_peak'
          WHEN h BETWEEN 19 AND 21 THEN '5_evening'
          WHEN h BETWEEN 3 AND 6 THEN '1_early'
          ELSE '6_night' END;

        CREATE TABLE raw_days AS
        SELECT service_date, MAX(stop_arrival_seconds) >= MAX(plan_stop_departure_sam) - 3600 AS is_complete_day
        FROM read_parquet({files}) GROUP BY service_date;

        CREATE TABLE ev AS
        SELECT
          e.service_date,
          (e.service_date - DATE '{WINDOW_START}') // 7 + 1 AS week,
          dayofweek(e.service_date) AS dow,  -- 0 = Sunday
          CASE WHEN dayofweek(e.service_date) = 0 THEN 'Sunday'
               WHEN dayofweek(e.service_date) = 6 THEN 'Saturday' ELSE 'Weekday' END AS day_type,
          e.service_date IN ({holidays}) AS is_holiday,
          d.is_complete_day,
          e.route_id, e.direction_id, e.trip_id, e.vehicle_label, e.stop_sequence, e.stop_id, e.previous_stop_id,
          e.stop_sequence = 1 OR COALESCE(e.point_type, '') = 'start' AS is_first_stop,
          e.route_id LIKE 'Shuttle%' AS is_shuttle,
          e.timepoint_id IS NOT NULL AS is_timepoint,
          CAST(FLOOR(e.plan_stop_departure_sam / 3600) AS INTEGER) % 24 AS hour,
          e.plan_stop_departure_sam AS plan_departure_sec,
          e.plan_travel_time_seconds AS plan_tt,
          e.travel_time_seconds AS tt,
          e.stop_arrival_seconds AS arrival_sec,
          LAG(e.stop_departure_seconds) OVER trip_w AS prev_departure_sec,
          LAG(e.stop_id) OVER trip_w AS lag_stop_id,
          -- Slicing flags only (not features): segment leaves the trip's first stop / ends at its last stop.
          COALESCE(LAG(e.stop_sequence = 1 OR COALESCE(e.point_type, '') = 'start') OVER trip_w, FALSE)
            AS is_first_segment,
          COALESCE(e.point_type = 'end', FALSE) AS is_last_segment,
          e.gtfs_arrival_dt IS NOT NULL AS has_gtfs_rt_arrival
        FROM read_parquet({files}) e
        JOIN raw_days d USING (service_date)
        WINDOW trip_w AS (PARTITION BY e.service_date, e.trip_id, e.vehicle_label ORDER BY e.stop_sequence);

        CREATE TABLE elig AS
        SELECT *, period(hour) AS time_period
        FROM ev
        WHERE is_complete_day AND NOT is_shuttle AND NOT is_first_stop
          AND prev_departure_sec IS NOT NULL
          AND tt BETWEEN 0 AND {MAX_TRAVEL_TIME_SECONDS};
        """
    )


def eligibility_funnel(con: duckdb.DuckDBPyConnection) -> None:
    steps = [
        ("all_stop_events", "TRUE"),
        ("complete_service_days", "is_complete_day"),
        ("exclude_shuttle_routes", "NOT is_shuttle"),
        ("not_first_stop_of_trip", "NOT is_first_stop"),
        ("target_not_null", "tt IS NOT NULL"),
        ("previous_stop_departure_observed", "prev_departure_sec IS NOT NULL"),
        ("target_between_0_and_7200", f"tt BETWEEN 0 AND {MAX_TRAVEL_TIME_SECONDS}"),
    ]
    frames, condition = [], "TRUE"
    for step, clause in steps:
        condition = f"{condition} AND ({clause})"
        frames.append(con.execute(
            f"SELECT week, '{step}' AS step, COUNT(*) AS remaining_rows FROM ev WHERE {condition} GROUP BY week"
        ).fetchdf())
    funnel = pd.concat(frames).pivot(index="step", columns="week", values="remaining_rows")
    funnel = funnel.loc[[s for s, _ in steps]]
    funnel.columns = [f"week_{w}" for w in funnel.columns]
    funnel["weeks_1_to_7"] = funnel.sum(axis=1)
    funnel.insert(0, "condition_added", [c for _, c in steps])
    write_csv(funnel.reset_index(), "dataset_funnel.csv")


def build_asof_statistics(con: duckdb.DuckDBPyConnection) -> None:
    """Median lookups per as-of week w (history = eligible rows in weeks < w), for w = 2..LAST_WEEK."""
    seg, cell = ", ".join(SEG_KEY), ", ".join(CELL_KEY)
    for w in range(2, LAST_WEEK + 1):
        create = "CREATE TABLE {0} AS" if w == 2 else "INSERT INTO {0}"
        con.execute(
            f"""
            {create.format('stats_seg')}
            SELECT {w} AS week, {seg}, MEDIAN(tt) AS seg_median, QUANTILE_CONT(tt, 0.9) AS seg_p90, COUNT(*) AS seg_n
            FROM elig WHERE week < {w} GROUP BY {seg};

            {create.format('stats_cell')}
            SELECT {w} AS week, {cell}, MEDIAN(tt) AS cell_median, COUNT(*) AS cell_n
            FROM elig WHERE week < {w} GROUP BY {cell};

            {create.format('stats_route_hour')}
            SELECT {w} AS week, route_id, hour, MEDIAN(tt) AS route_hour_median
            FROM elig WHERE week < {w} GROUP BY route_id, hour;

            {create.format('stats_global')}
            SELECT {w} AS week, MEDIAN(tt) AS global_median FROM elig WHERE week < {w};
            """
        )


def build_feature_table(con: duckdb.DuckDBPyConnection) -> None:
    seg_join = " AND ".join(f"s.{k} = e.{k}" for k in SEG_KEY)
    cell_join = " AND ".join(f"c.{k} = e.{k}" for k in CELL_KEY)
    con.execute(
        f"""
        CREATE TABLE feat AS
        SELECT
          ROW_NUMBER() OVER (ORDER BY e.service_date, e.trip_id, e.vehicle_label, e.stop_sequence) AS row_id,
          e.week, e.service_date, e.route_id, e.direction_id, e.trip_id, e.vehicle_label, e.stop_sequence,
          e.previous_stop_id, e.stop_id,
          e.prev_departure_sec AS t0_sec, e.plan_departure_sec,
          e.tt,
          -- Static and calendar features (known from the schedule / calendar at t0).
          e.is_timepoint, e.plan_tt, e.plan_tt IS NOT NULL AS has_plan,
          (e.plan_departure_sec / 60) % 1440 AS minute_of_day, e.hour, e.dow, e.day_type, e.time_period,
          e.is_holiday,
          -- As-of historical statistics (weeks < e.week only).
          s.seg_median AS seg_median_hist, s.seg_p90 AS seg_p90_hist, COALESCE(s.seg_n, 0) AS seg_n_hist,
          COALESCE(c.cell_n, 0) AS cell_n_hist,
          COALESCE(s.seg_median, rh.route_hour_median, g.global_median) AS baseline_seg,
          COALESCE(CASE WHEN c.cell_n >= {MIN_CELL_ROWS} THEN c.cell_median END,
                   s.seg_median, rh.route_hour_median, g.global_median) AS baseline_cell,
          CASE WHEN c.cell_n >= {MIN_CELL_ROWS} THEN 'cell' WHEN s.seg_median IS NOT NULL THEN 'segment'
               WHEN rh.route_hour_median IS NOT NULL THEN 'route_hour' ELSE 'global' END AS baseline_cell_level,
          -- Slicing flags (not model features).
          e.is_first_segment, e.is_last_segment, e.has_gtfs_rt_arrival
        FROM elig e
        LEFT JOIN stats_seg s ON s.week = e.week AND {seg_join}
        LEFT JOIN stats_cell c ON c.week = e.week AND {cell_join}
        LEFT JOIN stats_route_hour rh ON rh.week = e.week AND rh.route_id = e.route_id AND rh.hour = e.hour
        JOIN stats_global g ON g.week = e.week
        WHERE e.week >= 2
        """
    )


def feature_missingness(con: duckdb.DuckDBPyConnection) -> None:
    columns = [c for c in con.execute("SELECT * FROM feat LIMIT 0").fetchdf().columns if c != "week"]
    nulls = ", ".join(f"AVG(({c} IS NULL)::INT) AS {c}" for c in columns)
    by_week = con.execute(
        f"SELECT CAST(week AS VARCHAR) AS week, COUNT(*) AS rows, {nulls} FROM feat GROUP BY week "
        f"UNION ALL SELECT 'weeks_2_to_7', COUNT(*), {nulls} FROM feat ORDER BY week"
    ).fetchdf()
    write_csv(by_week, "feature_missingness.csv")


def independent_asof_check(con: duckdb.DuckDBPyConnection) -> tuple[int, float]:
    """Recompute segment medians with numpy for random rows, using only rows from earlier weeks."""
    sample = con.execute(
        f"SELECT row_id, week, {', '.join(SEG_KEY)}, seg_median_hist FROM feat "
        f"USING SAMPLE {N_ASOF_CHECK_ROWS} ROWS (reservoir, {SEED})"
    ).fetchdf()
    con.register("sample_keys", sample)
    history = con.execute(
        f"SELECT e.week AS hist_week, e.tt, {', '.join('e.' + k for k in SEG_KEY)} FROM elig e "
        f"JOIN (SELECT DISTINCT {', '.join(SEG_KEY)} FROM sample_keys) USING ({', '.join(SEG_KEY)})"
    ).fetchdf()
    con.unregister("sample_keys")
    groups = history.groupby(SEG_KEY)
    max_diff = 0.0
    for row in sample.itertuples(index=False):
        h = groups.get_group(tuple(getattr(row, k) for k in SEG_KEY))
        past = h.loc[h["hist_week"] < row.week, "tt"].to_numpy()
        expected = np.median(past) if len(past) else np.nan
        if np.isnan(expected) or pd.isna(row.seg_median_hist):
            # Unseen segment: both must be missing.
            if not (np.isnan(expected) and pd.isna(row.seg_median_hist)):
                max_diff = np.inf
            continue
        max_diff = max(max_diff, abs(expected - row.seg_median_hist))
    return len(sample), max_diff


def dataset_checks(con: duckdb.DuckDBPyConnection) -> None:
    one = lambda sql: con.execute(sql).fetchone()[0]  # noqa: E731
    checks = []

    def add(name: str, value, expected, passed: bool) -> None:
        checks.append({"check": name, "value": value, "expected": expected, "passed": bool(passed)})

    n_elig = one("SELECT COUNT(*) FROM elig")
    add("eligible_rows_weeks_1_to_7", n_elig, EDA_ELIGIBLE_ROWS_WEEKS_1_7, n_elig == EDA_ELIGIBLE_ROWS_WEEKS_1_7)
    v = one("SELECT MAX(week) FROM ev")
    add("max_week_read", v, LAST_WEEK, v == LAST_WEEK)
    v = one("SELECT COUNT(*) FROM elig WHERE tt <> arrival_sec - prev_departure_sec")
    add("target_equals_arrival_minus_prev_departure_mismatches", v, 0, v == 0)
    v = one("SELECT COUNT(*) FROM elig WHERE previous_stop_id IS DISTINCT FROM lag_stop_id")
    add("previous_stop_id_equals_lagged_stop_id_mismatches", v, 0, v == 0)
    v = one("SELECT COUNT(*) FROM (SELECT 1 FROM ev GROUP BY service_date, trip_id, stop_sequence, vehicle_label "
            "HAVING COUNT(*) > 1)")
    add("duplicate_keys_all_stop_events", v, "info", True)
    v = one("SELECT COUNT(*) FROM (SELECT 1 FROM elig GROUP BY service_date, trip_id, stop_sequence, vehicle_label "
            "HAVING COUNT(*) > 1)")
    add("duplicate_keys_eligible_rows", v, 0, v == 0)
    v = one("SELECT COUNT(*) FROM ev WHERE vehicle_label = '____'")
    add("placeholder_vehicle_label_rows_all_events", v, "info", True)
    v = one("SELECT COUNT(*) FROM elig WHERE vehicle_label = '____'")
    add("placeholder_vehicle_label_rows_eligible", v, 0, v == 0)
    v = one("SELECT COUNT(*) - COUNT(DISTINCT row_id) FROM feat")
    add("row_id_not_unique", v, 0, v == 0)
    v = one("SELECT COUNT(*) FROM feat WHERE baseline_seg IS NULL OR baseline_cell IS NULL")
    add("baseline_null_rows", v, 0, v == 0)
    n, max_diff = independent_asof_check(con)
    add(f"asof_segment_median_recomputed_numpy_max_abs_diff_{n}_rows", max_diff, 0, max_diff < 1e-9)
    for col, expected in EDA_BASELINE_MAE.items():
        v = one(f"SELECT AVG(ABS(tt - {col})) FROM feat WHERE week = 7")
        add(f"week7_mae_{col}_matches_eda", round(v, 6), round(expected, 6), abs(v - expected) < 1e-6)
    result = pd.DataFrame(checks)
    write_csv(result, "dataset_checks.csv")
    failed = result.loc[~result["passed"], "check"].tolist()
    assert not failed, f"dataset checks failed: {failed}"


def write_csv(df: pd.DataFrame, name: str) -> None:
    path = OUTPUT_DIR / name
    df.to_csv(path, index=False)
    print(f"wrote {path} ({len(df)} rows)")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    WORK_DB.parent.mkdir(parents=True, exist_ok=True)
    WORK_DB.unlink(missing_ok=True)
    con = duckdb.connect(str(WORK_DB))
    con.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}'; SET preserve_insertion_order = false;")
    build_eligible(con)
    eligibility_funnel(con)
    build_asof_statistics(con)
    build_feature_table(con)
    feature_missingness(con)
    dataset_checks(con)
    con.execute(f"COPY (SELECT * FROM feat ORDER BY row_id) TO '{FEATURES_PATH}' (FORMAT parquet, COMPRESSION zstd)")
    print(f"wrote {FEATURES_PATH} ({con.execute('SELECT COUNT(*) FROM feat').fetchone()[0]} rows)")
    con.close()
    WORK_DB.unlink()


if __name__ == "__main__":
    main()
