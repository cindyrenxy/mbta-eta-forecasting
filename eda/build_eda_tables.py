"""Build the aggregate tables used by eda/mbta_eda.ipynb from the 8-week bus-event window.

Input: eda/data/bus_events/YYYY-MM-DD.parquet (from download_or_load_sample.py --window).
Output: CSV tables in eda/outputs/expanded/. The notebook only reads these tables.

Definitions (verified in eda/AUDIT_FINDINGS.md):
- Target: travel_time_seconds = arrival at stop k - the last observed departure before it (excludes dwell).
  It is a single-segment travel time only when the departure at stop k-1 is observed, so eligible rows
  require an observed departure at the previous stop (otherwise the value spans several segments).
- Segment: (route_id, direction_id, previous_stop_id, stop_id).
- Local hour: floor(plan_stop_departure_sam / 3600) % 24; the service day runs ~03:00-27:00.
- Prediction time (for leakage checks): the moment the bus departs stop k-1.
Descriptive statistics use all 8 weeks. Predictive checks fit on train weeks and score on the
validation week only; the test week is never used for evaluation here.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_GLOB = ROOT / "data" / "bus_events" / "*.parquet"
OUTPUT_DIR = ROOT / "outputs" / "expanded"
DUCKDB_MEMORY_LIMIT = "2GB"
# Temporary on-disk DuckDB database (compressed storage keeps ~20M rows within a small memory budget).
WORK_DB = Path.home() / ".cache" / "mbta_eda_work.duckdb"

WINDOW_START = date(2026, 8, 17)  # Monday of week 1
TRAIN_WEEKS = (1, 6)
VALIDATION_WEEK = 7
TEST_WEEK = 8  # reserved; not evaluated in EDA
SCHEDULE_CHANGE_DATE = date(2026, 9, 6)  # MBTA Fall 2026 bus service change
HOLIDAYS = {date(2026, 9, 7): "Labor Day"}
MAX_TRAVEL_TIME_SECONDS = 7200
PREVIOUS_BUS_MAX_GAP_SECONDS = 1800
HEAP_VALUES = (5, 6, 11, 16, 17, 22)


def q(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.execute(sql).fetchdf()


def write_csv(df: pd.DataFrame, name: str) -> None:
    path = OUTPUT_DIR / name
    df.to_csv(path, index=False)
    print(f"wrote {path} ({len(df)} rows)")


def build_base_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Create tables `ev` (all stop events, narrow columns) and `elig` (eligible single-segment target rows)."""
    holidays = ", ".join(f"DATE '{d}'" for d in HOLIDAYS) or "NULL"
    con.execute(
        f"""
        CREATE TABLE raw_days AS
        SELECT
          service_date,
          MAX(stop_arrival_seconds) >= MAX(plan_stop_departure_sam) - 3600 AS is_complete_day
        FROM read_parquet('{DATA_GLOB}')
        GROUP BY service_date;

        CREATE TABLE ev AS
        SELECT
          e.service_date,
          (e.service_date - DATE '{WINDOW_START}') // 7 + 1 AS week,
          dayofweek(e.service_date) AS dow,  -- 0 = Sunday
          dayname(e.service_date) AS day_of_week,
          CASE WHEN dayofweek(e.service_date) = 0 THEN 'Sunday'
               WHEN dayofweek(e.service_date) = 6 THEN 'Saturday'
               ELSE 'Weekday' END AS day_type,
          e.service_date IN ({holidays}) AS is_holiday,
          CASE WHEN e.service_date < DATE '{SCHEDULE_CHANGE_DATE}' THEN 'summer' ELSE 'fall' END AS schedule_period,
          d.is_complete_day,
          e.route_id, e.direction_id, e.trip_id, e.vehicle_label, e.stop_sequence,
          e.stop_id, e.previous_stop_id,
          e.stop_sequence = 1 OR COALESCE(e.point_type, '') = 'start' AS is_first_stop,
          e.timepoint_id IS NOT NULL AS is_timepoint,
          e.schedule_joined, e.route_pattern_typicality,
          e.route_id LIKE 'Shuttle%' AS is_shuttle,
          CAST(FLOOR(e.plan_stop_departure_sam / 3600) AS INTEGER) % 24 AS hour,
          e.plan_stop_departure_sam AS plan_departure_sec,
          e.plan_travel_time_seconds AS plan_tt,
          e.travel_time_seconds AS tt,
          e.stop_arrival_seconds AS arrival_sec,
          e.stop_departure_seconds AS departure_sec,
          -- Departure at the previous stop of the same trip and vehicle (NULL if not observed).
          LAG(e.stop_departure_seconds) OVER trip_w AS prev_departure_sec,
          LAG(e.stop_departure_seconds) OVER trip_w IS NOT NULL AS has_prev_departure,
          e.gtfs_arrival_dt IS NOT NULL AS has_gtfs_rt_arrival,
          e.tm_actual_arrival_dt IS NOT NULL AS has_transitmaster_arrival,
          e.latitude, e.longitude
        FROM read_parquet('{DATA_GLOB}') e
        JOIN raw_days d USING (service_date)
        WINDOW trip_w AS (PARTITION BY e.service_date, e.trip_id, e.vehicle_label ORDER BY e.stop_sequence);
        """
    )
    # Time-of-day periods reduce sparsity for segment x time lookups.
    con.execute(
        """
        CREATE MACRO period(h) AS CASE
          WHEN h BETWEEN 7 AND 9 THEN '2_am_peak'
          WHEN h BETWEEN 10 AND 15 THEN '3_midday'
          WHEN h BETWEEN 16 AND 18 THEN '4_pm_peak'
          WHEN h BETWEEN 19 AND 21 THEN '5_evening'
          WHEN h BETWEEN 3 AND 6 THEN '1_early'
          ELSE '6_night' END;
        """
    )
    # Approximate stop locations and straight-line segment length (a proxy for physical length).
    con.execute(
        f"""
        CREATE TABLE stops AS
        SELECT stop_id, MEDIAN(latitude) AS lat, MEDIAN(longitude) AS lon
        FROM ev WHERE latitude IS NOT NULL GROUP BY stop_id;

        CREATE TABLE elig AS
        SELECT
          ev.*,
          period(hour) AS time_period,
          2 * 6371000 * ASIN(SQRT(
            POWER(SIN(RADIANS(s.lat - p.lat) / 2), 2)
            + COS(RADIANS(p.lat)) * COS(RADIANS(s.lat)) * POWER(SIN(RADIANS(s.lon - p.lon) / 2), 2)
          )) AS segment_distance_m
        FROM ev
        LEFT JOIN stops s ON ev.stop_id = s.stop_id
        LEFT JOIN stops p ON ev.previous_stop_id = p.stop_id
        WHERE is_complete_day AND NOT is_first_stop AND NOT is_shuttle
          AND has_prev_departure
          AND tt BETWEEN 0 AND {MAX_TRAVEL_TIME_SECONDS};

        CREATE TABLE seg_median AS
        SELECT route_id, direction_id, previous_stop_id, stop_id,
               MEDIAN(tt) AS seg_median_all_weeks, COUNT(*) AS seg_rows
        FROM elig GROUP BY ALL;
        """
    )


def coverage_and_quality(con: duckdb.DuckDBPyConnection) -> None:
    overview = q(
        con,
        f"""
        SELECT
          MIN(service_date) AS first_date, MAX(service_date) AS last_date,
          COUNT(DISTINCT service_date) AS service_days,
          COUNT(*) AS stop_events,
          COUNT(DISTINCT route_id) AS routes,
          COUNT(DISTINCT (service_date, trip_id)) AS trip_days,
          COUNT(DISTINCT stop_id) AS stops,
          COUNT(DISTINCT (route_id, direction_id, previous_stop_id, stop_id)) FILTER (WHERE NOT is_first_stop) AS segments,
          (SELECT COUNT(*) FROM elig) AS eligible_target_rows,
          (SELECT COUNT(*) FROM seg_median) AS segments_with_target,
          SUM((NOT is_complete_day)::INT) AS rows_on_incomplete_days
        FROM ev
        """,
    )
    write_csv(overview, "overview.csv")

    daily = q(
        con,
        """
        SELECT
          service_date, ANY_VALUE(week) AS week, ANY_VALUE(day_of_week) AS day_of_week,
          ANY_VALUE(day_type) AS day_type, ANY_VALUE(is_holiday) AS is_holiday,
          ANY_VALUE(schedule_period) AS schedule_period, ANY_VALUE(is_complete_day) AS is_complete_day,
          COUNT(*) AS stop_events, COUNT(DISTINCT trip_id) AS trips,
          AVG((tt IS NULL)::INT) FILTER (WHERE NOT is_first_stop AND NOT is_shuttle) AS target_missing_rate,
          MEDIAN(tt) AS median_tt, AVG(tt) AS mean_tt
        FROM ev
        GROUP BY service_date ORDER BY service_date
        """,
    )
    write_csv(daily, "daily_summary.csv")

    steps = [
        ("all_stop_events", "TRUE"),
        ("complete_service_days", "is_complete_day"),
        ("exclude_shuttle_routes", "NOT is_shuttle"),
        ("not_first_stop_of_trip", "NOT is_first_stop"),
        ("target_not_null", "tt IS NOT NULL"),
        ("previous_stop_departure_observed", "has_prev_departure"),
        ("target_between_0_and_7200", f"tt BETWEEN 0 AND {MAX_TRAVEL_TIME_SECONDS}"),
    ]
    rows, condition = [], "TRUE"
    for step, clause in steps:
        condition = f"{condition} AND ({clause})"
        n = con.execute(f"SELECT COUNT(*) FROM ev WHERE {condition}").fetchone()[0]
        rows.append({"step": step, "condition_added": clause, "remaining_rows": n})
    funnel = pd.DataFrame(rows)
    funnel["removed_by_step"] = funnel["remaining_rows"].shift(1) - funnel["remaining_rows"]
    funnel["remaining_share"] = funnel["remaining_rows"] / funnel["remaining_rows"].iloc[0]
    write_csv(funnel, "filter_funnel.csv")

    checks = q(
        con,
        """
        SELECT
          COUNT(*) AS rows,
          (SELECT SUM(n - 1) FROM (SELECT COUNT(*) AS n FROM ev GROUP BY service_date, trip_id, stop_sequence, vehicle_label))
            AS extra_rows_same_trip_stop_vehicle,
          (SELECT SUM(n - 1) FROM (SELECT COUNT(*) AS n FROM ev GROUP BY service_date, trip_id, stop_sequence))
            AS extra_rows_same_trip_stop,
          SUM((tt < 0)::INT) AS negative_target,
          SUM((tt = 0)::INT) AS zero_target,
          SUM((tt > 1800)::INT) AS target_over_30min,
          SUM((tt > 7200)::INT) AS target_over_2h,
          SUM((arrival_sec < 0)::INT) AS arrival_before_service_date_midnight,
          SUM((departure_sec < arrival_sec)::INT) AS departure_before_arrival,
          SUM((plan_tt IS NULL AND NOT is_first_stop)::INT) AS missing_plan_tt_non_first,
          SUM((tt IS NOT NULL AND NOT has_prev_departure AND NOT is_first_stop)::INT) AS target_spans_multiple_segments,
          SUM(is_shuttle::INT) AS shuttle_route_rows,
          SUM((route_pattern_typicality = 4)::INT) AS typicality_4_rows
        FROM ev
        """,
    )
    write_csv(checks, "quality_checks.csv")


def target_distribution(con: duckdb.DuckDBPyConnection) -> None:
    summary = q(
        con,
        """
        SELECT
          'all_eligible' AS subset, COUNT(*) AS rows, AVG(tt) AS mean, STDDEV(tt) AS std,
          QUANTILE_CONT(tt, 0.5) AS p50, QUANTILE_CONT(tt, 0.9) AS p90, QUANTILE_CONT(tt, 0.95) AS p95,
          QUANTILE_CONT(tt, 0.99) AS p99, QUANTILE_CONT(tt, 0.999) AS p999, MAX(tt) AS max,
          AVG((tt = 0)::INT) AS zero_share, AVG((tt > 600)::INT) AS over_10min_share,
          SKEWNESS(tt) AS skewness
        FROM elig
        UNION ALL
        SELECT
          CASE WHEN is_timepoint THEN 'timepoint_stops' ELSE 'non_timepoint_stops' END, COUNT(*), AVG(tt), STDDEV(tt),
          QUANTILE_CONT(tt, 0.5), QUANTILE_CONT(tt, 0.9), QUANTILE_CONT(tt, 0.95),
          QUANTILE_CONT(tt, 0.99), QUANTILE_CONT(tt, 0.999), MAX(tt),
          AVG((tt = 0)::INT), AVG((tt > 600)::INT), SKEWNESS(tt)
        FROM elig GROUP BY is_timepoint
        """,
    )
    write_csv(summary, "target_summary.csv")

    # Frequency of each integer value: shows measurement heaping and supports exceedance (tail) curves.
    counts = q(con, "SELECT tt AS travel_time_seconds, COUNT(*) AS rows FROM elig GROUP BY 1 ORDER BY 1")
    write_csv(counts, "target_value_counts.csv")

    # Heaping by timestamp source. HEAP_VALUES are the peaks seen in the 7-day sample (~5.5 s steps).
    heap = ", ".join(str(v) for v in HEAP_VALUES)
    sources = q(
        con,
        f"""
        SELECT has_gtfs_rt_arrival, has_transitmaster_arrival, COUNT(*) AS rows,
               COUNT(*) / SUM(COUNT(*)) OVER () AS share_of_rows,
               AVG((tt IN ({heap}))::INT) AS share_on_heap_values,
               AVG((tt = 0)::INT) AS zero_share, MEDIAN(tt) AS median_tt
        FROM elig GROUP BY ALL ORDER BY ALL
        """,
    )
    write_csv(sources, "timestamp_source_profile.csv")

    # Long travel times: are they concentrated in particular segments/hours (operational) or scattered?
    tails = q(
        con,
        """
        SELECT
          CASE WHEN e.tt > 1800 THEN '>30min' WHEN e.tt > 600 THEN '10-30min' ELSE '<=10min' END AS tt_band,
          COUNT(*) AS rows,
          MEDIAN(e.tt / NULLIF(s.seg_median_all_weeks, 0)) AS median_ratio_to_segment_median,
          AVG(e.is_timepoint::INT) AS timepoint_share,
          AVG((e.hour BETWEEN 7 AND 9 OR e.hour BETWEEN 16 AND 18)::INT) AS peak_hour_share,
          AVG(e.segment_distance_m) AS mean_segment_distance_m
        FROM elig e JOIN seg_median s USING (route_id, direction_id, previous_stop_id, stop_id)
        GROUP BY 1 ORDER BY 1
        """,
    )
    write_csv(tails, "target_tail_profile.csv")


def temporal_patterns(con: duckdb.DuckDBPyConnection) -> None:
    """Travel Time Index (TTI) = sum(actual) / sum(segment median): controls for segment mix."""
    tti_join = "elig e JOIN seg_median s USING (route_id, direction_id, previous_stop_id, stop_id)"
    hourly = q(
        con,
        f"""
        SELECT day_type, hour, COUNT(*) AS rows,
               SUM(tt) / SUM(seg_median_all_weeks) AS travel_time_index,
               MEDIAN(tt) AS median_tt, AVG(tt) AS mean_tt,
               AVG(tt - seg_median_all_weeks) AS mean_excess_seconds,
               QUANTILE_CONT(tt - seg_median_all_weeks, 0.9) AS p90_excess_seconds
        FROM {tti_join}
        WHERE NOT is_holiday
        GROUP BY ALL ORDER BY day_type, hour
        """,
    )
    write_csv(hourly, "hourly_profile.csv")

    daily = q(
        con,
        f"""
        SELECT service_date, ANY_VALUE(day_type) AS day_type, ANY_VALUE(week) AS week,
               ANY_VALUE(is_holiday) AS is_holiday, ANY_VALUE(schedule_period) AS schedule_period,
               COUNT(*) AS rows, SUM(tt) / SUM(seg_median_all_weeks) AS travel_time_index,
               SUM(tt) FILTER (WHERE period(hour) IN ('2_am_peak', '4_pm_peak'))
                 / SUM(seg_median_all_weeks) FILTER (WHERE period(hour) IN ('2_am_peak', '4_pm_peak')) AS peak_travel_time_index
        FROM {tti_join}
        GROUP BY service_date ORDER BY service_date
        """,
    )
    write_csv(daily, "daily_tti.csv")

    period_summary = q(
        con,
        f"""
        SELECT day_type, time_period, COUNT(*) AS rows,
               SUM(tt) / SUM(seg_median_all_weeks) AS travel_time_index,
               AVG(tt - seg_median_all_weeks) AS mean_excess_seconds,
               QUANTILE_CONT(tt - seg_median_all_weeks, 0.95) AS p95_excess_seconds
        FROM {tti_join}
        WHERE NOT is_holiday
        GROUP BY ALL ORDER BY ALL
        """,
    )
    write_csv(period_summary, "period_summary.csv")

    # Schedule-change / seasonal shift: segments observed in both periods.
    shift = q(
        con,
        """
        WITH by_period AS (
          SELECT route_id, direction_id, previous_stop_id, stop_id, schedule_period,
                 MEDIAN(tt) AS med, COUNT(*) AS n
          FROM elig WHERE day_type = 'Weekday' AND NOT is_holiday
          GROUP BY ALL HAVING COUNT(*) >= 30
        ),
        paired AS (
          SELECT s.med AS summer_med, f.med AS fall_med
          FROM by_period s JOIN by_period f USING (route_id, direction_id, previous_stop_id, stop_id)
          WHERE s.schedule_period = 'summer' AND f.schedule_period = 'fall'
        ),
        seg_sets AS (
          SELECT
            COUNT(DISTINCT (route_id, direction_id, previous_stop_id, stop_id)) FILTER (WHERE schedule_period = 'summer') AS summer_segments,
            COUNT(DISTINCT (route_id, direction_id, previous_stop_id, stop_id)) FILTER (WHERE schedule_period = 'fall') AS fall_segments
          FROM elig
        )
        SELECT
          (SELECT summer_segments FROM seg_sets) AS summer_segments,
          (SELECT fall_segments FROM seg_sets) AS fall_segments,
          COUNT(*) AS paired_segments_min30_weekday_rows,
          MEDIAN(fall_med - summer_med) AS median_change_seconds,
          AVG(fall_med - summer_med) AS mean_change_seconds,
          MEDIAN(ABS(fall_med - summer_med)) AS median_abs_change_seconds,
          CORR(fall_med, summer_med) AS corr_segment_medians
        FROM paired
        """,
    )
    write_csv(shift, "schedule_period_shift.csv")


def segment_variability(con: duckdb.DuckDBPyConnection) -> None:
    seg = q(
        con,
        """
        SELECT
          route_id, direction_id, previous_stop_id, stop_id,
          COUNT(*) AS rows,
          MEDIAN(tt) AS median_tt,
          QUANTILE_CONT(tt, 0.25) AS p25_tt, QUANTILE_CONT(tt, 0.75) AS p75_tt,
          QUANTILE_CONT(tt, 0.9) AS p90_tt, QUANTILE_CONT(tt, 0.95) AS p95_tt,
          ANY_VALUE(segment_distance_m) AS distance_m,
          AVG(is_timepoint::INT) AS timepoint_share
        FROM elig
        GROUP BY ALL
        """,
    )
    seg["iqr_tt"] = seg["p75_tt"] - seg["p25_tt"]
    seg["p90_minus_median"] = seg["p90_tt"] - seg["median_tt"]
    seg["rows_bucket"] = pd.cut(seg["rows"], [0, 30, 100, 300, 1000, 10**9],
                                labels=["<30", "30-99", "100-299", "300-999", "1000+"], right=False)
    write_csv(seg, "segment_stats.csv")

    route = q(
        con,
        """
        SELECT route_id, COUNT(*) AS rows,
               COUNT(DISTINCT (direction_id, previous_stop_id, stop_id)) AS segments,
               MEDIAN(tt) AS median_tt, AVG(tt) AS mean_tt,
               QUANTILE_CONT(tt, 0.9) AS p90_tt
        FROM elig GROUP BY route_id ORDER BY rows DESC
        """,
    )
    write_csv(route, "route_summary.csv")

    # Stability: correlation of segment medians across weeks (weekday rows, segments with >= 20 rows per week).
    stability = q(
        con,
        """
        WITH wk AS (
          SELECT route_id, direction_id, previous_stop_id, stop_id, week, MEDIAN(tt) AS med
          FROM elig WHERE day_type = 'Weekday' AND NOT is_holiday
          GROUP BY ALL HAVING COUNT(*) >= 20
        )
        SELECT a.week AS week_a, b.week AS week_b, COUNT(*) AS paired_segments,
               CORR(a.med, b.med) AS corr_segment_medians,
               MEDIAN(ABS(a.med - b.med)) AS median_abs_diff_seconds
        FROM wk a JOIN wk b USING (route_id, direction_id, previous_stop_id, stop_id)
        WHERE a.week < b.week
        GROUP BY ALL ORDER BY ALL
        """,
    )
    write_csv(stability, "weekly_segment_stability.csv")

    # How much target variance do candidate grouping keys explain? (in-sample, train weeks only)
    lo, hi = TRAIN_WEEKS
    rows = []
    groupings = {
        "route": "route_id",
        "route_x_hour": "route_id, hour",
        "segment": "route_id, direction_id, previous_stop_id, stop_id",
        "segment_x_time_period": "route_id, direction_id, previous_stop_id, stop_id, time_period",
        "segment_x_day_type_x_time_period": "route_id, direction_id, previous_stop_id, stop_id, day_type, time_period",
    }
    total_var = con.execute(f"SELECT VAR_POP(tt) FROM elig WHERE week BETWEEN {lo} AND {hi}").fetchone()[0]
    for name, keys in groupings.items():
        within, groups = con.execute(
            f"""
            WITH g AS (
              SELECT {keys}, COUNT(*) AS n, VAR_POP(tt) AS v
              FROM elig WHERE week BETWEEN {lo} AND {hi} GROUP BY ALL
            )
            SELECT SUM(n * v) / SUM(n), COUNT(*) FROM g
            """
        ).fetchone()
        rows.append({"grouping": name, "groups": groups, "share_of_variance_explained": 1 - within / total_var})
    write_csv(pd.DataFrame(rows), "variance_explained_by_grouping.csv")


def persistence(con: duckdb.DuckDBPyConnection) -> None:
    """Is a segment's excess travel time associated with information known at prediction time?

    Excess = tt - segment median. Prediction time = departure from the previous stop, so:
    - previous segment of the same trip: completed before prediction time;
    - previous bus on the same segment: only if it arrived before this bus departed the previous stop;
    - departure delay at the previous stop: known at prediction time.
    """
    con.execute(
        f"""
        CREATE TABLE pers AS
        WITH x AS (
          SELECT
            e.service_date, e.stop_sequence, e.tt, e.arrival_sec, e.plan_departure_sec, e.plan_tt,
            s.seg_median_all_weeks AS seg_med,
            LAG(e.arrival_sec) OVER seg_w AS prev_bus_arrival_sec,
            LAG(e.tt - s.seg_median_all_weeks) OVER seg_w AS prev_bus_excess_raw,
            LAG(e.stop_sequence) OVER trip_w AS prev_segment_seq,
            LAG(e.tt - s.seg_median_all_weeks) OVER trip_w AS prev_segment_excess_raw
          FROM elig e JOIN seg_median s USING (route_id, direction_id, previous_stop_id, stop_id)
          WINDOW
            seg_w AS (PARTITION BY service_date, route_id, direction_id, previous_stop_id, stop_id ORDER BY arrival_sec),
            trip_w AS (PARTITION BY service_date, trip_id, vehicle_label ORDER BY stop_sequence)
        )
        SELECT
          tt - seg_med AS excess,
          CASE WHEN prev_segment_seq = stop_sequence - 1 THEN prev_segment_excess_raw END AS prev_segment_excess,
          CASE WHEN prev_bus_arrival_sec <= arrival_sec - tt
                AND arrival_sec - tt - prev_bus_arrival_sec <= {PREVIOUS_BUS_MAX_GAP_SECONDS}
               THEN prev_bus_excess_raw END AS prev_bus_excess,
          (arrival_sec - tt) - (plan_departure_sec - plan_tt) AS departure_delay_prev_stop
        FROM x
        """
    )
    # Spearman rank correlation: robust to the heavy right tail of the target.
    rows = []
    for name, column in [
        ("prev_segment_same_trip_excess", "prev_segment_excess"),
        ("prev_bus_same_segment_excess", "prev_bus_excess"),
        ("departure_delay_prev_stop", "departure_delay_prev_stop"),
    ]:
        available, total, spearman = con.execute(
            f"""
            WITH r AS (
              SELECT PERCENT_RANK() OVER (ORDER BY excess) AS rank_y,
                     PERCENT_RANK() OVER (ORDER BY {column}) AS rank_x
              FROM pers WHERE {column} IS NOT NULL
            )
            SELECT COUNT(*), (SELECT COUNT(*) FROM pers), CORR(rank_y, rank_x) FROM r
            """
        ).fetchone()
        rows.append({"predictor": name, "rows_available": available,
                     "availability": available / total, "spearman_corr": spearman})
    summary = pd.DataFrame(rows)
    write_csv(summary, "persistence_summary.csv")

    binned = q(
        con,
        """
        SELECT 'prev_segment_same_trip_excess' AS predictor, bin, AVG(p) AS predictor_mean,
               AVG(excess) AS mean_excess, MEDIAN(excess) AS median_excess, COUNT(*) AS rows
        FROM (SELECT excess, prev_segment_excess AS p, NTILE(10) OVER (ORDER BY prev_segment_excess) AS bin
              FROM pers WHERE prev_segment_excess IS NOT NULL)
        GROUP BY bin
        UNION ALL
        SELECT 'prev_bus_same_segment_excess', bin, AVG(p), AVG(excess), MEDIAN(excess), COUNT(*)
        FROM (SELECT excess, prev_bus_excess AS p, NTILE(10) OVER (ORDER BY prev_bus_excess) AS bin
              FROM pers WHERE prev_bus_excess IS NOT NULL)
        GROUP BY bin
        UNION ALL
        SELECT 'departure_delay_prev_stop', bin, AVG(p), AVG(excess), MEDIAN(excess), COUNT(*)
        FROM (SELECT excess, departure_delay_prev_stop AS p, NTILE(10) OVER (ORDER BY departure_delay_prev_stop) AS bin
              FROM pers WHERE departure_delay_prev_stop IS NOT NULL)
        GROUP BY bin
        ORDER BY predictor, bin
        """,
    )
    write_csv(binned, "persistence_binned.csv")


def missingness(con: duckdb.DuckDBPyConnection) -> None:
    """Target missingness among in-scope rows (complete days, non-first stops, non-shuttle)."""
    scope = "is_complete_day AND NOT is_first_stop AND NOT is_shuttle"
    by_route = q(
        con,
        f"""
        SELECT route_id, COUNT(*) AS rows, AVG((tt IS NULL)::INT) AS target_missing_rate,
               AVG((tt IS NULL OR NOT has_prev_departure)::INT) AS not_eligible_rate
        FROM ev WHERE {scope} GROUP BY route_id ORDER BY target_missing_rate DESC
        """,
    )
    write_csv(by_route, "missing_by_route.csv")

    # Representativeness: share of each level among all in-scope rows vs eligible rows
    # (target present and previous-stop departure observed).
    variables = {
        "day_type": "day_type",
        "time_period": "period(hour)",
        "is_timepoint": "is_timepoint::VARCHAR",
        "stop_sequence_bucket": "CAST(LEAST(stop_sequence // 10 * 10, 60) AS VARCHAR)",
        "schedule_joined": "schedule_joined",
        "route_pattern_typicality": "CAST(route_pattern_typicality AS VARCHAR)",
        "week": "CAST(week AS VARCHAR)",
    }
    frames = []
    for name, expr in variables.items():
        frames.append(
            q(
                con,
                f"""
                SELECT '{name}' AS variable, {expr} AS level, COUNT(*) AS rows_in_scope,
                       AVG((tt IS NULL)::INT) AS target_missing_rate,
                       COUNT(*) / SUM(COUNT(*)) OVER () AS share_in_scope,
                       AVG((tt IS NULL OR NOT has_prev_departure)::INT) AS not_eligible_rate,
                       COUNT(*) FILTER (WHERE tt IS NOT NULL AND has_prev_departure)
                         / SUM(COUNT(*) FILTER (WHERE tt IS NOT NULL AND has_prev_departure)) OVER () AS share_eligible
                FROM ev WHERE {scope} GROUP BY 2 ORDER BY 2
                """,
            )
        )
    write_csv(pd.concat(frames, ignore_index=True), "missing_representativeness.csv")


def baseline_readiness(con: duckdb.DuckDBPyConnection) -> None:
    """Median lookups fit on train weeks, scored on the validation week (identical rows).

    Not a model benchmark: checks that the candidate grouping keys generalize over time and
    whether dropping pre-schedule-change weeks helps. The test week is not used.
    """
    lo, hi = TRAIN_WEEKS
    rows = []
    for train_name, train_filter in [
        ("train_weeks_1_6", f"week BETWEEN {lo} AND {hi}"),
        ("train_fall_weeks_only", f"week BETWEEN {lo} AND {hi} AND schedule_period = 'fall'"),
    ]:
        result = q(
            con,
            f"""
            WITH train AS (SELECT * FROM elig WHERE {train_filter}),
            val AS (SELECT * FROM elig WHERE week = {VALIDATION_WEEK}),
            g AS (SELECT MEDIAN(tt) AS pred FROM train),
            by_plan AS (SELECT plan_tt, MEDIAN(tt) AS pred FROM train GROUP BY 1),
            by_route_hour AS (SELECT route_id, hour, MEDIAN(tt) AS pred FROM train GROUP BY ALL),
            by_seg AS (SELECT route_id, direction_id, previous_stop_id, stop_id, MEDIAN(tt) AS pred FROM train GROUP BY ALL),
            by_seg_tp AS (
              SELECT route_id, direction_id, previous_stop_id, stop_id, day_type, time_period, MEDIAN(tt) AS pred
              FROM train GROUP BY ALL HAVING COUNT(*) >= 10
            ),
            scored AS (
              SELECT
                v.tt AS y,
                g.pred AS p_global,
                COALESCE(bp.pred, g.pred) AS p_schedule_calibrated,
                COALESCE(rh.pred, g.pred) AS p_route_hour,
                COALESCE(s.pred, rh.pred, g.pred) AS p_segment,
                COALESCE(stp.pred, s.pred, rh.pred, g.pred) AS p_segment_daytype_period,
                s.pred IS NULL AS seg_missing,
                stp.pred IS NULL AS seg_tp_missing
              FROM val v CROSS JOIN g
              LEFT JOIN by_plan bp USING (plan_tt)
              LEFT JOIN by_route_hour rh USING (route_id, hour)
              LEFT JOIN by_seg s USING (route_id, direction_id, previous_stop_id, stop_id)
              LEFT JOIN by_seg_tp stp USING (route_id, direction_id, previous_stop_id, stop_id, day_type, time_period)
            )
            SELECT
              COUNT(*) AS validation_rows,
              AVG(ABS(y - p_global)) AS mae_global_median,
              AVG(ABS(y - p_schedule_calibrated)) AS mae_schedule_calibrated,
              AVG(ABS(y - p_route_hour)) AS mae_route_hour_median,
              AVG(ABS(y - p_segment)) AS mae_segment_median,
              AVG(ABS(y - p_segment_daytype_period)) AS mae_segment_daytype_period_median,
              AVG(seg_missing::INT) AS segment_unseen_rate,
              AVG(seg_tp_missing::INT) AS segment_daytype_period_fallback_rate
            FROM scored
            """,
        )
        result.insert(0, "training_data", train_name)
        rows.append(result)
    write_csv(pd.concat(rows, ignore_index=True), "baseline_readiness_validation_week.csv")


def baseline_rolling_origin(con: duckdb.DuckDBPyConnection) -> None:
    """Expanding-window check: fit lookups on weeks < k, score week k, for k = 4 .. VALIDATION_WEEK.

    Shows whether baseline error is stable across weeks (e.g. whether the validation week is unusual).
    """
    rows = []
    for k in range(4, VALIDATION_WEEK + 1):
        result = q(
            con,
            f"""
            WITH train AS (SELECT * FROM elig WHERE week < {k}),
            g AS (SELECT MEDIAN(tt) AS pred FROM train),
            by_seg AS (SELECT route_id, direction_id, previous_stop_id, stop_id, MEDIAN(tt) AS pred FROM train GROUP BY ALL),
            by_seg_recent AS (
              SELECT route_id, direction_id, previous_stop_id, stop_id, MEDIAN(tt) AS pred
              FROM train WHERE week >= {k} - 3 GROUP BY ALL
            ),
            by_seg_tp AS (
              SELECT route_id, direction_id, previous_stop_id, stop_id, day_type, time_period, MEDIAN(tt) AS pred
              FROM train GROUP BY ALL HAVING COUNT(*) >= 10
            )
            SELECT
              {k} AS eval_week,
              COUNT(*) AS eval_rows,
              AVG(ABS(e.tt - g.pred)) AS mae_global_median,
              AVG(ABS(e.tt - COALESCE(s.pred, g.pred))) AS mae_segment_median,
              AVG(ABS(e.tt - COALESCE(sr.pred, s.pred, g.pred))) AS mae_segment_median_last3weeks,
              AVG(ABS(e.tt - COALESCE(stp.pred, s.pred, g.pred))) AS mae_segment_daytype_period_median
            FROM elig e CROSS JOIN g
            LEFT JOIN by_seg s USING (route_id, direction_id, previous_stop_id, stop_id)
            LEFT JOIN by_seg_recent sr USING (route_id, direction_id, previous_stop_id, stop_id)
            LEFT JOIN by_seg_tp stp USING (route_id, direction_id, previous_stop_id, stop_id, day_type, time_period)
            WHERE e.week = {k}
            """,
        )
        rows.append(result)
    write_csv(pd.concat(rows, ignore_index=True), "baseline_rolling_origin.csv")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DB.parent.mkdir(parents=True, exist_ok=True)
    WORK_DB.unlink(missing_ok=True)
    con = duckdb.connect(str(WORK_DB))
    con.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}'; SET preserve_insertion_order = false;")
    build_base_tables(con)
    coverage_and_quality(con)
    target_distribution(con)
    temporal_patterns(con)
    segment_variability(con)
    persistence(con)
    missingness(con)
    baseline_readiness(con)
    baseline_rolling_origin(con)
    con.close()
    WORK_DB.unlink()


if __name__ == "__main__":
    main()
