"""Phase 1 audit of the 7-day LAMP bus-event sample and of the original EDA outputs.

Writes corrected / additional results to eda/outputs/audit/ and leaves the
original eda/outputs/*.csv untouched. Findings are summarized in eda/AUDIT_FINDINGS.md.

Key definitions verified against the LAMP data dictionary and the data itself:
- travel_time_seconds = stop arrival - previous stop departure (excludes dwell at both stops).
- plan_travel_time_seconds = scheduled departure - previous scheduled departure (minute resolution).
- *_sam / *_seconds = seconds after local midnight of service_date; a service day runs ~03:00-27:00.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "LAMP_RECENT_Bus_Events.parquet"
OUTPUT_DIR = ROOT / "outputs" / "audit"

# Provisional same-day-type holdout inside the 7-day sample (complete weekdays only).
HOLDOUT_TRAIN_DATES = ("2026-09-29", "2026-09-30", "2026-10-01")
HOLDOUT_TEST_DATE = "2026-10-02"
MAX_TRAVEL_TIME_SECONDS = 7200  # same validity cap as the original EDA


def q(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.execute(sql).fetchdf()


def write_csv(df: pd.DataFrame, name: str) -> None:
    path = OUTPUT_DIR / name
    df.to_csv(path, index=False)
    print(f"wrote {path}")


def build_events_table(con: duckdb.DuckDBPyConnection) -> None:
    """Create table `events`: raw columns plus derived time, completeness and lag fields."""
    con.execute(
        f"""
        CREATE TABLE raw AS SELECT * FROM read_parquet('{DATA_PATH}');

        -- A service date is complete if actual arrivals continue to within 1 hour of
        -- the last scheduled departure (the RECENT export can end mid-day).
        CREATE TABLE day_completeness AS
        SELECT
          service_date,
          MAX(stop_arrival_seconds) AS last_actual_arrival_sec,
          MAX(plan_stop_departure_sam) AS last_planned_departure_sec,
          MAX(stop_arrival_seconds) >= MAX(plan_stop_departure_sam) - 3600 AS is_complete_day
        FROM raw
        GROUP BY service_date;

        CREATE TABLE events AS
        SELECT
          r.*,
          d.is_complete_day,
          dayname(r.service_date) AS day_of_week,
          CASE WHEN dayofweek(r.service_date) IN (0, 6) THEN 'weekend' ELSE 'weekday' END AS day_type,
          -- Local clock hour of the scheduled departure; 24-26 wrap to 0-2 of the next calendar day.
          CAST(FLOOR(r.plan_stop_departure_sam / 3600) AS INTEGER) % 24 AS hour_of_day,
          r.stop_sequence = 1 OR COALESCE(r.point_type, '') = 'start' AS is_first_stop,
          LAG(r.stop_sequence) OVER w AS prev_stop_sequence,
          LAG(r.stop_departure_seconds) OVER w AS prev_departure_sec
        FROM raw r
        JOIN day_completeness d USING (service_date)
        WINDOW w AS (PARTITION BY r.service_date, r.trip_id, r.vehicle_label ORDER BY r.stop_sequence);
        """
    )


def definition_checks(con: duckdb.DuckDBPyConnection) -> None:
    """Check timestamp reference points and how travel-time fields are constructed."""
    checks = q(
        con,
        """
        SELECT
          AVG((epoch(stop_arrival_dt) - epoch(service_date::TIMESTAMP) = stop_arrival_seconds)::INT)
            AS arrival_dt_equals_midnight_plus_seconds,
          AVG((epoch(stop_departure_dt) - epoch(service_date::TIMESTAMP) = stop_departure_seconds)::INT)
            AS departure_dt_equals_midnight_plus_seconds,
          AVG((epoch(plan_stop_departure_dt) - epoch(service_date::TIMESTAMP) = plan_stop_departure_sam)::INT)
            AS plan_dt_equals_midnight_plus_sam,
          AVG((epoch(plan_stop_departure_dt) - epoch(service_date::TIMESTAMP) + 14400 = plan_stop_departure_sam)::INT)
            AS plan_dt_plus_4h_equals_midnight_plus_sam,
          MIN(plan_stop_departure_sam) / 3600.0 AS min_planned_departure_hour,
          MAX(plan_stop_departure_sam) / 3600.0 AS max_planned_departure_hour,
          AVG((plan_stop_departure_sam % 60 = 0)::INT) AS planned_departure_on_whole_minute,
          AVG((travel_time_seconds = stop_arrival_seconds - prev_departure_sec)::INT)
            AS travel_time_equals_arrival_minus_prev_departure,
          AVG((stopped_duration_seconds = stop_departure_seconds - stop_arrival_seconds)::INT)
            AS stopped_duration_equals_departure_minus_arrival,
          AVG((prev_stop_sequence = stop_sequence - 1)::INT) AS prev_row_is_consecutive_stop,
          AVG((travel_time_seconds IS NOT NULL AND is_first_stop)::INT) AS travel_time_on_first_stop_rate,
          AVG((plan_travel_time_seconds = 0)::INT) AS plan_travel_time_zero_rate,
          AVG((travel_time_seconds = 0)::INT) AS travel_time_zero_rate,
          AVG((gtfs_arrival_dt IS NOT NULL)::INT) AS gtfs_rt_arrival_available_rate,
          AVG((tm_actual_arrival_dt IS NOT NULL)::INT) AS transitmaster_arrival_available_rate,
          AVG((timepoint_id IS NOT NULL)::INT) AS timepoint_stop_rate
        FROM events
        """,
    )
    write_csv(checks.T.reset_index().set_axis(["check", "value"], axis=1), "definition_checks.csv")

    # Planned departures have 1-minute resolution, so plan_travel_time is often 0 between
    # nearby stops. Show the share by plan value and by timepoint status.
    plan_resolution = q(
        con,
        """
        SELECT
          timepoint_id IS NOT NULL AS is_timepoint_stop,
          COUNT(*) AS rows,
          AVG((plan_travel_time_seconds = 0)::INT) AS plan_zero_rate,
          MEDIAN(plan_travel_time_seconds) AS median_plan_seconds,
          MEDIAN(travel_time_seconds) AS median_actual_seconds
        FROM events
        WHERE NOT is_first_stop
        GROUP BY ALL
        ORDER BY ALL
        """,
    )
    write_csv(plan_resolution, "plan_resolution_by_timepoint.csv")


def coverage_and_missingness(con: duckdb.DuckDBPyConnection) -> None:
    """Daily coverage, target missingness by operational variables, key uniqueness."""
    daily = q(
        con,
        """
        SELECT
          e.service_date, ANY_VALUE(e.day_of_week) AS day_of_week, ANY_VALUE(e.is_complete_day) AS is_complete_day,
          COUNT(*) AS rows, COUNT(DISTINCT e.trip_id) AS trips,
          AVG((e.stop_arrival_seconds IS NULL)::INT) AS arrival_missing_rate,
          AVG((e.travel_time_seconds IS NULL)::INT) FILTER (WHERE NOT e.is_first_stop) AS target_missing_rate_non_first,
          ANY_VALUE(d.last_actual_arrival_sec) / 3600.0 AS last_actual_arrival_hour,
          ANY_VALUE(d.last_planned_departure_sec) / 3600.0 AS last_planned_departure_hour
        FROM events e JOIN day_completeness d USING (service_date)
        GROUP BY e.service_date
        ORDER BY e.service_date
        """,
    )
    write_csv(daily, "daily_coverage.csv")

    # Target missingness among non-first stops, split by complete vs partial service days.
    for name, column in [
        ("hour", "hour_of_day"),
        ("day_of_week", "day_of_week"),
        ("stop_sequence_bucket", "LEAST(stop_sequence // 10 * 10, 60)"),
        ("is_timepoint_stop", "timepoint_id IS NOT NULL"),
        ("schedule_joined", "schedule_joined"),
        ("route_pattern_typicality", "route_pattern_typicality"),
    ]:
        df = q(
            con,
            f"""
            SELECT
              {column} AS {name},
              is_complete_day,
              COUNT(*) AS rows,
              AVG((travel_time_seconds IS NULL)::INT) AS target_missing_rate,
              AVG((stop_arrival_seconds IS NULL)::INT) AS arrival_missing_rate,
              AVG((gtfs_arrival_dt IS NULL)::INT) AS gtfs_rt_missing_rate
            FROM events
            WHERE NOT is_first_stop
            GROUP BY ALL
            ORDER BY ALL
            """,
        )
        write_csv(df, f"target_missing_by_{name}.csv")

    by_route = q(
        con,
        """
        SELECT route_id, COUNT(*) AS rows, AVG((travel_time_seconds IS NULL)::INT) AS target_missing_rate
        FROM events
        WHERE NOT is_first_stop AND is_complete_day
        GROUP BY route_id
        ORDER BY target_missing_rate DESC
        """,
    )
    write_csv(by_route, "target_missing_by_route.csv")

    keys = q(
        con,
        """
        SELECT
          COUNT(*) AS rows,
          COUNT(DISTINCT (service_date, trip_id, stop_sequence)) AS unique_trip_stop,
          COUNT(DISTINCT (service_date, trip_id, stop_sequence, vehicle_label)) AS unique_trip_stop_vehicle,
          COUNT(DISTINCT (service_date, trip_id, stop_sequence, vehicle_label, tm_pullout_id)) AS unique_trip_stop_vehicle_pullout,
          COUNT(DISTINCT (service_date, trip_id)) AS unique_trip_days,
          COUNT(DISTINCT (service_date, trip_id, vehicle_label)) AS unique_trip_vehicle_days
        FROM events
        """,
    )
    write_csv(keys, "key_uniqueness.csv")


def value_and_trip_checks(con: duckdb.DuckDBPyConnection) -> None:
    """Target value ranges, timestamp consistency and trip completeness."""
    values = q(
        con,
        """
        SELECT
          COUNT(travel_time_seconds) AS target_rows,
          SUM((travel_time_seconds < 0)::INT) AS negative,
          SUM((travel_time_seconds = 0)::INT) AS zero,
          SUM((travel_time_seconds > 600)::INT) AS over_10min,
          SUM((travel_time_seconds > 1800)::INT) AS over_30min,
          SUM((travel_time_seconds > 7200)::INT) AS over_2h,
          QUANTILE_CONT(travel_time_seconds, 0.99) AS p99,
          QUANTILE_CONT(travel_time_seconds, 0.999) AS p999,
          MAX(travel_time_seconds) AS max,
          SUM((stop_arrival_seconds < 0)::INT) AS arrival_before_midnight_of_service_date,
          SUM((stop_departure_seconds < stop_arrival_seconds)::INT) AS departure_before_arrival,
          SUM((stopped_duration_seconds > 1800)::INT) AS dwell_over_30min,
          MEDIAN(ABS(epoch(gtfs_arrival_dt) - epoch(tm_actual_arrival_dt))) AS median_abs_gtfs_vs_tm_arrival_sec
        FROM events
        """,
    )
    write_csv(values, "target_value_checks.csv")

    zero_profile = q(
        con,
        """
        SELECT
          travel_time_seconds = 0 AS is_zero_target,
          COUNT(*) AS rows,
          AVG((timepoint_id IS NOT NULL)::INT) AS timepoint_share,
          MEDIAN(plan_travel_time_seconds) AS median_plan_seconds,
          AVG((plan_travel_time_seconds = 0)::INT) AS plan_zero_share,
          MEDIAN(stopped_duration_seconds) AS median_dwell_seconds
        FROM events
        WHERE travel_time_seconds IS NOT NULL
        GROUP BY ALL
        """,
    )
    write_csv(zero_profile, "zero_target_profile.csv")

    point_type = q(
        con,
        """
        SELECT
          COALESCE(point_type, 'NULL') AS point_type, COUNT(*) AS rows,
          AVG((travel_time_seconds IS NULL)::INT) AS target_missing_rate,
          AVG((plan_travel_time_seconds IS NULL)::INT) AS plan_missing_rate,
          MEDIAN(stopped_duration_seconds) AS median_dwell_seconds
        FROM events
        GROUP BY ALL
        ORDER BY rows DESC
        """,
    )
    write_csv(point_type, "point_type_summary.csv")

    trip_completeness = q(
        con,
        """
        WITH trips AS (
          SELECT
            service_date, trip_id, vehicle_label,
            COUNT(*) FILTER (WHERE NOT is_first_stop) AS segments,
            AVG((travel_time_seconds IS NOT NULL)::INT) FILTER (WHERE NOT is_first_stop) AS target_share
          FROM events
          WHERE is_complete_day
          GROUP BY ALL
        )
        SELECT
          CASE
            WHEN segments = 0 THEN 'no_segments'
            WHEN target_share = 0 THEN '0%'
            WHEN target_share < 0.5 THEN '1-49%'
            WHEN target_share < 0.9 THEN '50-89%'
            WHEN target_share < 1 THEN '90-99%'
            ELSE '100%'
          END AS target_coverage_within_trip,
          COUNT(*) AS trip_vehicle_days,
          SUM(segments) AS segments
        FROM trips
        GROUP BY ALL
        ORDER BY ALL
        """,
    )
    write_csv(trip_completeness, "trip_target_completeness.csv")


def filter_funnel(con: duckdb.DuckDBPyConnection) -> None:
    """Rows affected by each proposed filter, applied sequentially. Nothing is dropped from data."""
    steps = [
        ("all_stop_events", "TRUE"),
        ("complete_service_days", "is_complete_day"),
        ("not_first_stop_of_trip", "NOT is_first_stop"),
        ("target_not_null", "travel_time_seconds IS NOT NULL"),
        ("target_between_0_and_7200", f"travel_time_seconds BETWEEN 0 AND {MAX_TRAVEL_TIME_SECONDS}"),
        ("plan_travel_time_not_null", "plan_travel_time_seconds IS NOT NULL"),
    ]
    rows, condition = [], "TRUE"
    for step, clause in steps:
        condition = f"{condition} AND ({clause})"
        n = con.execute(f"SELECT COUNT(*) FROM events WHERE {condition}").fetchone()[0]
        rows.append({"step": step, "condition_added": clause, "remaining_rows": n})
    funnel = pd.DataFrame(rows)
    funnel["removed_by_step"] = funnel["remaining_rows"].shift(1) - funnel["remaining_rows"]
    funnel["remaining_share"] = funnel["remaining_rows"] / funnel["remaining_rows"].iloc[0]
    write_csv(funnel, "filter_funnel.csv")

    flags = q(
        con,
        f"""
        SELECT
          SUM((travel_time_seconds = 0)::INT) AS zero_target_rows_flagged_not_removed,
          SUM((travel_time_seconds > 1800)::INT) AS over_30min_rows_flagged_not_removed,
          SUM((route_pattern_typicality > 1)::INT) AS atypical_pattern_rows_flagged_not_removed
        FROM events
        WHERE is_complete_day AND NOT is_first_stop
          AND travel_time_seconds BETWEEN 0 AND {MAX_TRAVEL_TIME_SECONDS}
          AND plan_travel_time_seconds IS NOT NULL
        """,
    )
    write_csv(flags, "filter_flags.csv")


def baseline_audit(con: duckdb.DuckDBPyConnection) -> None:
    """Reproduce the original baselines, diagnose the split, and run a fairer provisional holdout."""
    # 1) Original split composition: first floor(7 * 0.7) = 4 service dates are train.
    split = q(
        con,
        f"""
        WITH clean AS (
          SELECT * FROM events
          WHERE travel_time_seconds BETWEEN 0 AND {MAX_TRAVEL_TIME_SECONDS}
            AND plan_travel_time_seconds BETWEEN 0 AND {MAX_TRAVEL_TIME_SECONDS}
            AND stop_sequence > 1
        )
        SELECT
          service_date, day_of_week, day_type, is_complete_day,
          CASE WHEN service_date < (SELECT MIN(service_date) + 4 FROM clean) THEN 'train' ELSE 'test' END AS original_split,
          COUNT(*) AS eligible_rows,
          MAX(hour_of_day) FILTER (WHERE plan_stop_departure_sam < 86400) AS max_hour_before_midnight
        FROM clean
        GROUP BY ALL
        ORDER BY service_date
        """,
    )
    write_csv(split, "original_split_composition.csv")

    # Reproduce the original MAEs and break them down by test date.
    original = q(
        con,
        f"""
        WITH clean AS (
          SELECT *, CASE WHEN service_date < (SELECT MIN(service_date) + 4 FROM events) THEN 'train' ELSE 'test' END AS split
          FROM events
          WHERE travel_time_seconds BETWEEN 0 AND {MAX_TRAVEL_TIME_SECONDS}
            AND plan_travel_time_seconds BETWEEN 0 AND {MAX_TRAVEL_TIME_SECONDS}
            AND stop_sequence > 1
        ),
        route_hour AS (
          SELECT route_id, hour_of_day, MEDIAN(travel_time_seconds) AS pred FROM clean WHERE split = 'train' GROUP BY ALL
        ),
        route_day_hour AS (
          SELECT route_id, day_type, hour_of_day, MEDIAN(travel_time_seconds) AS pred FROM clean WHERE split = 'train' GROUP BY ALL
        ),
        global_median AS (SELECT MEDIAN(travel_time_seconds) AS pred FROM clean WHERE split = 'train')
        SELECT
          COALESCE(CAST(c.service_date AS VARCHAR), 'ALL_TEST') AS test_date,
          COUNT(*) AS test_rows,
          AVG(ABS(c.travel_time_seconds - c.plan_travel_time_seconds)) AS mae_schedule_raw,
          AVG(ABS(c.travel_time_seconds - COALESCE(rh.pred, g.pred))) AS mae_route_hour_median,
          AVG(ABS(c.travel_time_seconds - COALESCE(rdh.pred, rh.pred, g.pred))) AS mae_route_daytype_hour_median,
          AVG((rdh.pred IS NULL)::INT) AS daytype_lookup_fallback_rate
        FROM clean c
        CROSS JOIN global_median g
        LEFT JOIN route_hour rh USING (route_id, hour_of_day)
        LEFT JOIN route_day_hour rdh USING (route_id, day_type, hour_of_day)
        WHERE c.split = 'test'
        GROUP BY ROLLUP (c.service_date)
        ORDER BY test_date
        """,
    )
    write_csv(original, "original_baseline_reproduction.csv")

    # 2) Target alignment: the schedule measures departure-to-departure; the target is
    # previous departure-to-arrival. Compare the schedule to both actual quantities.
    alignment = q(
        con,
        f"""
        SELECT
          COUNT(*) AS rows,
          MEDIAN(travel_time_seconds) AS median_target_dep_to_arr,
          MEDIAN(stop_departure_seconds - prev_departure_sec) AS median_actual_dep_to_dep,
          MEDIAN(plan_travel_time_seconds) AS median_scheduled_dep_to_dep,
          AVG(ABS(travel_time_seconds - plan_travel_time_seconds)) AS mae_schedule_vs_target,
          AVG(ABS((stop_departure_seconds - prev_departure_sec) - plan_travel_time_seconds)) AS mae_schedule_vs_actual_dep_to_dep,
          AVG(travel_time_seconds - plan_travel_time_seconds) AS mean_bias_vs_target,
          AVG((stop_departure_seconds - prev_departure_sec) - plan_travel_time_seconds) AS mean_bias_vs_actual_dep_to_dep
        FROM events
        WHERE is_complete_day AND NOT is_first_stop
          AND prev_stop_sequence = stop_sequence - 1
          AND travel_time_seconds BETWEEN 0 AND {MAX_TRAVEL_TIME_SECONDS}
          AND plan_travel_time_seconds IS NOT NULL
          AND stop_departure_seconds IS NOT NULL AND prev_departure_sec IS NOT NULL
        """,
    )
    write_csv(alignment, "schedule_target_alignment.csv")

    # 3) Provisional holdout: train Tue-Thu, test Fri (same day type, complete days, identical rows).
    # All lookup tables use training rows only; fallbacks are logged.
    train_dates = ",".join(f"DATE '{d}'" for d in HOLDOUT_TRAIN_DATES)
    con.execute(
        f"""
        CREATE TABLE holdout AS
        SELECT
          *,
          CASE WHEN service_date IN ({train_dates}) THEN 'train'
               WHEN service_date = DATE '{HOLDOUT_TEST_DATE}' THEN 'test' END AS split
        FROM events
        WHERE NOT is_first_stop
          AND travel_time_seconds BETWEEN 0 AND {MAX_TRAVEL_TIME_SECONDS}
          AND plan_travel_time_seconds IS NOT NULL
          AND (service_date IN ({train_dates}) OR service_date = DATE '{HOLDOUT_TEST_DATE}')
        """
    )
    results = q(
        con,
        """
        WITH train AS (SELECT * FROM holdout WHERE split = 'train'),
        test AS (SELECT * FROM holdout WHERE split = 'test'),
        global_median AS (SELECT MEDIAN(travel_time_seconds) AS pred FROM train),
        by_plan AS (SELECT plan_travel_time_seconds, MEDIAN(travel_time_seconds) AS pred FROM train GROUP BY 1),
        by_route_hour AS (SELECT route_id, hour_of_day, MEDIAN(travel_time_seconds) AS pred FROM train GROUP BY ALL),
        by_segment AS (
          SELECT route_id, direction_id, previous_stop_id, stop_id, MEDIAN(travel_time_seconds) AS pred
          FROM train GROUP BY ALL
        ),
        by_segment_hour AS (
          SELECT route_id, direction_id, previous_stop_id, stop_id, hour_of_day, MEDIAN(travel_time_seconds) AS pred
          FROM train GROUP BY ALL
        ),
        scored AS (
          SELECT
            t.travel_time_seconds AS y,
            t.plan_travel_time_seconds AS pred_schedule_raw,
            g.pred AS pred_global_median,
            COALESCE(p.pred, g.pred) AS pred_schedule_calibrated,
            COALESCE(rh.pred, g.pred) AS pred_route_hour_median,
            COALESCE(s.pred, rh.pred, g.pred) AS pred_segment_median,
            COALESCE(sh.pred, s.pred, rh.pred, g.pred) AS pred_segment_hour_median,
            p.pred IS NULL AS plan_fallback,
            rh.pred IS NULL AS route_hour_fallback,
            s.pred IS NULL AS segment_fallback,
            sh.pred IS NULL AS segment_hour_fallback
          FROM test t
          CROSS JOIN global_median g
          LEFT JOIN by_plan p USING (plan_travel_time_seconds)
          LEFT JOIN by_route_hour rh USING (route_id, hour_of_day)
          LEFT JOIN by_segment s USING (route_id, direction_id, previous_stop_id, stop_id)
          LEFT JOIN by_segment_hour sh USING (route_id, direction_id, previous_stop_id, stop_id, hour_of_day)
        )
        SELECT 'schedule_raw (target-misaligned)' AS baseline, COUNT(*) AS test_rows,
               AVG(ABS(y - pred_schedule_raw)) AS mae, MEDIAN(ABS(y - pred_schedule_raw)) AS median_ae,
               SQRT(AVG(POWER(y - pred_schedule_raw, 2))) AS rmse, 0.0 AS fallback_rate FROM scored
        UNION ALL SELECT 'global_train_median', COUNT(*), AVG(ABS(y - pred_global_median)),
               MEDIAN(ABS(y - pred_global_median)), SQRT(AVG(POWER(y - pred_global_median, 2))), 0.0 FROM scored
        UNION ALL SELECT 'schedule_calibrated (train median target per plan value)', COUNT(*),
               AVG(ABS(y - pred_schedule_calibrated)), MEDIAN(ABS(y - pred_schedule_calibrated)),
               SQRT(AVG(POWER(y - pred_schedule_calibrated, 2))), AVG(plan_fallback::INT) FROM scored
        UNION ALL SELECT 'route_hour_median', COUNT(*), AVG(ABS(y - pred_route_hour_median)),
               MEDIAN(ABS(y - pred_route_hour_median)), SQRT(AVG(POWER(y - pred_route_hour_median, 2))),
               AVG(route_hour_fallback::INT) FROM scored
        UNION ALL SELECT 'segment_median', COUNT(*), AVG(ABS(y - pred_segment_median)),
               MEDIAN(ABS(y - pred_segment_median)), SQRT(AVG(POWER(y - pred_segment_median, 2))),
               AVG(segment_fallback::INT) FROM scored
        UNION ALL SELECT 'segment_hour_median', COUNT(*), AVG(ABS(y - pred_segment_hour_median)),
               MEDIAN(ABS(y - pred_segment_hour_median)), SQRT(AVG(POWER(y - pred_segment_hour_median, 2))),
               AVG(segment_hour_fallback::INT) FROM scored
        """,
    )
    results.insert(0, "split", f"train {HOLDOUT_TRAIN_DATES[0]}..{HOLDOUT_TRAIN_DATES[-1]} / test {HOLDOUT_TEST_DATE}")
    write_csv(results, "provisional_baseline_holdout.csv")


def memory_estimate_check(con: duckdb.DuckDBPyConnection) -> None:
    """Show why the original memory estimate was inflated and give corrected sizes."""
    selected = ",".join(
        repr(c)
        for c in [
            "service_date", "route_id", "trip_id", "stop_id", "stop_sequence", "vehicle_label",
            "plan_stop_departure_dt", "plan_stop_departure_sam", "stop_arrival_seconds",
            "stop_departure_seconds", "travel_time_seconds", "plan_travel_time_seconds",
            "route_direction_headway_seconds", "plan_route_direction_headway_seconds",
        ]
    )
    sizes = q(
        con,
        f"""
        SELECT
          SUM(row_group_bytes) FILTER (WHERE path_in_schema IN ({selected})) / 2^20
            AS original_method_mib_row_group_bytes_repeated_per_column,
          SUM(total_uncompressed_size) / 2^20 AS whole_file_uncompressed_mib,
          SUM(total_uncompressed_size) FILTER (WHERE path_in_schema IN ({selected})) / 2^20
            AS selected_columns_uncompressed_mib,
          SUM(total_compressed_size) FILTER (WHERE path_in_schema IN ({selected})) / 2^20
            AS selected_columns_compressed_mib,
          COUNT(DISTINCT row_group_id) AS row_groups
        FROM parquet_metadata('{DATA_PATH}')
        """,
    )
    write_csv(sizes, "memory_estimate_check.csv")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    build_events_table(con)
    definition_checks(con)
    coverage_and_missingness(con)
    value_and_trip_checks(con)
    filter_funnel(con)
    baseline_audit(con)
    memory_estimate_check(con)


if __name__ == "__main__":
    main()
