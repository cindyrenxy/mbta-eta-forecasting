"""Small EDA/feasibility audit for MBTA LAMP bus stop events."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "LAMP_RECENT_Bus_Events.parquet"
OUTPUT_DIR = ROOT / "outputs"
PLOT_DIR = ROOT / "plots"
os.environ.setdefault("MPLCONFIGDIR", str(PLOT_DIR / ".mplconfig"))

KEY_FIELDS = [
    "service_date",
    "route_id",
    "trip_id",
    "stop_id",
    "stop_sequence",
    "vehicle_label",
    "plan_stop_departure_dt",
    "plan_stop_departure_sam",
    "stop_arrival_seconds",
    "stop_departure_seconds",
    "travel_time_seconds",
    "plan_travel_time_seconds",
    "route_direction_headway_seconds",
    "plan_route_direction_headway_seconds",
]


def q(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.execute(sql).fetchdf()


def write_csv(df: pd.DataFrame, name: str) -> None:
    path = OUTPUT_DIR / name
    df.to_csv(path, index=False)
    print(f"wrote {path}")


def main(make_plots: bool = False) -> None:
    if not DATA_PATH.exists():
        raise SystemExit(
            f"Missing {DATA_PATH}. Run: .venv/bin/python eda/download_or_load_sample.py"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    parquet = str(DATA_PATH)
    table_expr = f"read_parquet('{parquet}')"

    schema = q(con, f"DESCRIBE SELECT * FROM {table_expr}")
    write_csv(schema, "schema.csv")

    overview = q(
        con,
        f"""
        SELECT
          MIN(service_date) AS min_service_date,
          MAX(service_date) AS max_service_date,
          COUNT(*) AS rows,
          COUNT(DISTINCT route_id) AS unique_routes,
          COUNT(DISTINCT trip_id) AS unique_trips,
          COUNT(DISTINCT stop_id) AS unique_stops,
          COUNT(DISTINCT service_date) AS service_days,
          COUNT(DISTINCT vehicle_label) AS unique_vehicle_labels
        FROM {table_expr}
        """,
    )
    overview["parquet_size_bytes"] = DATA_PATH.stat().st_size
    overview["parquet_size_mib"] = DATA_PATH.stat().st_size / 1024**2
    overview["memory_estimate_mib_for_selected_columns"] = q(
        con,
        f"""
        SELECT SUM(row_group_bytes) / 1024.0 / 1024.0 AS mib
        FROM parquet_metadata('{parquet}')
        WHERE path_in_schema IN ({",".join(repr(c) for c in KEY_FIELDS)})
        """,
    ).iloc[0, 0]
    write_csv(overview, "overview.csv")

    rows = float(overview.loc[0, "rows"])
    days = float(overview.loc[0, "service_days"])
    size = float(overview.loc[0, "parquet_size_bytes"])
    scale = pd.DataFrame(
        [
            {
                "horizon": "sample",
                "service_days": days,
                "estimated_rows": rows,
                "estimated_parquet_gib": size / 1024**3,
            },
            {
                "horizon": "6_months_182_days",
                "service_days": 182,
                "estimated_rows": rows / days * 182,
                "estimated_parquet_gib": size / days * 182 / 1024**3,
            },
            {
                "horizon": "12_months_365_days",
                "service_days": 365,
                "estimated_rows": rows / days * 365,
                "estimated_parquet_gib": size / days * 365 / 1024**3,
            },
        ]
    )
    write_csv(scale, "scale_estimates.csv")

    missing_sql = "\nUNION ALL\n".join(
        f"""
        SELECT
          '{field}' AS field,
          COUNT(*) AS rows,
          SUM(CASE WHEN {field} IS NULL THEN 1 ELSE 0 END) AS missing_rows,
          SUM(CASE WHEN {field} IS NULL THEN 1 ELSE 0 END)::DOUBLE / COUNT(*) AS missing_rate
        FROM {table_expr}
        """
        for field in KEY_FIELDS
    )
    missing = q(con, missing_sql)
    write_csv(missing, "missingness_key_fields.csv")

    duplicate_checks = q(
        con,
        f"""
        WITH keyed AS (
          SELECT
            service_date,
            route_id,
            trip_id,
            stop_sequence,
            tm_pullout_id,
            vehicle_label,
            COUNT(*) AS n
          FROM {table_expr}
          GROUP BY ALL
        )
        SELECT
          COUNT(*) AS unique_primary_like_keys,
          SUM(CASE WHEN n > 1 THEN 1 ELSE 0 END) AS duplicate_keys,
          SUM(CASE WHEN n > 1 THEN n ELSE 0 END) AS rows_in_duplicate_keys,
          MAX(n) AS max_rows_per_key
        FROM keyed
        """,
    )
    write_csv(duplicate_checks, "duplicate_checks.csv")

    invalids = q(
        con,
        f"""
        SELECT
          SUM(CASE WHEN stop_sequence < 1 THEN 1 ELSE 0 END) AS bad_stop_sequence,
          SUM(CASE WHEN travel_time_seconds < 0 THEN 1 ELSE 0 END) AS negative_travel_time,
          SUM(CASE WHEN plan_travel_time_seconds < 0 THEN 1 ELSE 0 END) AS negative_plan_travel_time,
          SUM(CASE WHEN stopped_duration_seconds < 0 THEN 1 ELSE 0 END) AS negative_stopped_duration,
          SUM(CASE WHEN route_direction_headway_seconds < 0 THEN 1 ELSE 0 END) AS negative_headway,
          SUM(CASE WHEN travel_time_seconds > 7200 THEN 1 ELSE 0 END) AS travel_time_over_2h,
          SUM(CASE WHEN route_direction_headway_seconds > 14400 THEN 1 ELSE 0 END) AS headway_over_4h,
          SUM(CASE WHEN ABS(stop_departure_seconds - plan_stop_departure_sam) > 14400 THEN 1 ELSE 0 END) AS abs_departure_delay_over_4h
        FROM {table_expr}
        """,
    )
    write_csv(invalids, "invalid_value_checks.csv")

    distributions = q(
        con,
        f"""
        WITH base AS (
          SELECT
            travel_time_seconds,
            plan_travel_time_seconds,
            travel_time_seconds - plan_travel_time_seconds AS travel_time_delta_seconds,
            stop_departure_seconds - plan_stop_departure_sam AS departure_delay_seconds,
            route_direction_headway_seconds,
            plan_route_direction_headway_seconds,
            route_direction_headway_seconds - plan_route_direction_headway_seconds AS headway_delta_seconds
          FROM {table_expr}
        ),
        long AS (
          SELECT 'actual_travel_time_seconds' AS metric, travel_time_seconds AS value FROM base
          UNION ALL SELECT 'scheduled_travel_time_seconds', plan_travel_time_seconds FROM base
          UNION ALL SELECT 'actual_minus_scheduled_travel_time_seconds', travel_time_delta_seconds FROM base
          UNION ALL SELECT 'departure_delay_seconds', departure_delay_seconds FROM base
          UNION ALL SELECT 'actual_headway_seconds', route_direction_headway_seconds FROM base
          UNION ALL SELECT 'scheduled_headway_seconds', plan_route_direction_headway_seconds FROM base
          UNION ALL SELECT 'actual_minus_scheduled_headway_seconds', headway_delta_seconds FROM base
        )
        SELECT
          metric,
          COUNT(*) AS rows,
          SUM(CASE WHEN value IS NULL THEN 1 ELSE 0 END) AS missing_rows,
          AVG(value) AS mean,
          MEDIAN(value) AS median,
          QUANTILE_CONT(value, 0.90) AS p90,
          QUANTILE_CONT(value, 0.95) AS p95,
          MIN(value) AS min,
          MAX(value) AS max
        FROM long
        GROUP BY metric
        ORDER BY metric
        """,
    )
    write_csv(distributions, "distribution_summary.csv")

    high_volume_routes = q(
        con,
        f"""
        SELECT route_id, COUNT(*) AS rows
        FROM {table_expr}
        GROUP BY route_id
        ORDER BY rows DESC
        LIMIT 8
        """,
    )
    write_csv(high_volume_routes, "high_volume_routes.csv")
    route_list = ",".join(repr(r) for r in high_volume_routes["route_id"].tolist())

    route_hour = q(
        con,
        f"""
        WITH base AS (
          SELECT
            route_id,
            CAST(FLOOR(plan_stop_departure_sam / 3600) AS INTEGER) % 24 AS hour_of_day,
            CASE WHEN EXTRACT('dow' FROM service_date) IN (0, 6) THEN 'weekend' ELSE 'weekday' END AS day_type,
            CASE
              WHEN EXTRACT('dow' FROM service_date) NOT IN (0, 6)
               AND (CAST(FLOOR(plan_stop_departure_sam / 3600) AS INTEGER) % 24 BETWEEN 7 AND 9
                    OR CAST(FLOOR(plan_stop_departure_sam / 3600) AS INTEGER) % 24 BETWEEN 16 AND 18)
              THEN 'peak'
              ELSE 'off_peak'
            END AS peak_period,
            travel_time_seconds,
            plan_travel_time_seconds,
            travel_time_seconds - plan_travel_time_seconds AS travel_time_delta_seconds,
            stop_departure_seconds - plan_stop_departure_sam AS departure_delay_seconds
          FROM {table_expr}
          WHERE route_id IN ({route_list})
            AND travel_time_seconds BETWEEN 0 AND 7200
            AND plan_travel_time_seconds BETWEEN 0 AND 7200
        )
        SELECT
          route_id,
          hour_of_day,
          day_type,
          peak_period,
          COUNT(*) AS rows,
          AVG(travel_time_seconds) AS mean_actual_travel_seconds,
          MEDIAN(travel_time_seconds) AS median_actual_travel_seconds,
          QUANTILE_CONT(travel_time_seconds, 0.95) AS p95_actual_travel_seconds,
          AVG(travel_time_delta_seconds) AS mean_actual_minus_sched_seconds,
          MEDIAN(travel_time_delta_seconds) AS median_actual_minus_sched_seconds,
          QUANTILE_CONT(travel_time_delta_seconds, 0.95) AS p95_actual_minus_sched_seconds,
          MEDIAN(departure_delay_seconds) AS median_departure_delay_seconds
        FROM base
        GROUP BY ALL
        ORDER BY route_id, day_type, hour_of_day
        """,
    )
    write_csv(route_hour, "route_hour_variability.csv")

    route_peak = q(
        con,
        f"""
        WITH base AS (
          SELECT
            route_id,
            CASE WHEN EXTRACT('dow' FROM service_date) IN (0, 6) THEN 'weekend' ELSE 'weekday' END AS day_type,
            CASE
              WHEN EXTRACT('dow' FROM service_date) NOT IN (0, 6)
               AND (CAST(FLOOR(plan_stop_departure_sam / 3600) AS INTEGER) % 24 BETWEEN 7 AND 9
                    OR CAST(FLOOR(plan_stop_departure_sam / 3600) AS INTEGER) % 24 BETWEEN 16 AND 18)
              THEN 'peak'
              ELSE 'off_peak'
            END AS peak_period,
            travel_time_seconds,
            plan_travel_time_seconds,
            travel_time_seconds - plan_travel_time_seconds AS travel_time_delta_seconds
          FROM {table_expr}
          WHERE route_id IN ({route_list})
            AND travel_time_seconds BETWEEN 0 AND 7200
            AND plan_travel_time_seconds BETWEEN 0 AND 7200
        )
        SELECT
          route_id,
          day_type,
          peak_period,
          COUNT(*) AS rows,
          MEDIAN(travel_time_seconds) AS median_actual_travel_seconds,
          QUANTILE_CONT(travel_time_seconds, 0.95) AS p95_actual_travel_seconds,
          MEDIAN(travel_time_delta_seconds) AS median_actual_minus_sched_seconds,
          QUANTILE_CONT(travel_time_delta_seconds, 0.95) AS p95_actual_minus_sched_seconds
        FROM base
        GROUP BY ALL
        ORDER BY route_id, day_type, peak_period
        """,
    )
    write_csv(route_peak, "route_peak_variability.csv")

    sparse_route_stop = q(
        con,
        f"""
        WITH route_stop AS (
          SELECT route_id, stop_id, COUNT(*) AS rows
          FROM {table_expr}
          GROUP BY ALL
        )
        SELECT
          COUNT(*) AS route_stop_pairs,
          SUM(CASE WHEN rows < 10 THEN 1 ELSE 0 END) AS pairs_lt_10_rows,
          SUM(CASE WHEN rows < 30 THEN 1 ELSE 0 END) AS pairs_lt_30_rows,
          MIN(rows) AS min_rows,
          MEDIAN(rows) AS median_rows,
          QUANTILE_CONT(rows, 0.10) AS p10_rows,
          QUANTILE_CONT(rows, 0.90) AS p90_rows,
          MAX(rows) AS max_rows
        FROM route_stop
        """,
    )
    write_csv(sparse_route_stop, "sparse_route_stop_summary.csv")

    baselines = q(
        con,
        f"""
        WITH clean AS (
          SELECT
            service_date,
            route_id,
            CAST(FLOOR(plan_stop_departure_sam / 3600) AS INTEGER) % 24 AS hour_of_day,
            CASE WHEN EXTRACT('dow' FROM service_date) IN (0, 6) THEN 'weekend' ELSE 'weekday' END AS day_type,
            travel_time_seconds,
            plan_travel_time_seconds
          FROM {table_expr}
          WHERE travel_time_seconds BETWEEN 0 AND 7200
            AND plan_travel_time_seconds BETWEEN 0 AND 7200
            AND stop_sequence > 1
        ),
        enriched AS (
          SELECT
            *,
            CASE
              WHEN service_date < (
                SELECT MIN(service_date) + CAST(FLOOR(COUNT(DISTINCT service_date) * 0.7) AS INTEGER)
                FROM clean
              )
              THEN 'train'
              ELSE 'test'
            END AS split
          FROM clean
        ),
        route_hour_median AS (
          SELECT route_id, hour_of_day, MEDIAN(travel_time_seconds) AS pred
          FROM enriched
          WHERE split = 'train'
          GROUP BY ALL
        ),
        route_day_hour_median AS (
          SELECT route_id, day_type, hour_of_day, MEDIAN(travel_time_seconds) AS pred
          FROM enriched
          WHERE split = 'train'
          GROUP BY ALL
        ),
        global_median AS (
          SELECT MEDIAN(travel_time_seconds) AS pred
          FROM enriched
          WHERE split = 'train'
        ),
        scored AS (
          SELECT
            e.travel_time_seconds,
            e.plan_travel_time_seconds,
            COALESCE(rh.pred, gm.pred) AS route_hour_pred,
            COALESCE(rdh.pred, rh.pred, gm.pred) AS route_day_hour_pred
          FROM enriched e
          CROSS JOIN global_median gm
          LEFT JOIN route_hour_median rh
            ON e.route_id = rh.route_id AND e.hour_of_day = rh.hour_of_day
          LEFT JOIN route_day_hour_median rdh
            ON e.route_id = rdh.route_id
           AND e.day_type = rdh.day_type
           AND e.hour_of_day = rdh.hour_of_day
          WHERE e.split = 'test'
        )
        SELECT 'scheduled_travel_time' AS baseline, COUNT(*) AS test_rows,
               AVG(ABS(travel_time_seconds - plan_travel_time_seconds)) AS mae_seconds
        FROM scored
        UNION ALL
        SELECT 'route_hour_train_median', COUNT(*),
               AVG(ABS(travel_time_seconds - route_hour_pred))
        FROM scored
        UNION ALL
        SELECT 'route_weekday_hour_train_median', COUNT(*),
               AVG(ABS(travel_time_seconds - route_day_hour_pred))
        FROM scored
        """,
    )
    baselines["mae_minutes"] = baselines["mae_seconds"] / 60.0
    write_csv(baselines, "baseline_mae.csv")

    actual_schedule_relationship = q(
        con,
        f"""
        SELECT
          COUNT(*) FILTER (
            WHERE travel_time_seconds IS NOT NULL
              AND plan_travel_time_seconds IS NOT NULL
          ) AS valid_rows,
          CORR(travel_time_seconds, plan_travel_time_seconds) AS corr_actual_scheduled_travel,
          AVG(travel_time_seconds) AS mean_actual_travel_seconds,
          AVG(plan_travel_time_seconds) AS mean_scheduled_travel_seconds,
          AVG(travel_time_seconds - plan_travel_time_seconds) AS mean_delta_seconds,
          MEDIAN(travel_time_seconds - plan_travel_time_seconds) AS median_delta_seconds,
          AVG(CASE WHEN travel_time_seconds > plan_travel_time_seconds THEN 1 ELSE 0 END) AS actual_gt_scheduled_rate
        FROM {table_expr}
        WHERE travel_time_seconds BETWEEN 0 AND 7200
          AND plan_travel_time_seconds BETWEEN 0 AND 7200
        """,
    )
    write_csv(actual_schedule_relationship, "actual_schedule_relationship.csv")

    delay_rates = q(
        con,
        f"""
        SELECT
          COUNT(*) FILTER (
            WHERE stop_departure_seconds IS NOT NULL
              AND plan_stop_departure_sam IS NOT NULL
          ) AS valid_rows,
          AVG(CASE WHEN stop_departure_seconds - plan_stop_departure_sam > 300 THEN 1 ELSE 0 END) AS departure_delay_gt_5min_rate,
          AVG(CASE WHEN stop_departure_seconds - plan_stop_departure_sam > 600 THEN 1 ELSE 0 END) AS departure_delay_gt_10min_rate,
          AVG(CASE WHEN travel_time_seconds - plan_travel_time_seconds > 60 THEN 1 ELSE 0 END) AS segment_delta_gt_1min_rate,
          AVG(CASE WHEN travel_time_seconds - plan_travel_time_seconds > 120 THEN 1 ELSE 0 END) AS segment_delta_gt_2min_rate
        FROM {table_expr}
        WHERE stop_departure_seconds IS NOT NULL
           OR travel_time_seconds IS NOT NULL
        """,
    )
    write_csv(delay_rates, "delay_rates.csv")

    route_hour_signal = q(
        con,
        f"""
        WITH route_hour AS (
          SELECT
            route_id,
            CAST(FLOOR(plan_stop_departure_sam / 3600) AS INTEGER) % 24 AS hour_of_day,
            COUNT(*) AS row_count,
            MEDIAN(travel_time_seconds) AS median_travel_seconds,
            MEDIAN(travel_time_seconds - plan_travel_time_seconds) AS median_delta_seconds
          FROM {table_expr}
          WHERE travel_time_seconds BETWEEN 0 AND 7200
            AND plan_travel_time_seconds BETWEEN 0 AND 7200
          GROUP BY ALL
          HAVING COUNT(*) >= 500
        )
        SELECT
          COUNT(*) AS route_hour_groups,
          MIN(median_travel_seconds) AS min_median_travel_seconds,
          MAX(median_travel_seconds) AS max_median_travel_seconds,
          QUANTILE_CONT(median_travel_seconds, 0.10) AS p10_median_travel_seconds,
          QUANTILE_CONT(median_travel_seconds, 0.90) AS p90_median_travel_seconds,
          MIN(median_delta_seconds) AS min_median_delta_seconds,
          MAX(median_delta_seconds) AS max_median_delta_seconds,
          QUANTILE_CONT(median_delta_seconds, 0.10) AS p10_median_delta_seconds,
          QUANTILE_CONT(median_delta_seconds, 0.90) AS p90_median_delta_seconds
        FROM route_hour
        """,
    )
    write_csv(route_hour_signal, "route_hour_signal.csv")

    plots = []
    if make_plots:
        import matplotlib.pyplot as plt

        # Keep plots deliberately simple and generated from compact aggregates.
        dist_plot = q(
            con,
            f"""
            SELECT travel_time_seconds, plan_travel_time_seconds,
                   travel_time_seconds - plan_travel_time_seconds AS delta_seconds
            FROM {table_expr}
            WHERE travel_time_seconds BETWEEN 0 AND 1800
              AND plan_travel_time_seconds BETWEEN 0 AND 1800
            USING SAMPLE 200000 ROWS
            """,
        )
        plt.figure(figsize=(8, 5))
        plt.hist(dist_plot["travel_time_seconds"], bins=80, alpha=0.7, label="actual")
        plt.hist(dist_plot["plan_travel_time_seconds"], bins=80, alpha=0.7, label="scheduled")
        plt.xlabel("Segment travel time, seconds")
        plt.ylabel("Sampled stop events")
        plt.legend()
        plt.tight_layout()
        plt.savefig(PLOT_DIR / "travel_time_distribution.png", dpi=160)
        plt.close()

        route_hour_plot = route_hour.groupby(["route_id", "hour_of_day"], as_index=False)[
            "median_actual_minus_sched_seconds"
        ].median()
        plt.figure(figsize=(9, 5))
        for route_id, group in route_hour_plot.groupby("route_id"):
            plt.plot(group["hour_of_day"], group["median_actual_minus_sched_seconds"], label=str(route_id))
        plt.axhline(0, color="black", linewidth=0.8)
        plt.xlabel("Hour of day")
        plt.ylabel("Median actual - scheduled travel time, seconds")
        plt.legend(ncol=4, fontsize=8)
        plt.tight_layout()
        plt.savefig(PLOT_DIR / "route_hour_delay.png", dpi=160)
        plt.close()
        plots = sorted(p.name for p in PLOT_DIR.glob("*.png"))

    manifest = {
        "data_path": str(DATA_PATH),
        "outputs": sorted(p.name for p in OUTPUT_DIR.glob("*.csv")),
        "plots": plots,
    }
    (OUTPUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plots", action="store_true", help="also create simple PNG plots")
    args = parser.parse_args()
    main(make_plots=args.plots)
