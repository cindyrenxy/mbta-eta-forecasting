"""Segment-level investigation of unusually long travel times (read-only, no rows are removed).

Input: eda/data/bus_events/YYYY-MM-DD.parquet (8-week window).
Output (eda/outputs/outliers/):
- definition_checks.csv: checks that the target and segment definitions hold on eligible rows.
- segment_outlier_stats.csv: per segment n, median, P99, P99.9 and count/share of rows > RATIO x segment median.
- outlier_summary.csv: overall counts and concentration of extreme rows.
- outlier_by_median_bucket.csv: extreme-row share by segment median bucket.
- outlier_by_trip_position.csv: first/last segment of trip and timestamp source, extreme vs other rows.

Assumptions:
- Eligibility is identical to `elig` in eda/build_eda_tables.py (complete day, no shuttle, not first stop,
  observed departure at the previous stop, 0 <= tt <= 7200 s).
- Segment = (route_id, direction_id, previous_stop_id, stop_id), as in the existing EDA.
- Only weeks 1..LAST_WEEK are analyzed: the test week (8) must not drive data-cleaning decisions.
- Median and quantiles use DuckDB MEDIAN / QUANTILE_CONT, as in build_eda_tables.py.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_GLOB = ROOT / "data" / "bus_events" / "*.parquet"
OUTPUT_DIR = ROOT / "outputs" / "outliers"
WORK_DB = Path.home() / ".cache" / "mbta_outlier_work.duckdb"
DUCKDB_MEMORY_LIMIT = "2GB"

WINDOW_START = date(2026, 8, 17)  # Monday of week 1
LAST_WEEK = 7  # weeks 1-6 train + week 7 validation; week 8 (test) excluded
MAX_TRAVEL_TIME_SECONDS = 7200
RATIO = 40  # flag rows with tt > RATIO x segment median
MIN_ROWS_STABLE = 1000  # P99.9 is only reported as stable for segments with at least this many rows
SEG_KEY = "route_id, direction_id, previous_stop_id, stop_id"


def q(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.execute(sql).fetchdf()


def write_csv(df: pd.DataFrame, name: str) -> None:
    path = OUTPUT_DIR / name
    df.to_csv(path, index=False)
    print(f"wrote {path} ({len(df)} rows)")


def build_eligible(con: duckdb.DuckDBPyConnection) -> None:
    """Create `elig` with the same eligibility rule as build_eda_tables.py, plus definition-check columns."""
    con.execute(
        f"""
        CREATE TABLE raw_days AS
        SELECT service_date,
               MAX(stop_arrival_seconds) >= MAX(plan_stop_departure_sam) - 3600 AS is_complete_day
        FROM read_parquet('{DATA_GLOB}') GROUP BY service_date;

        CREATE TABLE ev AS
        SELECT
          (e.service_date - DATE '{WINDOW_START}') // 7 + 1 AS week,
          d.is_complete_day,
          e.route_id, e.direction_id, e.previous_stop_id, e.stop_id,
          e.stop_sequence = 1 OR COALESCE(e.point_type, '') = 'start' AS is_first_stop,
          e.route_id LIKE 'Shuttle%' AS is_shuttle,
          e.travel_time_seconds AS tt,
          e.stop_arrival_seconds AS arrival_sec,
          LAG(e.stop_departure_seconds) OVER w AS prev_departure_sec,
          LAG(e.stop_id) OVER w AS lag_stop_id,
          e.stop_sequence - LAG(e.stop_sequence) OVER w AS seq_step,
          COALESCE(LAG(e.point_type) OVER w = 'start', FALSE) AS is_first_segment,
          COALESCE(e.point_type = 'end', FALSE) AS is_last_segment,
          e.gtfs_arrival_dt IS NOT NULL AS has_gtfs_rt_arrival
        FROM read_parquet('{DATA_GLOB}') e
        JOIN raw_days d USING (service_date)
        WINDOW w AS (PARTITION BY e.service_date, e.trip_id, e.vehicle_label ORDER BY e.stop_sequence);

        CREATE TABLE elig_all AS
        SELECT * FROM ev
        WHERE is_complete_day AND NOT is_first_stop AND NOT is_shuttle
          AND prev_departure_sec IS NOT NULL
          AND tt BETWEEN 0 AND {MAX_TRAVEL_TIME_SECONDS};

        CREATE TABLE elig AS SELECT * FROM elig_all WHERE week <= {LAST_WEEK};
        """
    )


def definition_checks(con: duckdb.DuckDBPyConnection) -> None:
    checks = q(
        con,
        f"""
        SELECT
          (SELECT COUNT(*) FROM elig_all) AS eligible_rows_all_8_weeks,
          COUNT(*) AS eligible_rows_analyzed,
          AVG((tt = arrival_sec - prev_departure_sec)::INT) AS share_tt_eq_arrival_minus_prev_departure,
          AVG((lag_stop_id = previous_stop_id)::INT) AS share_previous_stop_id_eq_lag_stop_id,
          AVG((seq_step = 1)::INT) AS share_consecutive_stop_sequence,
          COUNT(DISTINCT ({SEG_KEY})) AS segments,
          COUNT(DISTINCT (previous_stop_id, stop_id)) AS physical_stop_pairs
        FROM elig
        """,
    )
    pairs = q(
        con,
        f"""
        WITH p AS (
          SELECT previous_stop_id, stop_id, COUNT(DISTINCT ({SEG_KEY})) AS n_seg, COUNT(*) AS n
          FROM elig GROUP BY ALL
        )
        SELECT SUM((n_seg > 1)::INT) AS stop_pairs_with_multiple_segments,
               MAX(n_seg) AS max_segments_per_stop_pair,
               SUM(CASE WHEN n_seg > 1 THEN n ELSE 0 END) / SUM(n) AS row_share_on_shared_stop_pairs
        FROM p
        """,
    )
    write_csv(pd.concat([checks, pairs], axis=1), "definition_checks.csv")


def segment_stats(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    con.execute(
        f"""
        CREATE TABLE seg AS
        WITH s AS (
          SELECT {SEG_KEY}, COUNT(*) AS n, MEDIAN(tt) AS median_tt,
                 QUANTILE_CONT(tt, 0.99) AS p99_tt, QUANTILE_CONT(tt, 0.999) AS p999_tt, MAX(tt) AS max_tt
          FROM elig GROUP BY ALL
        )
        SELECT s.*,
               s.median_tt > 0 AS ratio_defined,
               s.n >= {MIN_ROWS_STABLE} AS n_ge_{MIN_ROWS_STABLE},
               -- Ratio is undefined for zero-median segments: n_extreme stays NULL (reported, not dropped).
               SUM(CASE WHEN s.median_tt > 0 THEN (e.tt > {RATIO} * s.median_tt)::INT END) AS n_extreme
        FROM s JOIN elig e USING (route_id, direction_id, previous_stop_id, stop_id)
        GROUP BY s.route_id, s.direction_id, s.previous_stop_id, s.stop_id,
                 s.n, s.median_tt, s.p99_tt, s.p999_tt, s.max_tt
        """
    )
    seg = q(con, "SELECT * FROM seg")
    seg["pct_extreme"] = 100 * seg["n_extreme"] / seg["n"]
    seg.insert(0, "segment_id", seg[["route_id", "direction_id", "previous_stop_id", "stop_id"]]
               .astype(str).agg("|".join, axis=1))
    seg = seg.sort_values("p99_tt", ascending=False)
    write_csv(seg, "segment_outlier_stats.csv")
    return seg


def summaries(con: duckdb.DuckDBPyConnection, seg: pd.DataFrame) -> None:
    defined = seg[seg["ratio_defined"]]
    overall = q(
        con,
        """
        SELECT COUNT(*) AS rows, MEDIAN(tt) AS median_tt,
               QUANTILE_CONT(tt, 0.99) AS p99_tt, QUANTILE_CONT(tt, 0.999) AS p999_tt
        FROM elig
        """,
    )
    total_extreme = defined["n_extreme"].sum()
    # Concentration: how many segments hold 50% / 80% of all extreme rows.
    cum = defined["n_extreme"].sort_values(ascending=False).cumsum() / total_extreme
    big = seg["n"] >= MIN_ROWS_STABLE
    summary = {
        "weeks_analyzed": f"1-{LAST_WEEK}",
        "eligible_rows": int(overall["rows"][0]),
        "segments": len(seg),
        "segments_n_ge_1000": int(big.sum()),
        "rows_in_segments_n_ge_1000": int(seg.loc[big, "n"].sum()),
        "overall_median_tt": overall["median_tt"][0],
        "overall_p99_tt": overall["p99_tt"][0],
        "overall_p999_tt": overall["p999_tt"][0],
        "zero_median_segments": int((~seg["ratio_defined"]).sum()),
        "rows_in_zero_median_segments": int(seg.loc[~seg["ratio_defined"], "n"].sum()),
        "rows_extreme": int(total_extreme),
        "pct_rows_extreme_of_ratio_defined": 100 * total_extreme / defined["n"].sum(),
        "segments_with_any_extreme": int((defined["n_extreme"] > 0).sum()),
        "segments_n_ge_1000_with_any_extreme": int(((defined["n_extreme"] > 0) & (defined["n"] >= MIN_ROWS_STABLE)).sum()),
        "rows_extreme_in_segments_n_ge_1000": int(defined.loc[defined["n"] >= MIN_ROWS_STABLE, "n_extreme"].sum()),
        "segments_holding_50pct_of_extreme": int((cum < 0.5).sum() + 1),
        "segments_holding_80pct_of_extreme": int((cum < 0.8).sum() + 1),
        "extreme_share_top10_segments": cum.iloc[min(9, len(cum) - 1)],
    }
    write_csv(pd.DataFrame([summary]).T.reset_index().set_axis(["metric", "value"], axis=1), "outlier_summary.csv")

    by_bucket = q(
        con,
        f"""
        SELECT
          CASE WHEN s.median_tt < 5 THEN '1: (0,5)' WHEN s.median_tt < 10 THEN '2: [5,10)'
               WHEN s.median_tt < 20 THEN '3: [10,20)' WHEN s.median_tt < 60 THEN '4: [20,60)'
               ELSE '5: 60+' END AS segment_median_bucket_s,
          COUNT(DISTINCT ({SEG_KEY})) AS segments,
          COUNT(*) AS rows,
          SUM((e.tt > {RATIO} * s.median_tt)::INT) AS rows_extreme,
          100 * AVG((e.tt > {RATIO} * s.median_tt)::INT) AS pct_extreme,
          MIN(CASE WHEN e.tt > {RATIO} * s.median_tt THEN e.tt END) AS min_extreme_tt,
          MEDIAN(CASE WHEN e.tt > {RATIO} * s.median_tt THEN e.tt END) AS median_extreme_tt
        FROM elig e JOIN seg s USING (route_id, direction_id, previous_stop_id, stop_id)
        WHERE s.median_tt > 0
        GROUP BY 1 ORDER BY 1
        """,
    )
    write_csv(by_bucket, "outlier_by_median_bucket.csv")

    by_position = q(
        con,
        f"""
        SELECT e.tt > {RATIO} * s.median_tt AS is_extreme,
               COUNT(*) AS rows,
               AVG(e.is_first_segment::INT) AS share_first_segment,
               AVG(e.is_last_segment::INT) AS share_last_segment,
               AVG((e.is_first_segment OR e.is_last_segment)::INT) AS share_first_or_last_segment,
               AVG(e.has_gtfs_rt_arrival::INT) AS share_gtfs_rt_arrival,
               MEDIAN(e.tt) AS median_tt
        FROM elig e JOIN seg s USING (route_id, direction_id, previous_stop_id, stop_id)
        WHERE s.median_tt > 0
        GROUP BY 1 ORDER BY 1
        """,
    )
    write_csv(by_position, "outlier_by_trip_position.csv")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DB.parent.mkdir(parents=True, exist_ok=True)
    WORK_DB.unlink(missing_ok=True)
    con = duckdb.connect(str(WORK_DB))
    con.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}'; SET preserve_insertion_order = false;")
    build_eligible(con)
    definition_checks(con)
    seg = segment_stats(con)
    summaries(con, seg)
    con.close()
    WORK_DB.unlink()


if __name__ == "__main__":
    main()
