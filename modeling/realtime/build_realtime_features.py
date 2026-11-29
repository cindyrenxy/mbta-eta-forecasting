"""Build leak-safe real-time features (same-trip upstream residuals, departure delay) for every eligible row.

Inputs:
- modeling/data/features.parquet (weeks 2-7, eligible rows, as-of baselines; built by modeling/build_features.py).
- eda/data/bus_events/YYYY-MM-DD.parquet for weeks 2-7 only (2026-08-24..2026-10-04), for the scheduled
  departure at stop k-1. Week 8 is never opened (asserted).
Outputs:
- modeling/data/realtime_features.parquet: one row per eligible row (joins 1:1 to features.parquet on row_id).
- modeling/realtime/outputs/*.csv: leakage audit, coverage by week / route / latency, feature distributions,
  and a sanity signal check on weeks 2-3.

Definitions (see modeling/realtime/README.md):
- Prediction origin t0 = observed departure from stop k-1 (`t0_sec`, seconds after service-date midnight).
- An upstream observation is an eligible row u of the same trip instance (service_date, trip_id, vehicle_label)
  with u.stop_sequence < stop_sequence. Its completion time is its arrival at stop u (u.t0_sec + u.tt), and it is
  available at latency L only if completion + L <= t0. Residual = u.tt - u.baseline_cell (u's own as-of cell
  median, so the residual is relative to the upstream segment's baseline, not the target segment's).
- Departure delay = t0 - scheduled departure at stop k-1 (both on the service-date clock). It assumes that the
  departure event itself triggers the prediction, so it is the same in every latency scenario.
- Event times only: LAMP has no feed / ingest timestamps, so latency is simulated, not measured.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
MODELING_DIR = ROOT.parent
RAW_DIR = MODELING_DIR.parent / "eda" / "data" / "bus_events"
FEATURES_PATH = MODELING_DIR / "data" / "features.parquet"
OUT_PATH = MODELING_DIR / "data" / "realtime_features.parquet"
OUTPUT_DIR = ROOT / "outputs"
WORK_DB = Path.home() / ".cache" / "mbta_realtime_work.duckdb"
DUCKDB_MEMORY_LIMIT = "6GB"

FIRST_DATE = date(2026, 8, 24)  # Monday of week 2 (first week of features.parquet)
LAST_DATE = date(2026, 10, 4)  # Sunday of week 7; week 8 (2026-10-05..10-11) must never be read
WEEKS = list(range(2, 8))
LATENCIES = [0, 60]  # seconds between event completion and availability (0 = ideal, 60 = simulated)
N_RECENT = 3  # number of most recent upstream residuals averaged in up_resid_mean3
SIGNAL_WEEKS = [2, 3]  # sanity signal check uses training weeks of the earliest fold only
N_AUDIT_INSTANCES = 3000  # trip instances recomputed independently with pandas
SEED = 42
INSTANCE_KEY = ["service_date", "trip_id", "vehicle_label"]


# ----------------------------------------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------------------------------------

def raw_files() -> list[str]:
    files = sorted(p for p in RAW_DIR.glob("*.parquet") if FIRST_DATE <= date.fromisoformat(p.stem) <= LAST_DATE)
    assert len(files) == 7 * len(WEEKS), f"expected {7 * len(WEEKS)} daily files, found {len(files)}"
    assert max(date.fromisoformat(Path(f).stem) for f in files) <= LAST_DATE, "week 8 must not be read"
    return [str(p) for p in files]


def create_prev_schedule(con: duckdb.DuckDBPyConnection, raw_relation: str) -> None:
    """Create `prev_sched`: scheduled and observed departure of the previous raw event of each stop event.

    raw_relation: SQL relation with service_date, trip_id, vehicle_label, stop_sequence, plan_stop_departure_sam,
    stop_departure_seconds. The window is the one build_features.py uses for t0 (same partition and order), so
    prev_departure_sec must equal t0_sec on every eligible row (checked in the audit).
    """
    con.execute(
        f"""
        CREATE OR REPLACE TABLE prev_sched AS
        SELECT service_date, trip_id, vehicle_label, stop_sequence,
               LAG(plan_stop_departure_sam) OVER w AS prev_plan_departure_sec,
               LAG(stop_departure_seconds) OVER w AS prev_departure_sec,
               COUNT(*) OVER (PARTITION BY service_date, trip_id, vehicle_label, stop_sequence) AS n_key_rows
        FROM {raw_relation}
        WINDOW w AS (PARTITION BY service_date, trip_id, vehicle_label ORDER BY stop_sequence)
        """
    )


def create_rows(con: duckdb.DuckDBPyConnection, features_relation: str) -> None:
    """Create `rows`: eligible rows with the columns needed here, plus the scheduled departure at stop k-1.

    Requires `prev_sched`. Rows without a raw match keep NULL departure delay (none expected; audited).
    """
    con.execute(
        f"""
        CREATE OR REPLACE TABLE rows AS
        SELECT f.row_id, f.week, f.service_date, f.route_id, f.direction_id, f.trip_id, f.vehicle_label,
               f.stop_sequence, f.t0_sec, f.tt, f.baseline_cell,
               p.prev_plan_departure_sec, p.prev_departure_sec AS raw_prev_departure_sec, p.n_key_rows
        FROM {features_relation} f
        LEFT JOIN prev_sched p USING (service_date, trip_id, vehicle_label, stop_sequence)
        """
    )


# ----------------------------------------------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------------------------------------------

def build_realtime_table(con: duckdb.DuckDBPyConnection, latencies: list[int] = LATENCIES,
                         weeks: list[int] | None = None) -> None:
    """Create `rt` from `rows`: one output row per input row (LEFT JOIN + GROUP BY row_id, so no expansion).

    Candidate observations come from a within-instance join restricted to strictly earlier stop_sequence
    (stop_id is never used, so loops are safe). Each latency then keeps only candidates whose completion time
    + latency <= t0. Trip instances never cross weeks, so weeks are processed one at a time to bound memory.
    """
    if weeks is None:
        weeks = [w for (w,) in con.execute("SELECT DISTINCT week FROM rows ORDER BY week").fetchall()]
    aggregates = []
    for lat in latencies:
        ok = f"FILTER (WHERE o.up_arrival_sec + {lat} <= t.t0_sec)"
        aggregates.append(
            f"""
            COUNT(o.up_seq) {ok} AS up_n_available_lat{lat},
            MAX(o.up_seq) {ok} AS up_obs_stop_sequence_lat{lat},
            arg_max(o.up_arrival_sec, o.up_seq) {ok} AS up_obs_arrival_sec_lat{lat},
            arg_max(o.up_resid, o.up_seq) {ok} AS up_resid_last_lat{lat},
            max_by(o.up_resid, o.up_seq, {N_RECENT}) {ok} AS recent_resid_lat{lat},
            max_by(o.up_arrival_sec, o.up_seq, {N_RECENT}) {ok} AS recent_arrival_lat{lat}"""
        )
    derived = []
    for lat in latencies:
        derived.append(
            f"""
            up_n_available_lat{lat} > 0 AS up_available_lat{lat},
            CASE WHEN up_n_available_lat{lat} > 0 THEN 'available'
                 WHEN up_n_eligible_upstream = 0 THEN 'no_eligible_upstream'
                 ELSE 'not_yet_available' END AS up_status_lat{lat},
            up_resid_last_lat{lat},
            t0_sec - up_obs_arrival_sec_lat{lat} AS up_age_s_lat{lat},
            stop_sequence - up_obs_stop_sequence_lat{lat} AS up_stops_back_lat{lat},
            CASE WHEN up_n_available_lat{lat} > 0 THEN list_avg(recent_resid_lat{lat}) END
              AS up_resid_mean3_lat{lat},
            COALESCE(len(recent_resid_lat{lat}), 0) AS up_n_mean3_lat{lat},
            up_n_available_lat{lat},
            up_obs_stop_sequence_lat{lat}, up_obs_arrival_sec_lat{lat},
            list_max(recent_arrival_lat{lat}) AS up_mean3_max_arrival_sec_lat{lat}"""
        )
    for i, w in enumerate(weeks):
        create = "CREATE OR REPLACE TABLE rt AS" if i == 0 else "INSERT INTO rt"
        con.execute(
            f"""
            {create}
            WITH tgt AS (SELECT * FROM rows WHERE week = {w}),
                 obs AS (SELECT service_date, trip_id, vehicle_label, stop_sequence AS up_seq,
                                t0_sec + tt AS up_arrival_sec, tt - baseline_cell AS up_resid
                         FROM rows WHERE week = {w}),
                 agg AS (
                   SELECT t.row_id, COUNT(o.up_seq) AS up_n_eligible_upstream, {','.join(aggregates)}
                   FROM tgt t
                   LEFT JOIN obs o ON o.service_date = t.service_date AND o.trip_id = t.trip_id
                        AND o.vehicle_label = t.vehicle_label AND o.up_seq < t.stop_sequence
                   GROUP BY t.row_id)
            SELECT t.row_id, t.week, t.service_date, t.route_id, t.direction_id, t.trip_id, t.vehicle_label,
                   t.stop_sequence, t.t0_sec,
                   t.prev_plan_departure_sec,
                   t.t0_sec - t.prev_plan_departure_sec AS dep_delay_s,
                   a.up_n_eligible_upstream, {','.join(derived)}
            FROM tgt t JOIN agg a USING (row_id)
            """
        )


def brute_force_features(rows: pd.DataFrame, latencies: list[int] = LATENCIES) -> pd.DataFrame:
    """Independent pandas/numpy recomputation of the upstream features (used by the audit and the tests).

    rows: DataFrame with row_id, service_date, trip_id, vehicle_label, stop_sequence, t0_sec, tt, baseline_cell,
    and complete trip instances. Returns one row per row_id with the per-latency feature columns.
    """
    out = []
    for _, g in rows.groupby(INSTANCE_KEY, sort=False):
        seq = g["stop_sequence"].to_numpy()
        arrival = (g["t0_sec"] + g["tt"]).to_numpy(dtype=float)
        resid = (g["tt"] - g["baseline_cell"]).to_numpy(dtype=float)
        for i, (row_id, t0) in enumerate(zip(g["row_id"], g["t0_sec"])):
            rec = {"row_id": row_id}
            for lat in latencies:
                idx = np.flatnonzero((seq < seq[i]) & (arrival + lat <= t0))
                idx = idx[np.argsort(-seq[idx])]  # newest (highest stop_sequence) first
                top = idx[:N_RECENT]
                rec |= {
                    f"up_n_available_lat{lat}": len(idx),
                    f"up_resid_last_lat{lat}": resid[idx[0]] if len(idx) else np.nan,
                    f"up_age_s_lat{lat}": t0 - arrival[idx[0]] if len(idx) else np.nan,
                    f"up_stops_back_lat{lat}": seq[i] - seq[idx[0]] if len(idx) else np.nan,
                    f"up_resid_mean3_lat{lat}": resid[top].mean() if len(top) else np.nan,
                    f"up_n_mean3_lat{lat}": len(top),
                }
            out.append(rec)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------
# Leakage audit and checks
# ----------------------------------------------------------------------------------------------------------------

def leakage_audit(con: duckdb.DuckDBPyConnection, latencies: list[int] = LATENCIES,
                  n_instances: int = N_AUDIT_INSTANCES) -> pd.DataFrame:
    """Direct provenance checks of every feature relative to t0 on the full `rt` table, plus an independent
    recomputation on a random sample of trip instances. Returns a check table; every check must pass."""
    one = lambda sql: con.execute(sql).fetchone()[0]  # noqa: E731
    checks = []

    def add(name: str, value, expected, passed: bool) -> None:
        checks.append({"check": name, "value": value, "expected": expected, "passed": bool(passed)})

    n_rows = one("SELECT COUNT(*) FROM rows")
    v = one("SELECT COUNT(*) FROM rt")
    add("output_rows_equal_input_rows", v, n_rows, v == n_rows)
    v = one("SELECT COUNT(*) - COUNT(DISTINCT row_id) FROM rt")
    add("output_row_id_duplicates", v, 0, v == 0)
    v = one("SELECT COUNT(*) FROM rows r ANTI JOIN rt USING (row_id)")
    add("input_rows_missing_from_output", v, 0, v == 0)
    v = one("SELECT COUNT(*) FROM rows WHERE n_key_rows IS DISTINCT FROM 1")
    add("raw_schedule_join_not_one_to_one", v, 0, v == 0)
    v = one("SELECT COUNT(*) FROM rows WHERE raw_prev_departure_sec IS DISTINCT FROM t0_sec")
    add("raw_previous_event_departure_differs_from_t0", v, 0, v == 0)
    v = one("SELECT COUNT(*) FROM rt WHERE dep_delay_s IS DISTINCT FROM t0_sec - prev_plan_departure_sec")
    add("dep_delay_not_t0_minus_scheduled_prev_departure", v, 0, v == 0)
    v = one("SELECT COUNT(*) FROM rt WHERE ABS(dep_delay_s) > 43200")
    add("dep_delay_abs_gt_12h_(day_wrap_symptom)", v, 0, v == 0)
    v = one("""SELECT COUNT(*) FROM (
                 SELECT up_n_eligible_upstream, ROW_NUMBER() OVER (PARTITION BY service_date, trip_id, vehicle_label
                                                                   ORDER BY stop_sequence) - 1 AS n_before
                 FROM rt) WHERE up_n_eligible_upstream <> n_before""")
    add("up_n_eligible_upstream_equals_window_count_of_earlier_rows", v, 0, v == 0)

    for lat in latencies:
        s = f"_lat{lat}"
        avail = f"up_available{s}"
        v = one(f"SELECT COUNT(*) FROM rt WHERE {avail} AND up_obs_arrival_sec{s} + {lat} > t0_sec")
        add(f"lat{lat}: newest observation completed after t0 - latency", v, 0, v == 0)
        v = one(f"SELECT COUNT(*) FROM rt WHERE {avail} AND up_mean3_max_arrival_sec{s} + {lat} > t0_sec")
        add(f"lat{lat}: any mean3 observation completed after t0 - latency", v, 0, v == 0)
        v = one(f"SELECT COUNT(*) FROM rt WHERE {avail} AND up_obs_stop_sequence{s} >= stop_sequence")
        add(f"lat{lat}: observation not strictly upstream (stop_sequence)", v, 0, v == 0)
        v = one(f"SELECT COUNT(*) FROM rt WHERE {avail} AND up_age_s{s} < {lat}")
        add(f"lat{lat}: age below latency", v, 0, v == 0)
        v = one(f"""SELECT COUNT(*) FROM rt WHERE ({avail} AND (up_resid_last{s} IS NULL OR up_age_s{s} IS NULL
                      OR up_resid_mean3{s} IS NULL OR up_n_mean3{s} NOT BETWEEN 1 AND {N_RECENT}))
                    OR (NOT {avail} AND (up_resid_last{s} IS NOT NULL OR up_age_s{s} IS NOT NULL
                      OR up_resid_mean3{s} IS NOT NULL OR up_n_mean3{s} <> 0))""")
        add(f"lat{lat}: availability flag inconsistent with NaN pattern", v, 0, v == 0)
        # Re-join the selected observation to its source row: same instance, exactly one match, same values.
        r = con.execute(
            f"""SELECT COUNT(*) AS n, COALESCE(SUM((o.row_id IS NULL)::INT), 0) AS unmatched,
                       COALESCE(SUM((o.row_id IS NOT NULL AND (o.t0_sec + o.tt <> rt.up_obs_arrival_sec{s}
                            OR o.tt - o.baseline_cell <> rt.up_resid_last{s}))::INT), 0) AS value_mismatch
                FROM rt LEFT JOIN rows o ON o.service_date = rt.service_date AND o.trip_id = rt.trip_id
                     AND o.vehicle_label = rt.vehicle_label AND o.stop_sequence = rt.up_obs_stop_sequence{s}
                WHERE rt.{avail}""").fetchone()
        n_avail = one(f"SELECT COUNT(*) FROM rt WHERE {avail}")
        add(f"lat{lat}: source row re-join count equals available rows", r[0], n_avail, r[0] == n_avail)
        add(f"lat{lat}: source row re-join unmatched", r[1], 0, r[1] == 0)
        add(f"lat{lat}: source row residual/arrival mismatch", r[2], 0, r[2] == 0)
        v = one(f"SELECT COUNT(*) FROM rt WHERE {avail} AND up_obs_arrival_sec{s} + {lat} = t0_sec")
        add(f"lat{lat}: rows exactly on the availability boundary (completion + latency = t0)", v, "info", True)
    if 0 in latencies:
        v = one("SELECT COUNT(*) FROM rt WHERE up_status_lat0 = 'not_yet_available'")
        add("lat0: eligible upstream segment exists but none completed by t0", v, 0, v == 0)
    for lo, hi in zip(latencies, latencies[1:]):
        v = one(f"SELECT COUNT(*) FROM rt WHERE up_n_available_lat{hi} > up_n_available_lat{lo}")
        add(f"lat{hi} availability is a subset of lat{lo}", v, 0, v == 0)

    # Independent recomputation on a random sample of trip instances.
    sample = con.execute(
        f"""SELECT r.row_id, r.service_date, r.trip_id, r.vehicle_label, r.stop_sequence, r.t0_sec, r.tt,
                   r.baseline_cell
            FROM rows r JOIN (SELECT DISTINCT service_date, trip_id, vehicle_label FROM rows
                              USING SAMPLE {n_instances} ROWS (reservoir, {SEED})) USING (service_date, trip_id,
                              vehicle_label)
            ORDER BY r.service_date, r.trip_id, r.vehicle_label, r.stop_sequence""").fetchdf()
    expected = brute_force_features(sample, latencies)
    cols = [c for c in expected.columns if c != "row_id"]
    con.register("audit_ids", expected[["row_id"]])
    got = con.execute(f"SELECT row_id, {', '.join(cols)} FROM rt JOIN audit_ids USING (row_id)").fetchdf()
    con.unregister("audit_ids")
    merged = expected.merge(got, on="row_id", suffixes=("_exp", "_got"))
    max_diff = 0.0
    for c in cols:
        a, b = merged[f"{c}_exp"].astype(float), merged[f"{c}_got"].astype(float)
        if not (a.isna() == b.isna()).all():
            max_diff = np.inf
        max_diff = max(max_diff, float(np.nanmax(np.abs(a - b).to_numpy(), initial=0.0)))
    add(f"independent_pandas_recomputation_{len(merged)}_rows_max_abs_diff", max_diff, 0, max_diff < 1e-9
        and len(merged) == len(expected))
    return pd.DataFrame(checks)


# ----------------------------------------------------------------------------------------------------------------
# Coverage and distribution reports
# ----------------------------------------------------------------------------------------------------------------

def coverage_sql(lat: int, group: str, where: str = "TRUE") -> str:
    """Coverage per group for one latency. All pct_* columns are shares of ALL eligible rows in the group;
    age and stops-back quantiles are over rows with an available observation."""
    s = f"_lat{lat}"
    return f"""
        SELECT {group}, {lat} AS latency_s, COUNT(*) AS rows,
               100 * AVG(up_available{s}::INT) AS pct_up_available,
               100 * AVG(COALESCE(up_stops_back{s} = 1, FALSE)::INT) AS pct_immediate_upstream,
               100 * AVG((up_status{s} = 'no_eligible_upstream')::INT) AS pct_no_eligible_upstream,
               100 * AVG((up_status{s} = 'not_yet_available')::INT) AS pct_not_yet_available,
               100 * AVG((up_n_mean3{s} = {N_RECENT})::INT) AS pct_full_mean3,
               MEDIAN(up_age_s{s}) AS median_age_s, QUANTILE_CONT(up_age_s{s}, 0.9) AS p90_age_s,
               MEDIAN(up_stops_back{s}) AS median_stops_back,
               100 * AVG(COALESCE(up_obs_arrival_sec{s} + {lat} = t0_sec, FALSE)::INT) AS pct_exact_boundary,
               100 * AVG((dep_delay_s IS NOT NULL)::INT) AS pct_dep_delay_available
        FROM rt WHERE {where} GROUP BY ALL"""


def coverage_reports(con: duckdb.DuckDBPyConnection) -> None:
    by_week = pd.concat(
        [con.execute(coverage_sql(lat, "CAST(week AS VARCHAR) AS week")).fetchdf() for lat in LATENCIES]
        + [con.execute(coverage_sql(lat, f"'{label}' AS week", where)).fetchdf() for lat in LATENCIES
           for label, where in [("weeks_2_to_7", "TRUE"), ("weeks_4_to_7", "week >= 4")]]
    ).sort_values(["latency_s", "week"])
    write_csv(by_week, "coverage_by_week.csv")
    by_route = pd.concat([con.execute(coverage_sql(lat, "route_id")).fetchdf() for lat in LATENCIES])
    write_csv(by_route.sort_values(["latency_s", "rows"], ascending=[True, False]), "coverage_by_route.csv")
    status = pd.concat([con.execute(
        f"SELECT CAST(week AS VARCHAR) AS week, {lat} AS latency_s, up_status_lat{lat} AS up_status, COUNT(*) AS rows "
        f"FROM rt GROUP BY ALL").fetchdf() for lat in LATENCIES]).sort_values(["latency_s", "week", "up_status"])
    write_csv(status, "status_by_week.csv")

    qs = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
    rows = []
    feats = [("dep_delay_s", None)] + [(f"{f}_lat{lat}", lat) for lat in LATENCIES
                                       for f in ["up_resid_last", "up_resid_mean3", "up_age_s", "up_stops_back",
                                                 "up_n_available", "up_n_mean3"]]
    for col, lat in feats:
        r = con.execute(f"SELECT COUNT({col}), AVG({col}), QUANTILE_CONT({col}, {qs}) FROM rt").fetchone()
        rows.append({"feature": col, "latency_s": lat, "non_null": r[0], "mean": r[1]}
                    | {f"q{int(q * 100):02d}": v for q, v in zip(qs, r[2])})
    write_csv(pd.DataFrame(rows), "feature_distribution.csv")


def signal_check(con: duckdb.DuckDBPyConnection) -> None:
    """Sanity check only (not feature selection): Spearman correlation between each feature and the target
    residual tt - baseline_cell on SIGNAL_WEEKS, which are training weeks for every rolling-origin fold."""
    weeks = ", ".join(map(str, SIGNAL_WEEKS))
    feats = ["dep_delay_s"] + [f"{f}_lat{lat}" for lat in LATENCIES for f in ["up_resid_last", "up_resid_mean3"]]
    rows = []
    for col in feats:
        r = con.execute(
            f"""SELECT COUNT(*), corr(rx, ry) FROM (
                  SELECT rank() OVER (ORDER BY x) AS rx, rank() OVER (ORDER BY y) AS ry FROM (
                    SELECT rt.{col} AS x, r.tt - r.baseline_cell AS y FROM rt JOIN rows r USING (row_id)
                    WHERE rt.week IN ({weeks}) AND rt.{col} IS NOT NULL))""").fetchone()
        rows.append({"feature": col, "weeks": weeks, "rows": r[0], "spearman_with_target_residual": r[1]})
    write_csv(pd.DataFrame(rows), "signal_check_weeks_2_3.csv")


def write_csv(df: pd.DataFrame, name: str) -> None:
    path = OUTPUT_DIR / name
    df.to_csv(path, index=False, float_format="%.4f")
    print(f"wrote {path.relative_to(MODELING_DIR.parent)} ({len(df)} rows)")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DB.parent.mkdir(parents=True, exist_ok=True)
    WORK_DB.unlink(missing_ok=True)
    con = duckdb.connect(str(WORK_DB))
    con.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}'; SET preserve_insertion_order = false;")
    files = raw_files()
    create_prev_schedule(con, f"read_parquet({files})")
    create_rows(con, f"read_parquet('{FEATURES_PATH}')")
    weeks = [w for (w,) in con.execute("SELECT DISTINCT week FROM rows ORDER BY week").fetchall()]
    assert weeks == WEEKS, f"unexpected weeks in features.parquet: {weeks}"
    build_realtime_table(con, LATENCIES, weeks)
    audit = leakage_audit(con)
    write_csv(audit, "leakage_audit.csv")
    failed = audit.loc[~audit["passed"], "check"].tolist()
    assert not failed, f"leakage audit failed: {failed}"
    coverage_reports(con)
    signal_check(con)
    con.execute(f"COPY (SELECT * FROM rt ORDER BY row_id) TO '{OUT_PATH}' (FORMAT parquet, COMPRESSION zstd)")
    print(f"wrote {OUT_PATH.relative_to(MODELING_DIR.parent)} ({con.execute('SELECT COUNT(*) FROM rt').fetchone()[0]} rows)")
    con.close()
    WORK_DB.unlink()


if __name__ == "__main__":
    main()
