"""Offline multi-stop ETA evaluation of the static segment models (Baseline B and LightGBM), weeks 4-7.

Run from the repository root:
    uv run python modeling/eta_evaluation/eta_evaluation.py      (DuckDB, a few minutes, no model training)
Tests (synthetic data only):
    uv run python -m unittest discover -s modeling/eta_evaluation -v

Prediction task. At t0 = observed departure of a bus from stop i (trip instance = service_date, trip_id,
vehicle_label; positions ordered by stop_sequence), predict its arrival at the stop h positions later,
h in HORIZONS. Actual time-to-arrival (TTA) = arrival(i+h) - departure(i). Predicted TTA =
sum of the h stored segment predictions (i -> i+1, ..., i+h-1 -> i+h) + sum of historical median dwell at the
h-1 intermediate stops. Dwell at the destination is excluded (we predict its arrival). Because
segment target = arrival(k) - departure(k-1) and dwell(k) = departure(k) - arrival(k), the actual TTA equals
sum(segment targets) + sum(intermediate dwells) exactly (telescoping); this is asserted.

Inputs (read only, never modified):
- eda/data/bus_events/YYYY-MM-DD.parquet up to 2026-10-04 (weeks 1-7): trip structure, observed times,
  dwell history. Week 8 (2026-10-05..10-11) is never opened.
- modeling/data/features.parquet + modeling/data/predictions/week{4..7}.parquet: Baseline B (`baseline_cell`)
  and LightGBM residual on B (`lgbm_resid_cell`) predictions for every eligible segment of weeks 4-7.
- modeling/train_models.py (parsed, not imported) for the model feature list.
- modeling/error_analysis/outputs/feasibility_eta.csv for the coverage cross-check.
Outputs: modeling/eta_evaluation/outputs/*.csv (see REPORT.md).

Prediction-time validity:
- Segment predictions use schedule, calendar and weekly as-of history only (checked in `feature_timing_checks`),
  so the stored prediction for a downstream segment equals what the model would output at the origin t0.
- Dwell estimates for evaluation week w use observed dwell from weeks < w only (same weekly as-of rule as
  Baseline B). Terminal stops (instance first / last stop, point_type start / end) never enter dwell history.
- Only complete windows are scored: all h segments eligible (implies observed departure at the origin, observed
  arrival at the destination and observed arrival/departure at every intermediate stop). Windows are never
  bridged across a missing segment and never cross a trip-instance boundary. Lost windows are counted by reason.
  Scoring complete windows only conditions on observability (a retrospective selection); coverage is reported.
"""

from __future__ import annotations

import ast
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
MODELING_DIR = ROOT.parent
RAW_DIR = MODELING_DIR.parent / "eda" / "data" / "bus_events"
FEATURES_PATH = MODELING_DIR / "data" / "features.parquet"
PRED_DIR = MODELING_DIR / "data" / "predictions"
TRAIN_MODELS_PATH = MODELING_DIR / "train_models.py"
FEASIBILITY_PATH = MODELING_DIR / "error_analysis" / "outputs" / "feasibility_eta.csv"
SEGMENT_METRICS_PATH = MODELING_DIR / "error_analysis" / "outputs" / "overall_metrics.csv"
OUTPUT_DIR = ROOT / "outputs"
DUCKDB_MEMORY_LIMIT = "10GB"
DUCKDB_TEMP_DIR = Path.home() / ".cache" / "mbta_eta_eval_tmp"

WINDOW_START = date(2026, 8, 17)  # Monday of week 1
LAST_DATE = date(2026, 10, 4)  # last day of week 7; week 8 (test) is never read
EVAL_WEEKS = [4, 5, 6, 7]
HORIZONS = [1, 3, 5, 10]
# Stored segment prediction columns (modeling/data/predictions) used for the two ETA predictors.
SEGMENT_MODELS = {"baseline_b": "baseline_cell", "lgbm": "lgbm_resid_cell"}
EXPECTED_EVAL_SEGMENTS = 8_360_466  # eligible rows, weeks 4-7 (modeling/error_analysis/outputs)
MIN_DWELL_CELL_ROWS = 10  # route x direction x stop x day type x period cell used only with this many rows
TTA_BIN_EDGES_MIN = [2, 5, 10, 20]  # time-to-arrival bins in minutes
BOOTSTRAP_REPS, SEED = 10_000, 42

# Features the stored predictions were built from, and why each is known before the trip starts.
STATIC_FEATURES = {
    "route_id": "route", "direction_id": "route", "stop_sequence": "schedule", "is_timepoint": "schedule",
    "plan_tt": "schedule", "minute_of_day": "scheduled departure time", "dow": "calendar",
    "day_type": "calendar", "time_period": "scheduled departure hour", "is_holiday": "calendar",
    "baseline_seg": "as-of history (weeks < w)", "baseline_cell": "as-of history (weeks < w)",
    "seg_p90_hist": "as-of history (weeks < w)", "seg_n_hist": "as-of history (weeks < w)",
    "cell_n_hist": "as-of history (weeks < w)",
}
HISTORY_FEATURES = ["seg_median_hist", "seg_p90_hist", "seg_n_hist", "cell_n_hist", "baseline_seg",
                    "baseline_cell"]
OBSERVED_TIME_COLUMNS = {"t0_sec", "tt", "arrival_sec", "departure_sec", "prev_departure_sec"}
REASONS = ["0_complete", "1_ambiguous_duplicate_stop_sequence", "2_stop_chain_break",
           "3_origin_departure_unobserved", "4_destination_arrival_unobserved", "5_intermediate_stop_unobserved",
           "6_segment_not_eligible", "7_dwell_estimate_missing"]

PERIOD_MACRO = """CREATE OR REPLACE MACRO period(h) AS CASE
  WHEN h BETWEEN 7 AND 9 THEN '2_am_peak' WHEN h BETWEEN 10 AND 15 THEN '3_midday'
  WHEN h BETWEEN 16 AND 18 THEN '4_pm_peak' WHEN h BETWEEN 19 AND 21 THEN '5_evening'
  WHEN h BETWEEN 3 AND 6 THEN '1_early' ELSE '6_night' END"""  # same as modeling/build_features.py


# ----------------------------------------------------------------------------------------------------------------
# Loading (real data only)
# ----------------------------------------------------------------------------------------------------------------

def raw_files() -> list[str]:
    files = sorted(p for p in RAW_DIR.glob("*.parquet") if date.fromisoformat(p.stem) <= LAST_DATE)
    assert len(files) == (LAST_DATE - WINDOW_START).days + 1, "expected one file per day of weeks 1-7"
    assert max(date.fromisoformat(p.stem) for p in files) <= LAST_DATE
    return [str(p) for p in files]


def load_events(con: duckdb.DuckDBPyConnection) -> None:
    """Table `events`: non-shuttle stop events on complete service days, weeks 1-7 (narrow columns).

    Same day completeness, week, day type and period definitions as modeling/build_features.py.
    """
    files = raw_files()
    con.execute(PERIOD_MACRO)
    con.execute(f"""
        CREATE TABLE events AS
        WITH days AS (SELECT service_date, MAX(stop_arrival_seconds) >= MAX(plan_stop_departure_sam) - 3600 AS ok
                      FROM read_parquet({files}) GROUP BY service_date)
        SELECT e.service_date, (e.service_date - DATE '{WINDOW_START}') // 7 + 1 AS week,
               CASE WHEN dayofweek(e.service_date) = 0 THEN 'Sunday'
                    WHEN dayofweek(e.service_date) = 6 THEN 'Saturday' ELSE 'Weekday' END AS day_type,
               period(CAST(FLOOR(e.plan_stop_departure_sam / 3600) AS INTEGER) % 24) AS time_period,
               e.route_id, e.direction_id, e.trip_id, e.vehicle_label, e.stop_sequence, e.stop_id,
               e.previous_stop_id, e.point_type, e.timepoint_id IS NOT NULL AS is_timepoint,
               e.plan_stop_departure_sam AS plan_departure_sec,
               e.stop_arrival_seconds AS arrival_sec, e.stop_departure_seconds AS departure_sec
        FROM read_parquet({files}) e JOIN days d USING (service_date)
        WHERE d.ok AND e.route_id NOT LIKE 'Shuttle%'""")


def load_segments(con: duckdb.DuckDBPyConnection) -> None:
    """Table `segments`: eligible segments of the evaluation weeks with target and stored predictions."""
    pred_files = [str(PRED_DIR / f"week{w}.parquet") for w in EVAL_WEEKS]
    cols = ", ".join(f"{src} AS seg_{name}" for name, src in SEGMENT_MODELS.items())
    con.execute(f"""
        CREATE TABLE segments AS
        SELECT f.service_date, f.week, f.trip_id, f.vehicle_label, f.stop_sequence, f.tt, {cols}
        FROM read_parquet('{FEATURES_PATH}') f
        JOIN read_parquet({pred_files}, union_by_name = true) p USING (row_id)
        WHERE f.week BETWEEN {min(EVAL_WEEKS)} AND {max(EVAL_WEEKS)}""")


# ----------------------------------------------------------------------------------------------------------------
# Core logic (also exercised by the synthetic tests)
# ----------------------------------------------------------------------------------------------------------------

def build_dwell_stats(con: duckdb.DuckDBPyConnection, asof_weeks: list[int]) -> None:
    """Historical dwell estimator: as-of medians of observed intermediate dwell, one set per as-of week.

    Input `events`. Output tables `dwell_obs` (all observed intermediate dwells) and `dwell_stats`
    (week, level, key columns, median, n) where statistics for as-of week w use dwell from weeks < w only.
    Intermediate = strictly between the first and last stop_sequence of the trip instance, so terminal layover
    (point_type 'start') and the zero dwell at trip end never enter. Dwell = departure - arrival (observed
    together on every row); no caps (medians are robust), anomalies are reported separately.
    Lookup order (`dwell_estimate_sql`): route x direction x stop x day type x period (>= MIN_DWELL_CELL_ROWS)
    -> route x direction x stop -> stop (any route) -> timepoint class -> missing.
    """
    con.execute("""
        CREATE OR REPLACE TABLE dwell_obs AS
        WITH x AS (SELECT *, MIN(stop_sequence) OVER inst AS mn, MAX(stop_sequence) OVER inst AS mx,
                          COUNT(*) OVER (PARTITION BY service_date, trip_id, vehicle_label, stop_sequence) AS n_key
                   FROM events WINDOW inst AS (PARTITION BY service_date, trip_id, vehicle_label))
        SELECT week, day_type, time_period, route_id, direction_id, stop_id, is_timepoint,
               departure_sec - arrival_sec AS dwell
        FROM x WHERE stop_sequence > mn AND stop_sequence < mx AND n_key = 1
          AND arrival_sec IS NOT NULL AND departure_sec IS NOT NULL""")
    levels = {
        "1_cell": "route_id, direction_id, stop_id, day_type, time_period",
        "2_route_stop": "route_id, direction_id, stop_id",
        "3_stop": "stop_id",
        "4_timepoint_class": "is_timepoint",
    }
    con.execute("""CREATE OR REPLACE TABLE dwell_stats (week INTEGER, level VARCHAR, route_id VARCHAR,
                   direction_id TINYINT, stop_id VARCHAR, day_type VARCHAR, time_period VARCHAR, is_timepoint BOOLEAN,
                   median DOUBLE, n BIGINT)""")
    for w in asof_weeks:
        for level, keys in levels.items():
            con.execute(f"""INSERT INTO dwell_stats BY NAME
                            SELECT {w} AS week, '{level}' AS level, {keys}, MEDIAN(dwell) AS median, COUNT(*) AS n
                            FROM dwell_obs WHERE week < {w} GROUP BY {keys}""")


def build_stops(con: duckdb.DuckDBPyConnection, eval_weeks: list[int]) -> None:
    """Table `stops`: one row per (trip instance, stop_sequence) in the evaluation weeks.

    Inputs `events`, `segments` (eligible segments ending at this stop, with stored predictions) and
    `dwell_stats`. Duplicated (service_date, trip_id, vehicle_label, stop_sequence) keys are collapsed to one
    row flagged `n_rows > 1` (ambiguous; windows touching them are rejected). `chain_ok` checks that this stop's
    scheduled previous stop is the stop at the previous position, i.e. no stop is missing between them.
    """
    seg_cols = ", ".join(f"s.seg_{m}" for m in SEGMENT_MODELS)
    weeks = ", ".join(str(w) for w in eval_weeks)

    def lookup(alias: str, level: str, keys: list[str]) -> str:
        on = " AND ".join(f"{alias}.{k} = k.{k}" for k in ["week", *keys])
        return f"LEFT JOIN (SELECT * FROM dwell_stats WHERE level = '{level}') {alias} ON {on}"

    con.execute(f"""
        CREATE OR REPLACE TABLE stops AS
        WITH k AS (
          SELECT service_date, trip_id, vehicle_label, stop_sequence, COUNT(*) AS n_rows,
                 ANY_VALUE(week) AS week, ANY_VALUE(day_type) AS day_type, ANY_VALUE(time_period) AS time_period,
                 ANY_VALUE(route_id) AS route_id, ANY_VALUE(direction_id) AS direction_id,
                 ANY_VALUE(stop_id) AS stop_id, ANY_VALUE(previous_stop_id) AS previous_stop_id,
                 ANY_VALUE(is_timepoint) AS is_timepoint, ANY_VALUE(plan_departure_sec) AS plan_departure_sec,
                 ANY_VALUE(arrival_sec) AS arrival_sec, ANY_VALUE(departure_sec) AS departure_sec
          FROM events WHERE week IN ({weeks}) GROUP BY service_date, trip_id, vehicle_label, stop_sequence)
        SELECT k.*,
               ROW_NUMBER() OVER inst AS pos, COUNT(*) OVER (PARTITION BY k.service_date, k.trip_id, k.vehicle_label)
                 AS n_pos,
               COALESCE(k.previous_stop_id = LAG(k.stop_id) OVER inst, FALSE) AS chain_ok,
               s.stop_sequence IS NOT NULL AS seg_eligible, s.tt, {seg_cols},
               k.departure_sec - k.arrival_sec AS dwell_actual,
               COALESCE(CASE WHEN c.n >= {MIN_DWELL_CELL_ROWS} THEN c.median END, rs.median, st.median, tc.median)
                 AS dwell_hat,
               CASE WHEN c.n >= {MIN_DWELL_CELL_ROWS} THEN '1_cell' WHEN rs.median IS NOT NULL THEN '2_route_stop'
                    WHEN st.median IS NOT NULL THEN '3_stop' WHEN tc.median IS NOT NULL THEN '4_timepoint_class'
                    ELSE '5_missing' END AS dwell_level
        FROM k
        LEFT JOIN segments s USING (service_date, trip_id, vehicle_label, stop_sequence)
        {lookup('c', '1_cell', ['route_id', 'direction_id', 'stop_id', 'day_type', 'time_period'])}
        {lookup('rs', '2_route_stop', ['route_id', 'direction_id', 'stop_id'])}
        {lookup('st', '3_stop', ['stop_id'])}
        {lookup('tc', '4_timepoint_class', ['is_timepoint'])}
        WINDOW inst AS (PARTITION BY k.service_date, k.trip_id, k.vehicle_label ORDER BY k.stop_sequence)""")


def build_windows(con: duckdb.DuckDBPyConnection, horizons: list[int]) -> None:
    """Table `windows`: every candidate (origin position i, horizon h) whose position i+h exists in the same
    trip instance, with its first failing reason, non-exclusive failure flags and, for complete windows,
    actual and predicted TTA components. Error convention: prediction - actual.
    """
    con.execute("DROP TABLE IF EXISTS windows")
    for h in horizons:
        seg = f"ROWS BETWEEN 1 FOLLOWING AND {h} FOLLOWING"  # segments i -> i+1, ..., i+h-1 -> i+h
        inter = f"ROWS BETWEEN 1 FOLLOWING AND {h - 1} FOLLOWING"  # intermediate stops i+1 .. i+h-1
        frame = lambda agg: f"COALESCE({agg} OVER (inst {inter}), 0)" if h > 1 else "0"  # noqa: E731
        model_cols = ",\n".join(
            f"SUM(seg_{m}) OVER (inst {seg}) AS seg_sum_{m}, "
            f"SUM(ABS(seg_{m} - tt)) OVER (inst {seg}) AS seg_abs_err_sum_{m}, "
            f"SUM((seg_{m} - tt) ^ 2) OVER (inst {seg}) AS seg_sq_err_sum_{m}" for m in SEGMENT_MODELS)
        create = "CREATE TABLE windows AS" if h == horizons[0] else "INSERT INTO windows BY NAME"
        con.execute(f"""
            {create}
            WITH w AS (
              SELECT {h} AS h, service_date, week, day_type, time_period, trip_id, vehicle_label, route_id,
                     direction_id, stop_sequence AS origin_seq, stop_id AS origin_stop_id,
                     departure_sec AS t0_sec, plan_departure_sec AS origin_plan_sec,
                     LEAD(stop_sequence, {h}) OVER inst AS dest_seq, LEAD(stop_id, {h}) OVER inst AS dest_stop_id,
                     LEAD(arrival_sec, {h}) OVER inst AS dest_arrival_sec,
                     LEAD(plan_departure_sec, {h}) OVER inst AS dest_plan_sec,
                     SUM((n_rows > 1)::INT) OVER (inst ROWS BETWEEN CURRENT ROW AND {h} FOLLOWING) AS n_dup,
                     SUM((NOT chain_ok)::INT) OVER (inst {seg}) AS n_chain_break,
                     {frame('SUM((arrival_sec IS NULL OR departure_sec IS NULL)::INT)')} AS n_inter_unobserved,
                     SUM(seg_eligible::INT) OVER (inst {seg}) AS n_seg_eligible,
                     {frame('COUNT(dwell_hat)')} AS n_dwell_hat,
                     SUM(tt) OVER (inst {seg}) AS tt_sum,
                     {model_cols},
                     {frame('SUM(dwell_hat)')} AS dwell_hat_sum,
                     {frame('SUM(dwell_actual)')} AS dwell_actual_sum
              FROM stops
              WINDOW inst AS (PARTITION BY service_date, trip_id, vehicle_label ORDER BY pos))
            SELECT *,
                   CASE WHEN n_dup > 0 THEN '{REASONS[1]}' WHEN n_chain_break > 0 THEN '{REASONS[2]}'
                        WHEN t0_sec IS NULL THEN '{REASONS[3]}' WHEN dest_arrival_sec IS NULL THEN '{REASONS[4]}'
                        WHEN n_inter_unobserved > 0 THEN '{REASONS[5]}' WHEN n_seg_eligible < h THEN '{REASONS[6]}'
                        WHEN n_dwell_hat < h - 1 THEN '{REASONS[7]}' ELSE '{REASONS[0]}' END AS reason,
                   dest_arrival_sec - t0_sec AS actual_tta,
                   dest_plan_sec - origin_plan_sec AS pred_tta_schedule,
                   {", ".join(f"seg_sum_{m} + dwell_hat_sum AS pred_tta_{m}" for m in SEGMENT_MODELS)},
                   {", ".join(f"seg_sum_{m} + dwell_actual_sum AS oracle_dwell_tta_{m}" for m in SEGMENT_MODELS)}
            FROM w WHERE dest_seq IS NOT NULL""")
    con.execute("CREATE OR REPLACE VIEW complete AS SELECT * FROM windows WHERE reason = '0_complete'")


# ----------------------------------------------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------------------------------------------

def q(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.execute(sql).fetchdf()


def one(con: duckdb.DuckDBPyConnection, sql: str):
    return con.execute(sql).fetchone()[0]


def model_feature_list() -> list[str]:
    """CATEGORICAL + NUMERIC from train_models.py, parsed without importing (importing loads LightGBM)."""
    tree = ast.parse(TRAIN_MODELS_PATH.read_text())
    values = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
              for t in n.targets if isinstance(t, ast.Name) and t.id in ("CATEGORICAL", "NUMERIC")}
    return values["CATEGORICAL"] + values["NUMERIC"]


def feature_timing_checks(con: duckdb.DuckDBPyConnection) -> list[dict]:
    """Downstream segment features must not depend on actual event times (Part A)."""
    feats = model_feature_list()
    checks = [
        check("model features are all in the static/as-of list", ", ".join(sorted(set(feats) - set(STATIC_FEATURES)))
              or "none outside", "none outside", set(feats) <= set(STATIC_FEATURES)),
        check("model features overlapping observed-time columns", len(set(feats) & OBSERVED_TIME_COLUMNS), 0,
              not set(feats) & OBSERVED_TIME_COLUMNS),
    ]
    f = f"read_parquet('{FEATURES_PATH}')"
    weeks = f"week BETWEEN {min(EVAL_WEEKS)} AND {max(EVAL_WEEKS)}"
    v = one(con, f"""SELECT COUNT(*) FROM {f} WHERE {weeks} AND (minute_of_day <> (plan_departure_sec / 60) % 1440
                     OR hour <> CAST(FLOOR(plan_departure_sec / 3600) AS INTEGER) % 24 OR time_period <> period(hour))""")
    checks.append(check("rows where minute_of_day / hour / time_period differ from the scheduled departure", v, 0,
                        v == 0))
    v = one(con, f"""SELECT COUNT(*) FROM {f} x JOIN stops s USING (service_date, trip_id, vehicle_label, stop_sequence)
                     WHERE x.{weeks} AND x.plan_departure_sec IS DISTINCT FROM s.plan_departure_sec""")
    checks.append(check("rows where feature plan_departure_sec differs from the raw schedule", v, 0, v == 0))
    distinct = ", ".join(f"COUNT(DISTINCT {c}) > 1 AS {c}" for c in HISTORY_FEATURES)
    varying = q(con, f"""SELECT {", ".join(f"SUM({c}::INT) AS {c}" for c in HISTORY_FEATURES)} FROM (
                         SELECT {distinct} FROM {f} WHERE {weeks}
                         GROUP BY week, route_id, direction_id, previous_stop_id, stop_id, day_type, time_period, hour)""")
    for c in HISTORY_FEATURES:
        v = int(varying[c].iloc[0])
        checks.append(check(f"{c}: groups (week x segment x day type x period x hour) with > 1 value", v, 0, v == 0))
    return checks


def check(name: str, value, expected, passed: bool) -> dict:
    return {"check": name, "value": value, "expected": expected, "passed": bool(passed)}


def data_checks(con: duckdb.DuckDBPyConnection) -> list[dict]:
    checks = [check("max service_date read", str(one(con, "SELECT MAX(service_date) FROM events")), str(LAST_DATE),
                    one(con, "SELECT MAX(service_date) FROM events") <= LAST_DATE)]
    n = one(con, "SELECT COUNT(*) FROM segments")
    checks.append(check("eligible evaluation segments with stored predictions", n, EXPECTED_EVAL_SEGMENTS,
                        n == EXPECTED_EVAL_SEGMENTS))
    v = one(con, "SELECT COUNT(*) - COUNT(DISTINCT (service_date, trip_id, vehicle_label, stop_sequence)) FROM segments")
    checks.append(check("duplicate segment keys (service_date, trip_id, vehicle_label, stop_sequence)", v, 0, v == 0))
    nulls = " OR ".join(f"seg_{m} IS NULL" for m in SEGMENT_MODELS)
    v = one(con, f"SELECT COUNT(*) FROM segments WHERE {nulls}")
    checks.append(check("segments with a missing stored prediction", v, 0, v == 0))
    v = one(con, "SELECT COUNT(*) FROM segments s ANTI JOIN stops USING (service_date, trip_id, vehicle_label, "
                 "stop_sequence)")
    checks.append(check("segments not matched to a stop event", v, 0, v == 0))
    v = one(con, "SELECT COUNT(*) FROM stops WHERE seg_eligible AND n_rows > 1")
    checks.append(check("eligible segments on duplicated stop keys", v, 0, v == 0))
    v = one(con, "SELECT COUNT(*) FROM complete WHERE tt_sum + dwell_actual_sum <> actual_tta")
    checks.append(check("complete windows where segment targets + intermediate dwell != actual TTA", v, 0, v == 0))
    nulls = " OR ".join(f"pred_tta_{m} IS NULL" for m in SEGMENT_MODELS)
    v = one(con, f"SELECT COUNT(*) FROM complete WHERE {nulls} OR actual_tta IS NULL")
    checks.append(check("complete windows with a missing prediction or actual", v, 0, v == 0))
    v = one(con, "SELECT COUNT(*) FROM complete WHERE actual_tta < 0")
    checks.append(check("complete windows with negative actual TTA", v, 0, v == 0))
    v = one(con, "SELECT COUNT(*) FROM windows WHERE dest_seq <= origin_seq")
    checks.append(check("windows whose destination is not after the origin", v, 0, v == 0))
    # h = 1 windows are exactly the eligible segments, so they must reproduce the segment-level evaluation.
    seg = pd.read_csv(SEGMENT_METRICS_PATH).query("scope == 'weeks_4_7_pooled'").drop_duplicates("model")
    for m, src in SEGMENT_MODELS.items():
        v = one(con, f"SELECT AVG(ABS(pred_tta_{m} - actual_tta)) FROM complete WHERE h = 1")
        expected = float(seg.loc[seg.model == src, "mae"].iloc[0])
        checks.append(check(f"h=1 MAE of {m} equals error_analysis weeks 4-7 pooled MAE of {src}", round(v, 4),
                            expected, abs(v - expected) < 1e-4))
    v = one(con, "SELECT MAX(week) FROM dwell_obs")
    checks.append(check("max week in dwell history", v, max(EVAL_WEEKS), v <= max(EVAL_WEEKS)))
    return checks


# ----------------------------------------------------------------------------------------------------------------
# Coverage, metrics, bias
# ----------------------------------------------------------------------------------------------------------------

def coverage(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame]:
    cov = q(con, """
        SELECT h, COUNT(*) AS candidate_windows, SUM((t0_sec IS NOT NULL)::INT) AS origin_departure_observed,
               SUM((reason = '0_complete')::INT) AS complete_windows,
               COUNT(DISTINCT CASE WHEN reason = '0_complete' THEN (service_date, trip_id, vehicle_label) END)
                 AS complete_trip_instances,
               COUNT(DISTINCT CASE WHEN reason = '0_complete' THEN (service_date, trip_id) END) AS complete_trips,
               COUNT(DISTINCT (service_date, trip_id, vehicle_label)) AS candidate_trip_instances
        FROM windows GROUP BY h ORDER BY h""")
    cov["pct_of_candidates"] = 100 * cov.complete_windows / cov.candidate_windows
    cov["pct_of_observed_origins"] = 100 * cov.complete_windows / cov.origin_departure_observed
    feas = pd.read_csv(FEASIBILITY_PATH)
    for col, label in [("feasibility_pct_of_candidates", "of origins with >= h stops ahead"),
                       ("feasibility_pct_of_observed_origins", "of origins with observed departure")]:
        cov[col] = [float(feas.loc[feas.check == f"h={h}: complete windows, % {label}", "value"].iloc[0])
                    for h in cov.h]
    flags = {
        REASONS[1]: "n_dup > 0", REASONS[2]: "n_chain_break > 0", REASONS[3]: "t0_sec IS NULL",
        REASONS[4]: "dest_arrival_sec IS NULL", REASONS[5]: "n_inter_unobserved > 0",
        REASONS[6]: "n_seg_eligible < h", REASONS[7]: "n_dwell_hat < h - 1",
    }
    any_cols = ", ".join(f"SUM(({cond})::INT) AS \"{r}\"" for r, cond in flags.items())
    first = q(con, "SELECT h, reason, COUNT(*) AS first_failing_windows FROM windows GROUP BY ALL")
    anyf = q(con, f"SELECT h, {any_cols} FROM windows GROUP BY h").melt("h", var_name="reason",
                                                                       value_name="windows_with_condition")
    loss = (pd.MultiIndex.from_product([HORIZONS, REASONS], names=["h", "reason"]).to_frame(index=False)
            .merge(first, how="left").merge(anyf, how="left").fillna(0))
    loss = loss.merge(cov[["h", "candidate_windows"]])
    loss["pct_first_failing"] = 100 * loss.first_failing_windows / loss.candidate_windows
    return cov, loss


def err(pred: str) -> str:
    return f"({pred} - actual_tta)"


PREDICTORS = {  # name -> (prediction expression, deployable at t0)
    "schedule": ("pred_tta_schedule", True),
    "baseline_b": ("pred_tta_baseline_b", True),
    "lgbm": ("pred_tta_lgbm", True),
    "baseline_b_oracle_dwell": ("oracle_dwell_tta_baseline_b", False),
    "lgbm_oracle_dwell": ("oracle_dwell_tta_lgbm", False),
}


def metric_sql(pred: str) -> str:
    e = err(pred)
    return (f"COUNT(*) AS n_windows, AVG(actual_tta) AS mean_actual_tta_s, AVG(ABS({e})) AS mae_s, "
            f"SQRT(AVG({e} ^ 2)) AS rmse_s, AVG({e}) AS mean_error_s, MEDIAN({e}) AS median_error_s, "
            f"QUANTILE_CONT(ABS({e}), 0.5) AS p50_abs_error_s, QUANTILE_CONT(ABS({e}), 0.9) AS p90_abs_error_s, "
            f"QUANTILE_CONT(ABS({e}), 0.95) AS p95_abs_error_s, AVG(ABS({e})) / AVG(actual_tta) AS mae_over_mean_tta")


def metrics_by_horizon(con: duckdb.DuckDBPyConnection, cov: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for name, (pred, deployable) in PREDICTORS.items():
        d = q(con, f"""SELECT h, '{name}' AS prediction, {deployable} AS deployable, {metric_sql(pred)},
                       COUNT(DISTINCT (service_date, trip_id, vehicle_label)) AS n_trip_instances,
                       COUNT(DISTINCT (service_date, trip_id)) AS n_trips
                       FROM complete GROUP BY h""")
        frames.append(d)
    out = pd.concat(frames).merge(cov[["h", "pct_of_candidates", "pct_of_observed_origins"]], on="h")
    return out.rename(columns={"pct_of_candidates": "coverage_pct_of_candidates",
                               "pct_of_observed_origins": "coverage_pct_of_observed_origins"}
                      ).sort_values(["h", "deployable", "prediction"], ascending=[True, False, True])


def metrics_by_week(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    frames = [q(con, f"SELECT h, week, '{name}' AS prediction, {metric_sql(PREDICTORS[name][0])} FROM complete "
                     f"GROUP BY h, week") for name in ["baseline_b", "lgbm"]]
    return pd.concat(frames).sort_values(["h", "week", "prediction"])


def paired_comparison(con: duckdb.DuckDBPyConnection, rng: np.random.Generator) -> pd.DataFrame:
    """LightGBM vs Baseline B on identical windows. Windows from the same trip overlap and share a day, so the
    uncertainty is a day-cluster paired bootstrap (all overlap is within a day)."""
    eb, em = err("pred_tta_baseline_b"), err("pred_tta_lgbm")
    daily = q(con, f"""SELECT h, service_date, COUNT(*) AS n, SUM(ABS({eb})) AS sab, SUM(ABS({em})) AS sam,
                       SUM({eb}) AS seb, SUM({em}) AS sem, SUM({eb} ^ 2) AS sqb, SUM({em} ^ 2) AS sqm
                       FROM complete GROUP BY ALL ORDER BY h, service_date""")
    rows = []
    for h, d in daily.groupby("h"):
        n, sab, sam, seb, sem, sqb, sqm = (d[c].to_numpy(float) for c in ["n", "sab", "sam", "seb", "sem", "sqb",
                                                                          "sqm"])
        idx = rng.integers(0, len(n), size=(BOOTSTRAP_REPS, len(n)))
        nb = n[idx].sum(1)
        mae_diff = (sam[idx].sum(1) - sab[idx].sum(1)) / nb
        rmse_diff = np.sqrt(sqm[idx].sum(1) / nb) - np.sqrt(sqb[idx].sum(1) / nb)
        me_b, me_m = seb[idx].sum(1) / nb, sem[idx].sum(1) / nb
        mae_b, mae_m = sab.sum() / n.sum(), sam.sum() / n.sum()
        daily_diff = (sam - sab) / n
        rows.append({
            "h": h, "n_days": len(n), "n_windows": int(n.sum()), "mae_baseline_b_s": mae_b, "mae_lgbm_s": mae_m,
            "mae_diff_s": mae_m - mae_b, "mae_diff_pct": 100 * (mae_m - mae_b) / mae_b,
            "mae_diff_ci95_low": np.percentile(mae_diff, 2.5), "mae_diff_ci95_high": np.percentile(mae_diff, 97.5),
            "days_lgbm_better": int((daily_diff < 0).sum()), "worst_day_diff_s": daily_diff.max(),
            "rmse_diff_s": np.sqrt(sqm.sum() / n.sum()) - np.sqrt(sqb.sum() / n.sum()),
            "rmse_diff_ci95_low": np.percentile(rmse_diff, 2.5), "rmse_diff_ci95_high": np.percentile(rmse_diff, 97.5),
            "mean_error_baseline_b_s": seb.sum() / n.sum(), "me_baseline_b_ci95_low": np.percentile(me_b, 2.5),
            "me_baseline_b_ci95_high": np.percentile(me_b, 97.5), "mean_error_lgbm_s": sem.sum() / n.sum(),
            "me_lgbm_ci95_low": np.percentile(me_m, 2.5), "me_lgbm_ci95_high": np.percentile(me_m, 97.5),
        })
    return pd.DataFrame(rows)


def tta_bin_sql(col: str) -> str:
    edges = [e * 60 for e in TTA_BIN_EDGES_MIN]
    cases = [f"WHEN {col} < {edges[0]} THEN '1_<{TTA_BIN_EDGES_MIN[0]}min'"]
    for i in range(1, len(edges)):
        cases.append(f"WHEN {col} < {edges[i]} THEN '{i + 1}_{TTA_BIN_EDGES_MIN[i - 1]}-{TTA_BIN_EDGES_MIN[i]}min'")
    return f"CASE {' '.join(cases)} ELSE '{len(edges) + 1}_{TTA_BIN_EDGES_MIN[-1]}min+' END"


def error_by_tta_bin(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    eb, em = err("pred_tta_baseline_b"), err("pred_tta_lgbm")
    groupings = {"deployable: Baseline B predicted TTA": "pred_tta_baseline_b",
                 "retrospective: actual TTA": "actual_tta"}
    frames = [q(con, f"""SELECT '{g}' AS grouping, h, {tta_bin_sql(col)} AS tta_bin, COUNT(*) AS n_windows,
                         AVG(actual_tta) AS mean_actual_tta_s, AVG(ABS({eb})) AS mae_baseline_b_s,
                         AVG(ABS({em})) AS mae_lgbm_s, AVG(ABS({em})) - AVG(ABS({eb})) AS mae_diff_s,
                         AVG({eb}) AS mean_error_baseline_b_s, AVG({em}) AS mean_error_lgbm_s
                         FROM complete GROUP BY ALL""") for g, col in groupings.items()]
    return pd.concat(frames).sort_values(["grouping", "h", "tta_bin"])


def cumulative_bias(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Mean error = segment component + dwell component (exact). The variance ratio Var(sum of segment errors) /
    (h * per-segment variance) is 1 for independent segment errors and h for perfectly correlated ones.
    `mae_after_removing_median_error_retro_s` shifts every error by the in-sample median error of its horizon:
    a retrospective, non-deployable bound on what a constant per-horizon bias correction could gain."""
    frames = []
    for m in SEGMENT_MODELS:
        seg_e = f"(seg_sum_{m} - tt_sum)"
        frames.append(q(con, f"""
            WITH med AS (SELECT h, MEDIAN(pred_tta_{m} - actual_tta) AS median_error FROM complete GROUP BY h)
            SELECT h, '{m}' AS prediction, COUNT(*) AS n_windows, AVG(actual_tta) AS mean_actual_tta_s,
                   AVG(pred_tta_{m} - actual_tta) AS mean_error_s, AVG({seg_e}) AS mean_error_segments_s,
                   AVG(dwell_hat_sum - dwell_actual_sum) AS mean_error_dwell_s,
                   AVG({seg_e}) / h AS mean_segment_error_per_segment_s,
                   100 * AVG(pred_tta_{m} - actual_tta) / AVG(actual_tta) AS mean_error_pct_of_mean_tta,
                   AVG((pred_tta_{m} < actual_tta)::INT) AS share_under_predicted,
                   AVG(ABS(pred_tta_{m} - actual_tta)) AS mae_s,
                   ANY_VALUE(median_error) AS median_error_s,
                   AVG(ABS(pred_tta_{m} - actual_tta - median_error)) AS mae_after_removing_median_error_retro_s,
                   STDDEV_POP(pred_tta_{m} - actual_tta) AS error_sd_s,
                   VAR_POP({seg_e}) / (h * (SUM(seg_sq_err_sum_{m}) / (COUNT(*) * h)
                                         - (SUM({seg_e}) / (COUNT(*) * h)) ^ 2)) AS segment_error_variance_ratio
            FROM complete JOIN med USING (h) GROUP BY h"""))
    out = pd.concat(frames).sort_values(["h", "prediction"])
    out["implied_mean_pairwise_segment_error_corr"] = np.where(
        out.h > 1, (out.segment_error_variance_ratio - 1) / (out.h - 1), np.nan)
    return out


def segment_to_eta(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Does the per-segment MAE gain translate into ETA MAE gain on the same windows?"""
    d = q(con, f"""
        SELECT h, COUNT(*) AS n_windows,
               SUM(seg_abs_err_sum_baseline_b) / (COUNT(*) * h) AS segment_mae_baseline_b_s,
               SUM(seg_abs_err_sum_lgbm) / (COUNT(*) * h) AS segment_mae_lgbm_s,
               AVG(ABS({err('pred_tta_baseline_b')})) AS eta_mae_baseline_b_s,
               AVG(ABS({err('pred_tta_lgbm')})) AS eta_mae_lgbm_s,
               AVG(ABS(seg_sum_baseline_b - tt_sum)) AS eta_segment_part_mae_baseline_b_s,
               AVG(ABS(seg_sum_lgbm - tt_sum)) AS eta_segment_part_mae_lgbm_s
        FROM complete GROUP BY h ORDER BY h""")
    d["segment_gain_s"] = d.segment_mae_baseline_b_s - d.segment_mae_lgbm_s
    d["segment_gain_pct"] = 100 * d.segment_gain_s / d.segment_mae_baseline_b_s
    d["h_times_segment_gain_s"] = d.h * d.segment_gain_s
    d["eta_gain_s"] = d.eta_mae_baseline_b_s - d.eta_mae_lgbm_s
    d["eta_gain_pct"] = 100 * d.eta_gain_s / d.eta_mae_baseline_b_s
    d["eta_gain_over_h_times_segment_gain"] = d.eta_gain_s / d.h_times_segment_gain_s
    d["eta_mae_over_h_times_segment_mae_baseline_b"] = d.eta_mae_baseline_b_s / (d.h * d.segment_mae_baseline_b_s)
    return d


# ----------------------------------------------------------------------------------------------------------------
# Dwell estimator diagnostics
# ----------------------------------------------------------------------------------------------------------------

def dwell_summaries(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame]:
    """History quality (per week, timepoint class; terminal layover shown separately) and estimator accuracy /
    fallback use at intermediate stops of the evaluation weeks."""
    hist = q(con, """
        WITH x AS (SELECT *, MIN(stop_sequence) OVER inst AS mn, MAX(stop_sequence) OVER inst AS mx
                   FROM events WINDOW inst AS (PARTITION BY service_date, trip_id, vehicle_label)),
             y AS (SELECT week, CASE WHEN stop_sequence = mn THEN 'terminal_first_stop (layover, excluded)'
                                     WHEN stop_sequence = mx THEN 'terminal_last_stop (excluded)'
                                     WHEN is_timepoint THEN 'intermediate_timepoint'
                                     ELSE 'intermediate_non_timepoint' END AS stop_class,
                          departure_sec - arrival_sec AS dwell
                   FROM x)
        SELECT stop_class, week, COUNT(*) AS stop_events, AVG((dwell IS NULL)::INT) AS share_missing,
               AVG((dwell < 0)::INT) FILTER (WHERE dwell IS NOT NULL) AS share_negative,
               AVG((dwell = 0)::INT) FILTER (WHERE dwell IS NOT NULL) AS share_zero,
               AVG((dwell > 300)::INT) FILTER (WHERE dwell IS NOT NULL) AS share_gt_300s,
               AVG((dwell > 900)::INT) FILTER (WHERE dwell IS NOT NULL) AS share_gt_900s,
               MEDIAN(dwell) AS p50_s, QUANTILE_CONT(dwell, 0.9) AS p90_s, QUANTILE_CONT(dwell, 0.99) AS p99_s,
               MAX(dwell) AS max_s, AVG(dwell) AS mean_s
        FROM y GROUP BY ALL ORDER BY stop_class, week""")
    acc = q(con, """
        SELECT week, dwell_level, COUNT(*) AS intermediate_stop_events,
               SUM((dwell_actual IS NOT NULL)::INT) AS observed, AVG(ABS(dwell_hat - dwell_actual)) AS mae_s,
               AVG(dwell_hat - dwell_actual) AS mean_error_s, AVG(dwell_actual) AS mean_actual_s,
               AVG(dwell_hat) AS mean_estimate_s
        FROM stops WHERE pos > 1 AND pos < n_pos
        GROUP BY GROUPING SETS ((week, dwell_level), (dwell_level)) ORDER BY week NULLS LAST, dwell_level""")
    acc["share_of_week"] = acc.intermediate_stop_events / acc.groupby("week", dropna=False).intermediate_stop_events \
        .transform("sum")
    return hist, acc


# ----------------------------------------------------------------------------------------------------------------

def write_csv(df: pd.DataFrame, name: str) -> None:
    path = OUTPUT_DIR / name
    df.to_csv(path, index=False, float_format="%.4f")
    print(f"wrote {path.relative_to(MODELING_DIR.parent)} ({len(df)} rows)")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DUCKDB_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}'; SET preserve_insertion_order = false; "
                f"SET temp_directory = '{DUCKDB_TEMP_DIR}';")
    load_events(con)
    load_segments(con)
    build_dwell_stats(con, EVAL_WEEKS)
    build_stops(con, EVAL_WEEKS)
    build_windows(con, HORIZONS)

    checks = pd.DataFrame(data_checks(con) + feature_timing_checks(con))
    write_csv(checks, "checks.csv")
    assert checks.passed.all(), f"failed checks: {checks.loc[~checks.passed, 'check'].tolist()}"

    cov, loss = coverage(con)
    write_csv(cov, "coverage_by_horizon.csv")
    write_csv(loss, "window_loss_reasons.csv")
    write_csv(metrics_by_horizon(con, cov), "metrics_by_horizon.csv")
    write_csv(metrics_by_week(con), "metrics_by_horizon_week.csv")
    write_csv(paired_comparison(con, rng), "paired_comparison_by_horizon.csv")
    write_csv(error_by_tta_bin(con), "error_by_tta_bin.csv")
    write_csv(cumulative_bias(con), "cumulative_bias.csv")
    write_csv(segment_to_eta(con), "segment_to_eta_translation.csv")
    hist, acc = dwell_summaries(con)
    write_csv(hist, "dwell_history_quality.csv")
    write_csv(acc, "dwell_estimator_accuracy.csv")
    con.close()


if __name__ == "__main__":
    main()
