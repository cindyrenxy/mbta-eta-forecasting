"""Unit / integration tests for build_realtime_features.py on small synthetic trips (no real data needed).

Run: uv run python modeling/realtime/test_realtime_features.py -v

Synthetic raw stop events go through the same functions as the real pipeline (create_prev_schedule ->
create_rows -> build_realtime_table -> leakage_audit). Eligible rows are derived as in build_features.py:
not the first event of the instance, observed departure at the previous event, observed arrival;
tt = arrival - previous departure, t0 = previous departure. baseline_cell is a per-event constant, so the
residual of an upstream observation is easy to compute by hand.
"""

from __future__ import annotations

import unittest

import duckdb
import numpy as np
import pandas as pd

from build_realtime_features import (
    brute_force_features, build_realtime_table, create_prev_schedule, create_rows, leakage_audit,
)

NaN = np.nan
DAY1, DAY2 = pd.Timestamp("2026-08-24"), pd.Timestamp("2026-08-25")


def trip(service_date, trip_id, vehicle, stops, route="1", baseline=0.0) -> list[dict]:
    """stops: (stop_sequence, stop_id, plan_departure_sec, arrival_sec, departure_sec)."""
    return [dict(service_date=service_date, route_id=route, direction_id=0, trip_id=trip_id, vehicle_label=vehicle,
                 stop_sequence=seq, stop_id=stop, plan_stop_departure_sam=plan, stop_arrival_seconds=arr,
                 stop_departure_seconds=dep, baseline_cell=baseline)
            for seq, stop, plan, arr, dep in stops]


def eligible_rows(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.sort_values(["service_date", "trip_id", "vehicle_label", "stop_sequence"]).copy()
    g = raw.groupby(["service_date", "trip_id", "vehicle_label"])
    raw["t0_sec"] = g["stop_departure_seconds"].shift()
    raw["tt"] = raw["stop_arrival_seconds"] - raw["t0_sec"]
    f = raw[raw["t0_sec"].notna() & raw["tt"].notna()].copy()
    f["week"] = ((f["service_date"] - pd.Timestamp("2026-08-17")).dt.days // 7 + 1).astype(int)
    f["row_id"] = np.arange(1, len(f) + 1)
    return f[["row_id", "week", "service_date", "route_id", "direction_id", "trip_id", "vehicle_label",
              "stop_sequence", "t0_sec", "tt", "baseline_cell"]]


def run(events: list[dict], latencies=(0, 60)) -> tuple[duckdb.DuckDBPyConnection, pd.DataFrame]:
    raw = pd.DataFrame(events)
    con = duckdb.connect()
    con.register("raw_df", raw.drop(columns="baseline_cell"))
    con.register("feat_df", eligible_rows(raw))
    create_prev_schedule(con, "raw_df")
    create_rows(con, "feat_df")
    build_realtime_table(con, list(latencies))
    rt = con.execute("SELECT * FROM rt ORDER BY service_date, trip_id, vehicle_label, stop_sequence").fetchdf()
    return con, rt


def row(rt: pd.DataFrame, seq: int, trip_id: str = "T1", vehicle: str = "A", day=DAY1) -> pd.Series:
    r = rt[(rt.trip_id == trip_id) & (rt.vehicle_label == vehicle) & (rt.stop_sequence == seq)
           & (rt.service_date == day)]
    assert len(r) == 1, f"expected one row for {trip_id}/{vehicle}/{seq}, got {len(r)}"
    return r.iloc[0]


# Reference trip: departures 1000, 1080, 1160, 1230; arrivals 1060, 1150, 1200, 1300.
# Eligible rows and residuals (baseline 0): seq2 tt 60, seq3 tt 70, seq4 tt 40, seq5 tt 70.
BASE_TRIP = [(1, "S1", 990, NaN, 1000), (2, "S2", 1050, 1060, 1080), (3, "S3", 1130, 1150, 1160),
             (4, "S4", 1190, 1200, 1230), (5, "S5", 1280, 1300, 1300)]


class TestUpstream(unittest.TestCase):
    def assert_audit_passes(self, con):
        audit = leakage_audit(con, n_instances=50)
        self.assertTrue(audit["passed"].all(), audit.loc[~audit["passed"]].to_string())

    def test_same_trip_ordering_and_values(self):
        con, rt = run(trip(DAY1, "T1", "A", BASE_TRIP))
        r2, r3, r4, r5 = (row(rt, s) for s in (2, 3, 4, 5))
        # First eligible row: nothing upstream in either scenario.
        for lat in (0, 60):
            self.assertEqual(r2[f"up_status_lat{lat}"], "no_eligible_upstream")
            self.assertTrue(np.isnan(r2[f"up_resid_last_lat{lat}"]))
            self.assertEqual(r2[f"up_n_mean3_lat{lat}"], 0)
        # Row seq 5 (t0 = 1230), latency 0: newest = seq 4 (arrival 1200), mean of seq 2-4.
        self.assertEqual(r5.up_resid_last_lat0, 40)
        self.assertEqual(r5.up_age_s_lat0, 30)
        self.assertEqual(r5.up_stops_back_lat0, 1)
        self.assertAlmostEqual(r5.up_resid_mean3_lat0, (60 + 70 + 40) / 3)
        self.assertEqual(r5.up_n_available_lat0, 3)
        # Latency 60: arrival must be <= 1170, so seq 4 is not yet available; newest = seq 3.
        self.assertEqual(r5.up_resid_last_lat60, 70)
        self.assertEqual(r5.up_age_s_lat60, 80)
        self.assertEqual(r5.up_stops_back_lat60, 2)
        self.assertAlmostEqual(r5.up_resid_mean3_lat60, 65)
        # Row seq 3 (t0 = 1080): seq 2 arrived 20 s earlier -> available at 0 s, not at 60 s.
        self.assertEqual(r3.up_age_s_lat0, 20)
        self.assertEqual(r3.up_status_lat60, "not_yet_available")
        self.assertTrue(np.isnan(r3.up_resid_last_lat60))
        # Row seq 4 (t0 = 1160): at 60 s only seq 2 (arrival 1060) qualifies.
        self.assertEqual(r4.up_stops_back_lat60, 2)
        self.assertEqual(r4.up_age_s_lat60, 100)
        self.assert_audit_passes(con)

    def test_mean3_uses_only_three_most_recent(self):
        stops = [(s, f"S{s}", 0, 1000 + 100 * s, 1000 + 100 * s + 10) for s in range(1, 8)]
        con, rt = run(trip(DAY1, "T1", "A", stops))
        # tt = 90 for all; use baselines via direct residual check: last row has 5 upstream obs, mean of 3.
        r7 = row(rt, 7)
        self.assertEqual(r7.up_n_available_lat0, 5)
        self.assertEqual(r7.up_n_mean3_lat0, 3)
        self.assertAlmostEqual(r7.up_resid_mean3_lat0, 90)
        self.assert_audit_passes(con)

    def test_multiple_buses_and_shared_route(self):
        events = (
            # Trip T1 is split between vehicles A (seq 1-3) and B (seq 4-6); B's events are later in time.
            trip(DAY1, "T1", "A", [(1, "S1", 0, NaN, 1000), (2, "S2", 0, 1060, 1070), (3, "S3", 0, 1130, 1140)])
            + trip(DAY1, "T1", "B", [(4, "S4", 0, NaN, 2000), (5, "S5", 0, 2050, 2060), (6, "S6", 0, 2120, 2130)])
            # Trip T2 on the same route, earlier in time and at lower stop_sequence: must never be used.
            + trip(DAY1, "T2", "C", [(1, "S1", 0, NaN, 500), (2, "S2", 0, 560, 570), (3, "S3", 0, 630, 640),
                                     (4, "S4", 0, 700, 710), (5, "S5", 0, 770, 780)])
        )
        con, rt = run(events)
        b5, b6 = row(rt, 5, vehicle="B"), row(rt, 6, vehicle="B")
        self.assertEqual(b5.up_status_lat0, "no_eligible_upstream")  # vehicle A's rows are a different instance
        self.assertEqual(b6.up_obs_stop_sequence_lat0, 5)
        self.assertEqual(b6.up_n_available_lat0, 1)
        self.assertEqual(row(rt, 3, vehicle="A").up_n_available_lat0, 1)
        self.assert_audit_passes(con)

    def test_repeated_stop_id_uses_stop_sequence(self):
        # Loop: stop S2 is visited at seq 2 and seq 4. Row seq 5 departs from S2 (seq 4).
        stops = [(1, "S1", 0, NaN, 1000), (2, "S2", 0, 1050, 1060), (3, "S3", 0, 1100, 1110),
                 (4, "S2", 0, 1190, 1200), (5, "S4", 0, 1260, 1260)]
        con, rt = run(trip(DAY1, "T1", "A", stops))
        r5 = row(rt, 5)
        self.assertEqual(r5.up_obs_stop_sequence_lat0, 4)
        self.assertEqual(r5.up_resid_last_lat0, 1190 - 1110)
        self.assertEqual(r5.up_n_available_lat0, 3)
        self.assert_audit_passes(con)

    def test_unobserved_event_breaks_eligibility_but_older_observation_is_used(self):
        # seq 3 has no observed times: seq 3 and seq 4 are not eligible. Row seq 5 can only use seq 2.
        stops = [(1, "S1", 0, NaN, 1000), (2, "S2", 0, 1060, 1070), (3, "S3", 0, NaN, NaN),
                 (4, "S4", 0, 1200, 1210), (5, "S5", 0, 1270, 1270)]
        con, rt = run(trip(DAY1, "T1", "A", stops))
        self.assertEqual(sorted(rt.stop_sequence), [2, 5])
        r5 = row(rt, 5)
        self.assertEqual(r5.up_obs_stop_sequence_lat0, 2)
        self.assertEqual(r5.up_stops_back_lat0, 3)
        self.assertEqual(r5.up_age_s_lat0, 1210 - 1060)
        self.assertEqual(r5.up_n_eligible_upstream, 1)
        self.assert_audit_passes(con)

    def test_exact_boundary_timestamps(self):
        # Row seq 3: zero dwell at seq 2 (arrival = departure = 1060) -> available at 0 s with age 0.
        # Row seq 4: seq 3 arrived at 1100 and t0 = 1160 -> exactly on the 60 s boundary, available.
        # Row seq 5: seq 4 arrived at 1201 and t0 = 1260 -> 59 s, not available at 60 s; falls back to seq 3.
        stops = [(1, "S1", 0, NaN, 1000), (2, "S2", 0, 1060, 1060), (3, "S3", 0, 1100, 1160),
                 (4, "S4", 0, 1201, 1260), (5, "S5", 0, 1300, 1300)]
        con, rt = run(trip(DAY1, "T1", "A", stops))
        r3, r4, r5 = row(rt, 3), row(rt, 4), row(rt, 5)
        self.assertEqual(r3.up_age_s_lat0, 0)
        self.assertEqual(r3.up_obs_stop_sequence_lat0, 2)
        self.assertEqual(r4.up_age_s_lat60, 60)
        self.assertEqual(r4.up_obs_stop_sequence_lat60, 3)
        self.assertEqual(r5.up_obs_stop_sequence_lat0, 4)
        self.assertEqual(r5.up_obs_stop_sequence_lat60, 3)
        self.assertEqual(r5.up_age_s_lat60, 160)
        self.assert_audit_passes(con)

    def test_latency_scenarios_custom_values(self):
        con, rt = run(trip(DAY1, "T1", "A", BASE_TRIP), latencies=(0, 30, 60))
        r5 = row(rt, 5)  # t0 1230; upstream arrivals 1060, 1150, 1200
        self.assertEqual(r5.up_obs_stop_sequence_lat0, 4)
        self.assertEqual(r5.up_obs_stop_sequence_lat30, 4)  # 1200 + 30 = 1230 (boundary)
        self.assertEqual(r5.up_obs_stop_sequence_lat60, 3)

    def test_service_day_boundary(self):
        events = (
            # Late trip on DAY1 crossing midnight (86400); departure delay across midnight: 86520 - 86340 = 180.
            trip(DAY1, "N1", "V", [(1, "S1", 86200, NaN, 86230), (2, "S2", 86340, 86330, 86520),
                                   (3, "S3", 86460, 86600, 86610), (4, "S4", 86520, 86680, 86680)])
            # Same trip_id and vehicle on DAY2, with smaller clock values: must never be matched to DAY1.
            + trip(DAY2, "N1", "V", [(1, "S1", 20000, NaN, 20010), (2, "S2", 20060, 20070, 20080),
                                     (3, "S3", 20120, 20130, 20140)])
        )
        con, rt = run(events)
        d1_3 = row(rt, 3, "N1", "V", DAY1)
        self.assertEqual(d1_3.dep_delay_s, 180)
        self.assertEqual(d1_3.up_obs_stop_sequence_lat0, 2)
        self.assertEqual(d1_3.up_n_available_lat0, 1)
        self.assertEqual(row(rt, 2, "N1", "V", DAY1).up_status_lat0, "no_eligible_upstream")
        self.assertEqual(row(rt, 2, "N1", "V", DAY2).up_status_lat0, "no_eligible_upstream")
        self.assertEqual(row(rt, 3, "N1", "V", DAY2).up_n_available_lat0, 1)
        self.assert_audit_passes(con)

    def test_departure_delay_per_vehicle(self):
        events = (trip(DAY1, "T1", "A", [(1, "S1", 1000, NaN, 1030), (2, "S2", 1100, 1150, 1160)])
                  + trip(DAY1, "T1", "B", [(1, "S1", 1000, NaN, 970), (2, "S2", 1100, 1050, 1050)]))
        con, rt = run(events)
        self.assertEqual(row(rt, 2, vehicle="A").dep_delay_s, 30)
        self.assertEqual(row(rt, 2, vehicle="B").dep_delay_s, -30)
        self.assert_audit_passes(con)

    def test_downstream_event_with_early_timestamp_is_never_used(self):
        # Built directly (not via raw events): seq 4's arrival (510) is earlier than seq 3's t0 (1000) because of
        # a timestamp error. stop_sequence ordering must still exclude it.
        con = duckdb.connect()
        rows = pd.DataFrame(dict(row_id=[1, 2, 3], week=2, service_date=DAY1, route_id="1", direction_id=0,
                                 trip_id="T1", vehicle_label="A", stop_sequence=[2, 3, 4], t0_sec=[900, 1000, 500],
                                 tt=[50, 20, 10], baseline_cell=0.0, prev_plan_departure_sec=0,
                                 raw_prev_departure_sec=[900, 1000, 500], n_key_rows=1))
        con.register("rows_df", rows)
        con.execute("CREATE TABLE rows AS SELECT * FROM rows_df")
        build_realtime_table(con, [0, 60])
        rt = con.execute("SELECT * FROM rt ORDER BY stop_sequence").fetchdf()
        self.assertEqual(rt.loc[1, "up_obs_stop_sequence_lat0"], 2)
        self.assertEqual(rt.loc[1, "up_n_available_lat0"], 1)

    def test_random_trips_match_independent_recomputation(self):
        rng = np.random.default_rng(0)
        events = []
        for k in range(30):
            n = rng.integers(2, 25)
            t, stops = 3 * 3600 + rng.integers(0, 80000), []
            for s in range(1, n + 1):
                arr = t + rng.integers(0, 120)
                dep = arr + rng.choice([0, 0, rng.integers(1, 90)])
                if rng.random() < 0.1:  # unobserved event
                    stops.append((s, f"S{s % 7}", int(arr), NaN, NaN))
                else:
                    stops.append((s, f"S{s % 7}", int(arr), arr, dep))
                t = dep
            events += trip(DAY1 if k % 2 else DAY2, f"T{k % 10}", f"V{k}", stops, baseline=float(rng.integers(0, 60)))
        con, rt = run(events)
        rows = con.execute("SELECT * FROM rows").fetchdf()
        expected = brute_force_features(rows).set_index("row_id").sort_index()
        got = rt.set_index("row_id").sort_index()[expected.columns]
        pd.testing.assert_frame_equal(got.astype(float), expected.astype(float), check_names=False)
        self.assertEqual(len(rt), len(rows))
        self.assert_audit_passes(con)


class TestLeakageAudit(unittest.TestCase):
    def test_audit_flags_injected_leaks(self):
        con, _ = run(trip(DAY1, "T1", "A", BASE_TRIP))
        # Pretend the newest observation completed only 30 s before t0 in the 60 s scenario.
        con.execute("UPDATE rt SET up_obs_arrival_sec_lat60 = t0_sec - 30 WHERE up_available_lat60")
        # Replace a residual with the target row's own residual (target leakage).
        con.execute("UPDATE rt SET up_resid_last_lat0 = (SELECT tt FROM rows WHERE rows.row_id = rt.row_id) "
                    "WHERE stop_sequence = 5")
        audit = leakage_audit(con, n_instances=10).set_index("check")["passed"]
        self.assertFalse(audit["lat60: newest observation completed after t0 - latency"])
        self.assertFalse(audit["lat0: source row residual/arrival mismatch"])

    def test_audit_flags_row_expansion(self):
        con, _ = run(trip(DAY1, "T1", "A", BASE_TRIP))
        con.execute("INSERT INTO rt SELECT * FROM rt WHERE stop_sequence = 3")
        audit = leakage_audit(con, n_instances=10).set_index("check")["passed"]
        self.assertFalse(audit["output_row_id_duplicates"])


if __name__ == "__main__":
    unittest.main()
