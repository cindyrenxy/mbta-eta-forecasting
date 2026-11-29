"""Synthetic tests for the ETA window construction and the historical dwell estimator (no real data is read).

Run: uv run python -m unittest discover -s modeling/eta_evaluation -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eta_evaluation as eta  # noqa: E402

SEG_TT, DWELL, LAYOVER = 60, 30, 300
PRED_B, PRED_M = 50.0, 55.0
DAY = {1: "2026-08-17", 2: "2026-08-24", 3: "2026-08-31"}  # one Monday per week


def trip(week: int, trip_id: str, stops: list[str], vehicle: str = "v1", route: str = "R1", start: int = 36_000,
         seq_start: int = 1, period: str = "3_midday", dwell: dict[int, int] | None = None,
         unobserved: tuple[int, ...] = ()) -> list[dict]:
    """Stop events of one trip instance: SEG_TT s per segment, DWELL s at intermediate stops (override by
    position with `dwell`), layover at the first stop, departure = arrival at the last stop."""
    rows, t = [], start
    for i, stop in enumerate(stops):
        seq = seq_start + i
        last = i == len(stops) - 1
        d = 0 if last else LAYOVER if i == 0 else (dwell or {}).get(seq, DWELL)
        arrival = t - LAYOVER if i == 0 else t
        rows.append({
            "service_date": pd.Timestamp(DAY[week]), "week": week, "day_type": "Weekday", "time_period": period,
            "route_id": route, "direction_id": 0, "trip_id": trip_id, "vehicle_label": vehicle,
            "stop_sequence": seq, "stop_id": stop, "previous_stop_id": stops[i - 1] if i else None,
            "point_type": "start" if i == 0 else "end" if last else None, "is_timepoint": False,
            "plan_departure_sec": start + i * (SEG_TT + DWELL),
            "arrival_sec": None if seq in unobserved else arrival,
            "departure_sec": None if seq in unobserved else arrival + d if i else t,
        })
        t = (arrival + d if i else t) + SEG_TT
    return rows


def segments_from(events: pd.DataFrame, skip: tuple[tuple[str, int], ...] = ()) -> pd.DataFrame:
    """Eligible segments as build_features.py defines them (LAG over existing rows), with constant stored
    predictions. `skip` drops (trip_id, stop_sequence) segments, e.g. to mimic a target outside 0-7200 s."""
    e = events.sort_values(["service_date", "trip_id", "vehicle_label", "stop_sequence"]).copy()
    g = e.groupby(["service_date", "trip_id", "vehicle_label"])
    e["prev_dep"] = g["departure_sec"].shift()
    e = e[e.arrival_sec.notna() & e.prev_dep.notna() & (e.point_type.fillna("") != "start")]
    e = e[[(t, s) not in skip for t, s in zip(e.trip_id, e.stop_sequence)]]
    e = e[~e.duplicated(["service_date", "trip_id", "vehicle_label", "stop_sequence"], keep=False)]  # never eligible
    return pd.DataFrame({"service_date": e.service_date, "week": e.week, "trip_id": e.trip_id,
                         "vehicle_label": e.vehicle_label, "stop_sequence": e.stop_sequence,
                         "tt": (e.arrival_sec - e.prev_dep).astype("Int64"),
                         "seg_baseline_b": PRED_B, "seg_lgbm": PRED_M})


def run(rows: list[dict], horizons=(1, 3), eval_weeks=(2,), segments: pd.DataFrame | None = None,
        skip=()) -> duckdb.DuckDBPyConnection:
    events = pd.DataFrame(rows).astype({"arrival_sec": "Int64", "departure_sec": "Int64",
                                        "previous_stop_id": "string", "point_type": "string"})
    segs = segments_from(events, skip) if segments is None else segments
    con = duckdb.connect()
    con.register("events_df", events)
    con.register("segments_df", segs)
    con.execute("CREATE TABLE events AS SELECT * FROM events_df; CREATE TABLE segments AS SELECT * FROM segments_df")
    eta.build_dwell_stats(con, list(eval_weeks))
    eta.build_stops(con, list(eval_weeks))
    eta.build_windows(con, list(horizons))
    return con


def windows(con: duckdb.DuckDBPyConnection, where: str = "TRUE") -> pd.DataFrame:
    return con.execute(f"SELECT * FROM windows WHERE {where} ORDER BY h, trip_id, vehicle_label, origin_seq").fetchdf()


def history(stops: list[str], n: int = 1, week: int = 1, name: str = "hist", **kw) -> list[dict]:
    return [r for i in range(n) for r in trip(week, f"{name}{week}_{i}", stops, start=30_000 + 3_600 * i, **kw)]


class SummationAndDestination(unittest.TestCase):
    def test_segment_plus_intermediate_dwell_excludes_destination_dwell(self):
        # History: dwell 20 s at B, C and 777 s at D (would be visible if destination dwell were added).
        rows = history(list("ABCDE"), dwell={2: 20, 3: 20, 4: 777})
        rows += trip(2, "t1", list("ABCDE"), dwell={4: 999})  # large actual dwell at D (destination of A -> D)
        w = windows(run(rows), "h = 3 AND origin_seq = 1").iloc[0]
        self.assertEqual(w.reason, "0_complete")
        self.assertEqual(w.dest_stop_id, "D")
        self.assertAlmostEqual(w.pred_tta_baseline_b, 3 * PRED_B + 20 + 20)
        self.assertAlmostEqual(w.pred_tta_lgbm, 3 * PRED_M + 20 + 20)
        # Actual = arrival at D - departure at A (dwell at D excluded) = 3 segments + 2 intermediate dwells.
        self.assertEqual(w.actual_tta, 3 * SEG_TT + 2 * DWELL)
        self.assertEqual(w.actual_tta, w.dest_arrival_sec - w.t0_sec)
        self.assertEqual(w.tt_sum + w.dwell_actual_sum, w.actual_tta)
        self.assertAlmostEqual(w.oracle_dwell_tta_baseline_b, 3 * PRED_B + 2 * DWELL)

    def test_h1_has_no_dwell_and_destination_as_intermediate(self):
        rows = history(list("ABCDE"), dwell={2: 20, 3: 20, 4: 777}) + trip(2, "t1", list("ABCDE"))
        w = windows(run(rows))
        h1 = w[w.h == 1]
        self.assertTrue((h1.dwell_hat_sum == 0).all() and (h1.pred_tta_baseline_b == PRED_B).all())
        b_to_e = w[(w.h == 3) & (w.origin_seq == 2)].iloc[0]  # D is now intermediate: its dwell is included
        self.assertAlmostEqual(b_to_e.pred_tta_baseline_b, 3 * PRED_B + 20 + 777)


class RepeatedStops(unittest.TestCase):
    def test_loop_trip_joins_on_stop_sequence(self):
        rows = history(list("ABCAD")) + trip(2, "t1", list("ABCAD"))
        w = windows(run(rows), "h = 3 AND origin_seq = 1").iloc[0]
        self.assertEqual((w.dest_seq, w.dest_stop_id, w.reason), (4, "A", "0_complete"))
        # Arrival at the second visit of A, not the first.
        self.assertEqual(w.actual_tta, 3 * SEG_TT + 2 * DWELL)


class MissingObservations(unittest.TestCase):
    def test_unobserved_intermediate_stop(self):
        rows = history(list("ABCDE")) + trip(2, "t1", list("ABCDE"), unobserved=(3,))
        w = windows(run(rows))
        reasons = dict(zip(zip(w.h, w.origin_seq), w.reason))
        self.assertEqual(reasons[(1, 1)], "0_complete")
        self.assertEqual(reasons[(1, 2)], "4_destination_arrival_unobserved")
        self.assertEqual(reasons[(1, 3)], "3_origin_departure_unobserved")
        self.assertEqual(reasons[(1, 4)], "0_complete")
        self.assertEqual(reasons[(3, 1)], "5_intermediate_stop_unobserved")
        self.assertEqual(reasons[(3, 2)], "5_intermediate_stop_unobserved")

    def test_missing_stop_row_is_not_bridged(self):
        # Stop C's row is absent; the eligibility LAG would pair D with B and produce a 2-segment target.
        rows = history(list("ABCDE")) + [r for r in trip(2, "t1", list("ABCDE")) if r["stop_sequence"] != 3]
        w = windows(run(rows))
        self.assertEqual(w[(w.h == 1) & (w.origin_seq == 2)].reason.iloc[0], "2_stop_chain_break")
        self.assertTrue((w[w.h == 3].reason == "2_stop_chain_break").all())

    def test_duplicate_stop_sequence_is_ambiguous(self):
        rows = history(list("ABCDE")) + trip(2, "t1", list("ABCDE"))
        rows.append(dict(rows[-3]))  # duplicate seq 3 of t1
        w = windows(run(rows))
        bad = w[(w.origin_seq <= 3) & (w.dest_seq >= 3)]
        self.assertTrue((bad.reason == "1_ambiguous_duplicate_stop_sequence").all() and len(bad) > 0)
        self.assertEqual(w[(w.h == 1) & (w.origin_seq == 4)].reason.iloc[0], "0_complete")


class IncompleteWindows(unittest.TestCase):
    def test_short_trip_has_no_candidates_and_ineligible_segment(self):
        rows = history(list("ABCDE")) + trip(2, "short", list("ABC")) + trip(2, "t1", list("ABCDE"))
        con = run(rows, skip=(("t1", 3),))  # e.g. target outside 0-7200 s
        w = windows(con)
        self.assertEqual(len(w[(w.trip_id == "short") & (w.h == 3)]), 0)
        self.assertEqual(len(w[(w.trip_id == "short") & (w.h == 1)]), 2)
        self.assertEqual(w[(w.trip_id == "t1") & (w.h == 1) & (w.origin_seq == 2)].reason.iloc[0],
                         "6_segment_not_eligible")
        self.assertTrue((w[(w.trip_id == "t1") & (w.h == 3)].reason == "6_segment_not_eligible").all())


class TripBoundaries(unittest.TestCase):
    def test_windows_never_cross_trip_or_vehicle_boundaries(self):
        rows = history(list("ABCDEF"))
        rows += trip(2, "t1", list("ABCDE"), start=36_000) + trip(2, "t2", list("EDCBA"), start=37_000)
        # Vehicle swap: v1 serves seq 1-3 and v2 seq 4-6 of trip t3.
        rows += trip(2, "t3", list("ABC"), vehicle="v1", start=40_000)
        rows += trip(2, "t3", list("DEF"), vehicle="v2", start=41_000, seq_start=4)
        w = windows(run(rows), "h = 3")
        self.assertEqual(sorted(w.trip_id.tolist()), ["t1", "t1", "t2", "t2"])
        self.assertTrue((w.dest_seq - w.origin_seq == 3).all())


class HistoricalDwell(unittest.TestCase):
    def test_cell_support_and_fallback_levels(self):
        rows = history(list("ABCD"), n=10, dwell={2: 40})  # midday cell for B: 10 rows of 40 s
        rows += history(list("ABCD"), n=12, name="am", dwell={2: 10}, period="2_am_peak")  # 12 rows of 10 s
        rows += [dict(r, trip_id="other_" + r["trip_id"], route_id="R2")
                 for r in history(list("XQY"), name="r2", dwell={2: 55})]  # stop Q only seen on route R2
        rows += trip(2, "mid", list("ABCD"))
        rows += trip(2, "eve", list("ABCD"), period="5_evening")
        rows += trip(2, "newq", list("AQC"))  # Q on R1: no route-stop history -> stop level
        rows += trip(2, "newz", list("AZC"))  # Z never seen -> timepoint class
        st = run(rows).execute("SELECT trip_id, stop_id, dwell_hat, dwell_level FROM stops WHERE week = 2 AND "
                               "stop_id IN ('B', 'Q', 'Z')").fetchdf().set_index("trip_id")
        self.assertEqual((st.loc["mid", "dwell_hat"], st.loc["mid", "dwell_level"]), (40, "1_cell"))
        self.assertEqual((st.loc["eve", "dwell_hat"], st.loc["eve", "dwell_level"]), (10, "2_route_stop"))
        self.assertEqual((st.loc["newq", "dwell_hat"], st.loc["newq", "dwell_level"]), (55, "3_stop"))
        self.assertEqual(st.loc["newz", "dwell_level"], "4_timepoint_class")

    def test_no_history_rejects_window_instead_of_zero_dwell(self):
        con = run(trip(2, "t1", list("ABCDE")))  # no week-1 history at all
        w = windows(con)
        self.assertTrue((w[w.h == 3].reason == "7_dwell_estimate_missing").all())
        self.assertTrue((w[w.h == 1].reason == "0_complete").all())  # h = 1 needs no dwell

    def test_terminal_layover_excluded_from_history(self):
        con = run(history(list("ABC")) + trip(2, "t1", list("ABC")))
        obs = con.execute("SELECT DISTINCT stop_id FROM dwell_obs").fetchdf()
        self.assertEqual(obs.stop_id.tolist(), ["B"])  # A (layover) and C (trip end) never enter


class TemporalLeakage(unittest.TestCase):
    def test_dwell_history_uses_earlier_weeks_only(self):
        base = history(list("ABCDE"), dwell={2: 20})
        future = history(list("ABCDE"), week=2, dwell={2: 5000}) + history(list("ABCDE"), week=3, dwell={2: 5000})
        target = trip(2, "t1", list("ABCDE"))
        a = windows(run(base + target), "h = 3 AND trip_id = 't1'")
        b = windows(run(base + future + target), "h = 3 AND trip_id = 't1'")
        self.assertEqual(len(a), 2)
        pd.testing.assert_series_equal(a.pred_tta_baseline_b, b.pred_tta_baseline_b)

    def test_predictions_do_not_change_when_future_actuals_change(self):
        rows = history(list("ABCDEF"))
        a = run(rows + trip(2, "t1", list("ABCDEF")))
        b = run(rows + trip(2, "t1", list("ABCDEF"), dwell={3: 400, 4: 1}))  # slower after t0 of origin A
        wa, wb = windows(a, "origin_seq = 1"), windows(b, "origin_seq = 1")
        for m in ["pred_tta_baseline_b", "pred_tta_lgbm", "pred_tta_schedule"]:
            pd.testing.assert_series_equal(wa[m], wb[m])
        self.assertFalse(wa.actual_tta.equals(wb.actual_tta))


if __name__ == "__main__":
    unittest.main()
