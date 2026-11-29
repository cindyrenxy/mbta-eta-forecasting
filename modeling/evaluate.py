"""Score both median baselines and all trained models on identical evaluation rows.

Inputs: modeling/data/features.parquet, modeling/data/predictions/week{k}.parquet,
modeling/outputs/training_runs_week{k}.csv (from train_models.py).
Outputs (modeling/outputs/):
- model_comparison.csv: per evaluation week (and the mean over weeks 4-7) MAE, RMSE, median/P90/P95 absolute
  error, bias, and MAE differences vs Baseline A (segment median) and Baseline B (segment x day type x period).
- daily_paired_differences.csv: MAE per service date and model, with paired differences vs both baselines.
- daily_paired_summary.csv: mean daily difference vs each baseline, t-based 95% interval, days improved.
- metrics_by_slice.csv: week 7 metrics by day type, time period, segment length, trip position, etc.
- metrics_by_route.csv: week 7 MAE per route (routes with >= MIN_ROUTE_ROWS evaluation rows).
Negative differences mean the model has lower error than the baseline. Week 8 is never read.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parent
FEATURES_PATH = ROOT / "data" / "features.parquet"
PRED_DIR = ROOT / "data" / "predictions"
OUTPUT_DIR = ROOT / "outputs"
DUCKDB_MEMORY_LIMIT = "6GB"

BASELINE_A, BASELINE_B = "baseline_seg", "baseline_cell"
SLICE_WEEK = 7
MIN_ROUTE_ROWS = 5000
METRICS_SQL = """
  COUNT(*) AS rows, AVG(ABS(err)) AS mae, SQRT(AVG(err * err)) AS rmse, MEDIAN(ABS(err)) AS median_ae,
  QUANTILE_CONT(ABS(err), 0.9) AS p90_ae, QUANTILE_CONT(ABS(err), 0.95) AS p95_ae, AVG(err) AS bias"""
SLICES = {
    "day_type": "day_type",
    "time_period": "time_period",
    "day_type_x_time_period": "day_type || ' ' || time_period",
    "segment_length": """CASE WHEN baseline_seg < 10 THEN '1_<10s' WHEN baseline_seg < 20 THEN '2_10-20s'
                              WHEN baseline_seg < 60 THEN '3_20-60s' ELSE '4_60s+' END""",
    "segment_history_rows": """CASE WHEN seg_n_hist < 100 THEN '1_<100' WHEN seg_n_hist < 1000 THEN '2_100-999'
                                    ELSE '3_1000+' END""",
    "trip_position": """CASE WHEN is_first_segment THEN 'first_segment' WHEN is_last_segment THEN 'last_segment'
                             ELSE 'other' END""",
    "baseline_b_level": "baseline_cell_level",
    "is_timepoint": "CAST(is_timepoint AS VARCHAR)",
    "has_gtfs_rt_arrival": "CAST(has_gtfs_rt_arrival AS VARCHAR)",
}


def build_scored(con: duckdb.DuckDBPyConnection) -> list[int]:
    """Long table `scored`: one row per (evaluation row, model) with err = prediction - target."""
    files = sorted(PRED_DIR.glob("week*.parquet"))
    weeks = [int(f.stem.removeprefix("week")) for f in files]
    assert weeks and max(weeks) <= 7, "only validation weeks 4-7 may be evaluated"
    preds = " UNION ALL ".join(
        f"SELECT {w} AS eval_week, row_id, model, pred FROM "
        f"(UNPIVOT (SELECT * FROM read_parquet('{f}')) ON COLUMNS(* EXCLUDE row_id) INTO NAME model VALUE pred)"
        for w, f in zip(weeks, files)
    )
    con.execute(
        f"""
        CREATE TABLE f AS
        SELECT * FROM read_parquet('{FEATURES_PATH}') WHERE week IN ({', '.join(map(str, weeks))});

        CREATE TABLE scored AS
        WITH all_preds AS (
          {preds}
          UNION ALL SELECT week, row_id, '{BASELINE_A}', {BASELINE_A} FROM f
          UNION ALL SELECT week, row_id, '{BASELINE_B}', {BASELINE_B} FROM f
        )
        SELECT f.*, p.model, p.pred, p.pred - f.tt AS err
        FROM f JOIN all_preds p ON p.row_id = f.row_id AND p.eval_week = f.week;
        """
    )
    # Every model must be scored on exactly the same rows of its evaluation week.
    check = con.execute(
        """
        SELECT s.week, s.model, COUNT(*) AS n, SUM((s.pred IS NULL OR isnan(s.pred))::INT) AS bad,
               ANY_VALUE(w.n_week) AS n_week
        FROM scored s JOIN (SELECT week, COUNT(*) AS n_week FROM f GROUP BY week) w USING (week)
        GROUP BY s.week, s.model
        """
    ).fetchdf()
    assert (check["n"] == check["n_week"]).all() and (check["bad"] == 0).all(), check
    return weeks


def add_baseline_differences(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    for baseline, label in [(BASELINE_A, "baseline_a"), (BASELINE_B, "baseline_b")]:
        ref = df.loc[df["model"] == baseline, keys + ["mae"]].rename(columns={"mae": "ref_mae"})
        df = df.merge(ref, on=keys, how="left")
        df[f"mae_diff_vs_{label}_s"] = df["mae"] - df["ref_mae"]
        df[f"mae_pct_vs_{label}"] = 100 * df[f"mae_diff_vs_{label}_s"] / df["ref_mae"]
        df = df.drop(columns="ref_mae")
    return df


BASELINE_INFO = {
    BASELINE_A: ("duckdb", "median lookup: segment -> route x hour -> global"),
    BASELINE_B: ("duckdb", "median lookup: segment x day type x period (>=10 rows) -> Baseline A chain"),
}


def add_model_info(df: pd.DataFrame) -> pd.DataFrame:
    """Attach library, target, rounds and training rows from the training logs (baselines: fixed text)."""
    runs = pd.concat([pd.read_csv(p) for p in sorted(OUTPUT_DIR.glob("training_runs_week*.csv"))])
    runs = runs.rename(columns={"eval_week": "week"})[["week", "model", "library", "target", "rounds", "n_train_rows"]]
    df = df.merge(runs, on=["week", "model"], how="left")
    for model, (library, target) in BASELINE_INFO.items():
        df.loc[df["model"] == model, ["library", "target"]] = [library, target]
    return df


def comparison(con: duckdb.DuckDBPyConnection, daily: pd.DataFrame) -> pd.DataFrame:
    per_week = con.execute(f"SELECT week, model, {METRICS_SQL} FROM scored GROUP BY week, model").fetchdf()
    per_week = add_baseline_differences(per_week, ["week"])
    days = (daily.assign(better=daily["mae_diff_vs_baseline_b_s"] < 0)
            .groupby(["week", "model"]).agg(days_better_than_baseline_b=("better", "sum"), n_days=("better", "size"))
            .reset_index())
    per_week = per_week.merge(days, on=["week", "model"])
    per_week = add_model_info(per_week)
    per_week["week"] = per_week["week"].astype(str)

    # Mean over evaluation weeks, only for models evaluated in every week (identical rows per week).
    n_weeks = per_week["week"].nunique()
    complete = per_week.groupby("model").filter(lambda g: len(g) == n_weeks)
    numeric = ["rows", "mae", "rmse", "median_ae", "p90_ae", "p95_ae", "bias", "mae_diff_vs_baseline_a_s",
               "mae_pct_vs_baseline_a", "mae_diff_vs_baseline_b_s", "mae_pct_vs_baseline_b"]
    mean = complete.groupby("model")[numeric].mean().reset_index()
    sums = complete.groupby("model")[["days_better_than_baseline_b", "n_days"]].sum().reset_index()
    mean = mean.merge(sums, on="model")
    mean = mean.merge(complete.drop_duplicates("model")[["model", "library", "target"]], on="model")
    mean["week"] = f"mean_weeks_{min(per_week['week'])}_to_{max(per_week['week'])}"
    result = pd.concat([per_week, mean], ignore_index=True)
    order = ["week", "model", "library", "target"] + numeric + ["days_better_than_baseline_b", "n_days",
                                                                 "rounds", "n_train_rows"]
    return result[order].sort_values(["week", "mae"])  # "4" < ... < "7" < "mean_..."


def daily_differences(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    daily = con.execute(
        "SELECT week, service_date, model, COUNT(*) AS rows, AVG(ABS(err)) AS mae FROM scored GROUP BY ALL"
    ).fetchdf()
    return add_baseline_differences(daily, ["week", "service_date"]).sort_values(["week", "service_date", "model"])


def daily_summary(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in daily.groupby("model"):
        for label in ["baseline_a", "baseline_b"]:
            d = g[f"mae_diff_vs_{label}_s"]
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5 if len(d) > 1 else float("nan")
            rows.append({"model": model, "vs": label, "weeks": ",".join(map(str, sorted(g["week"].unique()))),
                         "n_days": len(d), "mean_daily_diff_s": d.mean(), "sd_daily_diff_s": d.std(ddof=1),
                         "ci95_low_s": d.mean() - half, "ci95_high_s": d.mean() + half,
                         "days_better": int((d < 0).sum()), "worst_day_diff_s": d.max(), "best_day_diff_s": d.min()})
    return pd.DataFrame(rows)


def slices(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    frames = []
    for name, expr in SLICES.items():
        frames.append(con.execute(
            f"SELECT '{name}' AS slice, {expr} AS slice_value, model, {METRICS_SQL} "
            f"FROM scored WHERE week = {SLICE_WEEK} GROUP BY ALL"
        ).fetchdf())
    df = add_baseline_differences(pd.concat(frames, ignore_index=True), ["slice", "slice_value"])
    return df.sort_values(["slice", "slice_value", "mae"])


def routes(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    df = con.execute(
        f"""
        SELECT route_id, model, COUNT(*) AS rows, AVG(ABS(err)) AS mae
        FROM scored WHERE week = {SLICE_WEEK}
        GROUP BY ALL HAVING COUNT(*) >= {MIN_ROUTE_ROWS}
        """
    ).fetchdf()
    return add_baseline_differences(df, ["route_id"]).sort_values(["route_id", "mae"])


def write_csv(df: pd.DataFrame, name: str) -> None:
    path = OUTPUT_DIR / name
    df.to_csv(path, index=False, float_format="%.4f")
    print(f"wrote {path} ({len(df)} rows)")


def main() -> None:
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}'; SET preserve_insertion_order = false;")
    build_scored(con)
    daily = daily_differences(con)
    write_csv(daily, "daily_paired_differences.csv")
    write_csv(daily_summary(daily), "daily_paired_summary.csv")
    result = comparison(con, daily)
    write_csv(result, "model_comparison.csv")
    write_csv(slices(con), "metrics_by_slice.csv")
    write_csv(routes(con), "metrics_by_route.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(result[["week", "model", "mae", "rmse", "p90_ae", "mae_diff_vs_baseline_a_s",
                      "mae_diff_vs_baseline_b_s", "mae_pct_vs_baseline_b", "days_better_than_baseline_b"]].round(3))


if __name__ == "__main__":
    main()
