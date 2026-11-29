"""Train Ridge, LightGBM and XGBoost on the as-of feature table and save evaluation-week predictions.

Input: modeling/data/features.parquet (from build_features.py; weeks 2-7 only).
Outputs:
- modeling/data/predictions/week{k}.parquet: row_id + one prediction column per model, for evaluation week k.
- modeling/outputs/training_runs_week{k}.csv: one row per model with rows, rounds, holdout MAE, time, params.
- modeling/outputs/feature_importance_week7.csv, ridge_coefficients_week7.csv: fitted week-7 models.
- modeling/outputs/environment.json: package versions and global settings.
- modeling/artifacts/: week-7 GBM model files (not version-controlled).

Protocol (expanding-window rolling origin; week 8 is not in the input):
- Evaluation week k in EVAL_WEEKS. Training rows: weeks FIRST_TRAIN_WEEK..k-1. Week 1 is history only.
- GBM early stopping: fit on weeks FIRST_TRAIN_WEEK..k-2, stop on week k-1 (temporal holdout), then refit on
  all training weeks with the selected number of rounds. Week k is never used for fitting or stopping.
- Residual models predict tt - reference (Baseline A `baseline_seg` or Baseline B `baseline_cell`);
  final prediction = reference + predicted residual. Direct models predict tt.
- Missing predictors: GBMs use NaN natively (only plan_tt and seg_p90_hist can be missing).
  Ridge imputes plan_tt with the training median (+ has_plan indicator) and seg_p90_hist with baseline_seg.
- Targets are never capped or transformed.

macOS: the LightGBM/XGBoost wheels need libomp. If it is not installed system-wide, run with
DYLD_FALLBACK_LIBRARY_PATH pointing at the copy bundled with scikit-learn (see modeling/README.md).
Smoke test: SMOKE_TEST=1 uses a 2% trip sample, week 7 only, few rounds, and writes to modeling/artifacts/smoke/.
"""

from __future__ import annotations

import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
FEATURES_PATH = ROOT / "data" / "features.parquet"
SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"
PRED_DIR = ROOT / ("artifacts/smoke/predictions" if SMOKE_TEST else "data/predictions")
OUTPUT_DIR = ROOT / ("artifacts/smoke" if SMOKE_TEST else "outputs")
MODEL_DIR = ROOT / "artifacts"

EVAL_WEEKS = (7,) if SMOKE_TEST else (7, 6, 5, 4)  # 7 = primary validation; 4-6 = rolling origin
FIRST_TRAIN_WEEK = 2
SMOKE_TRIP_FRACTION = 0.02
SEED = 42
N_THREADS = 6
MAX_ROUNDS = 30 if SMOKE_TEST else 3000
EARLY_STOPPING_ROUNDS = 50

CATEGORICAL = ["route_id", "day_type", "time_period"]
NUMERIC = [
    "direction_id", "stop_sequence", "is_timepoint", "plan_tt", "minute_of_day", "dow", "is_holiday",
    "baseline_seg", "baseline_cell", "seg_p90_hist", "seg_n_hist", "cell_n_hist",
]
GBM_FEATURES = CATEGORICAL + NUMERIC
# Columns that are measured at or after the target event, or identify time/rows: never features.
NOT_FEATURES = {"tt", "row_id", "week", "service_date", "trip_id", "vehicle_label", "t0_sec",
                "is_first_segment", "is_last_segment", "has_gtfs_rt_arrival", "baseline_cell_level"}
DAY_TYPES = ["Weekday", "Saturday", "Sunday"]
TIME_PERIODS = ["1_early", "2_am_peak", "3_midday", "4_pm_peak", "5_evening", "6_night"]

LGB_PARAMS = {
    "objective": "l1", "learning_rate": 0.1, "num_leaves": 127, "min_data_in_leaf": 200,
    "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "max_bin": 255,
    "cat_smooth": 10, "num_threads": N_THREADS, "seed": SEED, "deterministic": True, "force_row_wise": True,
    "verbose": -1,
}
XGB_PARAMS = {
    "objective": "reg:absoluteerror", "eta": 0.1, "max_depth": 8, "min_child_weight": 200, "subsample": 0.8,
    "colsample_bytree": 0.9, "reg_lambda": 1.0, "max_bin": 256, "tree_method": "hist", "nthread": N_THREADS,
    "seed": SEED, "eval_metric": "mae",
}
RIDGE_ALPHA = 1.0
RIDGE_REFERENCE_CELL = ("Weekday", "3_midday")
# (model name, library, residual reference column or None for direct prediction)
GBM_MODELS = [
    ("lgbm_direct", "lightgbm", None),
    ("lgbm_resid_seg", "lightgbm", "baseline_seg"),
    ("lgbm_resid_cell", "lightgbm", "baseline_cell"),
    ("xgb_direct", "xgboost", None),
    ("xgb_resid_seg", "xgboost", "baseline_seg"),
    ("xgb_resid_cell", "xgboost", "baseline_cell"),
]
RIDGE_MODELS = [("ridge_resid_seg", "baseline_seg"), ("ridge_resid_cell", "baseline_cell")]
# XGBoost reg:absoluteerror is ~5x slower per round than LightGBM l1 here (~1.3 s per round on 8M rows), so on
# the rolling-origin weeks only the XGBoost variant with the lowest week-7 validation MAE is repeated.
SKIP_ON_ROLLING_ORIGIN_WEEKS = {"xgb_direct", "xgb_resid_seg"}


def load_features() -> pd.DataFrame:
    columns = ["row_id", "week", "tt", *GBM_FEATURES]
    sample = f"WHERE hash(service_date, trip_id) % 1000 < {SMOKE_TRIP_FRACTION * 1000:.0f}" if SMOKE_TEST else ""
    df = duckdb.sql(f"SELECT {', '.join(columns)} FROM read_parquet('{FEATURES_PATH}') {sample}").fetchdf()
    assert df["week"].max() <= 7, "week 8 must not be in the modeling input"
    for col in NUMERIC + ["tt"]:
        df[col] = df[col].astype("float32")
    # Fixed category lists so integer codes are identical in every train/evaluation subset.
    df["route_id"] = pd.Categorical(df["route_id"], categories=sorted(df["route_id"].unique()))
    df["day_type"] = pd.Categorical(df["day_type"], categories=DAY_TYPES)
    df["time_period"] = pd.Categorical(df["time_period"], categories=TIME_PERIODS)
    return df


def train_lightgbm(train: pd.DataFrame, valid: pd.DataFrame, full: pd.DataFrame, target) -> tuple:
    """Early-stop on `valid`, then refit on `full` with the selected rounds. `target` maps a frame to y."""
    d_train = lgb.Dataset(train[GBM_FEATURES], target(train), categorical_feature=CATEGORICAL, free_raw_data=True)
    d_valid = lgb.Dataset(valid[GBM_FEATURES], target(valid), reference=d_train)
    probe = lgb.train(LGB_PARAMS, d_train, MAX_ROUNDS, valid_sets=[d_valid],
                      callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
    rounds, holdout_mae = probe.best_iteration, probe.best_score["valid_0"]["l1"]
    d_full = lgb.Dataset(full[GBM_FEATURES], target(full), categorical_feature=CATEGORICAL)
    model = lgb.train(LGB_PARAMS, d_full, rounds)
    return model, rounds, holdout_mae


def train_xgboost(train: pd.DataFrame, valid: pd.DataFrame, full: pd.DataFrame, target) -> tuple:
    d_train = xgb.QuantileDMatrix(train[GBM_FEATURES], target(train), enable_categorical=True,
                                  max_bin=XGB_PARAMS["max_bin"])
    d_valid = xgb.QuantileDMatrix(valid[GBM_FEATURES], target(valid), enable_categorical=True, ref=d_train)
    probe = xgb.train(XGB_PARAMS, d_train, MAX_ROUNDS, evals=[(d_valid, "valid")],
                      early_stopping_rounds=EARLY_STOPPING_ROUNDS, verbose_eval=False)
    rounds, holdout_mae = probe.best_iteration + 1, probe.best_score
    del d_train, d_valid, probe
    d_full = xgb.QuantileDMatrix(full[GBM_FEATURES], target(full), enable_categorical=True,
                                 max_bin=XGB_PARAMS["max_bin"])
    model = xgb.train(XGB_PARAMS, d_full, rounds)
    return model, rounds, holdout_mae


def predict_gbm(model, library: str, frame: pd.DataFrame) -> np.ndarray:
    if library == "lightgbm":
        return model.predict(frame[GBM_FEATURES], num_threads=N_THREADS)
    return model.predict(xgb.DMatrix(frame[GBM_FEATURES], enable_categorical=True))


def ridge_matrix(frame: pd.DataFrame, plan_tt_fill: float) -> tuple[np.ndarray, list[str]]:
    """Dense float64 design matrix: day type x time period one-hot (17 columns; reference level Weekday|midday
    is dropped to avoid exact collinearity with the intercept) plus 10 numeric/binary columns.
    float64 matters: with ~10M rows a float32 solve of the normal equations was numerically unstable."""
    cell = frame["day_type"].astype(str) + "|" + frame["time_period"].astype(str)
    levels = [f"{d}|{t}" for d in DAY_TYPES for t in TIME_PERIODS if (d, t) != RIDGE_REFERENCE_CELL]
    onehot = np.stack([(cell == level).to_numpy(np.float64) for level in levels], axis=1)
    numeric = pd.DataFrame({
        "baseline_seg": frame["baseline_seg"],
        "baseline_cell": frame["baseline_cell"],
        "seg_p90_hist": frame["seg_p90_hist"].fillna(frame["baseline_seg"]),
        "log1p_seg_n_hist": np.log1p(frame["seg_n_hist"]),
        "plan_tt": frame["plan_tt"].fillna(plan_tt_fill),
        "has_plan": frame["plan_tt"].notna().astype(np.float32),
        "stop_sequence": frame["stop_sequence"],
        "is_timepoint": frame["is_timepoint"],
        "direction_id": frame["direction_id"],
        "is_holiday": frame["is_holiday"],
    })
    names = [f"day_type_time_period={level}" for level in levels] + list(numeric.columns)
    return np.hstack([onehot, numeric.to_numpy(np.float64)]), names


def train_ridge(full: pd.DataFrame, reference: str) -> tuple:
    plan_tt_fill = float(full["plan_tt"].median())
    X, names = ridge_matrix(full, plan_tt_fill)
    scaler = StandardScaler().fit(X)
    model = Ridge(alpha=RIDGE_ALPHA).fit(scaler.transform(X), full["tt"] - full[reference])
    return model, scaler, plan_tt_fill, names


def run_fold(df: pd.DataFrame, eval_week: int) -> None:
    full = df[df["week"].between(FIRST_TRAIN_WEEK, eval_week - 1)]
    train = df[df["week"].between(FIRST_TRAIN_WEEK, eval_week - 2)]
    valid = df[df["week"] == eval_week - 1]
    evaluation = df[df["week"] == eval_week]
    assert full["week"].max() < eval_week and len(evaluation) > 0
    predictions = pd.DataFrame({"row_id": evaluation["row_id"].to_numpy()})
    runs: list[dict] = []
    base = {"eval_week": eval_week, "train_weeks": f"{FIRST_TRAIN_WEEK}-{eval_week - 1}",
            "n_train_rows": len(full), "n_eval_rows": len(evaluation)}

    for name, reference in RIDGE_MODELS:
        start = time.time()
        model, scaler, plan_tt_fill, names = train_ridge(full, reference)
        X_eval, _ = ridge_matrix(evaluation, plan_tt_fill)
        predictions[name] = evaluation[reference].to_numpy() + model.predict(scaler.transform(X_eval))
        runs.append({**base, "model": name, "library": "sklearn", "target": f"tt - {reference}",
                     "early_stopping_train_weeks": "", "early_stopping_holdout_week": "", "rounds": "",
                     "holdout_mae": "", "fit_seconds": round(time.time() - start, 1),
                     "params": json.dumps({"alpha": RIDGE_ALPHA, "plan_tt_fill": plan_tt_fill})})
        if eval_week == 7 and not SMOKE_TEST:
            coefs = pd.DataFrame({"feature": names, "coef_standardized": model.coef_,
                                  "train_mean": scaler.mean_, "train_std": scaler.scale_})
            coefs.loc[len(coefs)] = ["intercept", model.intercept_, np.nan, np.nan]
            coefs.to_csv(OUTPUT_DIR / f"ridge_coefficients_week7_{name}.csv", index=False)
        print(f"week {eval_week} {name}: {time.time() - start:.0f}s", flush=True)

    importances = []
    for name, library, reference in GBM_MODELS:
        if eval_week != 7 and name in SKIP_ON_ROLLING_ORIGIN_WEEKS:
            continue
        start = time.time()
        if reference is None:
            target = lambda f: f["tt"]  # noqa: E731
        else:
            target = lambda f, r=reference: f["tt"] - f[r]  # noqa: E731
        trainer = train_lightgbm if library == "lightgbm" else train_xgboost
        model, rounds, holdout_mae = trainer(train, valid, full, target)
        offset = 0.0 if reference is None else evaluation[reference].to_numpy()
        predictions[name] = offset + predict_gbm(model, library, evaluation)
        params = LGB_PARAMS if library == "lightgbm" else XGB_PARAMS
        runs.append({**base, "model": name, "library": library,
                     "target": "tt" if reference is None else f"tt - {reference}",
                     "early_stopping_train_weeks": f"{FIRST_TRAIN_WEEK}-{eval_week - 2}",
                     "early_stopping_holdout_week": eval_week - 1, "rounds": rounds,
                     "holdout_mae": round(float(holdout_mae), 4), "fit_seconds": round(time.time() - start, 1),
                     "params": json.dumps({**params, "max_rounds": MAX_ROUNDS,
                                           "early_stopping_rounds": EARLY_STOPPING_ROUNDS})})
        if eval_week == 7 and not SMOKE_TEST:
            if library == "lightgbm":
                model.save_model(str(MODEL_DIR / f"{name}_week7.txt"))
                gain = model.feature_importance("gain")
                importances.append(pd.DataFrame({"model": name, "feature": GBM_FEATURES,
                                                 "gain_share": gain / gain.sum()}))
            else:
                model.save_model(str(MODEL_DIR / f"{name}_week7.json"))
                gain = model.get_score(importance_type="total_gain")
                total = sum(gain.values())
                importances.append(pd.DataFrame({"model": name, "feature": GBM_FEATURES,
                                                 "gain_share": [gain.get(f, 0.0) / total for f in GBM_FEATURES]}))
        print(f"week {eval_week} {name}: rounds={rounds} holdout_mae={holdout_mae:.3f} "
              f"{time.time() - start:.0f}s", flush=True)
        del model

    if importances:
        pd.concat(importances).to_csv(OUTPUT_DIR / "feature_importance_week7.csv", index=False)
    con = duckdb.connect()
    con.register("predictions", predictions)
    con.execute(f"COPY predictions TO '{PRED_DIR / f'week{eval_week}.parquet'}' (FORMAT parquet)")
    con.close()
    pd.DataFrame(runs).to_csv(OUTPUT_DIR / f"training_runs_week{eval_week}.csv", index=False)


def main() -> None:
    for path in (PRED_DIR, OUTPUT_DIR, MODEL_DIR):
        path.mkdir(parents=True, exist_ok=True)
    assert not set(GBM_FEATURES) & NOT_FEATURES, "a non-feature column is in the feature list"
    environment = {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {p: version(p) for p in ["duckdb", "pandas", "numpy", "scikit-learn", "lightgbm", "xgboost"]},
        "seed": SEED, "n_threads": N_THREADS, "eval_weeks": EVAL_WEEKS, "first_train_week": FIRST_TRAIN_WEEK,
        "smoke_test": SMOKE_TEST, "gbm_features": GBM_FEATURES, "categorical": CATEGORICAL,
    }
    (OUTPUT_DIR / "environment.json").write_text(json.dumps(environment, indent=2))
    df = load_features()
    print(f"loaded {len(df)} rows", flush=True)
    for eval_week in EVAL_WEEKS:
        run_fold(df, eval_week)


if __name__ == "__main__":
    main()
