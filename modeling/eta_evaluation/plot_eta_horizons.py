"""Plot multi-horizon ETA performance from the existing aggregate tables (no model, prediction or raw data is read).

Inputs: outputs/paired_comparison_by_horizon.csv, outputs/coverage_by_horizon.csv (from eta_evaluation.py; weeks 4-7).
Output: figures/eta_horizon_performance.png. Every value shown is read from the CSVs, only rounded.
Run: uv run python modeling/eta_evaluation/plot_eta_horizons.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


ROOT = Path(__file__).resolve().parent
FIGURE_PATH = ROOT / "figures" / "eta_horizon_performance.png"
COLOR_MODEL, COLOR_BASELINE = "#2a78d6", "#eb6834"  # same as modeling/error_analysis/error_analysis.py
INK, MUTED, GRID = "#0b0b0b", "#62615c", "#e1e0d9"
BAR_WIDTH = 0.3


def style(ax: plt.Axes) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    paired = pd.read_csv(ROOT / "outputs" / "paired_comparison_by_horizon.csv")
    coverage = pd.read_csv(ROOT / "outputs" / "coverage_by_horizon.csv")
    df = paired.merge(coverage, on="h", validate="1:1")
    assert (df["n_windows"] == df["complete_windows"]).all()

    x = list(range(len(df)))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1.45, 1])
    for offset, col, color, label in [(-0.17, "mae_baseline_b_s", COLOR_BASELINE, "Baseline B"),
                                      (0.17, "mae_lgbm_s", COLOR_MODEL, "LightGBM (residual on B)")]:
        bars = ax1.bar([i + offset for i in x], df[col], BAR_WIDTH, color=color, label=label)
        ax1.bar_label(bars, fmt="%.1f", fontsize=8.5, color=INK, padding=2)
    ax1.set_ylabel("ETA MAE (s)", color=MUTED, fontsize=9)
    ax1.set_title("ETA MAE by horizon (lower is better)", loc="left", fontsize=11, color=INK)
    ax1.legend(frameon=False, fontsize=9, loc="upper left")
    ax1.set_xticks(x, [f"{h} stop{'s' if h > 1 else ''}\n{n / 1e6:.2f}M windows\n{c:.1f}% coverage"
                       for h, n, c in zip(df["h"], df["n_windows"], df["pct_of_candidates"])])

    bars = ax2.bar(x, -df["mae_diff_pct"], BAR_WIDTH, color=COLOR_MODEL)
    ax2.bar_label(bars, fmt="%.1f%%", fontsize=9, color=INK, padding=2)
    ax2.set_ylabel("MAE reduction vs Baseline B (%)", color=MUTED, fontsize=9)
    ax2.set_title("LightGBM MAE reduction", loc="left", fontsize=11, color=INK)
    ax2.set_xticks(x, [f"{h} stop{'s' if h > 1 else ''}" for h in df["h"]])
    ax2.set_ylim(0, 8)
    for ax in (ax1, ax2):
        style(ax)
    fig.text(0.01, 0.01, "Development weeks 4-7 (28 days). Complete windows only; coverage = complete / candidate windows. "
             "Window populations differ by horizon.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    FIGURE_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=150)
    print(f"wrote {FIGURE_PATH}")


if __name__ == "__main__":
    main()
