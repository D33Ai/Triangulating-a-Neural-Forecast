"""Render follow-up forecast scores and paired gains from stream-level CSV data."""

import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from plot_results import BLUE, INK, MUTED, RULE, TEAL, read_rows, save
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator


SCENARIOS = {
    "complementary": "Complementary\ndrift",
    "independent": "Independent\ndrift",
    "shifted": "Independent drift,\nshifted noise",
    "abrupt": "Abrupt\nswaps",
}
METHODS = {
    "mask_only": "Trained neural · mask only",
    "mask_q": "Trained neural · mask + reliability",
    "legacy_axis": "Frozen neural · legacy axis router",
    "frozen_continuous": "Frozen neural · continuous router",
    "fixed": "Numerical · fixed reliability",
    "binary_slow": "Numerical · binary, slow",
    "binary_fast": "Numerical · binary, fast",
    "grid_slow": "Numerical · 11 levels, slow",
    "grid_fast": "Numerical · 11 levels, fast",
    "complement7": "Numerical · complementary (7 states)",
    "independent": "Numerical · independent (7 × 7 states)",
}


def align(rows):
    seeds = sorted({int(row["seed"]) for row in rows})
    if not seeds:
        raise ValueError("No stream scores to plot.")
    by_id = {}
    for row in rows:
        key = (int(row["seed"]), row["scenario"], row["method"])
        if key in by_id:
            raise ValueError(f"Duplicate seed, scenario and method: {key}")
        by_id[key] = float(row["mse"])
    scores = {
        method: np.array([[by_id[seed, scenario, method] for seed in seeds]
                          for scenario in SCENARIOS])
        for method in METHODS
    }
    return scores, len(seeds)


def draw(rows, path):
    scores, n = align(rows)
    # A draw selects whole streams, paired across methods. This matches the
    # repository's interval() function, including its RNG and quantile method.
    draws = np.random.default_rng(208411).integers(n, size=(5000, n))
    with mpl.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "svg.fonttype": "none", "svg.hashsalt": "drift-followup-v1",
    }):
        fig = plt.figure(figsize=(10.8, 8.8))
        grid = fig.add_gridspec(2, 2, left=.315, right=.976, top=.805, bottom=.061,
                                hspace=.53, wspace=.21, height_ratios=(1.03, 2.25))
        title = "Forecasting with sensor outages and shifting reliability"
        fig.text(.034, .962, title, fontsize=20, weight="bold", va="top")
        fig.text(.034, .916, f"{n} held-out synthetic streams per condition. Each paired gain is a decrease in "
                 "endpoint mean squared error (cells²).", color=MUTED, va="top")
        fig.text(.034, .861, "Paired gains", fontsize=13, weight="bold")
        y = np.arange(len(SCENARIOS))
        comparisons = [
            ("mask_only", "mask_q", "Add reliability to the neural forecast", BLUE),
            ("complement7", "independent", "Model each sensor independently", TEAL),
        ]
        for col, (baseline, method, label, color) in enumerate(comparisons):
            ax = fig.add_subplot(grid[0, col])
            diffs = scores[baseline] - scores[method]
            lo, hi = np.quantile(diffs[:, draws].mean(axis=-1), [.025, .975], axis=1)
            ax.axvline(0, color=MUTED, linewidth=.9)
            ax.hlines(y, lo, hi, lw=2, color=color)
            ax.scatter(diffs.mean(axis=1), y, s=26, zorder=3, color=color)
            ax.grid(axis="x", color=RULE, lw=.6, alpha=.8)
            ax.set_axisbelow(True)
            ax.set(yticks=y, ylim=(len(y)-.55, -.45), xlabel="MSE decrease (cells²)")
            if col == 0:
                ax.set_yticklabels([label.replace("\n", " ") for label in SCENARIOS.values()])
            else:
                ax.tick_params(labelleft=False)
            ax.set_title(label, loc="left", fontsize=10.6, weight="bold", pad=10)
            ax.margins(x=.12)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.tick_params(length=0, pad=5)
            ax.spines[:].set_visible(False)

        matrix = fig.add_subplot(grid[1, :])
        means = np.array([score.mean(axis=1) for score in scores.values()])
        nmethods, nconditions = means.shape
        colors = LinearSegmentedColormap.from_list("mse", ["#f4f8f7", "#a9cfc8", "#5aa398"])
        matrix.pcolormesh(np.arange(nconditions+1)-.5, np.arange(nmethods+1)-.5, means,
                          cmap=colors, vmin=0, vmax=means.max(), shading="flat",
                          edgecolors="white", linewidth=.85)
        matrix.set(xlim=(-.5, nconditions-.5), ylim=(nmethods-.5, -.5),
                   xticks=np.arange(nconditions), xticklabels=SCENARIOS.values(),
                   yticks=np.arange(nmethods), yticklabels=METHODS.values())
        matrix.xaxis.tick_top()
        matrix.tick_params(length=0, pad=6)
        matrix.spines[:].set_visible(False)
        for y_cut in (1.5, 3.5, 8.5):
            matrix.axhline(y_cut, color="white", lw=3)
        for row, row_means in enumerate(means):
            for col, value in enumerate(row_means):
                matrix.text(col, row, f"{value:.3f}", ha="center", va="center", fontsize=10.5)
        legend_y = matrix.get_position().y1 + .070
        fig.text(.034, legend_y + .026, "Endpoint forecast error", fontsize=13, weight="bold")
        fig.text(.034, legend_y - .005, "Lower values and lighter cells indicate smaller errors. "
                 "Trained neural scores average three training runs.", color=MUTED, fontsize=9.6)
        fig.text(.034, .018, "Gain intervals use 5,000 paired bootstrap resamples of independent streams. "
                 "Positive values favor the added feature or independent sensor model.",
                 color=MUTED, fontsize=9)
        save(fig, path, title, "Paired gains from supplying sensor reliability to the neural head "
             "and from modeling the two sensors independently, followed by endpoint MSE for "
             "eleven primary and reference approaches over four scenarios with burst outages.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    draw(read_rows(args.results / "stream_scores.csv"), args.out / "results.svg")


if __name__ == "__main__":
    main()
