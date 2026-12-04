"""Render both pilot figures from the committed CSV outputs, without running a model."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np


HERE = Path(__file__).resolve().parent
CONDITIONS = {
    "nominal": "Nominal",
    "abrupt": "Abrupt swap",
    "drift": "Drift",
    "dropout": "Dropout",
    "drift_dropout": "Drift + dropout",
}
METHODS = {
    "legacy_current": "Legacy · whole, current only",
    "legacy_whole": "Legacy · whole, with history",
    "legacy_axis": "Legacy · per axis, with history",
    "neural_fixed": "Frozen networks · fixed",
    "neural_binary": "Frozen networks · binary",
    "neural_continuous": "Frozen networks · continuous",
    "numeric_fixed": "Numerical · fixed",
    "numeric_binary": "Numerical · binary",
    "numeric_continuous": "Numerical · continuous",
    "oracle_numeric": "Oracle · known reliability",
}
INK = "#192d37"
MUTED = "#51616a"
RULE = "#c7d1d3"
TEAL = "#007769"
RUST = "#aa5528"
BLUE = "#557495"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig, path, title, description):
    fig.savefig(path, format="svg", facecolor="white", metadata={
        "Title": title, "Description": description, "Date": None,
    })
    plt.close(fig)
    # Matplotlib emits trailing spaces in SVG paths. Keep committed text canonical.
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


def score_array(rows):
    """Align every comparison by seed before computing means and paired differences."""
    seeds = sorted({int(row["seed"]) for row in rows})
    if not seeds:
        raise ValueError("The score file has no streams.")
    index = {}
    for row in rows:
        key = int(row["seed"]), row["scenario"], row["method"]
        if key in index:
            raise ValueError(f"Duplicate score: {key}")
        index[key] = float(row["mse"])
    return np.array([[[index[seed, condition, method] for seed in seeds]
                      for condition in CONDITIONS] for method in METHODS])


def forecast_error(rows, path):
    scores = score_array(rows)
    mean = scores.mean(axis=-1)
    n = scores.shape[-1]
    methods = list(METHODS)
    x = np.arange(len(CONDITIONS))
    fig = plt.figure(figsize=(11.4, 8.4))
    fig.subplots_adjust(left=.315, right=.976, top=.825, bottom=.155, hspace=.53)
    matrix, gains = fig.subplots(2, 1, gridspec_kw={"height_ratios": (2.9, 1.1)})
    title = "Endpoint forecast error under sensor faults"
    fig.text(.035, .957, title, fontsize=22, weight="bold", va="top")
    fig.text(.035, .902, f"Mean squared coordinate error (cells²) across {n} held-out streams. "
             "Lower values and lighter cells indicate smaller errors.", color=MUTED, va="top")

    colors = LinearSegmentedColormap.from_list("mse", ["#f3f8f7", "#97c8bf", "#4f9f93"])
    matrix.pcolormesh(np.arange(6)-.5, np.arange(11)-.5, mean, shading="flat",
                      cmap=colors, vmin=0, vmax=mean.max(), edgecolors="white", linewidth=.85)
    matrix.set(ylim=(9.5, -.5), xlim=(-.5, 4.5), xticks=x, xticklabels=CONDITIONS.values(),
               yticks=np.arange(len(METHODS)), yticklabels=METHODS.values())
    matrix.xaxis.tick_top()
    matrix.tick_params(axis="both", length=0, pad=6)
    for row, values in enumerate(mean):
        for col, value in enumerate(values):
            matrix.text(col, row, f"{value:.3f}", ha="center", va="center", color="#112a2e",
                        fontsize=11)
    for y in (2.5, 5.5, 8.5):
        matrix.axhline(y, color="white", lw=3.0)
    matrix.spines[:].set_visible(False)

    # Draw complete streams, preserving the pairing of methods in each condition.
    # The seed and percentile convention match the upstream adaptive_fusion interval.
    rng = np.random.default_rng(208411)
    draws = rng.integers(n, size=(5000, n))
    gains.set_title("Change from binary to continuous reliability", loc="left", weight="bold", pad=10)
    for family, label, offset, marker, color in (
        ("neural", "Frozen networks", -.09, "o", BLUE),
        ("numeric", "Numerical", .09, "D", TEAL),
    ):
        deltas = scores[methods.index(family + "_binary")] - scores[methods.index(family + "_continuous")]
        lo, hi = np.quantile(deltas[:, draws].mean(axis=-1), [.025, .975], axis=1)
        gains.vlines(x+offset, lo, hi, color=color, lw=2)
        gains.plot(x+offset, deltas.mean(axis=1), ls="none", marker=marker, color=color, label=label)
    gains.axhline(0, color=MUTED, lw=1, zorder=0)
    gains.grid(axis="y", color=RULE, linewidth=.6, alpha=.8)
    gains.set_axisbelow(True)
    gains.set(xticks=x, xticklabels=CONDITIONS.values(), xlim=(-.5, 4.5), ylabel="MSE decrease\n(cells²)")
    gains.margins(y=.24)
    gains.spines[["right", "top", "left"]].set_visible(False)
    gains.spines["bottom"].set_color(RULE)
    gains.tick_params(length=0, pad=6)
    gains.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.24), fontsize=9.5)
    fig.text(.035, .045, "Positive differences favor continuous reliability. Bars give paired 95% "
             "percentile intervals from 5,000 stream bootstraps.", color=MUTED, fontsize=9.5)
    save(fig, path, title, "Top: stream-averaged endpoint MSE for the three original routers, "
         "matched neural and numerical forecasters, and a known-reliability oracle. "
         "Bottom: mean binary minus continuous MSE and paired 95% bootstrap intervals.")


def missing_flag(value):
    if value in ("1", "True", "true", "1.0"):
        return True
    if value in ("0", "False", "false", "0.0"):
        return False
    raise ValueError(f"Unrecognized outage flag: {value!r}")


def reliability_trace(rows, path):
    eligible = [row for row in rows if row["scenario"] == "drift_dropout"]
    seed = min(int(row["seed"]) for row in eligible)
    ordered = sorted((r for r in eligible if int(r["seed"]) == seed), key=lambda r: int(r["episode"]))
    episodes = np.array([int(r["episode"]) for r in ordered])
    if len(episodes) > 1 and not np.all(np.diff(episodes) == 1):
        raise ValueError("Expected a continuous episode sequence for the trace.")
    fig, (ax_x, ax_y, mask) = plt.subplots(3, 1, sharex=True, figsize=(11.4, 6.9),
        gridspec_kw={"height_ratios": (2.8, 2.8, 1.05)})
    fig.subplots_adjust(left=.11, right=.975, top=.755, bottom=.16, hspace=.45)
    title = "Tracking camera reliability through intermittent outages"
    fig.text(.035, .955, title, fontsize=21, weight="bold", va="top")
    fig.text(.035, .891, f"Drift + dropout, first held-out stream (seed {seed}). Each forecast uses readings "
             "available through its episode.", color=MUTED, va="top")
    series = [
        ("legacy_q_", "Legacy per-axis proxy", BLUE, ":", 1.15, .8),
        ("binary_q_", "Matched binary", RUST, "-", 1.0, .8),
        ("continuous_q_", "Matched continuous", TEAL, "-", 2.3, 1.0),
        ("q_", "Simulator truth", INK, "--", 1.7, 1.0),
    ]
    for ax, direction, label in ((ax_x, "x", "Horizontal"), (ax_y, "y", "Vertical")):
        for prefix, _, color, style, width, alpha in series:
            values = [float(row[prefix + direction]) for row in ordered]
            ax.plot(episodes, values, color=color, linestyle=style, lw=width, alpha=alpha)
        ax.set(ylim=(-.03, 1.03), yticks=[0, .5, 1], ylabel="Camera q")
        ax.set_title(label, loc="left", fontsize=11.5, weight="bold", pad=6)
        ax.grid(axis="y", color=RULE, linewidth=.65)
        ax.tick_params(which="both", length=0, pad=5)
        ax.spines[:].set_visible(False)
    handles = [Line2D([0], [0], color=c, ls=ls, lw=max(w, 1.7)) for _, _, c, ls, w, _ in series]
    fig.legend(handles, [r[1] for r in series], loc="upper left", bbox_to_anchor=(.035, .849),
               ncol=4, frameon=False, fontsize=9.5, handlelength=2.6, columnspacing=1.6)
    for y, field in [(1, "camera_missing"), (0, "telemetry_missing")]:
        mask.add_patch(Rectangle((episodes[0]-.5, y-.24), len(episodes), .48,
                                 facecolor="#edf1f2", edgecolor="none"))
        missing = np.array([missing_flag(row[field]) for row in ordered])
        mask.bar(episodes[missing], np.full(missing.sum(), .48), width=1., bottom=y-.24,
                 linewidth=0, color=MUTED)
    mask.set(ylim=(-.48, 1.48), yticks=(0, 1), yticklabels=("Telemetry", "Camera"),
             xlim=(episodes[0]-.5, episodes[-1]+.5), xlabel="Episode")
    mask.set_title("Shaded segments mark a sensor outage", loc="left", fontsize=10, weight="bold", pad=5)
    mask.spines[:].set_visible(False)
    mask.tick_params(length=0, pad=3)
    fig.text(.035, .035, "q is the camera’s reliable-noise mixture fraction on one axis. The legacy line "
             "is a routing-weight proxy. The dashed truth is used for evaluation.", fontsize=9.3, color=MUTED)
    save(fig, path, title, "Two panels show horizontal and vertical simulated camera reliability "
         "and three online estimates on the first held-out drift-plus-dropout stream. "
         "Aligned lanes mark missing camera or telemetry readings.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK,
                         "svg.fonttype": "none", "svg.hashsalt": "continuous-drift-pilot-1"}):
        forecast_error(read_rows(args.results / "stream_scores.csv"), args.out / "forecast_error.svg")
        reliability_trace(read_rows(args.results / "trace.csv"), args.out / "reliability_trace.svg")


if __name__ == "__main__":
    main()
