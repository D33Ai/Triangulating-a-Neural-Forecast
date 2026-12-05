"""Chart endpoint MSE and online model probabilities in the noise-law check."""

import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from plot_results import BLUE, INK, MUTED, RULE, RUST, TEAL, read_rows, save
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


LAWS = ("nominal", "midpoint", "wide")
METHODS = {
    "mask_only": "Trained neural · mask only",
    "nominal": "Assume nominal noise",
    "midpoint": "Assume midpoint noise",
    "wide": "Assume wide noise",
    "adaptive": "Adaptive two-law forecast",
}
STYLES = (("Nominal", BLUE, "-"), ("Midpoint", RUST, "--"), ("Wide", TEAL, ":"))
TRACE_SEED = 1506001


def means(rows):
    seeds = sorted({int(r["seed"]) for r in rows})
    if not seeds:
        raise ValueError("No noise-law scores.")
    index = {(int(r["seed"]), r["law"], r["method"]): float(r["mse"]) for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate noise-law scores.")
    matrix = [[np.mean([index[seed, law, method] for seed in seeds]) for law in LAWS]
              for method in METHODS]
    return np.array(matrix), len(seeds)


def draw(score_rows, trace_rows, path):
    matrix, n = means(score_rows)
    traces = {}
    for law in LAWS:
        selected = sorted([r for r in trace_rows if int(r["seed"]) == TRACE_SEED and r["law"] == law],
                          key=lambda r: int(r["episode"]))
        episodes = np.array([int(r["episode"]) for r in selected])
        weight = np.array([float(r["p_wide"]) for r in selected])
        if not len(episodes) or np.any(np.diff(episodes) != 1) or not np.all((weight >= 0) & (weight <= 1)):
            raise ValueError("Invalid episode numbers or model weights in the first confirmatory stream.")
        traces[law] = episodes, weight

    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "svg.fonttype": "none", "svg.hashsalt": "drift-followup-law-v1"}):
        fig = plt.figure(figsize=(10.6, 6.8))
        title = "Forecasting under an unknown sensor noise law"
        fig.text(.035, .955, title, fontsize=20, weight="bold", va="top")
        fig.text(.035, .887, "The adaptive forecast assigns probability to nominal and wide sensor noise. "
                 "The midpoint law lies outside that candidate set.", color=MUTED, fontsize=10.2)
        fig.text(.035, .817, "Endpoint forecast error", fontsize=13, weight="bold")
        fig.text(.035, .778, f"Mean squared coordinate error (cells²) across {n} held-out streams. "
                 "Columns show the true noise law. Lower is better.", color=MUTED, fontsize=10)
        table = fig.add_axes([.284, .502, .676, .197])
        colors = LinearSegmentedColormap.from_list("mse", ["#f4f8f7", "#a9cfc8", "#5aa398"])
        table.pcolormesh(np.arange(len(LAWS)+1)-.5, np.arange(len(METHODS)+1)-.5, matrix,
                         cmap=colors, vmin=0, vmax=matrix.max(), edgecolors="white", linewidth=1.1)
        table.set(xlim=(-.5, 2.5), ylim=(len(METHODS)-.5, -.5),
                  xticks=np.arange(3), xticklabels=[law.title() for law in LAWS],
                  yticks=np.arange(len(METHODS)), yticklabels=list(METHODS.values()))
        table.tick_params(length=0, pad=7)
        table.xaxis.tick_top()
        table.spines[:].set_visible(False)
        for split in (.5, 3.5):
            table.axhline(split, color="white", lw=2.8)
        for row, values in enumerate(matrix):
            for col, value in enumerate(values):
                table.text(col, row, f"{value:.3f}", ha="center", va="center", fontsize=11)
        fig.text(.035, .435, "Probability assigned to wide noise", fontsize=13, weight="bold")
        fig.text(.035, .397, f"First held-out stream (seed {TRACE_SEED}). Each curve uses the "
                 "readings available through that episode.", color=MUTED, fontsize=10)
        zoom = fig.add_axes([.10, .139, .287, .186])
        full = fig.add_axes([.467, .139, .493, .186], sharey=zoom)
        for ax, length, subtitle in [(zoom, 32, "First 32 episodes"), (full, None, "Full stream")]:
            for law, (label, color, linestyle) in zip(LAWS, STYLES, strict=True):
                episode, weight = traces[law]
                ax.plot(episode[:length], weight[:length], ls=linestyle, color=color,
                        lw=2.1, alpha=.95, label=label)
            ax.set(xlabel="Episode", yticks=(0, .5, 1), ylim=(-.05, 1.05))
            ax.set_title(subtitle, fontsize=10.3, loc="left", weight="bold", pad=5)
            ax.set_xlim(episode[0], episode[:length][-1])
            ax.tick_params(length=0, pad=4)
            ax.grid(axis="y", color=RULE, lw=.65)
            ax.spines[:].set_visible(False)
        zoom.set_ylabel("P(wide noise)")
        full.tick_params(labelleft=False)
        handles, labels = full.get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.52, .01), ncol=3,
                   frameon=False, title="True noise law", title_fontsize=9.3, fontsize=9.5)
        save(fig, path, title, "Endpoint forecast MSE for a previously trained mask-only neural comparator and fixed and adaptive noise-law models. "
             "Two time-series panels show the first 32 episodes and the full first confirmatory "
             "stream for three possible sensor noise laws.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    draw(read_rows(args.results / "law_streams.csv"), read_rows(args.results / "law_trace.csv"),
         args.out / "noise_law.svg")


if __name__ == "__main__":
    main()
