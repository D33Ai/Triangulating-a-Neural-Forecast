"""Paired, period-stratified scoring for an archive of sealed displacement predictions."""

import csv
import json
from pathlib import Path

import numpy as np

LAGS = np.array([2, 4, 6, 8, 10, 12, 14, 15, 18, 21])
CONTEXTS = (48, 12)
CLOCKS = ("learned", "numerical")
HEADS = ("harmonic", "periodic_spline", "raw_spline", "lag_linear", "zero")
PERIODS = (10, 14, 18, 22, 28, 32)
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 2975617


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _crossed_weights(nfit, cycles):
    """Paired multinomial counts: common sampled fits, common streams within each period."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    fit_weights = rng.multinomial(nfit, np.full(nfit, 1 / nfit), size=BOOTSTRAP_DRAWS)
    stream_weights = np.zeros((BOOTSTRAP_DRAWS, len(cycles)))
    for cycle in PERIODS:
        ix = np.flatnonzero(cycles == cycle)
        n = len(ix)
        stream_weights[:, ix] = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAP_DRAWS)
    return fit_weights[:, :, None] * stream_weights[:, None, :]


def _contrasts(stream_error, cycles):
    # scores have axes fit, context, clock, head, stream, lag.
    nfit = stream_error.shape[0]
    weights = _crossed_weights(nfit, cycles)
    lag_groups = {"primary": np.arange(8), "interior": np.arange(6),
                  "boundary": np.arange(6, 8), "extended": np.arange(8, 10)}
    lag_groups.update({f"lag_{lag}": [i] for i, lag in enumerate(LAGS)})
    period_groups = {"all": PERIODS, "inside_train_range": (14, 18, 22),
                     "outside_train_range": (10, 28, 32)}
    period_groups.update({f"period_{p}": (p,) for p in PERIODS})
    comparisons = []
    for i in range(2):
        for j in range(2):
            for k in range(1, len(HEADS)):
                comparisons.append(((i, j, k), (i, j, 0)))
        for k in range(4):
            comparisons.append(((i, 1, k), (i, 0, k)))
    scores, contrasts = [], []
    for period_group, selected in period_groups.items():
        mask = np.isin(cycles, selected)
        # Each selected period has the same number of independent evaluation streams.
        w = weights[:, :, mask].reshape(BOOTSTRAP_DRAWS, -1) / (nfit * mask.sum())
        selected_error = np.take(stream_error, np.flatnonzero(mask), axis=4)
        all_differences, rows = [], []
        for group, lags in lag_groups.items():
            cells = np.take(selected_error, lags, axis=-1).mean(axis=-1)
            means = cells.mean(axis=(0, 4))
            for i, context in enumerate(CONTEXTS):
                for j, clock in enumerate(CLOCKS):
                    for k, head in enumerate(HEADS):
                        scores.append(dict(context_frames=context, clock=clock, head=head,
                                           period_group=period_group, lag_group=group,
                                           mean_error_cells=float(means[i, j, k])))
            for ref, candidate in comparisons:
                i, j, k = ref
                _, m, n = candidate
                diff = cells[:, i, j, k, :] - cells[:, i, m, n, :]
                all_differences.append(diff.reshape(-1))
                rows.append(dict(context_frames=CONTEXTS[i], reference_clock=CLOCKS[j],
                                 reference_head=HEADS[k], candidate_clock=CLOCKS[m],
                                 candidate_head=HEADS[n], period_group=period_group,
                                 lag_group=group, gain_cells=float(diff.mean())))
        boot = w @ np.array(all_differences).T
        low, high = np.quantile(boot, (0.025, 0.975), axis=0)
        for row, lb, ub in zip(rows, low, high):
            row.update(ci_low_cells=float(lb), ci_high_cells=float(ub))
        contrasts.extend(rows)
    return scores, contrasts


def _period_scores(est, cycles):
    rows = []
    for i, context in enumerate(CONTEXTS):
        for j, clock in enumerate(CLOCKS):
            values = est[:, i, j]
            for group in ("all", *PERIODS):
                mask = np.ones(len(cycles), dtype=bool) if group == "all" else cycles == group
                selected = values[:, mask, :]
                diff = selected - cycles[mask][None, :, None]
                p10, median, p90 = np.quantile(selected, [0.1, 0.5, 0.9])
                rows.append(dict(context_frames=context, clock=clock, true_period=group,
                                 period_mae_frames=float(np.abs(diff).mean()),
                                 mean_bias_frames=float(diff.mean()),
                                 median_estimate=float(median), p10_estimate=float(p10),
                                 p90_estimate=float(p90)))
    return rows


def _figures(out, scores, contrasts, period_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 140,
             "axes.labelcolor": "#24334a", "text.color": "#1b2b41", "font.size": 10,
             "axes.titlelocation": "left", "axes.titleweight": "bold"}
    with plt.rc_context(style):
        fig, (ax, gap) = plt.subplots(2, 1, figsize=(8.8, 6.6), sharex=True,
                                     gridspec_kw={"height_ratios": (1.6, 1)}, layout="constrained")
        colors = ("#007d77", "#a75014", "#6f6396", "#536479")
        labels = ("Harmonic", "Periodic cubic spline", "Ordinary cubic spline", "Linear lag")
        for head, label, color in zip(HEADS[:4], labels, colors):
            rows = [r for r in scores if r["clock"] == "learned" and r["head"] == head
                    and r["context_frames"] == 48 and r["period_group"] == "all"
                    and r["lag_group"].startswith("lag_")]
            ax.plot(LAGS, [r["mean_error_cells"] for r in rows], "o-", label=label,
                    lw=2, ms=4, color=color)
        ax.set_title("How accurately did each model predict the forecast shift?", fontsize=13)
        ax.set_ylabel("Mean vector error (grid cells)")
        ax.legend(ncol=2, frameon=False, fontsize=9)
        rows = [r for r in contrasts if r["context_frames"] == 48
                and r["reference_clock"] == r["candidate_clock"] == "learned"
                and r["reference_head"] == "periodic_spline" and r["period_group"] == "all"
                and r["lag_group"].startswith("lag_")]
        gains = [r["gain_cells"] for r in rows]
        gap.axhline(0, lw=1, color="#394961")
        gap.vlines(LAGS, [r["ci_low_cells"] for r in rows], [r["ci_high_cells"] for r in rows],
                   color=colors[0], lw=2)
        gap.scatter(LAGS, gains, s=29, color=colors[0], zorder=3)
        gap.set_title("Paired difference with 95% intervals", fontsize=11)
        gap.set_ylabel("Spline error − harmonic error\n(grid cells)")
        gap.set_xlabel("Announced telemetry delay (frames)")
        gap.set_xticks(LAGS)
        for panel in (ax, gap):
            panel.axvspan(13, 16, color="#f6e8c9", alpha=.45, zorder=-2)
            panel.axvspan(16, 21.7, color="#e4e8ee", alpha=.45, zorder=-2)
            panel.set_xlim(1, 21.7)
            panel.grid(axis="y", alpha=.15)
        fig.suptitle("48-frame learned clock  |  Six held-out cycle lengths", fontsize=12)
        fig.savefig(out / "response_by_delay.png", dpi=160)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True, layout="constrained")
        for ax, context in zip(axes, CONTEXTS):
            ax.axvspan(12, 24, color="#dfe6ed", alpha=.42)
            ax.plot([8, 34], [8, 34], "--", color="#7d8794", lw=1.2, label="Exact recovery")
            for clock, color, marker in (("learned", "#007d77", "o"), ("numerical", "#a75014", "s")):
                rows = [r for r in period_rows if r["context_frames"] == context and r["clock"] == clock]
                mae = rows[0]["period_mae_frames"]
                v = rows[1:]
                x = np.array(PERIODS) + (-.16 if clock == "learned" else .16)
                ax.vlines(x, [r["p10_estimate"] for r in v], [r["p90_estimate"] for r in v],
                          color=color, lw=1.6)
                ax.plot(x, [r["median_estimate"] for r in v], marker=marker, color=color, lw=1.5,
                        ms=4.5, label=f"{clock.capitalize()} · MAE {mae:.2f}")
            ax.set_title(f"{context} calibration frames")
            ax.set_xlabel("Held-out cycle (frames)")
            ax.set_xticks(PERIODS)
            ax.legend(frameon=False, fontsize=8)
            ax.grid(axis="y", alpha=.19)
        axes[0].set_ylabel("Estimated cycle (frames)")
        fig.suptitle("Cycle recovery from calibration observations", fontsize=14, fontweight="bold")
        fig.supxlabel("Markers show medians, bars show the 10th–90th percentiles. Shading spans the training range.",
                      fontsize=9)
        fig.savefig(out / "period_recovery.png", dpi=160)
        plt.close(fig)


def analyze(pred, est, true, cycles, out):
    """Score sealed arrays. Gains are reference error minus candidate error, in grid cells."""
    pred, est, true, cycles = map(np.asarray, (pred, est, true, cycles))
    nfit, nc, nm, nh, ns, ne, nl, xy = pred.shape
    if (nc, nm, nh, nl, xy) != (2, 2, 5, 10, 2) or true.shape != (ns, ne, nl, 2):
        raise ValueError("Unexpected prediction or target layout")
    if est.shape != (nfit, nc, nm, ns, ne) or cycles.shape != (ns,):
        raise ValueError("Unexpected clock estimate or stream layout")
    p, count = np.unique(cycles, return_counts=True)
    if p.tolist() != list(PERIODS) or len(set(count)) != 1:
        raise ValueError("The six prespecified cycle lengths require equal numbers of streams")
    if not all(np.isfinite(x).all() for x in (pred, est, true)):
        raise ValueError("Numerical input contains a missing or nonfinite value")
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    stream_error = np.linalg.norm(pred.astype(np.float64) - true.astype(np.float64), axis=-1).mean(axis=5)
    scores, contrasts = _contrasts(stream_error, cycles)
    periods = _period_scores(est, cycles)
    _write_csv(out / "scores.csv", scores)
    _write_csv(out / "pairwise_contrasts.csv", contrasts)
    _write_csv(out / "period_scores.csv", periods)
    by_head = stream_error[:, 0, 0, :, :, :8].mean(axis=(0, 2, 3))
    per_fit = (stream_error[:, 0, 0, 1, :, :8] - stream_error[:, 0, 0, 0, :, :8]).mean(axis=(1, 2))
    pooled = [r for r in contrasts if r["lag_group"] == "primary" and r["period_group"] == "all"]
    primary = next(r for r in pooled if r["context_frames"] == 48 and
                   r["reference_clock"] == r["candidate_clock"] == "learned" and
                   r["reference_head"] == "periodic_spline")
    obs_y = true[:, :, :8, 1]
    eligible = np.abs(obs_y) >= 0.25
    sign_accuracy = {}
    for k, head in enumerate(HEADS):
        match = np.sign(pred[:, 0, 0, k, :, :, :8, 1]) == np.sign(obs_y)
        sign_accuracy[head] = float(100 * match[:, eligible].mean()) if eligible.any() else None
    first_stream = int(np.flatnonzero(cycles == 18)[0])
    delay_index = int(np.flatnonzero(LAGS == 14)[0])
    example_pred = pred[0, 0, 0, :, first_stream, 0, delay_index, :]
    result = {
        "preselected_example": {
            "training_fit_index": 0, "clock": "learned", "context_frames": 48,
            "cycle_frames": 18, "stream_index": first_stream, "episode_index": 0, "delay": 14,
            "estimated_cycle_frames": float(est[0, 0, 0, first_stream, 0]),
            "observed_xy_cells": true[first_stream, 0, delay_index].tolist(),
            "predicted_xy_cells": {head: vector.tolist() for head, vector in zip(HEADS, example_pred)},
        },
        "design": {"training_fits": nfit, "heldout_streams": ns, "episodes_per_stream": ne,
                   "unique_episodes": ns * ne, "primary_lags": LAGS[:8].tolist(),
                   "unique_primary_interventions": ns * ne * 8, "all_lags": LAGS.tolist(),
                   "unique_interventions_including_extended": ns * ne * nl,
                   "heldout_cycle_lengths_frames": list(PERIODS), "contexts_frames": list(CONTEXTS),
                   "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
                   "interval": "Percentile, resampling crossed training fits and whole test streams within each fixed period.",
                   "uncertainty_scope": "Conditional on six fixed periods and one frozen target. Secondary intervals are pointwise."},
        "primary": {"harmonic_error": float(by_head[0]), "periodic_spline_error": float(by_head[1]),
                    "gain_cells": primary["gain_cells"],
                    "ci95_cells": [primary["ci_low_cells"], primary["ci_high_cells"]],
                    "per_fit_gain_cells": per_fit.tolist(),
                    "relative_reduction_pct": float(100 * primary["gain_cells"] / by_head[1]) if by_head[1] else None,
                    "passed": bool(primary["ci_low_cells"] > 0 and (per_fit > 0).all()),
                    "criterion": "Positive paired gain at all five fits and a strictly positive lower 95% bound."},
        "primary_learned_clock_48_frame_errors": dict(zip(HEADS, by_head.tolist())),
        "primary_direction": {"observed_abs_y_threshold_cells": 0.25,
                              "eligible_unique_interventions": int(eligible.sum()),
                              "accuracy_pct_learned_48_frames": sign_accuracy},
        "primary_lag_contrasts": pooled,
        "period_mae": {str(context): {r["clock"]: r["period_mae_frames"] for r in periods
                                     if r["true_period"] == "all" and r["context_frames"] == context}
                       for context in CONTEXTS},
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    _figures(out, scores, contrasts, periods)
    return result
