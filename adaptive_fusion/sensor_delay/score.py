"""Score paired, two-coordinate forecast displacements on the withheld delays."""

import csv
import json
import math
from pathlib import Path

import numpy as np


DELAYS = (2, 4, 6, 8, 10, 12, 14, 15)
MODELS = ("phase", "lag_spline", "periodic_spline", "lag_linear", "zero")
DIRECTION_THRESHOLD = 0.25
BOOTSTRAP_SEED = 463210
BOOTSTRAP_DRAWS = 5000


def _loss_arrays(actual, predicted):
    residual = predicted - actual
    magnitude = np.linalg.norm(actual, axis=-1)
    y = actual[..., 1]
    eligible = np.abs(y) >= DIRECTION_THRESHOLD
    return {
        "vector_error": np.linalg.norm(residual, axis=-1),
        "magnitude_error": np.abs(np.linalg.norm(predicted, axis=-1) - magnitude),
        "abs_x_error": np.abs(residual[..., 0]),
        "abs_y_error": np.abs(residual[..., 1]),
        "y_sign_eligible": eligible,
        "y_sign_correct": eligible & (np.sign(predicted[..., 1]) == np.sign(y)),
    }


def _metrics(values):
    correct = int(values["y_sign_correct"].sum())
    eligible = int(values["y_sign_eligible"].sum())
    return {
        "vector_error": float(values["vector_error"].mean()),
        "magnitude_mae": float(values["magnitude_error"].mean()),
        "x_mae": float(values["abs_x_error"].mean()),
        "y_mae": float(values["abs_y_error"].mean()),
        "y_direction_accuracy": correct / eligible if eligible else None,
        "y_direction_correct": correct,
        "y_direction_denominator": eligible,
    }


def _condition(actual, losses, delays, ix, bootstrap):
    selected = actual[:, :, ix, :]
    observed = {
        "signed_x_mean": float(selected[..., 0].mean()),
        "signed_y_mean": float(selected[..., 1].mean()),
        "abs_x_mean": float(np.abs(selected[..., 0]).mean()),
        "abs_y_mean": float(np.abs(selected[..., 1]).mean()),
        "magnitude_mean": float(np.linalg.norm(selected, axis=-1).mean()),
    }
    metrics = {
        model: _metrics({name: values[:, :, ix] for name, values in arrays.items()})
        for model, arrays in losses.items()
    }
    paired = {}
    phase = losses["phase"]["vector_error"][:, :, ix]
    for model in MODELS[1:]:
        difference = (losses[model]["vector_error"][:, :, ix] - phase).mean(axis=(1, 2))
        draws = difference[bootstrap].mean(axis=1)
        paired[model] = {
            "mean": float(difference.mean()),
            "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        }
    return {
        "delays": [int(delays[i]) for i in ix],
        "episode_delay_pairs": int(selected.size // 2),
        "observed": observed,
        "models": metrics,
        "phase_gain_vs": paired,
    }


def _stream_csv(path, seeds, delays, losses):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = None
        for s, seed in enumerate(seeds):
            for j, delay in enumerate(delays):
                for model, arrays in losses.items():
                    row = {"seed": int(seed), "delay": int(delay), "model": model}
                    row.update(_metrics({k: a[s, :, j] for k, a in arrays.items()}))
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)


def _nice_tick(maximum):
    size = max(maximum, 0.01) / 4
    exponent = 10 ** math.floor(math.log10(size))
    return next(t * exponent for t in (1, 2, 2.5, 5, 10) if t * exponent >= size)


def _figure(path, by_delay):
    """Write a dependency-free SVG with exact delay positions and linear scales."""
    series = {
        "phase": ("Phase-aware", "#12478c", "", "circle"),
        "lag_spline": ("Classical lag spline", "#bc4d19", "7 3", "square"),
        "periodic_spline": ("Periodic lag spline", "#087762", "2 3", "diamond"),
        "lag_linear": ("Classical linear lag", "#745098", "9 3 2 3", "cross"),
    }
    left, right = 94, 906
    def x(delay):
        return left + (delay - 2) / 13 * (right - left)

    rows = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="654" viewBox="0 0 960 654" role="img" aria-labelledby="title desc">',
            '<title id="title">Predicting how a telemetry delay moves the frozen forecast</title>',
            '<desc id="desc">Held-out delays in frames plotted against mean vector error and vertical direction accuracy for four surrogates. The shaded area is beyond the training range.</desc>',
            '<rect width="960" height="654" fill="#fff"/>',
            '<g font-family="Arial, sans-serif" fill="#182b37">']
    def txt(px, py, content, size=14, anchor="start", weight="normal"):
        rows.append(f'<text x="{px:.2f}" y="{py:.2f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{content}</text>')

    def mark(px, py, color, shape):
        base = f'stroke="{color}" stroke-width="1.8"'
        if shape == "circle":
            rows.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.4" fill="white" {base}/>')
        elif shape == "square":
            rows.append(f'<rect x="{px-2.8:.2f}" y="{py-2.8:.2f}" width="5.6" height="5.6" fill="white" {base}/>')
        elif shape == "diamond":
            rows.append(f'<path d="M {px:.2f} {py-3.7:.2f} l 3.7 3.7 -3.7 3.7 -3.7 -3.7 z" fill="white" {base}/>')
        else:
            rows.append(f'<path d="M {px-3:.2f} {py-3:.2f} l 6 6 m -6 0 l 6 -6" fill="none" {base}/>')

    txt(44, 42, "Predicting the effect of a telemetry delay", 26, weight="bold")
    txt(44, 69, "One frozen forecast, four response models. Every plotted delay was withheld during fitting.", 15)
    for k, (label, color, dash, shape) in enumerate(series.values()):
        start = 49 + k * 222
        rows.append(f'<line x1="{start}" x2="{start+27}" y1="100" y2="100" stroke="{color}" stroke-width="2.4" stroke-dasharray="{dash or "none"}"/>')
        mark(start + 13, 100, color, shape)
        txt(start + 35, 105, label, 14)

    top_max = max(by_delay[str(d)]["models"][m]["vector_error"] for d in DELAYS for m in series)
    step = _nice_tick(top_max)
    upper = max(step, math.ceil(top_max / step) * step)
    panels = [
        ("vector_error", "Mean error in predicted displacement (grid cells)", 163, 335, upper, step),
        ("y_direction_accuracy", "Correct vertical direction on eligible shifts (%)", 407, 555, 100, 25),
    ]
    for metric, title, top, bottom, ceiling, tick in panels:
        txt(44, top - 16, title, 16, weight="bold")
        def y(value):
            return bottom - value / ceiling * (bottom - top)
        rows.append(f'<rect x="{x(13):.2f}" y="{top}" width="{right-x(13):.2f}" height="{bottom-top}" fill="#f0f2f5"/>')
        for t in np.arange(0, ceiling + tick / 2, tick):
            py = y(t)
            rows.append(f'<line x1="{left}" x2="{right}" y1="{py:.2f}" y2="{py:.2f}" stroke="#dce2e6"/>')
            txt(left - 12, py + 4, f"{t:g}", 13, "end")
        for model, (_, color, dash, shape) in reversed(list(series.items())):
            pts = []
            for d in DELAYS:
                val = by_delay[str(d)]["models"][model][metric]
                if val is not None:
                    pts.append((x(d), y(val * 100 if metric == "y_direction_accuracy" else val)))
            points = " ".join(f"{px:.2f},{py:.2f}" for px, py in pts)
            rows.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.0" stroke-dasharray="{dash or "none"}"/>')
            for px, py in pts:
                mark(px, py, color, shape)
        for d in DELAYS:
            txt(x(d), bottom + 20, str(d), 13, "middle")
    txt(500, 600, "Telemetry delay (frames)", 15, "middle")
    txt(44, 632, "Shading marks delays beyond the largest fitted lag (13). Direction includes observed vertical shifts of at least 0.25 cell.", 13)
    rows.extend(["</g>", "</svg>"])
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def score(seeds, delays, actual, predictions, output):
    """Score frozen predictions. Output paths are relative to the results directory."""
    seeds, delays = list(seeds), tuple(delays)
    actual = np.asarray(actual, dtype=np.float64)
    if delays != DELAYS or set(predictions) != set(MODELS):
        raise ValueError("Held-out delay or prediction model set differs from protocol")
    if (actual.ndim != 4 or actual.shape[0] != len(seeds) or actual.shape[2:] != (len(delays), 2)
            or actual.shape[1] < 1 or len(seeds) < 2 or len(set(seeds)) != len(seeds)):
        raise ValueError("Expected actual[S,N,D,2] and at least two unique stream seeds")
    predictions = {m: np.asarray(predictions[m], dtype=np.float64) for m in MODELS}
    if not np.all(np.isfinite(actual)) or any(a.shape != actual.shape or not np.all(np.isfinite(a))
                                               for a in predictions.values()):
        raise ValueError("Non-finite or mismatched response arrays")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    losses = {m: _loss_arrays(actual, a) for m, a in predictions.items()}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(seeds), size=(BOOTSTRAP_DRAWS, len(seeds)))
    def measure(ix):
        return _condition(actual, losses, delays, list(ix), draws)

    example_delay = 6
    j = delays.index(example_delay)
    groups = {
        "all": range(len(delays)),
        "interpolate": [i for i, delay in enumerate(delays) if delay <= 13],
        "extrapolate": [i for i, delay in enumerate(delays) if delay > 13],
    }
    summary = {
        "stream_count": len(seeds),
        "episodes_per_stream": int(actual.shape[1]),
        "distinct_episodes": int(actual.shape[0] * actual.shape[1]),
        "primary_metric": "Mean Euclidean error of the predicted displacement vector, in grid cells",
        "direction_metric": "Vertical sign accuracy on |observed vertical change| >= 0.25 cells; a predicted zero is incorrect on an eligible case",
        "phase_gain_definition": "Mean comparator vector error minus mean phase vector error. Positive favors phase.",
        "uncertainty": {"method": "paired percentile bootstrap of independent test-stream means, conditional on fitted models; pointwise intervals", "replicates": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
        "splits": {name: measure(ix) for name, ix in groups.items()},
        "by_delay": {str(d): measure([i]) for i, d in enumerate(delays)},
        "prespecified_example": {
            "seed": int(seeds[0]), "episode_index": 0, "delay_frames": example_delay,
            "observed_delta_xy": actual[0, 0, j].tolist(),
            "predicted_delta_xy": {m: a[0, 0, j].tolist() for m, a in predictions.items()},
        },
    }
    _stream_csv(output / "stream_scores.csv", seeds, delays, losses)
    _figure(output / "delay_results.svg", summary["by_delay"])
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary
