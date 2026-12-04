"""Run the locked continuous-drift pilot from any working directory."""
import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
import threadpoolctl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from verify_source import STUDY, use_source

use_source(STUDY)
from filters import infer, oracle
from neural import NeuralRouter
from run_experiment import interval, loss
from simulator import SCENARIOS, simulate


SEEDS = tuple(range(1204001, 1204025))
EPISODES = 256
CONTRASTS = (
    ("legacy_axis", "neural_continuous"),
    ("neural_binary", "neural_continuous"),
    ("neural_fixed", "neural_continuous"),
    ("numeric_binary", "numeric_continuous"),
    ("numeric_fixed", "numeric_continuous"),
    ("neural_continuous", "numeric_continuous"),
    ("numeric_continuous", "oracle_numeric"),
)


def forecast(router, observed):
    """All non-oracle inference shares this entry point and observed array."""
    weights, numerical = infer(observed)
    neural, legacy_q = router.predict(observed, weights)
    predictions = {**neural, **{"numeric_" + name: x for name, x in numerical.items()}}
    return predictions, {**weights, "legacy": legacy_q}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def trace_rows(seed, scenario, observed, true_q, estimates):
    rows = []
    for i, cameras in enumerate(true_q):
        row = dict(seed=seed, scenario=scenario, episode=i, q_x=cameras[0], q_y=cameras[1])
        for method in ("continuous", "binary", "legacy"):
            row[method + "_q_x"], row[method + "_q_y"] = estimates[method][i]
        for sensor, name in enumerate(("camera", "telemetry")):
            row[name + "_missing"] = int(observed[i, sensor, 0, 0] < 0)
        rows.append(row)
    return rows


def summarize(rows, qa_rows):
    result = {}
    for scenario in SCENARIOS:
        subset = [r for r in rows if r["scenario"] == scenario]
        by_method = {}
        for r in subset:
            by_method.setdefault(r["method"], {})[r["seed"]] = r["mse"]
        series = {m: np.array([values[s] for s in SEEDS]) for m, values in by_method.items()}
        deltas = {}
        for baseline, candidate in CONTRASTS:
            difference = series[baseline] - series[candidate]
            deltas[baseline + "_minus_" + candidate] = {
                "mean": float(difference.mean()),
                "ci95": interval(difference),
                "relative_reduction_pct": float(100 * difference.mean() / series[baseline].mean()),
                "streams_improved": int((difference > 0).sum()),
            }
        reliability_errors = {}
        for method in ("legacy", "fixed", "binary", "continuous"):
            select = [r["q_mae"] for r in qa_rows if r["scenario"] == scenario and r["method"] == method]
            reliability_errors[method] = float(np.mean(select))
        result[scenario] = {
            "mse": {m: float(s.mean()) for m, s in series.items()},
            "paired_differences": deltas,
            "q_mae": reliability_errors,
        }
    return result


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    router = NeuralRouter(STUDY)
    rows, reliability, strata, trace = [], [], [], []
    for seed in SEEDS:
        for scenario in SCENARIOS:
            observed, true_q, endpoints = simulate(seed, EPISODES, scenario)
            observed.setflags(write=False)
            predictions, estimates = forecast(router, observed)
            # The oracle and scoring begin only after all competing forecasts exist.
            predictions["oracle_numeric"] = oracle(observed, true_q)
            available = (observed[:, :, 0, 0] >= 0).sum(axis=1)
            for method, yhat in predictions.items():
                error = loss(yhat, endpoints)
                if not np.isfinite(error).all():
                    raise ValueError(f"Nonfinite loss for {seed}/{scenario}/{method}")
                rows.append(dict(seed=seed, scenario=scenario, method=method, mse=float(error.mean())))
                if scenario in ("dropout", "drift_dropout"):
                    for count in (0, 1, 2):
                        selected = error[available == count]
                        strata.append(dict(seed=seed, scenario=scenario, method=method,
                                           sensors_available=count, episodes=len(selected),
                                           sum_coordinate_mse=float(selected.sum())))
            for method, estimate in estimates.items():
                reliability.append(dict(seed=seed, scenario=scenario, method=method,
                                        q_mae=float(np.abs(estimate - true_q).mean())))
            if seed == SEEDS[0] and scenario == "drift_dropout":
                trace = trace_rows(seed, scenario, observed, true_q, estimates)

    write_csv(out / "stream_scores.csv", rows)
    write_csv(out / "reliability_scores.csv", reliability)
    write_csv(out / "outage_strata.csv", strata)
    write_csv(out / "trace.csv", trace)
    summary = {
        "study": "Continuous sensor reliability drift and dropout",
        "upstream": "639900cc08f8a53bec6bbad9847ea224c4c79288",
        "seeds": list(SEEDS), "episodes_per_seed": EPISODES,
        "metric": "t=5 endpoint mean squared coordinate error in squared grid cells",
        "interval": "percentile, 5000 paired resamples of full streams, RNG seed 208411",
        "primary": "drift_dropout: legacy_axis_minus_neural_continuous",
        "scenarios": summarize(rows, reliability),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "threadpoolctl": threadpoolctl.__version__, "blas_threads": 1},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["scenarios"]["drift_dropout"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    with threadpoolctl.threadpool_limits(limits=1):
        run(args.out)
