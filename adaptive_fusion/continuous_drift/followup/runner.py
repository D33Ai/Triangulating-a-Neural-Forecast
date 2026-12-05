"""Train the paired readouts and score fixed methods on matched, held-out streams."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_pilot import STUDY, NeuralRouter, infer, interval, loss, write_csv
from estimators import estimate
from generator import generate, SCENARIOS, TRAIN_SCENARIOS
from learned import Heads, FEATURE_DIM

TRAIN_SEEDS = tuple(tuple(1300000 + 1000*r + i for i in range(64)) for r in range(3))
INIT_SEEDS = (30011, 30029, 30047)
EVAL_SEEDS = tuple(range(1405001, 1405033))
TRAIN_LENGTH = 128
EVAL_LENGTH = 256
CONTRASTS = (
    ("mask_only", "mask_q"), ("q_neutral", "mask_q"), ("q_lag16", "mask_q"),
    ("complement7", "independent"), ("fixed", "independent"),
    ("binary_slow", "grid_slow"), ("binary_fast", "grid_fast"),
    ("grid_fast", "grid_slow"), ("binary_fast", "binary_slow"),
    ("mask_q", "independent"), ("frozen_continuous", "mask_q"),
)


def fit_heads():
    models = []
    for seeds, init in zip(TRAIN_SEEDS, INIT_SEEDS, strict=True):
        inputs, inferred, endpoints = [], [], []
        for i, seed in enumerate(seeds):
            condition = TRAIN_SCENARIOS[i % len(TRAIN_SCENARIOS)]
            observed, _, target = generate(seed, TRAIN_LENGTH, condition)
            inputs.append(observed)
            inferred.append(estimate(observed)["independent"][0])
            endpoints.append(target)
        q = np.concatenate(inferred)
        models.append(Heads(init).fit(np.concatenate(inputs), q[:, 0], q[:, 1],
                                      np.concatenate(endpoints)))
    return models


def save_heads(models, path):
    rows = []
    for seed, model in zip(INIT_SEEDS, models, strict=True):
        for i in range(FEATURE_DIM):
            rows.append(dict(init=seed, feature=i, mask_only=model.readouts["mask_only"][i],
                             mask_q=model.readouts["mask_q"][i]))
    write_csv(path, rows)


def load_heads(path):
    """Restore the two offline readouts and regenerate each seeded feature bank."""
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    models = []
    for seed in INIT_SEEDS:
        subset = sorted((r for r in rows if int(r["init"]) == seed), key=lambda r: int(r["feature"]))
        if [int(r["feature"]) for r in subset] != list(range(FEATURE_DIM)):
            raise ValueError(f"incomplete readout for seed {seed}")
        model = Heads(seed)
        model.readouts = {m: np.array([float(r[m]) for r in subset]) for m in ("mask_only", "mask_q")}
        models.append(model)
    return models


def forecast(observed, models, legacy):
    """Predict without a sensor-quality label, previous endpoint or scenario ID."""
    filters = estimate(observed)
    endpoints = {m: v[1] for m, v in filters.items()}
    estimates = {m: v[0] for m, v in filters.items()}
    historical_weights, _ = infer(observed)
    frozen, _ = legacy.predict(observed, historical_weights)
    endpoints.update(legacy_axis=frozen["legacy_axis"], frozen_continuous=frozen["neural_continuous"])
    q = estimates["independent"]
    neutral = np.full_like(q, 0.5)
    lagged = neutral.copy()
    lagged[16:] = q[:-16]
    by_fit = []
    for model in models:
        p = model.predict(observed, q[:, 0], q[:, 1])
        p["q_neutral"] = model.predict(observed, neutral[:, 0], neutral[:, 1])["mask_q"]
        p["q_lag16"] = model.predict(observed, lagged[:, 0], lagged[:, 1])["mask_q"]
        by_fit.append(p)
    return endpoints, by_fit, estimates


def summarize(rows, fit_rows, qrows):
    result = {}
    for scenario in SCENARIOS:
        scores = {}
        for row in rows:
            if row["scenario"] == scenario:
                scores.setdefault(row["method"], {})[row["seed"]] = row["mse"]
        vectors = {m: np.array([v[s] for s in EVAL_SEEDS]) for m, v in scores.items()}
        differences = {}
        for a, b in CONTRASTS:
            d = vectors[a] - vectors[b]
            differences[f"{a}_minus_{b}"] = dict(mean=float(d.mean()), ci95=interval(d),
                percent=float(100*d.mean()/vectors[a].mean()), wins=int((d>0).sum()))
        mae = {m: float(np.mean([r["mae"] for r in qrows if r["scenario"] == scenario
                                and r["method"] == m])) for m in ("fixed","binary_slow","binary_fast",
                                "grid_slow","grid_fast","independent","complement7")}
        by_fit = {}
        for init in INIT_SEEDS:
            subset = [r for r in fit_rows if r["scenario"] == scenario and r["init"] == init]
            by_fit[init] = {m: float(np.mean([r["mse"] for r in subset if r["method"] == m]))
                            for m in ("mask_only", "mask_q", "q_neutral", "q_lag16")}
        result[scenario] = dict(mse={m:float(v.mean()) for m,v in vectors.items()},
                                paired=differences, q_mae=mae, neural_mse_by_fit=by_fit)
    return result


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    trained = fit_heads()
    save_heads(trained, out/"readouts.csv")
    models = load_heads(out/"readouts.csv")
    for original, restored in zip(trained, models, strict=True):
        for name in original.readouts:
            np.testing.assert_array_equal(original.readouts[name], restored.readouts[name])
    legacy = NeuralRouter(STUDY)
    rows, strata, by_fit, quality = [], [], [], []
    for seed in EVAL_SEEDS:
        for scenario in SCENARIOS:
            observed, true_q, target = generate(seed, EVAL_LENGTH, scenario)
            observed.setflags(write=False)
            numeric_and_frozen, learned, qhats = forecast(observed, models, legacy)
            errors = {m: loss(v, target) for m,v in numeric_and_frozen.items()}
            for method in learned[0]:
                fit_errors = [loss(p[method], target) for p in learned]
                for init, e in zip(INIT_SEEDS, fit_errors, strict=True):
                    by_fit.append(dict(seed=seed, scenario=scenario, init=init,
                                       method=method, mse=float(e.mean())))
                errors[method] = np.mean(fit_errors, axis=0)
            present = (observed[:, :, 0, 0] >= 0).sum(axis=1)
            for m,v in errors.items():
                if not np.isfinite(v).all():
                    raise ValueError(f"nonfinite score: {m}/{seed}/{scenario}")
                rows.append(dict(seed=seed, scenario=scenario, method=m, mse=float(v.mean())))
                for n in (0,1,2):
                    selected = v[present == n]
                    strata.append(dict(seed=seed, scenario=scenario, method=m, available=n,
                                       episodes=len(selected), loss_sum=float(selected.sum())))
            for m,q in qhats.items():
                quality.append(dict(seed=seed, scenario=scenario, method=m,
                                    mae=float(np.abs(q-true_q).mean())))
    for filename, table in (("stream_scores",rows),("fit_scores",by_fit),("outages",strata),
                            ("quality_scores",quality)):
        write_csv(out/(filename+".csv"), table)
    summary = dict(primary="independent/mask_only_minus_mask_q", seeds=list(EVAL_SEEDS),
                   training_sets=[list(s) for s in TRAIN_SEEDS], init_seeds=list(INIT_SEEDS),
                   train_length=TRAIN_LENGTH, test_length=EVAL_LENGTH,
                   scenarios=summarize(rows, by_fit, quality))
    (out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(summary["scenarios"]["independent"]["paired"]["mask_only_minus_mask_q"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"results")
    with threadpool_limits(limits=1):
        run(parser.parse_args().out)
