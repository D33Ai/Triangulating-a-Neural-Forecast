"""Fresh-stream comparison of three cycle estimators with the same harmonic head."""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

import analysis
import estimators
from learned_clock import clock_predict, fit_clock
from prior_clock import fit_prior, prior_period
import run as pilot
import simulation


TRAIN_SEEDS = tuple(range(932901, 932906))
FIRST_TEST_SEED = 951201
CONTEXTS = pilot.CONTEXTS
CLOCKS = ("learned", "numerical", "empirical_bayes")
TEST_LAGS = pilot.TEST_LAGS[:8]
EXTRA_SOURCE = ("CONTROL_PROTOCOL.md", "clock_control.py", "prior_clock.py")


def sources():
    return {**pilot.source_hashes(), **{name: pilot.sha(pilot.HERE / name) for name in EXTRA_SOURCE}}


def streams():
    for i, cycle in enumerate(np.repeat(pilot.TEST_PERIODS, pilot.STREAMS_PER_PERIOD)):
        yield FIRST_TEST_SEED + i, int(cycle)


def filename(seed):
    return f"fit_{seed}.npz"


def design():
    return dict(train_seeds=list(TRAIN_SEEDS), train_episodes=pilot.TRAIN_N,
                train_lags=list(pilot.TRAIN_LAGS), test_lags=list(TEST_LAGS),
                test_seeds=[seed for seed, _ in streams()], episodes_per_stream=pilot.TEST_N,
                contexts=list(CONTEXTS), clocks=list(CLOCKS))


def seal(out):
    if out.exists() and any(out.iterdir()):
        raise ValueError("sealing requires a new or empty directory")
    out.mkdir(exist_ok=True, parents=True)
    # observations() returns the current sensors and separate calibration track
    # without generating any earlier telemetry or delayed target in these seeds.
    batches = [simulation.observations(seed, (cycle,), pilot.TEST_N) for seed, cycle in streams()]
    test = pilot.stack_visible(batches)
    inputs = {str(seed): pilot.digest_arrays(obs) for (seed, _), obs in zip(streams(), batches)}
    frozen = simulation.load_frozen()
    before = sources()
    hashes = {}
    for seed in TRAIN_SEEDS:
        train, hidden = simulation.dataset(seed, pilot.TRAIN_PERIODS, pilot.TRAIN_N)
        labels = simulation.target(train, hidden, pilot.TRAIN_LAGS, frozen)
        del hidden
        student, prior = fit_clock(train), fit_prior(train)
        predictions, estimates = [], []
        for context in CONTEXTS:
            methods = (
                lambda v: clock_predict(student, v, context),
                lambda v: estimators.numerical_period(v, context),
                lambda v: prior_period(prior, v, context),
            )
            by_method, method_periods = [], []
            for estimate in methods:
                training_period = estimate(train)
                test_period = estimate(test)
                model = estimators.fit(train, labels, pilot.TRAIN_LAGS, context, periods=training_period)
                prediction, _ = estimators.predict(model, test, TEST_LAGS, context, periods=test_period)
                by_method.append(prediction["harmonic"].reshape(len(batches), pilot.TEST_N, len(TEST_LAGS), 2))
                method_periods.append(np.asarray(test_period).reshape(len(batches), pilot.TEST_N))
            predictions.append(by_method)
            estimates.append(method_periods)
        path = out / filename(seed)
        np.savez_compressed(path, predictions=np.asarray(predictions, dtype="<f4"),
                            estimated_period=np.asarray(estimates, dtype="<f4"))
        hashes[path.name] = pilot.sha(path)
        print(f"Sealed training fit {seed}", flush=True)
    if sources() != before:
        raise ValueError("code or protocol changed during seal")
    receipt = dict(design=design(), source_hashes=before, prediction_sha256=hashes,
                   input_sha256=inputs, archive_order="context, clock, stream, episode, lag, xy",
                   environment=dict(python=platform.python_version(), numpy=np.__version__,
                                    scipy=scipy.__version__))
    path = out / "prediction_receipt.json"
    pilot.write_json(path, receipt)
    print("Receipt SHA-256", pilot.sha(path), flush=True)


def read_sealed(out):
    receipt = json.loads((out / "prediction_receipt.json").read_text())
    if sources() != receipt["source_hashes"] or design() != receipt["design"]:
        raise ValueError("source, protocol or design differs from receipt")
    if set(receipt["prediction_sha256"]) != {filename(s) for s in TRAIN_SEEDS}:
        raise ValueError("incomplete prediction inventory")
    preds, estimates = [], []
    for seed in TRAIN_SEEDS:
        path = out / filename(seed)
        if pilot.sha(path) != receipt["prediction_sha256"][path.name]:
            raise ValueError(f"prediction digest mismatch: {path.name}")
        with np.load(path, allow_pickle=False) as z:
            pred, period = z["predictions"], z["estimated_period"]
        shape = (len(CONTEXTS), len(CLOCKS), len(list(streams())), pilot.TEST_N)
        if pred.shape != (*shape, len(TEST_LAGS), 2) or period.shape != shape:
            raise ValueError("invalid prediction archive shape")
        if not all(np.isfinite(arr).all() for arr in (pred, period)):
            raise ValueError("nonfinite sealed predictions")
        preds.append(pred)
        estimates.append(period)
    return receipt, np.asarray(preds), np.asarray(estimates)


def summarize(pred, estimated, actual, cycles):
    # Mean within a stream first, preserving pairing for every repeated
    # prediction made on one trajectory. Both arrays end in the stream axis.
    vector_error = np.linalg.norm(pred.astype(float) - actual, axis=-1).mean(axis=(-1, -2))
    period_error = np.abs(estimated.astype(float) - cycles[:, None]).mean(axis=-1)
    weights = analysis._crossed_weights(len(TRAIN_SEEDS), cycles)
    weights = weights.reshape(len(weights), -1) / (len(TRAIN_SEEDS) * len(cycles))
    results = {}
    for metric, errors in (("vector_error_cells", vector_error), ("period_mae_frames", period_error)):
        rows, contrasts = [], []
        for i, ctx in enumerate(CONTEXTS):
            for j, clock in enumerate(CLOCKS):
                cells = errors[:, i, j]
                rows.append(dict(context=ctx, clock=clock, mean=float(cells.mean()),
                                 by_fit=cells.mean(axis=-1).tolist(),
                                 by_period={str(int(p)): float(cells[:, cycles == p].mean())
                                            for p in pilot.TEST_PERIODS}))
            for j, k in ((1, 0), (2, 0), (1, 2)):
                paired = errors[:, i, j] - errors[:, i, k]
                ci = np.quantile(weights @ paired.reshape(-1), (0.025, 0.975))
                contrasts.append(dict(context=ctx, reference=CLOCKS[j], candidate=CLOCKS[k],
                                      gain=float(paired.mean()), ci95=ci.tolist(),
                                      by_fit=paired.mean(axis=-1).tolist()))
        results[metric] = dict(scores=rows, contrasts=contrasts)
    return dict(design=design(), bootstrap_draws=analysis.BOOTSTRAP_DRAWS,
                bootstrap_seed=analysis.BOOTSTRAP_SEED, pooled_weighting="equal fits, periods, streams and lags",
                gain_definition="reference error minus candidate error", **results)


def score(out):
    receipt, pred, estimate = read_sealed(out)
    held = list(streams())
    for seed, cycle in held:
        obs = simulation.observations(seed, (cycle,), pilot.TEST_N)
        if pilot.digest_arrays(obs) != receipt["input_sha256"][str(seed)]:
            raise ValueError(f"input digest mismatch: {seed}")
    frozen = simulation.load_frozen()
    truth = []
    for seed, cycle in held:
        visible, hidden = simulation.dataset(seed, (cycle,), pilot.TEST_N)
        if pilot.digest_arrays(visible) != receipt["input_sha256"][str(seed)]:
            raise ValueError(f"replay input digest mismatch: {seed}")
        truth.append(simulation.target(visible, hidden, TEST_LAGS, frozen))
    actual = np.stack(truth)
    cycles = np.array([cycle for _, cycle in held])
    np.savez_compressed(out / "observed.npz", delta_xy=actual, period_by_stream=cycles)
    summary = summarize(pred, estimate, actual, cycles)
    pilot.write_json(out / "summary.json", summary)
    print(json.dumps(summary["vector_error_cells"]["contrasts"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal", "score"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        (seal if args.stage == "seal" else score)(args.out)
