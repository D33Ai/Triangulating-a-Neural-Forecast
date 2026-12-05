"""Predict and seal the intervention responses before running the held-out replays."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from reference import load_frozen, observations, sanity_checks, shift_response
from score import DELAYS, score
from surrogates import TRAIN_DELAYS, fit_knot_maps, lag_weights, predict, state_features


HERE = Path(__file__).resolve().parent
TRAIN_SEED = 463100
TRAIN_SIZE = 16384
SEEDS = tuple(range(463201, 463233))
STREAM_SIZE = 128
HEADS = {"phase": "fourier", "lag_spline": "natural_cubic",
         "periodic_spline": "periodic_cubic", "lag_linear": "linear"}


def digest(array):
    """Include shape and dtype in the SHA-256 commitment to the ordered array."""
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str((a.shape, a.dtype.str)).encode("ascii") + b"\n")
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


def input_digests(batch):
    return [digest(batch.visual), digest(batch.telemetry)]


def code_digests():
    names = ("PROTOCOL.md", "run.py", "reference.py", "surrogates.py", "score.py")
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in names}


def response_array(pair, batch, delays):
    return np.stack([shift_response(pair, batch, d) for d in delays], axis=1)


def seal(out):
    if set(DELAYS) & set(TRAIN_DELAYS) or TRAIN_SEED in SEEDS:
        raise ValueError("Training and test splits overlap")
    for head in HEADS.values():
        np.testing.assert_allclose(lag_weights(TRAIN_DELAYS, head), np.eye(len(TRAIN_DELAYS)), atol=2e-14)
    pair = load_frozen()
    checks = sanity_checks(pair)
    training = observations(TRAIN_SEED, TRAIN_SIZE)
    maps = fit_knot_maps(state_features(training.visual, training.telemetry),
                         response_array(pair, training, TRAIN_DELAYS))
    predictions = {name: [] for name in HEADS}
    inputs = {}
    for seed in SEEDS:
        batch = observations(seed, STREAM_SIZE)
        inputs[str(seed)] = input_digests(batch)
        features = state_features(batch.visual, batch.telemetry)
        for name, head in HEADS.items():
            predictions[name].append(predict(features, maps, DELAYS, head))
    predictions = {name: np.stack(rows) for name, rows in predictions.items()}
    predictions["zero"] = np.zeros_like(predictions["phase"])
    receipt = {
        "stage": "Predictions sealed before held-out reference replay",
        "upstream_base": "639900cc08f8a53bec6bbad9847ea224c4c79288",
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "blas_threads": 1},
        "training_seed": TRAIN_SEED, "training_count": TRAIN_SIZE,
        "training_delays": TRAIN_DELAYS, "test_delays": DELAYS,
        "test_streams": SEEDS, "episodes_per_test_stream": STREAM_SIZE,
        "prediction_shape_seed_episode_delay_xy": list(predictions["phase"].shape),
        "source_sha256": code_digests(), "current_inputs_sha256_by_seed": inputs,
        "prediction_sha256": {name: digest(v) for name, v in predictions.items()},
        "fitted_coefficients_sha256": digest(maps), "training_only_checks": checks,
        "first_case_at_six_frames_xy": {name: v[0, 0, DELAYS.index(6)].tolist()
                                         for name, v in predictions.items()},
    }
    # Save the exact arrays for replay on machines with other BLAS builds.
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions.npz", **predictions)
    (out / "prediction_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def reveal(out):
    receipt = json.loads((out / "prediction_receipt.json").read_text())
    if receipt["source_sha256"] != code_digests():
        raise ValueError("Source differs from the prediction receipt")
    with np.load(out / "predictions.npz", allow_pickle=False) as f:
        predictions = {name: f[name] for name in f.files}
    if {name: digest(v) for name, v in predictions.items()} != receipt["prediction_sha256"]:
        raise ValueError("The prediction archive does not match the sealed receipt")
    pair = load_frozen()
    rows = []
    for seed in SEEDS:
        batch = observations(seed, STREAM_SIZE)
        if input_digests(batch) != receipt["current_inputs_sha256_by_seed"][str(seed)]:
            raise ValueError(f"Current inputs differ for stream {seed}")
        rows.append(response_array(pair, batch, DELAYS))
    actual = np.stack(rows)
    np.savez_compressed(out / "observed.npz", delta_xy=actual)
    summary = score(SEEDS, DELAYS, actual, predictions, out)
    print(json.dumps({"models": summary["splits"]["all"]["models"],
                      "comparisons": summary["splits"]["all"]["phase_gain_vs"],
                      "example": summary["prespecified_example"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["seal", "score"])
    parser.add_argument("--out", type=Path, required=True,
                        help="Directory for the prediction archive, receipt and scored artifacts.")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == "seal":
            seal(args.out)
        else:
            reveal(args.out)


if __name__ == "__main__":
    main()
