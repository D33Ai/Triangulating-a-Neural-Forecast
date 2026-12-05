"""Independent arithmetic and replay audit. Run python -B verify.py to print JSON."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
sys.path.insert(0, str(EXPERIMENT))

from reference import load_frozen, observations


MODELS = ("phase", "lag_spline", "periodic_spline", "lag_linear", "zero")
DELAYS = (2, 4, 6, 8, 10, 12, 14, 15)
FULL_REPLAY_SEEDS = (463201, 463220, 463232)
SOURCE_FILES = ("PROTOCOL.md", "reference.py", "run.py", "score.py", "surrogates.py")
TOLERANCE = 1e-12


def array_digest(array):
    signature = str((array.shape, array.dtype.str)).encode("ascii")
    return hashlib.sha256(signature + b"\n" + array.tobytes(order="C")).hexdigest()


def verify_hashes(predictions, receipt):
    source_hashes = {name: hashlib.sha256((EXPERIMENT / name).read_bytes()).hexdigest()
                     for name in SOURCE_FILES}
    prediction_hashes = {name: array_digest(value) for name, value in predictions.items()}
    if (source_hashes != receipt["source_sha256"]
            or prediction_hashes != receipt["prediction_sha256"]):
        raise ValueError("A source or prediction hash differs from the published receipt")
    return {"source_files": sorted(source_hashes),
            "prediction_arrays": sorted(prediction_hashes), "all_match_receipt": True}


def full_replay(receipt, actual):
    # Compute delayed minus current by separate complete two-member evaluations.
    # Use explicit time indexing to cross-check the optimized response function.
    pair = load_frozen()
    from models import predict

    max_error = 0.0
    weight = pair.cnn_weight
    count = receipt["episodes_per_test_stream"]
    for seed in FULL_REPLAY_SEEDS:
        idx = receipt["test_streams"].index(seed)
        batch = observations(seed, count)
        if [array_digest(batch.visual), array_digest(batch.telemetry)] != receipt[
                "current_inputs_sha256_by_seed"][str(seed)]:
            raise ValueError(f"Input replay differs for seed {seed}")

        def combined(telemetry):
            cnn, world = (predict(member, batch.visual, telemetry).astype(np.float64)
                          for member in pair.members)
            return world + weight * (cnn - world)

        record = batch._telemetry_record
        current_times = np.arange(record.shape[1] - 3, record.shape[1])
        baseline = combined(batch.telemetry)
        for di, delay in enumerate(DELAYS):
            observed = combined(record[:, current_times - delay, :]) - baseline
            max_error = max(max_error, float(np.max(np.abs(observed - actual[idx, :, di]))))
    if max_error > TOLERANCE:
        raise ValueError(f"Full-network replay difference {max_error} exceeds tolerance")
    return {"seeds": list(FULL_REPLAY_SEEDS), "paired_interventions": len(FULL_REPLAY_SEEDS) * count * len(DELAYS),
            "maximum_absolute_difference_cells": max_error, "absolute_tolerance_cells": TOLERANCE}


def audit():
    receipt = json.loads((RESULTS / "prediction_receipt.json").read_text())
    summary = json.loads((RESULTS / "summary.json").read_text())
    with np.load(RESULTS / "observed.npz", allow_pickle=False) as archive:
        actual = archive["delta_xy"]
    with np.load(RESULTS / "predictions.npz", allow_pickle=False) as archive:
        predictions = {key: archive[key] for key in archive.files}

    if (actual.shape != (32, 128, len(DELAYS), 2) or set(predictions) != set(MODELS)
            or tuple(receipt["test_delays"]) != DELAYS or not np.isfinite(actual).all()
            or any(p.shape != actual.shape or not np.isfinite(p).all() for p in predictions.values())):
        raise ValueError("Unexpected evaluation dimensions, nonfinite values, or model/delay set")
    checks = {"artifact_integrity": verify_hashes(predictions, receipt), "full_network_replay": full_replay(receipt, actual)}
    errors = {key: np.hypot(*(p - actual).transpose(3, 0, 1, 2)) for key, p in predictions.items()}
    bootstrap = np.random.default_rng(463210).integers(0, 32, size=(5000, 32))
    groups = {"all": slice(None), "interpolate": slice(0, 6), "extrapolate": slice(6, 8)}
    # Confirm all pooled and split primary scores/paired intervals, independently of score.py.
    contrasts = {}
    for group, subset in groups.items():
        verified = summary["splits"][group]
        contrasts[group] = {}
        for model, vector_errors in errors.items():
            value = float(vector_errors[:, :, subset].mean())
            np.testing.assert_allclose(value, verified["models"][model]["vector_error"], atol=TOLERANCE, rtol=0)
            if model == "phase":
                continue
            stream_gain = (vector_errors[:, :, subset] - errors["phase"][:, :, subset]).mean(axis=(1, 2))
            gain = float(stream_gain.mean())
            interval = np.quantile(stream_gain[bootstrap].mean(axis=1), [0.025, 0.975])
            expected = verified["phase_gain_vs"][model]
            np.testing.assert_allclose([gain, *interval], [expected["mean"], *expected["ci95"]], atol=TOLERANCE, rtol=0)
            contrasts[group][model] = {"mean_error_reduction_cells": gain, "ci95": interval.tolist(),
                                       "streams_favoring_fourier": int(np.count_nonzero(stream_gain > 0))}
    checks["absolute_tolerance_for_archived_primary_metrics"] = TOLERANCE
    checks["verified_primary_scores"] = len(MODELS) * len(groups)
    checks["verified_paired_contrasts"] = contrasts

    eligibility = np.abs(actual[..., 1]) >= 0.25
    direction = {m: float((np.sign(p[..., 1][eligibility]) == np.sign(actual[..., 1][eligibility])).mean())
                 for m, p in predictions.items()}
    for m, accuracy in direction.items():
        np.testing.assert_allclose(accuracy, summary["splits"]["all"]["models"][m]["y_direction_accuracy"],
                                   atol=TOLERANCE, rtol=0)
    checks["vertical_direction"] = {"eligible_pairs": int(eligibility.sum()), "accuracy": direction}

    sensitivity = {}
    for model in ("lag_spline", "periodic_spline"):
        difference = (errors[model] - errors["phase"]).mean(axis=(0, 1))
        interior = float(difference[:6].mean())
        beyond = float(difference[6:].mean())
        sensitivity[model] = {"advantage_cells_by_delay": dict(zip(map(str, DELAYS), difference.tolist())),
                              "long_delay_prevalence_at_break_even": -interior / (beyond - interior)}
    checks["post_hoc_reweighting"] = {"assumptions": "Equal frequency within each stratum; vary total probability assigned to delays 14 and 15. Positive gain favors Fourier. Conditional on this simulator and eight delays.",
                                     "comparators": sensitivity}
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write JSON to this file instead of stdout.")
    args = parser.parse_args()
    output = json.dumps(audit(), indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
