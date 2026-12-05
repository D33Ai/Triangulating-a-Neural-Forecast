"""Paired telemetry-latency interventions on the published frozen forecaster."""

from dataclasses import dataclass, field
from operator import index
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "adaptive_fusion"))
from verify_source import DIGESTS, use_source


MAX_DELAY = 15


@dataclass(frozen=True)
class SensorBatch:
    """Only visual and telemetry at t=0,1,2 are inputs to the effect predictors."""

    visual: np.ndarray
    telemetry: np.ndarray
    _telemetry_record: np.ndarray = field(repr=False)


def load_frozen():
    """Verify the seven published inputs before importing the frozen predictors."""
    use_source(ROOT)
    from run_experiment import FrozenPair

    return FrozenPair(ROOT)


def observations(seed, n):
    """Sample one noisy record per episode, without future states or endpoints.

    The first six RNGs and their draw shapes match data.load at t=0,1,2.
    Two additional independent RNGs generate measurements at t=-15,...,-1.
    Every replay uses the same stored measurement for a given timestamp.
    """
    import data

    n = index(n)
    if n <= 0:
        raise ValueError("n must be positive")
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(8)]
    initial = rngs[0].integers(data.SIZE, size=(n, 2), dtype=np.int64)
    velocity = 2 * rngs[1].integers(2, size=(n, 2), dtype=np.int64) - 1
    now = data.reflect(initial, velocity, np.arange(3))
    past = data.reflect(initial, velocity, np.arange(-MAX_DELAY, 0))
    visual = data._sensor(now, (data.RELIABLE, data.WEAK), rngs[2:4])
    telemetry_laws = (data.WEAK, data.RELIABLE)
    telemetry = data._sensor(now, telemetry_laws, rngs[4:6])
    older_telemetry = data._sensor(past, telemetry_laws, rngs[6:8])
    record = np.concatenate((older_telemetry, telemetry), axis=1)
    for values in (visual, telemetry, record):
        values.setflags(write=False)
    return SensorBatch(visual, telemetry, record)


def _delayed_telemetry(batch, delay):
    delay = index(delay)
    if not 0 <= delay <= MAX_DELAY:
        raise ValueError(f"delay must be between 0 and {MAX_DELAY} frames")
    start = MAX_DELAY - delay
    return batch._telemetry_record[:, start:start + 3, :]


def shift_response(frozen_model, batch, delay):
    """Signed change in the combined frozen forecast, in grid cells (x,y).

    Only the world model sees telemetry. The unchanged visual CNN term cancels
    exactly in real arithmetic. The audit below also replays the full fusion.
    """
    from models import predict

    delayed = _delayed_telemetry(batch, delay)
    if delay == 0:
        return np.zeros((len(batch.visual), 2), dtype=np.float64)
    world = frozen_model.members[1]
    current_output = predict(world, batch.visual, batch.telemetry).astype(np.float64)
    delayed_output = predict(world, batch.visual, delayed).astype(np.float64)
    return (delayed_output - current_output) * (1.0 - frozen_model.cnn_weight)


def sanity_checks(frozen_model):
    """Audit simulator continuity and full frozen-pair arithmetic on a training seed."""
    import data
    from models import predict
    from run_experiment import mix

    # Compare with the exact simulator at its published training seed. No
    # published calibration/test episodes or experimental holdouts enter here.
    n = 64
    batch = observations(data.SPLIT_SEEDS["train"], n)
    nominal = data.load("train", n)
    for values, original in ((batch.visual, nominal["visual"]),
                             (batch.telemetry, nominal["telemetry"])):
        np.testing.assert_array_equal(values, original)
        assert not np.shares_memory(values, batch._telemetry_record)
    np.testing.assert_array_equal(_delayed_telemetry(batch, 0), batch.telemetry)
    for delay in range(1, MAX_DELAY + 1):
        earlier = _delayed_telemetry(batch, delay)
        later = _delayed_telemetry(batch, delay - 1)
        np.testing.assert_array_equal(earlier[:, 1:], later[:, :-1])
    for values in (batch.visual, batch._telemetry_record):
        assert np.issubdtype(values.dtype, np.integer)
        assert values.min() >= 0 and values.max() <= data.MAX_COORD

    def replay(telemetry):
        cnn, world = (predict(member, batch.visual, telemetry).astype(np.float64)
                      for member in frozen_model.members)
        return mix(world, cnn, frozen_model.cnn_weight)

    base = replay(batch.telemetry)
    zero = shift_response(frozen_model, batch, 0)
    np.testing.assert_array_equal(zero, np.zeros_like(base))
    largest_error = 0.0
    for delay in (0, 1, 7, MAX_DELAY):
        expected = replay(_delayed_telemetry(batch, delay)) - base
        observed = shift_response(frozen_model, batch, delay)
        np.testing.assert_allclose(observed, expected, atol=5e-14, rtol=0)
        largest_error = max(largest_error, float(np.max(np.abs(observed - expected))))
    return {
        "pinned_files": len(DIGESTS),
        "sensor_law_matches_original_training_sample": True,
        "adjacent_delay_overlaps_checked": MAX_DELAY,
        "sensor_bounds_and_integer_dtype": True,
        "zero_delay_control_max_abs_cells": float(np.max(np.abs(zero))),
        "full_fusion_identity_max_abs_difference_cells": largest_error,
        "nominal_cnn_weights_xy": frozen_model.cnn_weight.tolist(),
    }
