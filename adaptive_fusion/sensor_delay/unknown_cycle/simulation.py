"""Variable-speed reflecting puck and the December 4 frozen-forecast response.

Only the generator knows the motion period. The calibration run shares the
episode's speed, but has independent starting phases and independent noise.
"""

from operator import index
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import data
from adaptive_fusion.sensor_delay.reference import load_frozen


MAX_DELAY = 21
CAL_FRAMES = 48
VISUAL_LAWS = (data.RELIABLE, data.WEAK)
TELEMETRY_LAWS = (data.WEAK, data.RELIABLE)


def _position(phase, period, times):
    """Project normalized phase turns onto the nine-cell reflecting grid."""
    turns = phase[:, None, :] + times[None, :, None] / period[:, None, None]
    position = data.MAX_COORD * (1 - np.abs(2 * np.mod(turns, 1) - 1))
    return np.rint(position).astype(np.int64)


def _generate(seed, periods, n, *, keep_record):
    n = index(n)
    choices = np.atleast_1d(np.asarray(periods, dtype=float))
    if (n <= 0 or choices.ndim != 1 or not choices.size or
            not np.isfinite(choices).all() or np.any(choices <= 0)):
        raise ValueError("expected a positive episode count and positive finite periods")
    if len(np.unique(choices)) != len(choices):
        raise ValueError("expected distinct cycle lengths")
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(13)]
    # Each choice appears equally often, up to one episode for a partial block.
    assigned = np.resize(streams[0].permutation(choices), n)
    streams[0].shuffle(assigned)
    episode_phase, calibration_phase = [g.random((n, 2)) for g in streams[1:3]]
    current = _position(episode_phase, assigned, np.arange(3))
    calibration = _position(calibration_phase, assigned, np.arange(CAL_FRAMES))
    visible = {
        "visual": data._sensor(current, VISUAL_LAWS, streams[3:5]),
        "telemetry": data._sensor(current, TELEMETRY_LAWS, streams[5:7]),
        "cal_visual": data._sensor(calibration, VISUAL_LAWS, streams[7:9]),
        "cal_telemetry": data._sensor(calibration, TELEMETRY_LAWS, streams[9:11]),
    }
    for values in visible.values():
        values.setflags(write=False)
    if not keep_record:
        return visible, None
    older = _position(episode_phase, assigned, np.arange(-MAX_DELAY, 0))
    prior_telemetry = data._sensor(older, TELEMETRY_LAWS, streams[11:13])
    record = np.concatenate((prior_telemetry, visible["telemetry"]), axis=1)
    record.setflags(write=False)
    assigned.setflags(write=False)
    return visible, {"period": assigned, "record": record}


def observations(seed, periods, n):
    """Generate predictor inputs without allocating any delayed replay record."""
    visible, _ = _generate(seed, periods, n, keep_record=False)
    return visible


def dataset(seed, periods, n):
    """Generate the same visible inputs plus evaluator-only periods and readings."""
    return _generate(seed, periods, n, keep_record=True)


def _delayed(hidden, lag):
    lag = index(lag)
    if not 0 <= lag <= MAX_DELAY:
        raise ValueError(f"delay must be in [0, {MAX_DELAY}] frames")
    start = MAX_DELAY - lag
    return hidden["record"][:, start:start + 3]


def target(visible, hidden, lags, frozen):
    """Delayed minus current forecast in (x,y) grid cells, shape (N,L,2)."""
    from models import predict

    visual, telemetry = visible["visual"], visible["telemetry"]
    world = frozen.members[1]
    current = predict(world, visual, telemetry).astype(np.float64)
    changes = []
    for lag in lags:
        delayed = predict(world, visual, _delayed(hidden, lag)).astype(np.float64)
        changes.append((delayed - current) * (1 - frozen.cnn_weight))
    return np.stack(changes, axis=1)


def audit(seed=93021019, periods=(16,), n=64):
    """Prescore checks on a separate nominal-period sample and pinned networks."""
    from models import predict
    from run_experiment import mix

    frozen = load_frozen()
    visible = observations(seed, periods, n)
    replay_visible, hidden = dataset(seed, periods, n)
    assert set(visible) == {"visual", "telemetry", "cal_visual", "cal_telemetry"}
    for name, values in visible.items():
        np.testing.assert_array_equal(values, replay_visible[name])
        assert not np.shares_memory(replay_visible[name], hidden["record"])
        assert np.issubdtype(values.dtype, np.integer)
        assert values.min() >= 0 and values.max() <= data.MAX_COORD
    np.testing.assert_array_equal(_delayed(hidden, 0), visible["telemetry"])
    for lag in range(1, MAX_DELAY + 1):
        np.testing.assert_array_equal(_delayed(hidden, lag)[:, 1:],
                                      _delayed(hidden, lag - 1)[:, :-1])
    lags = (0, 1, 7, 13, MAX_DELAY)
    response = target(visible, hidden, lags, frozen)
    np.testing.assert_array_equal(response[:, 0], 0)
    # The evaluator never consumes calibration sensor readings or period labels.
    current_only = {key: visible[key] for key in ("visual", "telemetry")}
    np.testing.assert_array_equal(response, target(current_only, {"record": hidden["record"]},
                                                   lags, frozen))

    def full_forecast(telemetry):
        cnn, world = [predict(model, visible["visual"], telemetry).astype(np.float64)
                      for model in frozen.members]
        return mix(world, cnn, frozen.cnn_weight)

    baseline = full_forecast(visible["telemetry"])
    full = np.stack([full_forecast(_delayed(hidden, lag)) - baseline for lag in lags], axis=1)
    np.testing.assert_allclose(response, full, rtol=0, atol=5e-14)
    return {
        "seed": seed, "periods": list(periods), "episodes": n,
        "reference_lags": list(lags), "overlaps_checked": MAX_DELAY,
        "seal_inputs_equal_replay_inputs": True, "record_memory_isolated": True,
        "full_replay_max_abs_cells": float(np.max(np.abs(full - response))),
        "zero_delay_max_abs_cells": float(np.max(np.abs(response[:, 0]))),
        "calibration_and_period_absent_from_target": True,
        "cnn_weights_xy": frozen.cnn_weight.tolist(),
    }
