"""Paired observation streams with hidden reliability drift and burst outages."""
from operator import index

import numpy as np

import data


SCENARIOS = ("nominal", "abrupt", "drift", "dropout", "drift_dropout")
BLOCK_LENGTH = 32
OUTAGE_START = 0.04
OUTAGE_RECOVERY = 0.20


def _camera_reliability(n, scenario, rng):
    episode = np.arange(n)
    if scenario in ("drift", "drift_dropout"):
        phase = rng.uniform(0, 2 * np.pi, size=2)
        period = rng.uniform(80, 150, size=2)
        return 0.5 + 0.45 * np.sin(2 * np.pi * episode[:, None] / period + phase)
    camera_x = np.ones(n)
    if scenario == "abrupt":
        camera_x -= (episode // BLOCK_LENGTH) % 2
    return np.column_stack((camera_x, 1 - camera_x))


def _outages(n, rng):
    """Whole-sensor outages persist across episodes. Both start available."""
    down = np.zeros((n, 2), dtype=bool)
    draws = rng.random((max(0, n - 1), 2))
    for episode, u in enumerate(draws, start=1):
        down[episode] = np.where(down[episode - 1], u >= OUTAGE_RECOVERY, u < OUTAGE_START)
    return down


def simulate(seed, n, scenario):
    """Return delivered readings (episode, sensor, frame, axis), hidden q, and endpoint.

    Camera is sensor 0. Reliabilities are probabilities that a single reading
    uses the reliable error law, with independent draws for every reading.
    Telemetry uses 1 - q. A missing reading is encoded as -1. Only the first
    returned array is needed by a deployable forecaster.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    n = index(n)
    if n < 0:
        raise ValueError("n must be nonnegative")
    generators = np.random.SeedSequence(seed).spawn(5)
    pos_rng, vel_rng, noise_rng, drift_rng, mask_rng = map(np.random.default_rng, generators)
    initial = pos_rng.integers(data.SIZE, size=(n, 2))
    velocity = 2 * vel_rng.integers(2, size=(n, 2)) - 1
    path = data.reflect(initial, velocity, [0, 1, 2, 5])
    q = _camera_reliability(n, scenario, drift_rng)

    # A common uniform variate couples the corruption across conditions. The
    # inverse CDF draws from the interpolated noise law for each sensor reading.
    weight = np.stack((q, 1 - q), axis=1)[..., None]
    reliable = np.pad(data.RELIABLE, (1, 1))
    pmf = weight * reliable + (1 - weight) * data.WEAK
    thresholds = np.cumsum(pmf, axis=-1)[..., :-1]
    draws = noise_rng.random((n, 2, 3, 2))
    offsets = (draws[..., None] >= thresholds[:, :, None]).sum(axis=-1) - 2
    observed = np.clip(path[:, None, :3] + offsets, 0, data.MAX_COORD)
    if scenario in ("dropout", "drift_dropout"):
        observed[_outages(n, mask_rng)] = -1
    return observed, q, path[:, -1].copy()
