"""Independent per-sensor strengths and a paired unseen-noise stress test."""
from operator import index

import numpy as np

import data
from adaptive_fusion.continuous_drift import simulator as pilot


TRAIN_SCENARIOS = ("complementary", "independent")
SCENARIOS = (*TRAIN_SCENARIOS, "shifted", "abrupt")


def _independent_strengths(n, seeds):
    """Smoothly interpolate independent random knots in each sensor and axis."""
    episode = np.arange(n)
    strengths = np.empty((n, 2, 2))
    for channel, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        spacing = rng.integers(24, 55)
        phase = rng.integers(spacing)
        left, remainder = np.divmod(episode + phase, spacing)
        fraction = remainder / spacing
        smooth = fraction ** 2 * (3 - 2 * fraction)
        anchors = rng.uniform(0.04, 0.96, size=(n + phase) // spacing + 2)
        sensor, axis = divmod(channel, 2)
        strengths[:, sensor, axis] = anchors[left] + smooth * (anchors[left + 1] - anchors[left])
    return strengths


def generate(seed, n, scenario):
    """Return delivered readings, hidden strengths, and endpoints for scoring.

    Readings have shape (episodes, sensors, frames, axes) with -1 marking
    missing sensors. Strengths have shape (episodes, sensors, axes); each
    is the reliable component's probability for one reading. Forecast inputs
    consist solely of the delivered readings.
    """
    weak = data.SHIFTED_WEAK if scenario == "shifted" else data.WEAK
    return _generate(seed, n, scenario, weak)


def _generate(seed, n, scenario, weak):
    """Render a scenario with a specified symmetric weak-error distribution."""
    n = index(n)
    if n < 0 or scenario not in SCENARIOS:
        raise ValueError(f"expected n >= 0 and scenario in {SCENARIOS}")

    # Preserve the five pilot RNG streams and use one new child per independent
    # channel. The same seed couples latent motion, noise draws, and outages.
    seeds = np.random.SeedSequence(seed).spawn(9)
    pos_rng, vel_rng, noise_rng, drift_rng, mask_rng = map(np.random.default_rng, seeds[:5])
    initial = pos_rng.integers(data.SIZE, size=(n, 2))
    velocity = 2 * vel_rng.integers(2, size=(n, 2)) - 1
    path = data.reflect(initial, velocity, [0, 1, 2, 5])
    if scenario in ("independent", "shifted"):
        strengths = _independent_strengths(n, seeds[5:])
    else:
        drift_law = "drift" if scenario == "complementary" else "abrupt"
        camera = pilot._camera_reliability(n, drift_law, drift_rng)
        strengths = np.stack((camera, 1 - camera), axis=1)

    radius = len(weak) // 2
    reliable = np.pad(data.RELIABLE, radius - len(data.RELIABLE) // 2)
    weights = strengths[..., None]
    pmf = weights * reliable + (1 - weights) * weak
    thresholds = np.cumsum(pmf, axis=-1)[..., :-1]
    uniform = noise_rng.random((n, 2, 3, 2))
    offsets = (uniform[..., None] >= thresholds[:, :, None]).sum(axis=-1) - radius
    observed = np.clip(path[:, None, :3] + offsets, 0, data.MAX_COORD)
    observed[pilot._outages(n, mask_rng)] = -1
    return observed, strengths, path[:, -1].copy()
