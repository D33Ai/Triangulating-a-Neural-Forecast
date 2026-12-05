"""Training-informed numerical frequency estimation for the fresh replication.

The prior is fitted only to floating-mean sinusoid fits on training calibration
records. The test-time profile likelihood uses the permitted prefix from each
calibration record, with the same four channels and sinusoid design as the
unregularized frequency estimator.
"""

import numpy as np

from estimators import BATCH_SIZE, FREQUENCIES, _frequency_design, numerical_period


LOG_BANDWIDTH = 0.15
UNIFORM_WEIGHT = 0.10
PROFILE_VARIANCE = 4.0


def fit_prior(train_visible):
    """Return log prior mass at grid nodes, including trapezoidal weights."""
    teacher_period = numerical_period(train_visible, context=48)
    if not len(teacher_period):
        raise ValueError("at least one training calibration record is required")
    teacher_log_frequency = -np.log(teacher_period)
    log_grid = np.log(FREQUENCIES)
    density = np.zeros_like(FREQUENCIES)
    for start in range(0, len(teacher_period), BATCH_SIZE):
        centers = teacher_log_frequency[start:start + BATCH_SIZE, None]
        z = (log_grid - centers) / LOG_BANDWIDTH
        density += np.exp(-0.5 * z * z).sum(axis=0)
    # Gaussian KDE in log frequency. Constants cancel when normalizing on this
    # fixed domain; the 1/f Jacobian is required for a density in frequency.
    density /= FREQUENCIES
    weights = np.ones_like(FREQUENCIES)
    weights[[0, -1]] = 0.5
    kde_mass = density * weights
    mass = ((1 - UNIFORM_WEIGHT) * kde_mass / kde_mass.sum()
            + UNIFORM_WEIGHT * weights / weights.sum())
    return np.log(mass)


def prior_period(model, visible, context):
    """Invert posterior mean frequency under a tempered profile likelihood."""
    design = _frequency_design(context)
    tracks = np.concatenate((visible["cal_visual"][:, :context],
                             visible["cal_telemetry"][:, :context]), axis=2)
    if tracks.shape[1:] != (context, 4):
        raise ValueError("calibration sensors must have the requested frames and both coordinates")
    if np.shape(model) != FREQUENCIES.shape:
        raise ValueError("prior shape must match the frequency grid")
    periods = np.empty(len(tracks))
    for start in range(0, len(tracks), BATCH_SIZE):
        chunk = tracks[start:start + BATCH_SIZE]
        four_series = chunk.transpose(0, 2, 1).reshape(-1, context)
        projected = (four_series @ design).reshape(len(chunk), 4, len(FREQUENCIES), 2)
        power = np.einsum("ncfi,ncfi->nf", projected, projected)
        # For a fixed trace, minimized SSE = centered energy - projection power.
        # Centered energy cancels when normalizing the likelihood across f.
        log_posterior = model + power / (2 * PROFILE_VARIANCE)
        mass = np.exp(log_posterior - log_posterior.max(axis=1, keepdims=True))
        periods[start:start + len(chunk)] = mass.sum(axis=1) / (mass @ FREQUENCIES)
    return periods
