"""Matched predictors of the signed forecast response to an announced telemetry delay.

All heads see identical on-time observations and fit exactly the same seven
response maps. Their sole difference is how they interpolate those maps in lag.
"""

from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve


TRAIN_DELAYS = (1, 3, 5, 7, 9, 11, 13)
PERIOD = 16
RIDGE = 1.0
HEADS = ("fourier", "natural_cubic", "periodic_cubic", "linear")


def _emission_table(law, size):
    """P(observed | physical cell), including clipping at the two walls."""
    cells = np.arange(size)
    table = np.zeros((size, size))
    for offset, probability in enumerate(law, start=-(len(law) // 2)):
        table[cells, np.clip(cells + offset, 0, size - 1)] += probability
    return table


@lru_cache(maxsize=1)
def _sensor_model():
    import data

    if 2 * data.MAX_COORD != PERIOD:
        raise ValueError("The protocol assumes a reflecting grid with period 16")
    phases = np.arange(PERIOD)
    unfolded = (phases[:, None] + np.arange(3)) % PERIOD
    tracks = data.MAX_COORD - np.abs(unfolded - data.MAX_COORD)
    # Under the source simulator's independent uniform initial coordinate and
    # velocity ±1, either velocity at a wall generates the same forward track.
    prior = np.ones(PERIOD)
    prior[[0, data.MAX_COORD]] = 2
    prior /= prior.sum()
    reliable = _emission_table(data.RELIABLE, data.SIZE)
    weak = _emission_table(data.WEAK, data.SIZE)
    return tracks, prior, reliable, weak


def _checked_observations(values):
    values = np.asarray(values)
    if values.ndim != 3 or values.shape[1:] != (3, 2):
        raise ValueError("Expected observed coordinates of shape (n,3,2)")
    if not np.issubdtype(values.dtype, np.integer) or np.any((values < 0) | (values > PERIOD // 2)):
        raise ValueError("Expected integer coordinates on the reflecting grid")
    return values


def state_features(visual, telemetry):
    """Shared N-by-301 design, derived exclusively from the two on-time histories.

    Per-axis phase posteriors marginalize the known nominal noise laws. Twelve
    sensor residuals distinguish noisy measurements consistent with the same
    phase. No true phases, delayed readings, or model outputs enter this design.
    """
    visual = _checked_observations(visual)
    telemetry = _checked_observations(telemetry)
    if visual.shape != telemetry.shape:
        raise ValueError("The two streams need the same episode count")
    tracks, prior, reliable, weak = _sensor_model()
    posteriors = []
    residuals = []
    for axis, (visual_law, telemetry_law) in enumerate(((reliable, weak), (weak, reliable))):
        likelihood = np.broadcast_to(prior, (len(visual), PERIOD)).copy()
        for t in range(3):
            latent = tracks[:, t]
            likelihood *= visual_law[latent, visual[:, t, axis, None]]
            likelihood *= telemetry_law[latent, telemetry[:, t, axis, None]]
        mass = likelihood.sum(axis=1, keepdims=True)
        if np.any(mass == 0):
            raise ValueError("An observed history is impossible under the nominal sensor law")
        posterior = likelihood / mass
        mean_track = posterior @ tracks
        posteriors.append(posterior)
        residuals.extend((visual[:, :, axis] - mean_track, telemetry[:, :, axis] - mean_track))
    px, py = posteriors
    joint = (px[:, :, None] * py[:, None, :]).reshape(len(px), PERIOD * PERIOD)
    return np.column_stack((np.ones(len(visual)), px, py, joint, *residuals))


def fit_knot_maps(features, deltas):
    """Fit all knots to shared ridge regression, with an unpenalized intercept.

    Inputs are (episodes, features) and (episodes, 7 delays, 2 coordinates).
    Returns a (features, 7, 2) coefficient tensor. Ridge is added to the raw
    design Gram matrix (sum-of-squares loss), without cross-validation.
    """
    x = np.asarray(features, dtype=float)
    y = np.asarray(deltas, dtype=float)
    if x.ndim != 2 or not len(x) or y.shape != (len(x), len(TRAIN_DELAYS), 2):
        raise ValueError("Invalid design or training responses")
    if not np.all(x[:, 0] == 1):
        raise ValueError("The first design column must be the intercept")
    gram = x.T @ x
    gram.flat[::len(gram) + 1] += RIDGE
    gram[0, 0] -= RIDGE
    maps = solve(gram, x.T @ y.reshape(len(x), -1), assume_a="pos")
    return maps.reshape(x.shape[1], len(TRAIN_DELAYS), 2)


def _harmonics(lags):
    angles = 2 * np.pi * lags[:, None] * np.arange(1, 4) / PERIOD
    return np.column_stack((np.ones(len(lags)), np.cos(angles), np.sin(angles)))


def lag_weights(delays, head):
    """Get coefficients of the seven learned maps for each requested delay."""
    delays = np.atleast_1d(np.asarray(delays, dtype=float))
    if delays.ndim != 1 or not np.all(np.isfinite(delays)):
        raise ValueError("Delays must be a finite vector")
    knots = np.array(TRAIN_DELAYS, dtype=float)
    basis = np.eye(len(knots))
    if head == "fourier":
        return np.linalg.solve(_harmonics(knots).T, _harmonics(delays).T).T
    if head == "periodic_cubic":
        periodic_knots = np.append(knots, knots[0] + PERIOD)
        spline = CubicSpline(periodic_knots, np.vstack((basis, basis[0])), bc_type="periodic")
        return spline(delays)
    if head == "natural_cubic":
        spline = CubicSpline(knots, basis, bc_type="natural")
        inside = np.clip(delays, knots[0], knots[-1])
        return spline(inside) + (delays - inside)[:, None] * spline(inside, 1)
    if head == "linear":
        left = np.clip(np.searchsorted(knots, delays, side="right") - 1, 0, len(knots) - 2)
        fraction = ((delays - knots[left]) / (knots[left + 1] - knots[left]))[:, None]
        return basis[left] + fraction * (basis[left + 1] - basis[left])
    raise ValueError(f"Unknown head {head!r}; expected one of {HEADS}")


def predict(features, maps, delays, head):
    """Predict (episodes, requested delays, 2) signed changes in grid cells."""
    weights = lag_weights(delays, head)
    coefficients = np.einsum("dk,pkc->pdc", weights, maps)
    return (features @ coefficients.reshape(coefficients.shape[0], -1)).reshape(len(features), len(weights), 2)
