"""Matched finite-state filters for camera and telemetry reliability.

All non-oracle estimates use delivered coordinates only. Each motion state is
fresh per episode; reliability beliefs persist. The dropout mask omits missing
readings from the likelihood. Its occurrence carries no modeled health signal.
"""

from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

import data
from filters import CONTAMINATION, ENDPOINT, _emission_table, _observations


SLOW_MSD = 0.01
FAST_MSD = 0.0625


@lru_cache(maxsize=None)
def diffusion_kernel(n_states, mean_squared_step):
    """Reflecting path diffusion with a specified stationary mean square change.

    The continuous-time generator jumps with rate one to each available
    neighbor. Its symmetric kernel has a uniform stationary distribution.
    Solve for elapsed time separately on each grid to match E[(q'-q)^2] in
    reliability units. Higher moments and mixing times may still differ.
    """
    if n_states < 2:
        raise ValueError("a diffusion needs at least two states")
    grid = np.linspace(0, 1, n_states)
    if not 0 < mean_squared_step < 2 * grid.var():
        raise ValueError("step variance must be positive and below the independent-draw limit")
    generator = np.diag(np.ones(n_states - 1), 1) + np.diag(np.ones(n_states - 1), -1)
    generator -= np.diag(generator.sum(axis=1))
    rates, basis = np.linalg.eigh(generator)
    rates[-1] = 0.0  # The constant vector is exactly the stationary mode.
    coeff = ((grid - grid.mean()) @ basis) ** 2

    def target_residual(time):
        # Stationarity gives E[(q'-q)^2] = 2 Var(q) - 2 Cov(q',q).
        return float(2 / n_states * (-np.expm1(time * rates) @ coeff) - mean_squared_step)

    upper = 1.0
    while target_residual(upper) < 0:
        upper *= 2
    time = brentq(target_residual, 0.0, upper, xtol=1e-14)
    kernel = (basis * np.exp(time * rates)) @ basis.T
    # Tiny negative entries can result from cancellation in this eigensum.
    kernel = np.maximum(kernel, 0.0)
    kernel /= kernel.sum(axis=1, keepdims=True)
    kernel.setflags(write=False)
    return kernel


@lru_cache(maxsize=None)
def _track_table(n_states):
    """Three-frame likelihood for each delivered track, q and motion state."""
    good = _emission_table(data.RELIABLE, CONTAMINATION)
    weak = _emission_table(data.WEAK, CONTAMINATION)
    fraction = np.linspace(0, 1, n_states)[None, :, None]
    # Symbol data.SIZE represents a missing reading after validation.
    alphabet = data.SIZE + 1
    tracks = np.arange(alphabet ** 3)
    table = np.ones((len(tracks), n_states, len(ENDPOINT)))
    for frame, power in enumerate((2, 1, 0)):
        symbol = (tracks // alphabet ** power) % alphabet
        table *= (fraction * good[frame, symbol, None, :]
                  + (1 - fraction) * weak[frame, symbol, None, :])
    return table


def _moments(codes, n_states, independent):
    """Sum evidence and endpoint first moments over 18 equiprobable motion states."""
    table = _track_table(n_states)
    count = n_states ** 2 if independent else n_states
    shape = (len(codes), 2, count)
    evidence = np.empty(shape)
    moment = np.empty(shape)
    for left in range(0, len(codes), 256):
        span = slice(left, left + 256)
        camera = table[codes[span, 0]]
        telemetry = table[codes[span, 1]]
        if independent:
            # Each camera/telemetry q pair shares one unknown puck trajectory.
            t = telemetry.swapaxes(-1, -2)
            evidence[span] = (camera @ t).reshape(-1, 2, count)
            moment[span] = ((camera * ENDPOINT) @ t).reshape(-1, 2, count)
        else:
            # Opposite indices impose q_telemetry = 1 - q_camera.
            joint = camera * telemetry[:, :, ::-1, :]
            evidence[span] = joint.sum(axis=-1)
            moment[span] = joint @ ENDPOINT.astype(float)
    # Shared 1/18 prior factor cancels out of all posterior means.
    return evidence, moment


def _filter(q_pairs, transition, evidence, moment):
    sensor_q = np.empty((len(evidence), 2, 2))
    endpoint = np.empty(evidence.shape[:2])
    prior = np.full((2, len(q_pairs)), 1 / len(q_pairs))
    for episode in range(len(evidence)):
        joint = prior * evidence[episode]
        total = joint.sum(axis=1)
        endpoint[episode] = (prior * moment[episode]).sum(axis=1) / total
        posterior = joint / total[:, None]
        sensor_q[episode] = (posterior @ q_pairs).T  # Sensor, then axis.
        prior = posterior @ transition
    return sensor_q, endpoint


def _complements(grid):
    return np.column_stack((grid, 1 - grid))


def estimate(observed):
    """Map each method to (posterior sensor q [N,2,2], endpoint [N,2]).

    observed has shape (episodes, sensors, frames, axes), with -1 indicating
    missing data. Reliability estimates in each row use the current episode
    and the preceding episodes of this call. Start a new call for each stream.
    """
    observed = _observations(observed)
    alphabet = data.SIZE + 1
    codes = np.einsum("nsfa,f->nsa", observed, np.array([alphabet ** 2, alphabet, 1]))
    evidence, moment = _moments(codes, 11, independent=False)
    predictions = {
        "fixed": (np.full((len(codes), 2, 2), 0.5),
                  moment[:, :, 5] / evidence[:, :, 5])
    }
    for name, count, select in (("binary", 2, slice(None, None, 10)),
                                ("grid", 11, slice(None))):
        q_pairs = _complements(np.linspace(0, 1, count))
        for speed, msd in (("slow", SLOW_MSD), ("fast", FAST_MSD)):
            predictions[f"{name}_{speed}"] = _filter(
                q_pairs, diffusion_kernel(count, msd), evidence[:, :, select], moment[:, :, select])

    grid = np.linspace(0, 1, 7)
    evidence, moment = _moments(codes, len(grid), independent=True)
    transition = diffusion_kernel(len(grid), SLOW_MSD)
    camera, telemetry = np.meshgrid(grid, grid, indexing="ij")
    pairs = np.column_stack((camera.ravel(), telemetry.ravel()))
    predictions["independent"] = _filter(
        pairs, np.kron(transition, transition), evidence, moment)
    comp_indices = np.arange(len(grid)) * len(grid) + np.arange(len(grid) - 1, -1, -1)
    predictions["complement7"] = _filter(
        _complements(grid), transition, evidence[:, :, comp_indices], moment[:, :, comp_indices])
    return predictions
