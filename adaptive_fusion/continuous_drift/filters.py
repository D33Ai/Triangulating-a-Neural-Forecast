"""Causal reliability filters and endpoint estimators for the public puck task.

Each axis has a fresh, uniform start/velocity state per episode. Only its
camera reliable-noise mixture fraction q persists between episodes. Telemetry
uses 1-q. Conditional on the state and q, all observed readings are independent.
"""

import numpy as np

import data


GRID = np.linspace(0.0, 1.0, 21)
STEP_SD = 0.08
SWITCH_CHANCE = 1 / 16
CONTAMINATION = 1e-6

START = np.repeat(np.arange(data.SIZE), 2)[:, None]
VELOCITY = np.tile([-1, 1], data.SIZE)[:, None]
PATHS = data.reflect(START, VELOCITY, [0, 1, 2, 5])[:, :, 0]
ENDPOINT = PATHS[:, -1]


def _reflecting_kernel():
    """Discretized Gaussian increments, folded back at both grid endpoints."""
    width = len(GRID) - 1
    # Beyond ten standard deviations the omitted mass is below 2e-23.
    radius = int(np.ceil(10 * STEP_SD * width))
    offsets = np.arange(-radius, radius + 1)
    mass = np.exp(-0.5 * (offsets / (STEP_SD * width)) ** 2)
    kernel = np.zeros((len(GRID), len(GRID)))
    for index in range(len(GRID)):
        destinations = width - np.abs((index + offsets) % (2 * width) - width)
        np.add.at(kernel[index], destinations, mass)
    return kernel / kernel.sum(axis=1, keepdims=True)


def _emission_table(noise, contamination):
    """Emission indexed by frame, delivered value (9 = missing), motion state."""
    table = np.zeros((3, data.SIZE + 1, len(PATHS)))
    state_indices = np.arange(len(PATHS))
    for frame in range(3):
        for offset, prob in zip(np.arange(len(noise)) - len(noise) // 2, noise):
            received = np.clip(PATHS[:, frame] + offset, 0, data.MAX_COORD)
            table[frame, received, state_indices] += prob
    table = (1 - contamination) * table + contamination / data.SIZE
    table[:, data.SIZE] = 1.0
    return table


def _observations(observed):
    observed = np.asarray(observed)
    if observed.ndim != 4 or observed.shape[1:] != (2, 3, 2):
        raise ValueError("expected (episodes, 2 sensors, 3 frames, 2 axes)")
    if (not np.issubdtype(observed.dtype, np.integer)
            or np.any(observed < -1) or np.any(observed > data.MAX_COORD)):
        raise ValueError("readings must be integers from -1 (missing) to 8")
    return np.where(observed == -1, data.SIZE, observed)


def _moments(observed, camera_q, contamination):
    """Marginal likelihood and joint endpoint first moment for each proposed q.

    camera_q has shape (1,1,k) for a shared grid or (n,2,1) for an oracle.
    Both outputs omit the same constant motion prior factor 1/18.
    """
    good = _emission_table(data.RELIABLE, contamination)
    weak = _emission_table(data.WEAK, contamination)
    shape = (len(observed), 2, camera_q.shape[-1])
    evidence = np.empty(shape)
    moment = np.empty(shape)
    for left in range(0, len(observed), 256):
        span = slice(left, left + 256)
        readings = observed[span]
        q = camera_q if len(camera_q) == 1 else camera_q[span]
        likelihood = np.ones((len(readings), 2, q.shape[-1], len(PATHS)))
        for sensor, fraction in enumerate((q, 1 - q)):
            for frame in range(3):
                received = readings[:, sensor, frame, :]
                reliable = good[frame, received]
                noisy = weak[frame, received]
                likelihood *= (fraction[..., None] * reliable[:, :, None, :]
                               + (1 - fraction[..., None]) * noisy[:, :, None, :])
        evidence[span] = likelihood.sum(axis=-1)
        moment[span] = likelihood @ ENDPOINT.astype(float)
    return evidence, moment


def _forward(q_values, transition, evidence, moment):
    """Update reliability and predict position from this episode's joint law."""
    confidence = np.empty(evidence.shape[:2])
    endpoint = np.empty(evidence.shape[:2])
    prior = np.full((2, len(q_values)), 1 / len(q_values))
    for episode, likelihood in enumerate(evidence):
        weighted = prior * likelihood
        normalizer = weighted.sum(axis=1)
        endpoint[episode] = (prior * moment[episode]).sum(axis=1) / normalizer
        posterior = weighted / normalizer[:, None]
        confidence[episode] = posterior @ q_values
        prior = posterior @ transition
    return confidence, endpoint


def infer(observed):
    """Estimate camera q and t=5 coordinates; receives no labels or schedule."""
    observed = _observations(observed)
    evidence, moment = _moments(observed, GRID[None, None, :], CONTAMINATION)
    middle = len(GRID) // 2
    weights = {"fixed": np.full(observed.shape[0:1] + (2,), 0.5)}
    predictions = {"fixed": moment[:, :, middle] / evidence[:, :, middle]}
    select = [0, len(GRID) - 1]
    jump = SWITCH_CHANCE
    binary_transition = np.array([[1 - jump, jump], [jump, 1 - jump]])
    weights["binary"], predictions["binary"] = _forward(
        GRID[select], binary_transition, evidence[:, :, select], moment[:, :, select])
    weights["continuous"], predictions["continuous"] = _forward(
        GRID, _reflecting_kernel(), evidence, moment)
    return weights, predictions


def oracle(observed, true_q):
    """Diagnostic only: conditional mean given the simulator's hidden true q."""
    observed = _observations(observed)
    true_q = np.asarray(true_q, dtype=float)
    if true_q.shape != (len(observed), 2) or not np.all((true_q >= 0) & (true_q <= 1)):
        raise ValueError("true_q must have shape (episodes, 2), with values in [0,1]")
    evidence, moment = _moments(observed, true_q[:, :, None], contamination=0.0)
    if np.any(evidence == 0):
        raise ValueError("observations impossible under the supplied oracle noise law")
    return (moment / evidence)[:, :, 0]
