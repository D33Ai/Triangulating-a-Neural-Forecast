"""Amortized period inference from noisy calibration observations.

The training target is the numerical sinusoid fit to a full training trace.
Each student sees only its designated prefix. The same API and learned period
are available to every downstream response estimator.
"""

from dataclasses import dataclass

import numpy as np

from estimators import numerical_period


CONTEXTS = (12, 48)
HIDDEN_SIZE = 64
PROJECTION_SEED = 910531
RIDGE = 1e-3
EPSILON = 1e-6


@dataclass(frozen=True)
class ClockHead:
    mean: np.ndarray
    scale: np.ndarray
    projection: np.ndarray
    coefficients: np.ndarray


def _trace_features(visible, context):
    if context not in CONTEXTS:
        raise ValueError(f"unsupported calibration context: {context}")
    camera = np.asarray(visible["cal_visual"][:, :context], dtype=np.float64)
    telemetry = np.asarray(visible["cal_telemetry"][:, :context], dtype=np.float64)
    if camera.shape != telemetry.shape or camera.shape[1:] != (context, 2):
        raise ValueError("calibration arrays must contain the requested frames and both coordinates")
    trace = 0.5 * (camera + telemetry)
    variance = trace.var(axis=1)
    columns = []
    for lag in range(1, context // 2 + 1):
        increment = trace[:, lag:] - trace[:, :-lag]
        energy = (increment * increment).mean(axis=1)
        if lag == 1:
            first_energy = energy
        columns.append(energy / (2 * variance + EPSILON))
    columns.extend([np.log(variance + EPSILON), np.log(first_energy + EPSILON)])
    return np.concatenate(columns, axis=1)


def _design(standardized, projection):
    nonlinear = np.tanh(standardized @ projection)
    return np.column_stack([np.ones(len(standardized)), standardized, nonlinear])


def fit_clock(visible):
    """Distill observation-only teacher log frequencies into two prefix models."""
    period = numerical_period(visible, context=48)
    target = -np.log(period)
    heads = {}
    for context in CONTEXTS:
        features = _trace_features(visible, context)
        mean = features.mean(axis=0)
        scale = features.std(axis=0)
        scale[scale < EPSILON] = 1.0
        standardized = (features - mean) / scale
        rng = np.random.default_rng(PROJECTION_SEED)
        projection = rng.normal(0, 1 / np.sqrt(features.shape[1]),
                                (features.shape[1], HIDDEN_SIZE))
        design = _design(standardized, projection)
        gram = design.T @ design / len(design)
        penalty = np.full(len(gram), RIDGE)
        penalty[0] = 0.0
        coefficients = np.linalg.solve(
            gram + np.diag(penalty), design.T @ target / len(design))
        heads[context] = ClockHead(mean, scale, projection, coefficients)
    return heads


def clock_predict(clock, visible, context):
    """Apply frozen training statistics and return one bounded period per episode."""
    head = clock[context]
    features = _trace_features(visible, context)
    design = _design((features - head.mean) / head.scale, head.projection)
    log_frequency = design @ head.coefficients
    return np.exp(-np.clip(log_frequency, np.log(1 / 64), np.log(1 / 5)))
