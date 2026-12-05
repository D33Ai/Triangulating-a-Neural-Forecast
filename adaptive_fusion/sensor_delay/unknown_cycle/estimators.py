"""Cycle-blind estimators trained on noisy observations and training responses.

The input API accepts four measured arrays. The calibration track belongs to a
separate trajectory. Each episode gets a fresh numerical frequency fit. No
simulator module, period vocabulary, training/test identifier, generator
parameters or hidden response enters a feature map.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve
from threadpoolctl import threadpool_limits


HEADS = ("harmonic", "periodic_spline", "raw_spline", "lag_linear")
FREQUENCIES = np.linspace(1 / 64, 1 / 5, 513)
RIDGE = 1e-4
RANDOM_SEED = 830271
HIDDEN_WIDTH = 32
BATCH_SIZE = 384


@lru_cache(maxsize=2)
def _frequency_design(context):
    """Whiten both mean-centered sinusoid columns at each trial frequency."""
    if context not in (12, 48):
        raise ValueError("context must be 12 or 48 frames")
    angles = 2 * np.pi * FREQUENCIES[:, None] * np.arange(context)
    columns = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    columns -= columns.mean(axis=1, keepdims=True)
    q, _ = np.linalg.qr(columns)
    return np.ascontiguousarray(q.transpose(1, 0, 2).reshape(context, -1))


def numerical_period(visible, context):
    """Profile out four offsets and four pairs of sine/cosine coefficients."""
    design = _frequency_design(context)
    tracks = np.concatenate((visible["cal_visual"][:, :context],
                             visible["cal_telemetry"][:, :context]), axis=2)
    if tracks.shape[1:] != (context, 4):
        raise ValueError("calibration sensors must have at least context frames and two axes")
    frequencies = np.empty(len(tracks))
    for start in range(0, len(tracks), BATCH_SIZE):
        chunk = tracks[start:start + BATCH_SIZE]
        # Offsets are orthogonal to the two centered columns. The maximizer
        # of projection energy minimizes pooled residual sum of squares.
        four_series = chunk.transpose(0, 2, 1).reshape(-1, context)
        coeff = (four_series @ design).reshape(len(chunk), 4, len(FREQUENCIES), 2)
        power = np.einsum("ncfi,ncfi->nf", coeff, coeff)
        rows = np.arange(len(chunk))
        peaks = power.argmax(axis=1)
        lo = power[rows, np.maximum(peaks - 1, 0)]
        mid = power[rows, peaks]
        hi = power[rows, np.minimum(peaks + 1, len(FREQUENCIES) - 1)]
        second_difference = lo - 2.0 * mid + hi
        interior = (peaks > 0) & (peaks < len(FREQUENCIES) - 1) & (second_difference < 0)
        offset = np.divide(0.5 * (lo - hi), second_difference,
                           out=np.zeros_like(mid), where=interior)
        frequencies[start:start + len(chunk)] = (FREQUENCIES[peaks]
            + np.clip(offset, -0.5, 0.5) * (FREQUENCIES[1] - FREQUENCIES[0]))
    return 1 / frequencies


def _period_input(visible, context, periods):
    if periods is None:
        return numerical_period(visible, context)
    values = np.asarray(periods, dtype=float)
    if values.shape != (len(visible["visual"]),) or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("estimated periods must contain one positive finite value per episode")
    return values


def _current(visible, periods):
    # Data-dependent scalar frequency is available to every head, including
    # those using raw lag. Scaling is based on training episodes alone.
    reads = np.concatenate((visible["visual"], visible["telemetry"]), axis=2).astype(float)
    if reads.shape[1:] != (3, 4):
        raise ValueError("current sensor observations must have shape (n, 3, 2) per sensor")
    return np.column_stack((reads.reshape(len(reads), -1),
                            np.diff(reads, axis=1).reshape(len(reads), -1),
                            1 / periods))


def _state(raw, center, scale):
    x = (raw - center) / scale
    rng = np.random.default_rng(RANDOM_SEED)
    weights = rng.normal(0, 1 / np.sqrt(x.shape[1]), (x.shape[1], HIDDEN_WIDTH))
    bias = rng.normal(0, 0.5, HIDDEN_WIDTH)
    return np.column_stack((np.ones(len(x)), x, np.tanh(x @ weights + bias)))


def _phase_basis(head, phase):
    if head == "harmonic":
        angles = 2 * np.pi * phase[..., None] * np.arange(1, 4)
        return np.concatenate((np.ones((*phase.shape, 1)),
                               np.cos(angles), np.sin(angles)), axis=-1)
    # Cardinal cubic B-splines on the unit circle, seven evenly spaced
    # translates. Their sum is one. Hence this basis also includes a constant.
    distance = np.abs((7 * phase[..., None] - np.arange(7) + 3.5) % 7 - 3.5)
    return (np.maximum(2 - distance, 0)**3 - 4 * np.maximum(1 - distance, 0)**3) / 6


@lru_cache(maxsize=2)
def _phase_whitener(head):
    phase = np.arange(2048) / 2048
    basis = _phase_basis(head, phase)
    eig, vec = np.linalg.eigh(basis.T @ basis / len(basis))
    return (vec * (1 / np.sqrt(eig))) @ vec.T


def _lag_basis(head, lags, periods, knots):
    if head in ("harmonic", "periodic_spline"):
        phase = np.asarray(lags)[None, :] / periods[:, None]
        return _phase_basis(head, phase) @ _phase_whitener(head)
    eye = np.eye(len(knots))
    if head == "raw_spline":
        curve = CubicSpline(knots, eye, axis=0, bc_type="natural")
        inner = np.clip(lags, knots[0], knots[-1])
        values = curve(inner) + (lags - inner)[:, None] * curve(inner, 1)
    else:
        left = np.clip(np.searchsorted(knots, lags, side="right") - 1, 0, len(knots) - 2)
        frac = ((lags - knots[left]) / (knots[left + 1] - knots[left]))[:, None]
        values = (1 - frac) * eye[left] + frac * eye[left + 1]
    # Unit RMS under the uniform measure on the seven raw training knots.
    return np.broadcast_to(values * np.sqrt(len(knots)),
                           (len(periods), len(lags), len(knots)))


@dataclass
class FittedModel:
    context: int
    knots: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    coefficients: dict


def fit(visible, response, lags, context, periods=None):
    """Fit tensor-product ridge heads to the same (episode, lag, xy) labels."""
    knots = np.asarray(lags, dtype=float)
    if knots.ndim != 1 or len(knots) != 7 or np.any(np.diff(knots) <= 0):
        raise ValueError("exactly seven increasing training knots are required")
    response = np.asarray(response, dtype=float)
    with threadpool_limits(limits=1, user_api="blas"):
        periods = _period_input(visible, context, periods)
        if response.shape != (len(periods), len(knots), 2):
            raise ValueError("training responses must have shape (n, 7, 2)")
        raw = _current(visible, periods)
        center = raw.mean(axis=0)
        scale = raw.std(axis=0)
        scale[scale < 1e-12] = 1
        state = _state(raw, center, scale)
        width = state.shape[1]
        labels = response.reshape(-1, 2)
        # Minimize mean squared residual plus RIDGE times squared coefficients.
        # At the raw training knots both interpolation heads have identical
        # identity designs. Fit their seven response vectors in one solve.
        gram = state.T @ state + np.eye(width) * RIDGE * len(state)
        rhs = state.T @ response.reshape(len(state), -1) / np.sqrt(len(knots))
        raw_coef = solve(gram, rhs, assume_a="pos").reshape(width, len(knots), 2)
        coefs = {"raw_spline": raw_coef, "lag_linear": raw_coef}
        for head in ("harmonic", "periodic_spline"):
            size = width * len(knots)
            gram = np.eye(size) * (RIDGE * len(labels))
            rhs = np.zeros((size, 2))
            for start in range(0, len(state), BATCH_SIZE):
                stop = min(start + BATCH_SIZE, len(state))
                basis = _lag_basis(head, knots, periods[start:stop], knots)
                design = (state[start:stop, None, :, None] * basis[:, :, None, :])
                design = design.reshape(-1, size)
                gram += design.T @ design
                rhs += design.T @ response[start:stop].reshape(-1, 2)
            coefs[head] = solve(gram, rhs, assume_a="pos").reshape(width, len(knots), 2)
    return FittedModel(context, knots, center, scale, coefs)


def predict(model, visible, lags, context, periods=None):
    """Generate signed xy response arrays for arbitrary frame delays."""
    if context != model.context:
        raise ValueError("prediction context must match the fitted model")
    with threadpool_limits(limits=1, user_api="blas"):
        periods = _period_input(visible, context, periods)
        state = _state(_current(visible, periods), model.center, model.scale)
        lags = np.asarray(lags, dtype=float)
        preds = {}
        for head in HEADS:
            basis = _lag_basis(head, lags, periods, model.knots)
            amps = (state @ model.coefficients[head].reshape(state.shape[1], -1))
            preds[head] = np.einsum("nlk,nkc->nlc", basis, amps.reshape(len(state), 7, 2))
        preds["zero"] = np.zeros_like(preds["harmonic"])
    return preds, periods
