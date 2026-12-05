"""Paired random-feature neural endpoint regressors for the 9-cell puck axes.

Only fit() accepts endpoint labels. Both regressors share their random weights,
feature map, axis pooling, ridge penalty, and motion-independent readout. The
mask_q variant also sees the caller's causal camera and telemetry q estimates.
"""

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits


HIDDEN = 384
RIDGE = 1e-4
BATCH_AXES = 1024
SENSOR_FEATURES = 36
INPUT_DIM = 2 * (2 * SENSOR_FEATURES + 1)
FEATURE_DIM = INPUT_DIM + HIDDEN
LEVELS = np.eye(10)


def _axis_examples(observed, estimated_camera, estimated_telemetry):
    observed = np.asarray(observed)
    if observed.ndim != 4 or observed.shape[1:] != (2, 3, 2) or not len(observed):
        raise ValueError("expected nonempty observations shaped (n,2,3,2)")
    if not np.issubdtype(observed.dtype, np.integer) or np.any((observed < -1) | (observed > 8)):
        raise ValueError("expected integer readings in [0,8] or -1")
    estimates = np.stack((estimated_camera, estimated_telemetry), axis=-1).astype(float, copy=False)
    if estimates.shape != (len(observed), 2, 2) or not np.isfinite(estimates).all():
        raise ValueError("expected finite camera and telemetry estimates, each shaped (n,2)")
    if np.any((estimates < -1e-9) | (estimates > 1 + 1e-9)):
        raise ValueError("quality estimates must be in [0,1]")
    # (episode, axis) becomes the row index; sensors and frame order stay fixed.
    tracks = observed.transpose(0, 3, 1, 2).reshape(-1, 2, 3)
    return tracks, np.clip(estimates.reshape(-1, 2), 0, 1)


def _inputs(tracks, estimated):
    valid = tracks >= 0
    category = np.where(valid, tracks, 9)
    cells = LEVELS[category].reshape(len(tracks), 2, 30)
    centered = np.where(valid, (tracks.astype(float) - 4) / 4, 0)
    valid_pairs = valid[:, :, 1:] & valid[:, :, :-1]
    difference = np.where(valid_pairs, np.diff(centered, axis=2), 0)
    available = valid.any(axis=2, keepdims=True)
    raw = np.concatenate((cells, centered, difference, available), axis=2)
    quality = estimated[:, :, None] - 0.5
    return np.concatenate((raw, quality, raw * quality), axis=2).reshape(len(tracks), INPUT_DIM)


class Heads:
    """One paired initialization; only the final scalar readout is fitted per head."""

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        # The sparse input contains six active cell indicators per axis example.
        self.projection = rng.normal(0, 0.5, (INPUT_DIM, HIDDEN))
        self.bias = rng.standard_normal(HIDDEN)
        self.readouts = {}

    def _features(self, tracks, estimated):
        direct = _inputs(tracks, estimated)
        mirror = _inputs(np.where(tracks >= 0, 8 - tracks, -1), estimated)
        direct_hidden = np.maximum(direct @ self.projection + self.bias, 0)
        mirror_hidden = np.maximum(mirror @ self.projection + self.bias, 0)
        # Equal-and-opposite centered endpoints on reflected readings; both
        # heads have this same board-symmetry prior. No latent paths are used.
        return np.concatenate((direct - mirror, direct_hidden - mirror_hidden), axis=1) * 0.5

    def fit(self, observed, estimated_camera, estimated_telemetry, endpoint):
        """Fit both readouts on offline training rows with supplied causal q estimates."""
        tracks, estimated = _axis_examples(observed, estimated_camera, estimated_telemetry)
        endpoint = np.asarray(endpoint, dtype=float)
        if endpoint.shape != (len(observed), 2) or not np.isfinite(endpoint).all():
            raise ValueError("expected finite training endpoints shaped (n,2)")
        target = (endpoint.reshape(-1) - 4) / 4
        fitted = {}
        with threadpool_limits(limits=1, user_api="blas"):
            for name in ("mask_only", "mask_q"):
                gram = np.eye(FEATURE_DIM) * (len(tracks) * RIDGE)
                rhs = np.zeros(FEATURE_DIM)
                for start in range(0, len(tracks), BATCH_AXES):
                    rows = slice(start, start + BATCH_AXES)
                    q = estimated[rows] if name == "mask_q" else np.full_like(estimated[rows], 0.5)
                    features = self._features(tracks[rows], q)
                    gram += features.T @ features
                    rhs += features.T @ target[rows]
                fitted[name] = solve(gram, rhs, assume_a="pos")
        self.readouts = fitted
        return self

    def predict(self, observed, estimated_camera, estimated_telemetry):
        """Forecast each episode from its received readings, masks, and estimated q."""
        if not self.readouts:
            raise ValueError("fit both readouts on offline training data first")
        tracks, estimated = _axis_examples(observed, estimated_camera, estimated_telemetry)
        predictions = {}
        with threadpool_limits(limits=1, user_api="blas"):
            for name, coefficient in self.readouts.items():
                values = np.empty(len(tracks))
                for start in range(0, len(tracks), BATCH_AXES):
                    rows = slice(start, start + BATCH_AXES)
                    q = estimated[rows] if name == "mask_q" else np.full_like(estimated[rows], 0.5)
                    values[rows] = 4 + 4 * (self._features(tracks[rows], q) @ coefficient)
                predictions[name] = np.clip(values.reshape(-1, 2), 0, 8)
        return predictions
