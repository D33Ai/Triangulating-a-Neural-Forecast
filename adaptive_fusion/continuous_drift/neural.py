"""Forecast from observed tracks with the released seed-11 CNN/world-model pair."""

import numpy as np

import data
from axis_routing import axis_evidence, route_four
from run_experiment import FrozenPair, SensorGate, mix, persistent_gate, sigmoid, track_code


def _masked_evidence(gate, visual, telemetry, present):
    """Log evidence for x/y swaps. Each absent sensor contributes a log ratio of zero."""
    complete = present.all(axis=1)
    evidence = np.zeros((len(visual), 2))
    evidence[complete] = axis_evidence(gate, visual[complete], telemetry[complete])
    visual_only = present[:, 0] & ~present[:, 1]
    telemetry_only = present[:, 1] & ~present[:, 0]
    for axis, sign in enumerate((-1, 1)):
        evidence[visual_only, axis] = sign * gate.log_ratio[track_code(visual[visual_only], axis)]
        evidence[telemetry_only, axis] = -sign * gate.log_ratio[track_code(telemetry[telemetry_only], axis)]
    return evidence


def _flip_x(probabilities):
    """Convert camera reliability to swap weights or back, given the nominal x/y wiring."""
    return np.column_stack((1 - probabilities[:, 0], probabilities[:, 1]))


class NeuralRouter:
    def __init__(self, root):
        train = data.load("train", 8192)
        self.gate = SensorGate(train["visual"], train["telemetry"])
        self.pair = FrozenPair(root)

    def predict(self, observed, weights):
        """Return six forecasts and the legacy per-axis camera reliability proxy.

        observed is integer [episode, sensor, frame, axis]. A whole sensor marked
        -1 is unavailable for that episode. weights contains causal camera
        reliable-noise fractions from the fixed, binary, and continuous models.
        Fractional reliability interpolates frozen endpoint candidates. It is a
        routing heuristic even when the numerical model estimates q exactly.
        """
        observed = np.asarray(observed)
        if observed.ndim != 4 or observed.shape[1:] != (2, 3, 2) or len(observed) == 0:
            raise ValueError("expected nonempty observed tracks shaped (n,2,3,2)")
        if not np.issubdtype(observed.dtype, np.integer) or np.any((observed < -1) | (observed > data.MAX_COORD)):
            raise ValueError("expected integer readings in [0,8] or -1")
        valid = observed != -1
        present = valid.all(axis=(2, 3))
        if np.any(present != valid.any(axis=(2, 3))):
            raise ValueError("the neural adapter supports whole-sensor outages only")

        visual, telemetry = observed[:, 0], observed[:, 1]
        evidence = _masked_evidence(self.gate, visual, telemetry, present)
        history = np.column_stack([persistent_gate(evidence[:, i]) for i in range(2)])
        joint = evidence.sum(axis=1)

        # Fill only for the frozen networks, after all empirical evidence is computed.
        center = data.MAX_COORD // 2
        both_missing = ~present.any(axis=1)
        v = np.where(present[:, 0, None, None], visual, telemetry)
        t = np.where(present[:, 1, None, None], telemetry, visual)
        v[both_missing] = center
        t[both_missing] = center
        nominal, both = self.pair.both_orders(v, t)
        swap_x, swap_y = self.pair.both_orders(np.where([True, False], t, v),
                                               np.where([True, False], v, t))
        candidates = np.stack([mix(world, cnn, self.pair.cnn_weight)
                               for cnn, world in (nominal, swap_x, swap_y, both)])
        forecasts = {
            "legacy_axis": route_four(candidates, history),
            "legacy_whole": mix(candidates[0], candidates[3], persistent_gate(joint)[:, None]),
            "legacy_current": mix(candidates[0], candidates[3], sigmoid(joint)[:, None]),
        }
        for name in ("fixed", "binary", "continuous"):
            forecasts["neural_" + name] = route_four(candidates, _flip_x(weights[name]))
        for values in forecasts.values():
            values[both_missing] = center
        return forecasts, _flip_x(history)
