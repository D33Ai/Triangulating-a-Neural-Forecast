"""Regression checks for the public drift pilot. Seeds here are reserved for QA."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_pilot import forecast  # Also sets up local upstream imports.
from axis_routing import score_observations
import filters
from neural import NeuralRouter
from simulator import SCENARIOS, simulate
from verify_source import use_source


QA_SEED = 917304
ROOT = HERE.parents[1]


def scalar_oracle(readings, q):
    """Compute one axis independently, including the extra prior mass at walls."""
    weak = {-2: 0.15, -1: 0.20, 0: 0.30, 1: 0.20, 2: 0.15}
    good = {-1: 0.05, 0: 0.90, 1: 0.05}
    denominator = numerator = 0.0
    for start in range(9):
        for velocity in (-1, 1):
            path = [start]
            direction = velocity
            for _ in range(5):
                if not 0 <= path[-1] + direction <= 8:
                    direction = -direction
                path.append(path[-1] + direction)
            likelihood = 1.0
            for sensor, reliable in enumerate((q, 1 - q)):
                for frame, value in enumerate(readings[sensor]):
                    if value == -1:
                        continue
                    probability = sum(
                        (reliable * good.get(offset, 0.0) + (1 - reliable) * prob)
                        for offset, prob in weak.items()
                        if min(8, max(0, path[frame] + offset)) == value
                    )
                    likelihood *= probability
            denominator += likelihood
            numerator += likelihood * path[-1]
    return numerator / denominator


class PilotChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        use_source(ROOT)
        cls.router = NeuralRouter(ROOT)

    def assert_same_outputs(self, expected, actual, length=None):
        self.assertEqual(expected.keys(), actual.keys())
        for name in expected:
            with self.subTest(method=name):
                np.testing.assert_allclose(expected[name][:length], actual[name][:length],
                                           atol=2e-6, rtol=0)

    def test_common_random_numbers_masks_and_reproducible_prefix(self):
        n, split = 192, 47
        batches = {scenario: simulate(QA_SEED, n, scenario) for scenario in SCENARIOS}
        for scenario, (observed, q, target) in batches.items():
            with self.subTest(scenario=scenario):
                np.testing.assert_array_equal(target, batches["nominal"][2])
                for full, short in zip((observed, q, target), simulate(QA_SEED, split, scenario)):
                    np.testing.assert_array_equal(full[:split], short)
        for original, masked in (("nominal", "dropout"), ("drift", "drift_dropout")):
            before, q, _ = batches[original]
            after, masked_q, _ = batches[masked]
            down = after == -1
            down_sensor = down.all(axis=(2, 3))
            np.testing.assert_array_equal(down_sensor, down.any(axis=(2, 3)))
            np.testing.assert_array_equal(q, masked_q)
            np.testing.assert_array_equal(before[~down], after[~down])
            self.assertTrue(np.any(down_sensor) and np.any(~down_sensor))
        np.testing.assert_array_equal(batches["dropout"][0] == -1, batches["drift_dropout"][0] == -1)
        self.assertTrue(np.all((batches["drift"][1] >= 0.05) & (batches["drift"][1] <= 0.95)))

    def test_legacy_scores_match_released_routers(self):
        for scenario in ("nominal", "abrupt"):
            observed, _, target = simulate(QA_SEED + 1, 75, scenario)
            predictions, _ = forecast(self.router, observed)
            # The upstream scorer also runs a feedback baseline. Only its three
            # target-free routes are the reference here; targets are for scoring.
            reference = score_observations(self.router.pair, self.router.gate,
                                           observed[:, 0], observed[:, 1], target)
            keys = (("legacy_axis", "axis_history"), ("legacy_whole", "route_history"),
                    ("legacy_current", "route_current"))
            for new, old in keys:
                with self.subTest(scenario=scenario, method=new):
                    mse = np.mean((predictions[new] - target) ** 2)
                    self.assertAlmostEqual(mse, reference[old], places=8)

    def test_predictions_isolate_hidden_fields_and_future(self):
        observed, q, target = simulate(QA_SEED + 2, 53, "drift_dropout")
        observed.setflags(write=False)
        # Catch an accidental call to either privileged helper from the
        # experiment's shared deployable prediction entry point.
        with patch("run_pilot.simulate", side_effect=AssertionError("accessed simulator")), \
             patch("run_pilot.oracle", side_effect=AssertionError("accessed oracle")):
            expected = forecast(self.router, observed)
        q[:] = np.nan
        target[:] = -9999
        repeated = forecast(self.router, observed)
        prefix = 21
        changed = observed.copy()
        changed[prefix:] = -1
        mutated = forecast(self.router, changed)
        truncated = forecast(self.router, observed[:prefix])
        for base, repeat, altered, short in zip(expected, repeated, mutated, truncated):
            self.assert_same_outputs(base, repeat)
            self.assert_same_outputs(base, altered, prefix)
            self.assert_same_outputs(base, short, prefix)
        for estimate in expected[1].values():
            self.assertTrue(np.all((estimate >= -1e-12) & (estimate <= 1 + 1e-12)))

    def test_outages_have_shared_fallbacks(self):
        observed, q, _ = simulate(QA_SEED + 3, 12, "drift")
        observed[0:3] = -1
        observed[4:6, 0] = -1
        observed[6:8, 1] = -1
        observed[9] = -1
        original = observed.copy()
        predictions, _ = forecast(self.router, observed)
        np.testing.assert_array_equal(observed, original)
        both_down = (observed == -1).all(axis=(1, 2, 3))
        for name, values in predictions.items():
            with self.subTest(method=name):
                self.assertTrue(np.isfinite(values).all())
                np.testing.assert_allclose(values[both_down], 4, atol=1e-10, rtol=0)
        np.testing.assert_allclose(filters.oracle(observed, q)[both_down], 4, rtol=0, atol=1e-10)
        # Every frozen route receives the same surviving coordinates for both
        # ports; a change of routing weights cannot alter a one-feed prediction.
        for name, values in predictions.items():
            if name.startswith(("neural_", "legacy_")):
                np.testing.assert_allclose(values[4:8], predictions["legacy_axis"][4:8], atol=1e-10)

    def test_oracle_against_independent_scalar_calculation(self):
        for scenario in ("nominal", "drift"):
            observed, q, _ = simulate(QA_SEED + 4, 12, scenario)
            observed[0] = -1
            observed[1:3, 0] = -1
            observed[3:5, 1] = -1
            result = filters.oracle(observed, q)
            for i, sample in enumerate(observed):
                for axis in range(2):
                    with self.subTest(scenario=scenario, sample=i, axis=axis):
                        estimate = scalar_oracle(sample[:, :, axis], q[i, axis])
                        self.assertAlmostEqual(result[i, axis], estimate, places=11)

    def test_matched_filters_exchange_symmetry(self):
        observed, _, _ = simulate(QA_SEED + 5, 61, "drift_dropout")
        weights, forecasts = filters.infer(observed)
        swapped_weights, swapped_forecasts = filters.infer(observed[:, ::-1])
        for name in weights:
            with self.subTest(method=name):
                np.testing.assert_allclose(swapped_weights[name], 1 - weights[name], atol=1e-12)
                np.testing.assert_allclose(swapped_forecasts[name], forecasts[name], atol=1e-12)
                self.assertTrue(np.all((forecasts[name] >= 0) & (forecasts[name] <= 8)))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        unittest.main()
