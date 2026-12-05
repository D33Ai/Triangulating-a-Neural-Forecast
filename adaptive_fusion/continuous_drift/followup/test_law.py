"""Checks for the noise-law diagnosis using synthetic QA seeds only."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
for directory in (HERE.parents[2], HERE.parent, HERE):
    sys.path.insert(0, str(directory))
from estimators import estimate
from generator import generate
from law_check import generate_check, predict


QA_SEED = 917337
RELIABLE = (0.05, 0.90, 0.05)
NOMINAL = (0.0, 0.15, 0.20, 0.30, 0.20, 0.15, 0.0)
WIDE = (0.07, 0.13, 0.16, 0.28, 0.16, 0.13, 0.07)
MIDPOINT = tuple((a + b) / 2 for a, b in zip(NOMINAL, WIDE))


def clipped_probability(value, clean, law):
    radius = len(law) // 2
    return sum(p for i, p in enumerate(law) if min(8, max(0, clean + i - radius)) == value)


def scalar_first_axis(readings, weak_law):
    """Enumerate 18 motion states and all 49 equiprobable initial q pairs."""
    evidence = endpoint_sum = 0.0
    for start in range(9):
        for velocity in (-1, 1):
            clean = [start]
            direction = velocity
            for _ in range(5):
                if not 0 <= clean[-1] + direction <= 8:
                    direction = -direction
                clean.append(clean[-1] + direction)
            likelihoods = []
            for track in readings:
                by_quality = []
                for quality_index in range(7):
                    q = quality_index / 6
                    probability = 1.0
                    for frame, symbol in enumerate(track):
                        if symbol == -1:
                            continue
                        good = clipped_probability(symbol, clean[frame], RELIABLE)
                        weak = clipped_probability(symbol, clean[frame], weak_law)
                        # Each candidate adds a uniform 1e-6 contamination
                        # to each delivered coordinate's emission probability.
                        probability *= (1 - 1.e-6) * (q * good + (1 - q) * weak) + 1.e-6 / 9
                    by_quality.append(probability)
                likelihoods.append(by_quality)
            for camera_probability in likelihoods[0]:
                for telemetry_probability in likelihoods[1]:
                    likelihood = camera_probability * telemetry_probability / (18 * 49)
                    evidence += likelihood
                    endpoint_sum += likelihood * clean[-1]
    return evidence, endpoint_sum / evidence


class NoiseLawChecks(unittest.TestCase):
    def test_generated_law_controls_and_shared_random_draws(self):
        n = 103
        batches = {law: generate_check(QA_SEED, n, law) for law in ("nominal", "wide", "midpoint")}
        for law, previous in (("nominal", "independent"), ("wide", "shifted")):
            for left, right in zip(batches[law], generate(QA_SEED, n, previous), strict=True):
                np.testing.assert_array_equal(left, right)
        reference, q, target = batches["nominal"]
        self.assertTrue((reference == -1).any())
        for law, (observed, actual_q, actual_target) in batches.items():
            with self.subTest(law=law):
                np.testing.assert_array_equal(actual_q, q)
                np.testing.assert_array_equal(actual_target, target)
                np.testing.assert_array_equal(observed == -1, reference == -1)
                for part, whole in zip(generate_check(QA_SEED, 31, law), batches[law], strict=True):
                    np.testing.assert_array_equal(part, whole[:31])
        self.assertTrue(np.any(batches["midpoint"][0] != batches["nominal"][0]))
        self.assertTrue(np.any(batches["midpoint"][0] != batches["wide"][0]))

    def test_forward_only_calls_and_legacy_nominal_equivalence(self):
        observed, hidden, target = generate_check(QA_SEED + 1, 36, "midpoint")
        observed.setflags(write=False)
        cut = 19
        future = observed.copy()
        future[cut:] = -1
        with (patch("law_check.generate_check", side_effect=AssertionError("accessed generator")),
              patch("law_check.generate", side_effect=AssertionError("accessed generator")),
              patch("law_check._generate", side_effect=AssertionError("accessed generator"))):
            baseline, probabilities = predict(observed)
            hidden[:] = np.nan
            target[:] = -999
            for array, count in ((observed[:cut], cut), (future, cut), (observed, len(observed))):
                forecasts, posterior = predict(array)
                self.assertEqual(set(forecasts), {"nominal", "midpoint", "wide", "adaptive"})
                np.testing.assert_allclose(posterior[:count], probabilities[:count], rtol=0, atol=1.e-12)
                for name in forecasts:
                    np.testing.assert_allclose(forecasts[name][:count], baseline[name][:count],
                                               rtol=0, atol=1.e-12)
        _, original_fixed_law = estimate(observed)["independent"]
        np.testing.assert_allclose(baseline["nominal"], original_fixed_law, rtol=0, atol=1.e-11)
        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))

    def test_outages_preserve_the_law_posterior(self):
        observed, _, _ = generate_check(QA_SEED + 2, 64, "nominal")
        observed[0:3] = -1
        observed[20:25] = -1
        observed[46:49] = -1
        forecasts, posterior = predict(observed)
        empty = (observed == -1).all(axis=(1, 2, 3))
        previous = np.concatenate(([0.5], posterior[:-1]))
        np.testing.assert_allclose(posterior[empty], previous[empty], rtol=0, atol=1.e-12)
        for name, values in forecasts.items():
            with self.subTest(method=name):
                np.testing.assert_allclose(values[empty], 4.0, rtol=0, atol=1.e-11)
        self.assertTrue(np.any(np.abs(posterior[~empty] - previous[~empty]) > 1.e-6))

    def test_scalar_bayes_update_uses_current_data_once(self):
        sample = np.array([[[0, 8], [0, 7], [2, 8]], [[3, 7], [4, 7], [5, 5]]])
        for readings in (sample, np.where(np.arange(2)[:, None, None] == 0, -1, sample)):
            endpoints, probabilities = predict(readings[None])
            evidence = {}
            for name, law in (("nominal", NOMINAL), ("midpoint", MIDPOINT), ("wide", WIDE)):
                results = [scalar_first_axis(readings[:, :, axis], law) for axis in range(2)]
                evidence[name] = results[0][0] * results[1][0]
                expected = np.array([row[1] for row in results])
                np.testing.assert_allclose(endpoints[name][0], expected, rtol=0, atol=1.e-10)
            p_wide = evidence["wide"] / (evidence["nominal"] + evidence["wide"])
            self.assertAlmostEqual(probabilities[0], p_wide, places=11)
            self.assertGreater(abs(p_wide - 0.5), 1.e-4)
            blended = (1 - p_wide) * endpoints["nominal"][0] + p_wide * endpoints["wide"][0]
            np.testing.assert_allclose(endpoints["adaptive"][0], blended, rtol=0, atol=1.e-10)
            flipped = np.where(readings == -1, -1, 8 - readings)
            reflected, p_reflected = predict(flipped[None])
            np.testing.assert_allclose(p_reflected, probabilities, atol=1.e-11)
            for name in endpoints:
                np.testing.assert_allclose(reflected[name], 8 - endpoints[name], rtol=0, atol=1.e-10)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        unittest.main()
