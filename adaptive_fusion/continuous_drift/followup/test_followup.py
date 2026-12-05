"""Independent developer-seed checks; running this suite never generates an evaluation seed."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from adaptive_fusion.continuous_drift.simulator import simulate
from estimators import diffusion_kernel, estimate
from filters import infer as pilot_infer
from generator import SCENARIOS, TRAIN_SCENARIOS, generate
from learned import Heads

QA_SEEDS = (917321, 917322, 917323, 917324)
EXPECTED_METHODS = {
    "binary_slow", "binary_fast", "grid_slow", "grid_fast", "independent", "complement7", "fixed"
}


class FollowupChecks(unittest.TestCase):
    def test_generator_pairs_targets_outages_and_law(self):
        length, prefix = 192, 37
        samples = {name: generate(QA_SEEDS[0], length, name) for name in SCENARIOS}
        reference, _, endpoint = samples["complementary"]
        mask = reference == -1
        self.assertTrue(mask.any() and (~mask).any())
        for name, (observed, q, target) in samples.items():
            with self.subTest(scenario=name):
                np.testing.assert_array_equal(target, endpoint)
                np.testing.assert_array_equal(observed == -1, mask)
                np.testing.assert_array_equal(mask.any(axis=(2, 3)), mask.all(axis=(2, 3)))
                self.assertEqual(q.shape, (length, 2, 2))
                self.assertTrue(np.all((q >= 0) & (q <= 1)))
                for value, expected in zip(generate(QA_SEEDS[0], prefix, name), samples[name]):
                    np.testing.assert_array_equal(value, expected[:prefix])
        for name, pilot_name in (("complementary", "drift_dropout"), ("abrupt", "abrupt")):
            original, camera_q, target = simulate(QA_SEEDS[0], length, pilot_name)
            observed, q, _ = samples[name]
            np.testing.assert_array_equal(original[~mask], observed[~mask])
            np.testing.assert_array_equal(q[:, 0], camera_q)
            np.testing.assert_array_equal(q[:, 1], 1 - camera_q)
            np.testing.assert_array_equal(target, endpoint)
        independent, strengths, _ = samples["independent"]
        shifted, shifted_strengths, _ = samples["shifted"]
        np.testing.assert_array_equal(shifted_strengths, strengths)
        self.assertGreater(np.max(np.abs(strengths.sum(axis=1) - 1)), 0.1)
        self.assertTrue(np.any(independent != shifted))
        self.assertEqual(set(TRAIN_SCENARIOS), {"complementary", "independent"})

    def test_kernel_stationarity_and_matched_expected_squared_jump(self):
        # E[(q' - q)^2] under uniform stationary mass; computed from the
        # complete transition matrix independently of its solver.
        for resolution in (2, 7, 11):
            q = np.linspace(0, 1, resolution)
            difference_sq = (q[None, :] - q[:, None]) ** 2
            for target in (0.01, 0.0625):
                with self.subTest(resolution=resolution, target=target):
                    matrix = diffusion_kernel(resolution, target)
                    self.assertEqual(matrix.shape, (resolution, resolution))
                    self.assertTrue(np.all(matrix >= -1.e-14))
                    np.testing.assert_allclose(matrix.sum(axis=1), 1, rtol=0, atol=1.e-12)
                    np.testing.assert_allclose(matrix.sum(axis=0), 1, rtol=0, atol=1.e-12)
                    self.assertAlmostEqual(float(np.sum(matrix * difference_sq) / resolution),
                                           target, places=10)
                    if resolution == 2:
                        self.assertAlmostEqual(matrix[1, 0], target, places=10)

    def test_estimators_are_causal_and_equivariant_under_sensor_exchange(self):
        observed, true_q, target = generate(QA_SEEDS[1], 39, "independent")
        observed[[0, 17, 18]] = -1
        observed[2:4, 0] = -1
        observed.setflags(write=False)
        base = estimate(observed)
        self.assertEqual(set(base), EXPECTED_METHODS)
        pilot_q, pilot_y = pilot_infer(observed)
        np.testing.assert_allclose(base["binary_fast"][0][:, 0], pilot_q["binary"], atol=1.e-12)
        np.testing.assert_allclose(base["binary_fast"][1], pilot_y["binary"], atol=1.e-12)
        true_q[:] = np.nan
        target[:] = -999
        cut = 19
        altered = observed.copy()
        altered[cut:] = -1
        future_changed = estimate(altered)
        prefix_only = estimate(observed[:cut])
        swapped = estimate(observed[:, ::-1])
        no_inputs = (observed == -1).all(axis=(1, 2, 3))
        for name, (q, y) in base.items():
            with self.subTest(method=name):
                self.assertEqual(q.shape, (len(observed), 2, 2))
                self.assertEqual(y.shape, (len(observed), 2))
                self.assertTrue(np.isfinite(q).all() and np.isfinite(y).all())
                self.assertTrue(np.all((q > -1.e-12) & (q < 1 + 1.e-12)))
                for other in (future_changed, prefix_only):
                    np.testing.assert_allclose(other[name][0][:cut], q[:cut], rtol=0, atol=1.e-10)
                    np.testing.assert_allclose(other[name][1][:cut], y[:cut], rtol=0, atol=1.e-10)
                np.testing.assert_allclose(swapped[name][0], q[:, ::-1], rtol=0, atol=1.e-10)
                np.testing.assert_allclose(swapped[name][1], y, rtol=0, atol=1.e-10)
                np.testing.assert_allclose(y[no_inputs], 4, rtol=0, atol=1.e-10)

    def test_neural_heads_use_masks_and_isolate_reliability_input(self):
        train, _, y_train = generate(QA_SEEDS[2], 48, "independent")
        train_q, _ = estimate(train)["independent"]
        heads = Heads(4897)
        heads.fit(train, train_q[:, 0], train_q[:, 1], y_train)
        altered_fit = Heads(4897).fit(train, 1 - train_q[:, 0], 1 - train_q[:, 1], y_train)

        observed, _, _ = generate(QA_SEEDS[3], 25, "shifted")
        observed[[0, 12]] = -1
        observed[3:5, 0] = -1
        observed[7:9, 1] = -1
        observed.setflags(write=False)
        q, _ = estimate(observed)["independent"]
        full = heads.predict(observed, q[:, 0], q[:, 1])
        q_changed = heads.predict(observed, 1 - q[:, 0], 1 - q[:, 1])
        refit = altered_fit.predict(observed, q[:, 0], q[:, 1])
        np.testing.assert_array_equal(full["mask_only"], q_changed["mask_only"])
        np.testing.assert_array_equal(full["mask_only"], refit["mask_only"])
        self.assertEqual(set(full), {"mask_only", "mask_q"})
        cut = 11
        prefix = heads.predict(observed[:cut], q[:cut, 0], q[:cut, 1])
        for name, predictions in full.items():
            with self.subTest(head=name):
                self.assertEqual(predictions.shape, (len(observed), 2))
                self.assertTrue(np.isfinite(predictions).all())
                np.testing.assert_allclose(q_changed[name][[0, 12]], 4, atol=1.e-9, rtol=0)
                np.testing.assert_allclose(predictions[[0, 12]], 4, atol=1.e-9, rtol=0)
                np.testing.assert_allclose(prefix[name], predictions[:cut], atol=1.e-9, rtol=0)

    def test_seed_schedule_and_disjoint_provenance(self):
        # Importing the runner only inspects constants; never run its evaluation.
        from runner import EVAL_SEEDS, INIT_SEEDS, TRAIN_SEEDS

        expected_train = tuple(tuple(1_300_000 + 1_000 * r + i for i in range(64))
                               for r in range(3))
        self.assertEqual(tuple(tuple(run) for run in TRAIN_SEEDS), expected_train)
        self.assertEqual(tuple(INIT_SEEDS), (30011, 30029, 30047))
        self.assertEqual(tuple(EVAL_SEEDS), tuple(range(1_405_001, 1_405_033)))
        old = {*range(880001, 880025), *range(1204001, 1204025), 71011, 71023, 71039, 71059}
        groups = [old, set(QA_SEEDS), set(INIT_SEEDS), set(EVAL_SEEDS), *map(set, TRAIN_SEEDS)]
        for i, group in enumerate(groups):
            for other in groups[:i]:
                self.assertTrue(group.isdisjoint(other))

    def test_end_to_end_causality_delay_and_checkpoint_replay(self):
        from runner import INIT_SEEDS, NeuralRouter, STUDY, forecast, load_heads, save_heads

        train, _, y_train = generate(QA_SEEDS[2], 48, "independent")
        q_train, _ = estimate(train)["independent"]
        models = [Heads(init).fit(train, q_train[:, 0], q_train[:, 1], y_train)
                  for init in INIT_SEEDS]
        legacy = NeuralRouter(STUDY)
        observed, true_q, target = generate(QA_SEEDS[3], 36, "shifted")
        observed[0] = -1
        observed.setflags(write=False)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "qa_readouts.csv"
            save_heads(models, path)
            restored = load_heads(path)
        # A deployable forecast has no legitimate need to generate labels.
        with patch("runner.generate", side_effect=AssertionError("generated hidden labels")):
            full = forecast(observed, models, legacy)
            true_q[:] = np.nan
            target[:] = -999
            cut = 23
            changed = observed.copy()
            changed[cut:] = -1
            altered = forecast(changed, restored, legacy)
            truncated = forecast(observed[:cut], restored, legacy)
            replay = forecast(observed, restored, legacy)
        for comparison, length in ((altered, cut), (truncated, cut), (replay, len(observed))):
            for expected, actual in zip((full[0], *full[1], full[2]),
                                        (comparison[0], *comparison[1], comparison[2]), strict=True):
                self.assertEqual(expected.keys(), actual.keys())
                for method, values in expected.items():
                    with self.subTest(method=method, length=length):
                        np.testing.assert_allclose(values[:length], actual[method][:length],
                                                   rtol=0, atol=2.e-6)
        current_q = full[2]["independent"]
        delayed = np.stack([np.full((2, 2), 0.5) if i < 16 else current_q[i - 16]
                            for i in range(len(observed))])
        neutral_q = np.full_like(current_q[:, 0], 0.5)
        for heads, produced in zip(models, full[1], strict=True):
            lag = heads.predict(observed, delayed[:, 0], delayed[:, 1])["mask_q"]
            neutral = heads.predict(observed, neutral_q, neutral_q)["mask_q"]
            np.testing.assert_array_equal(produced["q_lag16"], lag)
            np.testing.assert_array_equal(produced["q_neutral"], neutral)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        unittest.main()
