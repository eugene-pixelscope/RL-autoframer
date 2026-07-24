import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch


MODULE_PATH = Path(__file__).parents[1] / "rl" / "training" / "framing_environment.py"
SPEC = importlib.util.spec_from_file_location("framing_training", MODULE_PATH)
training = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(training)


def replay(count=30):
    zeros = lambda *shape: np.zeros(shape, np.float32)
    return {
        "ball_xy": zeros(count, 2), "belief_xy": zeros(count, 2),
        "belief_cov": np.tile(np.array([.25, .25, 0, .25], np.float32), (count, 1)),
        "ball_v": zeros(count, 2), "ball_age": zeros(count),
        "ball_observed": np.ones(count, np.float32),
        "ball_source_confidence": np.ones(count, np.float32),
        "ball_belief_confidence": np.ones(count, np.float32),
        "person": zeros(count, 4), "people_xy": zeros(count, 12, 2),
        "people_mask": zeros(count, 12), "person_age": zeros(count),
        "bcam": zeros(count, 6),
        "camera_xyz": np.array([[0, -50, 20]], np.float32),
        "field_bounds": np.array([-52.5, 52.5, -34, 34], np.float32),
        "fps": 30,
    }


class FramingTrainingTest(unittest.TestCase):
    def test_person_sanitizer_filters_holds_and_limits_speed(self):
        times = [0, .1, .2, .6]
        snapshots = [
            {1: np.array([0, 0], np.float32), 9: np.array([100, 0], np.float32)},
            {},
            {1: np.array([20, 0], np.float32)},
            {},
        ]
        cleaned = training.sanitize_person_snapshots(
            times, snapshots, np.array([-52.5, 52.5, -34, 34], np.float32))
        self.assertNotIn(9, cleaned[0])
        self.assertIn(1, cleaned[1])
        np.testing.assert_allclose(cleaned[2][1], [0, 0])
        self.assertNotIn(1, cleaned[3])

    def test_complete_screen_outside_metric_penalizes_wider_view(self):
        env = training.VectorReplayEnv(replay(), 3, torch.device("cpu"))
        env.camera_xyz[:] = torch.tensor([[0., -50, 20]] * 3)
        env.target[:] = 0
        env.coverage[:] = torch.tensor([30., 50., 70.])
        outside = env.outside_fraction()
        self.assertTrue(bool(outside[0] < outside[1] < outside[2]))

    def test_new_observation_and_motion_planner_are_finite(self):
        env = training.VectorReplayEnv(
            replay(), 2, torch.device("cpu"), belief_observation=True)
        observation = env.observation()
        self.assertEqual(observation.shape[1], training.BELIEF_OBSERVATION_SIZE)
        next_observation, reward, _, info = env.step(torch.zeros(2, 3))
        self.assertTrue(bool(torch.isfinite(next_observation).all()))
        self.assertTrue(bool(torch.isfinite(reward).all()))
        self.assertIn("camera_miss", info)
        self.assertIn("detector_miss", info)
        self.assertIn("target_jerk", info)

    def test_structured_policy_and_privileged_critic_contracts(self):
        env = training.VectorReplayEnv(replay(), 2, torch.device("cpu"))
        ball, persons, mask, bcam, camera, dynamics = env.structured_observation()
        self.assertEqual(tuple(ball.shape), (2, 16))
        self.assertEqual(tuple(persons.shape), (2, 24, 10))
        self.assertEqual(tuple(mask.shape), (2, 24))
        self.assertEqual(tuple(bcam.shape), (2, 8))
        self.assertEqual(tuple(camera.shape), (2, 20))
        self.assertEqual(tuple(dynamics.shape), (2, 14))
        self.assertEqual(tuple(env.privileged_observation().shape), (2, 12))

    def test_interest_region_metrics_are_finite(self):
        env = training.VectorReplayEnv(replay(), 2, torch.device("cpu"))
        metrics = env.interest_region_metrics()
        for value in metrics:
            self.assertTrue(bool(torch.isfinite(value).all()))
            self.assertTrue(bool((value >= 0).all()))
            self.assertTrue(bool((value <= 1).all()))

    def test_fast_ball_raises_safe_coverage_and_starts_hold(self):
        data = replay()
        env = training.VectorReplayEnv(
            data, 1, torch.device("cpu"), belief_observation=True)
        env.camera_xyz[:] = torch.tensor([[0., -50., 20.]])
        env.target[:] = 0
        env.coverage[:] = 30
        env.index[:] = 12
        still, _ = env.safe_coverage_requirement()
        env.velocity[12] = torch.tensor([30., 0.])
        fast, risk = env.safe_coverage_requirement()
        self.assertGreater(float(fast[0]), float(still[0]))
        self.assertGreater(float(risk[0]), 0)
        floor, _ = env.update_safety_recovery()
        self.assertGreater(float(floor[0]), 30)
        self.assertGreater(float(env.safety_hold_remaining[0]), 0)


if __name__ == "__main__":
    unittest.main()
