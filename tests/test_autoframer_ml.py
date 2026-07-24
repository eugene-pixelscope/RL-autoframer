import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from ball_correction import BallInterpolator
from rl import (
    BallBelief,
    BcamBallObservation,
    CameraCalibration,
    CameraDynamicsProfile,
    CameraState,
    FramingPolicyRuntime,
    PersonObservation,
    PolicyInput,
    TemporalAutoframerPolicy,
)

ROOT = Path(__file__).parents[1]


class AutoframerMlTest(unittest.TestCase):
    @unittest.skipUnless(any((ROOT / "ball_correction" / "runtime").glob("_ball_interpolator*.so")),
                         "native binding is not built")
    def test_cpp_ball_interpolator_matches_direct_torchscript(self):
        model_path = ROOT / "models" / "physics_player_ball_v1.pt"
        interpolator = BallInterpolator(model_path)
        interpolator.ingest_person_message({"person": [{
            "entity_id": 7, "pose": {"root": [1000, 2000, 0]}}]}, 10.0)
        interpolator.ingest_ball_message({"object": [{
            "entity_id": 1, "role": "ball", "pose": {"root": [0, 0, 0]},
            "status": {"confidence": .8, "velocity_mps": [2, 0, 0]}}]}, 10.0)
        belief = interpolator.predict(10.2)
        self.assertIsNotNone(belief)

        sequence = torch.zeros(1, 12, 6)
        sequence[0, -1, 2] = 2
        sequence[0, -1, 5] = 1
        players = torch.zeros(1, 6, 7)
        players[0, 0] = torch.tensor([1, 2, 0, 0, np.sqrt(5), -2/np.sqrt(5), 1])
        with torch.inference_mode():
            output = torch.jit.load(str(model_path))(
                sequence, torch.tensor([[.2]]), players)[0]
        np.testing.assert_allclose(belief.position_m[:2], output[:2].numpy(), rtol=1e-5)

    @unittest.skipUnless(any((ROOT / "ball_correction" / "runtime").glob("_ball_interpolator*.so")),
                         "native binding is not built")
    def test_missing_upstream_ball_confidence_defaults_to_valid_observation(self):
        interpolator = BallInterpolator(ROOT / "models" / "physics_player_ball_v1.pt")
        self.assertTrue(interpolator.ingest_ball_message({"object": [{
            "entity_id": 1, "role": "ball", "pose": {"root": [0, 0, 0]}
        }]}, 10.0))
        belief = interpolator.predict(10.0)
        self.assertIsNotNone(belief)
        self.assertGreater(belief.confidence, 0.0)

    def test_temporal_policy_scripts_with_stable_tensor_contract(self):
        model = torch.jit.script(TemporalAutoframerPolicy().eval())
        action, hidden = model(
            torch.zeros(2, 16), torch.zeros(2, 24, 10), torch.zeros(2, 24),
            torch.zeros(2, 8), torch.zeros(2, 20), torch.zeros(2, 14),
            torch.zeros(2, 64))
        self.assertEqual(tuple(action.shape), (2, 3))
        self.assertEqual(tuple(hidden.shape), (2, 64))

    def test_runtime_serializes_px_autoframer_camera_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.pt"
            torch.jit.script(TemporalAutoframerPolicy().eval()).save(str(path))
            runtime = FramingPolicyRuntime(path)
            ball = BallBelief(
                evaluated_at_s=10, source_received_at_s=9.9,
                position_m=np.array([5, 2, 0]), velocity_mps=np.array([1, 0, 0]),
                covariance_m2=np.eye(2, dtype=np.float32), confidence=.8,
                observed=False, age_s=.1,
                modes={"ground": .8, "inertial": .2})
            person = PersonObservation(
                entity_id="7", received_at_s=9.98,
                position_m=np.array([6, 3, 0]), velocity_mps=np.zeros(3))
            state = CameraState(target_m=np.zeros(3), coverage_m=45)
            value = PolicyInput(
                evaluated_at_s=10, ball=ball, persons=(person,),
                bcam_ball=BcamBallObservation(
                    "Goalpost-R", 9.99, np.array([.5, .5]), np.array([.01, .02]), .7),
                calibration=CameraCalibration(
                    "Goalpost-R", np.array([0, -50, 20])),
                actual_camera=state, previous_command=state,
                baseline_target_m=np.array([5.25, 2, 0]), baseline_coverage_m=48)
            command = runtime.step(value)
            message = command.to_autoframer_camera_message(123.0)
            camera = message["camera"][0]
            self.assertEqual(camera["entity_id"], "Goalpost-R")
            self.assertEqual(len(camera["pose"]["root"]), 3)
            self.assertGreaterEqual(camera["hfov"], 16)
            self.assertLessEqual(camera["hfov"], 76)
            self.assertEqual(camera["zoom"], -1.0)

    def test_camera_dynamics_are_part_of_policy_input(self):
        profile = CameraDynamicsProfile(
            pan_latency_s=.25, pan_speed_positive_dps=30,
            video_delay_s=.2, control_rate_hz=50)
        calibration = CameraCalibration(
            "MRMC-Test", np.array([0, -60, 20]), dynamics=profile)
        self.assertEqual(tuple(profile.normalized().shape), (14,))
        self.assertAlmostEqual(float(profile.normalized()[0]), .5)
        self.assertEqual(calibration.dynamics.control_rate_hz, 50)


if __name__ == "__main__":
    unittest.main()
