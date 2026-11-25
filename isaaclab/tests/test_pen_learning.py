"""Lift criteria and learning-data contracts, using temporary artificial test fixtures."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import h5py
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from commands import JOINT_NAMES
from dataset import DemoWriter
from task import LiftTracker, lowest_point
from vision import Demonstrations, PolicyRunner, VisionPolicy, select_episodes


class LiftTests(unittest.TestCase):
    def test_success_requires_sustained_bilateral_grasp(self):
        tracker = LiftTracker(0.03, 0.5)
        for _ in range(20):
            self.assertFalse(tracker.update(0.1, [0.1, 0], 0, 0.1))
        for _ in range(3):
            self.assertFalse(tracker.update(0.05, [0.1, 0.1], 0, 0.1))
        self.assertFalse(tracker.update(0.01, [0.1, 0.1], 0, 0.1))
        for _ in range(4):
            self.assertFalse(tracker.update(0.05, [0.1, 0.1], 0, 0.1))
        self.assertTrue(tracker.update(0.05, [0.1, 0.1], 0, 0.1))

    def test_thrown_pen_is_not_a_supported_lift(self):
        tracker = LiftTracker()
        for _ in range(30):
            self.assertFalse(tracker.update(0.1, [0.1, 0.1], 1.0, 0.1))

    def test_height_uses_lowest_rotated_corner_not_center(self):
        bounds = [[-0.07, -0.004, -0.005], [0.07, 0.004, 0.005]]
        self.assertAlmostEqual(lowest_point([0, 0, 0.1, 0, 0, 0, 1], bounds), 0.095)
        # A vertical pen's center is high, but its end is still close to the table.
        q = np.sqrt(0.5)
        self.assertAlmostEqual(lowest_point([0, 0, 0.08, 0, q, 0, q], bounds), 0.01)


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "unit_fixture.hdf5"
        self.metadata = {
            "task_options": {"task": "pen_lift"}, "rgb": True, "input_source": "sine",
            "joint_names": [*JOINT_NAMES, "gripper_joint_2"], "action_joint_names": list(JOINT_NAMES),
        }
        writer = DemoWriter(self.path, self.metadata)
        writer.start({})
        for tick in range(4):
            writer.append({
                "actions": np.full(6, tick * 0.1, np.float32),
                "obs": {"joint_pos": np.zeros(7, np.float32), "joint_vel": np.zeros(7, np.float32),
                        "wrist_rgb": np.full((16, 24, 3), tick * 40, np.uint8)},
                "task": {"lift_success": np.asarray(False)},
            })
        writer.finish()
        writer.close()

    def tearDown(self):
        self.temp.cleanup()

    def test_synthetic_and_unlabelled_data_are_not_training_demos(self):
        with self.assertRaises(ValueError):
            select_episodes([self.path])
        episodes, _ = select_episodes([self.path], allow_test_data=True)
        self.assertEqual(len(episodes), 1)

    def test_image_history_does_not_read_future_frames(self):
        episodes, metadata = select_episodes([self.path], allow_test_data=True)
        data = Demonstrations(episodes, metadata, history=3, image_size=16)
        first, features, label = data[0]
        self.assertEqual(tuple(first.shape), (9, 16, 16))
        self.assertEqual(float(first.max()), 0)
        second, _, _ = data[1]
        self.assertEqual(float(second[:6].max()), 0)
        self.assertGreater(float(second[6:].min()), 0)
        self.assertEqual(tuple(features.shape), (14,))
        self.assertEqual(tuple(label.shape), (6,))

    def test_only_verified_success_is_selected_and_cut_at_first_lift(self):
        # Artificial fixture: validate selection rules, not grasp performance.
        with h5py.File(self.path, "r+") as file:
            info = json.loads(file.attrs["metadata"])
            info["input_source"] = "udp"
            file.attrs["metadata"] = json.dumps(info)
            episode = file["data/demo_0"]
            episode.attrs["success"] = "true"
            episode["task/lift_success"][:] = [False, False, True, True]
            file.copy(episode, file["data"], name="demo_1")
            file["data/demo_1"].attrs["success"] = "false"
        episodes, _ = select_episodes([self.path])
        self.assertEqual(episodes, [(str(self.path), "demo_0", 3)])

    def test_saved_model_runs_without_privileged_object_pose(self):
        torch.set_num_threads(2)
        model = VisionPolicy(history=2)
        checkpoint = {"model": model.state_dict(), "history": 2, "image_size": 16,
                      "normalization": {"proprio_mean": [0]*14, "proprio_std": [1]*14,
                                        "delta_mean": [0]*6, "delta_std": [1]*6}}
        runner = PolicyRunner(checkpoint, "cpu")
        delta = runner.predict(np.zeros((16, 24, 3), np.uint8), np.zeros(7), np.zeros(7))
        self.assertEqual(delta.shape, (6,))
        self.assertTrue(np.isfinite(delta).all())
        runner.reset()
        self.assertEqual(len(runner.history), 0)


if __name__ == "__main__":
    unittest.main()
