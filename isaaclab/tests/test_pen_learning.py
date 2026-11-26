"""Lift criteria and learning-data contracts, using temporary artificial test fixtures."""

import json
from argparse import Namespace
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
from task import LiftTracker, lowest_point, restore_task_options, gripper_settings, gripper_signature
from vision import Demonstrations, PolicyRunner, VisionPolicy, select_episodes, augment_proprioception


class LiftTests(unittest.TestCase):
    def test_old_recordings_keep_original_contact_physics(self):
        args = Namespace()
        restore_task_options(args, {"task_options": {"task": "pen_lift"}})
        self.assertEqual(args.contact_profile, "legacy")
        restore_task_options(args, {"task_options": {"task": "pen_lift", "contact_profile": "robust"}})
        self.assertEqual(args.contact_profile, "robust")
        self.assertEqual(gripper_settings(args)['stiffness'], 10.0)
        self.assertFalse(gripper_settings(args)['mimic'])

    def test_gripper_physics_restores_exact_recorded_overrides(self):
        metadata = {'task_options': {'task': 'pen_lift', 'gripper_profile': 'soft',
                                    'gripper_stiffness': 3.0, 'gripper_damping': 0.12}}
        args = Namespace()
        restore_task_options(args, metadata)
        values = gripper_settings(args)
        self.assertEqual(values['stiffness'], 3.0)
        self.assertEqual(values['damping'], 0.12)
        self.assertTrue(values['mimic'])
        self.assertNotEqual(gripper_signature(metadata), gripper_signature({}))
        restore_task_options(args, {})
        self.assertEqual(gripper_settings(args)['stiffness'], 10.0)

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

    def test_cached_images_preserve_training_inputs(self):
        episodes, metadata = select_episodes([self.path], allow_test_data=True)
        original = Demonstrations(episodes, metadata, history=3, image_size=16)
        cached = Demonstrations(episodes, metadata, history=3, image_size=16, cache_images=True)
        for index in range(len(original)):
            for expected, actual in zip(original[index], cached[index]):
                torch.testing.assert_close(expected, actual)

    def test_noisy_observations_keep_absolute_action_targets(self):
        episodes, metadata = select_episodes([self.path], allow_test_data=True)
        data = Demonstrations(episodes, metadata, image_size=16)
        _, features, labels = data[2]
        features, labels = features[None], labels[None]
        noisy_features, noisy_labels = augment_proprioception(
            features, labels, data.normalization, data.joint_ids, 0.01, 0.03)
        norm = data.normalization
        def absolute_target(x, y):
            positions = x * x.new_tensor(norm['proprio_std']) + x.new_tensor(norm['proprio_mean'])
            delta = y * y.new_tensor(norm['delta_std']) + y.new_tensor(norm['delta_mean'])
            return positions[:, data.joint_ids] + delta
        torch.testing.assert_close(absolute_target(noisy_features, noisy_labels),
                                   absolute_target(features, labels))
        self.assertFalse(torch.equal(features, noisy_features))

    def test_future_targets_stop_at_episode_end_without_future_images(self):
        episodes, metadata = select_episodes([self.path], allow_test_data=True)
        data = Demonstrations(episodes, metadata, history=3, image_size=16, target_offset=2)
        np.testing.assert_allclose(data.deltas[0], [0.2]*6)
        np.testing.assert_allclose(data.deltas[-1], [0.3]*6)
        self.assertEqual(float(data[0][0].max()), 0.0)
        # A shortened successful segment must not read targets after its boundary.
        short = Demonstrations([(str(self.path), "demo_0", 2)], metadata, target_offset=6)
        np.testing.assert_allclose(short.deltas[0], [0.1]*6)

    def test_scripted_expert_still_requires_permission_and_verified_success(self):
        with h5py.File(self.path, "r+") as file:
            info = json.loads(file.attrs["metadata"])
            info.update(input_source="scripted", scripted_expert={"kind": "kinematic_waypoints_v1"})
            file.attrs["metadata"] = json.dumps(info)
        with self.assertRaises(ValueError):
            select_episodes([self.path])
        with self.assertRaisesRegex(ValueError, "No verified successful"):
            select_episodes([self.path], allow_scripted_data=True)
        with h5py.File(self.path, "r+") as file:
            group = file["data/demo_0"]
            group.attrs["success"] = "true"
            group["task/lift_success"][:] = [False, False, True, True]
        episodes, _ = select_episodes([self.path], allow_scripted_data=True)
        self.assertEqual(episodes, [(str(self.path), "demo_0", 3)])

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

    def test_holding_an_already_lifted_pen_is_not_a_pickup_demo(self):
        with h5py.File(self.path, "r+") as file:
            info = json.loads(file.attrs["metadata"])
            info["input_source"] = "udp"
            file.attrs["metadata"] = json.dumps(info)
            group = file["data/demo_0"]
            group.attrs["success"] = "true"
            group["task/lift_success"][:] = True
            group["task"].create_dataset("clearance", data=[0.1] * 4)
        with self.assertWarnsRegex(UserWarning, "already lifted"):
            with self.assertRaisesRegex(ValueError, "No verified successful"):
                select_episodes([self.path])


if __name__ == "__main__":
    unittest.main()
