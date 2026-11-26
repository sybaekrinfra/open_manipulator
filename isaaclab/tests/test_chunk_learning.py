"""Chunk labels and deployment must agree on time, episode boundaries and targets."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chunk_vision import ChunkDemonstrations, ChunkVisionPolicy, ChunkPolicyRunner
from commands import JOINT_NAMES
from dataset import DemoWriter
from vision import augment_proprioception, make_policy_runner


class ChunkLearningTests(unittest.TestCase):
    def test_future_actions_are_labels_but_future_images_and_next_episode_are_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.hdf5"
            metadata = {"joint_names": [*JOINT_NAMES, "gripper_joint_2"],
                        "action_joint_names": list(JOINT_NAMES)}
            writer = DemoWriter(path, metadata)
            try:
                for offset in (0, 9):
                    writer.start({})
                    for tick in range(4):
                        writer.append({"actions": np.full(6, offset + tick * .1),
                                       "obs": {"joint_pos": np.zeros(7), "joint_vel": np.zeros(7),
                                               "wrist_rgb": np.full((16, 24, 3), tick*40, np.uint8)}})
                    writer.finish(True)
            finally:
                writer.close()
            episodes = [(str(path), 'demo_0', 3), (str(path), 'demo_1', 4)]
            data = ChunkDemonstrations(episodes, metadata, history=2, image_size=16,
                                       chunk_size=5, cache_images=True)
            images, _, labels = data[1]
            targets = labels.numpy()*data.action_std + data.action_mean
            np.testing.assert_allclose(targets[:, 0], [.1, .2, .2, .2, .2], atol=1e-6)
            self.assertEqual(float(images[:3].max()), 0.)
            self.assertAlmostEqual(float(images[3:].max()), 40/255, places=6)
            timed = ChunkDemonstrations(episodes, metadata, history=2, image_size=16,
                                        chunk_size=5, time_conditioned=True)
            self.assertEqual(len(timed[1][1]), 15)
            self.assertAlmostEqual(float(timed[1][1][-1]), 1/30/10, places=7)
            initial = ChunkDemonstrations(episodes, metadata, history=2, image_size=16,
                                          chunk_size=5, episode_start_only=True)
            self.assertEqual(len(initial), 2)
            images, _, targets = initial[1]
            self.assertEqual(float(images.max()), 0.)
            np.testing.assert_allclose(targets.numpy()[:, 0]*initial.action_std[0]
                                       + initial.action_mean[0], [9, 9.1, 9.2, 9.3, 9.3], atol=1e-6)

    def test_absolute_chunk_labels_stay_fixed_when_sensed_joints_are_noisy(self):
        features, labels = torch.zeros(4, 15), torch.ones(4, 5, 6)
        features[:, -1] = .7
        noisy, targets = augment_proprioception(features, labels, {'proprio_std': [1.]*14},
                                                list(range(6)), .01, .03, absolute_targets=True)
        self.assertFalse(torch.equal(features, noisy))
        torch.testing.assert_close(targets, labels)
        torch.testing.assert_close(noisy[:, -1], features[:, -1])

    def test_runner_executes_prefix_replans_and_discards_old_plan_on_reset(self):
        torch.set_num_threads(2)
        checkpoint = {
            'schema': 'omx-vision-chunk-bc-v1', 'history': 2, 'image_size': 16,
            'chunk_size': 3, 'execute_steps': 2,
            'model': ChunkVisionPolicy(history=2, chunk_size=3).state_dict(),
            'normalization': {'proprio_mean': [0.]*14, 'proprio_std': [1.]*14,
                              'action_mean': [0.]*6, 'action_std': [1.]*6},
            'scene_metadata': {'joint_names': ['gripper_joint_2', *JOINT_NAMES],
                               'action_joint_names': list(JOINT_NAMES)},
        }
        runner = make_policy_runner(checkpoint, 'cpu')
        self.assertIsInstance(runner, ChunkPolicyRunner)

        class FixedPlan(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, images, features):
                self.calls += 1
                return torch.tensor([.1, .2, .3]).reshape(1, 3, 1).expand(1, 3, 6)

        runner.model = FixedPlan()
        rgb = np.zeros((16, 24, 3), np.uint8)
        for expected, position in [(.1, .5), (.2, -.3), (.1, .8)]:
            q = np.full(7, position)
            delta = runner.predict(rgb, q, np.zeros(7))
            np.testing.assert_allclose(delta + q[1:], expected, atol=1e-7)
        self.assertEqual(runner.model.calls, 2)
        runner.reset()
        self.assertEqual(len(runner.history), 0)
        q = np.full(7, -.9)
        np.testing.assert_allclose(runner.predict(rgb, q, np.zeros(7)) + q[1:], .1, atol=1e-7)
        self.assertEqual(runner.model.calls, 3)
        checkpoint.update(episode_start_only=True, execute_steps=3)
        initial_runner = make_policy_runner(checkpoint, 'cpu')
        initial_runner.model = FixedPlan()
        for index, expected in enumerate((.1, .2, .3, .3, .3)):
            q = np.full(7, index*.3)
            np.testing.assert_allclose(initial_runner.predict(rgb, q, np.zeros(7))+q[1:], expected, atol=1e-7)
        self.assertEqual(initial_runner.inference_count, 1)
        initial_runner.reset()
        np.testing.assert_allclose(initial_runner.predict(rgb, q, np.zeros(7))+q[1:], .1, atol=1e-7)

    def test_time_conditioning_matches_training_is_clipped_and_restarts_at_reset(self):
        checkpoint = {
            'schema': 'omx-vision-chunk-bc-v1', 'history': 1, 'image_size': 16,
            'chunk_size': 3, 'execute_steps': 2, 'time_conditioned': True, 'max_time_step': 3,
            'model': ChunkVisionPolicy(history=1, chunk_size=3, time_conditioned=True).state_dict(),
            'normalization': {'proprio_mean': [0.]*14, 'proprio_std': [1.]*14,
                              'action_mean': [0.]*6, 'action_std': [1.]*6},
            'scene_metadata': {'joint_names': [*JOINT_NAMES, 'gripper_joint_2'],
                               'action_joint_names': list(JOINT_NAMES), 'control_hz': 30},
        }
        runner = make_policy_runner(checkpoint, 'cpu')

        class ClockPlan(torch.nn.Module):
            def forward(self, images, features):
                return features[:, -1:].reshape(1, 1, 1).expand(1, 3, 6)

        runner.model = ClockPlan()
        rgb, q, velocity = np.zeros((16, 24, 3), np.uint8), np.zeros(7), np.zeros(7)
        for expected in (0, 0, 2/300, 2/300, 3/300):
            np.testing.assert_allclose(runner.predict(rgb, q, velocity), expected, atol=1e-8)
        runner.reset()
        np.testing.assert_allclose(runner.predict(rgb, q, velocity), 0.)


if __name__ == '__main__':
    unittest.main()
