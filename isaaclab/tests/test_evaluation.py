"""Controlled policy resets must preserve the recorded start and reject other physics."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import DemoWriter
from evaluation import load_demo_start


class DemoResetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "demo.hdf5"
        self.metadata = {"joint_names": ["joint1"], "action_joint_names": ["joint1"],
                         "asset_fingerprint": "robot", "pen_fingerprint": "pen",
                         "physics_hz": 480, "control_hz": 30,
                         "task_options": {"contact_profile": "robust"}}
        self.initial = {"articulation": {"robot": {"joint_position": np.array([[0.3]])}},
                        "rigid_object": {"pen": {"root_pose": np.array([[0.24, 0, 0.005, 0, 0, 0, 1]])}}}
        writer = DemoWriter(self.path, self.metadata)
        try:
            writer.start(self.initial)
            writer.append({"actions": np.array([123.0])})
            writer.finish(True)
        finally:
            writer.close()

    def tearDown(self):
        self.temp.cleanup()

    def test_reset_uses_initial_state_without_future_actions(self):
        state = load_demo_start(self.path, "demo_0", self.metadata)
        np.testing.assert_array_equal(state["articulation"]["robot"]["joint_position"], [[0.3]])
        np.testing.assert_array_equal(state["rigid_object"]["pen"]["root_pose"],
                                      self.initial["rigid_object"]["pen"]["root_pose"])
        self.assertNotIn("actions", state)

    def test_different_physics_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "physics_hz"):
            load_demo_start(self.path, "demo_0", {**self.metadata, "physics_hz": 120})
        with self.assertRaisesRegex(ValueError, "gripper settings"):
            load_demo_start(self.path, "demo_0", {
                **self.metadata, "task_options": {"contact_profile": "robust",
                                                 "gripper_profile": "precision"},
            })

    def test_missing_episode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown demonstration"):
            load_demo_start(self.path, "demo_99", self.metadata)
