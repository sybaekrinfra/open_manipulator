"""Recorder callbacks with mocked ROS objects; never sends hardware commands."""

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock,patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from commands import JOINT_NAMES
from record_real import Recorder


class RealRecorderTests(unittest.TestCase):
    def setUp(self):
        self.node=Mock()
        self.node.args=SimpleNamespace(hz=30.,max_age=.2,max_gap=.25,max_samples=1800,
                                      command_topic='/leader/joint_trajectory')
        self.node.samples=[]
        self.node.invalid_reason=None
        self.node.last_sample=self.node.next_sample=-float('inf')
        self.node.image_time=self.node.state_time=10.
        self.node.q=np.zeros(6)
        self.node.v=np.zeros(6)
        self.node.rgb=np.zeros((16,24,3),np.uint8)
        self.message=SimpleNamespace(joint_names=list(JOINT_NAMES),
            header=SimpleNamespace(stamp=SimpleNamespace(sec=0,nanosec=0)),
            points=[SimpleNamespace(positions=[.1]*6,time_from_start=SimpleNamespace(sec=0,nanosec=0))])

    def command(self,now):
        with patch('record_real.time.monotonic',return_value=now):
            Recorder.command(self.node,self.message)

    def test_records_applied_command_separately_from_measured_joints(self):
        self.command(10.01)
        self.assertEqual(len(self.node.samples),1)
        np.testing.assert_allclose(self.node.samples[0]['actions'],.1)
        np.testing.assert_allclose(self.node.samples[0]['joint_pos'],0.)
        self.node.create_publisher.assert_not_called()

    def test_stale_camera_and_timed_trajectories_invalidate_episode(self):
        self.command(11.)
        self.node.invalidate.assert_called_once()
        self.assertEqual(len(self.node.samples),0)
        self.node.invalidate.reset_mock()
        self.message.points[0].time_from_start.nanosec=1
        self.command(10.01)
        self.node.invalidate.assert_called_once()
        self.node.create_publisher.assert_not_called()

    def test_sampling_deadlines_do_not_drift_to_25hz_for_100hz_commands(self):
        for i in range(100):
            now=10.+i*.01
            self.node.image_time=self.node.state_time=now
            self.command(now)
        self.assertEqual(len(self.node.samples),30)
