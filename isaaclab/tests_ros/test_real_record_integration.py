"""Live ROS callbacks on isolated domain 190, artificial messages, no hardware.

The saved fixture and trained checkpoint remain test_only=true. Domain 39 is
never used by this test's synthetic publisher.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

import rclpy
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from commands import JOINT_NAMES
from record_real import Recorder


class RealRecordIntegrationTests(unittest.TestCase):
    def test_isolated_ros_capture_pack_and_test_only_training(self):
        with tempfile.TemporaryDirectory(prefix='omx_ros_fixture_') as directory:
            root = Path(directory)
            args = SimpleNamespace(output=root, joint_topic='/joint_states',
                image_topic='/wrist_camera/image_raw', command_topic='/leader/joint_trajectory',
                width=24, height=16, hz=30., max_age=.2, max_gap=.25, max_samples=100,
                camera_id='TEST_FIXTURE', task_instruction='Artificial integration test', test_only=True)
            rclpy.init(args=[], domain_id=190)
            recorder = source = executor = None
            try:
                self.assertEqual(rclpy.get_default_context().get_domain_id(), 190)
                recorder = Recorder(args)
                source = rclpy.create_node(f'omx_fixture_source_{os.getpid()}')
                image_pub = source.create_publisher(Image, args.image_topic, 10)
                joints_pub = source.create_publisher(JointState, args.joint_topic, 10)
                command_pub = source.create_publisher(JointTrajectory, args.command_topic, 10)
                follower = source.create_subscription(JointTrajectory, args.command_topic, lambda msg: None, 10)
                executor = SingleThreadedExecutor()
                executor.add_node(source)
                executor.add_node(recorder)
                next_publish = [0.]
                def spin_for(seconds):
                    end = time.monotonic() + seconds
                    while time.monotonic() < end:
                        if time.monotonic() >= next_publish[0]:
                            stamp = source.get_clock().now().to_msg()
                            image = Image()
                            image.header.stamp = stamp
                            image.width, image.height, image.encoding, image.step = 24, 16, 'rgb8', 72
                            image.data = bytes(24*16*3)
                            joints = JointState()
                            joints.header.stamp = stamp
                            joints.name, joints.position, joints.velocity = list(JOINT_NAMES), [0.]*6, [0.]*6
                            command = JointTrajectory()
                            command.joint_names = list(JOINT_NAMES)
                            point = JointTrajectoryPoint()
                            point.positions = [.1]*6
                            command.points = [point]
                            image_pub.publish(image)
                            joints_pub.publish(joints)
                            command_pub.publish(command)
                            next_publish[0] = time.monotonic() + .02
                        executor.spin_once(timeout_sec=.002)
                spin_for(1.)
                self.assertIsNotNone(recorder.rgb)
                for _ in range(2):
                    recorder.start()
                    self.assertIsNotNone(recorder.samples)
                    spin_for(.45)
                    self.assertIsNone(recorder.invalid_reason)
                    self.assertGreaterEqual(len(recorder.samples), 8)
                    self.assertEqual(recorder.count_publishers(args.command_topic), 1)
                    recorder.finish(True)
            finally:
                if executor is not None:
                    executor.shutdown()
                if recorder is not None:
                    recorder.destroy_node()
                if source is not None:
                    source.destroy_node()
                rclpy.shutdown()
            self.assertEqual(len(list(root.glob('episode_*.npz'))), 2)
            scripts = Path(__file__).resolve().parents[1]
            python = Path(os.environ.get('ISAACSIM_PATH', str(Path.home()/'isaacsim'))) / 'python.sh'
            dataset = root/'fixture.hdf5'
            result = subprocess.run([str(python), str(scripts/'real_data.py'), '--input', str(root),
                                     '--output', str(dataset)], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            output = root/'test_model'
            result = subprocess.run([str(python), str(scripts/'train.py'), '--dataset', str(dataset),
                '--output', str(output), '--device', 'cpu', '--epochs', '2', '--batch_size', '2',
                '--history', '1', '--image_size', '16', '--policy', 'chunk', '--chunk_size', '32',
                '--execute_steps', '32', '--episode_start_only', '--validation_fraction', '.5',
                '--allow_test_data'], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            result = subprocess.run([str(python), '-c',
                'import torch,sys; c=torch.load(sys.argv[1],map_location="cpu",weights_only=True); '
                'assert c["test_only"] and c["scene_metadata"]["test_only"]',
                str(output/'best.pt')], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
