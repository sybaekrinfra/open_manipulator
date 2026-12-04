"""Isolated ROS domain 190, artificial camera/follower, NO physical robot."""

import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'isaaclab'))
from commands import JOINT_NAMES
from process_lifecycle import stop_process


class BrokerIntegration(unittest.TestCase):
    def setUp(self):
        rclpy.init(args=[], domain_id=190)
        self.assertEqual(rclpy.get_default_context().get_domain_id(), 190)
        self.temp = tempfile.TemporaryDirectory(prefix='omx_vla_fixture_')
        self.root = Path(self.temp.name)
        self.node = rclpy.create_node('omx_vla_artificial_follower')
        self.q = np.zeros(6)
        self.targets = []
        self.joint_pub = self.node.create_publisher(JointState, '/joint_states', 10)
        self.image_pub = self.node.create_publisher(Image, '/wrist_camera/image_raw', 10)
        self.sub = self.node.create_subscription(JointTrajectory, '/leader/joint_trajectory', self.follow, 10)
        self.sensors = True
        self.source_age = 0.
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.halt = threading.Event()
        self.thread = threading.Thread(target=self.spin, daemon=True)
        self.thread.start()
        self.process = None
        time.sleep(.3)

    def follow(self, message):
        self.q = np.asarray(message.points[0].positions)
        self.targets.append(self.q.copy())

    def spin(self):
        next_tick = 0.
        while not self.halt.is_set():
            if self.sensors and time.monotonic() >= next_tick:
                stamp = self.node.get_clock().now().to_msg()
                stamp.sec -= int(self.source_age)
                state = JointState()
                state.header.stamp = stamp
                state.name, state.position, state.velocity = list(JOINT_NAMES), self.q.tolist(), [0.]*6
                image = Image()
                image.header.stamp = stamp
                image.width, image.height, image.encoding, image.step = 24, 16, 'rgb8', 72
                image.data = bytes(24*16*3)
                self.joint_pub.publish(state)
                self.image_pub.publish(image)
                next_tick = time.monotonic()+.02
            self.executor.spin_once(timeout_sec=.002)

    def launch(self, execute=False):
        config = dict(execute=execute, test_only=False, joint_topic='/joint_states',
            image_topic='/wrist_camera/image_raw', command_topic='/leader/joint_trajectory',
            width=24, height=16, hz=30, speed=.15, gripper_speed=.10,
            reference_start=[0.]*6, bounds=[[-1., 1.]]*6, seconds=5.)
        config_path = self.root/'session.json'
        config_path.write_text(json.dumps(config))
        env = dict(os.environ, ROS_DOMAIN_ID='190', RMW_IMPLEMENTATION='rmw_cyclonedds_cpp')
        self.process = subprocess.Popen([str(ROOT/'vla/run.sh'), 'real-ros', '--config', str(config_path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=env, start_new_session=True)
        self.lines = queue.Queue()
        def read():
            for line in self.process.stdout:
                self.lines.put(line)
            self.lines.put(None)
        threading.Thread(target=read, daemon=True).start()
        time.sleep(.6)

    def rpc(self, op, **values):
        self.process.stdin.write(json.dumps(dict(op=op, **values))+'\n')
        self.process.stdin.flush()
        end = time.monotonic()+7.
        while time.monotonic() < end:
            line = self.lines.get(timeout=7.)
            if line is None:
                self.fail('Broker ended: '+self.process.stderr.read())
            if line.startswith('OMX_RPC '):
                return json.loads(line[len('OMX_RPC '):])
        self.fail('Missing response')

    def tearDown(self):
        if self.process is not None:
            stop_process(self.process)
            for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
                if stream:
                    stream.close()
        self.halt.set()
        self.thread.join(timeout=2.)
        self.executor.shutdown()
        self.node.destroy_node()
        rclpy.shutdown()
        self.temp.cleanup()

    def test_read_only_observation_never_constructs_command_publisher(self):
        self.launch()
        result = self.rpc('observe')
        self.assertTrue(result['ok'])
        with np.load(result['observation']) as file:
            self.assertEqual(file['rgb'].shape, (16, 24, 3))
        self.assertEqual(self.node.count_publishers('/leader/joint_trajectory'), 0)
        denied = self.rpc('act', observation_id=result['observation_id'], actions=[[0.]*6])
        self.assertFalse(denied['ok'])
        self.assertEqual(len(self.targets), 0)

    def test_short_bounded_chunks_follow_and_consumed_observation_is_refused(self):
        self.launch(execute=True)
        result = self.rpc('observe')
        action = self.rpc('act', observation_id=result['observation_id'], actions=[[.5]*6]*5)
        self.assertTrue(action['ok'], action)
        self.assertEqual(action['commands_sent'], 5)
        self.assertEqual(action['bounded_targets'], 5)
        self.assertEqual(len(self.targets), 5)
        self.assertLessEqual(float(np.max(self.q[:5])), .02500001)
        denied = self.rpc('act', observation_id=result['observation_id'], actions=[[.5]*6])
        self.assertFalse(denied['ok'])
        self.assertIn('consumed', denied['error'])

    def test_out_of_envelope_prediction_is_refused_before_publisher_creation(self):
        self.launch(execute=True)
        result = self.rpc('observe')
        denied = self.rpc('act', observation_id=result['observation_id'], actions=[[2.]*6])
        self.assertFalse(denied['ok'])
        self.assertEqual(len(self.targets), 0)
        self.assertEqual(self.node.count_publishers('/leader/joint_trajectory'), 0)

    def test_feedback_loss_while_waiting_for_inference_stops_broker(self):
        self.launch(execute=True)
        observed = self.rpc('observe')
        self.assertTrue(self.rpc('act', observation_id=observed['observation_id'], actions=[[.1]*6])['ok'])
        self.sensors = False
        self.process.wait(timeout=3.)
        self.assertNotEqual(self.process.returncode, 0)
        self.assertEqual(len(self.targets), 1)
        self.assertEqual(json.loads((self.root/'broker_result.json').read_text())['commands_sent'], 1)

    def test_expired_observation_never_sends_a_command(self):
        self.launch(execute=True)
        result = self.rpc('observe')
        time.sleep(.8)
        denied = self.rpc('act', observation_id=result['observation_id'], actions=[[.1]*6])
        self.assertFalse(denied['ok'])
        self.assertIn('older', denied['error'])
        self.assertEqual(len(self.targets), 0)

    def test_competing_leader_blocks_before_any_command(self):
        competitor = self.node.create_publisher(JointTrajectory, '/leader/joint_trajectory', 10)
        self.launch(execute=True)
        denied = self.rpc('observe')
        self.assertFalse(denied['ok'])
        self.assertIn('Another publisher', denied['error'])
        self.assertEqual(len(self.targets), 0)

    def test_old_source_timestamp_cannot_be_refreshed_by_new_receives(self):
        self.source_age = 2.
        self.launch()
        denied = self.rpc('observe')
        self.assertFalse(denied['ok'])
        self.assertIn('stale', denied['error'])
        self.assertEqual(len(self.targets), 0)


if __name__ == '__main__':
    unittest.main()
