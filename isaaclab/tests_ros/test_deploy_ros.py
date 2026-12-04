"""Run with the system ROS Python; mocked I/O never connects to a robot."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from commands import JOINT_NAMES
from deploy_ros import boot_id, execute, prepare, stream_targets


class RosDeploymentTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'plan.json'
        self.plan = dict(schema='omx-deploy-plan-v1', test_only=False,
                         joint_names=list(JOINT_NAMES), targets=[[.01] * 6],
                         observation_start=[0.] * 6, reference_start=[0.] * 6,
                         reference_bounds=[[-1., 1.]] * 6, control_hz=30.,
                         capture=dict(boot_id=boot_id(), captured_monotonic=time.monotonic()))
        self.node = Mock()
        self.node.q = np.zeros(6)
        self.node.v = np.zeros(6)
        self.node.count_publishers.return_value = 0
        self.node.count_subscribers.return_value = 1
        self.args = SimpleNamespace(plan=self.path, execute=False, speed=.3,
                                    gripper_speed=.2, command_topic='/leader/joint_trajectory')

    def run_plan(self):
        self.path.write_text(json.dumps(self.plan))
        with redirect_stdout(io.StringIO()):
            execute(self.args, self.node)

    def test_dry_run_creates_no_publisher(self):
        self.run_plan()
        self.node.create_publisher.assert_not_called()

    def test_live_bad_start_or_stale_capture_creates_no_publisher(self):
        self.args.execute = True
        self.plan['reference_start'][0] = 1.
        with self.assertRaises(RuntimeError):
            self.run_plan()
        self.plan['reference_start'][0] = 0.
        self.plan['capture']['captured_monotonic'] -= 121
        with self.assertRaises(RuntimeError):
            self.run_plan()
        self.node.create_publisher.assert_not_called()

    def test_live_competing_publisher_creates_no_publisher(self):
        self.args.execute = True
        self.node.count_publishers.return_value = 1
        with self.assertRaises(RuntimeError):
            self.run_plan()
        self.node.create_publisher.assert_not_called()

    def test_rejected_plan_cannot_execute(self):
        self.plan['schema'] = 'omx-deploy-rejected-v1'
        self.run_plan()
        self.node.create_publisher.assert_not_called()
        self.args.execute = True
        with self.assertRaises(ValueError):
            self.run_plan()
        self.node.create_publisher.assert_not_called()


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'start.json'
        self.node = Mock()
        self.node.q = self.node.v = np.zeros(6)
        self.node.count_publishers.return_value = 0
        self.node.count_subscribers.return_value = 1
        self.path.write_text(json.dumps(dict(schema='omx-deploy-start-v1', test_only=False,
                                  joint_names=list(JOINT_NAMES), reference_start=[.1] * 6,
                                  control_hz=30., width=320, height=240)))
        self.args = SimpleNamespace(start_reference=self.path,
                                    output=Path(self.directory.name) / 'wrist.npz',
                                    execute=False, align_speed=.15, align_gripper_speed=.10,
                                    camera='/dev/video0', command_topic='/leader/joint_trajectory')

    def test_preview_has_no_motion_or_capture(self):
        with patch('deploy_ros.stream_targets') as motion, patch('deploy_ros.capture') as camera:
            with redirect_stdout(io.StringIO()):
                self.assertFalse(prepare(self.args, self.node))
            motion.assert_not_called()
            camera.assert_not_called()
        self.node.create_publisher.assert_not_called()

    def test_failed_settling_cancels_capture(self):
        self.args.execute = True
        probe = Mock()
        probe.read.return_value = (True, np.zeros((240, 320, 3), dtype=np.uint8))
        with (patch('deploy_ros.cv2.VideoCapture', return_value=probe),
              patch('deploy_ros.stream_targets', side_effect=RuntimeError('not settled')),
              patch('deploy_ros.capture') as camera):
            with redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
                prepare(self.args, self.node)
            camera.assert_not_called()

    def test_new_capture_only_after_successful_settling(self):
        self.args.execute = True
        probe = Mock()
        probe.read.return_value = (True, np.zeros((240, 320, 3), dtype=np.uint8))
        calls = []
        with (patch('deploy_ros.cv2.VideoCapture', return_value=probe),
              patch('deploy_ros.stream_targets', side_effect=lambda *a, **k: calls.append('settle')),
              patch('deploy_ros.capture', side_effect=lambda *a, **k: calls.append('capture'))):
            with redirect_stdout(io.StringIO()):
                self.assertTrue(prepare(self.args, self.node))
        self.assertEqual(calls, ['settle', 'capture'])

    def test_missing_camera_or_competing_publisher_blocks_alignment(self):
        self.args.execute = True
        probe = Mock()
        probe.read.return_value = (False, None)
        with (patch('deploy_ros.cv2.VideoCapture', return_value=probe),
              patch('deploy_ros.stream_targets') as motion):
            with redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
                prepare(self.args, self.node)
            self.node.count_publishers.return_value = 1
            with redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
                prepare(self.args, self.node)
            motion.assert_not_called()


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.clock = 0.
        self.node = Mock()
        self.node.q = self.node.v = np.zeros(6)
        self.node.received = 0.
        self.node.count_publishers.return_value = 1
        self.node.count_subscribers.return_value = 1
        self.publisher = self.node.create_publisher.return_value

    def spin(self, node, timeout_sec):
        self.clock += max(.001, timeout_sec)
        node.received = self.clock

    def stream(self, targets, **kwargs):
        with (patch('deploy_ros.time.monotonic', side_effect=lambda: self.clock),
              patch('deploy_ros.rclpy.spin_once', side_effect=self.spin)):
            stream_targets(self.node, np.asarray(targets), 30., '/leader/joint_trajectory', **kwargs)

    def test_alignment_waits_for_settled_feedback(self):
        self.publisher.publish.side_effect = lambda msg: setattr(
            self.node, 'q', np.asarray(msg.points[0].positions))
        self.stream([[.01] * 6], settle_target=np.full(6, .01))
        self.assertGreaterEqual(self.clock, .75)  # discovery plus 0.5s measured settling
        self.node.destroy_publisher.assert_called_once_with(self.publisher)

    def test_nonsettling_feedback_times_out(self):
        with self.assertRaisesRegex(RuntimeError, 'did not settle'):
            self.stream([[.01] * 6], settle_target=np.full(6, .08))
        self.node.destroy_publisher.assert_called_once()

    def test_delayed_joint3_settles_without_relaxing_position_tolerance(self):
        goal = np.array([0., -.7934, .8137, .7042, 0., .399])
        self.node.q = goal.copy()
        def delayed_spin(node, timeout_sec):
            self.clock += max(.001, timeout_sec)
            node.received = self.clock
            node.q = goal.copy()
            node.q[2] += .0653 if self.clock < 7. else .0362
        self.spin = delayed_spin
        with redirect_stdout(io.StringIO()) as output:
            self.stream([goal], settle_target=goal)
        self.assertGreater(self.clock, 7.5)
        self.assertLess(self.clock, 15.)
        self.assertIn('"worst_joint": "joint3"', output.getvalue())
        self.assertIn('Settled after', output.getvalue())
        self.node.destroy_publisher.assert_called_once()

    def test_final_interpolation_can_finish_without_repeated_trajectory_replacement(self):
        goal = np.array([0., -.7934, .8137, .7042, 0., .399])
        self.node.q = goal.copy()
        self.node.q[2] += .0622453
        last_replacement = [0.]
        def replacement(message):
            last_replacement[0] = self.clock
        self.publisher.publish.side_effect = replacement
        def controller_spin(node, timeout_sec):
            self.clock += max(.001, timeout_sec)
            node.received = self.clock
            node.q = goal.copy()
            # Model a driver/controller that only finishes its terminal move
            # after a replacement-free interval. The old 30 Hz hold never did.
            node.q[2] += .0622453 if self.clock - last_replacement[0] < .4 else .0362
        self.spin = controller_spin
        with redirect_stdout(io.StringIO()):
            self.stream([goal], settle_target=goal)
        self.assertGreater(self.clock, 1.)
        self.assertLess(self.clock, 2.)
        # Exactly one final target and the existing best-effort exit hold.
        self.assertEqual(self.publisher.publish.call_count, 2)

    def test_settle_monitor_still_stops_on_feedback_loss(self):
        self.publisher.publish.side_effect = lambda msg: setattr(self.node, 'received', -1.)
        def lost_spin(node, timeout_sec):
            self.clock += max(.001, timeout_sec)
            if not self.publisher.publish.called:
                node.received = self.clock
        self.spin = lost_spin
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'feedback stale'):
            self.stream([[.01] * 6], settle_target=np.full(6, .01))
        self.node.destroy_publisher.assert_called_once()

    def test_longer_wait_still_rejects_persistent_error(self):
        goal = np.zeros(6)
        self.node.q[2] = .0653
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'within 15 seconds'):
            self.stream([goal], settle_target=goal)
        self.assertGreaterEqual(self.clock, 15.)
        self.node.destroy_publisher.assert_called_once()

    def test_settle_timeout_is_validated_before_publishing(self):
        for timeout in (float('nan'), 0., 61.):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                self.stream([[0.] * 6], settle_target=np.zeros(6), settle_timeout=timeout)
        self.node.create_publisher.assert_not_called()

    def test_stale_feedback_before_motion_publishes_nothing(self):
        def stale_spin(node, timeout_sec):
            self.clock += max(.001, timeout_sec)
            node.received = -1.
        self.spin = stale_spin
        with self.assertRaisesRegex(RuntimeError, 'feedback stale'):
            self.stream([[.01] * 6])
        self.publisher.publish.assert_not_called()

    def test_tracking_error_stops_before_next_target(self):
        self.publisher.publish.side_effect = lambda msg: setattr(self.node, 'q', np.ones(6))
        with self.assertRaisesRegex(RuntimeError, 'Tracking error'):
            self.stream([[.01] * 6, [.02] * 6])
        # First target followed only by a hold at the same target.
        self.assertEqual(self.publisher.publish.call_count, 2)
        for call in self.publisher.publish.call_args_list:
            np.testing.assert_allclose(call.args[0].points[0].positions, .01)


if __name__ == '__main__':
    unittest.main()
