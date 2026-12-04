"""Verify alignment/capture/inference order without ROS or physical movement."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deploy import deploy


class DeployWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.args = SimpleNamespace(output_dir=Path(self.directory.name) / 'run',
                                    checkpoint=Path('best.pt'), reference_dataset=Path('demos.hdf5'),
                                    camera='/dev/video0', command_topic='/leader/joint_trajectory',
                                    align_start=True, execute=False, align_speed=.15,
                                    align_gripper_speed=.10, speed=.30, gripper_speed=.20)
        self.commands = []

    def fake_run(self, command, **kwargs):
        self.commands.append(command)
        if '--export_start' in command:
            Path(command[-1]).write_text(json.dumps(dict(width=320, height=240)))

    def test_alignment_preview_stops_before_capture_inference_or_execution(self):
        with patch('deploy.subprocess.run', side_effect=self.fake_run):
            deploy(self.args)
        self.assertEqual(len(self.commands), 2)
        self.assertIn('prepare', self.commands[1])
        self.assertFalse(any('--execute' in c for c in self.commands))

    def test_live_alignment_precedes_new_observation_inference(self):
        self.args.execute = True
        with patch('deploy.subprocess.run', side_effect=self.fake_run):
            deploy(self.args)
        self.assertEqual(len(self.commands), 4)
        self.assertIn('prepare', self.commands[1])
        self.assertIn('--execute', self.commands[1])
        self.assertIn('--observation', self.commands[2])
        self.assertIn('run', self.commands[3])
        self.assertIn('--execute', self.commands[3])
        run = self.commands[3]
        self.assertEqual(run[run.index('--timing') + 1], 'smooth_start')

    def test_failed_alignment_never_runs_policy(self):
        self.args.execute = True
        def fail_prepare(command, **kwargs):
            self.fake_run(command)
            if 'prepare' in command:
                raise subprocess.CalledProcessError(1, command)
        with patch('deploy.subprocess.run', side_effect=fail_prepare):
            with self.assertRaises(subprocess.CalledProcessError):
                deploy(self.args)
        self.assertEqual(len(self.commands), 2)

    def test_shared_camera_topic_is_forwarded_to_alignment(self):
        self.args.image_topic = '/wrist_camera/image_raw'
        self.args.align_tolerance = .05
        with patch('deploy.subprocess.run', side_effect=self.fake_run):
            deploy(self.args)
        prep = self.commands[1]
        self.assertEqual(prep[prep.index('--image_topic') + 1], self.args.image_topic)
        self.assertEqual(prep[prep.index('--align_tolerance') + 1], '0.05')
        self.assertEqual(prep[prep.index('--align_settle_timeout') + 1], '15.0')

    def test_gripper_calibration_is_forwarded_to_policy_only(self):
        self.args.execute = True
        self.args.gripper_close_target = 0.
        self.args.gripper_close_threshold = .15
        with patch('deploy.subprocess.run', side_effect=self.fake_run):
            deploy(self.args)
        self.assertNotIn('--gripper_close_target', self.commands[0])
        self.assertNotIn('--gripper_close_target', self.commands[1])
        infer = self.commands[2]
        self.assertEqual(infer[infer.index('--gripper_close_target') + 1], '0.0')
        self.assertEqual(infer[infer.index('--gripper_close_threshold') + 1], '0.15')

    def test_selected_start_is_identical_for_alignment_reference_and_inference(self):
        self.args.start_episode = 'demo_0'
        self.args.execute = True
        with patch('deploy.subprocess.run', side_effect=self.fake_run):
            deploy(self.args)
        for command in (self.commands[0], self.commands[2]):
            self.assertEqual(command[command.index('--start_episode') + 1], 'demo_0')
        self.assertNotIn('--start_episode', self.commands[1])

    def viewer_process(self, command, **kwargs):
        self.assertTrue(kwargs['start_new_session'])
        self.assertIn('--managed', command)
        Path(command[command.index('--ready_file') + 1]).write_text('{}')
        return self.viewer

    def check_viewer_cleanup(self, *, execute=False, keep=False, error=None):
        self.args.viz = 'kit'
        self.args.execute = execute
        self.args.keep_viewer = keep
        self.viewer = Mock(pid=12345)
        self.viewer.poll.return_value = None
        def run(command, **kwargs):
            self.fake_run(command)
            if error is not None and 'prepare' in command:
                raise error
        with patch('deploy.subprocess.run', side_effect=run), \
             patch('deploy.subprocess.Popen', side_effect=self.viewer_process), \
             patch('deploy.stop_process') as stop:
            if error is None:
                deploy(self.args)
            else:
                with self.assertRaises(type(error)):
                    deploy(self.args)
        if keep and error is None:
            stop.assert_not_called()
        else:
            stop.assert_called_once_with(self.viewer, timeout=12.)

    def test_completed_deployment_closes_viewer(self):
        self.check_viewer_cleanup(execute=True)

    def test_alignment_preview_closes_viewer(self):
        self.check_viewer_cleanup()

    def test_failure_closes_viewer_even_with_keep_option(self):
        self.check_viewer_cleanup(keep=True, error=subprocess.CalledProcessError(1, ['prepare']))

    def test_ctrl_c_closes_viewer(self):
        self.check_viewer_cleanup(error=KeyboardInterrupt())

    def test_success_can_keep_viewer(self):
        self.check_viewer_cleanup(keep=True)

    def test_viewer_startup_timeout_closes_process(self):
        self.args.viz = 'rviz'
        viewer = Mock(pid=12345)
        viewer.poll.return_value = None
        with patch('deploy.subprocess.run', side_effect=self.fake_run), \
             patch('deploy.subprocess.Popen', return_value=viewer), \
             patch('deploy.time.monotonic', side_effect=[0., 16.]), \
             patch('deploy.stop_process') as stop:
            with self.assertRaisesRegex(RuntimeError, 'did not become ready'):
                deploy(self.args)
        stop.assert_called_once_with(viewer, timeout=12.)

    def test_no_viz_does_not_stop_external_viewer(self):
        with patch('deploy.subprocess.run', side_effect=self.fake_run), \
             patch('deploy.subprocess.Popen') as popen, patch('deploy.stop_process') as stop:
            deploy(self.args)
        popen.assert_not_called()
        stop.assert_not_called()


if __name__ == '__main__':
    unittest.main()
