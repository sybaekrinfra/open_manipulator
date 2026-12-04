"""Check the barriers between a model trajectory and physical motor commands."""

from copy import deepcopy
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from commands import JOINT_NAMES
from deploy_common import (check_start, execution_targets, validate_plan,
                           alignment_targets, validate_start_reference, alignment_settled,
                           calibrate_gripper, select_start_reference)


class DeploymentTests(unittest.TestCase):
    def test_variable_starts_require_explicit_training_episode_selection(self):
        starts = np.array([[0., -.44, .13, 1.18, -.04, .67],
                           [.01, -.87, .22, 1.34, .17, .63]])
        with self.assertRaisesRegex(ValueError, 'inconsistent start poses.*joint2'):
            select_start_reference(starts, ['demo_0', 'demo_8'])
        target = select_start_reference(starts, ['demo_0', 'demo_8'], 'demo_0')
        np.testing.assert_array_equal(target, starts[0])
        # Selecting a recorded pose keeps the normal measured-start barrier.
        plan = dict(reference_start=target, observation_start=target)
        check_start(plan, target)
        with self.assertRaises(ValueError):
            check_start(plan, starts[1])
        with self.assertRaisesRegex(ValueError, 'not in.*training split'):
            select_start_reference(starts, ['demo_0', 'demo_8'], 'demo_3')

    def test_consistent_starts_keep_mean_and_malformed_starts_are_rejected(self):
        starts = np.array([[0.] * 6, [.02] * 6])
        np.testing.assert_allclose(select_start_reference(starts, ['demo_0', 'demo_1']), [.01] * 6)
        for bad in ([], [[0.] * 5], [[float('nan')] * 6], [[7.] * 6]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                select_start_reference(bad, ['demo_0'], 'demo_0')

    def test_measured_hardware_offset_can_settle_without_loosening_policy_start_check(self):
        actual = np.array([.004602, -.794602, .849825, .720971, -.001534, .408039])
        goal = np.array([0., -.793408, .813658, .704185, 0., .399027])
        self.assertTrue(alignment_settled(actual, np.zeros(6), goal))
        self.assertFalse(alignment_settled(actual, np.zeros(6), goal, tolerance=.03))
        self.assertFalse(alignment_settled(actual, np.full(6, .04), goal))
        with self.assertRaises(ValueError):
            alignment_settled(actual, np.zeros(6), goal, tolerance=.11)

    def setUp(self):
        self.plan = dict(schema='omx-deploy-plan-v1', test_only=False,
                         joint_names=list(JOINT_NAMES), control_hz=30.,
                         observation_start=[0.] * 6, reference_start=[0.] * 6,
                         reference_bounds=[[-1., 1.]] * 6,
                         targets=[[.1 * i] * 6 for i in range(1, 6)])

    def test_rejects_bad_provenance_names_and_nonfinite(self):
        for field, value in [('test_only', True), ('joint_names', list(reversed(JOINT_NAMES))),
                             ('targets', [[float('nan')] * 6]), ('control_hz', 0)]:
            plan = deepcopy(self.plan)
            plan[field] = value
            with self.assertRaises(ValueError):
                validate_plan(plan)

    def test_both_observed_and_training_start_are_required(self):
        check_start(self.plan, np.zeros(6))
        with self.assertRaises(ValueError):
            check_start(self.plan, np.ones(6))
        self.plan['reference_start'][2] = .5
        with self.assertRaises(ValueError):
            check_start(self.plan, np.zeros(6))

    def test_global_slowdown_preserves_endpoint_and_speed(self):
        targets, factor = execution_targets(self.plan, .3, .2, timing='global')
        self.assertGreater(factor, 1)
        np.testing.assert_allclose(targets[-1], self.plan['targets'][-1])
        rates = np.abs(np.diff(np.vstack((np.zeros(6), targets)), axis=0)) * 30
        self.assertLessEqual(rates[:, :5].max(), .3 + 1e-12)
        self.assertLessEqual(rates[:, 5].max(), .2 + 1e-12)

    def test_initial_gap_does_not_slow_the_entire_learned_path(self):
        self.plan['targets'] = np.column_stack((np.linspace(.4, .6, 256), np.zeros((256, 5)))).tolist()
        legacy, _ = execution_targets(self.plan, timing='global')
        fast, factor = execution_targets(self.plan)
        self.assertLess(len(fast), len(legacy) * .2)
        self.assertAlmostEqual(factor, len(fast) / 256)
        np.testing.assert_allclose(fast[-1], self.plan['targets'][-1])
        rates = np.abs(np.diff(np.vstack((np.zeros(6), fast)), axis=0)) * 30
        self.assertLessEqual(rates[:, :5].max(), .3 + 1e-12)
        self.assertLessEqual(rates[:, 5].max(), .2 + 1e-12)
        self.assertLess(rates[0].max(), .02)

    def test_smooth_start_uses_current_feedback_and_bounds_both_joint_speeds(self):
        self.plan['targets'] = [[.4, -.3, .2, 0, 0, .5], [.5, -.4, .2, 0, 0, .2]]
        current = np.full(6, -.03)
        for timing in ('smooth_start', 'global'):
            targets, _ = execution_targets(self.plan, .6, .3, timing=timing, current=current)
            rates = np.abs(np.diff(np.vstack((current, targets)), axis=0)) * 30
            self.assertLessEqual(rates[:, :5].max(), .6 + 1e-12)
            self.assertLessEqual(rates[:, 5].max(), .3 + 1e-12)
            np.testing.assert_allclose(targets[-1], self.plan['targets'][-1])

    def test_single_target_and_stationary_plan(self):
        self.plan['targets'] = [[0.] * 6]
        for timing in ('smooth_start', 'global'):
            targets, factor = execution_targets(self.plan, timing=timing)
            np.testing.assert_allclose(targets, np.zeros((1, 6)))
            self.assertEqual(factor, 1.)
        with self.assertRaises(ValueError):
            execution_targets(self.plan, timing='unknown')
        with self.assertRaises(ValueError):
            execution_targets(self.plan, current=[float('nan')] * 6)

    def test_rejects_out_of_envelope_and_excessive_speed(self):
        with self.assertRaises(ValueError):
            execution_targets(self.plan, 2., .2)
        self.plan['targets'][-1][0] = 1.5
        with self.assertRaises(ValueError):
            execution_targets(self.plan)

    def test_gripper_calibration_preserves_arm_opening_and_rate_limits(self):
        original = deepcopy(self.plan)
        corrected = calibrate_gripper(self.plan, 0.)
        raw, targets = np.asarray(self.plan['targets']), np.asarray(corrected['targets'])
        self.assertEqual(self.plan, original)
        np.testing.assert_array_equal(targets[:, :5], raw[:, :5])
        self.assertAlmostEqual(targets[:, 5].min(), 0.)
        self.assertAlmostEqual(targets[:, 5].max(), raw[:, 5].max())
        self.assertTrue(np.all(np.diff(targets[:, 5]) >= 0))
        self.assertEqual(corrected['gripper_calibration']['raw_min_rad'], .1)
        slowed, _ = execution_targets(corrected)
        rates = np.abs(np.diff(np.vstack((np.zeros(6), slowed)), axis=0)) * 30
        self.assertLessEqual(rates[:, :5].max(), .3 + 1e-12)
        self.assertLessEqual(rates[:, 5].max(), .2 + 1e-12)

    def test_gripper_calibration_rejects_extrapolation_and_ambiguous_ranges(self):
        self.plan['reference_bounds'][5] = [0., .55]
        for target in (float('nan'), float('inf'), -.01, .6, .2):
            with self.subTest(target=target), self.assertRaises(ValueError):
                calibrate_gripper(self.plan, target)
        with self.assertRaisesRegex(ValueError, 'already'):
            calibrate_gripper(calibrate_gripper(self.plan, 0.), 0.)
        for row in self.plan['targets']:
            row[5] = .4
        with self.assertRaisesRegex(ValueError, '0.15'):
            calibrate_gripper(self.plan, 0.)
        with self.assertRaisesRegex(ValueError, 'span'):
            calibrate_gripper(self.plan, .3)

    def test_close_plateau_holds_zero_through_noisy_lift_predictions(self):
        self.plan['targets'] = [[0., -.7, .8, .7, 0., g]
                                for g in [.4, .5, .35, .2, .14, .11, .13, .12]]
        corrected = calibrate_gripper(self.plan, 0., .15)
        targets = np.asarray(corrected['targets'])
        np.testing.assert_array_equal(targets[-4:, 5], 0.)
        np.testing.assert_array_equal(targets[:, :5], np.asarray(self.plan['targets'])[:, :5])
        self.assertEqual(targets[:, 5].max(), .5)
        self.assertEqual(corrected['gripper_calibration']['method'], 'predicted_close_plateau')
        slowed, _ = execution_targets(corrected)
        self.assertEqual(slowed[-1, 5], 0.)
        rates = np.abs(np.diff(np.vstack((np.zeros(6), slowed)), axis=0)) * 30
        self.assertLessEqual(rates[:, 5].max(), .2 + 1e-12)

    def test_invalid_close_plateau_is_rejected(self):
        for threshold in (.05, .5, float('nan'), float('inf'), .16):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                calibrate_gripper(self.plan, 0., threshold)

    def test_alignment_has_exact_endpoint_and_bounded_peak_speed(self):
        start = np.array([.16, -1.86, 1.68, 1.24, .005, .69])
        goal = np.array([0., -.79, .81, .70, 0., .40])
        targets = alignment_targets(start, goal)
        np.testing.assert_allclose(targets[-1], goal, atol=1e-12)
        rates = np.abs(np.diff(np.vstack((start, targets)), axis=0)) * 30
        self.assertLessEqual(rates[:, :5].max(), .15 + 1e-12)
        self.assertLessEqual(rates[:, 5].max(), .10 + 1e-12)
        # Smoothstep must approach rest at both ends rather than jumping at max speed.
        self.assertLess(rates[0].max(), .01)
        self.assertLess(rates[-1].max(), .01)

    def test_alignment_rejects_nonfinite_and_excessive_speed(self):
        for kwargs in ({'speed': float('nan')}, {'speed': .5}, {'gripper_speed': .3}):
            with self.assertRaises(ValueError):
                alignment_targets(np.zeros(6), np.ones(6), **kwargs)
        with self.assertRaises(ValueError):
            alignment_targets(np.zeros(6), [float('inf')] * 6)

    def test_start_reference_cannot_be_executed_as_a_policy_plan(self):
        reference = dict(schema='omx-deploy-start-v1', test_only=False,
                         joint_names=list(JOINT_NAMES), reference_start=[0.] * 6, control_hz=30.)
        np.testing.assert_array_equal(validate_start_reference(reference), np.zeros(6))
        with self.assertRaises(ValueError):
            validate_plan(reference)


if __name__ == '__main__':
    unittest.main()
