"""Physical VLA guards, tested without ROS, cameras, or robot publishers."""

from pathlib import Path
import unittest

import numpy as np
from commands import JOINT_NAMES
from convert_dataset import choose_validation
from real_common import bounded_chunk, validate_real_checkpoint, validate_sim_report


class RealContracts(unittest.TestCase):
    def test_episode_holdout_is_reproducible_and_keeps_training_data(self):
        names = [f'demo_{i}' for i in range(50)]
        held = choose_validation(names, validation_fraction=.2, seed=42)
        self.assertEqual(len(held), 10)
        self.assertEqual(held, choose_validation(names, validation_fraction=.2, seed=42))
        self.assertEqual(choose_validation(names, validation_episode='demo_3'), {'demo_3'})
        with self.assertRaises(ValueError):
            choose_validation(names, validation_fraction=1.)

    def test_small_continuous_targets_preserve_speed_cap_across_chunks(self):
        bounds = np.asarray([[-1., 1.]]*6)
        first = bounded_chunk(np.ones((5, 6))*.5, np.zeros(6), np.zeros(6), bounds, 30, .15, .10)
        second = bounded_chunk(np.ones((5, 6))*.5, first[-1], first[-1], bounds, 30, .15, .10)
        rates = np.abs(np.diff(np.vstack((np.zeros(6), first, second)), axis=0))*30
        self.assertLessEqual(float(rates[:, :5].max()), .150000001)
        self.assertLessEqual(float(rates[:, 5].max()), .100000001)

    def test_large_out_of_envelope_output_is_rejected_not_hidden(self):
        bounds = np.asarray([[-1., 1.]]*6)
        for actions in (np.full((5, 6), 2.), np.full((5, 6), np.nan), np.zeros((5, 7))):
            with self.subTest(shape=actions.shape), self.assertRaises(ValueError):
                bounded_chunk(actions, np.zeros(6), np.zeros(6), bounds, 30, .15, .10)

    def test_test_only_checkpoint_cannot_execute_but_can_be_observed(self):
        manifest = dict(observation_domain='real', source_sha256='a', splits=dict(train=[1], validation=[2]))
        meta = dict(schema='omx-smolvla-v1', observation_domain='real', joint_names=list(JOINT_NAMES),
                    action_units='rad', action_semantics='absolute_joint_position', bundle_source_sha256='a',
                    train_episodes=[1], validation_episodes=[2], test_only=True, step=2)
        validate_real_checkpoint(manifest, meta)
        with self.assertRaises(ValueError):
            validate_real_checkpoint(manifest, meta, execute=True)
        trained = dict(meta, test_only=False, step=1000)
        validate_real_checkpoint(manifest, trained, execute=True)
        for field, value in [('observation_domain', 'simulation'), ('train_episodes', [3]),
                             ('bundle_source_sha256', 'wrong'), ('step', 2)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_real_checkpoint(manifest, dict(trained, **{field: value}), execute=True)

    def test_sim_report_must_match_checkpoint_and_be_a_non_test_run(self):
        report = dict(schema='omx-vla-sim-v1', checkpoint=str(Path('model').resolve()), test_only=False,
                      pretrained_only=False, steps=30, robot_commands_sent=False)
        validate_sim_report(report, 'model')
        for field, value in [('checkpoint', 'another'), ('test_only', True), ('steps', 2)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_sim_report(dict(report, **{field: value}), 'model')
        with self.assertRaises(ValueError):
            validate_sim_report(report, 'model', start_episode='demo_0')


if __name__ == '__main__':
    unittest.main()
