"""Check causal sampling, unit/order guards, RGB conversion and episode masks."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from commands import JOINT_NAMES
from convert_dataset import sample_indices
from policy_io import load_bundle, observation_frame, IMAGE_KEY
from train_smolvla import prepare_training_batch


class ContractTests(unittest.TestCase):
    def test_resampling_uses_past_samples_only(self):
        times=np.array([0.,.04,.07,.105])
        indices=sample_indices(times,30.)
        np.testing.assert_array_equal(indices,[0,0,1,2])
        self.assertTrue(np.all(times[indices]<=np.arange(len(indices))/30.))

    def test_invalid_timestamps_and_gaps_are_rejected(self):
        for times,hz in [([0.],30),([0.,0.],30),([0.,np.nan],30),([0.,.3],30),([0.,.1],0)]:
            with self.subTest(times=times,hz=hz),self.assertRaises(ValueError):
                sample_indices(times,hz)

    def test_rgb_and_state_are_mapped_without_changing_units(self):
        q=np.array([0.,-.5,.5,.7,0.,.2],np.float32)
        rgb=np.full((16,24,3),255,np.uint8)
        batch=observation_frame(rgb,q,'lift')
        self.assertEqual(tuple(batch[IMAGE_KEY].shape),(3,16,24))
        self.assertEqual(float(batch[IMAGE_KEY].max()),1.)
        np.testing.assert_array_equal(batch['observation.state'].numpy(),q)
        with self.assertRaises(ValueError):
            observation_frame(rgb,np.zeros(7),'lift')
        with self.assertRaises(ValueError):
            observation_frame(rgb.astype(float),q,'lift')

    def test_bundle_rejects_test_only_units_or_joint_order(self):
        info=dict(schema='omx-lerobot-bundle-v1',action_units='rad',
                  action_semantics='absolute_joint_position',test_only=False,joint_names=list(JOINT_NAMES))
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'omx_manifest.json'
            path.write_text(json.dumps(info))
            self.assertEqual(load_bundle(temporary)['action_units'],'rad')
            for field,value in [('test_only',True),('action_units','degrees'),('joint_names',list(reversed(JOINT_NAMES)))]:
                path.write_text(json.dumps(dict(info,**{field:value})))
                with self.subTest(field=field),self.assertRaises(ValueError):
                    load_bundle(temporary)

    def test_episode_padding_mask_survives_processor_conversion(self):
        mask=torch.tensor([[False,False,True]])
        batch={'action_is_pad':mask}
        processed=prepare_training_batch(lambda batch: {},batch,'cpu')
        torch.testing.assert_close(processed['actions_id_pad'],mask)


if __name__=='__main__':
    unittest.main()
