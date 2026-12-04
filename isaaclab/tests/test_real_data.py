"""Real recording provenance, freshness and training selection (artificial fixtures only)."""

import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from commands import JOINT_NAMES
from real_data import SCHEMA, pack, validate_episode
from vision import select_episodes


class RealDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.meta = dict(schema=SCHEMA, observation_domain='real', joint_names=list(JOINT_NAMES), units='rad',
            width=24, height=16, control_hz=30., camera_id='test_camera', task_instruction='test task',
            max_age_seconds=.2, max_gap_seconds=.25, valid=True, success=True, label_source='human')
        self.arrays = dict(time=np.arange(4)/30., joint_pos=np.zeros((4,6),np.float32),
            joint_vel=np.zeros((4,6),np.float32), actions=np.full((4,6),.1,np.float32),
            rgb=np.zeros((4,16,24,3),np.uint8), image_age=np.full(4,.03), state_age=np.full(4,.01))

    def save(self, name, **overrides):
        np.savez(self.root / name, **self.arrays, metadata=json.dumps({**self.meta, **overrides}))

    def test_pack_preserves_command_labels_and_manual_provenance(self):
        self.save('episode_0.npz')
        self.save('episode_1.npz', success=False)
        self.save('episode_2.npz', valid=False)
        path = self.root/'real.hdf5'
        pack(self.root,path)
        episodes, info = select_episodes([path])
        self.assertEqual(len(episodes),1)
        self.assertEqual(episodes[0][1], 'demo_0')
        self.assertEqual(info['observation_domain'],'real')
        self.assertFalse(info['simulated_physics_verified'])
        with h5py.File(path) as file:
            group=file['data/demo_0']
            self.assertEqual(group.attrs['label_source'],'human')
            self.assertNotIn('task/lift_success',group)
            np.testing.assert_array_equal(group['actions'][:],self.arrays['actions'])
            np.testing.assert_array_equal(group['obs/joint_pos'][:,:6],self.arrays['joint_pos'])
            self.assertNotEqual(float(group['actions'][0,0]),float(group['obs/joint_pos'][0,0]))

    def test_stale_future_nonfinite_and_time_gaps_are_rejected(self):
        for key,value in [('image_age',np.full(4,.3)),('state_age',np.full(4,-.1)),
                          ('time',np.array([0.,.1,.1,.2])),('time',np.array([0.,.1,.5,.6])),
                          ('actions',np.full((4,6),np.nan))]:
            arrays={**self.arrays,key:value}
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate_episode(arrays,self.meta)

    def test_human_success_without_provenance_is_not_selected(self):
        self.save('episode_0.npz')
        path=self.root/'real.hdf5'
        pack(self.root,path)
        with h5py.File(path,'r+') as f:
            del f['data/demo_0'].attrs['label_source']
            f['data/demo_0'].create_dataset('task/lift_success',data=np.ones(4,dtype=bool))
        with self.assertRaisesRegex(ValueError,'No verified successful'):
            select_episodes([path])

    def test_episode_packing_requires_a_success_and_does_not_overwrite(self):
        self.save('episode_0.npz',success=False)
        with self.assertRaises(ValueError):
            pack(self.root,self.root/'real.hdf5')
        self.save('episode_0.npz')
        pack(self.root,self.root/'real.hdf5')
        with self.assertRaises(FileExistsError):
            pack(self.root,self.root/'real.hdf5')

    def test_real_schema_runs_training_pipeline_as_explicit_test_only_fixture(self):
        self.save('episode_0.npz', test_only=True)
        self.save('episode_1.npz', test_only=True)
        path=self.root/'real_fixture.hdf5'
        pack(self.root,path)
        with self.assertRaisesRegex(ValueError, 'Test-only dataset'):
            select_episodes([path])
        output=self.root/'test_checkpoint'
        command=[sys.executable,str(Path(__file__).resolve().parents[1]/'train.py'),
                 '--dataset',str(path),'--output',str(output),'--policy','chunk',
                 '--chunk_size','8','--execute_steps','8','--episode_start_only',
                 '--history','1','--image_size','16','--device','cpu','--epochs','2',
                 '--validation_fraction','0.5','--batch_size','2','--allow_test_data']
        result=subprocess.run(command,capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        checkpoint=torch.load(output/'best.pt',map_location='cpu',weights_only=True)
        self.assertTrue(checkpoint['test_only'])
        self.assertTrue(checkpoint['scene_metadata']['test_only'])
        self.assertEqual(checkpoint['scene_metadata']['observation_domain'],'real')

    def test_real_and_virtual_observations_cannot_be_silently_mixed(self):
        self.save('episode_0.npz')
        path=self.root/'real.hdf5'
        pack(self.root,path)
        other=self.root/'simulation.hdf5'
        with h5py.File(path) as src,h5py.File(other,'w') as dst:
            dst.attrs['schema']=src.attrs['schema']
            info=json.loads(src.attrs['metadata'])
            info.pop('observation_domain')
            info['input_source']='udp'
            dst.attrs['metadata']=json.dumps(info)
            src.copy('data',dst)
        with self.assertRaisesRegex(ValueError,'mix real and simulated'):
            select_episodes([path,other])
