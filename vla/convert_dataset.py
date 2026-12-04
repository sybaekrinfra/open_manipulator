"""Export successful OMX HDF5 episodes into separate local LeRobot train/validation datasets."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import h5py
import numpy as np

from commands import JOINT_NAMES
from vision import select_episodes

IMAGE_KEY = 'observation.images.camera1'


def sample_indices(times, hz):
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or not np.all(np.diff(times) > 0) or not np.isfinite(hz) or hz <= 0):
        raise ValueError('Need finite, strictly increasing episode timestamps and a positive rate')
    relative = times - times[0]
    if np.max(np.diff(relative)) > .25:
        raise ValueError('Cannot resample an episode with a gap above 0.25 seconds')
    grid = np.arange(int(np.floor(relative[-1] * hz)) + 1) / hz
    return np.maximum(0, np.searchsorted(relative, grid, side='right') - 1)


def choose_validation(names, validation_episode=None, validation_fraction=None, seed=42):
    if len(names) < 2:
        raise ValueError('Need at least two successful episodes for an episode-level holdout')
    if validation_episode is not None and validation_fraction is not None:
        raise ValueError('Choose validation_episode or validation_fraction, not both')
    if validation_fraction is not None:
        if not math.isfinite(validation_fraction) or not 0 < validation_fraction < 1:
            raise ValueError('validation_fraction must be between 0 and 1')
        count = min(len(names)-1, max(1, math.ceil(len(names)*validation_fraction)))
        return set(random.Random(seed).sample(names, count))
    episode = validation_episode or names[-1]
    if episode not in names:
        raise ValueError(f'Validation episode must be a successful episode: {names}')
    return {episode}


def convert(source, output, validation_episode=None, validation_fraction=None, seed=42):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    episodes, info = select_episodes([source], allow_scripted_data=True)
    if len(episodes) < 2:
        raise ValueError('Need at least two successful episodes for an episode-level holdout')
    names = [name for _, name, _ in episodes]
    validation_names = choose_validation(names, validation_episode, validation_fraction, seed)
    hz = info['control_hz']
    if not float(hz).is_integer() or not 1 <= hz <= 60:
        raise ValueError('Expected an integer control rate between 1 and 60 Hz')
    ids = [info['joint_names'].index(name) for name in JOINT_NAMES]
    if info['action_joint_names'] != list(JOINT_NAMES):
        raise ValueError('Expected six absolute OMX command joints in the documented order')
    real = info.get('observation_domain') == 'real'
    instruction = info.get('task_instruction', 'Pick up the pen and hold it above the table.')
    manifest = dict(schema='omx-lerobot-bundle-v1', source=str(source.resolve()),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), source_metadata=info,
        observation_domain='real' if real else 'simulation', action_units='rad',
        action_semantics='absolute_joint_position', joint_names=list(JOINT_NAMES), image_key=IMAGE_KEY,
        task_instruction=instruction, fps=int(hz), test_only=False, lerobot_version='0.4.4',
        resampling='causal zero-order hold onto a uniform grid; original source timestamps retained',
        robot_commands_sent=False, split_seed=seed, splits={})
    features = {
        'observation.state': dict(dtype='float32', shape=(6,), names=list(JOINT_NAMES)),
        'action': dict(dtype='float32', shape=(6,), names=list(JOINT_NAMES)),
        IMAGE_KEY: dict(dtype='image', shape=(info['height'], info['width'], 3), names=['height', 'width', 'channels']),
        'source_time': dict(dtype='float64', shape=(2,), names=['source_seconds', 'elapsed_seconds']),
    }
    output.mkdir(parents=True)
    for split in ('train', 'validation'):
        selected = [entry for entry in episodes if (entry[1] in validation_names) == (split == 'validation')]
        dataset = LeRobotDataset.create(repo_id=f'local/{output.name}_{split}', root=output/split,
            fps=int(hz), features=features, robot_type='omx_ros_rad', use_videos=False)
        records = []
        try:
            with h5py.File(source, 'r') as file:
                for _, name, count in selected:
                    group = file[f'data/{name}']
                    times = group['time'][:count]
                    indices = sample_indices(times, hz)
                    for i in indices:
                        q = group['obs/joint_pos'][i, ids].astype(np.float32)
                        action = group['actions'][i].astype(np.float32)
                        if not np.isfinite(q).all() or not np.isfinite(action).all():
                            raise ValueError(f'Non-finite joints/actions in {name}')
                        if max(np.abs(q).max(), np.abs(action).max()) > 2*np.pi:
                            raise ValueError(f'Unsupported absolute-radian positions in {name}')
                        dataset.add_frame({'observation.state': q, 'action': action,
                            IMAGE_KEY: group['obs/wrist_rgb'][i], 'task': instruction,
                            'source_time': np.array([times[i], times[i]-times[0]], dtype=np.float64)})
                    dataset.save_episode()
                    records.append(dict(source_episode=name, frames=len(indices),
                        source_label=str(group.attrs['success']),
                        label_source='human' if real else 'simulated_lift_metrics'))
                    print(f'{split}: {name}, {len(indices)} frames', flush=True)
        finally:
            dataset.finalize()
        manifest['splits'][split] = records
    with (output/'omx_manifest.json').open('x') as file:
        json.dump(manifest, file, indent=2)
    print(f'LeRobot bundle saved: {output}. No upload or robot commands.', flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    split = parser.add_mutually_exclusive_group()
    split.add_argument('--validation_episode')
    split.add_argument('--validation_fraction', type=float, help='Hold out this fraction of entire successful episodes')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    convert(args.dataset, args.output, args.validation_episode, args.validation_fraction, args.seed)


if __name__ == '__main__':
    main()
