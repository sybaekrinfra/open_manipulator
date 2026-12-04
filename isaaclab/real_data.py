"""Real ROS demonstration contracts and conversion; no motor-control imports."""

import argparse
import json
from pathlib import Path

import numpy as np

from commands import JOINT_NAMES

SCHEMA = 'omx-real-episode-v1'


def validate_episode(arrays, metadata):
    if metadata.get('schema') != SCHEMA or metadata.get('observation_domain') != 'real':
        raise ValueError('Expected a real-robot episode')
    if metadata.get('joint_names') != list(JOINT_NAMES) or metadata.get('units') != 'rad':
        raise ValueError('Wrong joint order or units')
    t, q, v, a, rgb = (arrays[k] for k in ('time', 'joint_pos', 'joint_vel', 'actions', 'rgb'))
    n = len(t)
    if n < 2 or q.shape != (n, 6) or v.shape != (n, 6) or a.shape != (n, 6):
        raise ValueError('Episode must have at least two complete six-joint samples')
    if rgb.shape != (n, metadata['height'], metadata['width'], 3) or rgb.dtype != np.uint8:
        raise ValueError('Wrong RGB dimensions or dtype')
    for key in ('time', 'joint_pos', 'joint_vel', 'actions', 'image_age', 'state_age'):
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f'Non-finite {key}')
    if not np.all(np.diff(t) > 0) or np.max(np.diff(t)) > metadata['max_gap_seconds']:
        raise ValueError('Time order or command gap is invalid')
    if n >= 30:
        observed_hz = (n - 1) / (t[-1] - t[0])
        if not .85 * metadata['control_hz'] <= observed_hz <= 1.15 * metadata['control_hz']:
            raise ValueError('Observed command sampling rate differs from nominal control rate by more than 15%')
    for key in ('image_age', 'state_age'):
        if arrays[key].shape != (n,) or np.any(arrays[key] < 0) or np.max(arrays[key]) > metadata['max_age_seconds']:
            raise ValueError(f'Stale or future {key}')
    if np.max(np.abs(q)) > 2 * np.pi or np.max(np.abs(a)) > 2 * np.pi:
        raise ValueError('Positions exceed supported absolute-radian range')


def pack(directory, output):
    import h5py
    from dataset import DemoWriter
    files = sorted(directory.glob('episode_*.npz'))
    if not files:
        raise ValueError('No saved episodes')
    episodes, first = [], None
    for path in files:
        with np.load(path, allow_pickle=False) as file:
            metadata = json.loads(str(file['metadata']))
            arrays = {k: file[k] for k in file.files if k != 'metadata'}
        if metadata.get('label_source') != 'human' or metadata.get('valid') is not True:
            print(f'Skipping invalid/unreviewed episode: {path}')
            continue
        validate_episode(arrays, metadata)
        if first is None:
            first = metadata
        for key in ('width', 'height', 'control_hz', 'camera_id', 'task_instruction'):
            if metadata[key] != first[key]:
                raise ValueError(f'Incompatible {key}: {path}')
        if metadata.get('test_only', False) != first.get('test_only', False):
            raise ValueError('Do not mix test fixtures and real demonstrations')
        episodes.append((path, metadata))
    if not episodes or not any(meta['success'] is True for _, meta in episodes):
        raise ValueError('Need at least one valid, human-labelled successful episode')
    info = dict(observation_domain='real', input_source='ros_real_teleop', rgb=True,
                joint_names=[*JOINT_NAMES, 'gripper_joint_2'], action_joint_names=list(JOINT_NAMES),
                width=first['width'], height=first['height'], control_hz=first['control_hz'],
                task_options=dict(task='pen_lift'), task_instruction=first['task_instruction'],
                camera_id=first['camera_id'], units='rad', success_label_source='human',
                simulated_physics_verified=False, command_publishers_created=0,
                test_only=first.get('test_only', False),
                alignment='latest fresh image/state received before command callback; host monotonic clock')
    writer = DemoWriter(output, info)
    try:
        for path, meta in episodes:
            with np.load(path, allow_pickle=False) as file:
                arrays = {k: file[k] for k in file.files if k != 'metadata'}
            writer.start({})
            writer.pending.attrs['label_source'] = 'human'
            writer.pending.attrs['source_episode'] = str(path.resolve())
            writer.pending.attrs['task_instruction'] = meta['task_instruction']
            for i in range(len(arrays['time'])):
                q, v = arrays['joint_pos'][i], arrays['joint_vel'][i]
                writer.append(dict(time=arrays['time'][i] - arrays['time'][0], actions=arrays['actions'][i],
                    obs=dict(joint_pos=np.r_[q, -q[5]], joint_vel=np.r_[v, -v[5]], wrist_rgb=arrays['rgb'][i]),
                    synchronization=dict(image_age=arrays['image_age'][i], state_age=arrays['state_age'][i])))
            writer.finish(meta['success'])
    finally:
        writer.close()
    print(f'Packed {len(episodes)} real episodes into {output}. Success labels are human reports.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    pack(args.input, args.output)


if __name__ == '__main__':
    main()
