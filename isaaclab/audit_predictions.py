"""Compare uncorrected learned trajectories offline; never imports ROS or sends commands."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from commands import JOINT_NAMES
from vision import make_policy_runner


def predict(runner, checkpoint, rgb, q, v):
    runner.reset()
    ids = [checkpoint['scene_metadata']['joint_names'].index(name) for name in JOINT_NAMES]
    return np.asarray([q[ids] + runner.predict(rgb, q, v) for _ in range(checkpoint['chunk_size'])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', nargs='+', type=Path, required=True)
    parser.add_argument('--observations', nargs='*', type=Path, default=[])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; choose a new path')
    report = dict(robot_commands_sent=0, gripper_rule_correction=False, models=[])
    for path in args.checkpoints:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['schema'] != 'omx-vision-chunk-bc-v1' or not checkpoint.get('episode_start_only'):
            raise ValueError('Audit currently requires an initial-observation chunk checkpoint')
        config = json.loads(path.with_name('config.json').read_text())
        runner = make_policy_runner(checkpoint, args.device)
        model = dict(checkpoint=str(path), epoch=checkpoint['epoch'], validation=[], real_observations=[])
        for dataset, name, count in config['validation_episodes']:
            with h5py.File(dataset, 'r') as file:
                group = file[f'data/{name}']
                q, v, rgb = (group[f'obs/{key}'][0] for key in ('joint_pos', 'joint_vel', 'wrist_rgb'))
                expected = group['actions'][:count][np.minimum(np.arange(checkpoint['chunk_size']), count - 1)]
            targets = predict(runner, checkpoint, rgb, q, v)
            error = targets - expected
            closed = expected[:, 5] <= .01
            model['validation'].append(dict(episode=name, arm_mae_rad=float(np.abs(error[:, :5]).mean()),
                closed_gripper_mae_rad=float(np.abs(error[closed, 5]).mean()),
                closed_gripper_max_error_rad=float(np.abs(error[closed, 5]).max()),
                final_gripper_rad=float(targets[-1, 5]), closed_command_frames=int(closed.sum())))
        for observation in args.observations:
            with np.load(observation, allow_pickle=False) as obs:
                targets = predict(runner, checkpoint, obs['rgb'], obs['joint_pos'], obs['joint_vel'])
            model['real_observations'].append(dict(observation=str(observation),
                gripper_min_rad=float(targets[:, 5].min()), gripper_max_rad=float(targets[:, 5].max()),
                gripper_final_rad=float(targets[-1, 5]),
                final_60_gripper_mean_rad=float(targets[-60:, 5].mean()),
                targets=targets.tolist(), physical_lift_verified=False))
        report['models'].append(model)
        print(json.dumps({**model, 'real_observations': [
            {k: v for k, v in obs.items() if k != 'targets'} for obs in model['real_observations']]}, indent=2))
        del runner
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as file:
        json.dump(report, file, indent=2)


if __name__ == '__main__':
    main()
