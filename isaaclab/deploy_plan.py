"""Infer a reviewable real-robot plan using Isaac Sim's Python (no Kit startup)."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from commands import JOINT_NAMES
from deploy_common import (validate_plan, check_start, validate_start_reference, calibrate_gripper,
                           select_start_reference)
from vision import make_policy_runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--observation', type=Path)
    parser.add_argument('--export_start', action='store_true',
                        help='Export the training start pose without using a camera observation')
    parser.add_argument('--reference_dataset', type=Path, required=True)
    parser.add_argument('--start_episode', help='Use this training episode start instead of the fixed-start mean')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--gripper_close_target', type=float,
                        help='Optional corrected minimum gripper angle [rad]; preserves predicted maximum opening')
    parser.add_argument('--gripper_close_threshold', type=float,
                        help='Hold close target whenever the raw prediction is <= this angle [rad]')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output filename')
    if not args.export_start and args.observation is None:
        parser.error('--observation is required unless --export_start is used')
    if args.gripper_close_threshold is not None and args.gripper_close_target is None:
        parser.error('--gripper_close_threshold requires --gripper_close_target')
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    if (checkpoint.get('test_only', True) or not checkpoint.get('episode_start_only')
            or checkpoint.get('schema') != 'omx-vision-chunk-bc-v1'):
        raise ValueError('Deployment currently supports verified initial-image chunk BC only')
    metadata = checkpoint['scene_metadata']
    ids = [metadata['joint_names'].index(name) for name in JOINT_NAMES]
    config = json.loads(args.checkpoint.with_name('config.json').read_text())
    reference = args.reference_dataset.resolve()
    selected = [(name, count) for path, name, count in config['training_episodes']
                if Path(path).resolve() == reference]
    if not selected:
        raise ValueError('Reference dataset is not part of this checkpoint training split')
    starts, actions = [], []
    with h5py.File(reference, 'r') as file:
        for name, count in selected:
            group = file[f'data/{name}']
            starts.append(group['obs/joint_pos'][0, ids])
            actions.append(group['actions'][:count])
    actions = np.concatenate(actions)
    reference_start = select_start_reference(starts, [name for name, _ in selected], args.start_episode)
    start_selection = dict(method='training_episode' if args.start_episode else 'fixed_start_mean',
                           episode=args.start_episode, training_episodes=[name for name, _ in selected],
                           training_start_ranges_rad=np.stack((np.min(starts, axis=0),
                                                               np.max(starts, axis=0)), axis=1).tolist())
    if args.export_start:
        reference = dict(schema='omx-deploy-start-v1', test_only=False,
                         joint_names=list(JOINT_NAMES), reference_start=reference_start.tolist(),
                         control_hz=metadata['control_hz'], width=metadata['width'], height=metadata['height'],
                         checkpoint=str(args.checkpoint.resolve()), reference_dataset=str(args.reference_dataset.resolve()),
                         start_selection=start_selection,
                         checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
        validate_start_reference(reference)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as file:
            json.dump(reference, file, indent=2)
        print(f'Start reference saved: {args.output}; pose [rad]: {reference_start.tolist()}')
        return
    with np.load(args.observation, allow_pickle=False) as obs:
        captured = json.loads(str(obs['metadata']))
        if captured['joint_names'] != metadata['joint_names']:
            raise ValueError('Observation joint order does not match checkpoint')
        q, v, rgb = obs['joint_pos'], obs['joint_vel'], obs['rgb']
        if not np.isfinite(q).all() or not np.isfinite(v).all():
            raise ValueError('Invalid measured joints')
        if rgb.shape != (metadata['height'], metadata['width'], 3):
            raise ValueError('Camera size differs from training; capture the training resolution')
        runner = make_policy_runner(checkpoint, args.device)
        targets = [q[ids] + runner.predict(rgb, q, v) for _ in range(checkpoint['chunk_size'])]
    plan = dict(schema='omx-deploy-plan-v1', test_only=False,
                joint_names=list(JOINT_NAMES), targets=np.asarray(targets).tolist(),
                observation_start=q[ids].tolist(), reference_start=reference_start.tolist(),
                reference_bounds=np.stack((actions.min(0), actions.max(0)), axis=1).tolist(),
                control_hz=metadata['control_hz'], capture=captured,
                checkpoint=str(args.checkpoint.resolve()),
                checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                reference_dataset=str(reference),
                start_selection=start_selection,
                observation_inputs=['initial_wrist_rgb', 'joint_pos', 'joint_vel'],
                online_visual_replanning=False, robot_deployment_validated=False)
    plan['training_observation_domain'] = metadata.get('observation_domain', 'simulation')
    plan['training_success_label_source'] = metadata.get('success_label_source', 'simulated_lift_metrics')
    try:
        validate_plan(plan)
        if args.gripper_close_target is not None:
            plan = calibrate_gripper(plan, args.gripper_close_target, args.gripper_close_threshold)
        plan['trajectory_check'] = 'passed'
    except ValueError as error:
        # Retain a diagnostic artifact; this schema is never executable.
        plan['schema'] = 'omx-deploy-rejected-v1'
        plan['trajectory_check'] = str(error)
    try:
        check_start(plan, plan['observation_start'])
        plan['start_check'] = 'passed'
    except ValueError as error:
        plan['start_check'] = str(error)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as file:
        json.dump(plan, file, indent=2)
    print(json.dumps({key: plan[key] for key in ('checkpoint', 'start_check', 'trajectory_check',
                                                'online_visual_replanning')}, indent=2))
    grip = np.asarray(plan['targets'])[:, 5]
    print(json.dumps(dict(gripper_min_rad=float(grip.min()), gripper_max_rad=float(grip.max()),
                          gripper_final_rad=float(grip[-1]),
                          gripper_calibration=plan.get('gripper_calibration')), indent=2))
    print(f'Plan saved: {args.output}. No robot command was sent.')


if __name__ == '__main__':
    main()
