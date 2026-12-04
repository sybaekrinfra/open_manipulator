"""Read-only SmolVLA action-chunk probe on a held-out LeRobot observation."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from policy_io import BASE_MODEL, BASE_REVISION, BACKBONE_REVISION, load_bundle, load_policy


def main():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--frame', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error('Choose a new report filename')
    manifest = load_bundle(args.bundle)
    torch.manual_seed(args.seed)
    dataset = LeRobotDataset(repo_id=f'local/{args.bundle.name}_validation', root=args.bundle/'validation')
    if not 0 <= args.frame < len(dataset):
        parser.error('frame index is outside the validation dataset')
    frame = dataset[args.frame]
    policy, pre, post = load_policy(args.bundle, args.device, args.checkpoint)
    batch = pre(frame)
    start = time.perf_counter()
    with torch.inference_mode():
        raw = policy.predict_action_chunk(batch)
        actions = post(raw).cpu().numpy()[0]
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    if actions.shape != (policy.config.chunk_size, 6) or not np.isfinite(actions).all():
        raise RuntimeError('Invalid action chunk shape or non-finite output')
    q = frame['observation.state'].cpu().numpy()
    report = dict(schema='omx-vla-probe-v1', base_model=BASE_MODEL, base_revision=BASE_REVISION,
        backbone_revision=BACKBONE_REVISION, checkpoint=str(args.checkpoint) if args.checkpoint else None,
        observation_domain=manifest['observation_domain'], split='validation', frame=args.frame,
        action_shape=list(actions.shape), inference_seconds=seconds, finite=True,
        first_target_rad=actions[0].tolist(), max_first_jump_rad=float(np.abs(actions[0]-q).max()),
        action_units='dataset radian normalization; hardware calibration unverified',
        robot_commands_sent=False, physical_success_verified=False,
        test_only=True if args.checkpoint is None else json.loads((args.checkpoint/'omx_policy.json').read_text())['test_only'],
        pretrained_only=args.checkpoint is None, purpose='model/data connection test, not a grasp evaluation')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('x') as file:
        json.dump(report, file, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
