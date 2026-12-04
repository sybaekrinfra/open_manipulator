"""Replay one recorded real demonstration on the real Follower. Preview unless --execute."""

import argparse
import json
from pathlib import Path

import numpy as np
import rclpy

from deploy_common import alignment_targets
from deploy_ros import RobotIO, stream_targets

HZ = 30.


def load(path, time_scale):
    """Return recorded commands resampled to HZ and slowed by time_scale."""
    with np.load(path) as data:
        meta = json.loads(str(data['metadata']))
        t, actions, measured = data['time'], data['actions'], data['joint_pos'][:, :6]
    if not (meta.get('valid') and meta.get('success')):
        raise ValueError('Replay only a valid episode that was saved as success')
    if actions.shape != (len(t), 6) or len(t) < 2 or not np.isfinite(actions).all() or np.any(np.diff(t) <= 0):
        raise ValueError('Malformed episode')
    t = (t - t[0]) * time_scale
    grid = np.arange(0., t[-1] + 1 / HZ, 1 / HZ)
    targets = np.column_stack([np.interp(grid, t, actions[:, j]) for j in range(6)])
    # Follower lag already present while recording (command vs. measured, arm only).
    lag = float(np.abs(actions[:, :5] - measured[:, :5]).max())
    return targets, lag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--time_scale', type=float, default=2., help='2 = half the recorded speed')
    parser.add_argument('--joint_topic', default='/joint_states')
    parser.add_argument('--command_topic', default='/leader/joint_trajectory')
    parser.add_argument('--execute', action='store_true', help='Move the real robot')
    args = parser.parse_args()
    if not 1. <= args.time_scale <= 5.:
        parser.error('time_scale must be 1..5')
    targets, lag = load(args.episode, args.time_scale)
    rclpy.init()
    node = RobotIO(args.joint_topic)
    try:
        node.fresh()
        align = alignment_targets(node.q, targets[0], HZ, .15, .10)
        blockers = []
        if node.count_publishers(args.command_topic):
            blockers.append('Stop Leader TeleOp: another publisher owns the command topic')
        if node.count_subscribers(args.command_topic) != 1:
            blockers.append('Need exactly one subscriber (Follower on, recorder off)')
        print(json.dumps(dict(
            execute=args.execute, blockers=blockers,
            current_rad=node.q.round(3).tolist(), start_rad=targets[0].round(3).tolist(),
            align_seconds=round(len(align) / HZ, 1), replay_seconds=round(len(targets) / HZ, 1),
            max_speed_rad_s=(np.abs(np.diff(targets, axis=0)).max(0) * HZ).round(2).tolist(),
            recorded_max_arm_lag_rad=round(lag, 3)), indent=2), flush=True)
        if not args.execute:
            print('Preview only. No command was sent.')
            return
        if blockers:
            raise SystemExit('Refused: resolve the blockers')
        stream_targets(node, align, HZ, args.command_topic, settle_target=targets[0], settle_tolerance=.10)
        input('At the start pose. Place the pen on its mark, move your hands away, then press Enter...')
        node.fresh()
        stream_targets(node, targets, HZ, args.command_topic)
        print('Replay finished. The gripper stays closed. Judge the lift yourself.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
