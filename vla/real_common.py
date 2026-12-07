"""OMX VLA deployment contracts shared by the ROS and inference processes."""

import math
from pathlib import Path

import numpy as np
from commands import JOINT_NAMES


def validate_real_checkpoint(manifest, metadata, execute=False):
    if (manifest.get('observation_domain') != 'real'
            or metadata.get('observation_domain') != 'real'
            or metadata.get('schema') != 'omx-smolvla-v1'
            or metadata.get('joint_names') != list(JOINT_NAMES)
            or metadata.get('action_units') != 'rad'
            or metadata.get('action_semantics') != 'absolute_joint_position'
            or metadata.get('bundle_source_sha256') != manifest.get('source_sha256')
            or metadata.get('train_episodes') != manifest['splits']['train']
            or metadata.get('validation_episodes') != manifest['splits']['validation']):
        raise ValueError('Expected a matching real-data OMX SmolVLA checkpoint and bundle')
    if execute and (metadata.get('test_only', True) or metadata.get('step', 0) < 1000):
        raise ValueError('Physical execution refuses base/connection-test checkpoints; collect and train first')


def training_reference(bundle, manifest, episode):
    """Read the converted TRAIN split only, without loading images or the model."""
    import pyarrow.parquet as pq
    names = [row['source_episode'] for row in manifest['splits']['train']]
    episode = episode or (names[0] if names else None)
    if episode not in names:
        raise ValueError(f'Choose --start_episode from the training split: {names}')
    columns = ('episode_index', 'frame_index', 'observation.state', 'action')
    files = sorted((Path(bundle)/'train/data').rglob('*.parquet'))
    if not files:
        raise ValueError('Training parquet files are missing')
    records = [row for path in files for row in pq.read_table(path, columns=list(columns)).to_pylist()]
    records.sort(key=lambda row: (row['episode_index'], row['frame_index']))
    q = np.asarray([row['observation.state'] for row in records], dtype=float)
    a = np.asarray([row['action'] for row in records], dtype=float)
    selected = [row for row in records if row['episode_index'] == names.index(episode)]
    if not selected or q.ndim != 2 or q.shape != a.shape or q.shape[1] != 6:
        raise ValueError('Malformed training reference')
    if not np.isfinite(q).all() or not np.isfinite(a).all():
        raise ValueError('Non-finite training positions')
    values = np.concatenate((q, a))
    bounds = np.column_stack((values.min(axis=0), values.max(axis=0)))
    # Small observation/command tolerance; this is not a collision model.
    bounds[:, 0] = np.maximum(-2*np.pi, bounds[:, 0]-.05)
    bounds[:, 1] = np.minimum(2*np.pi, bounds[:, 1]+.05)
    # Opening the gripper a little wider than any demo is harmless; only the open side is relaxed.
    # The closed side (squeeze) keeps the strict limit.
    bounds[5, 1] += .15
    return dict(start_episode=episode, reference_start=selected[0]['observation.state'],
                bounds=bounds.tolist())


def bounded_chunk(actions, current, last, bounds, hz, speed, gripper_speed):
    actions, current, last, bounds = (np.asarray(x, dtype=float) for x in (actions, current, last, bounds))
    if (actions.ndim != 2 or actions.shape[1] != 6 or not 1 <= len(actions) <= 50
            or current.shape != (6,) or last.shape != (6,) or bounds.shape != (6, 2)
            or not all(np.isfinite(x).all() for x in (actions, current, last, bounds))
            or np.any(bounds[:, 0] > bounds[:, 1])):
        raise ValueError('Malformed/non-finite VLA action chunk or joint state')
    if (not all(math.isfinite(x) and x > 0 for x in (hz, speed, gripper_speed))
            or hz > 60 or speed > .30 or gripper_speed > .20):
        raise ValueError('Real VLA limits: Hz <=60, arm <=0.30, gripper <=0.20 rad/s')
    if (np.any(current < bounds[:, 0]) or np.any(current > bounds[:, 1])
            or np.any(actions < bounds[:, 0]) or np.any(actions > bounds[:, 1])):
        raise ValueError('Position outside training envelope; refusing to hide it by clipping')
    delta = np.asarray([speed]*5+[gripper_speed])/hz
    output = []
    for action in actions:
        last = np.clip(action, last-delta, last+delta)
        output.append(last.copy())
    return np.asarray(output)


def validate_sim_report(report, checkpoint, start_episode=None):
    if (report.get('schema') != 'omx-vla-sim-v1' or report.get('test_only', True)
            or report.get('pretrained_only', True) or report.get('steps', 0) < 30
            or report.get('robot_commands_sent') is not False
            or not report.get('checkpoint')
            or Path(report['checkpoint']).resolve() != Path(checkpoint).resolve()):
        raise ValueError('Run Isaac sim with this trained checkpoint first; provide its --sim_report')
    if start_episode is not None and report.get('start_episode') != start_episode:
        raise ValueError('Use the same observed training start in sim and real; run sim --training_start')
