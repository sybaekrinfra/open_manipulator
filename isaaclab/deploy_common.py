"""Shared validation for a single, initial-image BC deployment trajectory."""

import math
import numpy as np

from commands import JOINT_NAMES


def select_start_reference(starts, episode_names, start_episode=None, tolerance=.10):
    """Use a fixed-start mean, or an explicitly selected training episode's start."""
    starts = np.asarray(starts, dtype=float)
    if (starts.shape != (len(episode_names), 6) or not len(starts)
            or not np.isfinite(starts).all() or np.any(np.abs(starts) > 2 * np.pi)):
        raise ValueError('Invalid training start poses')
    if start_episode is not None:
        if start_episode not in episode_names:
            raise ValueError(f'--start_episode {start_episode!r} is not in this reference dataset\'s '
                             f'training split; choose from: {", ".join(episode_names)}')
        return starts[episode_names.index(start_episode)].copy()
    reference = np.mean(starts, axis=0)
    deviations = np.abs(starts - reference)
    if deviations.max() > tolerance:
        row, joint = np.unravel_index(np.argmax(deviations), deviations.shape)
        raise ValueError(
            f'Training episodes have inconsistent start poses: {episode_names[row]} '
            f'{JOINT_NAMES[joint]} differs from the mean by {deviations[row, joint]:.3f} rad '
            f'(limit {tolerance:.2f}). Choose an observed training start with '
            f'--start_episode <name>; available: {", ".join(episode_names)}. '
            'This selects an alignment reference; it does not establish policy performance.')
    return reference


def alignment_settled(current, velocity, goal, tolerance=.05):
    if not math.isfinite(tolerance) or not 0 < tolerance <= .10:
        raise ValueError('Alignment tolerance must be positive and <=0.10 rad')
    current, velocity, goal = (np.asarray(x, dtype=float) for x in (current, velocity, goal))
    if any(x.shape != (6,) or not np.isfinite(x).all() for x in (current, velocity, goal)):
        return False
    return bool(np.max(np.abs(current - goal)) <= tolerance and np.max(np.abs(velocity)) <= .03)


def validate_start_reference(reference):
    if (reference.get('schema') != 'omx-deploy-start-v1'
            or reference.get('test_only', True)
            or reference.get('joint_names') != list(JOINT_NAMES)):
        raise ValueError('Expected a verified checkpoint start reference')
    target = np.asarray(reference['reference_start'], dtype=float)
    hz = reference['control_hz']
    if (target.shape != (6,) or not np.isfinite(target).all()
            or np.any(np.abs(target) > 2 * np.pi)
            or not math.isfinite(hz) or not 0 < hz <= 100):
        raise ValueError('Invalid checkpoint start pose or control rate')
    return target


def alignment_targets(current, goal, hz=30., speed=.15, gripper_speed=.10):
    """Smooth joint-space transition with bounded peak velocity at both ends."""
    current, goal = np.asarray(current, dtype=float), np.asarray(goal, dtype=float)
    if (current.shape != (6,) or goal.shape != (6,)
            or not np.isfinite(current).all() or not np.isfinite(goal).all()
            or np.any(np.abs(current) > 2 * np.pi) or np.any(np.abs(goal) > 2 * np.pi)):
        raise ValueError('Invalid alignment joint positions')
    if (not all(math.isfinite(x) and x > 0 for x in (hz, speed, gripper_speed))
            or hz > 100 or speed > .30 or gripper_speed > .20):
        raise ValueError('Alignment requires Hz <=100, arm <=0.30 and gripper <=0.20 rad/s')
    # Smoothstep's peak derivative is 1.5, not 1.0.
    limits = np.asarray([speed] * 5 + [gripper_speed])
    duration = max(2., float(np.max(1.5 * np.abs(goal - current) / limits)))
    count = int(np.ceil(duration * hz))
    alpha = np.arange(1, count + 1, dtype=float) / count
    alpha = alpha * alpha * (3 - 2 * alpha)
    return current + alpha[:, None] * (goal - current)


def validate_plan(plan):
    if plan.get('schema') != 'omx-deploy-plan-v1' or plan.get('test_only', True):
        raise ValueError('Expected a verified BC deployment plan')
    if plan['joint_names'] != list(JOINT_NAMES):
        raise ValueError('Unexpected command joint order')
    targets = np.asarray(plan['targets'], dtype=float)
    start = np.asarray(plan['observation_start'], dtype=float)
    reference = np.asarray(plan['reference_start'], dtype=float)
    bounds = np.asarray(plan['reference_bounds'], dtype=float)
    if (targets.ndim != 2 or targets.shape[1] != 6 or not 1 <= len(targets) <= 4096
            or start.shape != (6,) or reference.shape != (6,) or bounds.shape != (6, 2)):
        raise ValueError('Malformed trajectory dimensions')
    if not all(np.isfinite(x).all() for x in (targets, start, reference, bounds)):
        raise ValueError('Non-finite trajectory')
    if (not math.isfinite(plan['control_hz']) or not 0 < plan['control_hz'] <= 100
            or np.any(bounds[:, 0] > bounds[:, 1]) or np.any(np.abs(targets) > 2 * np.pi)):
        raise ValueError('Invalid trajectory rate or joint bounds')
    return targets


def check_start(plan, current, tolerance=.10):
    current = np.asarray(current, dtype=float)
    if current.shape != (6,) or not np.isfinite(current).all():
        raise ValueError('Invalid measured start')
    for key in ('reference_start', 'observation_start'):
        error = float(np.max(np.abs(current - np.asarray(plan[key]))))
        if error > tolerance:
            raise ValueError(f'Start differs from {key} by {error:.3f} rad (limit {tolerance})')


def calibrate_gripper(plan, close_target, close_threshold=None):
    """Map the predicted grip endpoints to an explicitly selected close angle.

    Smaller angles close this task's gripper. Preserve the largest predicted
    opening and the arm path; retiming still runs after this transformation.
    This corrects position targets, not gripping force or contact detection.
    """
    targets = validate_plan(plan).copy()
    if plan.get('gripper_calibration') is not None:
        raise ValueError('Gripper calibration has already been applied')
    if not math.isfinite(close_target):
        raise ValueError('Gripper close target must be finite')
    closed, opened = float(targets[:, 5].min()), float(targets[:, 5].max())
    lower, upper = np.asarray(plan['reference_bounds'], dtype=float)[5]
    if not lower <= close_target <= upper:
        raise ValueError('Gripper close target must stay within demonstration bounds')
    if not 0 <= closed - close_target <= .15:
        raise ValueError('Gripper calibration must close further by at most 0.15 rad')
    if opened - closed < .05:
        raise ValueError('Predicted gripper opening span is too small to calibrate')
    anchor = closed
    if close_threshold is not None:
        if (not math.isfinite(close_threshold) or not closed <= close_threshold < opened
                or not 0 <= close_threshold - close_target <= .15):
            raise ValueError('Close threshold must be between predicted endpoints and at most 0.15 rad above target')
        anchor = close_threshold
    original_final = float(targets[-1, 5])
    targets[:, 5] = close_target + np.maximum(0., targets[:, 5] - anchor) * (
        (opened - close_target) / (opened - anchor))
    result = dict(plan, targets=targets.tolist(), gripper_calibration=dict(
        method='predicted_close_plateau' if close_threshold is not None else 'predicted_endpoints',
        close_threshold_rad=close_threshold, raw_min_rad=closed, raw_max_rad=opened,
        raw_final_rad=original_final, close_target_rad=float(close_target),
        corrected_final_rad=float(targets[-1, 5]), physical_grasp_verified=False))
    validate_plan(result)
    return result


def execution_targets(plan, speed=.30, gripper_speed=.20, timing='smooth_start', current=None):
    """Join the measured start smoothly, then uniformly retime the learned path.

    The initial pose gap does not represent the learned path's velocity. Keeping
    its slowdown separate avoids stretching every later phase by that one gap.
    Return resampled targets and the effective duration / original duration.
    """
    targets = validate_plan(plan)
    if (not all(math.isfinite(x) and x > 0 for x in (speed, gripper_speed))
            or speed > 1.2 or gripper_speed > .8):
        raise ValueError('Speeds must be positive, arm <=1.2 and gripper <=0.8 rad/s')
    bounds = np.asarray(plan['reference_bounds'])
    if np.any(targets < bounds[:, 0] - .10) or np.any(targets > bounds[:, 1] + .10):
        raise ValueError('Predicted target exceeds demonstration joint envelope')
    if timing not in ('smooth_start', 'global'):
        raise ValueError('Unknown trajectory timing mode')
    start = np.asarray(plan['observation_start'] if current is None else current, dtype=float)
    if start.shape != (6,) or not np.isfinite(start).all() or np.any(np.abs(start) > 2 * np.pi):
        raise ValueError('Invalid measured trajectory start')
    hz = plan['control_hz']
    caps = np.array([speed] * 5 + [gripper_speed])

    def uniform(source):
        intervals = len(source) - 1
        rates = np.max(np.abs(np.diff(source, axis=0)), axis=0) * hz
        factor = max(1., float(np.max(rates / caps)))
        sample_times = np.arange(1, int(np.ceil(intervals * factor)) + 1) / factor
        return np.column_stack([np.interp(sample_times, np.arange(len(source)), source[:, j])
                                for j in range(6)])

    if timing == 'global':
        slowed = uniform(np.vstack((start, targets)))
    else:
        # Smoothstep has a peak derivative of 1.5 and zero endpoint velocity.
        duration = max(1 / hz, float(np.max(1.5 * np.abs(targets[0] - start) / caps)))
        count = int(np.ceil(duration * hz))
        alpha = np.arange(1, count + 1, dtype=float) / count
        alpha = alpha * alpha * (3 - 2 * alpha)
        prefix = start + alpha[:, None] * (targets[0] - start)
        # The remainder retains all six joints' relative learned phase timing.
        slowed = np.vstack((prefix, uniform(targets))) if len(targets) > 1 else prefix
    return slowed, len(slowed) / len(targets)
