"""Generate physically verified pen-lift demonstrations using robot kinematics."""

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path

from isaaclab.app import AppLauncher
from task import add_task_arguments, task_metadata, LiftTracker

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--dataset', type=Path, required=True)
parser.add_argument('--episodes', type=int, default=8)
parser.add_argument('--usd', type=Path, default=Path(__file__).resolve().parents[1] /
                    'open_manipulator_description/urdf/omx_f/omx_f/omx_f.usda')
parser.add_argument('--control_hz', type=int, default=30)
parser.add_argument('--physics_hz', type=int, default=480)
parser.add_argument('--width', type=int, default=320)
parser.add_argument('--height', type=int, default=240)
parser.add_argument('--grasp_z', type=float, default=None,
                    help='Grasp TCP height; default 0.010 m for precision, 0.012 m otherwise')
parser.add_argument('--tcp_x', type=float, default=0.09)
parser.add_argument('--pitch', type=float, default=None,
                    help='Grasp wrist pitch; default 1.57 rad for precision, 1.3 otherwise')
parser.add_argument('--lift_pitch', type=float, default=None,
                    help='Optional wrist pitch for lift, allowing a vertical grasp with a reachable lift')
parser.add_argument('--audit_contacts', action='store_true')
add_task_arguments(parser)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.grasp_z is None:
    args.grasp_z = .010 if args.gripper_profile == 'precision' else .012
if args.pitch is None:
    args.pitch = 1.57 if args.gripper_profile == 'precision' else 1.3
if args.lift_pitch is None and args.gripper_profile == 'precision':
    args.lift_pitch = 1.3
args.task = 'pen_lift'
args.rgb = True
args.enable_cameras = True
if args.dataset.exists() or args.episodes <= 0:
    parser.error('Choose a new dataset filename and a positive episode count')
app = AppLauncher(args).app

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from commands import JOINT_NAMES
from dataset import DemoWriter, numpy_tree
from scene import make_world, asset_fingerprint, apply_action, step_world, observation, pen_metrics, reset_task


def tcp(q):
    transform = np.eye(4)
    offsets = [(-.01125, 0, .034), (0, 0, .0635), (.0415, 0, .11315), (.162, 0, 0), (.0287, 0, 0)]
    axes = [(0, 0, 1), (0, 1, 0), (0, 1, 0), (0, 1, 0), (1, 0, 0)]
    for offset, axis, angle in zip(offsets, axes, q):
        transform[:3, 3] += transform[:3, :3] @ offset
        transform[:3, :3] = transform[:3, :3] @ Rotation.from_rotvec(np.asarray(axis) * angle).as_matrix()
    return transform[:3, 3] + transform[:3, :3] @ [args.tcp_x, -.00165, 0]


def main():
    sim, scene, ids = make_world(args)
    audit = None
    if args.audit_contacts:
        from contact_audit import ContactAudit
        audit = ContactAudit()
        args.contact_auditor = audit
    baseline = numpy_tree(scene.get_state())
    robot = scene['robot']
    limits = robot.data.joint_pos_limits.torch[0, ids].cpu().numpy()
    metadata = {
        'control_hz': args.control_hz, 'physics_hz': args.physics_hz,
        'action_joint_names': list(JOINT_NAMES), 'joint_names': list(robot.joint_names),
        'usd': str(args.usd.expanduser().resolve()), 'rgb': True,
        'width': args.width, 'height': args.height, 'input_source': 'scripted',
        'quaternion_order': 'xyzw', 'action_units': 'rad', 'observation_alignment': 'before_action',
        'state_alignment': 'after_action', 'asset_overrides': 'omx_runtime_v1',
        'isaaclab_version': '3.0', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'asset_fingerprint': asset_fingerprint(args.usd), 'task_options': task_metadata(args),
        'pen_fingerprint': hashlib.sha256(args.pen_usd.expanduser().read_bytes()).hexdigest(),
        'scripted_expert': {'kind': 'kinematic_waypoints_v1', 'uses_privileged_pen_pose': True,
                            'grasp_z': args.grasp_z, 'tcp_x': args.tcp_x, 'pitch': args.pitch,
                            'lift_pitch': args.lift_pitch},
    }
    rng = np.random.default_rng(args.seed)
    writer = DemoWriter(args.dataset, metadata)
    successes = 0
    try:
        for episode in range(args.episodes):
            if audit:
                audit.reset()
            reset_task(sim, scene, baseline, args, rng)
            xy = scene['pen'].data.root_pose_w.torch[0, :2].cpu().numpy()
            initial = robot.data.joint_pos.torch[0, ids].cpu().numpy().copy()
            def ik(z, guess, pitch=None):
                desired_pitch = args.pitch if pitch is None else pitch
                def residual(q):
                    return np.r_[20 * (tcp(q) - [*xy, z]), q[1]+q[2]+q[3]-desired_pitch, q[4]]
                result = least_squares(residual, np.clip(guess, limits[:5, 0]+1e-5, limits[:5, 1]-1e-5),
                                       bounds=(limits[:5, 0]+1e-6, limits[:5, 1]-1e-6), max_nfev=300)
                if np.linalg.norm(result.fun) > .05:
                    raise RuntimeError(f'Unreachable scripted pose: {result.fun}')
                return result.x
            above = np.r_[ik(.09, initial[:5]), .55]
            grasp = np.r_[ik(args.grasp_z, above[:5]), .55]
            closed = grasp.copy(); closed[5] = 0.0
            lifted = np.r_[ik(.14, closed[:5], args.lift_pitch), 0.0]
            phases = [('approach', above, 60), ('descend', grasp, 75), ('close', closed, 45),
                      ('lift', lifted, 75), ('hold', lifted, 60)]
            writer.start(scene.get_state())
            tracker = LiftTracker(args.lift_height, args.hold_seconds)
            target = initial.copy()
            tick = 0
            max_height = -1.0
            try:
                for phase_index, (phase, goal, duration) in enumerate(phases):
                    origin = target.copy()
                    for t in range(duration):
                        if not app.is_running():
                            return
                        alpha = (t+1)/duration
                        alpha = alpha*alpha*(3-2*alpha)
                        desired = origin + alpha*(goal-origin)
                        target += np.clip(desired-target, -1.2/args.control_hz, 1.2/args.control_hz)
                        target = np.clip(target, limits[:, 0], limits[:, 1])
                        obs = numpy_tree(observation(scene, True))
                        apply_action(scene, target, ids)
                        if audit:
                            audit.begin_frame(tick)
                        step_world(sim, scene, args)
                        metrics = pen_metrics(scene)
                        if audit:
                            metrics['finger_overlap_m'] = np.array([
                                max(0.0, -(audit.current[f'{side}_min_separation_m'] or 0.0))
                                for side in ('left', 'right')], dtype=np.float32)
                            metrics['contact_separation_available'] = np.array([
                                audit.current[f'{side}_min_separation_m'] is not None
                                for side in ('left', 'right')])
                        tracker.update(float(metrics['clearance']), metrics['finger_forces'],
                                       float(metrics['vertical_speed']), 1/args.control_hz)
                        metrics['lift_success'] = np.asarray(tracker.achieved)
                        writer.append({'actions': target.copy(), 'obs': obs, 'states': scene.get_state(),
                                       'source_commands': target.copy(), 'time': np.asarray(tick/args.control_hz),
                                       'command_age': np.asarray(0.0), 'task': metrics,
                                       'expert_phase': np.asarray(phase_index, dtype=np.int32)})
                        tick += 1
                        max_height = max(max_height, float(metrics['clearance']))
                        if tracker.achieved:
                            break
                    print(f'[EXPERT] episode={episode} phase={phase} height={float(metrics["clearance"]):.4f} '
                          f'forces={metrics["finger_forces"]} success={tracker.achieved}', flush=True)
                    if tracker.achieved:
                        break
                writer.finish(success=tracker.achieved)
                successes += int(tracker.achieved)
                print(f'[EXPERT] episode={episode} max_height={max_height:.4f} success={tracker.achieved}', flush=True)
            except BaseException:
                writer.discard()
                raise
    finally:
        writer.close()
        print(f'[EXPERT] Verified successes={successes}/{args.episodes}; dataset={args.dataset}', flush=True)


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    app.close(exit_code=1)
    raise
else:
    app.close()
