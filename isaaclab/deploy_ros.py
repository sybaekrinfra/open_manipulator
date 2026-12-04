"""Capture USB wrist RGB/ROS joints, or validate/execute a saved BC trajectory."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState, Image
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from commands import JOINT_NAMES
from deploy_common import (validate_plan, check_start, execution_targets,
                           validate_start_reference, alignment_targets, alignment_settled)
from camera_images import image_rgb


def boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


class RobotIO(Node):
    def __init__(self, topic, image_topic=None):
        super().__init__('omx_bc_deploy')
        self.q = self.v = None
        self.received = -math.inf
        self.sub = self.create_subscription(JointState, topic, self.update, qos_profile_sensor_data)
        self.rgb = None
        self.image_received = -math.inf
        if image_topic:
            self.image_sub = self.create_subscription(Image, image_topic, self.update_image, qos_profile_sensor_data)

    def update_image(self, message):
        try:
            stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
            age = self.get_clock().now().nanoseconds * 1e-9 - stamp
            if not -.1 <= age <= .5:
                return
            self.rgb = image_rgb(message)
            self.image_received = time.monotonic()
        except ValueError as error:
            self.get_logger().warning(str(error), throttle_duration_sec=5.)

    def fresh_image(self, width, height):
        started = time.monotonic()
        while time.monotonic() - started < 5.:
            rclpy.spin_once(self, timeout_sec=.02)
            if self.image_received >= started:
                if self.rgb.shape != (height, width, 3):
                    raise ValueError(f'Image topic must publish training resolution {width}x{height}')
                return cv2.cvtColor(self.rgb, cv2.COLOR_RGB2BGR)
        raise RuntimeError('No fresh image on the ROS camera topic within 5 seconds')

    def update(self, message):
        if (len(set(message.name)) != len(message.name)
                or len(message.position) != len(message.name)
                or len(message.velocity) != len(message.name)):
            return
        lookup = {name: index for index, name in enumerate(message.name)}
        if not all(name in lookup for name in JOINT_NAMES):
            return
        ids = [lookup[name] for name in JOINT_NAMES]
        q, v = np.asarray(message.position)[ids], np.asarray(message.velocity)[ids]
        if np.isfinite(q).all() and np.isfinite(v).all():
            self.q, self.v, self.received = q, v, time.monotonic()

    def fresh(self, deadline=5.):
        end = time.monotonic() + deadline
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=.02)
            if time.monotonic() - self.received < .25:
                return
        raise RuntimeError('No fresh, complete finite /joint_states (including velocities)')


def capture(args, node, reference=None):
    if args.output.exists():
        raise FileExistsError('Choose a new observation filename')
    camera = None
    try:
        if getattr(args, 'image_topic', None):
            image = node.fresh_image(args.width, args.height)
        else:
            camera = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            for _ in range(5):
                ok, image = camera.read()
                if not ok:
                    raise RuntimeError('USB camera returned no frame')
        node.fresh()
        if reference is not None:
            if not alignment_settled(node.q, node.v, reference, getattr(args, 'align_tolerance', .05)):
                raise RuntimeError('Robot moved away from the aligned start before capture; recapture refused')
        stamp = time.monotonic()
        if image.shape != (args.height, args.width, 3):
            raise ValueError('Camera did not accept requested resolution')
        metadata = dict(joint_names=list(JOINT_NAMES) + ['gripper_joint_2'],
                        camera=args.camera, joint_topic=args.joint_topic,
                        image_topic=getattr(args, 'image_topic', None),
                        captured_monotonic=stamp, boot_id=boot_id(),
                        captured_utc=datetime.now(timezone.utc).isoformat(),
                        gripper_joint_2='synthesized: -gripper_joint_1',
                        domain_id=__import__('os').environ.get('ROS_DOMAIN_ID'))
        q, v = np.r_[node.q, -node.q[5]], np.r_[node.v, -node.v[5]]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('xb') as file:
            np.savez_compressed(file, rgb=cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                                joint_pos=q, joint_vel=v, metadata=json.dumps(metadata))
        cv2.imwrite(str(args.output.with_suffix('.jpg')), image)
        print(json.dumps({'observation': str(args.output), 'joint_pos': q.tolist(),
                          'image_shape': image.shape, 'commands_sent': 0}, indent=2))
    finally:
        if camera is not None:
            camera.release()


def execute(args, node):
    plan = json.loads(args.plan.read_text())
    try:
        validate_plan(plan)
    except ValueError as error:
        if args.execute:
            raise
        print(json.dumps({'execute': False, 'blockers': [str(error),
                          plan.get('start_check'), plan.get('trajectory_check')]}, indent=2))
        return
    node.fresh()
    # Dry-run never constructs a publisher, even if these checks fail.
    checks = []
    try:
        check_start(plan, node.q)
    except ValueError as error:
        checks.append(str(error))
    targets, factor = [], None
    timing = getattr(args, 'timing', 'smooth_start')
    if not checks:
        try:
            targets, factor = execution_targets(plan, args.speed, args.gripper_speed,
                                                timing=timing, current=node.q)
        except ValueError as error:
            checks.append(str(error))
    age = time.monotonic() - plan['capture']['captured_monotonic']
    if plan['capture']['boot_id'] != boot_id() or not 0 <= age <= 120:
        checks.append('Observation is from another boot or older than 120 seconds; recapture/reinfer')
    if node.count_publishers(args.command_topic):
        checks.append('Another publisher owns the command topic; stop teleoperation first')
    if node.count_subscribers(args.command_topic) != 1:
        checks.append('Expected exactly one trajectory subscriber')
    grip = np.asarray(plan['targets'])[:, 5]
    print(json.dumps(dict(execute=args.execute, blockers=checks, timing_mode=timing,
                          global_slowdown=factor if timing == 'global' else None,
                          effective_duration_scale=factor,
                          duration_seconds=len(targets) / plan['control_hz'] if factor is not None else None,
                          first_target_error_rad=float(np.max(np.abs(np.asarray(plan['targets'][0]) - node.q))),
                          gripper_min_rad=float(grip.min()), gripper_max_rad=float(grip.max()),
                          gripper_final_rad=float(grip[-1]),
                          gripper_calibration=plan.get('gripper_calibration'),
                          command_topic=args.command_topic), indent=2), flush=True)
    if not args.execute:
        return
    if checks:
        raise RuntimeError('Live execution refused: resolve the reported blockers')
    stream_targets(node, targets, plan['control_hz'], args.command_topic)
    print(json.dumps(dict(gripper_final_command_rad=float(targets[-1, 5]),
                          gripper_latest_measured_rad=float(node.q[5]),
                          gripper_feedback_age_seconds=time.monotonic() - node.received,
                          physical_grasp_verified=False), indent=2), flush=True)
    print('Trajectory complete. Physical lift success requires observation; no success label inferred.')


def stream_targets(node, targets, hz, command_topic, settle_target=None, settle_tolerance=.05,
                   settle_timeout=15.):
    """Stream bounded targets and optionally wait for a settled measured pose."""
    if not math.isfinite(settle_timeout) or not 1 <= settle_timeout <= 60:
        raise ValueError('Settle timeout must be finite and between 1 and 60 seconds')
    publisher = node.create_publisher(JointTrajectory, command_topic, 1)
    last = node.q.copy()
    sent_any = False

    def publish(target, duration):
        message = JointTrajectory()
        message.joint_names = list(JOINT_NAMES)
        point = JointTrajectoryPoint()
        point.positions = np.asarray(target, dtype=float).tolist()
        point.time_from_start.sec = int(duration)
        point.time_from_start.nanosec = int((duration % 1) * 1e9)
        message.points = [point]
        publisher.publish(message)

    def guard():
        rclpy.spin_once(node, timeout_sec=0.)
        if time.monotonic() - node.received > .25:
            raise RuntimeError('Joint feedback stale; stopping trajectory')
        if np.max(np.abs(node.q - last)) > .20:
            raise RuntimeError('Tracking error exceeds 0.20 rad; stopping trajectory')
        if node.count_publishers(command_topic) != 1:
            raise RuntimeError('Competing trajectory publisher detected')
        if node.count_subscribers(command_topic) != 1:
            raise RuntimeError('Trajectory subscriber disappeared or is ambiguous')

    def wait_tick(tick):
        while time.monotonic() - tick < 1 / hz:
            rclpy.spin_once(node, timeout_sec=.002)

    # Do not queue a complete trajectory: a stale state or interrupt stops progress.
    try:
        # Let DDS discover this publisher before checking exclusive ownership.
        discovery_deadline = time.monotonic() + .25
        while time.monotonic() < discovery_deadline:
            rclpy.spin_once(node, timeout_sec=.01)
        motion_started = time.monotonic()
        for index, target in enumerate(targets):
            tick = time.monotonic()
            guard()
            publish(target, 1 / hz)
            sent_any = True
            last = target
            if index % max(1, round(hz * 2)) == 0:
                label = 'start alignment' if settle_target is not None else 'policy'
                print(f'[MOTION] {label}: {index + 1}/{len(targets)} targets, '
                      f'elapsed={time.monotonic() - motion_started:.1f}s, '
                      f'nominal_duration={len(targets) / hz:.1f}s', flush=True)
            wait_tick(tick)
        if settle_target is not None:
            # The final point is already queued. Re-sending it every tick
            # replaces JTC's trajectory and can repeatedly restart interpolation
            # from measured state (interpolate_from_desired_state=false).
            # Let that final trajectory finish while keeping all feedback guards.
            print('[ALIGN] Final target sent; monitoring feedback without replacing the trajectory.', flush=True)
            settled_since = None
            settle_started = time.monotonic()
            deadline = settle_started + settle_timeout
            next_log = settle_started
            while True:
                tick = time.monotonic()
                guard()
                at_goal = alignment_settled(node.q, node.v, settle_target, settle_tolerance)
                if at_goal:
                    if settled_since is None:
                        settled_since = tick
                    if tick - settled_since >= .5:
                        print(f'[ALIGN] Settled after {tick - settle_started:.2f}s; '
                              f'max error={np.max(np.abs(node.q - settle_target)):.4f} rad', flush=True)
                        break
                else:
                    settled_since = None
                if tick >= next_log:
                    error = np.abs(node.q - settle_target)
                    worst = int(np.argmax(error))
                    print('[ALIGN] ' + json.dumps(dict(
                        settling_seconds=round(tick - settle_started, 2), timeout_seconds=settle_timeout,
                        worst_joint=JOINT_NAMES[worst], max_error_rad=float(error[worst]),
                        errors_rad=error.tolist(), measured_rad=node.q.tolist(),
                        max_velocity_rad_s=float(np.max(np.abs(node.v))), tolerance_rad=settle_tolerance)), flush=True)
                    next_log = tick + 1.
                if tick >= deadline:
                    error = np.abs(node.q - settle_target)
                    worst = int(np.argmax(error))
                    raise RuntimeError(f'Start alignment did not settle within {settle_timeout:g} seconds; capture cancelled. '
                                       f'{JOINT_NAMES[worst]} error={error[worst]:.4f} rad '
                                       f'(limit={settle_tolerance:.4f}), max velocity='
                                       f'{np.max(np.abs(node.v)):.4f} rad/s (limit=0.0300)')
                wait_tick(tick)
    finally:
        # Best-effort hold of the last bounded target; never send home/open.
        try:
            if sent_any:
                publish(last, .10)
        finally:
            node.destroy_publisher(publisher)


def prepare(args, node):
    """Align to the checkpoint's start, verify settling, then capture a NEW image."""
    if args.output.exists() or args.output.with_suffix('.jpg').exists():
        raise FileExistsError('Choose a new observation filename before moving the robot')
    reference = json.loads(args.start_reference.read_text())
    goal = validate_start_reference(reference)
    tolerance = getattr(args, 'align_tolerance', .05)
    settle_timeout = getattr(args, 'align_settle_timeout', 15.)
    if not math.isfinite(settle_timeout) or not 1 <= settle_timeout <= 60:
        raise ValueError('align_settle_timeout must be finite and between 1 and 60 seconds')
    alignment_settled(goal, np.zeros(6), goal, tolerance)  # validate before any motion
    node.fresh()
    targets = alignment_targets(node.q, goal, reference['control_hz'],
                                args.align_speed, args.align_gripper_speed)
    blockers = []
    if node.count_publishers(args.command_topic):
        blockers.append('Another publisher owns the command topic; stop teleoperation first')
    if node.count_subscribers(args.command_topic) != 1:
        blockers.append('Expected exactly one trajectory subscriber')
    if np.max(np.abs(node.v)) > .05:
        blockers.append('Robot is moving; stop the current motion first')
    print(json.dumps(dict(mode='prepare', execute=args.execute, blockers=blockers,
                          current_rad=node.q.tolist(), target_rad=goal.tolist(),
                          duration_seconds=len(targets) / reference['control_hz'],
                          align_tolerance_rad=tolerance,
                          align_settle_timeout_seconds=settle_timeout,
                          command_topic=args.command_topic), indent=2), flush=True)
    if not args.execute:
        print('Alignment dry-run only. No publisher or camera observation was created.')
        return False
    if blockers:
        raise RuntimeError('Start alignment refused: resolve the reported blockers')
    # Check the camera and output location before sending any motor commands.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if getattr(args, 'image_topic', None):
        node.fresh_image(reference['width'], reference['height'])
    else:
        probe = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
        try:
            probe.set(cv2.CAP_PROP_FRAME_WIDTH, reference['width'])
            probe.set(cv2.CAP_PROP_FRAME_HEIGHT, reference['height'])
            ok, image = probe.read()
            if not ok or image.shape != (reference['height'], reference['width'], 3):
                raise RuntimeError('Camera unavailable or resolution mismatch; alignment cancelled')
        finally:
            probe.release()
    node.fresh()
    if np.max(np.abs(node.v)) > .05:
        raise RuntimeError('Robot started moving during camera preflight; alignment cancelled')
    targets = alignment_targets(node.q, goal, reference['control_hz'], args.align_speed, args.align_gripper_speed)
    stream_targets(node, targets, reference['control_hz'], args.command_topic,
                   settle_target=goal, settle_tolerance=tolerance, settle_timeout=settle_timeout)
    args.width, args.height = reference['width'], reference['height']
    capture(args, node, reference=goal)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--joint_topic', default='/joint_states')
    sub = parser.add_subparsers(dest='mode', required=True)
    cap = sub.add_parser('capture')
    cap.add_argument('--camera', default='/dev/video0')
    cap.add_argument('--image_topic', help='Use this ROS RGB topic instead of opening the USB device')
    cap.add_argument('--width', type=int, default=320)
    cap.add_argument('--height', type=int, default=240)
    cap.add_argument('--output', type=Path, required=True)
    run = sub.add_parser('run')
    run.add_argument('--plan', type=Path, required=True)
    run.add_argument('--command_topic', default='/leader/joint_trajectory')
    run.add_argument('--speed', type=float, default=.30)
    run.add_argument('--gripper_speed', type=float, default=.20)
    run.add_argument('--timing', choices=('smooth_start', 'global'), default='smooth_start',
                     help='Separate the initial pose gap from learned-path timing (default), or use legacy global slowdown')
    run.add_argument('--execute', action='store_true', help='Publish to the physical follower')
    prep = sub.add_parser('prepare', help='Align the start pose, settle, then capture a fresh observation')
    prep.add_argument('--start_reference', type=Path, required=True)
    prep.add_argument('--output', type=Path, required=True)
    prep.add_argument('--camera', default='/dev/video0')
    prep.add_argument('--image_topic')
    prep.add_argument('--command_topic', default='/leader/joint_trajectory')
    prep.add_argument('--align_speed', type=float, default=.15)
    prep.add_argument('--align_gripper_speed', type=float, default=.10)
    prep.add_argument('--align_tolerance', type=float, default=.05)
    prep.add_argument('--align_settle_timeout', type=float, default=15.)
    prep.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    rclpy.init(args=[])
    node = RobotIO(args.joint_topic, getattr(args, 'image_topic', None))
    try:
        if args.mode == 'capture':
            capture(args, node)
        elif args.mode == 'prepare':
            prepare(args, node)
        else:
            execute(args, node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
