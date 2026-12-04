"""Read-only ROS teleoperation recorder. No robot command publisher is created."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import signal
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectory

from camera_images import image_rgb
from commands import JOINT_NAMES, ordered_positions
from real_data import SCHEMA, validate_episode


class Recorder(Node):
    def __init__(self, args):
        super().__init__('omx_real_demonstration_recorder')
        self.args = args
        self.q = self.v = self.rgb = None
        self.state_time = self.image_time = self.command_time = -float('inf')
        self.samples = None
        self.invalid_reason = None
        self.last_sample = -float('inf')
        self.next_sample = -float('inf')
        self.last_warning = -float('inf')
        self.subscriptions_owned = [
            self.create_subscription(JointState, args.joint_topic, self.joints, qos_profile_sensor_data),
            self.create_subscription(Image, args.image_topic, self.image, qos_profile_sensor_data),
            self.create_subscription(JointTrajectory, args.command_topic, self.command, qos_profile_sensor_data)]

    def joints(self, msg):
        try:
            self.q = np.asarray(ordered_positions(msg.name, msg.position), dtype=np.float32)
            self.v = np.asarray(ordered_positions(msg.name, msg.velocity), dtype=np.float32)
            if not self.header_fresh(msg.header):
                raise ValueError('Stale joint source timestamp')
            self.state_time = time.monotonic()
        except (ValueError, KeyError):
            self.state_time = -float('inf')

    def header_fresh(self, header):
        stamp = header.stamp.sec + header.stamp.nanosec * 1e-9
        age = self.get_clock().now().nanoseconds * 1e-9 - stamp
        return -.1 <= age <= self.args.max_age

    def image(self, msg):
        try:
            if not self.header_fresh(msg.header):
                raise ValueError('Stale image source timestamp')
            rgb = image_rgb(msg)
            if rgb.shape != (self.args.height, self.args.width, 3):
                raise ValueError('Wrong image resolution')
            self.rgb, self.image_time = rgb, time.monotonic()
        except ValueError:
            self.image_time = -float('inf')

    def invalidate(self, reason):
        if self.samples is not None and self.invalid_reason is None:
            self.invalid_reason = reason
            print(f'RECORD INVALID: {reason}; finish/discard this episode before restarting.', flush=True)

    def command(self, msg):
        now = time.monotonic()
        try:
            if len(msg.points) != 1:
                raise ValueError('Only one immediate teleoperation point is supported')
            point = msg.points[0]
            if point.time_from_start.sec or point.time_from_start.nanosec:
                raise ValueError('Timed policy trajectories are not teleoperation demonstrations')
            stamp = msg.header.stamp
            if (stamp.sec or stamp.nanosec) and not self.header_fresh(msg.header):
                raise ValueError('Stale command source timestamp')
            action = np.asarray(ordered_positions(msg.joint_names, point.positions), dtype=np.float32)
            if np.max(np.abs(action)) > 2 * np.pi:
                raise ValueError('Command outside supported radian range')
        except (ValueError, KeyError) as error:
            self.invalidate(str(error))
            return
        self.command_time = now
        if self.samples is None or self.invalid_reason is not None:
            return
        if now < self.next_sample:
            return
        image_age, state_age = now - self.image_time, now - self.state_time
        if max(image_age, state_age) > self.args.max_age:
            self.invalidate('Image/joint observation is stale or missing')
            return
        if self.samples and now - self.last_sample > self.args.max_gap:
            self.invalidate('Command/sample gap exceeds limit')
            return
        self.samples.append(dict(time=now, joint_pos=self.q.copy(), joint_vel=self.v.copy(),
                                 actions=action, rgb=self.rgb.copy(), image_age=image_age, state_age=state_age))
        self.last_sample = now
        self.next_sample = now + 1 / self.args.hz if not np.isfinite(self.next_sample) else self.next_sample + 1 / self.args.hz
        if len(self.samples) >= self.args.max_samples:
            self.invalidate('Episode sample limit reached; split the demonstration into shorter episodes')

    def start(self):
        if self.samples is not None:
            print('Already recording; save or discard first.', flush=True)
            return
        now = time.monotonic()
        if max(now-self.state_time, now-self.image_time, now-self.command_time) > self.args.max_age:
            print('Not ready: need fresh real image, joints, and immediate leader commands.', flush=True)
            return
        if self.count_publishers(self.args.command_topic) != 1 or self.count_subscribers(self.args.command_topic) < 2:
            print('Need one teleoperation publisher and a follower subscriber in addition to this recorder.', flush=True)
            return
        self.samples, self.invalid_reason, self.last_sample = [], None, -float('inf')
        self.next_sample = -float('inf')
        print('RECORDING: approach -> grasp -> lift -> hold; s=human success, f=failure, d=discard.', flush=True)

    def finish(self, success):
        if self.samples is None:
            return
        samples, self.samples = self.samples, None
        if len(samples) < 2:
            print('Discarded episode with fewer than two samples.', flush=True)
            return
        arrays = {key: np.asarray([s[key] for s in samples]) for key in samples[0]}
        metadata = dict(schema=SCHEMA, observation_domain='real', joint_names=list(JOINT_NAMES), units='rad',
            width=self.args.width, height=self.args.height, control_hz=self.args.hz,
            camera_id=self.args.camera_id, task_instruction=self.args.task_instruction,
            max_age_seconds=self.args.max_age, max_gap_seconds=self.args.max_gap,
            valid=self.invalid_reason is None, invalid_reason=self.invalid_reason,
            success=success, label_source='human', command_publishers_created=0,
            test_only=getattr(self.args, 'test_only', False),
            command_label='observed trajectory message; hardware acceptance is not independently verified',
            joint_topic=self.args.joint_topic, image_topic=self.args.image_topic, command_topic=self.args.command_topic)
        try:
            validate_episode(arrays, metadata)
        except ValueError as error:
            metadata.update(valid=False, invalid_reason=str(error))
        path = self.args.output / datetime.now(timezone.utc).strftime('episode_%Y%m%dT%H%M%S_%f.npz')
        with path.open('xb') as file:
            np.savez_compressed(file, **arrays, metadata=json.dumps(metadata))
        print(f'Saved {path}; samples={len(samples)}, valid={metadata["valid"]}, human_success={success}', flush=True)


def review(path):
    with np.load(path, allow_pickle=False) as file:
        metadata = json.loads(str(file['metadata']))
        rgb, actions, times = file['rgb'], file['actions'], file['time']
    print(json.dumps(metadata, indent=2), flush=True)
    print('Read-only review: space=pause, r=restart, q/ESC=quit. No robot motion.', flush=True)
    i, paused = 0, False
    while True:
        frame = cv2.cvtColor(rgb[i], cv2.COLOR_RGB2BGR)
        cv2.putText(frame, f'REVIEW {i+1}/{len(rgb)} grip target {actions[i,5]:.3f}', (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, .40, (0, 255, 255), 1)
        cv2.imshow('OMX real demonstration', frame)
        duration = min(200, max(1, round(1000 * (times[min(i+1,len(times)-1)] - times[i]))))
        key = cv2.waitKey(30 if paused else duration) & 255
        if cv2.getWindowProperty('OMX real demonstration', cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (27, ord('q')):
            break
        if key == ord(' '):
            paused = not paused
        if key == ord('r'):
            i = 0
        elif not paused and i < len(rgb)-1:
            i += 1
        else:
            paused = True
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--joint_topic', default='/joint_states')
    parser.add_argument('--image_topic', default='/wrist_camera/image_raw')
    parser.add_argument('--command_topic', default='/leader/joint_trajectory')
    parser.add_argument('--camera_id', default='omx_wrist_video0')
    parser.add_argument('--task_instruction', default='Pick up the pen and hold it above the table.')
    parser.add_argument('--width', type=int, default=320)
    parser.add_argument('--height', type=int, default=240)
    parser.add_argument('--hz', type=float, default=30.)
    parser.add_argument('--max_age', type=float, default=.20)
    parser.add_argument('--max_gap', type=float, default=.25)
    parser.add_argument('--max_samples', type=int, default=1800)
    parser.add_argument('--no_display', action='store_true', help='Use terminal r/s/f/d/q followed by Enter')
    parser.add_argument('--check_seconds', type=float, default=0., help='Read-only readiness probe; no recording window')
    parser.add_argument('--test_only', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.review:
        review(args.review)
        return
    if args.output is None and not args.check_seconds:
        parser.error('--output is required for recording')
    if (not np.isfinite([args.hz, args.max_age, args.max_gap, args.check_seconds]).all()
            or min(args.width, args.height, args.hz, args.max_age, args.max_gap) <= 0
            or args.hz > 60 or args.max_age > .5 or args.max_gap > .5 or not 2 <= args.max_samples <= 4096):
        parser.error('Invalid dimensions/rate/age/gap/sample limit')
    if not 0 <= args.check_seconds <= 30:
        parser.error('check_seconds must be between 0 and 30')
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
    rclpy.init(args=[])
    node = Recorder(args)
    if args.check_seconds:
        try:
            end = time.monotonic() + args.check_seconds
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=.02)
            now = time.monotonic()
            ages = dict(image=now-node.image_time, joints=now-node.state_time, command=now-node.command_time)
            print(json.dumps(dict(ages_seconds={k:v if np.isfinite(v) else None for k,v in ages.items()},
                command_publishers=node.count_publishers(args.command_topic),
                command_subscribers_including_recorder=node.count_subscribers(args.command_topic),
                recorder_command_publishers_created=0,
                ready=max(ages.values()) <= args.max_age and node.count_publishers(args.command_topic) == 1
                      and node.count_subscribers(args.command_topic) >= 2), indent=2))
        finally:
            node.destroy_node()
            rclpy.shutdown()
        return
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    keys = queue.Queue()
    if args.no_display:
        def terminal():
            for line in sys.stdin:
                keys.put(line.strip())
        threading.Thread(target=terminal, daemon=True).start()
    print('READ-ONLY RECORDER: r=start, s=save human success, f=save failure, d=discard, q=quit.', flush=True)
    shown = False
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.005)
            if node.samples is not None and node.samples:
                if time.monotonic() - node.last_sample > args.max_gap:
                    node.invalidate('Command stream stopped')
                if node.count_publishers(args.command_topic) != 1:
                    node.invalidate('Teleoperation publisher disappeared or is ambiguous')
            key = ''
            if args.no_display:
                if not keys.empty():
                    key = keys.get()
            elif node.rgb is not None:
                if shown and cv2.getWindowProperty('OMX real demonstration', cv2.WND_PROP_VISIBLE) < 1:
                    break
                frame = cv2.cvtColor(node.rgb, cv2.COLOR_RGB2BGR)
                status = 'IDLE' if node.samples is None else ('INVALID' if node.invalid_reason else 'REC')
                count = len(node.samples) if node.samples is not None else 0
                cv2.putText(frame, f'{status} {count} | r:start s:success f:fail d:discard q:quit', (3, 18),
                            cv2.FONT_HERSHEY_SIMPLEX, .32, (0, 0, 255) if status != 'IDLE' else (0, 255, 0), 1)
                cv2.imshow('OMX real demonstration', frame)
                shown = True
                value = cv2.waitKey(1) & 255
                key = chr(value) if value < 128 else ''
            if key == 'r':
                node.start()
            elif key in ('s', 'f', 'u'):
                node.finish(True if key == 's' else False if key == 'f' else None)
            elif key == 'd':
                node.samples = None
                print('Discarded current episode.', flush=True)
            elif key in ('q', '\x1b'):
                break
    except KeyboardInterrupt:
        pass
    finally:
        node.finish(None)
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
