"""Local JSON-line broker: fresh ROS observations and short guarded VLA chunks.

Runs in host ROS Python, never imports torch/Isaac packages. The inference
process owns stdin. EOF, stale feedback, and command competition stop the broker.
"""

import argparse
import json
import math
from pathlib import Path
import queue
import signal
import sys
import threading
import time

import numpy as np
import rclpy
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from commands import JOINT_NAMES
from deploy_ros import RobotIO
from real_common import bounded_chunk


class LiveIO(RobotIO):
    def __init__(self, config, directory):
        self.config, self.directory = config, directory
        super().__init__(config['joint_topic'], config['image_topic'])
        self.last = None
        self.publisher = None
        self.snapshot = None
        self.observation_id = 0
        self.sent = 0
        self.last_request = time.monotonic()
        self.motion_started = None

    def update(self, message):
        # The existing BC adapter checks receive age; VLA also checks source age.
        stamp = message.header.stamp.sec + message.header.stamp.nanosec*1e-9
        age = self.get_clock().now().nanoseconds*1e-9-stamp
        if not -.1 <= age <= .2:
            self.received = -math.inf
            return
        previous = self.received
        super().update(message)
        if self.received != previous:
            self.received -= max(0., age)

    def update_image(self, message):
        stamp = message.header.stamp.sec + message.header.stamp.nanosec*1e-9
        age = self.get_clock().now().nanoseconds*1e-9-stamp
        if not -.1 <= age <= .2:
            self.image_received = -math.inf
            return
        previous = self.image_received
        super().update_image(message)
        if self.image_received != previous:
            self.image_received -= max(0., age)

    def guard(self, ownership=True):
        now = time.monotonic()
        if max(now-self.received, now-self.image_received) > .2:
            raise RuntimeError('Joint/camera feedback stale or absent (>0.20 s)')
        if self.rgb.shape != (self.config['height'], self.config['width'], 3):
            raise RuntimeError('Camera resolution differs from training')
        if ownership:
            if self.count_publishers(self.config['command_topic']) != int(self.publisher is not None):
                raise RuntimeError('Another publisher owns the command topic; stop Leader TeleOp')
            if self.count_subscribers(self.config['command_topic']) != 1:
                raise RuntimeError('Expected exactly one Follower trajectory subscriber')
        if self.last is not None and np.max(np.abs(self.q-self.last)) > .15:
            raise RuntimeError('Tracking error exceeds 0.15 rad')
        if self.motion_started is not None and now-self.motion_started > self.config['seconds']:
            raise RuntimeError('Physical session time budget reached')

    def observe(self):
        deadline = time.monotonic()+5.
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.005)
            if max(time.monotonic()-self.received, time.monotonic()-self.image_received) <= .2:
                break
        self.guard(ownership=self.config['execute'])
        self.observation_id += 1
        now = time.monotonic()
        self.snapshot = dict(observation_id=self.observation_id, captured_monotonic=now,
                             joint_pos=self.q.copy(), consumed=False)
        path = self.directory/f'observation_{self.observation_id:04d}.npz'
        with path.open('xb') as file:
            np.savez_compressed(file, rgb=self.rgb, joint_pos=self.q, joint_vel=self.v,
                captured_monotonic=now, image_age=now-self.image_received, joint_age=now-self.received)
        return dict(observation=str(path), observation_id=self.observation_id,
                    command_publishers=self.count_publishers(self.config['command_topic']),
                    command_subscribers=self.count_subscribers(self.config['command_topic']))

    def execute_chunk(self, request):
        if not self.config['execute'] or self.config.get('test_only', True):
            raise RuntimeError('Physical commands are disabled for this session')
        snapshot = self.snapshot
        if (snapshot is None or snapshot['consumed']
                or request['observation_id'] != snapshot['observation_id']):
            raise RuntimeError('Missing, consumed, or mismatched observation')
        self.guard()
        if np.max(np.abs(self.q-snapshot['joint_pos'])) > .05:
            raise RuntimeError('Robot moved during inference; discard this action chunk')
        if self.last is None:
            if (np.max(np.abs(self.q-np.asarray(self.config['reference_start']))) > .10
                    or np.max(np.abs(self.v)) > .03):
                raise RuntimeError('Match the selected training start pose and stop before execution')
        raw = np.asarray(request['actions'], dtype=float)
        if len(raw) > 5:
            raise ValueError('Real execution accepts at most five targets per fresh observation')
        targets = bounded_chunk(raw, self.q, self.q if self.last is None else self.last,
                                self.config['bounds'], self.config['hz'], self.config['speed'],
                                self.config['gripper_speed'])
        # Validate the policy output BEFORE constructing any command publisher.
        if self.publisher is None:
            self.publisher = self.create_publisher(JointTrajectory, self.config['command_topic'], 1)
            deadline = time.monotonic()+.25
            while time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=.005)
        snapshot['consumed'] = True
        bounded = 0
        for raw_action, target in zip(raw, targets):
            rclpy.spin_once(self, timeout_sec=0.)
            self.guard()
            if time.monotonic()-snapshot['captured_monotonic'] > .75:
                raise RuntimeError('Action observation older than 0.75 s; stopping')
            message = JointTrajectory()
            message.joint_names = list(JOINT_NAMES)
            point = JointTrajectoryPoint()
            point.positions = target.tolist()
            duration_ns = round(1e9/self.config['hz'])
            point.time_from_start.sec, point.time_from_start.nanosec = divmod(duration_ns, 10**9)
            message.points = [point]
            self.publisher.publish(message)
            if self.motion_started is None:
                self.motion_started = time.monotonic()
            self.last = target.copy()
            self.sent += 1
            bounded += int(not np.allclose(target, raw_action, atol=1e-6))
            end = time.monotonic()+1/self.config['hz']
            while time.monotonic() < end:
                rclpy.spin_once(self, timeout_sec=.002)
                self.guard()
        return dict(commands_sent=self.sent, bounded_targets=bounded,
                    last_target_rad=self.last.tolist(), measured_rad=self.q.tolist())


def reply(**values):
    print('OMX_RPC '+json.dumps(values), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    directory = args.config.parent
    rclpy.init(args=[])
    node = LiveIO(config, directory)
    requests = queue.Queue()
    def read_requests():
        for line in sys.stdin:
            requests.put(line)
        requests.put(None)
    threading.Thread(target=read_requests, daemon=True).start()
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.002)
            if node.sent:
                node.guard()
                if time.monotonic()-node.last_request > 2.:
                    raise RuntimeError('Inference process timed out (>2 seconds without a request)')
            try:
                line = requests.get_nowait()
            except queue.Empty:
                continue
            if line is None:
                break
            node.last_request = time.monotonic()
            request = json.loads(line)
            if request['op'] == 'observe':
                reply(ok=True, **node.observe())
            elif request['op'] == 'act':
                reply(ok=True, **node.execute_chunk(request))
            elif request['op'] == 'close':
                reply(ok=True, commands_sent=node.sent)
                break
            else:
                raise ValueError('Unsupported broker request')
    except Exception as error:
        reply(ok=False, error=str(error), commands_sent=node.sent)
        raise
    finally:
        # Only one-tick points were sent. No home/open command on exit.
        (directory/'broker_result.json').write_text(json.dumps(dict(commands_sent=node.sent,
            physical_success_verified=False), indent=2))
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
