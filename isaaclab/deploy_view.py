"""Show the physical follower and a shared USB wrist camera in RViz."""

import argparse
from datetime import datetime, timezone
import json
import os
import signal
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from commands import ordered_positions
from camera_images import image_rgb
from process_lifecycle import stop_process


def rviz_environment(directory):
    """Expose this checkout's visual meshes to RViz, without a host colcon build."""
    prefix = directory / 'rviz_resources'
    marker = prefix / 'share/ament_index/resource_index/packages/open_manipulator_description'
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    link = prefix / 'share/open_manipulator_description'
    if not link.exists():
        link.symlink_to(Path(__file__).resolve().parents[1] / 'open_manipulator_description', target_is_directory=True)
    env = os.environ.copy()
    env['AMENT_PREFIX_PATH'] = str(prefix.resolve()) + ':' + env.get('AMENT_PREFIX_PATH', '')
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--managed', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--camera', default='/dev/video0')
    parser.add_argument('--image_topic', default='/wrist_camera/image_raw')
    parser.add_argument('--width', type=int, default=320)
    parser.add_argument('--height', type=int, default=240)
    parser.add_argument('--fps', type=float, default=15.)
    parser.add_argument('--no_rviz', action='store_true', help='Publish the camera topic without launching RViz')
    parser.add_argument('--kit', action='store_true', help='Show the physical state in Isaac Sim Kit')
    parser.add_argument('--also_rviz', action='store_true')
    parser.add_argument('--ready_file', type=Path)
    parser.add_argument('--output_dir', type=Path, default=Path(__file__).parent / 'deployments' /
                        datetime.now(timezone.utc).strftime('view_%Y%m%dT%H%M%S_%f'))
    args = parser.parse_args()
    if args.managed and os.getpgrp() != os.getpid():
        parser.error('A managed viewer requires its own process group')
    if min(args.width, args.height, args.fps) <= 0 or args.fps > 60:
        parser.error('Choose positive dimensions and 0 < fps <=60')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rclpy.init(args=[])
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    node = Node(f'omx_deploy_camera_view_{os.getpid()}')
    camera = rviz = log = kit = kit_log = None
    state_file = Path(f'/dev/shm/omx_deploy_mirror_{os.getpid()}.npz')
    state = dict(q=None, rgb=None, q_time=-float('inf'), image_time=-float('inf'))
    ready = False
    existing_image = [False]
    try:
        if args.kit:
            def receive_joints(message):
                try:
                    state['q'] = np.asarray(ordered_positions(message.name, message.position), dtype=np.float32)
                    state['q_time'] = time.monotonic()
                except (KeyError, ValueError):
                    pass
            joint_subscription = node.create_subscription(JointState, '/joint_states', receive_joints,
                                                         qos_profile_sensor_data)
        discovery_end = time.monotonic() + .5
        while time.monotonic() < discovery_end:
            rclpy.spin_once(node, timeout_sec=.02)
        if node.count_publishers(args.image_topic):
            def receive(message):
                age = node.get_clock().now().nanoseconds * 1e-9 - (
                    message.header.stamp.sec + message.header.stamp.nanosec * 1e-9)
                if -.1 <= age <= .5 and (message.width, message.height) == (args.width, args.height):
                    try:
                        state['rgb'] = image_rgb(message)
                        state['image_time'] = time.monotonic()
                        existing_image[0] = True
                    except ValueError:
                        pass
            subscription = node.create_subscription(Image, args.image_topic, receive, qos_profile_sensor_data)
            publisher = None
            node.get_logger().info(f'Reusing camera topic {args.image_topic}; USB device will not be opened')
        else:
            camera = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            camera.set(cv2.CAP_PROP_FPS, args.fps)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            publisher = node.create_publisher(Image, args.image_topic, qos_profile_sensor_data)
        if not args.no_rviz and (not args.kit or args.also_rviz):
            config = Path(__file__).with_name('deploy.rviz')
            log = (args.output_dir / 'rviz.log').open('w')
            rviz = subprocess.Popen(['ros2', 'run', 'rviz2', 'rviz2', '-d', str(config),
                                     '--ros-args', '-r', f'/wrist_camera/image_raw:={args.image_topic}'],
                                    env=rviz_environment(args.output_dir), stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=not args.managed)
        kit_ready = args.output_dir / 'kit_ready.json'
        if args.kit:
            kit_log = (args.output_dir / 'kit.log').open('w')
            kit = subprocess.Popen([str(Path(__file__).with_name('run.sh')), 'deploy-mirror',
                                    '--viz', 'kit', '--state_file', str(state_file),
                                    '--ready_file', str(kit_ready)], stdout=kit_log, stderr=subprocess.STDOUT,
                                    start_new_session=not args.managed)
        started = time.monotonic()
        print(f'Camera: {args.image_topic}; RViz log: {args.output_dir / "rviz.log"}', flush=True)
        while rclpy.ok():
            tick = time.monotonic()
            if rviz is not None and rviz.poll() is not None:
                if rviz.returncode:
                    raise RuntimeError(f'RViz exited with code {rviz.returncode}; see rviz.log')
                break
            if kit is not None and kit.poll() is not None:
                if kit.returncode:
                    raise RuntimeError(f'Kit mirror exited with code {kit.returncode}; see kit.log')
                break
            if camera is not None:
                ok, bgr = camera.read()
                if not ok or bgr.shape != (args.height, args.width, 3):
                    raise RuntimeError('USB camera unavailable or rejected requested resolution')
                message = Image()
                message.header.stamp = node.get_clock().now().to_msg()
                message.header.frame_id = 'wrist_camera_optical'
                message.width, message.height = args.width, args.height
                message.encoding, message.step = 'rgb8', args.width * 3
                message.data = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes()
                publisher.publish(message)
                state['rgb'] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                state['image_time'] = time.monotonic()
                existing_image[0] = True
            rclpy.spin_once(node, timeout_sec=.001)
            if args.kit and state['rgb'] is not None and state['q'] is not None:
                temporary = state_file.with_suffix('.tmp')
                with temporary.open('wb') as snapshot:
                    np.savez(snapshot, **state)
                temporary.replace(state_file)
            if existing_image[0] and not ready and (not args.kit or kit_ready.exists()):
                ready = True
                if args.ready_file:
                    args.ready_file.parent.mkdir(parents=True, exist_ok=True)
                    args.ready_file.write_text(json.dumps(dict(pid=os.getpid(), image_topic=args.image_topic)))
                print('Camera/view stream ready. Close the viewer or press Ctrl+C here to stop.', flush=True)
            if not ready and time.monotonic() - started > (120. if args.kit else 5.):
                raise RuntimeError('Existing camera topic has no fresh frames at the requested resolution')
            time.sleep(max(0., 1 / args.fps - (time.monotonic() - tick)))
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if args.managed:
            # Children share our owned session, including bash's Python child.
            os.killpg(os.getpgrp(), signal.SIGTERM)
        if camera is not None:
            camera.release()
        # A managed viewer shares its group with Kit/RViz so the owner can also
        # reap descendants if a launcher exits before its application does.
        stop_process(rviz, timeout=3., own_group=not args.managed)
        stop_process(kit, timeout=5., own_group=not args.managed)
        if state_file.exists():
            state_file.unlink()
        if log:
            log.close()
        if kit_log:
            kit_log.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
