"""Prepare the real follower, capture a new wrist view, infer, and run BC."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import signal
import threading
import time

from process_lifecycle import stop_process


def deploy(args):
    launcher = Path(__file__).with_name('run.sh')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    start = args.output_dir / 'start.json'
    observation = args.output_dir / 'wrist.npz'
    plan = args.output_dir / 'plan.json'
    print(f'Deployment artifacts: {args.output_dir.resolve()}', flush=True)
    stages = []

    def run(*command):
        number = len(stages) + 1
        log_path = args.output_dir / f'{number:02d}_{command[0]}.log'
        stage = dict(command=list(map(str, command)), log=str(log_path), status='running')
        stages.append(stage)
        status_path = args.output_dir / 'status.json'
        status_path.write_text(json.dumps(stages, indent=2))
        print(f'[DEPLOY] {command[0]} {command[1] if len(command) > 1 else ""}; log: {log_path}', flush=True)
        stop_tail = threading.Event()
        def tail_log():
            with log_path.open() as reader:
                while True:
                    line = reader.readline()
                    if line:
                        print(line, end='', flush=True)
                    elif stop_tail.is_set():
                        break
                    else:
                        stop_tail.wait(.05)
        log_path.touch()
        tail = threading.Thread(target=tail_log, daemon=True)
        tail.start()
        try:
            with log_path.open('w') as log:
                subprocess.run([str(launcher), *map(str, command)], check=True,
                               stdout=log, stderr=subprocess.STDOUT)
            stage['status'] = 'complete'
        except subprocess.CalledProcessError as error:
            stage.update(status='failed', returncode=error.returncode)
            print(f'[DEPLOY] Stopped at {command[0]}; see {log_path}', flush=True)
            raise
        finally:
            stop_tail.set()
            tail.join(timeout=2.)
            status_path.write_text(json.dumps(stages, indent=2))

    viewer = None
    completed = False
    try:
        start_options = ['--start_episode', args.start_episode] if getattr(args, 'start_episode', None) else []
        run('deploy-plan', '--checkpoint', args.checkpoint, '--reference_dataset', args.reference_dataset,
            *start_options,
            '--export_start', '--output', start)
        reference = json.loads(start.read_text())
        image_topic = getattr(args, 'image_topic', None)
        if getattr(args, 'viz', 'none') != 'none':
            image_topic = image_topic or '/wrist_camera/image_raw'
            ready_file = args.output_dir / 'view_ready.json'
            with (args.output_dir / 'viewer.log').open('w') as log:
                view_command = [str(launcher), 'deploy-view', '--camera', args.camera,
                                           '--image_topic', image_topic, '--width', str(reference['width']),
                                           '--height', str(reference['height']), '--ready_file', str(ready_file),
                                           '--output_dir', str(args.output_dir / 'view'), '--managed']
                if args.viz in ('kit', 'both'):
                    view_command.append('--kit')
                if args.viz == 'both':
                    view_command.append('--also_rviz')
                viewer = subprocess.Popen(view_command,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            end = time.monotonic() + (120. if args.viz in ('kit', 'both') else 15.)
            while not ready_file.exists():
                if viewer.poll() is not None or time.monotonic() >= end:
                    raise RuntimeError(f'Camera/view did not become ready; see {args.output_dir / "viewer.log"}')
                time.sleep(.05)
            print(f'[DEPLOY] {args.viz} and camera running (PID {viewer.pid}). Viewer lifecycle is managed by this deployment.', flush=True)
        if args.align_start:
            command = ['deploy-ros', 'prepare', '--start_reference', start, '--output', observation,
                       '--camera', args.camera, '--command_topic', args.command_topic,
                       '--align_speed', args.align_speed, '--align_gripper_speed', args.align_gripper_speed]
            command += ['--align_tolerance', getattr(args, 'align_tolerance', .05)]
            command += ['--align_settle_timeout', getattr(args, 'align_settle_timeout', 15.)]
            if image_topic:
                command += ['--image_topic', image_topic]
            if args.execute:
                command.append('--execute')
            run(*command)
            if not args.execute:
                print('Alignment preview complete; --execute enables alignment and the subsequent policy run.')
                completed = True
                return
        else:
            command = ['deploy-ros', 'capture', '--camera', args.camera, '--width', reference['width'],
                       '--height', reference['height'], '--output', observation]
            if image_topic:
                command += ['--image_topic', image_topic]
            run(*command)
        # An alignment always precedes this NEW capture/plan. Never replay a pre-alignment plan.
        command = ['deploy-plan', '--checkpoint', args.checkpoint, '--reference_dataset', args.reference_dataset,
                   *start_options, '--observation', observation, '--output', plan]
        if getattr(args, 'gripper_close_target', None) is not None:
            command += ['--gripper_close_target', args.gripper_close_target]
        if getattr(args, 'gripper_close_threshold', None) is not None:
            command += ['--gripper_close_threshold', args.gripper_close_threshold]
        run(*command)
        command = ['deploy-ros', 'run', '--plan', plan, '--command_topic', args.command_topic,
                   '--speed', args.speed, '--gripper_speed', args.gripper_speed,
                   '--timing', getattr(args, 'timing', 'smooth_start')]
        if args.execute:
            command.append('--execute')
        run(*command)
        completed = True
    finally:
        if viewer is not None:
            if completed and getattr(args, 'keep_viewer', False):
                print(f'[DEPLOY] Viewer kept open (PID {viewer.pid}); close its window to stop.', flush=True)
            else:
                print('[DEPLOY] Closing owned viewer and camera.', flush=True)
                stop_process(viewer, timeout=12.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--reference_dataset', type=Path, required=True)
    parser.add_argument('--start_episode', help='Select an observed start from this dataset\'s training split')
    parser.add_argument('--camera', default='/dev/video0')
    parser.add_argument('--image_topic', help='Capture from an existing ROS Image topic instead of opening USB')
    parser.add_argument('--viz', choices=('none', 'rviz', 'kit', 'both'), default='none',
                        help='Read-only display of physical joints and the real wrist camera')
    parser.add_argument('--keep_viewer', action='store_true',
                        help='Keep the owned viewer open after successful completion; errors still close it')
    parser.add_argument('--command_topic', default='/leader/joint_trajectory')
    parser.add_argument('--align_start', action='store_true', help='Align and settle before capturing a new wrist image')
    parser.add_argument('--execute', action='store_true', help='Enable physical motion (alignment AND policy)')
    parser.add_argument('--align_speed', type=float, default=.15)
    parser.add_argument('--align_gripper_speed', type=float, default=.10)
    parser.add_argument('--align_tolerance', type=float, default=.05)
    parser.add_argument('--align_settle_timeout', type=float, default=15.,
                        help='Wait for measured start settling for 1..60 seconds; preserves position/velocity limits')
    parser.add_argument('--speed', type=float, default=.30)
    parser.add_argument('--gripper_speed', type=float, default=.20)
    parser.add_argument('--gripper_close_target', type=float,
                        help='Optional position calibration [rad], validated against demonstration bounds')
    parser.add_argument('--gripper_close_threshold', type=float,
                        help='Raw predicted angles <= threshold hold the corrected close target [rad]')
    parser.add_argument('--timing', choices=('smooth_start', 'global'), default='smooth_start')
    parser.add_argument('--output_dir', type=Path, default=Path(__file__).parent / 'deployments' /
                        datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S_%f'))
    args = parser.parse_args()
    # Validate both phases before alignment can move the robot.
    values = ((args.align_speed, .30), (args.align_gripper_speed, .20),
              (args.speed, 1.2), (args.gripper_speed, .8))
    if any(not 0 < value <= limit for value, limit in values):
        parser.error('Speeds must be positive: alignment <=0.30/0.20, policy <=1.2/0.8 rad/s')
    if not 0 < args.align_tolerance <= .10:
        parser.error('align_tolerance must be positive and <=0.10 rad')
    if not math.isfinite(args.align_settle_timeout) or not 1 <= args.align_settle_timeout <= 60:
        parser.error('align_settle_timeout must be finite and between 1 and 60 seconds')
    if args.gripper_close_target is not None and not math.isfinite(args.gripper_close_target):
        parser.error('gripper_close_target must be finite')
    if args.gripper_close_threshold is not None:
        if args.gripper_close_target is None or not math.isfinite(args.gripper_close_threshold):
            parser.error('gripper_close_threshold requires a finite value and --gripper_close_target')
        if not 0 <= args.gripper_close_threshold - args.gripper_close_target <= .15:
            parser.error('gripper_close_threshold must be 0..0.15 rad above gripper_close_target')
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        deploy(args)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None


if __name__ == '__main__':
    main()
