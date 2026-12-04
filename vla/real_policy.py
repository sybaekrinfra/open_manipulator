"""SmolVLA on live wrist RGB and ROS joints: read-only by default, opt-in motion."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import signal
import subprocess
import threading
import time

import numpy as np
import torch

from policy_io import load_bundle, load_policy, observation_frame
from process_lifecycle import stop_process
from real_common import (bounded_chunk, training_reference, validate_real_checkpoint,
                         validate_sim_report)


class Broker:
    def __init__(self, config_path):
        self.process = subprocess.Popen([str(Path(__file__).with_name('run.sh')), 'real-ros',
            '--config', str(config_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, bufsize=1, start_new_session=True)
        self.lines = queue.Queue()
        def read_output():
            for line in self.process.stdout:
                self.lines.put(line)
            self.lines.put(None)
        threading.Thread(target=read_output, daemon=True).start()

    def request(self, op, **values):
        self.process.stdin.write(json.dumps(dict(op=op, **values))+'\n')
        self.process.stdin.flush()
        end = time.monotonic()+10.
        while time.monotonic() < end:
            try:
                line = self.lines.get(timeout=.1)
            except queue.Empty:
                continue
            if not line:
                raise RuntimeError('ROS broker closed its output')
            if not line.startswith('OMX_RPC '):
                print(line, end='', flush=True)
                continue
            response = json.loads(line[len('OMX_RPC '):])
            if not response['ok']:
                raise RuntimeError(response['error'])
            return response
        raise RuntimeError('ROS broker did not respond within 10 seconds')

    def close(self):
        try:
            if self.process.poll() is None:
                self.process.stdin.close()
                self.process.wait(timeout=3.)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            pass
        finally:
            stop_process(self.process, timeout=3.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--start_episode', help='Observed training start; default first training episode, no automatic motion')
    parser.add_argument('--sim_report', type=Path, help='Required with --execute, from this checkpoint')
    parser.add_argument('--image_topic', default='/wrist_camera/image_raw')
    parser.add_argument('--joint_topic', default='/joint_states')
    parser.add_argument('--command_topic', default='/leader/joint_trajectory')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max_steps', type=int, default=30, help='Bounded control targets; dry-run does not publish')
    parser.add_argument('--replan_steps', type=int, default=5)
    parser.add_argument('--seconds', type=float, default=15.)
    parser.add_argument('--speed', type=float, default=.15)
    parser.add_argument('--gripper_speed', type=float, default=.10)
    parser.add_argument('--execute', action='store_true', help='Send short bounded chunks to the real Follower')
    parser.add_argument('--show_start', action='store_true', help='Print reference joints and exit without ROS/model')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'reports'/
                        datetime.now(timezone.utc).strftime('real_%Y%m%dT%H%M%S_%f'))
    args = parser.parse_args()
    if (not 1 <= args.max_steps <= 900 or not 1 <= args.replan_steps <= 5
            or not all(math.isfinite(x) for x in (args.speed, args.gripper_speed, args.seconds))
            or not 0 < args.speed <= .30 or not 0 < args.gripper_speed <= .20
            or not 0 < args.seconds <= 30.):
        parser.error('Use max_steps 1..900, replan_steps 1..5, seconds <=30, speeds <=0.30/0.20')
    args.bundle = args.bundle.resolve()
    args.checkpoint = args.checkpoint.resolve()
    manifest = load_bundle(args.bundle)
    metadata = json.loads((args.checkpoint/'omx_policy.json').read_text())
    # Reject the lesson's two-step model BEFORE any ROS connection/publisher.
    validate_real_checkpoint(manifest, metadata, args.execute)
    if args.execute:
        if args.sim_report is None:
            parser.error('--execute requires --sim_report from Isaac with this trained checkpoint')
    reference = training_reference(args.bundle, manifest, args.start_episode)
    args.start_episode = reference['start_episode']
    if args.execute:
        validate_sim_report(json.loads(args.sim_report.read_text()), args.checkpoint, args.start_episode)
    print('Start episode: '+args.start_episode, flush=True)
    print('Training start [rad]: '+json.dumps(reference['reference_start']), flush=True)
    print('No automatic alignment. Match this start using TeleOp, then stop Leader.', flush=True)
    if args.show_start:
        return
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(reference, execute=args.execute, test_only=metadata['test_only'],
        image_topic=args.image_topic, joint_topic=args.joint_topic, command_topic=args.command_topic,
        width=manifest['source_metadata']['width'], height=manifest['source_metadata']['height'],
        hz=manifest['fps'], speed=args.speed, gripper_speed=args.gripper_speed, seconds=args.seconds)
    (args.output/'session.json').write_text(json.dumps(config, indent=2))
    report = dict(schema='omx-vla-real-v1', mode='execute' if args.execute else 'observe_only',
        bundle=str(args.bundle), checkpoint=str(args.checkpoint), test_only=metadata['test_only'],
        ros_domain_id=int(os.environ.get('ROS_DOMAIN_ID', '39')),
        rmw_implementation=os.environ.get('RMW_IMPLEMENTATION', 'rmw_cyclonedds_cpp'),
        robot_commands_sent=False, physical_success_verified=False, completed=False, cycles=[],
        start_episode=args.start_episode, command_topic=args.command_topic)
    broker = None
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        policy, pre, post = load_policy(args.bundle, args.device, args.checkpoint)
        def predict(rgb, q):
            policy.reset()
            with torch.inference_mode():
                return post(policy.predict_action_chunk(pre(
                    observation_frame(rgb, q, manifest['task_instruction'])))).cpu().numpy()[0]
        # Warm GPU/tokenizer caches without starting a ROS command publisher.
        predict(np.zeros((config['height'], config['width'], 3), dtype=np.uint8),
                np.asarray(config['reference_start'], dtype=np.float32))
        broker = Broker(args.output/'session.json')
        start = time.monotonic()
        last = None
        for tick in range(0, args.max_steps, args.replan_steps):
            if time.monotonic()-start >= args.seconds:
                break
            response = broker.request('observe')
            with np.load(response['observation'], allow_pickle=False) as frame:
                rgb, q = frame['rgb'], frame['joint_pos']
                image_age, joint_age = float(frame['image_age']), float(frame['joint_age'])
            before = time.monotonic()
            actions = predict(rgb, q)
            latency = time.monotonic()-before
            if (actions.shape != (policy.config.chunk_size, 6)
                    or not np.isfinite(actions).all()):
                raise RuntimeError('Non-finite or malformed model output')
            count = min(args.replan_steps, args.max_steps-tick)
            selected = actions[:count]
            blockers = []
            if response['command_publishers'] != int(args.execute and last is not None):
                blockers.append('Stop Leader/other command publishers before execution')
            if response['command_subscribers'] != 1:
                blockers.append('Expected exactly one Follower trajectory subscriber')
            if last is None and np.max(np.abs(q-reference['reference_start'])) > .10:
                blockers.append('Current pose differs from selected training start by >0.10 rad')
            targets = None
            try:
                targets = bounded_chunk(selected, q, q if last is None else last, reference['bounds'],
                                        config['hz'], args.speed, args.gripper_speed)
            except ValueError as error:
                blockers.append(str(error))
            cycle = dict(observation=response['observation'], image_age_seconds=image_age,
                joint_age_seconds=joint_age, inference_seconds=latency, measured_rad=q.tolist(),
                raw_targets_rad=selected.tolist(), blockers=blockers,
                bounded_targets_rad=targets.tolist() if targets is not None else None)
            report['cycles'].append(cycle)
            (args.output/f'prediction_{len(report["cycles"]):04d}.json').write_text(json.dumps(cycle, indent=2))
            print(f'[VLA REAL] cycle={len(report["cycles"])}, infer={latency:.3f}s, '
                  f'execute={args.execute}, blockers={blockers}', flush=True)
            if args.execute:
                if blockers:
                    raise RuntimeError('Execution blocked: '+ '; '.join(blockers))
                # If the broker is killed mid-chunk, do not claim zero commands.
                report['robot_commands_sent'] = None
                result = broker.request('act', observation_id=response['observation_id'], actions=selected.tolist())
                cycle['execution'] = result
                last = np.asarray(result['last_target_rad'])
                report['robot_commands_sent'] = result['commands_sent'] > 0
        if not report['cycles']:
            raise RuntimeError('No observation/inference cycle completed within the time budget')
        broker.request('close')
        report['completed'] = True
    except BaseException as error:
        report['error'] = str(error) or type(error).__name__
        raise
    finally:
        if broker is not None:
            broker.close()
        result_path = args.output/'broker_result.json'
        if result_path.exists():
            report['commands_sent'] = json.loads(result_path.read_text())['commands_sent']
            report['robot_commands_sent'] = report['commands_sent'] > 0
        (args.output/'report.json').write_text(json.dumps(report, indent=2))
        print(f'Result: {args.output/"report.json"}; physical success must be observed by a person.', flush=True)


if __name__ == '__main__':
    main()
