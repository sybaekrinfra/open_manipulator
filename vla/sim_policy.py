"""Run SmolVLA with repeated Isaac wrist observations. No ROS or physical commands."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from isaaclab.app import AppLauncher
from task import LiftTracker, add_task_arguments
from policy_io import load_bundle

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--bundle', type=Path)
parser.add_argument('--checkpoint', type=Path)
parser.add_argument('--training_start', action='store_true', help='Initialize simulation at an observed training start')
parser.add_argument('--start_episode', help='Training episode for --training_start; default first training episode')
parser.add_argument('--allow_test_policy', action='store_true', help='Allow a base/test-only policy in simulation only')
parser.add_argument('--max_steps', type=int, default=300)
parser.add_argument('--replan_steps', type=int, default=5)
parser.add_argument('--max_joint_speed', type=float, default=.3)
parser.add_argument('--max_gripper_speed', type=float, default=.2)
parser.add_argument('--report', type=Path)
parser.add_argument('--usd', type=Path, default=Path(__file__).resolve().parents[1]/'open_manipulator_description/urdf/omx_f/omx_f/omx_f.usda')
parser.add_argument('--physics_hz', type=int, default=480)
add_task_arguments(parser)
parser.set_defaults(task='pen_lift',position_jitter=0.,yaw_jitter=0.)
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
if args.bundle is None or args.report is None:
    parser.error('--bundle and --report are required')
if args.report.exists():
    parser.error('Choose a new report filename')
if not 1<=args.max_steps<=18000 or not 1<=args.replan_steps<=50:
    parser.error('max_steps must be 1..18000 and replan_steps must be 1..50')
if (not all(math.isfinite(x) and x>0 for x in (args.max_joint_speed,args.max_gripper_speed))
        or args.max_joint_speed>1.2 or args.max_gripper_speed>.8):
    parser.error('Invalid simulated joint speed limits')
manifest=load_bundle(args.bundle)
if args.checkpoint:
    policy_meta=json.loads((args.checkpoint/'omx_policy.json').read_text())
else:
    policy_meta=dict(test_only=True)
if policy_meta['test_only'] and not args.allow_test_policy:
    parser.error('Base/test-only policy: pass --allow_test_policy for a simulation connection test')
args.width=manifest['source_metadata']['width'];args.height=manifest['source_metadata']['height']
args.control_hz=manifest['fps'];args.rgb=True;args.enable_cameras=True
app=AppLauncher(args).app

import torch
from policy_io import load_policy, observation_frame
from scene import make_world,observation,apply_action,step_world,pen_metrics


def main():
    torch.manual_seed(args.seed)
    sim,scene,joint_ids=make_world(args)
    device=str(scene.device)
    reference = None
    if args.training_start or args.start_episode:
        from real_common import training_reference
        reference = training_reference(args.bundle, manifest, args.start_episode)
        robot = scene['robot']
        start_q = torch.as_tensor(reference['reference_start'], device=scene.device, dtype=torch.float32)
        limits = robot.data.joint_pos_limits.torch[0,joint_ids]
        if bool(torch.any(start_q < limits[:,0]) or torch.any(start_q > limits[:,1])):
            raise ValueError('Training start is outside simulated joint limits: start=%s lower=%s upper=%s'%(start_q.tolist(),limits[:,0].tolist(),limits[:,1].tolist()))
        positions = robot.data.joint_pos.torch.clone()
        positions[0,joint_ids] = start_q
        positions[0,robot.joint_names.index('gripper_joint_2')] = -start_q[-1]
        robot.write_joint_position_to_sim_index(position=positions)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(positions))
        apply_action(scene,start_q,joint_ids)
        scene.write_data_to_sim();sim.forward();scene.update(0.)
    policy,pre,post=load_policy(args.bundle,device,args.checkpoint)
    limits=scene['robot'].data.joint_pos_limits.torch[0,joint_ids].cpu().numpy()
    speed=np.array([args.max_joint_speed]*5+[args.max_gripper_speed])/args.control_hz
    tracker=LiftTracker(args.lift_height,args.hold_seconds) if args.task=='pen_lift' else None
    latencies=[];clipped=0;count=0;actions=None
    maximum_clearance=-float('inf')
    for tick in range(args.max_steps):
        if not app.is_running():
            break
        obs=observation(scene,True)
        rgb=obs['wrist_rgb'].cpu().numpy().astype(np.uint8)
        q=obs['joint_pos'][joint_ids].cpu().numpy()
        if tick%args.replan_steps==0:
            start=time.perf_counter()
            policy.reset()
            with torch.inference_mode():
                batch=pre(observation_frame(rgb,q,manifest['task_instruction']))
                actions=post(policy.predict_action_chunk(batch)).cpu().numpy()[0]
            latencies.append(time.perf_counter()-start)
            if actions.shape!=(policy.config.chunk_size,6) or not np.isfinite(actions).all():
                raise RuntimeError('Non-finite or malformed policy actions')
        raw=actions[tick%args.replan_steps]
        target=np.clip(np.clip(raw,q-speed,q+speed),limits[:,0],limits[:,1])
        clipped+=int(not np.allclose(target,raw,atol=1e-6))
        apply_action(scene,target,joint_ids)
        step_world(sim,scene,args)
        count+=1
        if tracker:
            measured=pen_metrics(scene)
            maximum_clearance=max(maximum_clearance,float(measured['clearance']))
            tracker.update(float(measured['clearance']),measured['finger_forces'],
                           float(measured['vertical_speed']),1/args.control_hz)
        if tick==0 or count%30==0:
            print(f'[VLA SIM] steps={count}, replans={len(latencies)}, bounded_steps={clipped}',flush=True)
    report=dict(schema='omx-vla-sim-v1',steps=count,physics_hz=args.physics_hz,control_hz=args.control_hz,
        replans=len(latencies),replan_steps=args.replan_steps,
        mean_inference_seconds=float(np.mean(latencies)) if latencies else None,
        bounded_action_steps=clipped,task=args.task,simulated_lift_success=tracker.achieved if tracker else None,
        maximum_pen_clearance_m=maximum_clearance if tracker and count else None,
        pretrained_only=args.checkpoint is None,test_only=policy_meta['test_only'],
        training_observation_domain=manifest['observation_domain'],evaluation_observation_domain='simulation',
        domain_shift=manifest['observation_domain']!='simulation',
        robot_commands_sent=False,physical_success_verified=False,usd=str(args.usd.resolve()),
        start_episode=reference['start_episode'] if reference else None,
        reference_start=reference['reference_start'] if reference else None,
        checkpoint=str(args.checkpoint) if args.checkpoint else None)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    with args.report.open('x') as file:
        json.dump(report,file,indent=2)
    print(json.dumps(report,indent=2),flush=True)


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    app.close(exit_code=1)
    raise
else:
    app.close()
