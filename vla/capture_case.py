"""Capture real Isaac renders for the textbook; never opens ROS or robot hardware."""

import argparse
import json
from pathlib import Path

import numpy as np
from isaaclab.app import AppLauncher
from task import add_task_arguments,restore_task_options,LiftTracker

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source',choices=('bc','vla'),default='bc')
parser.add_argument('--checkpoint',type=Path)
parser.add_argument('--bundle',type=Path)
parser.add_argument('--output',type=Path)
parser.add_argument('--max_steps',type=int,default=450)
add_task_arguments(parser)
parser.set_defaults(task='pen_lift',seed=2000)
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
if args.output is None or args.checkpoint is None:
    parser.error('--output and --checkpoint are required')
if args.output.exists() or not 1<=args.max_steps<=1800:
    parser.error('Choose a new output directory; max_steps must be 1..1800')
if args.source=='vla' and args.bundle is None:
    parser.error('VLA capture requires --bundle')

import torch
if args.source=='bc':
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    metadata=checkpoint['scene_metadata']
    if metadata.get('observation_domain')=='real' or checkpoint['test_only']:
        parser.error('BC capture requires a simulated non-test checkpoint')
    capture_seed=args.seed
    restore_task_options(args,metadata)
    args.seed=capture_seed
else:
    from policy_io import load_bundle
    manifest=load_bundle(args.bundle)
    metadata=manifest['source_metadata']
    args.gripper_profile='precision'
    args.contact_profile='robust'
args.usd=Path(metadata.get('usd',str(Path(__file__).resolve().parents[1]/'open_manipulator_description/urdf/omx_f/omx_f/omx_f.usda')))
args.width=metadata['width'];args.height=metadata['height']
args.control_hz=int(metadata['control_hz']);args.physics_hz=int(metadata.get('physics_hz',480))
args.rgb=True;args.enable_cameras=True
app=AppLauncher(args).app

from PIL import Image
from dataset import numpy_tree
from scene import make_world,observation,apply_action,step_world,pen_metrics,reset_task


def main():
    from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
    torch.manual_seed(args.seed)
    sim,scene,ids=make_world(args)
    reset_task(sim,scene,numpy_tree(scene.get_state()),args,np.random.default_rng(args.seed))
    viewport=get_active_viewport()
    if viewport is None:
        raise RuntimeError('Capture requires an active Kit viewport; run with --viz kit')
    viewport.set_texture_resolution((1600,1000))
    args.output.mkdir(parents=True)
    captures=[]
    def capture(label,tick,close=False):
        eye=(.45,-.32,.24) if close else (.64,-.64,.46)
        target=(.23,0.,.045) if close else (.14,0.,.12)
        sim.set_camera_view(eye=eye,target=target)
        for _ in range(24): sim.render()
        path=args.output/f'{label}.png'
        request=capture_viewport_to_file(viewport,str(path))
        for _ in range(40):
            sim.render()
            if path.exists(): break
        if not path.exists(): raise RuntimeError(f'Capture did not finish: {path}')
        rgb=observation(scene,True)['wrist_rgb'].cpu().numpy().astype(np.uint8)
        wrist=args.output/f'{label}_wrist.png'
        Image.fromarray(rgb).save(wrist)
        measured=pen_metrics(scene)
        captures.append(dict(image=path.name,wrist_image=wrist.name,tick=tick,
            clearance_m=float(measured['clearance']),finger_forces_n=measured['finger_forces'].tolist(),
            viewport_eye=eye,viewport_target=target))
        print(f'[CAPTURE] {path}; clearance={float(measured["clearance"]):.5f}',flush=True)
    if args.source=='bc':
        from vision import make_policy_runner
        runner=make_policy_runner(checkpoint,str(scene.device))
        runner.reset()
    else:
        from policy_io import load_policy,observation_frame
        policy,pre,post=load_policy(args.bundle,str(scene.device),args.checkpoint)
    limits=scene['robot'].data.joint_pos_limits.torch[0,ids].cpu().numpy()
    target=scene['robot'].data.joint_pos.torch[0,ids].cpu().numpy().copy()
    tracker=LiftTracker(args.lift_height,args.hold_seconds)
    capture('01_overview',0)
    capture('02_pen_start',0,True)
    grasp=False;count=0;replans=0
    for tick in range(args.max_steps):
        obs=numpy_tree(observation(scene,True))
        q=obs['joint_pos'][ids]
        if args.source=='bc':
            goal=q+runner.predict(obs['wrist_rgb'],obs['joint_pos'],obs['joint_vel'])
            target+=np.clip(goal-target,-4.8/args.control_hz,4.8/args.control_hz)
        else:
            if tick%5==0:
                policy.reset()
                with torch.inference_mode():
                    batch=pre(observation_frame(obs['wrist_rgb'],q,manifest['task_instruction']))
                    actions=post(policy.predict_action_chunk(batch)).cpu().numpy()[0]
                replans+=1
            caps=np.array([.3]*5+[.2])/args.control_hz
            target=q+np.clip(actions[tick%5]-q,-caps,caps)
        if not np.isfinite(target).all(): raise RuntimeError('Non-finite policy target')
        target=np.clip(target,limits[:,0],limits[:,1])
        apply_action(scene,target,ids);step_world(sim,scene,args);count=tick+1
        if count%60==0:
            print(f'[CAPTURE] policy steps={count}',flush=True)
        measured=pen_metrics(scene)
        tracker.update(float(measured['clearance']),measured['finger_forces'],float(measured['vertical_speed']),1/args.control_hz)
        if not grasp and min(measured['finger_forces'])>.002:
            capture('03_contact',count,True);grasp=True
        if tracker.achieved: break
    capture('04_result',count,True)
    report=dict(schema='omx-doc-capture-v1',source=args.source,checkpoint=str(args.checkpoint),
        steps=count,simulated_lift_success=tracker.achieved,captures=captures,
        capture_method='Isaac Kit viewport PNG + native wrist RGB; no image synthesis or retouching',
        robot_commands_sent=False,replans=replans,seed=args.seed)
    (args.output/'capture_manifest.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='captures'},indent=2),flush=True)


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    app.close(exit_code=1)
    raise
else:
    app.close()
