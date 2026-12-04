"""Read-only Kit mirror of measured physical joints and the real USB wrist RGB."""

import argparse
import asyncio
import json
from pathlib import Path
import time

from isaaclab.app import AppLauncher
from task import add_task_arguments

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--state_file', type=Path)
parser.add_argument('--verify_render', action='store_true', help='Offline render regression; never connects to ROS')
parser.add_argument('--report', type=Path)
parser.add_argument('--ready_file', type=Path)
parser.add_argument('--max_steps', type=int, default=0)
parser.add_argument('--usd', type=Path, default=Path(__file__).resolve().parents[1] /
                    'open_manipulator_description/urdf/omx_f/omx_f/omx_f.usda')
add_task_arguments(parser)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.verify_render and args.state_file is None:
    parser.error('--state_file is required unless --verify_render is used')
if args.verify_render and (args.report is None or args.report.exists()):
    parser.error('--verify_render requires a new --report path')
args.control_hz, args.physics_hz = 30, 120
args.rgb = False
args.teleop_quad = True
args.width, args.height = 320, 240
launcher = AppLauncher(args)
app = launcher.app

import numpy as np
import omni.kit.app
import omni.ui as ui
import omni.usd
from omni.kit.widget.viewport import ViewportWidget
from pxr import UsdGeom
import torch

from scene import make_world
from mirror_kinematics import update_mirror_pose


class MirrorView:
    def __init__(self):
        self.window = ui.Window('OMX Physical Follower — Read Only', width=1280, height=850)
        self.provider = ui.ByteImageProvider()
        self.widgets = []
        with self.window.frame:
            with ui.VStack(spacing=4):
                self.status = ui.Label('Waiting for measured joints and real USB RGB', height=28)
                for row in range(2):
                    with ui.HStack(spacing=4):
                        for column in range(2):
                            index = row * 2 + column
                            with ui.VStack():
                                title = ('Top — measured joints', 'Front — measured joints',
                                         'Overview — measured joints', 'REAL USB wrist camera')[index]
                                ui.Label(title, height=24, alignment=ui.Alignment.CENTER)
                                if index == 3:
                                    ui.ImageWithProvider(self.provider, width=480, height=360)
                                else:
                                    name = ('Top', 'Front', 'Overview')[index]
                                    self.widgets.append(ViewportWidget(camera_path=f'/OmxTeleopViews/{name}',
                                                                       resolution=(640, 480)))
        self.task = asyncio.ensure_future(self.arrange())

    async def arrange(self):
        for _ in range(3):
            await omni.kit.app.get_app().next_update_async()
        anchor = ui.Workspace.get_window('Viewport')
        if anchor:
            self.window.dock_in(anchor, ui.DockPosition.SAME)
        for _ in range(10):
            for window in ui.Workspace.get_windows():
                if window.title != self.window.title:
                    window.visible = False
            self.window.visible = True
            await omni.kit.app.get_app().next_update_async()

    def close(self):
        self.task.cancel()
        for widget in self.widgets:
            widget.destroy()
        self.window.destroy()


def main():
    sim, scene, ids = make_world(args)
    # The physical pen is visible only in the real RGB feed; do not show a fabricated 3D object pose.
    stage = omni.usd.get_context().get_stage()
    UsdGeom.Imageable(stage.GetPrimAtPath('/World/envs/env_0/Cube')).MakeInvisible()
    robot = scene['robot']
    targets = robot.data.joint_pos.torch.clone()
    zero_velocity = torch.zeros_like(targets)
    if args.verify_render:
        verify_render(sim, scene, robot, ids, targets, zero_velocity)
        return
    view = MirrorView() if not launcher._headless else None
    frames = 0
    announced = False
    last_image_time = None
    try:
        while app.is_running() and (not args.max_steps or frames < args.max_steps):
            tick = time.monotonic()
            try:
                with np.load(args.state_file, allow_pickle=False) as state:
                    q = state['q'].copy()
                    rgb = state['rgb'].copy()
                    q_age = tick - float(state['q_time'])
                    image_time = float(state['image_time'])
                    image_age = tick - image_time
                if q.shape != (6,) or not np.isfinite(q).all():
                    raise ValueError('Invalid measured joints')
                targets[0, ids] = torch.as_tensor(q, dtype=torch.float32, device=scene.device)
                targets[0, robot.joint_names.index('gripper_joint_2')] = -float(q[-1])
                update_mirror_pose(sim, scene, robot, targets, zero_velocity)
                if view:
                    stale = q_age > .5 or image_age > .5
                    view.status.text = (f'{"STALE INPUT" if stale else "LIVE — read only"} | '
                                        f'joints {q_age:.2f}s | USB RGB {image_age:.2f}s | 3D pen pose not tracked')
                    if image_time != last_image_time:
                        rgba = np.concatenate((rgb, np.full((*rgb.shape[:2], 1), 255, dtype=np.uint8)), axis=2)
                        view.provider.set_bytes_data(rgba.ravel().tolist(), [rgb.shape[1], rgb.shape[0]])
                        last_image_time = image_time
                if not announced and q_age < .5 and image_age < .5:
                    announced = True
                    if args.ready_file:
                        args.ready_file.write_text(json.dumps(dict(measured_joint_pos=q.tolist(),
                                                                  robot_command_publishers=0,
                                                                  render_sync='local_tick_then_measured_pose')))
                    print(f'[MIRROR] Live measured joints: {q.tolist()}; real RGB shape={rgb.shape}', flush=True)
            except (FileNotFoundError, OSError, ValueError, KeyError) as error:
                if view:
                    view.status.text = f'Waiting for physical state: {error}'
            sim.render()
            frames += 1
            time.sleep(max(0., 1 / args.control_hz - (time.monotonic() - tick)))
    finally:
        if view:
            view.close()


def verify_render(sim, scene, robot, ids, targets, zero_velocity):
    """Check pixels AND link poses at different offline joints; no physical commands."""
    from PIL import Image
    from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
    args.report.parent.mkdir(parents=True, exist_ok=True)
    images, links, captures = [], [], []
    poses = ([0., 0., 0., 0., 0., .4], [0., -.8, .8, .7, 0., .4], [.5, -.8, .8, .7, 0., .4])
    for index, pose in enumerate(poses):
        targets[0, ids] = torch.as_tensor(pose, dtype=torch.float32, device=scene.device)
        targets[0, robot.joint_names.index('gripper_joint_2')] = -pose[-1]
        update_mirror_pose(sim, scene, robot, targets, zero_velocity)
        links.append(robot.data.body_link_pose_w.torch[0, :, :3].cpu().numpy().copy())
        for _ in range(20):
            sim.render()
        path = args.report.with_name(f'{args.report.stem}_pose{index}.png')
        captures.append(capture_viewport_to_file(get_active_viewport(), str(path)))
        for _ in range(20):
            sim.render()
        if not path.exists():
            raise RuntimeError(f'Viewport capture did not finish: {path}')
        images.append(np.asarray(Image.open(path).convert('RGB'), dtype=np.float32))
    changes = [float(np.mean(np.max(np.abs(images[index] - images[0]), axis=2) > 30)) for index in (1, 2)]
    distances = [float(np.max(np.linalg.norm(links[index] - links[0], axis=1))) for index in (1, 2)]
    passed = all(value > .005 for value in changes) and all(value > .02 for value in distances)
    result = dict(passed=passed, source='offline_render_regression', poses_rad=poses,
                  changed_pixel_fraction=changes, max_link_displacement_m=distances,
                  robot_command_publishers=0)
    args.report.write_text(json.dumps(result, indent=2))
    print(f'[MIRROR RENDER TEST] {result}', flush=True)
    if not passed:
        raise RuntimeError('Mirror link/pixel movement regression failed')


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    app.close(exit_code=1)
    raise
else:
    app.close()
