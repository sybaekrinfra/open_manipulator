"""Replay recorded states or re-simulate recorded absolute position commands."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from dataset import open_dataset, read_tree
from task import restore_task_options

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--episode", default=None, help="For example demo_0; default: all completed episodes")
parser.add_argument("--mode", choices=("states", "actions"), default="states")
parser.add_argument("--usd", type=Path, default=None, help="Override asset location after moving the repository")
parser.add_argument("--speed", type=float, default=1.0)
parser.add_argument("--max_steps", type=int, default=0)
parser.add_argument("--rgb", action="store_true", help="Also render the wrist camera")

from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.speed <= 0 or args.max_steps < 0:
    parser.error("speed must be positive; max_steps must be nonnegative")
dataset = open_dataset(args.dataset)
metadata = json.loads(dataset.attrs["metadata"])
if metadata.get('observation_domain') == 'real':
    dataset.close()
    parser.error('Real episodes have no simulated scene state; use record-real --review episode_FILE.npz')
restore_task_options(args, metadata)
args.usd = args.usd or Path(metadata["usd"])
args.control_hz = metadata["control_hz"]
args.physics_hz = metadata["physics_hz"]
args.width = metadata["width"]
args.height = metadata["height"]
args.enable_cameras = args.enable_cameras or args.rgb
app = AppLauncher(args).app

from commands import JOINT_NAMES
from scene import apply_action, asset_fingerprint, make_world, restore_state, step_world


def main():
    if metadata["action_joint_names"] != list(JOINT_NAMES):
        raise ValueError("Recorded action joint ordering differs from this runner")
    if metadata.get("asset_overrides") != "omx_runtime_v1":
        raise ValueError("Unknown runtime asset overrides")
    if metadata.get("asset_fingerprint") != asset_fingerprint(args.usd):
        raise ValueError("USD assets changed since recording; use the original asset version for replay")
    if args.task == "pen_lift":
        import hashlib
        if hashlib.sha256(args.pen_usd.expanduser().read_bytes()).hexdigest() != metadata["pen_fingerprint"]:
            raise ValueError("Pen asset changed since recording")
    sim, scene, joint_ids = make_world(args)
    if list(scene["robot"].joint_names) != metadata["joint_names"]:
        raise ValueError("Robot joint ordering differs from the recorded asset")
    episodes = sorted((name for name in dataset["data"] if name.startswith("demo_")),
                      key=lambda name: int(name.split("_")[-1]))
    if args.episode:
        if args.episode not in episodes:
            raise ValueError(f"Unknown completed episode: {args.episode}; available: {episodes}")
        episodes = [args.episode]
    if not episodes:
        raise ValueError("No completed episodes in this dataset")
    total_steps = 0
    for name in episodes:
        episode = dataset["data"][name]
        restore_state(sim, scene, read_tree(episode["initial_state"]))
        print(f"[OMX] Replaying {name}: {len(episode['actions'])} samples, mode={args.mode}, "
              f"success={episode.attrs['success']}", flush=True)
        max_error = 0.0
        for index in range(len(episode["actions"])):
            if not app.is_running() or (args.max_steps and total_steps >= args.max_steps):
                return
            started = time.monotonic()
            if args.mode == "actions":
                apply_action(scene, episode["actions"][index], joint_ids)
                step_world(sim, scene, args)
                expected = episode["states/articulation/robot/joint_position"][index, 0]
                actual = scene["robot"].data.joint_pos.torch[0].detach().cpu().numpy()
                max_error = max(max_error, float(np.max(np.abs(actual - expected))))
            else:
                def state_at(group):
                    import h5py
                    return {key: state_at(value) if isinstance(value, h5py.Group) else value[index]
                            for key, value in group.items()}
                restore_state(sim, scene, state_at(episode["states"]))
            total_steps += 1
            time.sleep(max(0.0, 1.0 / (args.control_hz * args.speed) - (time.monotonic() - started)))
        if args.mode == "actions":
            print(f"[OMX] {name}: maximum joint replay error = {max_error:.6g} rad", flush=True)
        print(f"[OMX] Completed {name}", flush=True)


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    dataset.close()
    app.close(exit_code=1)
    raise
else:
    dataset.close()
    app.close()
