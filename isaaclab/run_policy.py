"""Evaluate a wrist-RGB pen-lift policy in simulation; never publishes robot commands."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--episodes", type=int, default=5)
parser.add_argument("--episode_seconds", type=float, default=15.0)
parser.add_argument("--seed", type=int, default=100)
parser.add_argument("--usd", type=Path, default=None)
parser.add_argument("--pen_usd", type=Path, default=None)
parser.add_argument("--allow_test_checkpoint", action="store_true")
parser.add_argument("--report", type=Path, default=Path(__file__).parent / "reports" /
                    datetime.now(timezone.utc).strftime("pen_eval_%Y%m%dT%H%M%S_%f.json"))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.episodes <= 0 or args.episode_seconds <= 0:
    parser.error("episodes and episode_seconds must be positive")
if args.report.exists():
    parser.error("Report already exists; choose a new filename")
args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np
import torch

from dataset import numpy_tree
from scene import apply_action, asset_fingerprint, make_world, observation, pen_metrics, reset_task, step_world
from task import LiftTracker, restore_task_options
from vision import PolicyRunner


def main():
    checkpoint = torch.load(args.checkpoint.expanduser(), map_location="cpu", weights_only=True)
    if checkpoint.get("schema") != "omx-vision-bc-v1":
        raise ValueError("Unknown checkpoint format")
    if checkpoint["test_only"] and not args.allow_test_checkpoint:
        raise ValueError("Test-only checkpoint: pass --allow_test_checkpoint only for a pipeline check")
    metadata = checkpoint["scene_metadata"]
    seed, pen_override = args.seed, args.pen_usd
    restore_task_options(args, metadata)
    args.seed = seed
    args.pen_usd = pen_override or args.pen_usd
    args.usd = args.usd or Path(metadata["usd"])
    args.rgb = True
    for key in ("width", "height", "control_hz", "physics_hz"):
        setattr(args, key, metadata[key])
    if metadata["asset_fingerprint"] != asset_fingerprint(args.usd):
        raise ValueError("Robot asset differs from the training dataset")
    if metadata["pen_fingerprint"] != hashlib.sha256(args.pen_usd.expanduser().read_bytes()).hexdigest():
        raise ValueError("Pen asset differs from the training dataset")
    sim, scene, joint_ids = make_world(args)
    if list(scene["robot"].joint_names) != metadata["joint_names"]:
        raise ValueError("Robot joint ordering differs from training")
    baseline = numpy_tree(scene.get_state())
    rng = np.random.default_rng(args.seed)
    runner = PolicyRunner(checkpoint, args.device)
    limits = scene["robot"].data.joint_pos_limits.torch[0, joint_ids].cpu().numpy()
    results = []
    for episode in range(args.episodes):
        reset_task(sim, scene, baseline, args, rng)
        runner.reset()
        tracker = LiftTracker(args.lift_height, args.hold_seconds)
        max_clearance, max_hold, steps = 0.0, 0.0, 0
        target = scene["robot"].data.joint_pos.torch[0, joint_ids].cpu().numpy().copy()
        initial_pen = scene["pen"].data.root_pose_w.torch[0].cpu().numpy().tolist()
        for _ in range(max(1, int(args.episode_seconds * args.control_hz))):
            if not app.is_running():
                break
            started = time.monotonic()
            obs = numpy_tree(observation(scene, True))
            # Privileged pen pose in the observation is deliberately never passed to the policy.
            delta = runner.predict(obs["wrist_rgb"], obs["joint_pos"], obs["joint_vel"])
            if not np.isfinite(delta).all():
                raise RuntimeError("Policy predicted a non-finite command")
            goal = obs["joint_pos"][joint_ids] + delta
            target += np.clip(goal - target, -4.8 / args.control_hz, 4.8 / args.control_hz)
            target = np.clip(target, limits[:, 0], limits[:, 1])
            apply_action(scene, target, joint_ids)
            step_world(sim, scene, args)
            metrics = pen_metrics(scene)
            tracker.update(float(metrics["clearance"]), metrics["finger_forces"],
                           float(metrics["vertical_speed"]), 1.0 / args.control_hz)
            max_clearance = max(max_clearance, float(metrics["clearance"]))
            max_hold = max(max_hold, tracker.elapsed)
            steps += 1
            if tracker.achieved:
                break
            time.sleep(max(0.0, 1.0 / args.control_hz - (time.monotonic() - started)))
        result = {"episode": episode, "success": tracker.achieved, "steps": steps,
                  "max_clearance_m": max_clearance, "max_supported_hold_s": max_hold,
                  "initial_pen_pose_xyzw": initial_pen}
        results.append(result)
        print(f"[POLICY] {result}", flush=True)
        if not app.is_running():
            break
    report = {
        "checkpoint": str(args.checkpoint.resolve()), "test_only": checkpoint["test_only"],
        "seed": args.seed, "success_rate": sum(item["success"] for item in results) / len(results),
        "episodes": results, "observation_inputs": ["wrist_rgb_history", "joint_pos", "joint_vel"],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x") as file:
        json.dump(report, file, indent=2)
    print(f"[POLICY] Success rate: {report['success_rate']:.1%}; report: {args.report}", flush=True)


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    app.close(exit_code=1)
    raise
else:
    app.close()
