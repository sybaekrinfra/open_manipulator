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
parser.add_argument("--reset_mode", choices=("home", "demo"), default="home",
                    help="Start at nominal home or a recorded demonstration's initial state")
parser.add_argument("--demo_dataset", type=Path, default=None)
parser.add_argument("--demo_episode", default="demo_0")
parser.add_argument("--randomize_demo_pen", action="store_true",
                    help="With demo reset, randomize pen XY/yaw instead of using its recorded pose")
parser.add_argument("--action_source", choices=("policy", "recorded"), default="policy",
                    help="Use recorded only to check whether the original demonstration replays successfully")
parser.add_argument("--audit_contacts", action="store_true", help="Log PhysX pen/finger separation and per-frame joint commands")
parser.add_argument("--execute_steps", type=int, default=None,
                    help="Override the executed prefix length for a chunk checkpoint")
parser.add_argument("--report", type=Path, default=Path(__file__).parent / "reports" /
                    datetime.now(timezone.utc).strftime("pen_eval_%Y%m%dT%H%M%S_%f.json"))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.episodes <= 0 or args.episode_seconds <= 0:
    parser.error("episodes and episode_seconds must be positive")
if args.report.exists():
    parser.error("Report already exists; choose a new filename")
if args.reset_mode == "demo" and args.demo_dataset is None:
    parser.error("--reset_mode demo requires --demo_dataset")
if args.reset_mode != "demo" and (args.demo_dataset is not None or args.randomize_demo_pen):
    parser.error("Demo reset options require --reset_mode demo")
if args.action_source == "recorded" and (args.reset_mode != "demo" or args.randomize_demo_pen):
    parser.error("Recorded action checks require demo reset with a fixed pen")
args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np
import torch

from dataset import numpy_tree
from scene import apply_action, asset_fingerprint, make_world, observation, pen_metrics, reset_task, restore_state, step_world
from evaluation import load_demo_start
from task import LiftTracker, restore_task_options
from vision import make_policy_runner


def main():
    checkpoint = torch.load(args.checkpoint.expanduser(), map_location="cpu", weights_only=True)
    if checkpoint.get("schema") not in ("omx-vision-bc-v1", "omx-vision-chunk-bc-v1"):
        raise ValueError("Unknown checkpoint format")
    if args.execute_steps is not None:
        if checkpoint["schema"] != "omx-vision-chunk-bc-v1" or not 1 <= args.execute_steps <= checkpoint["chunk_size"]:
            raise ValueError("execute_steps override requires a chunk checkpoint and a value in [1, chunk_size]")
        checkpoint["execute_steps"] = args.execute_steps
    if checkpoint["test_only"] and not args.allow_test_checkpoint:
        raise ValueError("Test-only checkpoint: pass --allow_test_checkpoint only for a pipeline check")
    metadata = checkpoint["scene_metadata"]
    if metadata.get('observation_domain') == 'real':
        raise ValueError('Real-camera checkpoints require real observation/deploy evaluation; simulation assets are not specified')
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
    if args.reset_mode == "demo":
        baseline = load_demo_start(args.demo_dataset, args.demo_episode, metadata)
        print(f"[POLICY] Controlled demo-start evaluation: {args.demo_dataset}:{args.demo_episode}; "
              f"fixed pen={not args.randomize_demo_pen}. This tests only the chosen recorded start.", flush=True)
    recorded_actions = None
    if args.action_source == "recorded":
        import h5py
        with h5py.File(args.demo_dataset, "r") as file:
            recorded_actions = file[f"data/{args.demo_episode}/actions"][()]
        if (recorded_actions.ndim != 2 or recorded_actions.shape[1] != len(joint_ids)
                or not len(recorded_actions) or not np.isfinite(recorded_actions).all()):
            raise ValueError("Recorded commands must be a nonempty finite array of six joint targets")
        print("[POLICY] REPLAY CHECK: recorded commands, not learned policy performance.", flush=True)
    rng = np.random.default_rng(args.seed)
    runner = make_policy_runner(checkpoint, args.device)
    audit = None
    if args.audit_contacts:
        from contact_audit import ContactAudit
        audit = ContactAudit()
        args.contact_auditor = audit
    limits = scene["robot"].data.joint_pos_limits.torch[0, joint_ids].cpu().numpy()
    results = []
    for episode in range(args.episodes):
        if audit:
            audit.reset()
        if args.reset_mode == "demo" and not args.randomize_demo_pen:
            restore_state(sim, scene, baseline)
            apply_action(scene, baseline["articulation"]["robot"]["joint_position"][0, joint_ids], joint_ids)
        else:
            reset_task(sim, scene, baseline, args, rng)
        runner.reset()
        if audit:
            audit.reset()
        tracker = LiftTracker(args.lift_height, args.hold_seconds)
        max_clearance, max_hold, steps = 0.0, 0.0, 0
        target = scene["robot"].data.joint_pos.torch[0, joint_ids].cpu().numpy().copy()
        initial_pen = scene["pen"].data.root_pose_w.torch[0].cpu().numpy().tolist()
        initial_joints = scene["robot"].data.joint_pos.torch[0].cpu().numpy().tolist()
        max_forces = np.zeros(2)
        horizon = max(1, int(args.episode_seconds * args.control_hz))
        if recorded_actions is not None:
            horizon = min(horizon, len(recorded_actions))
        for tick in range(horizon):
            if not app.is_running():
                break
            started = time.monotonic()
            obs = numpy_tree(observation(scene, True))
            # Privileged pen pose in the observation is deliberately never passed to the policy.
            if recorded_actions is None:
                delta = runner.predict(obs["wrist_rgb"], obs["joint_pos"], obs["joint_vel"])
                if not np.isfinite(delta).all():
                    raise RuntimeError("Policy predicted a non-finite command")
                goal = obs["joint_pos"][joint_ids] + delta
                target += np.clip(goal - target, -4.8 / args.control_hz, 4.8 / args.control_hz)
            else:
                target = recorded_actions[tick].copy()
            target = np.clip(target, limits[:, 0], limits[:, 1])
            apply_action(scene, target, joint_ids)
            if audit:
                audit.begin_frame(tick)
            step_world(sim, scene, args)
            metrics = pen_metrics(scene)
            if audit:
                audit.current.update(target_rad=target.tolist(),
                                     actual_rad=scene["robot"].data.joint_pos.torch[0, joint_ids].cpu().numpy().tolist(),
                                     clearance_m=float(metrics["clearance"]),
                                     finger_forces_n=metrics["finger_forces"].tolist())
            max_forces = np.maximum(max_forces, metrics["finger_forces"])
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
                  "initial_pen_pose_xyzw": initial_pen, "initial_joint_pos": initial_joints,
                  "final_joint_pos": scene["robot"].data.joint_pos.torch[0].cpu().numpy().tolist(),
                  "max_finger_forces_n": max_forces.tolist(),
                  "plan_predictions": 0 if recorded_actions is not None else getattr(runner, "inference_count", steps)}
        results.append(result)
        if audit:
            result["contact_audit"] = audit.summary()
        label = "POLICY" if recorded_actions is None else "REPLAY CHECK"
        print(f"[{label}] { {key: value for key, value in result.items() if key != 'contact_audit'} }", flush=True)
        if not app.is_running():
            break
    report = {
        "checkpoint": str(args.checkpoint.resolve()), "test_only": checkpoint["test_only"],
        "seed": args.seed, "success_rate": sum(item["success"] for item in results) / len(results),
        "episodes": results,
        "observation_inputs": (["initial_wrist_rgb_history", "initial_joint_pos", "initial_joint_vel"]
                               if checkpoint.get("episode_start_only") else
                               ["wrist_rgb_history", "joint_pos", "joint_vel"]
                               + (["elapsed_episode_time"] if checkpoint.get("time_conditioned") else []))
                               if recorded_actions is None else [],
        "action_source": args.action_source,
        "reset_mode": args.reset_mode,
        "demo_dataset": str(args.demo_dataset.resolve()) if args.demo_dataset else None,
        "demo_episode": args.demo_episode if args.reset_mode == "demo" else None,
        "fixed_demo_pen": args.reset_mode == "demo" and not args.randomize_demo_pen,
        "training_input_source": metadata.get("input_source"),
        "target_offset": checkpoint.get("target_offset", 0),
        "policy_schema": checkpoint["schema"],
        "chunk_size": checkpoint.get("chunk_size", 1),
        "execute_steps": checkpoint.get("execute_steps", 1),
        "time_conditioned": checkpoint.get("time_conditioned", False),
        "episode_start_only": checkpoint.get("episode_start_only", False),
        "expert_uses_privileged_pen_pose": metadata.get("scripted_expert", {}).get("uses_privileged_pen_pose", False),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x") as file:
        json.dump(report, file, indent=2)
    print(f"[{label}] Success rate: {report['success_rate']:.1%}; report: {args.report}", flush=True)


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    app.close(exit_code=1)
    raise
else:
    app.close()
