"""Collect OMX demonstrations from a local ROS relay, or generate a marked smoke-test episode."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import queue
import sys
import threading
import time

from isaaclab.app import AppLauncher
from task import LiftTracker, add_task_arguments, task_metadata

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset", type=Path, default=None)
parser.add_argument("--input_source", choices=("udp", "sine"), default="udp")
parser.add_argument("--port", type=int, default=15339)
parser.add_argument("--command_timeout", type=float, default=0.5)
parser.add_argument("--auto_start", action="store_true")
parser.add_argument("--max_steps", type=int, default=0, help="Exit after this many control ticks; 0 means unlimited")
parser.add_argument("--episode_length", type=int, default=0, help="Save an unlabelled episode after N samples")
# Keep physics imports after the app starts.
parser.add_argument("--usd", type=Path, default=Path(__file__).resolve().parents[1] /
                    "open_manipulator_description/urdf/omx_f/omx_f/omx_f.usda")
parser.add_argument("--control_hz", type=int, default=30)
parser.add_argument("--physics_hz", type=int, default=None,
                    help="Physics rate; default 480 for pen_lift, 120 for cube")
parser.add_argument("--rgb", action="store_true")
parser.add_argument("--width", type=int, default=320)
parser.add_argument("--height", type=int, default=240)
parser.add_argument("--layout", choices=("quad", "default"), default="quad",
                    help="Kit GUI layout: four teleoperation cameras or the standard editor")
add_task_arguments(parser)
parser.add_argument("--auto_save_success", action="store_true", help="Save and stop recording after verified pen lift")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.physics_hz is None:
    args.physics_hz = 480 if args.task == "pen_lift" else 120
args.rgb = args.rgb or args.task == "pen_lift"
args.enable_cameras = args.enable_cameras or args.rgb
if args.command_timeout <= 0 or args.max_steps < 0 or args.episode_length < 0:
    parser.error("Timeout must be positive; step counts must be nonnegative")
if not sys.stdin.isatty() and not args.max_steps:
    parser.error("Non-interactive recording requires --max_steps")
if args.dataset is not None and args.dataset.expanduser().exists():
    parser.error("Dataset already exists; choose a new filename")
launcher = AppLauncher(args)
app = launcher.app
args.teleop_quad = not launcher._headless and args.layout == "quad"

import numpy as np

from commands import CommandReceiver, JOINT_NAMES
from dataset import DemoWriter, numpy_tree
from scene import apply_action, asset_fingerprint, make_world, observation, pen_metrics, reset_task, step_world


def main():
    sim, scene, joint_ids = make_world(args)
    display = None
    if args.teleop_quad:
        from teleop_view import TeleopView
        display = TeleopView()
    initial = numpy_tree(scene.get_state())
    metadata = {
        "control_hz": args.control_hz, "physics_hz": args.physics_hz,
        "action_joint_names": list(JOINT_NAMES), "joint_names": list(scene["robot"].joint_names),
        "usd": str(args.usd.expanduser().resolve()), "rgb": args.rgb,
        "width": args.width, "height": args.height, "input_source": args.input_source,
        "quaternion_order": "xyzw", "action_units": "rad", "observation_alignment": "before_action",
        "state_alignment": "after_action", "asset_overrides": "omx_runtime_v1",
        "isaaclab_version": "3.0", "created_utc": datetime.now(timezone.utc).isoformat(),
        "asset_fingerprint": asset_fingerprint(args.usd),
        "task_options": task_metadata(args),
    }
    if args.task == "pen_lift":
        import hashlib
        metadata["pen_fingerprint"] = hashlib.sha256(args.pen_usd.expanduser().read_bytes()).hexdigest()
    path = args.dataset or Path(__file__).parent / "datasets" / (
        datetime.now(timezone.utc).strftime("omx_%Y%m%dT%H%M%S_%f.hdf5"))
    receiver = CommandReceiver(args.port) if args.input_source == "udp" else None
    try:
        writer = DemoWriter(path, metadata)
    except Exception:
        if receiver:
            receiver.close()
        raise
    events = queue.SimpleQueue()

    def console():
        for line in sys.stdin:
            events.put(line.strip().lower())

    threading.Thread(target=console, daemon=True).start()
    print(f"[OMX] Dataset: {path}", flush=True)
    print("[OMX] Terminal commands + Enter: r=start, s=save success, f=save failure, "
          "u=save unlabelled, d=discard, reset=reset scene, q=quit", flush=True)
    print("[OMX] GUI Play is automatic. Existing OmniGraphs are not loaded.", flush=True)
    armed = args.auto_start
    home_target = scene["robot"].data.joint_pos.torch[0, joint_ids].cpu().numpy().copy()
    target = home_target.copy()
    tracker = None
    rng = np.random.default_rng(args.seed)
    limits = scene["robot"].data.joint_pos_limits.torch[0, joint_ids].cpu().numpy()
    ticks = 0
    stale = False
    try:
        while app.is_running() and (not args.max_steps or ticks < args.max_steps):
            start = time.monotonic()
            while not events.empty():
                event = events.get()
                if event == "q":
                    return
                if event == "r":
                    armed = True
                elif event in ("s", "f", "u"):
                    if event == "s" and args.task == "pen_lift" and (tracker is None or not tracker.achieved):
                        print("[OMX] Lift not verified: keep lifting, or save with f/u.", flush=True)
                        continue
                    writer.finish({"s": True, "f": False, "u": None}[event])
                    armed = False
                    print(f"[OMX] Saved episodes: {writer.count}", flush=True)
                elif event == "d":
                    writer.discard()
                    armed = False
                elif event == "reset":
                    if writer.pending is not None:
                        print("[OMX] Save/discard before reset.", flush=True)
                    else:
                        reset_task(sim, scene, initial, args, rng)
                        target = scene["robot"].data.joint_pos.torch[0, joint_ids].cpu().numpy().copy()
                        armed = False
            if args.input_source == "sine":
                command = home_target + np.array([
                    0.15 * np.sin(ticks / args.control_hz), 0, 0, 0, 0, 0], dtype=np.float32)
                age = 0.0
            else:
                command, age = receiver.poll()
            valid = command is not None and age <= args.command_timeout
            if not valid and not stale:
                print("[OMX] Waiting for fresh leader commands; holding target and pausing dataset samples.", flush=True)
                if writer.pending is not None:
                    writer.finish()
                    print("[OMX] Command timeout: saved an unlabelled episode; resume starts a new one.", flush=True)
            if valid and stale:
                print("[OMX] Leader commands received.", flush=True)
            stale = not valid
            if valid:
                # Match the configured simulated joint velocity limit without teleporting state.
                target += np.clip(np.asarray(command) - target, -4.8 / args.control_hz, 4.8 / args.control_hz)
                target = np.clip(target, limits[:, 0], limits[:, 1])
            if armed and valid and writer.pending is None:
                if args.task == "pen_lift" and float(pen_metrics(scene)["clearance"]) >= args.lift_height:
                    armed = False
                    print("[OMX] Pen is already lifted. Reset and record the approach before lifting.", flush=True)
                    continue
                writer.start(scene.get_state())
                tracker = LiftTracker(args.lift_height, args.hold_seconds) if args.task == "pen_lift" else None
                print("[OMX] Recording started.", flush=True)
            recording = writer.pending is not None and valid
            # Snapshot before stepping: action[t] must train against obs[t], not obs[t+1].
            obs = numpy_tree(observation(scene, args.rgb)) if recording else None
            apply_action(scene, target, joint_ids)
            step_world(sim, scene, args)
            metrics = pen_metrics(scene) if args.task == "pen_lift" else None
            if metrics is not None:
                if recording:
                    tracker.update(float(metrics["clearance"]), metrics["finger_forces"],
                                   float(metrics["vertical_speed"]), 1.0 / args.control_hz)
                metrics["lift_success"] = np.asarray(tracker.achieved if tracker else False)
                if ticks % args.control_hz == 0:
                    print(f"[OMX] Pen clearance={float(metrics['clearance']):.3f} m; "
                          f"finger forces={metrics['finger_forces']}; lift={bool(metrics['lift_success'])}", flush=True)
            if recording:
                sample = {
                    "actions": target.copy(), "obs": obs, "states": scene.get_state(),
                    "source_commands": np.asarray(command, dtype=np.float32),
                    "time": np.asarray(ticks / args.control_hz, dtype=np.float64),
                    "command_age": np.asarray(age, dtype=np.float32),
                }
                if metrics is not None:
                    sample["task"] = metrics
                writer.append(sample)
                if args.auto_save_success and tracker is not None and tracker.achieved:
                    writer.finish(success=True)
                    armed = False
                    print("[OMX] Verified pen lift saved. Reset for the next demonstration.", flush=True)
                elif args.episode_length and writer.samples >= args.episode_length:
                    writer.finish()
                    armed = False
            ticks += 1
            # ROS input is real-time; do not run simulation faster than the leader.
            time.sleep(max(0.0, 1.0 / args.control_hz - (time.monotonic() - start)))
    except KeyboardInterrupt:
        pass
    finally:
        writer.close()
        if receiver:
            receiver.close()
        if display:
            display.close()
        print(f"[OMX] Finished: {writer.count} saved episodes -> {path}", flush=True)


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    app.close(exit_code=1)
    raise
else:
    app.close()
