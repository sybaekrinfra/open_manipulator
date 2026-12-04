"""Train/evaluate visual residual PPO on a frozen pen BC checkpoint, simulation only."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from isaaclab.app import AppLauncher
from residual_ppo import SCHEMA, ResidualActorCritic, ppo_update
from task import restore_task_options


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "evaluate"), default="train")
    # AppLauncher probes parse_known_args before installing its own --help.
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--bc_checkpoint", type=Path, help="Start a new residual policy from visual BC")
    inputs.add_argument("--checkpoint", type=Path, help="Evaluate or resume a saved residual PPO checkpoint")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=200, help="Additional PPO updates")
    parser.add_argument("--rollout_steps", type=int, default=256)
    parser.add_argument("--ppo_epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=.99)
    parser.add_argument("--gae_lambda", type=float, default=.95)
    parser.add_argument("--episode_seconds", type=float, default=None)
    parser.add_argument("--residual_scale", type=float, nargs=6, default=None, metavar="RAD")
    parser.add_argument("--position_jitter", type=float, default=None, help="Override reset XY jitter [m]")
    parser.add_argument("--yaw_jitter", type=float, default=None, help="Override reset yaw jitter [rad]")
    parser.add_argument("--randomize_physics", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--reset_mode", choices=("home", "train_demo", "mixed"), default=None)
    parser.add_argument("--eval_reset", choices=("home", "validation"), default="home")
    parser.add_argument("--eval_interval", type=int, default=10)
    parser.add_argument("--eval_episodes", type=int, default=3)
    parser.add_argument("--eval_seed", type=int, default=1000)
    parser.add_argument("--initial_eval", action=argparse.BooleanOptionalAction, default=True,
                        help="Run BC and initial residual evaluations before training")
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--audit_contacts", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.bc_checkpoint is None and args.checkpoint is None:
        parser.error("Supply --bc_checkpoint for BC initialization or --checkpoint for residual PPO")
    if min(args.iterations, args.rollout_steps, args.ppo_epochs, args.batch_size,
           args.eval_interval, args.eval_episodes) <= 0 or args.rollout_steps < 2:
        parser.error("Counts must be positive, rollout_steps must be at least 2")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning_rate must be finite and positive")
    if not 0 < args.gamma <= 1 or not 0 <= args.gae_lambda <= 1:
        parser.error("gamma must be in (0,1], gae_lambda in [0,1]")
    if args.mode == "train" and args.audit_contacts:
        parser.error("Use audit_contacts with evaluate; full substep audit is expensive during training")
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
        args.output = Path(__file__).parent / ("checkpoints" if args.mode == "train" else "reports") / (
            f"pen_rl_{stamp}" if args.mode == "train" else f"pen_rl_eval_{stamp}.json")
    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    return args, parser


def load_inputs(args, parser):
    saved = None
    path = (args.checkpoint or args.bc_checkpoint).expanduser().resolve()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if args.checkpoint:
        if checkpoint.get("schema") != SCHEMA:
            parser.error("--checkpoint requires residual PPO; use --bc_checkpoint for a BC model")
        saved, bc = checkpoint, checkpoint["bc_checkpoint"]
        references = saved["reset_references"]
    else:
        bc = checkpoint
        config_path = path.parent / "config.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        references = {"training": config.get("training_episodes", []),
                      "validation": config.get("validation_episodes", [])}
    if bc.get("schema") not in ("omx-vision-bc-v1", "omx-vision-chunk-bc-v1") or bc.get("test_only", True):
        parser.error("A genuine, non-test visual BC checkpoint is required")
    if bc["scene_metadata"]["task_options"]["task"] != "pen_lift":
        parser.error("This environment supports pen_lift only")
    saved_config = saved["configuration"] if saved else {}
    for key, fallback in (("randomize_physics", False),
                          ("residual_scale", [.25, .35, .35, .35, .25, .35]),
                          ("reset_mode", "mixed" if references["training"] else "home")):
        if getattr(args, key) is None:
            setattr(args, key, saved_config.get(key, fallback))
    if args.reset_mode != "home" and not references["training"]:
        parser.error("Training demo resets require training_episodes in the BC config.json")
    if args.eval_reset == "validation" and not references["validation"]:
        parser.error("Validation resets require validation_episodes in the BC config.json")
    # Prevent an edited configuration from silently using held-out starts in training.
    training = {tuple(item[:2]) for item in references["training"]}
    validation = {tuple(item[:2]) for item in references["validation"]}
    if training & validation:
        parser.error("Training and validation reset references overlap")
    if len(bc["scene_metadata"]["joint_names"]) != 7:
        parser.error("Expected seven robot joints, including the mimic finger")
    if any(not math.isfinite(v) or v <= 0 or v > 1 for v in args.residual_scale):
        parser.error("Each residual scale must be finite and in (0,1] radians")
    if args.episode_seconds is None:
        args.episode_seconds = saved_config.get("episode_seconds", max(
            15.0, bc.get("chunk_size", 1) / bc["scene_metadata"]["control_hz"] + 5))
    if not math.isfinite(args.episode_seconds) or args.episode_seconds <= 0:
        parser.error("episode_seconds must be finite and positive")
    seed = args.seed
    jitter_overrides = {key: getattr(args, key) if getattr(args, key) is not None else saved_config.get(key)
                        for key in ("position_jitter", "yaw_jitter")}
    restore_task_options(args, bc["scene_metadata"])
    args.seed = seed
    for key, value in jitter_overrides.items():
        if value is not None:
            if not math.isfinite(value) or value < 0:
                parser.error(f"{key} must be finite and nonnegative")
            setattr(args, key, value)
    for key in ("control_hz", "physics_hz", "width", "height"):
        setattr(args, key, bc["scene_metadata"][key])
    args.usd = Path(bc["scene_metadata"]["usd"])
    args.rgb = args.enable_cameras = True
    args.episode_steps = max(1, math.ceil(args.episode_seconds * args.control_hz))
    return bc, references, saved, {"input": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@torch.no_grad()
def evaluate(env, model, args, bc_only=False):
    from dataset import numpy_tree

    if not hasattr(env, "evaluation_starts"):
        env.evaluation_starts = {}
    episodes = []
    for index in range(args.eval_episodes):
        reference = None
        if args.eval_reset == "validation":
            references = env.reset_references["validation"]
            reference = references[index % len(references)]
        key = (args.eval_seed + index, args.eval_reset, tuple(reference[:2]) if reference else None)
        state = env.reset(args.eval_seed + index, args.eval_reset, reference,
                          paired_state=env.evaluation_starts.get(key))
        if key not in env.evaluation_starts:
            env.evaluation_starts[key] = numpy_tree(env.scene.get_state())
        while True:
            if not app.is_running():
                raise RuntimeError("Simulation closed before evaluation completed")
            if bc_only:
                latent = np.zeros(6, dtype=np.float32)
            else:
                # Actor inference has no access to the privileged critic state.
                actor = torch.as_tensor(state[0], device=args.device)[None]
                latent = model.actor(actor)[0].cpu().numpy()
            state, _, terminated, truncated, result = env.step(latent)
            if terminated or truncated:
                result.update(episode=index, seed=args.eval_seed + index)
                episodes.append(result)
                print(f"[RL EVAL] {'BC' if bc_only else 'BC+PPO'} episode={index} "
                      f"success={result['success']} height={result['max_clearance_m']:.4f} "
                      f"return={result['return']:.3f}", flush=True)
                break
    return {"episodes": episodes, "success_rate": float(np.mean([e["success"] for e in episodes])),
            "mean_return": float(np.mean([e["return"] for e in episodes]))}


def configuration(args):
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
            if key != "contact_auditor"}


def train(env, model, bc, references, saved, provenance, args):
    args.output.mkdir(parents=True, exist_ok=False)
    config = configuration(args)
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate
    completed = saved["iteration"] if saved else 0
    total_steps = saved["total_steps"] if saved else 0
    baseline = evaluate(env, model, args, bc_only=True) if args.initial_eval else None
    initial = evaluate(env, model, args) if args.initial_eval else None
    (args.output / "initial_evaluation.json").write_text(json.dumps({"bc_only": baseline, "residual": initial}, indent=2))
    best_score = (initial["success_rate"], initial["mean_return"]) if initial else (-1., -float("inf"))

    def save(name, iteration, evaluation):
        payload = {"schema": SCHEMA, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                   "bc_checkpoint": bc, "reset_references": references, "configuration": config,
                   "iteration": iteration, "total_steps": total_steps, "evaluation": evaluation,
                   "bc_baseline": baseline, "provenance": provenance,
                   "actor_inputs": ["wrist_rgb_history_frozen_bc_features", "joint_pos", "joint_vel",
                                    "bc_target", "previous_residual", "phase"],
                   "critic_only_inputs": ["pen_relative_pose", "pen_velocity", "finger_forces",
                                          "clearance", "hold_duration", "tcp_position"],
                   "test_only": False}
        # Atomic replacement leaves the preceding checkpoint intact if interrupted.
        temporary = args.output / (name + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(args.output / name)

    save("best.pt", completed, initial)
    save("last.pt", completed, initial)
    episode_counter = 0
    state = env.reset(args.seed, args.reset_mode)
    last_evaluation = initial
    for iteration in range(completed + 1, completed + args.iterations + 1):
        started = time.monotonic()
        rows, results = [], []
        for _ in range(args.rollout_steps):
            if not app.is_running():
                raise RuntimeError("Simulation closed; use last.pt from the last completed update")
            actor, critic = (torch.as_tensor(x, device=args.device)[None] for x in state)
            with torch.no_grad():
                latent, log_prob, value = model.sample(actor, critic)
            next_state, reward, terminated, truncated, result = env.step(latent[0].cpu().numpy())
            with torch.no_grad():
                next_value = model.value(torch.as_tensor(next_state[1], device=args.device)[None])[0]
            rows.append({"actor": actor[0], "critic": critic[0], "latent": latent[0],
                         "log_prob": log_prob[0], "value": value[0], "next_value": next_value,
                         "reward": torch.tensor(reward, device=args.device),
                         "terminated": torch.tensor(terminated, device=args.device),
                         "boundary": torch.tensor(terminated or truncated, device=args.device)})
            total_steps += 1
            if terminated or truncated:
                results.append(result)
                episode_counter += 1
                state = env.reset(args.seed + episode_counter, args.reset_mode)
            else:
                state = next_state
        rollout = {key: torch.stack([row[key] for row in rows]) for key in rows[0]}
        metrics = ppo_update(model, optimizer, rollout, args.ppo_epochs, args.batch_size,
                             args.gamma, args.gae_lambda)
        record = {"iteration": iteration, "total_steps": total_steps, **metrics,
                  "completed_episodes": len(results), "episodes": results,
                  "elapsed_seconds": time.monotonic() - started}
        due = iteration % args.eval_interval == 0 or iteration == completed + args.iterations
        if due:
            last_evaluation = evaluate(env, model, args)
            score = (last_evaluation["success_rate"], last_evaluation["mean_return"])
            record["evaluation"] = last_evaluation
            if score > best_score:
                best_score = score
                save("best.pt", iteration, last_evaluation)
            # Evaluation used the same simulator; start a fresh training episode.
            episode_counter += 1
            state = env.reset(args.seed + episode_counter, args.reset_mode)
        save("last.pt", iteration, last_evaluation if due else None)
        with (args.output / "metrics.jsonl").open("a") as file:
            file.write(json.dumps(record) + "\n")
        print(f"[PPO] iteration={iteration} steps={total_steps} loss={metrics['loss']:.4f} "
              f"episodes={len(results)} seconds={record['elapsed_seconds']:.1f}", flush=True)
    print(f"[PPO] Saved {args.output}; best evaluation success={best_score[0]:.1%}. "
          "Evaluate on unused seeds before claiming improvement.", flush=True)


def main(args, bc, references, saved, provenance):
    from residual_env import ResidualEnvironment
    from scene import asset_fingerprint

    metadata = bc["scene_metadata"]
    if metadata["asset_fingerprint"] != asset_fingerprint(args.usd):
        raise ValueError("Robot asset differs from BC training")
    if metadata["pen_fingerprint"] != hashlib.sha256(args.pen_usd.read_bytes()).hexdigest():
        raise ValueError("Pen asset differs from BC training")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = ResidualActorCritic().to(args.device)
    if saved:
        model.load_state_dict(saved["model"])
    env = ResidualEnvironment(args, bc, references)
    if args.mode == "train":
        train(env, model, bc, references, saved, provenance, args)
    else:
        report = {"schema": SCHEMA, "provenance": provenance, "configuration": configuration(args),
                  "actor_uses_privileged_pen_state": False,
                  "paired_initial_states": True,
                  "bc_only": evaluate(env, model, args, bc_only=True),
                  "bc_plus_residual": evaluate(env, model, args)}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as file:
            json.dump(report, file, indent=2)
        print(f"[RL EVAL] Comparison report: {args.output}", flush=True)


if __name__ == "__main__":
    args, parser = arguments()
    bc, references, saved, provenance = load_inputs(args, parser)
    app = AppLauncher(args).app
    try:
        main(args, bc, references, saved, provenance)
    except Exception:
        import traceback
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    else:
        app.close()
