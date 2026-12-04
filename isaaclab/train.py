"""Train a visual behavior cloning baseline on verified successful pen-lift episodes."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from vision import Demonstrations, VisionPolicy, select_episodes, augment_proprioception
from chunk_vision import ChunkDemonstrations, ChunkVisionPolicy
from task import PEN_HOME
from bc_objective import action_loss, augment_images, gripper_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "checkpoints" /
                        datetime.now(timezone.utc).strftime("pen_bc_%Y%m%dT%H%M%S_%f"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--history", type=int, default=3)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--validation_fraction", type=float, default=0.2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow_test_data", action="store_true", help="Pipeline testing only: allow synthetic/unlabelled episodes")
    parser.add_argument("--allow_scripted_data", action="store_true",
                        help="Allow physically verified kinematic expert demonstrations; still require success labels")
    parser.add_argument("--cache_images", action="store_true", help="Cache resized RGB frames in CPU memory")
    parser.add_argument("--policy", choices=("step", "chunk"), default="step")
    parser.add_argument("--chunk_size", type=int, default=32, help="Future absolute targets predicted by chunk BC")
    parser.add_argument("--execute_steps", type=int, default=8, help="Execute this chunk prefix before replanning")
    parser.add_argument("--time_conditioned", action="store_true",
                        help="Chunk BC only: add elapsed episode time for fixed-duration demonstrations")
    parser.add_argument("--episode_start_only", action="store_true",
                        help="Train a whole trajectory from each episode's initial observation only")
    parser.add_argument("--target_offset", type=int, default=0,
                        help="Predict this many control frames ahead, keeping current/past observations only")
    parser.add_argument("--joint_noise_std", type=float, default=0.0,
                        help="Training-only joint observation noise [rad]; preserve absolute action targets")
    parser.add_argument("--velocity_noise_std", type=float, default=0.0,
                        help="Training-only joint velocity observation noise [rad/s]")
    parser.add_argument('--init_checkpoint', type=Path, help='Initialize model weights using an identical architecture/normalization')
    parser.add_argument('--gripper_loss_weight', type=float, default=1.)
    parser.add_argument('--closed_gripper_loss_weight', type=float, default=1.)
    parser.add_argument('--closed_gripper_threshold', type=float, default=.01,
                        help='Training-label angle [rad] defining a closed gripper for loss weighting')
    parser.add_argument('--image_augmentation', action='store_true')
    parser.add_argument('--image_dropout', type=float, default=0.)
    parser.add_argument('--save_every', type=int, default=1)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.history, args.image_size) <= 0 or args.learning_rate <= 0:
        parser.error("Training counts, image size and learning rate must be positive")
    if not 0 <= args.validation_fraction < 1:
        parser.error("validation_fraction must be in [0, 1)")
    if args.target_offset < 0:
        parser.error("target_offset must be nonnegative")
    if args.policy == "chunk" and (args.target_offset or not 1 <= args.execute_steps <= args.chunk_size):
        parser.error("Chunk BC requires target_offset=0 and 1 <= execute_steps <= chunk_size")
    if args.time_conditioned and args.policy != "chunk":
        parser.error("time_conditioned requires policy=chunk")
    if args.episode_start_only and (args.policy != "chunk" or args.execute_steps != args.chunk_size
                                    or args.time_conditioned):
        parser.error("episode_start_only requires policy=chunk, execute_steps=chunk_size and no time_conditioned")
    if any(not math.isfinite(value) or value < 0
           for value in (args.joint_noise_std, args.velocity_noise_std)):
        parser.error("Observation noise standard deviations must be finite and nonnegative")
    if (any(not math.isfinite(v) or v < 1 for v in (args.gripper_loss_weight, args.closed_gripper_loss_weight))
            or not math.isfinite(args.closed_gripper_threshold) or args.closed_gripper_threshold < 0
            or not 0 <= args.image_dropout <= 1 or args.save_every < 1):
        parser.error('Invalid loss weights, closure threshold, image dropout, or save interval')
    if args.policy != 'chunk' and args.closed_gripper_loss_weight != 1.:
        parser.error('Closed gripper loss weighting currently requires absolute chunk targets')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(4)
    paths = list(dict.fromkeys(p.expanduser().resolve() for p in args.dataset))
    episodes, metadata = select_episodes(paths, args.allow_test_data, args.allow_scripted_data)
    if args.episode_start_only and args.chunk_size < max(count for _, _, count in episodes):
        raise ValueError("For episode_start_only, chunk_size must cover the longest selected demonstration")
    random.shuffle(episodes)
    if args.validation_fraction and len(episodes) < 2:
        raise ValueError("Need at least two successful episodes for episode-level validation. "
                         "Use --validation_fraction 0 only for a training pipeline check.")
    validation_count = max(1, int(len(episodes) * args.validation_fraction)) if args.validation_fraction else 0
    validation_episodes, train_episodes = episodes[:validation_count], episodes[validation_count:]
    dataset_class = ChunkDemonstrations if args.policy == "chunk" else Demonstrations
    dataset_options = ({"chunk_size": args.chunk_size, "time_conditioned": args.time_conditioned,
                        "episode_start_only": args.episode_start_only} if args.policy == "chunk"
                       else {"target_offset": args.target_offset})
    train = dataset_class(train_episodes, metadata, args.history, args.image_size,
                          cache_images=args.cache_images, **dataset_options)
    starts = []
    for path, name, _ in train_episodes:
        with h5py.File(path, "r") as file:
            starts.append(file[f"data/{name}/obs/joint_pos"][0, train.joint_ids])
    closest_start = float(np.min(np.max(np.abs(np.asarray(starts) - np.asarray(PEN_HOME)), axis=1)))
    if metadata.get('observation_domain') == 'real':
        print('[BC] REAL camera demonstrations; success labels are human reports, not simulated lift metrics.', flush=True)
    elif closest_start > 0.25:
        print(f"[BC] WARNING: nearest demonstration start differs from policy home by "
              f"{closest_start:.3f} rad (largest joint difference). Record the approach from "
              "the reset pose; a policy trained only near the grasp may fail from home.", flush=True)
    validation = dataset_class(validation_episodes, metadata, args.history, args.image_size,
                               train.normalization, cache_images=args.cache_images,
                               **dataset_options) if validation_episodes else None
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(validation, batch_size=args.batch_size) if validation is not None else None
    model = (ChunkVisionPolicy(args.history, args.chunk_size, args.time_conditioned) if args.policy == "chunk"
             else VisionPolicy(args.history)).to(args.device)
    if args.init_checkpoint:
        initial = torch.load(args.init_checkpoint, map_location=args.device, weights_only=True)
        fields = dict(history=args.history, image_size=args.image_size, time_conditioned=args.time_conditioned,
                      episode_start_only=args.episode_start_only, chunk_size=args.chunk_size if args.policy == 'chunk' else 1)
        expected_schema = 'omx-vision-chunk-bc-v1' if args.policy == 'chunk' else 'omx-vision-bc-v1'
        if initial['schema'] != expected_schema or any(initial.get(k, False) != v for k, v in fields.items()):
            raise ValueError('Initialization checkpoint architecture differs')
        if initial['test_only'] and not args.allow_test_data:
            raise ValueError('Cannot initialize a demonstrated policy from a test-only checkpoint')
        for key in train.normalization:
            if not np.allclose(initial['normalization'][key], train.normalization[key], atol=1e-6):
                raise ValueError('Initialization requires matching dataset normalization')
        model.load_state_dict(initial['model'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    args.output.mkdir(parents=True, exist_ok=False)
    configuration = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    configuration["dataset"] = [str(path) for path in args.dataset]
    configuration["training_episodes"] = train_episodes
    configuration["validation_episodes"] = validation_episodes
    (args.output / "config.json").write_text(json.dumps(configuration, indent=2))
    print(f"[BC] Train episodes={len(train_episodes)}, validation episodes={len(validation_episodes)}, "
          f"training samples={len(train)}, device={args.device}", flush=True)
    if args.allow_test_data:
        print("[BC] TEST DATA ENABLED: this checkpoint is not a demonstrated pen-lifting policy.", flush=True)
    best = float("inf")
    def objective(prediction, labels):
        return action_loss(prediction, labels, train.normalization, args.gripper_loss_weight,
                           args.closed_gripper_loss_weight, args.closed_gripper_threshold)
    for epoch in range(args.epochs):
        model.train()
        total, count = 0.0, 0
        for images, proprio, labels in train_loader:
            images, proprio, labels = (value.to(args.device) for value in (images, proprio, labels))
            if args.image_augmentation or args.image_dropout:
                images = augment_images(images, args.image_dropout)
            proprio, labels = augment_proprioception(proprio, labels, train.normalization,
                                                    train.joint_ids, args.joint_noise_std,
                                                    args.velocity_noise_std, absolute_targets=args.policy == "chunk")
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(images, proprio), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(labels)
            count += len(labels)
        train_loss = total / count
        validation_loss = None
        validation_full_loss = None
        closure = dict(closed_count=0, closed_abs_error_sum=0., closed_underclosure_sum=0.)
        if validation_loader is not None:
            model.eval()
            total, full_total, count = 0.0, 0.0, 0
            with torch.inference_mode():
                for images, proprio, labels in validation_loader:
                    prediction = model(images.to(args.device), proprio.to(args.device))
                    labels = labels.to(args.device)
                    if args.policy == 'chunk':
                        measured = gripper_metrics(prediction, labels, train.normalization, args.closed_gripper_threshold)
                        for key in closure:
                            closure[key] += measured[key]
                    full_total += float(torch.nn.functional.smooth_l1_loss(prediction, labels)) * len(labels)
                    if args.policy == "chunk":
                        prediction, labels = prediction[:, :args.execute_steps], labels[:, :args.execute_steps]
                    total += float(objective(prediction, labels)) * len(labels)
                    count += len(labels)
            validation_loss = total / count
            validation_full_loss = full_total / count
        closure_metrics = dict(
            validation_closed_gripper_mae_rad=(closure['closed_abs_error_sum'] / closure['closed_count']
                                             if closure['closed_count'] else None),
            validation_underclosure_rad=(closure['closed_underclosure_sum'] / closure['closed_count']
                                         if closure['closed_count'] else None))
        score = train_loss if validation_loss is None else validation_loss
        checkpoint = {
            "schema": "omx-vision-chunk-bc-v1" if args.policy == "chunk" else "omx-vision-bc-v1",
            "model": model.state_dict(),
            "history": args.history, "image_size": args.image_size, "normalization": train.normalization,
            "scene_metadata": metadata, "test_only": args.allow_test_data, "epoch": epoch + 1,
            "target_offset": args.target_offset,
            "chunk_size": args.chunk_size if args.policy == "chunk" else 1,
            "execute_steps": args.execute_steps if args.policy == "chunk" else 1,
            "time_conditioned": args.time_conditioned,
            "episode_start_only": args.episode_start_only,
            "max_time_step": max(count for _, _, count in train_episodes) - 1,
            "observation_noise": {"joint_std_rad": args.joint_noise_std,
                                  "velocity_std_rad_s": args.velocity_noise_std},
            "train_loss": train_loss, "validation_loss": validation_loss,
            "validation_full_loss": validation_full_loss,
            "validation_scope": "executed_prefix" if args.policy == "chunk" else "full_output",
            'training_objective': dict(gripper_weight=args.gripper_loss_weight,
                                       closed_weight=args.closed_gripper_loss_weight,
                                       closed_label_threshold_rad=args.closed_gripper_threshold),
            'image_augmentation': dict(photometric=args.image_augmentation, dropout=args.image_dropout),
            **closure_metrics,
        }
        if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
            torch.save(checkpoint, args.output / "last.pt")
        if score < best:
            best = score
            torch.save(checkpoint, args.output / "best.pt")
        with (args.output / "metrics.jsonl").open("a") as file:
            file.write(json.dumps({"epoch": epoch + 1, "train_loss": train_loss,
                                   "validation_loss": validation_loss,
                                   "validation_full_loss": validation_full_loss, **closure_metrics}) + "\n")
        print(f"[BC] Epoch {epoch + 1}: train={train_loss:.6f}, validation={validation_loss}", flush=True)
    print(f"[BC] Saved: {args.output / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
