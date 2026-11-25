"""Train a visual behavior cloning baseline on verified successful pen-lift episodes."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from vision import Demonstrations, VisionPolicy, select_episodes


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
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.history, args.image_size) <= 0 or args.learning_rate <= 0:
        parser.error("Training counts, image size and learning rate must be positive")
    if not 0 <= args.validation_fraction < 1:
        parser.error("validation_fraction must be in [0, 1)")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(4)
    paths = list(dict.fromkeys(p.expanduser().resolve() for p in args.dataset))
    episodes, metadata = select_episodes(paths, args.allow_test_data)
    random.shuffle(episodes)
    if args.validation_fraction and len(episodes) < 2:
        raise ValueError("Need at least two successful episodes for episode-level validation. "
                         "Use --validation_fraction 0 only for a training pipeline check.")
    validation_count = max(1, int(len(episodes) * args.validation_fraction)) if args.validation_fraction else 0
    validation_episodes, train_episodes = episodes[:validation_count], episodes[validation_count:]
    train = Demonstrations(train_episodes, metadata, args.history, args.image_size)
    validation = Demonstrations(validation_episodes, metadata, args.history, args.image_size,
                                train.normalization) if validation_episodes else None
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(validation, batch_size=args.batch_size) if validation is not None else None
    model = VisionPolicy(args.history).to(args.device)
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
    for epoch in range(args.epochs):
        model.train()
        total, count = 0.0, 0
        for images, proprio, labels in train_loader:
            images, proprio, labels = (value.to(args.device) for value in (images, proprio, labels))
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.smooth_l1_loss(model(images, proprio), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(labels)
            count += len(labels)
        train_loss = total / count
        validation_loss = None
        if validation_loader is not None:
            model.eval()
            total, count = 0.0, 0
            with torch.inference_mode():
                for images, proprio, labels in validation_loader:
                    prediction = model(images.to(args.device), proprio.to(args.device))
                    total += float(torch.nn.functional.smooth_l1_loss(prediction, labels.to(args.device))) * len(labels)
                    count += len(labels)
            validation_loss = total / count
        score = train_loss if validation_loss is None else validation_loss
        checkpoint = {
            "schema": "omx-vision-bc-v1", "model": model.state_dict(),
            "history": args.history, "image_size": args.image_size, "normalization": train.normalization,
            "scene_metadata": metadata, "test_only": args.allow_test_data, "epoch": epoch + 1,
            "train_loss": train_loss, "validation_loss": validation_loss,
        }
        torch.save(checkpoint, args.output / "last.pt")
        if score < best:
            best = score
            torch.save(checkpoint, args.output / "best.pt")
        with (args.output / "metrics.jsonl").open("a") as file:
            file.write(json.dumps({"epoch": epoch + 1, "train_loss": train_loss,
                                   "validation_loss": validation_loss}) + "\n")
        print(f"[BC] Epoch {epoch + 1}: train={train_loss:.6f}, validation={validation_loss}", flush=True)
    print(f"[BC] Saved: {args.output / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
