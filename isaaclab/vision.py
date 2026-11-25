"""A small image + proprioception behavior cloning baseline, without pretrained downloads."""

from __future__ import annotations

from collections import deque
import json

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from dataset import open_dataset


class VisionPolicy(nn.Module):
    """Predict normalized six-joint target deltas from RGB history and 14 joint features."""

    def __init__(self, history=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3 * history, 24, 5, 2, 2), nn.ReLU(),
            nn.Conv2d(24, 48, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(48, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(1024 + 14, 256), nn.ReLU(),
                                  nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 6))

    def forward(self, images, proprio):
        return self.head(torch.cat((self.encoder(images), proprio), dim=-1))


def prepare_images(images, image_size):
    """Convert [..., H, W, RGB] uint8 frames to normalized NCHW float tensors."""
    tensor = torch.as_tensor(np.asarray(images).copy()).permute(0, 3, 1, 2).float() / 255.0
    return F.interpolate(tensor, size=(image_size, image_size), mode="bilinear", align_corners=False).flatten(0, 1)


def select_episodes(paths, allow_test_data=False):
    """Select only verified successful pen lifts; test data needs an explicit override."""
    selected, metadata = [], None
    for path in paths:
        with open_dataset(path) as file:
            info = json.loads(file.attrs["metadata"])
            if info.get("task_options", {}).get("task") != "pen_lift" or not info.get("rgb"):
                raise ValueError(f"Expected a pen_lift dataset with wrist RGB: {path}")
            if not allow_test_data and info.get("input_source") != "udp":
                raise ValueError(f"Synthetic inputs are not demonstrations: {path}")
            if metadata is not None:
                for key in ("joint_names", "action_joint_names", "asset_fingerprint", "pen_fingerprint", "control_hz"):
                    if metadata[key] != info[key]:
                        raise ValueError(f"Incompatible dataset field {key}: {path}")
            metadata = metadata or info
            for name, episode in file["data"].items():
                if not name.startswith("demo_") or not episode.attrs.get("complete"):
                    continue
                success = str(episode.attrs.get("success", "")).lower() == "true"
                verified = "task/lift_success" in episode and bool(episode["task/lift_success"][()].any())
                if not allow_test_data and (not success or not verified):
                    continue
                if "obs/wrist_rgb" not in episode or not len(episode["actions"]):
                    continue
                # Successful demonstrations end at their first verified sustained lift.
                count = len(episode["actions"])
                if verified:
                    count = int(np.flatnonzero(episode["task/lift_success"][()])[0]) + 1
                selected.append((str(path), name, count))
    if not selected:
        raise ValueError("No verified successful RGB pen lifts. Collect and save successful demonstrations first.")
    return selected, metadata


class Demonstrations(Dataset):
    """Lazy RGB loading; an item never crosses an episode boundary."""

    def __init__(self, episodes, metadata, history=3, image_size=128, normalization=None):
        self.episodes, self.history, self.image_size = episodes, history, image_size
        self.joint_ids = [metadata["joint_names"].index(name) for name in metadata["action_joint_names"]]
        self.samples = [(episode, tick) for episode, (_, _, count) in enumerate(episodes) for tick in range(count)]
        proprio, deltas = [], []
        for path, name, count in episodes:
            with h5py.File(path, "r") as file:
                group = file[f"data/{name}"]
                q = group["obs/joint_pos"][:count]
                velocity = group["obs/joint_vel"][:count]
                delta = group["actions"][:count] - q[:, self.joint_ids]
                proprio.append(np.concatenate((q, velocity), axis=1))
                deltas.append(delta)
        self.proprio, self.deltas = np.concatenate(proprio), np.concatenate(deltas)
        if not np.isfinite(self.proprio).all() or not np.isfinite(self.deltas).all():
            raise ValueError("Non-finite training data")
        if self.proprio.shape[1] != 14:
            raise ValueError("This model expects seven joint positions and seven velocities")
        self.normalization = normalization or {
            "proprio_mean": self.proprio.mean(0).tolist(),
            "proprio_std": np.maximum(self.proprio.std(0), 0.01).tolist(),
            "delta_mean": self.deltas.mean(0).tolist(),
            "delta_std": np.maximum(self.deltas.std(0), 0.01).tolist(),
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        episode_id, tick = self.samples[index]
        path, name, _ = self.episodes[episode_id]
        with h5py.File(path, "r") as file:
            rgb = file[f"data/{name}/obs/wrist_rgb"]
            images = np.stack([rgb[max(0, tick - offset)] for offset in reversed(range(self.history))])
        norm = self.normalization
        proprio = (self.proprio[index] - np.asarray(norm["proprio_mean"])) / np.asarray(norm["proprio_std"])
        delta = (self.deltas[index] - np.asarray(norm["delta_mean"])) / np.asarray(norm["delta_std"])
        return prepare_images(images, self.image_size), torch.tensor(proprio, dtype=torch.float32), torch.tensor(delta, dtype=torch.float32)


class PolicyRunner:
    """Maintain visual history and predict target deltas in radians."""

    def __init__(self, checkpoint, device):
        self.device = device
        self.model = VisionPolicy(checkpoint["history"]).to(device).eval()
        self.model.load_state_dict(checkpoint["model"])
        self.history = deque(maxlen=checkpoint["history"])
        self.norm = checkpoint["normalization"]
        self.image_size = checkpoint["image_size"]

    def reset(self):
        self.history.clear()

    @torch.inference_mode()
    def predict(self, rgb, joint_pos, joint_vel):
        self.history.append(np.asarray(rgb).copy())
        while len(self.history) < self.history.maxlen:
            self.history.appendleft(self.history[0].copy())
        images = prepare_images(np.stack(self.history), self.image_size)[None].to(self.device)
        proprio = np.concatenate((joint_pos, joint_vel))
        features = (proprio - np.asarray(self.norm["proprio_mean"])) / np.asarray(self.norm["proprio_std"])
        output = self.model(images, torch.tensor(features, dtype=torch.float32, device=self.device)[None])[0].cpu().numpy()
        return output * np.asarray(self.norm["delta_std"]) + np.asarray(self.norm["delta_mean"])
