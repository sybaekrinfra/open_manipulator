"""A small image + proprioception behavior cloning baseline, without pretrained downloads."""

from __future__ import annotations

from collections import deque
import json
import warnings

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from dataset import open_dataset
from task import gripper_signature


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


def augment_proprioception(features, labels, normalization, joint_ids, position_std, velocity_std,
                          absolute_targets=False):
    """Perturb sensed joints while preserving the demonstrated absolute target.

    This is observation noise, not simulated recovery data. Correct the delta
    label for the position perturbation so adding it to the noisy position still
    yields the same target. Validation and inference use unmodified observations.
    """
    if not position_std and not velocity_std:
        return features, labels
    joint_count = len(normalization["proprio_std"]) // 2
    noise = torch.randn_like(features[:, :2*joint_count])
    noise[:, :joint_count] *= position_std
    noise[:, joint_count:] *= velocity_std
    feature_scale = features.new_tensor(normalization["proprio_std"])
    noisy_features = features.clone()
    noisy_features[:, :2*joint_count] += noise / feature_scale
    if absolute_targets:
        return noisy_features, labels
    label_scale = labels.new_tensor(normalization["delta_std"])
    return noisy_features, labels - noise[:, joint_ids] / label_scale


def select_episodes(paths, allow_test_data=False, allow_scripted_data=False):
    """Select successful lifts with simulated verification or a human real-robot label."""
    selected, metadata = [], None
    for path in paths:
        with open_dataset(path) as file:
            info = json.loads(file.attrs["metadata"])
            if info.get('test_only') and not allow_test_data:
                raise ValueError('Test-only dataset requires --allow_test_data and must not be used for deployment')
            if info.get("task_options", {}).get("task") != "pen_lift" or not info.get("rgb"):
                raise ValueError(f"Expected a pen_lift dataset with wrist RGB: {path}")
            scripted = (allow_scripted_data and info.get("input_source") == "scripted"
                        and info.get("scripted_expert", {}).get("kind") == "kinematic_waypoints_v1")
            real = info.get('observation_domain') == 'real' and info.get('input_source') == 'ros_real_teleop'
            if real and (info.get('units') != 'rad' or info.get('success_label_source') != 'human'):
                raise ValueError('Real demonstrations require explicit radian units and human success provenance')
            if not allow_test_data and info.get("input_source") != "udp" and not scripted and not real:
                raise ValueError(f"Synthetic inputs are not demonstrations: {path}")
            if metadata is not None:
                if (metadata.get('observation_domain') == 'real') != real:
                    raise ValueError('Do not silently mix real and simulated camera demonstrations')
                if gripper_signature(metadata) != gripper_signature(info):
                    raise ValueError(f"Incompatible dataset gripper settings: {path}")
                keys = ("joint_names", "action_joint_names", "control_hz") + (
                    ('camera_id', 'task_instruction', 'width', 'height') if real else ('asset_fingerprint', 'pen_fingerprint'))
                for key in keys:
                    if metadata[key] != info[key]:
                        raise ValueError(f"Incompatible dataset field {key}: {path}")
                if metadata.get("physics_hz") != info.get("physics_hz"):
                    raise ValueError(f"Incompatible dataset physics_hz: {path}")
                previous_profile = metadata.get("task_options", {}).get("contact_profile", "legacy")
                if previous_profile != info.get("task_options", {}).get("contact_profile", "legacy"):
                    raise ValueError(f"Incompatible dataset contact_profile: {path}")
            metadata = metadata or info
            for name, episode in file["data"].items():
                if not name.startswith("demo_") or not episode.attrs.get("complete"):
                    continue
                success = str(episode.attrs.get("success", "")).lower() == "true"
                verified = not real and "task/lift_success" in episode and bool(episode["task/lift_success"][()].any())
                human_success = real and episode.attrs.get('label_source') == 'human' and success
                if not allow_test_data and (not success or not (verified or human_success)):
                    continue
                if not allow_test_data and "task/clearance" in episode and len(episode["actions"]):
                    start_height = float(episode["task/clearance"][0])
                    lift_height = info.get("task_options", {}).get("lift_height", 0.03)
                    if start_height >= lift_height:
                        warnings.warn(f"Skipping {path}:{name}: pen is already lifted at recording start")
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

    def __init__(self, episodes, metadata, history=3, image_size=128, normalization=None, cache_images=False,
                 target_offset=0):
        if target_offset < 0:
            raise ValueError("target_offset must be nonnegative")
        self.episodes, self.history, self.image_size = episodes, history, image_size
        self.joint_ids = [metadata["joint_names"].index(name) for name in metadata["action_joint_names"]]
        self.samples = [(episode, tick) for episode, (_, _, count) in enumerate(episodes) for tick in range(count)]
        proprio, deltas = [], []
        for path, name, count in episodes:
            with h5py.File(path, "r") as file:
                group = file[f"data/{name}"]
                q = group["obs/joint_pos"][:count]
                velocity = group["obs/joint_vel"][:count]
                actions = group["actions"][:count]
                targets = actions[np.minimum(np.arange(count) + target_offset, count - 1)]
                delta = targets - q[:, self.joint_ids]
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
        self.image_cache = None
        if cache_images:
            self.image_cache = []
            for path, name, count in episodes:
                with h5py.File(path, "r") as file:
                    rgb = file[f"data/{name}/obs/wrist_rgb"]
                    batches = []
                    for start in range(0, count, 64):
                        frames = torch.as_tensor(rgb[start:min(start+64, count)]).permute(0, 3, 1, 2).float() / 255.0
                        batches.append(F.interpolate(frames, size=(image_size, image_size),
                                                     mode="bilinear", align_corners=False))
                    self.image_cache.append(torch.cat(batches))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        episode_id, tick = self.samples[index]
        path, name, _ = self.episodes[episode_id]
        if self.image_cache is None:
            with h5py.File(path, "r") as file:
                rgb = file[f"data/{name}/obs/wrist_rgb"]
                images = np.stack([rgb[max(0, tick - offset)] for offset in reversed(range(self.history))])
            images = prepare_images(images, self.image_size)
        else:
            images = torch.cat([self.image_cache[episode_id][max(0, tick-offset)]
                                for offset in reversed(range(self.history))])
        norm = self.normalization
        proprio = (self.proprio[index] - np.asarray(norm["proprio_mean"])) / np.asarray(norm["proprio_std"])
        delta = (self.deltas[index] - np.asarray(norm["delta_mean"])) / np.asarray(norm["delta_std"])
        return images, torch.tensor(proprio, dtype=torch.float32), torch.tensor(delta, dtype=torch.float32)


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


def make_policy_runner(checkpoint, device):
    if checkpoint.get("schema") == "omx-vision-chunk-bc-v1":
        from chunk_vision import ChunkPolicyRunner
        return ChunkPolicyRunner(checkpoint, device)
    return PolicyRunner(checkpoint, device)
