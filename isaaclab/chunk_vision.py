"""Visual BC with absolute action chunks or an initial-observation trajectory.

Only current/past RGB and current joint states are inputs. Future demonstrated
actions are supervised labels. Optional elapsed time supports fixed-duration
tasks; initial-observation mode predicts once and holds its final target.
This small CNN baseline is not an ACT transformer.
"""

from collections import deque

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from vision import Demonstrations, VisionPolicy, prepare_images


class ChunkDemonstrations(Dataset):
    def __init__(self, episodes, metadata, history=3, image_size=128, normalization=None,
                 cache_images=False, chunk_size=32, time_conditioned=False, episode_start_only=False):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = chunk_size
        self.time_conditioned = time_conditioned
        self.control_hz = metadata.get("control_hz", 30)
        self.base = Demonstrations(episodes, metadata, history, image_size, normalization,
                                   cache_images=cache_images)
        self.indices = [index for index, (_, tick) in enumerate(self.base.samples)
                        if not episode_start_only or tick == 0]
        self.joint_ids = self.base.joint_ids
        self.actions = []
        for path, name, count in episodes:
            with h5py.File(path, "r") as file:
                self.actions.append(file[f"data/{name}/actions"][:count].astype(np.float32))
        self.normalization = dict(self.base.normalization)
        if normalization is None:
            actions = np.concatenate(self.actions)
            self.normalization.update(action_mean=actions.mean(0).tolist(),
                                      action_std=np.maximum(actions.std(0), .01).tolist())
        self.action_mean = np.asarray(self.normalization["action_mean"], dtype=np.float32)
        self.action_std = np.asarray(self.normalization["action_std"], dtype=np.float32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        index = self.indices[index]
        images, features, _ = self.base[index]
        episode, tick = self.base.samples[index]
        if self.time_conditioned:
            features = torch.cat((features, features.new_tensor([tick / self.control_hz / 10.0])))
        actions = self.actions[episode]
        # Repeat the terminal target, never read into the next episode or past
        # the verified successful segment selected by select_episodes().
        indices = np.minimum(tick + np.arange(self.chunk_size), len(actions) - 1)
        labels = (actions[indices] - self.action_mean) / self.action_std
        return images, features, torch.as_tensor(labels, dtype=torch.float32)


class ChunkVisionPolicy(VisionPolicy):
    def __init__(self, history=3, chunk_size=32, time_conditioned=False):
        super().__init__(history)
        self.chunk_size = chunk_size
        if time_conditioned:
            self.head[0] = nn.Linear(1024 + 15, 256)
        self.head[-1] = nn.Linear(128, 6 * chunk_size)

    def forward(self, images, proprio):
        return super().forward(images, proprio).reshape(-1, self.chunk_size, 6)


class ChunkPolicyRunner:
    def __init__(self, checkpoint, device):
        self.device = device
        self.chunk_size = checkpoint["chunk_size"]
        self.execute_steps = checkpoint["execute_steps"]
        self.time_conditioned = checkpoint.get("time_conditioned", False)
        self.episode_start_only = checkpoint.get("episode_start_only", False)
        self.tick = 0
        self.max_time_step = checkpoint.get("max_time_step", 0)
        if not 1 <= self.execute_steps <= self.chunk_size:
            raise ValueError("execute_steps must be between 1 and chunk_size")
        if self.episode_start_only and self.execute_steps != self.chunk_size:
            raise ValueError("An initial-observation trajectory must execute its entire predicted chunk")
        self.model = ChunkVisionPolicy(checkpoint["history"], self.chunk_size,
                                      self.time_conditioned).to(device).eval()
        self.model.load_state_dict(checkpoint["model"])
        self.history = deque(maxlen=checkpoint["history"])
        self.plan = deque()
        self.last_target = None
        self.inference_count = 0
        self.norm = checkpoint["normalization"]
        self.image_size = checkpoint["image_size"]
        metadata = checkpoint["scene_metadata"]
        self.control_hz = metadata.get("control_hz", 30)
        self.joint_ids = [metadata["joint_names"].index(name) for name in metadata["action_joint_names"]]

    def reset(self):
        self.history.clear()
        self.plan.clear()
        self.tick = 0
        self.last_target = None
        self.inference_count = 0

    @torch.inference_mode()
    def predict(self, rgb, joint_pos, joint_vel):
        if self.episode_start_only and not self.plan and self.last_target is not None:
            return self.last_target - np.asarray(joint_pos)[self.joint_ids]
        self.history.append(np.asarray(rgb).copy())
        while len(self.history) < self.history.maxlen:
            self.history.appendleft(self.history[0].copy())
        if not self.plan:
            images = prepare_images(np.stack(self.history), self.image_size)[None].to(self.device)
            features = np.concatenate((joint_pos, joint_vel))
            features = ((features - np.asarray(self.norm["proprio_mean"]))
                        / np.asarray(self.norm["proprio_std"]))
            if self.time_conditioned:
                features = np.r_[features, min(self.tick, self.max_time_step) / self.control_hz / 10.0]
            output = self.model(images, torch.as_tensor(features, dtype=torch.float32,
                                                       device=self.device)[None])[0].cpu().numpy()
            self.inference_count += 1
            targets = output * np.asarray(self.norm["action_std"]) + np.asarray(self.norm["action_mean"])
            if not np.isfinite(targets).all():
                raise RuntimeError("Policy predicted a non-finite action chunk")
            self.plan.extend(targets[:self.execute_steps])
        self.tick += 1
        # Match the existing runner interface. Adding this to the current sensed
        # position yields the planned absolute target, without summing old deltas.
        self.last_target = self.plan.popleft()
        return self.last_target - np.asarray(joint_pos)[self.joint_ids]
