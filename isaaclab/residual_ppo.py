"""PPO for bounded joint-target corrections to a frozen visual BC policy.

Actor inputs are camera features and robot proprioception only. Privileged
simulation state is appended separately for the training-only critic.
"""

import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

SCHEMA = "omx-visual-residual-ppo-v1"
ACTOR_SIZE = 1024 + 7 + 7 + 6 + 6 + 1
PRIVILEGED_SIZE = 20


class ResidualActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(ACTOR_SIZE, 128), nn.Tanh(),
                                   nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 6))
        self.critic = nn.Sequential(nn.Linear(ACTOR_SIZE + PRIVILEGED_SIZE, 128), nn.Tanh(),
                                    nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        self.log_std = nn.Parameter(torch.full((6,), -1.5))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, math.sqrt(2))
                nn.init.zeros_(module.bias)
        # The deterministic initial policy exactly preserves BC commands.
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.orthogonal_(self.critic[-1].weight, 1.0)

    def distribution(self, actor_obs):
        return Normal(self.actor(actor_obs), self.log_std.clamp(-5, 1).exp())

    def value(self, critic_obs):
        return self.critic(critic_obs).squeeze(-1)

    def sample(self, actor_obs, critic_obs, deterministic=False):
        distribution = self.distribution(actor_obs)
        latent = distribution.mean if deterministic else distribution.sample()
        # Store the unsquashed sample. The fixed tanh transform's Jacobian
        # cancels in PPO's likelihood ratio; entropy below is latent entropy.
        return latent, distribution.log_prob(latent).sum(-1), self.value(critic_obs)


def actor_features(visual, positions, velocities, base_goal, previous_residual, phase):
    """Assemble deployable features: joint angles [rad], velocities [rad/s]."""
    result = np.concatenate((visual, np.asarray(positions) / np.pi,
                             np.asarray(velocities) / 4.8, np.asarray(base_goal) / np.pi,
                             previous_residual, [np.clip(phase, 0, 1)]))
    if result.shape != (ACTOR_SIZE,) or not np.isfinite(result).all():
        fields = {"visual": visual, "positions": positions, "velocities": velocities,
                  "bc_goal": base_goal, "previous_residual": previous_residual, "phase": phase}
        invalid = {key: np.asarray(value).tolist() for key, value in fields.items()
                   if not np.isfinite(value).all()}
        raise ValueError(f"Invalid actor observation: shape={result.shape}, nonfinite={invalid}")
    return np.clip(result, -10, 10).astype(np.float32)


def corrected_target(base_goal, latent, scale, previous_target, limits, control_hz, velocity_limits=None):
    """Add a bounded residual [rad], then apply joint and target-rate limits."""
    residual = np.tanh(np.asarray(latent)) * np.asarray(scale)
    goal = np.asarray(base_goal) + residual
    rates = np.full(6, 4.8) if velocity_limits is None else np.asarray(velocity_limits)
    target = previous_target + np.clip(goal - previous_target, -rates / control_hz, rates / control_hz)
    return np.clip(target, limits[:, 0], limits[:, 1]), residual


def shaped_reward(distance, clearance, forces, vertical_speed, hold, success,
                  residual, previous_residual, dt, lift_height=0.03):
    """Dense physical rewards; throwing and one-finger lifts get no lift reward."""
    forces = np.asarray(forces)
    bilateral = bool(np.min(forces) > 0.002)
    stable = bilateral and abs(vertical_speed) < 0.15
    reach = np.exp(-distance / 0.05)
    contact = float(np.minimum(forces / 0.02, 1).clip(0).mean())
    lift = float(np.clip(clearance / lift_height, 0, 2)) if stable else 0.0
    support = min(hold / 0.5, 1.0) if stable else 0.0
    regularization = 0.02 * np.mean(np.square(residual))
    regularization += 0.01 * np.mean(np.square(np.asarray(residual) - previous_residual))
    return float(dt * (reach + contact + 3 * lift + 2 * support - regularization)
                 + (10.0 if success else 0.0))


def generalized_advantage(rewards, values, next_values, terminated, boundaries, gamma=0.99, lam=0.95):
    """Bootstrap time limits, but never propagate advantages across a reset."""
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros((), device=rewards.device)
    for tick in reversed(range(len(rewards))):
        delta = rewards[tick] + gamma * next_values[tick] * (~terminated[tick]) - values[tick]
        carry = delta + gamma * lam * (~boundaries[tick]) * carry
        advantages[tick] = carry
    return advantages, advantages + values


def ppo_update(model, optimizer, rollout, epochs=4, batch_size=64, gamma=0.99, lam=0.95,
               clip_ratio=0.2, entropy_coefficient=0.001, target_kl=0.03):
    advantages, returns = generalized_advantage(
        rollout["reward"], rollout["value"], rollout["next_value"],
        rollout["terminated"], rollout["boundary"], gamma, lam)
    advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-6)
    metrics = []
    for _ in range(epochs):
        for indices in torch.randperm(len(advantages), device=advantages.device).split(batch_size):
            distribution = model.distribution(rollout["actor"][indices])
            log_prob = distribution.log_prob(rollout["latent"][indices]).sum(-1)
            log_ratio = log_prob - rollout["log_prob"][indices]
            ratio = log_ratio.exp()
            surrogate = torch.minimum(ratio * advantages[indices],
                                      ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantages[indices])
            value_loss = (model.value(rollout["critic"][indices]) - returns[indices]).square().mean()
            entropy = distribution.entropy().sum(-1).mean()
            loss = -surrogate.mean() + 0.5 * value_loss - entropy_coefficient * entropy
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            with torch.no_grad():
                kl = ((ratio - 1) - log_ratio).mean()
            metrics.append((float(loss.detach()), float(value_loss.detach()), float(entropy.detach()), float(kl)))
            if kl > target_kl:
                break
        if metrics[-1][-1] > target_kl:
            break
    return dict(zip(("loss", "value_loss", "latent_entropy", "approx_kl"), np.mean(metrics, axis=0).tolist()))
