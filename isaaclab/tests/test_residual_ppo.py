"""PPO correctness and the deployable visual actor's information boundary."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from residual_ppo import (ACTOR_SIZE, PRIVILEGED_SIZE, ResidualActorCritic, actor_features,
                          corrected_target, generalized_advantage, ppo_update, shaped_reward)


class ResidualTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(3)

    def test_zero_residual_preserves_bc_and_extreme_residual_is_bounded(self):
        limits = np.array([[-2., 2.]] * 6)
        goal = np.full(6, .2)
        target, residual = corrected_target(goal, np.zeros(6), [.1]*6, np.zeros(6), limits, 30)
        np.testing.assert_array_equal(residual, np.zeros(6))
        np.testing.assert_allclose(target, [.16]*6)
        target, residual = corrected_target(goal, np.full(6, 1e9), [.1]*6, goal, limits, 30)
        np.testing.assert_allclose(residual, [.1]*6)
        np.testing.assert_allclose(target, [.3]*6)
        limited = np.array([[-.1, .1]] * 6)
        target, _ = corrected_target(goal, np.ones(6), [.5]*6, np.zeros(6), limited, 30)
        self.assertTrue(np.all(target <= .1))
        target, _ = corrected_target(goal, np.zeros(6), [.1]*6, np.zeros(6), limits, 30,
                                      velocity_limits=[4.8]*5 + [.8])
        self.assertAlmostEqual(target[-1], .8/30)
        self.assertAlmostEqual(target[0], 4.8/30)

    def test_actor_inference_is_independent_of_privileged_critic_state(self):
        model = ResidualActorCritic()
        features = actor_features(np.zeros(1024), np.zeros(7), np.zeros(7),
                                  np.zeros(6), np.zeros(6), .5)
        self.assertEqual(features.shape, (ACTOR_SIZE,))
        actor = torch.tensor(features)[None]
        critic_a = torch.cat((actor, torch.zeros(1, PRIVILEGED_SIZE)), -1)
        critic_b = torch.cat((actor, torch.ones(1, PRIVILEGED_SIZE)), -1)
        with torch.no_grad():
            action_a, _, _ = model.sample(actor, critic_a, deterministic=True)
            action_b, _, _ = model.sample(actor, critic_b, deterministic=True)
        torch.testing.assert_close(action_a, torch.zeros_like(action_a))
        torch.testing.assert_close(action_a, action_b)

    def test_advantage_bootstraps_timeout_without_leaking_the_next_episode(self):
        rewards = torch.tensor([1., 2., 100.])
        values = torch.tensor([.5, .25, 5.])
        next_values = torch.tensor([.25, 4., 999.])
        # Step 1 is a timeout (bootstrap 4); step 2 is a true terminal (ignore 999).
        adv, returns = generalized_advantage(rewards, values, next_values,
                                             torch.tensor([False, False, True]),
                                             torch.tensor([False, True, True]), gamma=1., lam=1.)
        torch.testing.assert_close(adv, torch.tensor([6.5, 5.75, 95.]))
        torch.testing.assert_close(returns, torch.tensor([7., 6., 100.]))

    def test_ppo_updates_parameters_with_finite_losses(self):
        model = ResidualActorCritic()
        actor, critic = torch.randn(16, ACTOR_SIZE), torch.randn(16, ACTOR_SIZE + PRIVILEGED_SIZE)
        with torch.no_grad():
            latent, log_prob, value = model.sample(actor, critic)
        rollout = {"actor": actor, "critic": critic, "latent": latent, "log_prob": log_prob,
                   "value": value, "next_value": torch.zeros(16), "reward": torch.linspace(-1, 1, 16),
                   "terminated": torch.ones(16, dtype=torch.bool),
                   "boundary": torch.ones(16, dtype=torch.bool)}
        before = model.actor[-1].weight.detach().clone()
        metrics = ppo_update(model, torch.optim.Adam(model.parameters(), lr=3e-4), rollout,
                             epochs=2, batch_size=8)
        self.assertTrue(np.isfinite(list(metrics.values())).all())
        self.assertFalse(torch.equal(before, model.actor[-1].weight))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_lift_reward_requires_bilateral_support_and_low_vertical_speed(self):
        def reward(forces, speed):
            return shaped_reward(.01, .04, forces, speed, 0., False,
                                 np.zeros(6), np.zeros(6), 1/30)
        supported = reward([.1, .1], 0.)
        self.assertGreater(supported, reward([.1, 0], 0.))
        self.assertGreater(supported, reward([.1, .1], 1.))
        self.assertEqual(reward([.1, .1], 1.), reward([.1, .1], 2.))


if __name__ == "__main__":
    unittest.main()
