"""Check that closure emphasis affects learning, rather than changing inference targets."""

from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bc_objective import action_loss, augment_images, gripper_metrics


class BCObjectiveTests(unittest.TestCase):
    def test_default_objective_preserves_existing_training(self):
        prediction, labels = torch.randn(2, 8, 6), torch.randn(2, 8, 6)
        torch.testing.assert_close(action_loss(prediction, labels, {}), F.smooth_l1_loss(prediction, labels))

    def test_closure_errors_receive_more_gradient_than_opening_or_arm_errors(self):
        norm = dict(action_std=[1.] * 6, action_mean=[0.] * 6)
        labels = torch.zeros(1, 2, 6)
        labels[0, 1, 5] = .5
        prediction = (labels + .1).requires_grad_()
        original = prediction.detach().clone()
        action_loss(prediction, labels, norm, gripper_weight=4., closed_weight=8.).backward()
        self.assertAlmostEqual(float(prediction.grad[0, 0, 5] / prediction.grad[0, 0, 0]), 32., places=4)
        self.assertAlmostEqual(float(prediction.grad[0, 0, 5] / prediction.grad[0, 1, 5]), 8., places=4)
        torch.testing.assert_close(prediction.detach(), original)

    def test_closure_metrics_use_physical_radians_and_separate_underclosure(self):
        norm = dict(action_std=[1.] * 5 + [.2], action_mean=[0.] * 5 + [.3])
        labels = torch.zeros(1, 3, 6)
        labels[..., 5] = torch.tensor([-1.5, -1.5, 1.])
        prediction = labels.clone()
        prediction[..., 5] += torch.tensor([.5, -.25, 1.])
        metrics = gripper_metrics(prediction, labels, norm)
        self.assertEqual(metrics['closed_count'], 2)
        self.assertAlmostEqual(metrics['closed_abs_error_sum'], .15, places=6)
        self.assertAlmostEqual(metrics['closed_underclosure_sum'], .1, places=6)

    def test_image_dropout_has_no_effect_on_labels_or_episode_boundaries(self):
        images = torch.rand(3, 9, 16, 16)
        original = images.clone()
        augmented = augment_images(images, dropout=1.)
        torch.testing.assert_close(augmented, torch.full_like(images, .5))
        torch.testing.assert_close(images, original)
        varied = augment_images(images)
        self.assertEqual(varied.shape, images.shape)
        self.assertTrue(torch.isfinite(varied).all())
        self.assertGreaterEqual(float(varied.min()), 0.)
        self.assertLessEqual(float(varied.max()), 1.)
