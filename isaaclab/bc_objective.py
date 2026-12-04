"""Training-only emphasis on demonstrated gripper closure, with RGB variation."""

import torch
from torch.nn import functional as F


def action_loss(prediction, labels, normalization, gripper_weight=1., closed_weight=1., close_threshold=.01):
    errors = F.smooth_l1_loss(prediction, labels, reduction='none')
    weights = torch.ones_like(errors)
    weights[..., 5] = gripper_weight
    if closed_weight != 1.:
        target = labels[..., 5] * normalization['action_std'][5] + normalization['action_mean'][5]
        weights[..., 5] *= torch.where(target <= close_threshold, closed_weight, 1.)
    return (errors * weights).sum() / weights.sum()


def augment_images(images, dropout=0.):
    """Share photometric changes across history; never introduce future frames."""
    batch, channels, height, width = images.shape
    rgb = images.reshape(batch, channels // 3, 3, height, width)
    shape = (batch, 1, 1, 1, 1)
    brightness = torch.empty(shape, device=images.device).uniform_(.5, 1.5)
    contrast = torch.empty(shape, device=images.device).uniform_(.6, 1.4)
    saturation = torch.empty(shape, device=images.device).uniform_(0., 1.5)
    gray = rgb.mean(2, keepdim=True)
    rgb = gray + saturation * (rgb - gray)
    mean = rgb.mean((2, 3, 4), keepdim=True)
    rgb = (mean + contrast * (rgb - mean)) * brightness
    rgb = rgb + torch.randn_like(rgb) * .015
    if dropout:
        keep = torch.rand(shape, device=images.device) >= dropout
        rgb = torch.where(keep, rgb, .5)
    return rgb.clamp(0., 1.).reshape_as(images)


def gripper_metrics(prediction, labels, normalization, close_threshold=.01):
    predicted = prediction[..., 5] * normalization['action_std'][5] + normalization['action_mean'][5]
    expected = labels[..., 5] * normalization['action_std'][5] + normalization['action_mean'][5]
    mask = expected <= close_threshold
    return dict(closed_count=int(mask.sum()),
                closed_abs_error_sum=float((predicted - expected).abs()[mask].sum()),
                closed_underclosure_sum=float((predicted - expected).clamp_min(0)[mask].sum()))
