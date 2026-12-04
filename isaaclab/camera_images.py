"""Decode uncompressed ROS Image messages without a cv_bridge dependency."""

import numpy as np


def image_rgb(message):
    channels = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1}
    if message.encoding not in channels:
        raise ValueError(f'Unsupported image encoding: {message.encoding}')
    count = channels[message.encoding]
    width, height, step = message.width, message.height, message.step
    if min(width, height) <= 0 or step < width * count:
        raise ValueError('Invalid image dimensions or row stride')
    buffer = np.frombuffer(message.data, dtype=np.uint8)
    if len(buffer) != height * step:
        raise ValueError('Image buffer length differs from its dimensions')
    pixels = buffer.reshape(height, step)[:, :width * count].reshape(height, width, count)
    if message.encoding == 'mono8':
        return np.repeat(pixels, 3, axis=2)
    if message.encoding.startswith('bgr'):
        return pixels[:, :, :3][:, :, ::-1].copy()
    return pixels[:, :, :3].copy()
