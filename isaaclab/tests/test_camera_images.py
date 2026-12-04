"""Image color and stride errors would change the deployed policy observation."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camera_images import image_rgb


class CameraImageTests(unittest.TestCase):
    def test_bgr_with_padding_decodes_to_rgb(self):
        message = SimpleNamespace(encoding='bgr8', width=2, height=1, step=8,
                                  data=bytes([10, 20, 30, 40, 50, 60, 99, 99]))
        np.testing.assert_array_equal(image_rgb(message), [[[30, 20, 10], [60, 50, 40]]])

    def test_mono_repeats_channels_and_rgba_ignores_alpha(self):
        mono = SimpleNamespace(encoding='mono8', width=1, height=1, step=1, data=bytes([42]))
        np.testing.assert_array_equal(image_rgb(mono), [[[42, 42, 42]]])
        rgba = SimpleNamespace(encoding='rgba8', width=1, height=1, step=4, data=bytes([1, 2, 3, 4]))
        np.testing.assert_array_equal(image_rgb(rgba), [[[1, 2, 3]]])

    def test_malformed_image_is_rejected(self):
        for encoding, step, data in [('rgb8', 2, bytes([1, 2])), ('rgb8', 3, bytes([1])),
                                     ('32FC1', 4, bytes(4))]:
            with self.assertRaises(ValueError):
                image_rgb(SimpleNamespace(encoding=encoding, width=1, height=1, step=step, data=data))


if __name__ == '__main__':
    unittest.main()
