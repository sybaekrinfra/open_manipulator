"""Dataset integrity and command transport checks; no simulator startup required."""

import json
from pathlib import Path
import socket
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from commands import CommandReceiver, JOINT_NAMES, ordered_positions
from dataset import DemoWriter, open_dataset, read_tree


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "demos.hdf5"
        self.writer = DemoWriter(self.path, {"action_joint_names": JOINT_NAMES})

    def tearDown(self):
        if self.writer.file.id.valid:
            self.writer.close()
        self.temp.cleanup()

    def sample(self, value=0.0):
        return {"actions": np.full(6, value, np.float32),
                "obs": {"joint_pos": np.zeros(7, np.float32),
                        "wrist_rgb": np.full((12, 16, 3), 127, np.uint8)},
                "states": {"root_pose": np.array([[0, 0, 0, 0, 0, 0, 1]], np.float32)}}

    def test_round_trip_images_actions_and_initial_state(self):
        initial = {"robot": {"joint_position": np.arange(7, dtype=np.float32)[None]}}
        self.writer.start(initial)
        self.writer.append(self.sample(0.1))
        self.writer.append(self.sample(0.2))
        self.writer.finish(success=True)
        self.writer.close()
        with open_dataset(self.path) as file:
            episode = file["data/demo_0"]
            self.assertEqual(episode.attrs["num_samples"], 2)
            self.assertEqual(episode.attrs["success"], "true")
            np.testing.assert_array_equal(read_tree(episode["initial_state"])["robot"]["joint_position"],
                                          initial["robot"]["joint_position"])
            self.assertEqual(episode["obs/wrist_rgb"].shape, (2, 12, 16, 3))
            self.assertEqual(episode["obs/wrist_rgb"].dtype, np.uint8)
            np.testing.assert_allclose(episode["actions"][:, 0], [0.1, 0.2])

    def test_overwrite_is_rejected(self):
        with self.assertRaises(FileExistsError):
            DemoWriter(self.path, {})

    def test_changed_fields_or_shapes_do_not_append_partial_rows(self):
        self.writer.start({"joint_position": np.zeros(7)})
        self.writer.append(self.sample())
        changed = self.sample()
        changed["actions"] = np.zeros(5)
        with self.assertRaises(ValueError):
            self.writer.append(changed)
        changed = self.sample()
        del changed["states"]
        with self.assertRaises(ValueError):
            self.writer.append(changed)
        self.assertEqual(self.writer.pending["actions"].shape[0], 1)
        self.assertEqual(self.writer.pending["obs/joint_pos"].shape[0], 1)

    def test_discard_and_close_preserve_only_nonempty_episodes(self):
        self.writer.start({})
        self.writer.finish()
        self.assertEqual(self.writer.count, 0)
        self.writer.start({})
        self.writer.append(self.sample())
        self.writer.discard()
        self.writer.start({})
        self.writer.append(self.sample())
        self.writer.close()
        with open_dataset(self.path) as file:
            self.assertEqual(list(file["data"]), ["demo_0"])
            self.assertEqual(file["data/demo_0"].attrs["success"], "unlabelled")


class CommandTests(unittest.TestCase):
    def test_joint_names_determine_order(self):
        self.assertEqual(ordered_positions(JOINT_NAMES[::-1], range(6)), list(range(5, -1, -1)))

    def test_invalid_command_is_rejected(self):
        for names, positions in [(JOINT_NAMES, [0, 0, 0, 0, 0, float("nan")]),
                                 (JOINT_NAMES, [0]), (JOINT_NAMES + ("joint1",), [0] * 7)]:
            with self.assertRaises(ValueError):
                ordered_positions(names, positions)
        with self.assertRaises(KeyError):
            ordered_positions(JOINT_NAMES[:-1], [0] * 5)

    def test_udp_rejects_stale_and_malformed_packets_and_keeps_latest(self):
        receiver = CommandReceiver(0)
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        destination = receiver.socket.getsockname()
        try:
            sender.sendto(b"not json", destination)
            sender.sendto(json.dumps({"names": JOINT_NAMES, "positions": [9] * 6,
                                      "monotonic": time.monotonic() - 10}).encode(), destination)
            self.assertIsNone(receiver.poll()[0])
            for value in [0.1, 0.2]:
                sender.sendto(json.dumps({"names": JOINT_NAMES, "positions": [value] * 6,
                                          "monotonic": time.monotonic()}).encode(), destination)
            values, age = receiver.poll()
            self.assertEqual(values, [0.2] * 6)
            self.assertLess(age, 1)
        finally:
            receiver.close()
            sender.close()


if __name__ == "__main__":
    unittest.main()
