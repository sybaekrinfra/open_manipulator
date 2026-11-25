"""Streaming HDF5 demonstrations: pre-action observations and post-action scene states.

Positions use meters/radians, velocities use m/s and rad/s, and pose quaternions
use Isaac Lab 3's XYZW convention. This is a project schema, not a registered Gym task.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

SCHEMA = "omx-isaaclab-demo-v1"


def flatten(tree, prefix=""):
    for key, value in tree.items():
        path = f"{prefix}/{key}" if prefix else key
        if isinstance(value, dict):
            yield from flatten(value, path)
        else:
            yield path, value


def numpy_tree(tree):
    result = {}
    for path, value in flatten(tree):
        cursor = result
        keys = path.split("/")
        for key in keys[:-1]:
            cursor = cursor.setdefault(key, {})
        cursor[keys[-1]] = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    return result


def read_tree(group):
    return {key: read_tree(item) if isinstance(item, h5py.Group) else item[()] for key, item in group.items()}


class DemoWriter:
    """Append episodes without buffering RGB frames or overwriting existing files."""

    def __init__(self, path, metadata: dict):
        path = Path(path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"Dataset already exists; choose a new filename: {path}")
        self.file = h5py.File(path, "x")
        self.file.attrs["schema"] = SCHEMA
        self.file.attrs["metadata"] = json.dumps(metadata)
        self.data = self.file.create_group("data")
        self.pending = None
        self.count = 0
        self.samples = 0

    def start(self, initial_state: dict):
        if self.pending is not None:
            raise RuntimeError("An episode is already recording")
        self.pending = self.data.create_group("_pending")
        self.pending.attrs["complete"] = False
        for path, value in flatten(numpy_tree(initial_state)):
            self.pending.create_dataset(f"initial_state/{path}", data=value)
        self.samples = 0
        self.file.flush()

    def append(self, sample: dict):
        if self.pending is None:
            raise RuntimeError("Start an episode first")
        values = dict(flatten(numpy_tree(sample)))
        if self.samples:
            expected = set()
            self.pending.visititems(lambda name, obj: expected.add(name) if isinstance(obj, h5py.Dataset)
                                    and not name.startswith("initial_state/") else None)
            if set(values) != expected:
                raise ValueError("Sample fields changed inside an episode")
            for path, value in values.items():
                if value.shape != self.pending[path].shape[1:]:
                    raise ValueError(f"Sample shape changed: {path}")
        for path, value in values.items():
            if path not in self.pending:
                options = {"compression": "gzip", "compression_opts": 1} if value.ndim else {}
                self.pending.create_dataset(path, shape=(0, *value.shape), maxshape=(None, *value.shape),
                                            dtype=value.dtype, chunks=(1, *value.shape), **options)
            dataset = self.pending[path]
            dataset.resize(self.samples + 1, axis=0)
            dataset[self.samples] = value
        self.samples += 1
        if self.samples % 30 == 0:
            self.file.flush()

    def finish(self, success: bool | None = None):
        if self.pending is None:
            return
        if not self.samples:
            self.discard()
            return
        self.pending.attrs["complete"] = True
        self.pending.attrs["num_samples"] = self.samples
        self.pending.attrs["success"] = "unlabelled" if success is None else str(bool(success)).lower()
        self.data.move("_pending", f"demo_{self.count}")
        self.count += 1
        self.pending = None
        self.file.flush()

    def discard(self):
        if self.pending is not None:
            del self.data["_pending"]
            self.pending = None
            self.samples = 0
            self.file.flush()

    def close(self):
        self.finish()
        self.file.close()


def open_dataset(path):
    file = h5py.File(Path(path).expanduser(), "r")
    if file.attrs.get("schema") != SCHEMA:
        file.close()
        raise ValueError(f"Expected dataset schema {SCHEMA}")
    return file
