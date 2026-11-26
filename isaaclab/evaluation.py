"""Read a demonstration's initial state for controlled policy evaluation."""

import json

import numpy as np

from dataset import open_dataset, read_tree
from task import gripper_signature


def load_demo_start(path, episode, metadata):
    """Use initial state only; recorded actions and future states are not policy inputs."""
    with open_dataset(path) as file:
        recorded = json.loads(file.attrs["metadata"])
        if gripper_signature(recorded) != gripper_signature(metadata):
            raise ValueError("Demo reset dataset differs from checkpoint: gripper settings")
        for key in ("joint_names", "action_joint_names", "asset_fingerprint", "pen_fingerprint",
                    "physics_hz", "control_hz"):
            if recorded.get(key) != metadata.get(key):
                raise ValueError(f"Demo reset dataset differs from checkpoint: {key}")
        if recorded.get("task_options", {}).get("contact_profile", "legacy") != metadata.get(
                "task_options", {}).get("contact_profile", "legacy"):
            raise ValueError("Demo reset dataset differs from checkpoint: contact_profile")
        if episode not in file["data"] or not episode.startswith("demo_"):
            raise ValueError(f"Unknown demonstration: {episode}")
        group = file[f"data/{episode}"]
        if not group.attrs.get("complete"):
            raise ValueError("Demo reset requires a completed episode")
        state = read_tree(group["initial_state"])
    q = state["articulation"]["robot"]["joint_position"]
    pen = state["rigid_object"]["pen"]["root_pose"]
    if q.shape != (1, len(metadata["joint_names"])) or pen.shape != (1, 7):
        raise ValueError("Invalid demonstration initial state shapes")
    if not np.isfinite(q).all() or not np.isfinite(pen).all():
        raise ValueError("Non-finite demonstration initial state")
    return state
