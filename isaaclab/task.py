"""Pen-lift task options and geometry-based success criteria, in SI units."""

from pathlib import Path

import numpy as np

DEFAULT_PEN = Path(__file__).resolve().parents[1] / "monami_153.usda"
SURFACE_Z = -0.001
PEN_HOME = (0.0, -0.8, 0.8, 0.7, 0.0, 0.4)
GRIPPER_PRESETS = {
    "legacy": dict(stiffness=10.0, damping=0.3, effort=0.52, velocity=4.8,
                   collision="convexHull", mimic=False, arm_stiffness=10.0, arm_damping=0.3,
                   wrist_stiffness=10.0, wrist_damping=0.3),
    "soft": dict(stiffness=2.0, damping=0.08, effort=0.08, velocity=0.8,
                 collision="convexDecomposition", mimic=True, arm_stiffness=10.0, arm_damping=0.3,
                 wrist_stiffness=10.0, wrist_damping=0.3),
    "precision": dict(stiffness=2.0, damping=0.08, effort=0.08, velocity=0.8,
                      collision="convexDecomposition", mimic=True, arm_stiffness=40.0, arm_damping=1.0,
                      wrist_stiffness=20.0, wrist_damping=0.5),
}


def gripper_settings(args):
    profile = getattr(args, "gripper_profile", "legacy")
    result = dict(GRIPPER_PRESETS[profile])
    for key in ("stiffness", "damping", "effort", "velocity"):
        value = getattr(args, "gripper_" + key, None)
        if value is not None:
            result[key] = float(value)
        if not np.isfinite(result[key]) or result[key] < 0 or (key != "damping" and result[key] == 0):
            raise ValueError(f"Invalid gripper {key}")
    return result


def gripper_signature(metadata):
    from types import SimpleNamespace
    return gripper_settings(SimpleNamespace(**metadata.get("task_options", {})))


def add_task_arguments(parser):
    parser.add_argument("--task", choices=("cube", "pen_lift"), default="cube")
    parser.add_argument("--pen_usd", type=Path, default=DEFAULT_PEN)
    parser.add_argument("--pen_x", type=float, default=0.24)
    parser.add_argument("--pen_y", type=float, default=0.0)
    parser.add_argument("--pen_yaw", type=float, default=0.0, help="Pen yaw [rad]")
    parser.add_argument("--position_jitter", type=float, default=0.02, help="Reset XY jitter [m]")
    parser.add_argument("--yaw_jitter", type=float, default=0.3, help="Reset yaw jitter [rad]")
    parser.add_argument("--lift_height", type=float, default=0.03, help="Minimum pen-bottom clearance [m]")
    parser.add_argument("--hold_seconds", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--contact_profile", choices=("robust", "legacy"), default="robust",
                        help="Pen contact solver/CCD settings; legacy reproduces older recordings")
    parser.add_argument("--gripper_profile", choices=tuple(GRIPPER_PRESETS), default="precision")
    for name in ("stiffness", "damping", "effort", "velocity"):
        parser.add_argument("--gripper_" + name, type=float, default=None)


TASK_OPTIONS = ("task", "pen_x", "pen_y", "pen_yaw", "position_jitter", "yaw_jitter",
                "lift_height", "hold_seconds", "seed", "contact_profile")


def task_metadata(args):
    result = {key: getattr(args, key) for key in TASK_OPTIONS}
    result["gripper_profile"] = getattr(args, "gripper_profile", "legacy")
    result.update({"gripper_" + key: value for key, value in gripper_settings(args).items()
                   if key in ("stiffness", "damping", "effort", "velocity")})
    result["pen_usd"] = str(args.pen_usd.expanduser().resolve())
    return result


def restore_task_options(args, metadata):
    args.gripper_profile = metadata.get("task_options", {}).get("gripper_profile", "legacy")
    for key in ("stiffness", "damping", "effort", "velocity"):
        setattr(args, "gripper_" + key, metadata.get("task_options", {}).get("gripper_" + key))
    args.contact_profile = metadata.get("task_options", {}).get("contact_profile", "legacy")
    for key, value in metadata.get("task_options", {"task": "cube"}).items():
        setattr(args, key, Path(value) if key == "pen_usd" else value)
    for key, value in dict(pen_usd=DEFAULT_PEN, seed=42, contact_profile="legacy").items():
        if not hasattr(args, key):
            setattr(args, key, value)


def lowest_point(pose, bounds) -> float:
    """Lowest world-space bounding-box corner [m]; pose quaternion is XYZW."""
    pose = np.asarray(pose, dtype=np.float64)
    x, y, z, w = pose[3:7] / np.linalg.norm(pose[3:7])
    rotation = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])
    lo, hi = np.asarray(bounds)
    corners = np.array([[a, b, c] for a in (lo[0], hi[0])
                        for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
    return float((corners @ rotation.T)[:, 2].min() + pose[2])


class LiftTracker:
    """Require sustained clearance, bilateral contact, and low vertical speed."""

    def __init__(self, height=0.03, hold_seconds=0.5):
        if height <= 0 or hold_seconds <= 0:
            raise ValueError("Lift height and hold duration must be positive")
        self.height = height
        self.hold_seconds = hold_seconds
        self.elapsed = 0.0
        self.achieved = False

    def update(self, clearance, finger_forces, vertical_speed, dt):
        supported = (np.isfinite(clearance) and clearance >= self.height
                     and np.isfinite(finger_forces).all() and min(finger_forces) > 0.002
                     and np.isfinite(vertical_speed) and abs(vertical_speed) < 0.15)
        self.elapsed = self.elapsed + dt if supported else 0.0
        self.achieved = self.achieved or self.elapsed + 1e-8 >= self.hold_seconds
        return self.achieved
