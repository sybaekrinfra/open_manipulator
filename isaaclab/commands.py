"""Validated, local-only transport for absolute joint position commands [rad]."""

from __future__ import annotations

import json
import math
import socket
import time

JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "gripper_joint_1")
DEFAULT_PORT = 15339


def ordered_positions(names, positions) -> list[float]:
    """Return six named positions [rad], rejecting partial or ambiguous commands."""
    if len(names) != len(positions) or len(set(names)) != len(names):
        raise ValueError("Joint names/positions must have matching lengths and unique names")
    mapping = dict(zip(names, positions))
    result = [float(mapping[name]) for name in JOINT_NAMES]
    if not all(math.isfinite(value) for value in result):
        raise ValueError("Non-finite joint position")
    return result


class CommandReceiver:
    """Receive the latest command on loopback; command age uses a monotonic clock."""

    def __init__(self, port: int = DEFAULT_PORT):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", port))
        self.socket.setblocking(False)
        self.positions = None
        self.received_at = None

    def poll(self) -> tuple[list[float] | None, float]:
        while True:
            try:
                packet = self.socket.recv(16384)
            except BlockingIOError:
                break
            try:
                data = json.loads(packet)
                positions = ordered_positions(data["names"], data["positions"])
                # Both relay and simulator run on this host: reject queued stale packets.
                sent_at = float(data["monotonic"])
                age = time.monotonic() - sent_at
                if not math.isfinite(age) or age < -0.1 or age > 2.0:
                    continue
            except (ValueError, TypeError, KeyError, UnicodeDecodeError):
                continue
            self.positions = positions
            self.received_at = sent_at
        age = float("inf") if self.received_at is None else time.monotonic() - self.received_at
        return self.positions, age

    def close(self):
        self.socket.close()
