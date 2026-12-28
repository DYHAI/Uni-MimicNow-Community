"""Bridge the shared 32-channel policy output to a concrete robot profile."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RobotActionAdapter:
    profile: dict

    def __post_init__(self):
        self.by_slot = {int(a["canonical_slot"]): a for a in self.profile["actuators"]}
        self.default = np.asarray(self.profile["default_q"], dtype=np.float32)
        self.scale = np.asarray(self.profile["action_scale"], dtype=np.float32)
        self.mask = np.asarray(self.profile["action_mask"], dtype=bool)
        self.sign = np.ones(32, dtype=np.float32)
        for slot, item in self.by_slot.items():
            self.sign[slot] = float(item["sign"])

    def target_positions(self, shared_action: np.ndarray) -> dict[str, float]:
        """Decode a masked 32-channel action into robot joint-position targets."""
        action = np.asarray(shared_action, dtype=np.float32).reshape(-1)
        if action.shape != (32,):
            raise ValueError(f"Expected 32 canonical actions, got {action.shape}")
        action = action * self.mask
        canonical_q = self.default + self.scale * action
        targets = {}
        for slot in np.flatnonzero(self.mask):
            item = self.by_slot[int(slot)]
            delta = canonical_q[slot] - self.default[slot]
            targets[item["joint_name"]] = float(item["default"] + item["sign"] * delta)
        return targets

    def robot_action_vector(self, shared_action: np.ndarray) -> np.ndarray:
        """Return a compact vector ordered like the robot's MuJoCo actuators."""
        action = np.asarray(shared_action, dtype=np.float32).reshape(-1) * self.mask
        canonical_q = self.default + self.scale * action
        result = np.zeros(len(self.profile["actuators"]), dtype=np.float32)
        for i, item in enumerate(self.profile["actuators"]):
            slot = int(item["canonical_slot"])
            delta = canonical_q[slot] - self.default[slot]
            result[i] = item["default"] + item["sign"] * delta
        return result

