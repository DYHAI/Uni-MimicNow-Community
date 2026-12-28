"""Per-robot self-clearance barrier fitted from exact MuJoCo geometry distances."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from .canonical import NUM_ROBOTS, NUM_SLOTS


class RobotCollisionBarrier(nn.Module):
    """Predicts per-road pair clearances and returns MimicNow-style admissibility cost.

    Each of the 13 robot bodies has its own learned-gap rows in one shared
    network.  Labels come from ``mujoco.mj_geomDistance`` on each robot's
    actual collision geoms, so the actor's imagined objective no longer relies
    on joint-limit heuristics.
    """

    architecture = "robot_collision_barrier_v1"

    def __init__(
        self,
        profiles,
        max_pairs: int = 32,
        embedding_dim: int = 64,
        hidden=(512, 512, 512),
    ):
        super().__init__()
        self.max_pairs = int(max_pairs)
        self.embedding_dim = int(embedding_dim)
        self.hidden = tuple(hidden)
        self.register_buffer(
            "default_q",
            torch.tensor(
                [p["default_q"] for p in profiles],
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "q_lo",
            torch.tensor(
                [p["q_lo"] for p in profiles],
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "q_hi",
            torch.tensor(
                [p["q_hi"] for p in profiles],
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "action_scale",
            torch.tensor(
                [p["action_scale"] for p in profiles],
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "joint_mask",
            torch.tensor(
                [p["joint_mask"] for p in profiles],
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "pair_mask",
            torch.zeros(
                NUM_ROBOTS,
                self.max_pairs,
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "pair_weight",
            torch.zeros(
                NUM_ROBOTS,
                self.max_pairs,
                dtype=torch.float32,
            ),
        )
        self.embedding = nn.Embedding(NUM_ROBOTS, self.embedding_dim)
        self.in_dim = 3 * NUM_SLOTS + self.embedding_dim + NUM_SLOTS
        layers = []
        d = self.in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]
            d = h
        layers.append(nn.Linear(d, self.max_pairs))
        self.net = nn.Sequential(*layers)
        nn.init.constant_(self.net[-1].bias, 0.10)

    def inputs(self, q, robot_ids):
        mask = self.joint_mask[robot_ids]
        default = self.default_q[robot_ids]
        scale = self.action_scale[robot_ids].clamp_min(1e-3)
        q_masked = q * mask
        return torch.cat(
            (
                (q - default) / scale * mask,
                torch.sin(q_masked),
                torch.cos(q_masked),
                self.embedding(robot_ids),
                mask,
            ),
            -1,
        )

    def forward(self, q, robot_ids):
        gaps = self.net(self.inputs(q, robot_ids))
        gaps = gaps.clamp(-0.08, 0.12)
        mask = self.pair_mask[robot_ids]
        return torch.where(mask > 0.5, gaps, torch.full_like(gaps, 0.10))

    def cost(
        self,
        S,
        robot_ids,
        reference,
        *,
        margin: float = 0.05,
        floor: float = 0.01,
        scale: float = 0.08,
    ):
        """MimicNow admissibility cost relative to the reference pose.

        ``target = clamp(reference_gap, floor, margin)``.  The cost is zero
        when the predicted clearance is at least that target and grows as the
        imagined pose overlaps the robot's own geometry.
        """
        gaps = self.forward(S[4], robot_ids)
        target = (
            self.forward(reference[4], robot_ids)
            .detach()
            .clamp(min=floor, max=margin)
        )
        violation = ((target - gaps) / margin).clamp_min(0.0).clamp_max(3.0)
        mask = self.pair_mask[robot_ids]
        weight = self.pair_weight[robot_ids]
        return (violation * weight * mask).sum(-1).clamp_max(3.0) * scale

    def set_pairs(self, pair_names, pair_is_leg):
        """Set padded pair metadata after fitting; buffers are device-aware."""
        if len(pair_names) != NUM_ROBOTS:
            raise ValueError("Expected pair metadata for 13 robots")
        self.pair_names = pair_names
        for robot_id, names in enumerate(pair_names):
            count = min(len(names), self.max_pairs)
            self.pair_mask[robot_id, :count] = 1.0
            for k, is_leg in enumerate(pair_is_leg[robot_id][:count]):
                self.pair_weight[robot_id, k] = 1.0 if is_leg else 0.1


def load_collision_barrier(
    path: str | Path,
    profiles,
    device,
    *,
    strict: bool = True,
):
    path = Path(path)
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )
    if checkpoint.get("architecture") != RobotCollisionBarrier.architecture:
        raise ValueError(
            f"Unexpected collision barrier architecture in {path}",
        )
    model = RobotCollisionBarrier(
        profiles,
        max_pairs=checkpoint["max_pairs"],
        embedding_dim=checkpoint["embedding_dim"],
        hidden=tuple(checkpoint["hidden"]),
    ).to(device)
    model.load_state_dict(checkpoint["state"], strict=strict)
    model.pair_names = checkpoint["pair_names"]
    model.eval()
    model.requires_grad_(False)
    return model
