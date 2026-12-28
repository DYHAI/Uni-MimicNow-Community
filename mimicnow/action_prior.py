"""Reference action prior: the policy outputs a residual on top of the PD action that tracks the reference
(q_ref - q_0 + rho * kd / kp * qd_ref) / action_scale; all public policy outputs are total actions."""
import torch
from torch import nn


class ReferenceActionPrior(nn.Module):
    def __init__(self, mode="off", rho=0.):
        super().__init__()
        if mode not in ("off", "reference_pd") or rho not in (0., .25, .5):
            raise ValueError("Preregistered modes: off; reference_pd with rho=0, 0.25 or 0.5")
        if mode == "off" and rho != 0:
            raise ValueError("Off mode requires rho=0; rho=0 alone does not disable the prior")
        self.mode, self.rho = mode, rho
        if mode == "reference_pd":
            from .robot import (
                JOINT_NAMES,
                NUM_JOINTS,
                TORQUE_JOINT_INDICES,
                action_scale,
                default_joint_pos_list,
                joint_dynamics,
            )
            self.register_buffer("default_q", torch.tensor(default_joint_pos_list(), dtype=torch.float32))
            self.register_buffer("alpha", torch.tensor([action_scale(n) for n in JOINT_NAMES], dtype=torch.float32))
            self.register_buffer(
                "active",
                (self.alpha > 0).to(torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "kd_over_kp",
                torch.tensor([
                    0.0
                    if (
                        i in TORQUE_JOINT_INDICES
                        or joint_dynamics(n)[0] <= 0
                    )
                    else (lambda d: d[1] / d[0])(
                        joint_dynamics(n),
                    )
                    for i, n in enumerate(JOINT_NAMES)
                ], dtype=torch.float32),
            )
            self.register_buffer(
                "torque_indices",
                torch.tensor(TORQUE_JOINT_INDICES, dtype=torch.long),
                persistent=False,
            )

    def from_reference(self, q, qd):
        safe_alpha = self.alpha.clamp_min(1e-6)
        prior = (
            q.float()
            - self.default_q
            + self.rho * self.kd_over_kp * qd.float()
        ) / safe_alpha
        return prior * self.active

    def forward(self, residual, raw_goal):
        if self.mode == "off":
            return residual
        # Out-of-place decoding preserves the original raw goal and its normalizer.
        from .robot import NUM_JOINTS
        q_start, qd_start = 15, 15 + NUM_JOINTS
        reference_velocity = raw_goal[..., qd_start:qd_start + NUM_JOINTS].float() * 10.
        prior = self.from_reference(raw_goal[..., q_start:qd_start], reference_velocity)
        if self.torque_indices.numel():
            # Position targets are defined everywhere, but T1's wheel channels
            # are direct torque.  Their reference action prior is zero; the
            # residual policy learns torque around the reference wheel velocity.
            prior = prior.clone()
            prior[..., self.torque_indices] = 0.0
        return prior + residual.float()
