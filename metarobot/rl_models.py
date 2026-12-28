"""Shared world model, policy features and twin critic for 13-robot MimicNow-RL."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mimicnow.networks import RunningNorm
from mimicnow.rotations import (
    mat_to_6d,
    rot_angle_sq,
    so3_exp,
    so3_log,
    yaw_mat,
)

from .canonical import (
    NUM_ROBOTS,
    NUM_SLOTS,
    Q1_DEFAULT,
    Q1_HOME_HEIGHT,
    Q1_SLOT_MAP,
)
from .model import GOAL_FRAMES

CONTROL_DT = 0.02
STATE_VECTOR_DIM = 3 + 9 + 3 + 3 + 2 * NUM_SLOTS
WORLD_FEATURE_DIM = 1 + 6 + 3 + 3 + 2 * NUM_SLOTS
WORLD_OUT_DIM = 3 + 3 + 3 + 3 + 2 * NUM_SLOTS

# Floors from MimicNow's world-model loss.  They prevent collapse on small increments.
ERROR_FLOOR = (
    (0.003,) * 3
    + (0.005,) * 3
    + (0.02,) * 3
    + (0.05,) * 3
    + (0.003,) * NUM_SLOTS
    + (0.05,) * NUM_SLOTS
)


def state_to_vector(S):
    p, R, v, w, q, qd = S
    return torch.cat((p, R.reshape(*R.shape[:-2], 9), v, w, q, qd), -1)


def vector_to_state(x):
    p = x[..., 0:3]
    R = x[..., 3:12].reshape(*x.shape[:-1], 3, 3)
    v = x[..., 12:15]
    w = x[..., 15:18]
    q = x[..., 18:18 + NUM_SLOTS]
    qd = x[..., 18 + NUM_SLOTS:18 + 2 * NUM_SLOTS]
    return p, R, v, w, q, qd


class RobotTensorBank:
    """Static robot adapters, motion library and analytic MDP features on one device."""

    def __init__(
        self,
        profiles_path: str | Path,
        motion_dir: str | Path,
        device: str | torch.device,
    ):
        self.device = torch.device(device)
        self.profiles = json.loads(Path(profiles_path).read_text())["robots"]
        if [int(p["id"]) for p in self.profiles] != list(range(NUM_ROBOTS)):
            raise ValueError("Profiles must be ordered by robot id 0..12")

        self.default_q = torch.tensor(
            [p["default_q"] for p in self.profiles],
            dtype=torch.float32,
            device=self.device,
        )
        self.q_lo = torch.tensor(
            [p["q_lo"] for p in self.profiles],
            dtype=torch.float32,
            device=self.device,
        )
        self.q_hi = torch.tensor(
            [p["q_hi"] for p in self.profiles],
            dtype=torch.float32,
            device=self.device,
        )
        self.action_scale = torch.tensor(
            [p["action_scale"] for p in self.profiles],
            dtype=torch.float32,
            device=self.device,
        )
        self.joint_mask = torch.tensor(
            [p["joint_mask"] for p in self.profiles],
            dtype=torch.float32,
            device=self.device,
        )
        self.action_mask = torch.tensor(
            [p["action_mask"] for p in self.profiles],
            dtype=torch.float32,
            device=self.device,
        )
        self.reference_mask = torch.tensor(
            [
                p.get("reference_mask", p["joint_mask"])
                for p in self.profiles
            ],
            dtype=torch.float32,
            device=self.device,
        )
        self.height = torch.tensor(
            [p["root_height"] for p in self.profiles],
            dtype=torch.float32,
            device=self.device,
        )
        self.mass = torch.tensor(
            [p["mass"] for p in self.profiles],
            dtype=torch.float32,
            device=self.device,
        )

        self.sign = torch.ones(NUM_ROBOTS, NUM_SLOTS, device=self.device)
        for r_idx, profile in enumerate(self.profiles):
            for item in profile["actuators"]:
                self.sign[r_idx, int(item["canonical_slot"])] = float(
                    item["sign"],
                )

        self.source_idx = torch.full((NUM_SLOTS,), -1, dtype=torch.long)
        self.source_default = torch.zeros(NUM_SLOTS, device=self.device)
        for q1_idx, slot in enumerate(Q1_SLOT_MAP):
            self.source_idx[slot] = q1_idx
            self.source_default[slot] = Q1_DEFAULT[q1_idx]
        self.source_valid = self.source_idx >= 0

        self.motion_dir = Path(motion_dir)
        meta = json.loads((self.motion_dir / "library.json").read_text())
        clips = meta["motions"]
        self.clip_starts = np.asarray([c["start"] for c in clips], np.int64)
        self.clip_lengths = np.asarray(
            [c["resampled_frames"] for c in clips],
            np.int64,
        )
        self.clip_ends_np = self.clip_starts + self.clip_lengths - 1
        self.clip_end = torch.tensor(
            self.clip_ends_np,
            dtype=torch.long,
            device=self.device,
        )
        self.num_clips = len(clips)
        self.states = np.load(self.motion_dir / "states.npy", mmap_mode="r")
        if self.states.shape[1] != 62:
            raise ValueError("Expected 62-column Q1 BONES-SEED store")

    def sample_frames(
        self,
        n: int,
        validation: bool = False,
    ) -> torch.Tensor:
        if validation:
            clip_pool = np.arange(self.num_clips)[::50]
        else:
            clip_pool = np.arange(self.num_clips)[
                np.arange(self.num_clips) % 50 != 0
            ]
        clips = np.random.choice(clip_pool, n, replace=True)
        latest = np.maximum(
            self.clip_lengths[clips] - GOAL_FRAMES - 1,
            0,
        )
        phase = np.floor(
            np.random.random(n) * (latest + 1),
        ).astype(np.int64)
        return torch.from_numpy(
            self.clip_starts[clips] + phase,
        ).to(self.device)

    def clip_ids(self, frames: torch.Tensor) -> torch.Tensor:
        return torch.searchsorted(
            self.clip_end,
            frames,
            right=False,
        ).clamp_max(self.num_clips - 1)

    def reference_state(
        self,
        frames: torch.Tensor,
        robot_ids: torch.Tensor,
    ):
        idx = frames.detach().cpu().numpy()
        rows = torch.from_numpy(
            np.asarray(self.states[idx], dtype=np.float32),
        ).to(self.device)
        q_src = rows[..., 18:40]
        qd_src = rows[..., 40:62]
        delta = torch.zeros(
            rows.shape[:-1] + (NUM_SLOTS,),
            device=self.device,
        )
        delta_qd = torch.zeros_like(delta)
        for slot, q1_idx in enumerate(self.source_idx.tolist()):
            if q1_idx >= 0:
                delta[..., slot] = (
                    q_src[..., q1_idx] - self.source_default[slot]
                )
                delta_qd[..., slot] = qd_src[..., q1_idx]

        default = self.default_q[robot_ids]
        sign = self.sign[robot_ids]
        q = torch.minimum(
            torch.maximum(default + sign * delta, self.q_lo[robot_ids]),
            self.q_hi[robot_ids],
        )
        jmask = self.joint_mask[robot_ids]
        q = q * jmask
        qd = sign * delta_qd * jmask
        reference_mask = self.reference_mask[robot_ids]
        q = torch.where(
            reference_mask > 0,
            q,
            self.default_q[robot_ids],
        )
        qd = qd * reference_mask

        scale = self.height[robot_ids] / Q1_HOME_HEIGHT
        p_src = rows[..., :3]
        p = torch.empty_like(p_src)
        p[..., :2] = p_src[..., :2] * scale[..., None]
        p[..., 2] = torch.clamp(
            self.height[robot_ids]
            + (p_src[..., 2] - Q1_HOME_HEIGHT) * scale,
            min=0.12 * scale,
        )
        R = rows[..., 3:12].reshape(rows.shape[:-1] + (3, 3))
        v = rows[..., 12:15] * scale[..., None]
        w = rows[..., 15:18]
        return p, R, v, w, q, qd

    def future(
        self,
        frames: torch.Tensor,
        robot_ids: torch.Tensor,
    ):
        fut = frames[:, None] + torch.arange(
            GOAL_FRAMES,
            device=self.device,
        )
        fut = torch.minimum(
            fut,
            self.clip_end[self.clip_ids(frames)][:, None],
        )
        return self.reference_state(fut, robot_ids[:, None])

    @staticmethod
    def goal_from_reference(current, future) -> torch.Tensor:
        p0, R0, _, _, _, _ = current
        p, R, v, w, q, qd = future
        h0 = yaw_mat(R0)
        dp_goal = torch.einsum(
            "bij,bkj->bki",
            h0.transpose(-1, -2),
            p - p0[:, None],
        )
        rel = torch.einsum(
            "bij,bkjl->bkil",
            R0.transpose(-1, -2),
            R,
        )
        local_v = (
            R.transpose(-1, -2) @ v.unsqueeze(-1)
        ).squeeze(-1)
        local_w = (
            R.transpose(-1, -2) @ w.unsqueeze(-1)
        ).squeeze(-1)
        goal = torch.cat(
            (dp_goal, mat_to_6d(rel), local_v, local_w, q, qd * 0.1),
            -1,
        )
        return goal.reshape(p0.shape[0], -1)

    def obs(self, S, a_prev, robot_ids, reference):
        p, R, v, w, q, qd = S
        _, Rref, _, _, _, _ = reference
        jmask = self.joint_mask[robot_ids]
        amask = self.action_mask[robot_ids]
        w_local = (
            R.transpose(-1, -2) @ w.unsqueeze(-1)
        ).squeeze(-1)
        gravity = -R[..., 2, :]
        rel = mat_to_6d(R.transpose(-1, -2) @ Rref)
        return torch.cat(
            (
                (q - self.default_q[robot_ids]) * jmask,
                qd * jmask,
                w_local,
                gravity,
                a_prev * amask,
                rel,
                jmask,
                amask,
            ),
            -1,
        )

    def invariant(self, S, robot_ids):
        p, R, v, w, q, qd = S
        h = self.height[robot_ids]
        tilt = mat_to_6d(yaw_mat(R).transpose(-1, -2) @ R)
        v_local = (
            R.transpose(-1, -2) @ v.unsqueeze(-1)
        ).squeeze(-1)
        w_local = (
            R.transpose(-1, -2) @ w.unsqueeze(-1)
        ).squeeze(-1)
        jmask = self.joint_mask[robot_ids]
        return torch.cat(
            (
                p[:, 2:3] / h[:, None] - 1.0,
                tilt,
                v_local / h[:, None],
                w_local,
                (q - self.default_q[robot_ids])
                / self.action_scale[robot_ids]
                * jmask,
                qd * 0.1 * jmask,
            ),
            -1,
        )

    def critic_features(self, S, robot_ids, reference):
        p, R, _, _, q, _ = S
        p_ref, R_ref, _, _, q_ref, _ = reference
        jmask = self.joint_mask[robot_ids]
        rel = mat_to_6d(R.transpose(-1, -2) @ R_ref)
        return torch.cat(
            (
                self.invariant(S, robot_ids),
                self.robot_embedding_features(robot_ids),
                self.joint_mask[robot_ids],
                self.action_mask[robot_ids],
                (q_ref - q) * self.reference_mask[robot_ids],
                p_ref - p,
                rel,
            ),
            -1,
        )

    def robot_embedding_features(self, robot_ids):
        return torch.stack(
            (
                self.height[robot_ids],
                torch.log1p(self.mass[robot_ids]),
                self.action_mask[robot_ids].sum(-1),
            ),
            -1,
        )


def tracking_reward(bank, S, robot_ids, reference, action, a_prev):
    """Dense, canonical-state version of MimicNow's tracking reward."""
    p, R, v, _, q, qd = S
    p_ref, R_ref, v_ref, _, q_ref, qd_ref = reference
    jmask = bank.joint_mask[robot_ids]
    reference_mask = bank.reference_mask[robot_ids]
    amask = bank.action_mask[robot_ids]
    jcount = jmask.sum(-1).clamp_min(1)
    acount = amask.sum(-1).clamp_min(1)

    rcount = reference_mask.sum(-1).clamp_min(1)
    qerr = (
        (q - q_ref).square() * reference_mask
    ).sum(-1) / rcount
    qderr = (
        (qd - qd_ref).square() * reference_mask
    ).sum(-1) / rcount
    perr = (p - p_ref).square().sum(-1)
    verr = (v - v_ref).square().sum(-1)
    rerr = rot_angle_sq(R_ref, R)
    rate = ((action - a_prev).square() * amask).sum(-1) / acount
    below = torch.relu(bank.q_lo[robot_ids] - q) * jmask
    above = torch.relu(q - bank.q_hi[robot_ids]) * jmask
    joint_limit = (below + above).sum(-1) / jcount

    height = bank.height[robot_ids]
    terms = (
        torch.exp(-qerr / 0.25)
        + 0.65 * torch.exp(-qderr / 4.0)
        + torch.exp(-perr / (0.12 * height) ** 2)
        + 0.5 * torch.exp(-verr / (0.5 * height) ** 2)
        + torch.exp(-rerr / 0.30)
        - 0.1 * rate
        - 2.0 * joint_limit
    )
    return terms * CONTROL_DT


def survival_probability(bank, S, robot_ids, reference):
    """Differentiable soft termination used by the actor and critic."""
    p, R = S[:2]
    p_ref, R_ref = reference[:2]
    height_err = (p[:, 2] - p_ref[:, 2]).abs()
    tilt_err = (R_ref[:, 2, 2] - R[:, 2, 2]).abs()
    hlim = 0.25 * bank.height[robot_ids] / 0.79
    alive_h = torch.sigmoid((hlim - height_err) / 0.01)
    alive_t = torch.sigmoid((0.8 - tilt_err) / 0.03)
    return alive_h * alive_t


def admissibility_cost(bank, S, robot_ids, action, a_prev):
    """Imagined safety barrier.

    Real self-collisions are active in Newton.  The shared world model does
    not predict contacts, so the imagined objective adds a differentiable
    joint-limit barrier and an action-rate barrier.  This is deliberately
    reported as a proxy; exact per-robot capsule clearance is not implied.
    """
    _, _, _, _, q, _ = S
    jmask = bank.joint_mask[robot_ids]
    amask = bank.action_mask[robot_ids]
    jcount = jmask.sum(-1).clamp_min(1)
    acount = amask.sum(-1).clamp_min(1)
    below = torch.relu(bank.q_lo[robot_ids] + 0.05 - q) * jmask
    above = torch.relu(q - bank.q_hi[robot_ids] + 0.05) * jmask
    limit = ((below + above) / 0.05).clamp_max(3.0).sum(-1) / jcount
    rate = ((action - a_prev).square() * amask).sum(-1) / acount
    return (0.35 * limit + 0.002 * rate) * CONTROL_DT


class RobotConditionedWorldModel(nn.Module):
    """Deterministic robot-conditioned dynamics with MimicNow semi-implicit integration."""

    def __init__(
        self,
        bank: RobotTensorBank,
        hidden=(1024, 1024, 1024),
        embedding_dim=64,
        semi_implicit=0.625,
    ):
        super().__init__()
        self.bank = bank
        self.embedding = nn.Embedding(NUM_ROBOTS, embedding_dim)
        self.in_dim = (
            WORLD_FEATURE_DIM
            + NUM_SLOTS
            + embedding_dim
            + 2 * NUM_SLOTS
        )
        self.out_dim = WORLD_OUT_DIM
        self.semi_implicit = float(semi_implicit)

        layers = []
        d = self.in_dim
        for h in hidden:
            layers += [
                nn.Linear(d, h),
                nn.LayerNorm(h),
                nn.SiLU(),
            ]
            d = h
        layers.append(nn.Linear(d, self.out_dim))
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4)
        self.inc_norm = RunningNorm(self.out_dim, eps=1e-4)
        self.register_buffer(
            "error_floor",
            torch.tensor(ERROR_FLOOR, dtype=torch.float32),
        )

    def inputs(self, S, action, robot_ids, jmask, amask):
        return torch.cat(
            (
                self.bank.invariant(S, robot_ids),
                action * amask,
                self.embedding(robot_ids),
                jmask,
                amask,
            ),
            -1,
        )

    @staticmethod
    def increments(S0, S1):
        p0, R0, v0, w0, q0, qd0 = S0
        p1, R1, v1, w1, q1, qd1 = S1
        Ht = yaw_mat(R0).transpose(-1, -2)
        Rt = R0.transpose(-1, -2)
        return torch.cat(
            (
                (Ht @ (p1 - p0).unsqueeze(-1)).squeeze(-1),
                so3_log(Rt @ R1),
                (Rt @ (v1 - v0).unsqueeze(-1)).squeeze(-1),
                (Rt @ (w1 - w0).unsqueeze(-1)).squeeze(-1),
                q1 - q0,
                qd1 - qd0,
            ),
            -1,
        )

    def _drift(self, S, v1, w1, qd1):
        p, R, v, w, q, qd = S
        b = CONTROL_DT * self.semi_implicit
        a = CONTROL_DT - b
        H = yaw_mat(R)
        return (
            (H.transpose(-1, -2) @ (a * v + b * v1).unsqueeze(-1)).squeeze(
                -1,
            ),
            (
                R.transpose(-1, -2) @ (a * w + b * w1).unsqueeze(-1)
            ).squeeze(-1),
            a * qd + b * qd1,
        )

    def net_targets(self, S, S1, increments=None):
        if increments is None:
            increments = self.increments(S, S1)
        dp, dth, dv, dw, dq, dqd = increments.split(
            (3, 3, 3, 3, NUM_SLOTS, NUM_SLOTS),
            -1,
        )
        gp, gth, gq = self._drift(S, S1[2], S1[3], S1[5])
        return torch.cat(
            (dp - gp, dth - gth, dv, dw, dq - gq, dqd),
            -1,
        )

    def add_drift(self, S, residual):
        p, R, v, w, q, qd = S
        dp, dth, dv, dw, dq, dqd = residual.split(
            (3, 3, 3, 3, NUM_SLOTS, NUM_SLOTS),
            -1,
        )
        v1 = v + (R @ dv.unsqueeze(-1)).squeeze(-1)
        w1 = w + (R @ dw.unsqueeze(-1)).squeeze(-1)
        qd1 = qd + dqd
        gp, gth, gq = self._drift(S, v1, w1, qd1)
        return torch.cat(
            (dp + gp, dth + gth, dv, dw, dq + gq, dqd),
            -1,
        )

    def step(self, S, action, robot_ids, jmask, amask):
        p, R, v, w, q, qd = S
        x = self.in_norm(self.inputs(S, action, robot_ids, jmask, amask))
        with torch.autocast(
            device_type=x.device.type,
            dtype=torch.bfloat16,
            enabled=x.is_cuda,
        ):
            y = self.net(x)
        y = y.float()
        residual = y * self.out_norm.std() + self.out_norm.mean
        d = self.add_drift(S, residual)
        dp, dth, dv, dw, dq, dqd = d.split(
            (3, 3, 3, 3, NUM_SLOTS, NUM_SLOTS),
            -1,
        )
        H = yaw_mat(R)
        p1 = p + (H @ dp.unsqueeze(-1)).squeeze(-1)
        R1 = R @ so3_exp(dth)
        v1 = v + (R @ dv.unsqueeze(-1)).squeeze(-1)
        w1 = w + (R @ dw.unsqueeze(-1)).squeeze(-1)
        q1 = q + dq * jmask
        qd1 = qd + dqd * jmask
        return p1, R1, v1, w1, q1, qd1

    def error_scale(self):
        return torch.maximum(self.inc_norm.std(), self.error_floor)

    @torch.no_grad()
    def observe(self, S, S1, action, robot_ids, jmask, amask):
        """Update running input/output scales from real Newton transitions."""
        x = self.inputs(S, action, robot_ids, jmask, amask)
        inc = self.increments(S, S1)
        target = self.net_targets(S, S1, inc)
        self.in_norm.update(x)
        self.inc_norm.update(inc)
        self.out_norm.update(target)


class RobotValueCritic(nn.Module):
    """Robot-conditioned twin critic over invariant state + reference errors."""

    def __init__(
        self,
        bank: RobotTensorBank,
        embedding_dim=64,
        hidden=(512, 512),
    ):
        super().__init__()
        self.bank = bank
        self.embedding = nn.Embedding(NUM_ROBOTS, embedding_dim)
        self.in_dim = (
            WORLD_FEATURE_DIM
            + embedding_dim
            + 2 * NUM_SLOTS
            + NUM_SLOTS
            + 3
            + 6
        )

        def make():
            layers = []
            d = self.in_dim
            for h in hidden:
                layers += [
                    nn.Linear(d, h),
                    nn.LayerNorm(h),
                    nn.SiLU(),
                ]
                d = h
            layers.append(nn.Linear(d, 1))
            return nn.Sequential(*layers)

        self.v1 = make()
        self.v2 = make()

    def features(self, S, robot_ids, reference):
        p, R, _, _, q, _ = S
        p_ref, R_ref, _, _, q_ref, _ = reference
        jmask = self.bank.joint_mask[robot_ids]
        rel = mat_to_6d(R.transpose(-1, -2) @ R_ref)
        return torch.cat(
            (
                self.bank.invariant(S, robot_ids),
                self.embedding(robot_ids),
                self.bank.joint_mask[robot_ids],
                self.bank.action_mask[robot_ids],
                (q_ref - q) * self.bank.reference_mask[robot_ids],
                p_ref - p,
                rel,
            ),
            -1,
        )

    def forward_features(self, x):
        return self.v1(x).squeeze(-1), self.v2(x).squeeze(-1)

    def forward(self, S, robot_ids, reference):
        return self.forward_features(
            self.features(S, robot_ids, reference),
        )


def ordered_lambda_targets(
    rewards,
    dones,
    values,
    gamma,
    lam,
):
    """Ordered λ-returns, rewards/dones [H,B], values [H+1,B]."""
    if rewards.ndim != 2 or dones.shape != rewards.shape:
        raise ValueError("Expected [H,B] rewards and dones")
    if values.shape != (rewards.shape[0] + 1, rewards.shape[1]):
        raise ValueError("Expected [H+1,B] values")
    value = values[-1]
    out = torch.empty_like(rewards)
    for t in range(rewards.shape[0] - 1, -1, -1):
        discount = gamma * (1.0 - dones[t])
        bootstrap = (1.0 - lam) * values[t + 1] + lam * value
        value = rewards[t] + discount * bootstrap
        out[t] = value
    return out
