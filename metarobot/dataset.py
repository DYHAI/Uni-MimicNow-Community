"""Synthetic policy batch sampler over all 129,514 BONES-SEED clips and 13 robots."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from mimicnow.rotations import mat_to_6d, yaw_mat

from .canonical import (
    NUM_ROBOTS,
    NUM_SLOTS,
    Q1_DEFAULT,
    Q1_HOME_HEIGHT,
    Q1_JOINT_NAMES,
    Q1_SLOT_MAP,
)
from .model import GOAL_FRAMES, HISTORY


class UniversalMotionSampler:
    def __init__(
        self,
        motion_dir: str | Path,
        profiles_path: str | Path,
        device: str = "cuda:0",
        seed: int = 0,
    ):
        self.motion_dir = Path(motion_dir)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        library = json.loads((self.motion_dir / "library.json").read_text())
        clips = library["motions"]
        self.clip_starts = np.asarray([c["start"] for c in clips], np.int64)
        self.clip_lengths = np.asarray([c["resampled_frames"] for c in clips], np.int64)
        self.num_clips = len(clips)
        self.states = np.load(self.motion_dir / "states.npy", mmap_mode="r")
        if self.states.shape[1] != 62:
            raise ValueError("Universal sampler expects the 62-column Q1 BONES-SEED store")
        self.source_home_height = Q1_HOME_HEIGHT

        profiles = json.loads(Path(profiles_path).read_text())
        robots = profiles["robots"]
        if len(robots) != NUM_ROBOTS:
            raise ValueError(f"Expected {NUM_ROBOTS} profiles, got {len(robots)}")
        self.profiles = robots
        self.default_q = torch.tensor([r["default_q"] for r in robots], dtype=torch.float32, device=self.device)
        self.q_lo = torch.tensor([r["q_lo"] for r in robots], dtype=torch.float32, device=self.device)
        self.q_hi = torch.tensor([r["q_hi"] for r in robots], dtype=torch.float32, device=self.device)
        self.action_scale = torch.tensor([r["action_scale"] for r in robots], dtype=torch.float32, device=self.device)
        self.joint_mask = torch.tensor([r["joint_mask"] for r in robots], dtype=torch.float32, device=self.device)
        self.action_mask = torch.tensor([r["action_mask"] for r in robots], dtype=torch.float32, device=self.device)
        self.height_scale = torch.tensor(
            [r["root_height"] / self.source_home_height for r in robots], dtype=torch.float32, device=self.device,
        )

        # Canonical semantic sign from each target actuator's world axis.
        self.sign = torch.ones((NUM_ROBOTS, NUM_SLOTS), dtype=torch.float32, device=self.device)
        for r_idx, robot in enumerate(robots):
            for item in robot["actuators"]:
                self.sign[r_idx, int(item["canonical_slot"])] = float(item["sign"])

        self.source_q1_index = torch.full((NUM_SLOTS,), -1, dtype=torch.long)
        for q1_idx, slot in enumerate(Q1_SLOT_MAP):
            self.source_q1_index[slot] = q1_idx
        self.source_q1_default = torch.zeros(NUM_SLOTS, dtype=torch.float32)
        for q1_idx, slot in enumerate(Q1_SLOT_MAP):
            self.source_q1_default[slot] = Q1_DEFAULT[q1_idx]

        split = np.arange(self.num_clips) % 50
        self.train_clips = np.nonzero(split != 0)[0]
        self.val_clips = np.nonzero(split == 0)[0]
        self.valid_slot = self.source_q1_index >= 0
        self.span = HISTORY - 1 + GOAL_FRAMES  # 19 frames: 9 past + current + 9 future

    def _balanced_robot_ids(self, batch_size: int) -> torch.Tensor:
        reps = int(np.ceil(batch_size / NUM_ROBOTS))
        order = np.tile(np.arange(NUM_ROBOTS), (reps, 1)).reshape(-1)[:batch_size]
        self.rng.shuffle(order)
        return torch.from_numpy(order.astype(np.int64))

    def sample(self, batch_size: int, *, validation: bool = False, noise: float = 0.1):
        clip_pool = self.val_clips if validation else self.train_clips
        clips = self.rng.choice(clip_pool, batch_size, replace=True)
        starts = self.clip_starts[clips]
        lengths = self.clip_lengths[clips]
        # Keep at least the last requested goal inside the clip; random phase
        # across the complete clip gives all action classes coverage.
        latest = np.maximum(lengths - GOAL_FRAMES - 1, 0)
        phase = np.floor(self.rng.random(batch_size) * (latest + 1)).astype(np.int64)
        offsets = np.arange(self.span)[None, :] - (HISTORY - 1)
        local = np.clip(phase[:, None] + offsets, 0, lengths[:, None] - 1)
        rows = np.asarray(self.states[starts[:, None] + local], dtype=np.float32)
        return self._prepare(torch.from_numpy(rows), batch_size, validation=validation, noise=noise)

    def _prepare(self, rows: torch.Tensor, batch_size: int, *, validation: bool, noise: float):
        dev = self.device
        robot_ids = self._balanced_robot_ids(batch_size).to(dev)
        rows = rows.to(dev)
        B, T, _ = rows.shape
        q_source = rows[..., 18:40]
        qd_source = rows[..., 40:62]
        delta = torch.zeros((B, T, NUM_SLOTS), device=dev)
        delta_qd = torch.zeros((B, T, NUM_SLOTS), device=dev)
        src_default = self.source_q1_default.to(dev)
        for slot, q1_idx in enumerate(self.source_q1_index.tolist()):
            if q1_idx >= 0:
                delta[..., slot] = q_source[..., q1_idx] - src_default[slot]
                delta_qd[..., slot] = qd_source[..., q1_idx]
        default = self.default_q[robot_ids][:, None, :]
        sign = self.sign[robot_ids][:, None, :]
        q_lo = self.q_lo[robot_ids][:, None, :]
        q_hi = self.q_hi[robot_ids][:, None, :]
        target_q = torch.minimum(torch.maximum(default + sign * delta, q_lo), q_hi)
        target_qd = sign * delta_qd
        jmask = self.joint_mask[robot_ids][:, None, :]
        amask = self.action_mask[robot_ids][:, None, :]
        target_q = torch.where(jmask > 0, target_q, torch.zeros_like(target_q))
        target_qd = torch.where(jmask > 0, target_qd, torch.zeros_like(target_qd))

        # Root goal in the existing MimicNow frame convention.
        R = rows[..., 3:12].reshape(B, T, 3, 3)
        current = HISTORY - 1
        r0 = R[:, current]
        h0 = yaw_mat(r0)
        h0t = h0.transpose(-1, -2)
        scale = self.height_scale[robot_ids][:, None]
        root_p = rows[..., :3]
        dp = (root_p - root_p[:, current:current + 1]) * scale[..., None]
        dp_goal = (h0t.unsqueeze(1) @ dp.unsqueeze(-1)).squeeze(-1)
        rel = r0.transpose(-1, -2).unsqueeze(1) @ R
        rot6 = mat_to_6d(rel)
        linear_v = rows[..., 12:15] * scale[..., None]
        local_v = (R.transpose(-1, -2) @ linear_v.unsqueeze(-1)).squeeze(-1)
        local_w = (R.transpose(-1, -2) @ rows[..., 15:18].unsqueeze(-1)).squeeze(-1)
        goal_all = torch.cat((dp_goal, rot6, local_v, local_w, target_q, target_qd * 0.1), -1)
        goal = goal_all[:, current:current + GOAL_FRAMES].reshape(B, -1)

        # Observation history. q_ref is perturbed around the reference to teach
        # corrective residual targets; invalid slots stay exactly masked.
        mask_hist = jmask.expand(-1, T, -1)
        sigma = noise if not validation else max(noise, 0.05)
        q_noise = torch.randn((B, T, NUM_SLOTS), device=dev) * sigma
        q_hist = torch.minimum(torch.maximum(target_q + q_noise * mask_hist, q_lo), q_hi)
        q_obs = (q_hist - default) * mask_hist
        qd_noise = torch.randn_like(target_qd) * sigma * 2.0
        qd_obs = (target_qd + qd_noise) * mask_hist
        w_obs = local_w
        gravity = -R[..., 2, :]
        prior = torch.zeros_like(q_obs)
        default_t = default.expand(-1, T, -1)
        scale_t = self.action_scale[robot_ids][:, None, :].expand(-1, T, -1)
        prior[:, 1:] = (target_q[:, :-1] - default_t[:, :-1]) / scale_t[:, :-1]
        prior = prior.clamp(-8.0, 8.0) * mask_hist
        rel_self = torch.eye(3, device=dev).expand(B, T, 3, 3)
        rel6 = mat_to_6d(rel_self)
        joint_mask_t = self.joint_mask[robot_ids][:, None, :].expand(-1, T, -1)
        actuator_mask_t = self.action_mask[robot_ids][:, None, :].expand(-1, T, -1)
        obs_all = torch.cat(
            (q_obs, qd_obs, w_obs, gravity, prior, rel6, joint_mask_t, actuator_mask_t), -1,
        )
        obs_hist = obs_all[:, :HISTORY]

        current_q = target_q[:, current]
        current_qd = target_qd[:, current]
        scale_action = self.action_scale[robot_ids]
        target_action = (current_q - self.default_q[robot_ids] + 0.05 * current_qd) / scale_action
        target_action = target_action * self.action_mask[robot_ids]
        return {
            "obs_hist": obs_hist.contiguous(),
            "goal": goal.contiguous(),
            "robot_ids": robot_ids,
            "joint_mask": self.joint_mask[robot_ids].contiguous(),
            "actuator_mask": self.action_mask[robot_ids].contiguous(),
            "target_action": target_action.contiguous(),
            "target_q": current_q.contiguous(),
            "target_qd": current_qd.contiguous(),
            "scale_action": scale_action,
        }

