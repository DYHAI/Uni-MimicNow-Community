"""Canonical 32-slot Newton/MuJoCo-Warp environment for 13-robot MimicNow-RL."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from mimicnow.rotations import (
    mat_to_6d,
    mat_to_quat,
    quat_to_mat,
    rot_angle_sq,
    so3_exp,
    yaw_mat,
)

from .canonical import (
    NUM_SLOTS,
    Q1_DEFAULT,
    Q1_HOME_HEIGHT,
    Q1_SLOT_MAP,
)
from .model import GOAL_FRAMES
from .rl_models import state_to_vector, vector_to_state

CONTROL_DT = 0.02
BIN_FRAMES = 50
USD_FILES = {
    "unitree_h1": "unitree_h1/h1.usda",
    "robotis_op3": "robotis_op3/robotis_op3.usda",
    "unitree_g1": "unitree_g1/g1_29dof_rev_1_0.usda",
    "pal_talos": "pal_talos/talos.usda",
    "booster_t1": "booster_t1/T1.usda",
    "toddlerbot_2xc": "toddlerbot_2xc/toddlerbot_2xc.usda",
    "pndbotics_adam_lite": "pndbotics_adam_lite/adam_lite.usda",
    "apptronik_apollo": "apptronik_apollo/apptronik_apollo.usda",
    "berkeley_humanoid": "berkeley_humanoid/berkeley_humanoid.usda",
    "fourier_n1": "fourier_n1/N1.usda",
    "toddlerbot_2xm": "toddlerbot_2xm/toddlerbot_2xm.usda",
    "qyro_q1": "qyro_q1/q1_v3.usda",
    "qyro_t1_pro": "qyro_t1_pro/QD1_T1-V2.usda",
}


def _usd_joint_name(robot_id: str, joint_name: str) -> str:
    if robot_id == "unitree_h1" and joint_name == "torso":
        return "torso_1"
    if robot_id == "booster_t1" and joint_name == "Waist":
        return "Waist_1"
    return joint_name


def effort_limit(item: dict) -> float:
    if item.get("force_limited"):
        return max(map(abs, item["force_range"]))
    if item.get("joint_force_limited"):
        return max(map(abs, item["joint_force_range"]))
    if item.get("ctrl_limited") and "position" not in item["actuator_name"]:
        return max(map(abs, item["ctrl_range"]))
    return 100.0


class CanonicalMotionView:
    """Memory-mapped Q1 BONES-SEED store mapped on demand to a target robot."""

    def __init__(
        self,
        motion_dir: str | Path,
        profile: dict,
        device: torch.device,
    ):
        self.dir = Path(motion_dir)
        self.device = device
        self.profile = profile
        meta = json.loads((self.dir / "library.json").read_text())
        clips = meta["motions"]
        self.starts = np.asarray([c["start"] for c in clips], np.int64)
        self.lengths = np.asarray(
            [c["resampled_frames"] for c in clips],
            np.int64,
        )
        self.states = np.load(self.dir / "states.npy", mmap_mode="r")
        if self.states.shape[1] != 62:
            raise ValueError("Expected 62-column Q1 BONES-SEED store")
        self.clip_end = torch.tensor(
            self.starts + self.lengths - 1,
            dtype=torch.long,
            device=device,
        )
        self.clip_start = torch.tensor(
            self.starts,
            dtype=torch.long,
            device=device,
        )
        self.num_clips = len(clips)

        bins_per_clip = (self.lengths + BIN_FRAMES - 1) // BIN_FRAMES
        bin_offset = np.cumsum(bins_per_clip) - bins_per_clip
        bin_clip = np.repeat(np.arange(self.num_clips), bins_per_clip)
        bin_local = (
            np.arange(int(bin_offset[-1] + bins_per_clip[-1]))
            - np.repeat(bin_offset, bins_per_clip)
        )
        bin_start = self.starts[bin_clip] + bin_local * BIN_FRAMES
        bin_end = np.minimum(
            bin_start + BIN_FRAMES,
            self.starts[bin_clip] + self.lengths[bin_clip],
        )
        self.num_bins = len(bin_clip)
        self.bin_offset = torch.tensor(
            bin_offset,
            dtype=torch.long,
            device=device,
        )
        self.bin_clip_np = bin_clip
        self.bin_clip = torch.tensor(
            bin_clip,
            dtype=torch.long,
            device=device,
        )
        self.bin_start = torch.tensor(
            bin_start,
            dtype=torch.long,
            device=device,
        )
        self.bin_end = torch.tensor(
            bin_end,
            dtype=torch.long,
            device=device,
        )

        self.default_q = torch.tensor(
            profile["default_q"],
            dtype=torch.float32,
            device=device,
        )
        self.q_lo = torch.tensor(
            profile["q_lo"],
            dtype=torch.float32,
            device=device,
        )
        self.q_hi = torch.tensor(
            profile["q_hi"],
            dtype=torch.float32,
            device=device,
        )
        self.joint_mask = torch.tensor(
            profile["joint_mask"],
            dtype=torch.float32,
            device=device,
        )
        self.action_mask = torch.tensor(
            profile["action_mask"],
            dtype=torch.float32,
            device=device,
        )
        self.reference_mask = torch.tensor(
            profile.get("reference_mask", profile["joint_mask"]),
            dtype=torch.float32,
            device=device,
        )
        self.action_scale = torch.tensor(
            profile["action_scale"],
            dtype=torch.float32,
            device=device,
        )
        self.sign = torch.ones(NUM_SLOTS, dtype=torch.float32, device=device)
        for item in profile["actuators"]:
            self.sign[int(item["canonical_slot"])] = float(item["sign"])
        self.source_idx = torch.full((NUM_SLOTS,), -1, dtype=torch.long)
        self.source_default = torch.zeros(NUM_SLOTS, device=device)
        for q1_idx, slot in enumerate(Q1_SLOT_MAP):
            self.source_idx[slot] = q1_idx
            self.source_default[slot] = Q1_DEFAULT[q1_idx]
        self.height = float(profile["root_height"])
        self.height_scale = self.height / Q1_HOME_HEIGHT

    def uniform_frames(self, n: int) -> torch.Tensor:
        clips = torch.randint(
            0,
            self.num_clips,
            (n,),
            device=self.device,
        )
        clips_np = clips.detach().cpu().numpy()
        latest = np.maximum(self.lengths[clips_np] - GOAL_FRAMES - 1, 0)
        phase = np.floor(
            np.random.random(n) * (latest + 1),
        ).astype(np.int64)
        return torch.from_numpy(
            self.starts[clips_np] + phase,
        ).to(self.device)

    def random_frames(self, n: int, generator=None) -> torch.Tensor:
        # ``generator`` is kept for call-site compatibility; the sampler uses
        # the global seeded torch/numpy streams like MimicNow's original code.
        del generator
        return self.uniform_frames(n)

    def frame_bin(self, frames: torch.Tensor) -> torch.Tensor:
        clip = self.clip_id(frames)
        local = (frames - self.clip_start[clip]) // BIN_FRAMES
        return self.bin_offset[clip] + local

    def frames_from_bins(self, bins: torch.Tensor) -> torch.Tensor:
        start = self.bin_start[bins]
        end = torch.minimum(
            self.bin_end[bins],
            self.clip_end[self.bin_clip[bins]],
        )
        span = (end - start).clamp_min(1)
        phase = torch.floor(torch.rand_like(start.float()) * span.float())
        return (start + phase.long()).clamp_max(end - 1).clamp_min(start)

    def ref_state(self, frames: torch.Tensor):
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
        q = torch.minimum(
            torch.maximum(self.default_q + self.sign * delta, self.q_lo),
            self.q_hi,
        )
        q = torch.where(self.joint_mask > 0, q, torch.zeros_like(q))
        qd = torch.where(
            self.joint_mask > 0,
            self.sign * delta_qd,
            torch.zeros_like(q),
        )
        q = torch.where(
            self.reference_mask > 0,
            q,
            self.default_q,
        )
        qd = qd * self.reference_mask
        p_src = rows[..., :3]
        p = torch.empty_like(p_src)
        p[..., :2] = p_src[..., :2] * self.height_scale
        p[..., 2] = torch.clamp(
            self.height
            + (p_src[..., 2] - Q1_HOME_HEIGHT) * self.height_scale,
            min=0.12 * self.height_scale,
        )
        R = rows[..., 3:12].reshape(rows.shape[:-1] + (3, 3))
        v = rows[..., 12:15] * self.height_scale
        w = rows[..., 15:18]
        return p, R, v, w, q, qd

    def goals(self, frames: torch.Tensor) -> torch.Tensor:
        fut = frames[:, None] + torch.arange(
            GOAL_FRAMES,
            device=frames.device,
        )
        fut = torch.minimum(
            fut,
            self.clip_end[self.clip_id(frames)][:, None],
        )
        p, R, v, w, q, qd = self.ref_state(fut)
        p0, R0, _, _, _, _ = self.ref_state(frames)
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
        return goal.reshape(frames.shape[0], -1)

    def clip_id(self, frames: torch.Tensor) -> torch.Tensor:
        return torch.searchsorted(
            self.clip_end,
            frames,
            right=False,
        ).clamp_max(self.num_clips - 1)


class HardFragmentCurriculum:
    """Failure-aware reset mixture used by MimicNow-RL.

    Resets mix uniform frames with Thompson-sampled recently failing
    1-second bins and reverse run-ups from the predecessor bin.  World-model
    exams add flagged bins to the same candidate cache.
    """

    def __init__(
        self,
        motion: CanonicalMotionView,
        device: torch.device,
        hard_share: float = 0.4,
        reverse_share: float = 0.25,
        capacity: int = 4096,
        refresh_every: int = 8,
    ):
        self.motion = motion
        self.device = device
        self.hard_share = float(hard_share)
        self.reverse_share = float(reverse_share)
        self.capacity = int(capacity)
        self.refresh_every = int(refresh_every)
        self.failures = torch.zeros(motion.num_bins, device=device)
        self.visits = torch.zeros(motion.num_bins, device=device)
        self.exam_flags = torch.zeros(
            motion.num_bins,
            dtype=torch.bool,
            device=device,
        )
        self.candidates = torch.zeros(
            self.capacity,
            dtype=torch.long,
            device=device,
        )
        self.candidate_count = 0
        self.steps = 0

    @torch.no_grad()
    def observe(self, terminated: torch.Tensor, frames: torch.Tensor):
        bins = self.motion.frame_bin(frames)
        ones = torch.ones_like(bins, dtype=torch.float32)
        self.visits.scatter_add_(0, bins, ones)
        self.failures.scatter_add_(0, bins, terminated.float())
        self.steps += 1
        if self.steps % self.refresh_every == 0:
            self.refresh()

    @torch.no_grad()
    def set_exam_flags(self, failed_bins: torch.Tensor):
        self.exam_flags.zero_()
        if failed_bins.numel():
            self.exam_flags.index_fill_(
                0,
                failed_bins.clamp(0, self.motion.num_bins - 1),
                True,
            )
        self.refresh()

    @torch.no_grad()
    def refresh(self):
        candidate = (self.failures >= 0.5) | self.exam_flags
        idx = candidate.nonzero().flatten()
        if idx.numel() > self.capacity:
            score = (
                self.failures[idx] + 1.0
            ) / (self.visits[idx] + 2.0)
            idx = idx[torch.topk(score, self.capacity).indices]
        count = int(idx.numel())
        self.candidates.zero_()
        if count:
            self.candidates[:count].copy_(idx)
        self.candidate_count = count

    @torch.no_grad()
    def sample_frames(self, n: int):
        frames = self.motion.uniform_frames(n)
        bins = self.motion.frame_bin(frames)
        if (
            self.steps < 32
            or self.candidate_count == 0
            or self.hard_share <= 0
        ):
            return frames, bins

        pool = self.candidates[: self.candidate_count]
        alpha = self.failures[pool] + 0.5
        beta = (self.visits[pool] - self.failures[pool]).clamp_min(0) + 0.5
        scores = torch.distributions.Beta(alpha, beta).sample()
        selected = torch.rand(n, device=self.device) < self.hard_share
        count = int(selected.sum())
        if count:
            which = torch.multinomial(
                scores,
                count,
                replacement=True,
            )
            hard_bins = pool[which]
            # A reverse-curriculum share starts one bin before the failing
            # fragment, when that bin belongs to the same clip.
            reverse = torch.rand(count, device=self.device) < self.reverse_share
            previous = (hard_bins - 1).clamp_min(0)
            same_clip = (
                self.motion.bin_clip[previous]
                == self.motion.bin_clip[hard_bins]
            )
            hard_bins = torch.where(
                reverse & same_clip,
                previous,
                hard_bins,
            )
            hard_frames = self.motion.frames_from_bins(hard_bins)
            frames = frames.clone()
            frames[selected] = hard_frames
            bins = self.motion.frame_bin(frames)
        return frames, bins


def build_scene_cfg(profile: dict, usd_path: Path, num_envs: int):
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils import configclass

    init_joints = {}
    actuators = {}
    for item in profile["actuators"]:
        name = _usd_joint_name(profile["name"], item["joint_name"])
        a, b = item["source_limit"]
        init_joints[name] = float(
            np.clip(item["default"], min(a, b), max(a, b)),
        )
        effort = effort_limit(item)
        is_effort = item.get("control_mode", "position") == "effort"
        stiffness = (
            0.0 if is_effort
            else min(400.0, max(10.0, 1.5 * effort))
        )
        damping = (
            0.0 if is_effort
            else min(5.0, max(0.5, 0.15 * math.sqrt(stiffness)))
        )
        actuators[name] = ImplicitActuatorCfg(
            joint_names_expr=[name],
            effort_limit_sim=effort,
            velocity_limit_sim=38.7 if profile["name"] == "qyro_t1_pro" else 30.0,
            stiffness=stiffness,
            damping=damping,
            armature=0.003,
        )
    rot = (
        (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5))
        if profile["name"] == "qyro_t1_pro"
        else (1.0, 0.0, 0.0, 0.0)
    )
    cfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd_path),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, float(profile["root_height"])),
            rot=rot,
            joint_pos=init_joints,
        ),
        soft_joint_pos_limit_factor=0.95,
        actuators=actuators,
    )

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(
            prim_path="/World/ground",
            spawn=sim_utils.GroundPlaneCfg(),
        )
        robot = cfg

    return SceneCfg(
        num_envs=num_envs,
        env_spacing=0.0,
        replicate_physics=True,
    )


def make_meta_sim_cfg(device: str = "cuda:0"):
    import isaaclab.sim as sim_utils
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    return sim_utils.SimulationCfg(
        dt=CONTROL_DT,
        device=device,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=600,
                nconmax=100,
                cone="pyramidal",
                integrator="implicitfast",
                use_mujoco_contacts=True,
            ),
            num_substeps=4,
            use_cuda_graph=False,
        ),
    )


class MetaTrackingSim:
    def __init__(
        self,
        profile: dict,
        motion_dir: str | Path,
        num_envs: int,
        sim_cfg,
        device: str = "cuda:0",
        training: bool = True,
        reset_noise: float = 0.15,
        max_episode_steps: int = 300,
        hard_share: float = 0.4,
        carry_share: float = 0.2,
        carry_capacity: int = 4096,
    ):
        from isaaclab.sim import SimulationContext
        from isaaclab.utils import instantiate

        self.profile = profile
        self.robot_id = int(profile["id"])
        self.device = torch.device(device)
        self.N = num_envs
        self.motion = CanonicalMotionView(motion_dir, profile, self.device)
        self.sim_cfg = sim_cfg
        self.sim = SimulationContext(sim_cfg)
        usd = (
            Path(__file__).resolve().parents[1]
            / "assets/usd"
            / USD_FILES[profile["name"]]
        )
        self.scene = instantiate(
            build_scene_cfg(profile, usd, num_envs),
        )
        self.sim.reset()
        self.robot = self.scene["robot"]
        names = list(self.robot.joint_names)
        self.slot_indices = [-1] * NUM_SLOTS
        self.slot_items = []
        for item in profile["actuators"]:
            usd_name = _usd_joint_name(profile["name"], item["joint_name"])
            idx = names.index(usd_name)
            slot = int(item["canonical_slot"])
            self.slot_indices[slot] = idx
            self.slot_items.append((slot, idx, item))
        self.active_indices = [idx for _, idx, _ in self.slot_items]
        self.active_slots = [slot for slot, _, _ in self.slot_items]
        self.position_items = [
            item for item in self.slot_items
            if item[2].get("control_mode", "position") == "position"
        ]
        self.effort_items = [
            item for item in self.slot_items
            if item[2].get("control_mode") == "effort"
        ]
        self.position_indices = [
            idx for _, idx, _ in self.position_items
        ]
        self.effort_indices = [
            idx for _, idx, _ in self.effort_items
        ]
        self.effort_slots = [
            slot for slot, _, _ in self.effort_items
        ]
        self.effort_scales = torch.tensor(
            [
                float(item.get("torque_scale", 10.5))
                for _, _, item in self.effort_items
            ],
            dtype=torch.float32,
            device=device,
        )
        self.effort_limits = torch.tensor(
            [
                min(15.0, effort_limit(item))
                for _, _, item in self.effort_items
            ],
            dtype=torch.float32,
            device=device,
        )

        self.default_q = torch.tensor(
            profile["default_q"],
            dtype=torch.float32,
            device=device,
        )
        self.q_lo = torch.tensor(
            profile["q_lo"],
            dtype=torch.float32,
            device=device,
        )
        self.q_hi = torch.tensor(
            profile["q_hi"],
            dtype=torch.float32,
            device=device,
        )
        self.action_scale = torch.tensor(
            profile["action_scale"],
            dtype=torch.float32,
            device=device,
        )
        self.joint_mask = torch.tensor(
            profile["joint_mask"],
            dtype=torch.float32,
            device=device,
        )
        self.action_mask = torch.tensor(
            profile["action_mask"],
            dtype=torch.float32,
            device=device,
        )
        self.reference_mask = torch.tensor(
            profile.get("reference_mask", profile["joint_mask"]),
            dtype=torch.float32,
            device=device,
        )
        self.sign = torch.ones(NUM_SLOTS, device=device)
        for slot, _, item in self.slot_items:
            self.sign[slot] = float(item["sign"])

        self.is_training = bool(training)
        self.reset_noise = float(reset_noise) if training else 0.0
        self.max_episode_steps = int(max_episode_steps)
        self.hard_share = float(hard_share)
        self.carry_share = float(carry_share)
        self.curriculum = (
            HardFragmentCurriculum(
                self.motion,
                self.device,
                hard_share=hard_share,
            )
            if training
            else None
        )

        self.carry_capacity = int(carry_capacity)
        state_dim = 18 + 2 * NUM_SLOTS
        self.carry_s = torch.zeros(
            self.carry_capacity,
            state_dim,
            device=self.device,
        )
        self.carry_a = torch.zeros(
            self.carry_capacity,
            NUM_SLOTS,
            device=self.device,
        )
        self.carry_f = torch.full(
            (self.carry_capacity,),
            -1,
            dtype=torch.long,
            device=self.device,
        )
        self.carry_bin = torch.full_like(self.carry_f, -1)

        self.f = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.ep_step = torch.zeros(
            num_envs,
            dtype=torch.long,
            device=device,
        )
        self.a_prev = torch.zeros(
            num_envs,
            NUM_SLOTS,
            device=device,
        )
        self.reset(torch.arange(num_envs, device=device))

    @property
    def joint_mask_batch(self):
        return self.joint_mask.expand(self.N, -1)

    @property
    def action_mask_batch(self):
        return self.action_mask.expand(self.N, -1)

    def set_eval_mode(self):
        self.is_training = False
        self.reset_noise = 0.0
        self.curriculum = None
        self.carry_share = 0.0

    def state(self):
        d = self.robot.data
        pose = d.root_link_pose_w.torch
        vel = d.root_link_vel_w.torch
        p = pose[:, :3] - self.scene.env_origins
        quat = pose[:, 3:7]
        R = quat_to_mat(torch.cat((quat[:, 3:4], quat[:, :3]), -1))
        if self.profile["name"] == "qyro_t1_pro":
            C = torch.tensor(
                [[0, 0, 1], [0, -1, 0], [1, 0, 0]],
                dtype=R.dtype,
                device=R.device,
            )
            R = R @ C
        q = torch.zeros(self.N, NUM_SLOTS, device=self.device)
        qd = torch.zeros_like(q)
        jp, jv = d.joint_pos.torch, d.joint_vel.torch
        for slot, idx, _ in self.slot_items:
            q[:, slot] = jp[:, idx]
            qd[:, slot] = jv[:, idx]
        return p, R, vel[:, :3], vel[:, 3:6], q, qd

    def _actual_from_canonical(self, qcanonical):
        actual = torch.zeros(
            qcanonical.shape[0],
            self.robot.num_joints,
            device=self.device,
        )
        for slot, idx, item in self.slot_items:
            delta = qcanonical[:, slot] - self.default_q[slot]
            actual[:, idx] = (
                float(item["default"]) + float(item["sign"]) * delta
            )
            a, b = item["source_limit"]
            actual[:, idx].clamp_(min=min(a, b), max=max(a, b))
        return actual

    def _canonical_from_actual(self, q_actual):
        q = torch.zeros(
            q_actual.shape[0],
            NUM_SLOTS,
            device=self.device,
        )
        for slot, idx, item in self.slot_items:
            q[:, slot] = self.default_q[slot] + float(item["sign"]) * (
                q_actual[:, idx] - float(item["default"])
            )
        return q * self.joint_mask

    def _apply_action_targets(self, action, env_ids=None):
        q_target = self.default_q + self.action_scale * action
        actual_target = self._actual_from_canonical(q_target)
        if not self.effort_indices:
            self.robot.set_joint_position_target_index(
                target=actual_target,
                env_ids=env_ids,
            )
            return
        if self.position_indices:
            self.robot.set_joint_position_target_index(
                target=actual_target[:, self.position_indices],
                joint_ids=self.position_indices,
                env_ids=env_ids,
            )
        torque = (
            action[:, self.effort_slots] * self.effort_scales
        )
        torque = torch.maximum(
            torch.minimum(torque, self.effort_limits),
            -self.effort_limits,
        )
        self.robot.set_joint_effort_target_index(
            target=torque,
            joint_ids=self.effort_indices,
            env_ids=env_ids,
        )

    def _apply_reset_targets(self, q_actual, env_ids):
        if not self.effort_indices:
            self.robot.set_joint_position_target_index(
                target=q_actual,
                env_ids=env_ids,
            )
            return
        if self.position_indices:
            self.robot.set_joint_position_target_index(
                target=q_actual[:, self.position_indices],
                joint_ids=self.position_indices,
                env_ids=env_ids,
            )
        self.robot.set_joint_effort_target_index(
            target=torch.zeros(
                q_actual.shape[0],
                len(self.effort_indices),
                device=self.device,
            ),
            joint_ids=self.effort_indices,
            env_ids=env_ids,
        )

    def _add_reset_noise(self, p, R, v, w, q):
        if self.reset_noise <= 0:
            return p, R, v, w, q
        n = p.shape[0]
        scale = self.motion.height_scale * self.reset_noise
        p = p + torch.stack(
            (
                torch.empty(n, device=self.device).uniform_(-0.08, 0.08) * scale,
                torch.empty(n, device=self.device).uniform_(-0.08, 0.08) * scale,
                torch.empty(n, device=self.device).uniform_(-0.01, 0.01) * scale,
            ),
            -1,
        )
        rv = torch.stack(
            (
                torch.empty(n, device=self.device).uniform_(-0.05, 0.05),
                torch.empty(n, device=self.device).uniform_(-0.05, 0.05),
                torch.empty(n, device=self.device).uniform_(-0.05, 0.05),
            ),
            -1,
        ) * self.reset_noise
        R = so3_exp(rv) @ R
        v = v + torch.stack(
            (
                torch.empty(n, device=self.device).uniform_(-0.25, 0.25) * scale,
                torch.empty(n, device=self.device).uniform_(-0.25, 0.25) * scale,
                torch.empty(n, device=self.device).uniform_(-0.10, 0.10) * scale,
            ),
            -1,
        )
        w = w + torch.stack(
            (
                torch.empty(n, device=self.device).uniform_(-0.25, 0.25),
                torch.empty(n, device=self.device).uniform_(-0.25, 0.25),
                torch.empty(n, device=self.device).uniform_(-0.25, 0.25),
            ),
            -1,
        ) * self.reset_noise
        q = q + (
            torch.empty_like(q).uniform_(-0.04, 0.04)
            * self.joint_mask
            * self.reset_noise
        )
        return p, R, v, w, q

    @torch.no_grad()
    def _capture_carry(self, S1, f0, f1, action, terminated, clip_end):
        b0 = self.motion.frame_bin(f0)
        b1 = self.motion.frame_bin(f1)
        capture = (
            (b1 != b0)
            & ~terminated
            & (f1 < clip_end)
            & self.is_training
        )
        if not bool(capture.any()):
            return
        slots = (b1 % self.carry_capacity)[capture]
        state = state_to_vector(S1)[capture]
        actions = action[capture]
        self.carry_s[slots] = state
        self.carry_a[slots] = actions
        self.carry_f[slots] = f1[capture]
        self.carry_bin[slots] = b1[capture]

    def reset(self, env_ids, frames=None):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        if frames is None:
            if self.curriculum is not None:
                frames, bins = self.curriculum.sample_frames(n)
            else:
                frames = self.motion.uniform_frames(n)
                bins = self.motion.frame_bin(frames)
        else:
            bins = self.motion.frame_bin(frames)

        p, R, v, w, q, qd = self.motion.ref_state(frames)
        p, R, v, w, q = self._add_reset_noise(p, R, v, w, q)
        a_prev = torch.zeros(n, NUM_SLOTS, device=self.device)

        if (
            self.is_training
            and self.carry_share > 0
            and self.carry_capacity > 0
        ):
            slots = bins % self.carry_capacity
            stored_f = self.carry_f[slots]
            use = (
                (stored_f >= 0)
                & (self.carry_bin[slots] == bins)
                & (stored_f <= frames)
                & (
                    torch.rand(n, device=self.device)
                    < self.carry_share
                )
            )
            if bool(use.any()):
                cp, cR, cv, cw, cq, cqd = vector_to_state(
                    self.carry_s[slots],
                )
                u1, u2 = use[:, None], use[:, None, None]
                p = torch.where(u1, cp, p)
                R = torch.where(u2, cR, R)
                v = torch.where(u1, cv, v)
                w = torch.where(u1, cw, w)
                q = torch.where(u1, cq, q)
                qd = torch.where(u1, cqd, qd)
                a_prev = torch.where(
                    u1,
                    self.carry_a[slots],
                    a_prev,
                )
                frames = torch.where(use, stored_f, frames)

        q = torch.minimum(torch.maximum(q, self.q_lo), self.q_hi)
        R_asset = R
        if self.profile["name"] == "qyro_t1_pro":
            C = torch.tensor(
                [[0, 0, 1], [0, -1, 0], [1, 0, 0]],
                dtype=R.dtype,
                device=R.device,
            )
            R_asset = R @ C
        quat = mat_to_quat(R_asset)
        pose = torch.cat(
            (
                p + self.scene.env_origins[env_ids],
                quat[:, 1:4],
                quat[:, 0:1],
            ),
            -1,
        )
        self.robot.write_root_link_pose_to_sim_index(
            root_pose=pose,
            env_ids=env_ids,
        )
        self.robot.write_root_link_velocity_to_sim_index(
            root_velocity=torch.cat((v, w), -1),
            env_ids=env_ids,
        )
        q_actual = self._actual_from_canonical(q)
        qd_actual = torch.zeros(
            n,
            self.robot.num_joints,
            device=self.device,
        )
        for slot, idx, item in self.slot_items:
            qd_actual[:, idx] = float(item["sign"]) * qd[:, slot]
        self.robot.write_joint_position_to_sim_index(
            position=q_actual,
            env_ids=env_ids,
        )
        self.robot.write_joint_velocity_to_sim_index(
            velocity=qd_actual,
            env_ids=env_ids,
        )
        self._apply_reset_targets(q_actual, env_ids)
        self.f[env_ids] = frames
        self.ep_step[env_ids] = 0
        self.a_prev[env_ids] = a_prev
        self.scene.reset(env_ids)

    def obs(self, S, a_prev, f):
        p, R, v, w, q, qd = S
        qd = qd * self.joint_mask
        w_local = (
            R.transpose(-1, -2) @ w.unsqueeze(-1)
        ).squeeze(-1)
        gravity = -R[..., 2, :]
        _, Rref, _, _, _, _ = self.motion.ref_state(f)
        rel = mat_to_6d(R.transpose(-1, -2) @ Rref)
        return torch.cat(
            (
                (q - self.default_q) * self.joint_mask,
                qd,
                w_local,
                gravity,
                a_prev * self.action_mask,
                rel,
                self.joint_mask_batch,
                self.action_mask_batch,
            ),
            -1,
        )

    def goal(self, f):
        return self.motion.goals(f)

    def _reward(self, S1, reference, action, a_prev):
        p, R, v, _, q, qd = S1
        p_ref, R_ref, v_ref, _, q_ref, qd_ref = reference
        track_mask = self.reference_mask
        jcount = track_mask.sum().clamp_min(1)
        all_count = self.joint_mask.sum().clamp_min(1)
        acount = self.action_mask.sum().clamp_min(1)
        qerr = ((q - q_ref).square() * track_mask).sum(-1) / jcount
        qderr = (
            (qd - qd_ref).square() * track_mask
        ).sum(-1) / jcount
        perr = (p - p_ref).square().sum(-1)
        verr = (v - v_ref).square().sum(-1)
        rerr = rot_angle_sq(R_ref, R)
        rate = (
            (action - a_prev).square() * self.action_mask
        ).sum(-1) / acount
        below = torch.relu(self.q_lo - q) * self.joint_mask
        above = torch.relu(q - self.q_hi) * self.joint_mask
        joint_limit = (below + above).sum(-1) / all_count
        h = self.motion.height
        return (
            torch.exp(-qerr / 0.25)
            + 0.65 * torch.exp(-qderr / 4.0)
            + torch.exp(-perr / (0.12 * h) ** 2)
            + 0.5 * torch.exp(-verr / (0.5 * h) ** 2)
            + torch.exp(-rerr / 0.30)
            - 0.1 * rate
            - 2.0 * joint_limit
        ) * CONTROL_DT

    def step(self, action):
        action = action.clamp(-12.0, 12.0) * self.action_mask
        S0 = self.state()
        f0 = self.f.clone()
        ep_step0 = self.ep_step.clone()
        a_prev0 = self.a_prev.clone()
        obs0 = self.obs(S0, a_prev0, f0)

        self._apply_action_targets(action)
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(CONTROL_DT)
        S1 = self.state()

        f1 = f0 + 1
        clip_id = self.motion.clip_id(f0)
        end = self.motion.clip_end[clip_id]
        f1 = torch.minimum(f1, end)
        reference = self.motion.ref_state(f1)
        reward = self._reward(S1, reference, action, a_prev0)

        height_err = (S1[0][:, 2] - reference[0][:, 2]).abs()
        tilt_err = (
            reference[1][:, 2, 2] - S1[1][:, 2, 2]
        ).abs()
        terminated = (
            (height_err > 0.25 * (self.motion.height / 0.79))
            | (tilt_err > 0.8)
            | ~torch.isfinite(S1[0]).all(-1)
        )
        timeout = (
            (f0 + 1 >= end)
            | (ep_step0 + 1 >= self.max_episode_steps)
        )
        done = terminated | timeout

        if self.is_training:
            self._capture_carry(
                S1,
                f0,
                f1,
                action,
                terminated,
                end,
            )
            if self.curriculum is not None:
                self.curriculum.observe(terminated, f1)

        out = {
            "s": S0,
            "s1": S1,
            "obs": obs0,
            "a": action,
            "a_prev": a_prev0,
            "reward": reward,
            "done": done,
            "term": terminated,
            "f": f0,
            "f1": f1,
            "robot_id": torch.full_like(f0, self.robot_id),
            "joint_mask": self.joint_mask_batch,
            "action_mask": self.action_mask_batch,
            "ep_step": ep_step0,
        }
        self.f = f1
        self.ep_step = ep_step0 + 1
        self.a_prev = action.clone()
        done_ids = done.nonzero().flatten()
        if len(done_ids):
            self.reset(done_ids)
        return out
