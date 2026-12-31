"""Motion-tracking simulator on Isaac Lab 3 (kit-less, Newton physics with the MuJoCo-Warp solver).

The environment is a thin batched wrapper: it applies the joint setpoint, steps MuJoCo-Warp, labels
the transition with the analytic reward/termination of :mod:`mimicnow.mdp`, and resets episodes to
reference-motion states. The robot collides with itself and with the ground (see :mod:`mimicnow.robot`).
Training uses the subclass built by :func:`mimicnow.training_reset.training_sim_class`, which replaces
:meth:`TrackingSim.step`; the step here is the evaluator's.
"""

from __future__ import annotations

import os

import torch
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from newton import ModelFlags

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass, instantiate, replace

from .mdp import MAX_STEP_REWARD, MDP, flatten_state
from .motion import CONTROL_DT, MotionLib
from .robot import (
    JOINT_NAMES,
    NUM_JOINTS,
    POSITION_JOINT_INDICES,
    ROBOT,
    ROBOT_CFG,
    ROOT_BODY,
    TORQUE_JOINT_INDICES,
    action_scale,
    apply_hybrid_action_index,
    from_asset_root_rotation,
    to_asset_root_rotation,
)
from .rotations import mat_to_quat, quat_to_mat, so3_exp


def finite_state_mask(S):
    """Per-environment mask that is true only when every state component is finite."""
    finite = torch.ones(
        S[0].shape[:-1],
        dtype=torch.bool,
        device=S[0].device,
    )
    for value in S:
        finite &= torch.isfinite(value).flatten(1).all(-1)
    return finite


def replace_nonfinite_state(previous, current, finite):
    """Substitute a finite previous state for rows where physics produced NaN/Inf."""
    output = []
    for old, new in zip(previous, current):
        mask = finite.reshape(
            finite.shape + (1,) * (new.ndim - finite.ndim),
        )
        output.append(torch.where(mask, new, old))
    return tuple(output)


@configclass
class TrackingSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    robot = replace(ROBOT_CFG, prim_path="{ENV_REGEX_NS}/Robot")


def make_sim(device: str) -> SimulationContext:
    """Simulation config: 20 ms control step, MuJoCo-Warp substeps, pyramidal cone, implicitfast."""
    nconmax = int(os.environ.get("MIMICNOW_NCONMAX", "100"))
    njmax = int(os.environ.get("MIMICNOW_NJMAX", "1000" if ROBOT in ("t1", "q1") else "500"))
    solver_iterations = int(
        os.environ.get("MIMICNOW_SOLVER_ITERS", "100"),
    )
    line_search_iterations = int(
        os.environ.get("MIMICNOW_LS_ITERS", "50"),
    )
    physics = NewtonCfg(
        # The upstream capacity 128 leaves this GPU short of MuJoCo-Warp's lazy EPA scratch
        # after both training graphs are resident. A 20k-frame sample of the reference store
        # peaks at 54 contacts per world; 100 keeps a nearly 2x margin without selecting a
        # smaller collision set in any observed state.
        solver_cfg=MJWarpSolverCfg(
            njmax=njmax,
            nconmax=nconmax,
            iterations=solver_iterations,
            ls_iterations=line_search_iterations,
            cone="pyramidal",
            integrator="implicitfast",
            use_mujoco_contacts=True,
        ),
        # T1/Q1's 500 Hz controllers use ten 2 ms substeps at 50 Hz;
        # Menagerie robots keep MimicNow's upstream four substeps.
        num_substeps=(
            10 if ROBOT in ("t1", "q1", "qyro_t1_pro", "qyro_q1")
            else 4
        ),
        # The full 4,320-environment physics graph needs memory outside this card's 16 GiB when
        # the complete BONES-SEED reference is resident. Eager execution changes no physics or
        # training arithmetic; set MIMICNOW_NEWTON_CUDA_GRAPH=1 on a larger GPU.
        use_cuda_graph=os.environ.get("MIMICNOW_NEWTON_CUDA_GRAPH", "0") == "1",
    )
    return sim_utils.SimulationCfg(dt=CONTROL_DT, device=device, physics=physics)


class TrackingSim:
    """Batched G1 motion-tracking simulator.

    Must be constructed inside ``launch_simulation(sim_cfg, ...)`` with ``sim_cfg`` from :func:`make_sim`.
    """

    def __init__(self, sim_cfg, num_envs: int, motion: MotionLib, mdp: MDP, gamma: float = 0.99, eval_mode: bool = False,
                 max_episode_steps: int = 500, reset_noise: bool = True):
        self.device = sim_cfg.device
        self.sim = SimulationContext(sim_cfg)
        self.scene = instantiate(TrackingSceneCfg(num_envs=num_envs, env_spacing=0.0, replicate_physics=True))
        self.sim.reset()
        self.robot = self.scene["robot"]
        assert list(self.robot.joint_names) == JOINT_NAMES, self.robot.joint_names
        self.N = num_envs
        self.motion, self.mdp, self.gamma = motion, mdp, gamma
        self.eval_mode = eval_mode
        self.max_episode_steps = max_episode_steps if not eval_mode else 10**9
        self.reset_noise = reset_noise and not eval_mode
        dev = self.device
        self.default_q = self.robot.data.default_joint_pos.torch[0].clone()
        self.alpha = torch.tensor([action_scale(n) for n in JOINT_NAMES], device=dev)
        self.torso_id = self.robot.find_bodies(ROOT_BODY)[0][0]

        # ---- sim context xi = [friction, joint offsets, torso com offset(3)] ----
        self.xi = torch.zeros(self.N, 1 + NUM_JOINTS + 3, device=dev)
        self.eval_friction = float(os.environ.get("MIMICNOW_EVAL_FRICTION", "1.0"))
        self._setup_friction()
        if eval_mode:
            self.xi[:, 0] = self.eval_friction
        else:
            self.xi[:, 0] = torch.empty(self.N, device=dev).uniform_(0.3, 1.2)
            com = torch.stack(
                (
                    torch.empty(self.N, device=dev).uniform_(-0.025, 0.025),
                    torch.empty(self.N, device=dev).uniform_(-0.05, 0.05),
                    torch.empty(self.N, device=dev).uniform_(-0.05, 0.05),
                ),
                -1,
            )
            self.xi[:, 1 + NUM_JOINTS:4 + NUM_JOINTS] = com
            default_com = self.robot.data.body_com_pose_b.torch[:, self.torso_id, :3].clone()
            self.robot.set_coms_index(coms=(default_com + com).unsqueeze(1), body_ids=[self.torso_id])
        self._apply_friction()

        # ---- episode bookkeeping ----
        self.f = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, NUM_JOINTS, device=dev)
        self.start_bin = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_disc_ret = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        self.G_max = MAX_STEP_REWARD / (1 - gamma)
        self.bin_G = torch.full((motion.num_bins,), 0.0, device=dev)
        self.bin_w_avg = torch.full((motion.num_bins,), 1.0 / motion.num_bins, device=dev)
        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.reset(torch.arange(self.N, device=dev))

    # ------------------------------------------------------------------ friction
    def _setup_friction(self):
        mgr = self.sim.backend_manager
        model = mgr.get_model()
        self._mu_view = wp.to_torch(self.robot._root_view.get_attribute("shape_material_mu", model)[:, 0])
        # ground shapes (body == -1): lowest friction of the range, since MuJoCo takes the max of a pair
        shape_body = wp.to_torch(model.shape_body)
        mu_all = wp.to_torch(model.shape_material_mu)
        mu_all[shape_body < 0] = 0.3 if not self.eval_mode else self.eval_friction

    def _apply_friction(self):
        self._mu_view[:] = self.xi[:, :1]
        self.sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    # ------------------------------------------------------------------ state
    def state(self):
        d = self.robot.data
        pose = d.root_link_pose_w.torch.clone()
        vel = d.root_link_vel_w.torch.clone()
        p = pose[:, :3] - self.scene.env_origins
        quat = pose[:, 3:7]  # Isaac Lab 3 uses xyzw
        R_asset = quat_to_mat(torch.cat((quat[:, 3:4], quat[:, :3]), -1))
        R = from_asset_root_rotation(R_asset)
        return (p, R, vel[:, :3], vel[:, 3:6], d.joint_pos.torch.clone(), d.joint_vel.torch.clone())

    def assert_state_finite(self, label, S, f, a, ep_step):
        """Opt-in host check used to locate the first non-finite simulator state."""
        if os.environ.get("MIMICNOW_ASSERT_FINITE", "0") != "1":
            return
        names = ("p", "R", "v", "w", "q", "qd")
        finite = torch.ones(self.N, dtype=torch.bool, device=self.device)
        for value in S:
            finite &= torch.isfinite(value).flatten(1).all(-1)
        bad = (~finite).nonzero(as_tuple=False).flatten()
        if len(bad) == 0:
            return
        shown = bad[:8]
        details = {
            name: [
                {
                    "min": float(value[i].min()),
                    "max": float(value[i].max()),
                    "nonfinite": int(
                        (~torch.isfinite(value[i])).sum(),
                    ),
                }
                for i in shown.tolist()
            ]
            for name, value in zip(names, S)
        }
        raise RuntimeError(
            f"non-finite simulator state at {label}: "
            f"envs={bad.tolist()} "
            f"frames={f[bad].tolist()} "
            f"ep_steps={ep_step[bad].tolist()} "
            f"actions={a[bad].tolist()} details={details}",
        )

    # ------------------------------------------------------------------ reset
    def sample_frames(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.motion
        soft = torch.softmax(-25.0 * self.bin_G / self.G_max, 0)
        self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        probs = 0.5 / m.num_bins + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        bins = torch.multinomial(probs, n, replacement=True)
        start = m.bin_start[bins]
        end = torch.minimum(start + 50, m.clip_end[m.bin_clip[bins]])  # keep >= 1 step before the clip end
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        return f, bins

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        dev = self.device
        if frames is None:
            frames, bins = self.sample_frames(n)
        else:
            bins = self.motion.frame_bin[frames]
        m = self.motion
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        if self.reset_noise:
            p = p + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.05, 0.05), torch.empty(n, device=dev).uniform_(-0.05, 0.05),
                 torch.empty(n, device=dev).uniform_(-0.01, 0.01)), -1)  # fmt: skip
            rv = torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.1, 0.1), torch.empty(n, device=dev).uniform_(-0.1, 0.1),
                 torch.empty(n, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            R = so3_exp(rv) @ R
            v = v + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.5, 0.5), torch.empty(n, device=dev).uniform_(-0.5, 0.5),
                 torch.empty(n, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            w = w + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.52, 0.52), torch.empty(n, device=dev).uniform_(-0.52, 0.52),
                 torch.empty(n, device=dev).uniform_(-0.78, 0.78)), -1)  # fmt: skip
            q = q + torch.empty_like(q).uniform_(-0.1, 0.1)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        quat = mat_to_quat(to_asset_root_rotation(R))
        pose = torch.cat((p + self.scene.env_origins[env_ids], quat[:, 1:4], quat[:, 0:1]), -1)
        self.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=torch.cat((v, w), -1), env_ids=env_ids)
        self.robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=qd, env_ids=env_ids)
        if TORQUE_JOINT_INDICES:
            self.robot.set_joint_position_target_index(
                target=q[:, POSITION_JOINT_INDICES],
                joint_ids=POSITION_JOINT_INDICES,
                env_ids=env_ids,
            )
            self.robot.set_joint_effort_target_index(
                target=torch.zeros(n, len(TORQUE_JOINT_INDICES), device=dev),
                joint_ids=TORQUE_JOINT_INDICES,
                env_ids=env_ids,
            )
        else:
            self.robot.set_joint_position_target_index(target=q, env_ids=env_ids)
        self.f[env_ids] = frames
        self.ep_step[env_ids] = 0
        self.a_prev[env_ids] = 0.0
        self.start_bin[env_ids] = bins
        self.ep_disc_ret[env_ids] = 0.0
        self.ep_ret[env_ids] = 0.0
        if not self.eval_mode:
            self.xi[env_ids, 1:1 + NUM_JOINTS] = torch.empty(n, NUM_JOINTS, device=dev).uniform_(-0.01, 0.01)
        self.scene.reset(env_ids)

    # ------------------------------------------------------------------ step
    def step(self, a: torch.Tensor) -> dict:
        """One control step of every environment (evaluation: episodes are not reset here)."""
        S = self.state()
        f = self.f.clone()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        ep_step = self.ep_step.clone()
        apply_hybrid_action_index(self.robot, self.default_q, xi, a)
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(CONTROL_DT)
        raw_S1 = self.state()
        finite = finite_state_mask(raw_S1)
        S1 = replace_nonfinite_state(S, raw_S1, finite)
        self.assert_state_finite("step", S1, f, a, ep_step)
        f1 = f + 1
        r, terms = self.mdp.reward(S1, f1, a, a_prev, terms=True)
        term = self.mdp.termination(S1, f1) | ~finite
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        done = term | timeout
        r = torch.where(finite, r, torch.zeros_like(r))
        terms = {
            name: torch.where(finite, value, torch.zeros_like(value))
            for name, value in terms.items()
        }
        out = {
            "s": flatten_state(S), "a": a.clone(), "a_prev": a_prev, "f": f, "s1": flatten_state(S1), "r": r,
            "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms,
        }  # fmt: skip
        self.f = f1
        self.ep_step = ep_step + 1
        self.a_prev = a.clone()
        self.failed_eval |= term & ~self.done_eval
        self.done_eval |= done
        return out
