"""Feasible start states on a robot with self-collisions (P_init).

A reset writes a reference frame into the simulator. In about 300 of the 129,514 clips the first frame has the two legs
touching or inside each other (up to 9.5 cm): a state the robot cannot be in; the simulator's first step then throws
the legs apart. `install(env, kin, gap)` wraps the environment's reset: after the reference state is written, the leg
joints of every reset environment whose legs are closer than `gap` are moved by the smallest joint change that
restores the gap (a few Gauss-Newton steps on the fitted leg-gap network), and written again. The reference, the
reward, the termination and the physics are unchanged, and training and evaluation resets use the same rule."""
import os

import torch

from .robot import (
    AUX_CLEARANCE_DISABLED_ROBOTS,
    DATA_DIR,
    GENERIC_ROBOT_NAMES,
    JOINT_NAMES,
    ROBOT,
)
from .self_collision import LegGapNet, UnifiedRobotClearance

LEG_GAP_NET = os.path.join(
    DATA_DIR,
    "g1_description" if ROBOT == "unitree_g1" else f"{ROBOT}_description",
    "leg_gap_net.pt",
)


class LegSeparator:
    def __init__(self, kin, device, gap=0.01, steps=12, path=None):
        ck = torch.load(path or LEG_GAP_NET, map_location="cpu", weights_only=False)
        self.net = LegGapNet().to(device)
        self.net.load_state_dict(ck["state"])
        self.net.requires_grad_(False)
        self.leg = torch.tensor([
            i for i, n in enumerate(JOINT_NAMES)
            if any(k in n.lower() for k in ("hip", "knee", "ankle"))
        ], device=device)
        self.lo, self.hi = kin.q_lo[self.leg], kin.q_hi[self.leg]
        self.gap, self.steps = float(gap), steps

    @torch.no_grad()
    def __call__(self, q):
        """q (n, 29) -> q with the legs at least `gap` apart, and the mask of rows that were moved."""
        x = q[:, self.leg].float().clone()
        g0, _ = self.net.value_and_grad(x)
        moved = g0 < self.gap
        if not bool(moved.any()):
            return q, moved
        y = x[moved]
        for _ in range(self.steps):
            g, dg = self.net.value_and_grad(y)
            need = (self.gap + 0.002 - g).clamp_min(0.)
            y = torch.minimum(torch.maximum(y + (need / dg.pow(2).sum(-1).clamp_min(1e-6)).unsqueeze(-1) * dg, self.lo), self.hi)
        out = q.clone()
        idx = moved.nonzero().flatten()
        out[idx[:, None], self.leg[None, :]] = y.to(out.dtype)
        return out, moved


class UnifiedLegSeparator:
    """Leg-gap P_init correction using the shared 13-robot clearance barrier."""

    def __init__(self, kin, motion, device, gap=0.01, steps=12, weight=1.0):
        from .mdp import MAX_STEP_REWARD

        self.clearance = UnifiedRobotClearance(
            device,
            motion,
            ROBOT,
            margin=max(float(gap), 0.05),
            floor=0.0,
            weight=weight,
        )
        self.device = device
        self.gap, self.steps = float(gap), steps
        self.leg = self.clearance.active_indices[
            self.clearance.active_slots < 12
        ]
        self.lo = kin.q_lo[self.leg]
        self.hi = kin.q_hi[self.leg]
        rid = torch.full(
            (1,),
            self.clearance.robot_id,
            dtype=torch.long,
            device=device,
        )[0]
        leg_pairs = (
            (self.clearance.barrier.pair_mask[rid] > 0.5)
            & (self.clearance.barrier.pair_weight[rid] > 0.5)
        )
        self.leg_pairs = leg_pairs.nonzero().flatten()
        self.scale = MAX_STEP_REWARD

    def __call__(self, q):
        if not len(self.leg) or not len(self.leg_pairs):
            return q, torch.zeros(
                q.shape[0],
                dtype=torch.bool,
                device=q.device,
            )
        base = q.clone()
        y0 = q[:, self.leg].float()
        with torch.no_grad():
            g0 = self._leg_gap(base, y0)
        moved = g0 < self.gap
        if not bool(moved.any()):
            return q, moved
        y = y0[moved].clone().detach()
        fixed = base[moved].float().clone()
        for _ in range(self.steps):
            with torch.enable_grad():
                y_graph = y.detach().requires_grad_(True)
                g = self._leg_gap(fixed, y_graph)
                grad = torch.autograd.grad(
                    g.sum(),
                    y_graph,
                    retain_graph=False,
                )[0]
            need = (
                self.gap + 0.002 - g.detach()
            ).clamp_min(0.0)
            denom = grad.square().sum(-1).clamp_min(1e-6)
            y = (
                y
                + (need / denom).unsqueeze(-1) * grad
            ).clamp(min=self.lo, max=self.hi)
        out = q.clone()
        idx = moved.nonzero().flatten()
        out[idx[:, None], self.leg[None, :]] = y.detach().to(out.dtype)
        return out, moved

    def _leg_gap(self, original_q, y):
        full = original_q.clone()
        full[:, self.leg] = y
        canonical = self.clearance._to_canonical(full)
        rid = torch.full(
            (full.shape[0],),
            self.clearance.robot_id,
            dtype=torch.long,
            device=full.device,
        )
        gaps = self.clearance.barrier(
            canonical,
            rid,
        )
        return gaps[:, self.leg_pairs].amin(-1)


class NoopLegSeparator:
    """No reference-start adjustment for robots without a fitted gap model."""

    def __call__(self, q):
        return q, torch.zeros(
            q.shape[0],
            dtype=torch.bool,
            device=q.device,
        )


def install(env, kin, gap=0.01, path=None, motion=None):
    """Wrap ``env.reset`` with the leg separation; ``path`` is the leg-gap network (default data/g1_description)."""
    if ROBOT in AUX_CLEARANCE_DISABLED_ROBOTS:
        sep = NoopLegSeparator()
        print(
            f"start-state leg separation disabled for {ROBOT}",
            flush=True,
        )
    elif ROBOT in GENERIC_ROBOT_NAMES and ROBOT != "unitree_g1":
        sep = UnifiedLegSeparator(
            kin,
            motion if motion is not None else env.motion,
            env.device,
            gap,
        )
    else:
        sep = LegSeparator(kin, env.device, gap, path=path)
    reset = env.reset

    def reset_feasible(env_ids, *args, **kwargs):
        reset(env_ids, *args, **kwargs)
        if len(env_ids) == 0:
            return
        q2, moved = sep(env.robot.data.joint_pos.torch[env_ids])
        if bool(moved.any()):
            ids = env_ids[moved]
            env.robot.write_joint_position_to_sim_index(position=q2[moved], env_ids=ids)
            env.robot.set_joint_position_target_index(target=q2[moved], env_ids=ids)

    env.reset = reset_feasible
    env.start_separator = sep  # the masked training reset (masked_reset.py) applies it to the state it writes
    if ROBOT not in AUX_CLEARANCE_DISABLED_ROBOTS:
        print(
            f"start states: legs closer than {100 * gap:g} cm at a "
            "reset are moved apart (smallest joint change)",
            flush=True,
        )
    return sep
