"""Differentiable forward kinematics for the selected T1, Q1 or G1 robot profile."""
from __future__ import annotations

import mujoco
import numpy as np
import torch

from .robot import (
    FIXED_JOINT_POS,
    JOINT_NAMES,
    KINEMATICS_ROOT_ROTATION,
    MJCF_PATH,
    NUM_JOINTS,
    TRACKED_BODIES,
)
from .rotations import axis_angle_to_mat, quat_to_mat


class RobotKinematics:
    """Torch FK built from the selected robot's compiled MJCF.

    Both joint links and fixed links are retained so every tracked body has a
    world pose even when it has no actuated joint.
    """

    def __init__(self, device: str, tracked: list[str] = TRACKED_BODIES):
        m = mujoco.MjModel.from_xml_path(MJCF_PATH)
        self.device = device
        self.root_rotation = KINEMATICS_ROOT_ROTATION.to(device)
        jname_to_idx = {n: i for i, n in enumerate(JOINT_NAMES)}
        # USD conversion renames a few MJCF joints to unique names.
        if "torso_1" in jname_to_idx and "torso" not in jname_to_idx:
            jname_to_idx["torso"] = jname_to_idx["torso_1"]
        if "Waist_1" in jname_to_idx and "Waist" not in jname_to_idx:
            jname_to_idx["Waist"] = jname_to_idx["Waist_1"]
        bodies, parent, joint_idx, axes, offs_p, offs_R = [], [], [], [], [], []
        fixed_rotation = []
        mj_to_local = {}
        for b in range(1, m.nbody):
            name = m.body(b).name
            pb = int(m.body_parentid[b])
            if pb == 0:
                par = -1
            else:
                if pb not in mj_to_local:
                    raise RuntimeError(f"parent body for {name} has not been visited")
                par = mj_to_local[pb]
            mj_to_local[b] = len(bodies)
            bodies.append(name)
            parent.append(par)
            if m.body_jntnum[b] == 0:
                jid = -1
                joint_idx.append(-1)
                axes.append(np.zeros(3, dtype=np.float64))
                fixed_rotation.append(0.0)
            else:
                jid = int(m.body_jntadr[b])
                joint_name = m.joint(jid).name
                if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                    joint_idx.append(-1)
                    fixed_rotation.append(0.0)
                elif joint_name in jname_to_idx:
                    joint_idx.append(jname_to_idx[joint_name])
                    fixed_rotation.append(0.0)
                elif joint_name in FIXED_JOINT_POS:
                    joint_idx.append(-1)
                    fixed_rotation.append(
                        float(FIXED_JOINT_POS[joint_name]),
                    )
                else:
                    raise RuntimeError(
                        f"{joint_name}: neither active nor configured as "
                        "a fixed passive joint",
                    )
                axes.append(m.jnt_axis[jid].copy())
            offs_p.append(m.body_pos[b].copy())
            offs_R.append(m.body_quat[b].copy())
        self.body_names = bodies
        self.parent = parent
        self.joint_idx = joint_idx
        self.fixed_rotation = fixed_rotation
        self.fixed_theta = torch.tensor(
            fixed_rotation,
            dtype=torch.float32,
            device=device,
        )
        self.axes = torch.tensor(np.array(axes), dtype=torch.float32, device=device)
        self.off_p = torch.tensor(np.array(offs_p), dtype=torch.float32, device=device)
        self.off_R = quat_to_mat(torch.tensor(np.array(offs_R), dtype=torch.float32, device=device))
        self.tracked_idx = [bodies.index(n) for n in tracked]
        self.num_bodies = len(bodies)
        lo, hi = np.zeros(NUM_JOINTS), np.zeros(NUM_JOINTS)
        for j in range(m.njnt):
            n = m.joint(j).name
            if n in jname_to_idx:
                lo[jname_to_idx[n]], hi[jname_to_idx[n]] = m.jnt_range[j]
        self.q_lo = torch.tensor(lo, dtype=torch.float32, device=device)
        self.q_hi = torch.tensor(hi, dtype=torch.float32, device=device)

    def forward(self, p, R, v, w, q, qd, all_bodies: bool = False):
        # ``R`` is the root orientation in MimicNow's control frame.  The
        # official T1 link frames are related by one fixed orthogonal axis
        # transform, applied here before traversing the MJCF tree.
        R_asset = R @ self.root_rotation
        P = [None] * self.num_bodies
        Rs = [None] * self.num_bodies
        V = [None] * self.num_bodies
        W = [None] * self.num_bodies
        for i in range(self.num_bodies):
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i], V[i], W[i] = p, R_asset, v, w
                continue
            j = self.joint_idx[i]
            Rp = Rs[par]
            pi = P[par] + (Rp @ self.off_p[i].unsqueeze(-1)).squeeze(-1)
            R_off = Rp @ self.off_R[i]
            if j < 0:
                Ri = (
                    R_off
                    @ axis_angle_to_mat(
                        self.axes[i],
                        self.fixed_theta[i].to(q.dtype),
                    )
                    if self.fixed_rotation[i] != 0.0
                    else R_off
                )
                wi = W[par]
            else:
                Ri = R_off @ axis_angle_to_mat(self.axes[i], q[..., j])
                axis_w = (R_off @ self.axes[i].unsqueeze(-1)).squeeze(-1)
                wi = W[par] + axis_w * qd[..., j:j + 1]
            vi = V[par] + torch.cross(W[par], pi - P[par], dim=-1)
            P[i], Rs[i], V[i], W[i] = pi, Ri, vi, wi
        idx = range(self.num_bodies) if all_bodies else self.tracked_idx
        return (
            torch.stack([P[i] for i in idx], -2),
            torch.stack([Rs[i] for i in idx], -3),
            torch.stack([V[i] for i in idx], -2),
            torch.stack([W[i] for i in idx], -2),
        )


G1Kinematics = RobotKinematics
