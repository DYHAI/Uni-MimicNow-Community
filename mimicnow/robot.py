"""Robot profiles for QyroTech T1 (14 actuators), Q1 (22 DoF) and Unitree G1 (29 DoF).

Set ``MIMICNOW_ROBOT=t1`` (the default in this repository), ``q1`` or ``g1`` before
importing this module.  The profile selects the MJCF/USD asset, joint order, initial
pose, joint limits, motor dynamics and MimicNow action scaling.

T1 uses the official 14-actuator upright profile: twelve position-controlled
hip/knee joints plus two wheel joints driven by direct torque.  The policy action
for the twelve position joints is a target-offset residual; for the two wheels it
is direct torque divided by ``WHEEL_TORQUE_SCALE``.
"""
from __future__ import annotations

import os

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ROBOT = os.environ.get("MIMICNOW_ROBOT", "t1").strip().lower()


def _t1_profile():
    # Exact joint order of the official MJCF and converted USD articulation.
    names = [
        "FL_HIP_ROLL_Joint", "FL_HIP_PITCH_Joint", "FL_KNEE_Joint",
        "FR_HIP_ROLL_Joint", "FR_HIP_PITCH_Joint", "FR_KNEE_Joint",
        "RL_HIP_ROLL_Joint", "RL_HIP_PITCH_Joint", "RL_KNEE_Joint", "RL_FOOT_Joint",
        "RR_HIP_ROLL_Joint", "RR_HIP_PITCH_Joint", "RR_KNEE_Joint", "RR_FOOT_Joint",
    ]
    # Official upright T1 Pro pose from qyro_t1_locomotion, with the two front limbs
    # acting as arms and the two rear wheel-legs supporting the upright body.
    default = {
        "FL_HIP_ROLL_Joint": 0.12, "FL_HIP_PITCH_Joint": 1.48, "FL_KNEE_Joint": 0.25,
        "FR_HIP_ROLL_Joint": -0.12, "FR_HIP_PITCH_Joint": 1.48, "FR_KNEE_Joint": 0.25,
        "RL_HIP_ROLL_Joint": 0.0, "RL_HIP_PITCH_Joint": 1.70,
        "RL_KNEE_Joint": -0.30, "RL_FOOT_Joint": 0.0,
        "RR_HIP_ROLL_Joint": 0.0, "RR_HIP_PITCH_Joint": 1.70,
        "RR_KNEE_Joint": -0.30, "RR_FOOT_Joint": 0.0,
    }
    position_names = [
        "FL_HIP_ROLL_Joint", "FL_HIP_PITCH_Joint", "FL_KNEE_Joint",
        "FR_HIP_ROLL_Joint", "FR_HIP_PITCH_Joint", "FR_KNEE_Joint",
        "RL_HIP_ROLL_Joint", "RL_HIP_PITCH_Joint", "RL_KNEE_Joint",
        "RR_HIP_ROLL_Joint", "RR_HIP_PITCH_Joint", "RR_KNEE_Joint",
    ]
    torque_names = ["RL_FOOT_Joint", "RR_FOOT_Joint"]
    kp = (
        15.0, 15.0, 12.0, 15.0, 15.0, 12.0,
        35.0, 45.0, 45.0, 35.0, 45.0, 45.0,
    )
    kd = (
        1.0, 1.0, 0.8, 1.0, 1.0, 0.8,
        2.0, 2.5, 2.5, 2.0, 2.5, 2.5,
    )
    scales = (
        0.50, 0.50, 0.70, 0.50, 0.50, 0.70,
        0.35, 0.45, 0.50, 0.35, 0.45, 0.50,
    )
    dynamics = {
        name: (kp[i], kd[i], 32.0, 17.802, 0.002)
        for i, name in enumerate(position_names)
    }
    # Wheels are direct-torque actuators.  Their "dynamics" record the effort and
    # velocity limits; the action prior emits zero open-loop wheel torque and the
    # residual policy controls the 15 N*m motor channel directly.
    dynamics.update({
        "RL_FOOT_Joint": (0.0, 0.0, 15.0, 38.746, 0.001),
        "RR_FOOT_Joint": (0.0, 0.0, 15.0, 38.746, 0.001),
    })
    scales_by_name = {name: scales[i] for i, name in enumerate(position_names)}
    # 10.5 N*m per unit action follows qyro_t1_locomotion; env.py clamps to
    # the official 15 N*m wheel effort limit.
    scales_by_name.update({
        "RL_FOOT_Joint": 10.5,
        "RR_FOOT_Joint": 10.5,
    })
    tracked = [
        "BASELINK",
        "FL_HIP_ROLL_Link", "FL_HIP_PITCH_Link", "FL_KNEE_Link", "FL_FOOT_Link",
        "FR_HIP_ROLL_Link", "FR_HIP_PITCH_Link", "FR_KNEE_Link", "FR_FOOT_Link",
        "RL_HIP_ROLL_Link", "RL_HIP_PITCH_Link", "RL_KNEE_Link", "RL_FOOT_Link",
        "RR_HIP_ROLL_Link", "RR_HIP_PITCH_Link", "RR_KNEE_Link", "RR_FOOT_Link",
    ]
    return {
        "names": names,
        "default": default,
        "dynamics": dynamics,
        "action_scale": scales_by_name,
        "tracked": tracked,
        "root_height": 0.7127,
        "mjcf": os.path.join(DATA_DIR, "t1_description/xml/T1-V2-sim.xml"),
        "usd": os.path.join(DATA_DIR, "t1_usd/QD1_T1-V2.usda"),
        "variants": {},
        "position_joint_names": position_names,
        "torque_joint_names": torque_names,
        "wheel_torque_scale": 10.5,
        "root_body": "BASELINK",
    }


def _q1_profile():
    names = [
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
        "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
        "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_roll_joint", "waist_yaw_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    ]
    default = {
        "left_hip_pitch_joint": -0.09, "left_hip_roll_joint": -0.02, "left_hip_yaw_joint": -0.02,
        "left_knee_joint": 0.22, "left_ankle_pitch_joint": -0.13, "left_ankle_roll_joint": 0.0,
        "right_hip_pitch_joint": -0.09, "right_hip_roll_joint": 0.02, "right_hip_yaw_joint": 0.02,
        "right_knee_joint": 0.22, "right_ankle_pitch_joint": -0.13, "right_ankle_roll_joint": 0.0,
        "waist_roll_joint": 0.0, "waist_yaw_joint": 0.0,
        "left_shoulder_pitch_joint": 0.0, "left_shoulder_roll_joint": 0.18,
        "left_shoulder_yaw_joint": 0.0, "left_elbow_joint": 1.4,
        "right_shoulder_pitch_joint": 0.0, "right_shoulder_roll_joint": -0.18,
        "right_shoulder_yaw_joint": 0.0, "right_elbow_joint": 1.4,
    }
    # (stiffness, damping, effort_limit, velocity_limit, reflected armature).
    dynamics = {}
    for name in names:
        if any(k in name for k in ("hip_", "knee_")) or name == "waist_yaw_joint":
            dynamics[name] = (30.0, 1.5, 36.0, 36.0, 0.002)
        elif name == "waist_roll_joint":
            dynamics[name] = (80.0, 3.5, 36.0, 36.0, 0.002)
        elif "ankle_" in name:
            dynamics[name] = (20.0, 0.8, 21.0, 32.0, 0.002)
        else:
            dynamics[name] = (20.0, 0.8, 21.0, 22.0, 0.002)
    tracked = [
        "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
        "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
        "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
        "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
    ]
    return {
        "names": names,
        "default": default,
        "dynamics": dynamics,
        "action_scale": {name: 0.25 for name in names},
        "tracked": tracked,
        "root_height": 0.42,
        "mjcf": os.path.join(DATA_DIR, "q1_description/xml/q1_v3_mc_without_scene.xml"),
        "usd": os.path.join(DATA_DIR, "q1_usd/q1_v3.usda"),
        "variants": {},
        "position_joint_names": names,
        "torque_joint_names": [],
        "wheel_torque_scale": 0.0,
        "root_body": "torso_link",
    }


def _g1_profile():
    names = [
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
        "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
        "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
        "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
        "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    ]
    default = {
        ".*_hip_pitch_joint": -0.312, ".*_knee_joint": 0.669, ".*_ankle_pitch_joint": -0.363,
        ".*_elbow_joint": 0.6,
        "left_shoulder_roll_joint": 0.2, "left_shoulder_pitch_joint": 0.2,
        "right_shoulder_roll_joint": -0.2, "right_shoulder_pitch_joint": 0.2,
    }
    natural = 10 * 2.0 * 3.1415926535
    damping_ratio = 2.0
    arm = {
        "5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425,
    }
    motor = {
        "hip_pitch": (88.0, 32.0, arm["7520_14"]), "hip_roll": (139.0, 20.0, arm["7520_22"]),
        "hip_yaw": (88.0, 32.0, arm["7520_14"]), "knee": (139.0, 20.0, arm["7520_22"]),
        "ankle_pitch": (50.0, 37.0, 2 * arm["5020"]), "ankle_roll": (50.0, 37.0, 2 * arm["5020"]),
        "waist_yaw": (88.0, 32.0, arm["7520_14"]), "waist_roll": (50.0, 37.0, 2 * arm["5020"]),
        "waist_pitch": (50.0, 37.0, 2 * arm["5020"]),
        "shoulder_pitch": (25.0, 37.0, arm["5020"]), "shoulder_roll": (25.0, 37.0, arm["5020"]),
        "shoulder_yaw": (25.0, 37.0, arm["5020"]), "elbow": (25.0, 37.0, arm["5020"]),
        "wrist_roll": (25.0, 37.0, arm["5020"]), "wrist_pitch": (5.0, 22.0, arm["4010"]),
        "wrist_yaw": (5.0, 22.0, arm["4010"]),
    }
    dynamics, scales = {}, {}
    for name in names:
        key = name.replace("left_", "").replace("right_", "").replace("_joint", "")
        effort, velocity, reflected = motor[key]
        kp = reflected * natural**2
        kd = 2 * damping_ratio * reflected * natural
        dynamics[name] = (kp, kd, effort, velocity, reflected)
        scales[name] = 0.25 * effort / kp
    tracked = [
        "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
        "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
        "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
        "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
    ]
    return {
        "names": names, "default": default, "dynamics": dynamics, "action_scale": scales, "tracked": tracked,
        "root_height": 0.76,
        "mjcf": os.path.join(DATA_DIR, "g1_description/g1_29dof.xml"),
        "usd": os.path.join(DATA_DIR, "g1_usd/g1_29dof/g1_29dof.usda"),
        "variants": {"Physics": "mujoco"},
        "position_joint_names": names,
        "torque_joint_names": [],
        "wheel_torque_scale": 0.0,
        "root_body": "torso_link",
    }


PROFILE = (
    _t1_profile() if ROBOT == "t1"
    else _q1_profile() if ROBOT == "q1"
    else _g1_profile() if ROBOT == "g1"
    else None
)
if PROFILE is None:
    raise ValueError(f"Unknown MIMICNOW_ROBOT={ROBOT!r}; expected 't1', 'q1' or 'g1'")

JOINT_NAMES = PROFILE["names"]
NUM_JOINTS = len(JOINT_NAMES)
MJCF_PATH = PROFILE["mjcf"]
USD_PATH = PROFILE["usd"]
TRACKED_BODIES = PROFILE["tracked"]
ROOT_HEIGHT = PROFILE["root_height"]
DEFAULT_JOINT_POS = PROFILE["default"]
JOINT_DYNAMICS = PROFILE["dynamics"]
ACTION_SCALE = PROFILE["action_scale"]
POSITION_JOINT_NAMES = PROFILE["position_joint_names"]
TORQUE_JOINT_NAMES = PROFILE["torque_joint_names"]
POSITION_JOINT_INDICES = [JOINT_NAMES.index(name) for name in POSITION_JOINT_NAMES]
TORQUE_JOINT_INDICES = [JOINT_NAMES.index(name) for name in TORQUE_JOINT_NAMES]
WHEEL_TORQUE_SCALE = float(PROFILE["wheel_torque_scale"])
ROOT_BODY = PROFILE["root_body"]

# T1's official upright pose uses a root-link frame in which local +x points
# world up, local +y points right and local +z points forward.  MimicNow's
# reference store, yaw projection, action prior and mirror maps use the
# conventional humanoid control frame (+x forward, +y left, +z up).  The
# constant rotation C maps control-frame vectors to T1 root-link vectors, so
# R_root_asset = R_root_control @ C.  C is symmetric and orthogonal, hence the
# inverse conversion uses the same right multiplication.
T1_ROOT_FRAME_ROTATION = (
    torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    if ROBOT == "t1"
    else torch.eye(3, dtype=torch.float32)
)
KINEMATICS_ROOT_ROTATION = T1_ROOT_FRAME_ROTATION
CONTROL_FORWARD_LOCAL_AXIS = 2 if ROBOT == "t1" else 0


def to_asset_root_rotation(rotation: torch.Tensor) -> torch.Tensor:
    """Convert a control-frame root rotation to the asset-root rotation."""
    return rotation @ KINEMATICS_ROOT_ROTATION.to(rotation)


def from_asset_root_rotation(rotation: torch.Tensor) -> torch.Tensor:
    """Convert an asset-root rotation to the conventional control frame."""
    return rotation @ KINEMATICS_ROOT_ROTATION.to(rotation)

# Backwards-compatible names used by the upstream G1 scripts.
G1_JOINT_NAMES = JOINT_NAMES


def default_joint_pos_list() -> list[float]:
    if ROBOT in ("t1", "q1"):
        return [float(DEFAULT_JOINT_POS[name]) for name in JOINT_NAMES]
    import re

    out = []
    for name in JOINT_NAMES:
        value = 0.0
        for pattern, candidate in DEFAULT_JOINT_POS.items():
            if re.fullmatch(pattern, name):
                value = candidate
        out.append(value)
    return out


def action_scale(joint_name: str) -> float:
    return float(ACTION_SCALE[joint_name])


def joint_dynamics(joint_name: str) -> tuple[float, float, float, float, float]:
    return JOINT_DYNAMICS[joint_name]


def _actuators() -> dict[str, ImplicitActuatorCfg]:
    actuators = {}
    for name in JOINT_NAMES:
        stiffness, damping, effort, velocity, armature = joint_dynamics(name)
        actuators[name] = ImplicitActuatorCfg(
            joint_names_expr=[name], effort_limit_sim=effort, velocity_limit_sim=velocity,
            stiffness=stiffness, damping=damping, armature=armature,
        )
    return actuators


init_joint_pos = (
    {name: DEFAULT_JOINT_POS[name] for name in JOINT_NAMES}
    if ROBOT in ("t1", "q1") else DEFAULT_JOINT_POS
)

ACTION_SCALE_VECTOR = torch.tensor(
    [float(ACTION_SCALE[name]) for name in JOINT_NAMES], dtype=torch.float32,
)


def apply_hybrid_action_index(
    robot,
    default_q: torch.Tensor,
    xi: torch.Tensor,
    action: torch.Tensor,
    env_ids=None,
) -> None:
    """Apply position-offset actions and T1 wheel torques for selected environments.

    Q1 and G1 use every channel as a position-target offset.  T1 keeps the same
    semantics on its twelve position joints and interprets the two wheel channels
    as direct torque (clamped to the official motor limit).
    """
    target = default_q + xi[:, 1:1 + NUM_JOINTS] + ACTION_SCALE_VECTOR.to(action) * action
    if TORQUE_JOINT_INDICES:
        robot.set_joint_position_target_index(
            target=target[:, POSITION_JOINT_INDICES],
            joint_ids=POSITION_JOINT_INDICES,
            env_ids=env_ids,
        )
        torque = (action[:, TORQUE_JOINT_INDICES] * WHEEL_TORQUE_SCALE).clamp(-15.0, 15.0)
        robot.set_joint_effort_target_index(
            target=torque, joint_ids=TORQUE_JOINT_INDICES, env_ids=env_ids,
        )
    else:
        robot.set_joint_position_target_index(target=target, env_ids=env_ids)


def apply_hybrid_action_mask(
    robot,
    default_q: torch.Tensor,
    xi: torch.Tensor,
    action: torch.Tensor,
    env_mask: torch.Tensor,
) -> None:
    """Masked counterpart of :func:`apply_hybrid_action_index` for training resets."""
    target = default_q + xi[:, 1:1 + NUM_JOINTS] + ACTION_SCALE_VECTOR.to(action) * action
    position_mask = torch.zeros(NUM_JOINTS, dtype=torch.bool, device=action.device)
    position_mask[POSITION_JOINT_INDICES] = True
    robot.set_joint_position_target_mask(
        target=target, joint_mask=position_mask, env_mask=env_mask,
    )
    if TORQUE_JOINT_INDICES:
        torque = torch.zeros_like(action)
        torque[:, TORQUE_JOINT_INDICES] = (
            action[:, TORQUE_JOINT_INDICES] * WHEEL_TORQUE_SCALE
        ).clamp(-15.0, 15.0)
        torque_mask = torch.zeros(NUM_JOINTS, dtype=torch.bool, device=action.device)
        torque_mask[TORQUE_JOINT_INDICES] = True
        robot.set_joint_effort_target_mask(
            target=torque, joint_mask=torque_mask, env_mask=env_mask,
        )
ROBOT_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH, variants=PROFILE["variants"], activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, linear_damping=0.0, angular_damping=0.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=True),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, ROOT_HEIGHT), joint_pos=init_joint_pos, joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators=_actuators(),
)
G1_CFG = ROBOT_CFG
