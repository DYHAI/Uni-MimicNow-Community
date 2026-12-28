#!/usr/bin/env python3
"""Extract canonical 32-slot profiles from the 11 Menagerie and 2 Qyro models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metarobot.canonical import (  # noqa: E402
    AXIS_VECTOR,
    NUM_SLOTS,
    Q1_DEFAULT,
    Q1_HOME_HEIGHT,
    Q1_JOINT_NAMES,
    Q1_SLOT_MAP,
    ROBOT_NAMES,
    SLOT_AXIS,
)

DEFAULT_MENAGERIE = Path("/home/ding/main/Program/Zoo_IsaacLab/thirdparty/mujoco_menagerie")

MODEL_FILES = {
    "unitree_h1": "h1.xml",
    "robotis_op3": "op3.xml",
    "unitree_g1": "g1.xml",
    "pal_talos": "talos_position.xml",
    "booster_t1": "t1.xml",
    "toddlerbot_2xc": "toddlerbot_2xc.xml",
    "pndbotics_adam_lite": "adam_lite.xml",
    "apptronik_apollo": "apptronik_apollo.xml",
    "berkeley_humanoid": "berkeley_humanoid.xml",
    "fourier_n1": "n1.xml",
    "toddlerbot_2xm": "toddlerbot_2xm.xml",
}

MAPPINGS = {
    "unitree_h1": {
        "left_hip_yaw": 0, "left_hip_roll": 1, "left_hip_pitch": 2, "left_knee": 3, "left_ankle": 4,
        "right_hip_yaw": 6, "right_hip_roll": 7, "right_hip_pitch": 8, "right_knee": 9, "right_ankle": 10,
        "torso": 12,
        "left_shoulder_pitch": 15, "left_shoulder_roll": 16, "left_shoulder_yaw": 17, "left_elbow": 18,
        "right_shoulder_pitch": 22, "right_shoulder_roll": 23, "right_shoulder_yaw": 24, "right_elbow": 25,
    },
    "robotis_op3": {
        "head_pan": 29, "head_tilt": 31,
        "l_sho_pitch": 15, "l_sho_roll": 16, "l_el": 18,
        "r_sho_pitch": 22, "r_sho_roll": 23, "r_el": 25,
        "l_hip_yaw": 0, "l_hip_roll": 1, "l_hip_pitch": 2, "l_knee": 3,
        "l_ank_pitch": 4, "l_ank_roll": 5,
        "r_hip_yaw": 6, "r_hip_roll": 7, "r_hip_pitch": 8, "r_knee": 9,
        "r_ank_pitch": 10, "r_ank_roll": 11,
    },
    "unitree_g1": {name: i for i, name in enumerate((
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
        "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
        "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
        "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
        "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    ))},
    "pal_talos": {
        "torso_1_joint": 12, "torso_2_joint": 14,
        "head_1_joint": 31, "head_2_joint": 29,
        "arm_left_1_joint": 15, "arm_left_2_joint": 16, "arm_left_3_joint": 17,
        "arm_left_4_joint": 18, "arm_left_5_joint": 19, "arm_left_6_joint": 20, "arm_left_7_joint": 21,
        "arm_right_1_joint": 22, "arm_right_2_joint": 23, "arm_right_3_joint": 24,
        "arm_right_4_joint": 25, "arm_right_5_joint": 26, "arm_right_6_joint": 27, "arm_right_7_joint": 28,
        "leg_left_1_joint": 0, "leg_left_2_joint": 1, "leg_left_3_joint": 2,
        "leg_left_4_joint": 3, "leg_left_5_joint": 4, "leg_left_6_joint": 5,
        "leg_right_1_joint": 6, "leg_right_2_joint": 7, "leg_right_3_joint": 8,
        "leg_right_4_joint": 9, "leg_right_5_joint": 10, "leg_right_6_joint": 11,
    },
    "booster_t1": {
        "AAHead_yaw": 29, "Head_pitch": 31,
        "Left_Shoulder_Pitch": 15, "Left_Shoulder_Roll": 16,
        "Left_Elbow_Pitch": 18, "Left_Elbow_Yaw": 21,
        "Right_Shoulder_Pitch": 22, "Right_Shoulder_Roll": 23,
        "Right_Elbow_Pitch": 25, "Right_Elbow_Yaw": 28,
        "Waist": 12,
        "Left_Hip_Pitch": 2, "Left_Hip_Roll": 1, "Left_Hip_Yaw": 0, "Left_Knee_Pitch": 3,
        "Left_Ankle_Pitch": 4, "Left_Ankle_Roll": 5,
        "Right_Hip_Pitch": 8, "Right_Hip_Roll": 7, "Right_Hip_Yaw": 6, "Right_Knee_Pitch": 9,
        "Right_Ankle_Pitch": 10, "Right_Ankle_Roll": 11,
    },
    "pndbotics_adam_lite": {
        "hipPitch_Left": 2, "hipRoll_Left": 1, "hipYaw_Left": 0,
        "kneePitch_Left": 3, "anklePitch_Left": 4, "ankleRoll_Left": 5,
        "hipPitch_Right": 8, "hipRoll_Right": 7, "hipYaw_Right": 6,
        "kneePitch_Right": 9, "anklePitch_Right": 10, "ankleRoll_Right": 11,
        "waistRoll": 13, "waistPitch": 14, "waistYaw": 12,
        "shoulderPitch_Left": 15, "shoulderRoll_Left": 16, "shoulderYaw_Left": 17,
        "elbow_Left": 18, "wristYaw_Left": 21,
        "shoulderPitch_Right": 22, "shoulderRoll_Right": 23, "shoulderYaw_Right": 24,
        "elbow_Right": 25, "wristYaw_Right": 28,
    },
    "apptronik_apollo": {
        "torso_yaw": 12, "torso_roll": 13, "torso_pitch": 14,
        "neck_yaw": 29, "neck_roll": 30, "neck_pitch": 31,
        "l_shoulder_aa": 16, "l_shoulder_ie": 17, "l_shoulder_fe": 15,
        "l_elbow_fe": 18, "l_wrist_roll": 19, "l_wrist_pitch": 20, "l_wrist_yaw": 21,
        "r_shoulder_aa": 23, "r_shoulder_ie": 24, "r_shoulder_fe": 22,
        "r_elbow_fe": 25, "r_wrist_roll": 26, "r_wrist_pitch": 27, "r_wrist_yaw": 28,
        "l_hip_ie": 0, "l_hip_aa": 1, "l_hip_fe": 2, "l_knee_fe": 3,
        "l_ankle_ie": 5, "l_ankle_pd": 4,
        "r_hip_ie": 6, "r_hip_aa": 7, "r_hip_fe": 8, "r_knee_fe": 9,
        "r_ankle_ie": 11, "r_ankle_pd": 10,
    },
    "berkeley_humanoid": {
        "LL_HR": 0, "LL_HAA": 1, "LL_HFE": 2, "LL_KFE": 3, "LL_FFE": 4, "LL_FAA": 5,
        "LR_HR": 6, "LR_HAA": 7, "LR_HFE": 8, "LR_KFE": 9, "LR_FFE": 10, "LR_FAA": 11,
    },
    "fourier_n1": {
        "left_hip_pitch_joint": 2, "left_hip_roll_joint": 1, "left_hip_yaw_joint": 0,
        "left_knee_pitch_joint": 3, "left_ankle_roll_joint": 5, "left_ankle_pitch_joint": 4,
        "right_hip_pitch_joint": 8, "right_hip_roll_joint": 7, "right_hip_yaw_joint": 6,
        "right_knee_pitch_joint": 9, "right_ankle_roll_joint": 11, "right_ankle_pitch_joint": 10,
        "waist_yaw_joint": 12,
        "left_shoulder_pitch_joint": 15, "left_shoulder_roll_joint": 16,
        "left_shoulder_yaw_joint": 17, "left_elbow_pitch_joint": 18, "left_wrist_yaw_joint": 21,
        "right_shoulder_pitch_joint": 22, "right_shoulder_roll_joint": 23,
        "right_shoulder_yaw_joint": 24, "right_elbow_pitch_joint": 25, "right_wrist_yaw_joint": 28,
    },
}

for name in ("toddlerbot_2xc", "toddlerbot_2xm"):
    MAPPINGS[name] = {
        "neck_yaw_drive": 29, "neck_pitch_act": 31,
        "waist_act_1": 13, "waist_act_2": 14,
        "left_hip_pitch": 2, "left_hip_roll": 1, "left_hip_yaw_drive": 0, "left_knee": 3,
        "left_ankle_roll": 5, "left_ankle_pitch": 4,
        "right_hip_pitch": 8, "right_hip_roll": 7, "right_hip_yaw_drive": 6, "right_knee": 9,
        "right_ankle_roll": 11, "right_ankle_pitch": 10,
        "left_shoulder_pitch": 15, "left_shoulder_roll": 16, "left_shoulder_yaw_drive": 17,
        "left_elbow_roll": 18, "left_elbow_yaw_drive": 19, "left_wrist_pitch_drive": 20,
        "left_wrist_roll": 21,
        "right_shoulder_pitch": 22, "right_shoulder_roll": 23, "right_shoulder_yaw_drive": 24,
        "right_elbow_roll": 25, "right_elbow_yaw_drive": 26, "right_wrist_pitch_drive": 27,
        "right_wrist_roll": 28,
    }

QYRO_Q1_MAP = {
    name: slot for name, slot in zip(Q1_JOINT_NAMES, Q1_SLOT_MAP)
}
QYRO_T1_MAP = {
    "FL_HIP_ROLL_Joint": 24, "FL_HIP_PITCH_Joint": 22, "FL_KNEE_Joint": 25,
    "FR_HIP_ROLL_Joint": 17, "FR_HIP_PITCH_Joint": 15, "FR_KNEE_Joint": 18,
    "RL_HIP_ROLL_Joint": 6, "RL_HIP_PITCH_Joint": 8, "RL_KNEE_Joint": 9, "RL_FOOT_Joint": 10,
    "RR_HIP_ROLL_Joint": 0, "RR_HIP_PITCH_Joint": 2, "RR_KNEE_Joint": 3, "RR_FOOT_Joint": 4,
}
QYRO_T1_DEFAULT = {
    "FL_HIP_ROLL_Joint": 0.12, "FL_HIP_PITCH_Joint": 1.48, "FL_KNEE_Joint": 0.25,
    "FR_HIP_ROLL_Joint": -0.12, "FR_HIP_PITCH_Joint": 1.48, "FR_KNEE_Joint": 0.25,
    "RL_HIP_ROLL_Joint": 0.0, "RL_HIP_PITCH_Joint": 1.70,
    "RL_KNEE_Joint": -0.30, "RL_FOOT_Joint": 0.0,
    "RR_HIP_ROLL_Joint": 0.0, "RR_HIP_PITCH_Joint": 1.70,
    "RR_KNEE_Joint": -0.30, "RR_FOOT_Joint": 0.0,
}
QYRO_T1_WHEEL_JOINTS = {
    "RL_FOOT_Joint",
    "RR_FOOT_Joint",
}
QYRO_T1_WHEEL_TORQUE_SCALE = 10.5


def _axis_sign(axis, slot):
    desired = np.asarray(AXIS_VECTOR[SLOT_AXIS[slot]])
    return 1.0 if float(np.dot(axis, desired)) >= 0.0 else -1.0


def _extract(robot, model_path, mapping, license_name, source, known_defaults=None, root_height=None):
    m = mujoco.MjModel.from_xml_path(str(model_path))
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
        default_qpos = m.key_qpos[0].copy()
    else:
        default_qpos = m.qpos0.copy()
    if known_defaults:
        for name, value in known_defaults.items():
            default_qpos[m.jnt_qposadr[m.joint(name).id]] = value
    d.qpos[:] = default_qpos
    mujoco.mj_forward(m, d)

    defaults = np.zeros(NUM_SLOTS, np.float32)
    lo = np.full(NUM_SLOTS, -np.pi, np.float32)
    hi = np.full(NUM_SLOTS, np.pi, np.float32)
    scale = np.full(NUM_SLOTS, 0.25, np.float32)
    action_mask = np.zeros(NUM_SLOTS, np.int8)
    actuators = []
    for actuator_id in range(m.nu):
        joint_id = int(m.actuator_trnid[actuator_id, 0])
        if joint_id < 0:
            continue
        joint_name = m.joint(joint_id).name
        if joint_name not in mapping:
            continue
        slot = int(mapping[joint_name])
        if action_mask[slot]:
            raise ValueError(f"{robot}: duplicate canonical slot {slot}")
        qpos_adr = int(m.jnt_qposadr[joint_id])
        default = float(default_qpos[qpos_adr])
        sign = _axis_sign(d.xaxis[joint_id], slot)
        is_wheel = (
            robot == "qyro_t1_pro"
            and joint_name in QYRO_T1_WHEEL_JOINTS
        )
        if bool(m.jnt_limited[joint_id]):
            a, b = map(float, m.jnt_range[joint_id])
        else:
            a, b = -np.pi, np.pi
        ca, cb = default + sign * (a - default), default + sign * (b - default)
        defaults[slot] = default
        lo[slot], hi[slot] = min(ca, cb), max(ca, cb)
        action_mask[slot] = 1
        actuators.append({
            "actuator_index": actuator_id,
            "actuator_name": m.actuator(actuator_id).name,
            "joint_id": joint_id,
            "joint_name": joint_name,
            "qpos_address": qpos_adr,
            "canonical_slot": slot,
            "sign": sign,
            "default": default,
            "source_limit": [a, b],
            "canonical_limit": [min(ca, cb), max(ca, cb)],
            "ctrl_limited": bool(m.actuator_ctrllimited[actuator_id]),
            "ctrl_range": m.actuator_ctrlrange[actuator_id].tolist(),
            "force_limited": bool(m.actuator_forcelimited[actuator_id]),
            "force_range": m.actuator_forcerange[actuator_id].tolist(),
            "joint_force_limited": bool(m.jnt_actfrclimited[joint_id]),
            "joint_force_range": m.jnt_actfrcrange[joint_id].tolist(),
            "control_mode": "effort" if is_wheel else "position",
            "torque_scale": (
                QYRO_T1_WHEEL_TORQUE_SCALE if is_wheel else 0.0
            ),
        })
    height = float(root_height if root_height is not None else default_qpos[2])
    mass = float(m.body_subtreemass[1])
    reference_mask = np.zeros(NUM_SLOTS, np.int8)
    for actuator in actuators:
        if actuator["control_mode"] == "position":
            reference_mask[int(actuator["canonical_slot"])] = 1
    return {
        "id": ROBOT_NAMES.index(robot),
        "name": robot,
        "source": source,
        "license": license_name,
        "model_path": str(model_path),
        "root_height": height,
        "mass": mass,
        "canonical_joint_names": list(__import__("metarobot.canonical", fromlist=["CANONICAL_JOINT_NAMES"]).CANONICAL_JOINT_NAMES),
        "default_q": defaults.tolist(),
        "q_lo": lo.tolist(),
        "q_hi": hi.tolist(),
        "action_scale": scale.tolist(),
        "joint_mask": action_mask.astype(int).tolist(),
        "action_mask": action_mask.astype(int).tolist(),
        "reference_mask": reference_mask.astype(int).tolist(),
        "wheel_torque_scale": (
            QYRO_T1_WHEEL_TORQUE_SCALE
            if robot == "qyro_t1_pro" else 0.0
        ),
        "actuators": actuators,
        "root_frame": "control_z_up" if robot != "qyro_t1_pro" else "qyro_upright_control_z_up",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--menagerie", default=str(DEFAULT_MENAGERIE))
    p.add_argument("--q1-xml", default="/home/ding/main/Program/Q1-MimicNow-Community/data/q1_description/xml/q1_v3_mc_without_scene.xml")
    p.add_argument("--t1-xml", default="/home/ding/main/Program/t1-mimicnow-community/data/t1_description/xml/T1-V2.xml")
    p.add_argument("--output", default=str(ROOT / "data/profiles.json"))
    args = p.parse_args()
    menagerie = Path(args.menagerie)
    licenses = {
        "unitree_h1": "BSD-3-Clause", "robotis_op3": "Apache-2.0", "unitree_g1": "BSD-3-Clause",
        "pal_talos": "Apache-2.0", "booster_t1": "Apache-2.0", "toddlerbot_2xc": "MIT",
        "pndbotics_adam_lite": "MIT", "apptronik_apollo": "Apache-2.0",
        "berkeley_humanoid": "BSD-3-Clause", "fourier_n1": "Apache-2.0",
        "toddlerbot_2xm": "MIT",
    }
    profiles = []
    for robot, file_name in MODEL_FILES.items():
        path = menagerie / robot / file_name
        profiles.append(_extract(robot, path, MAPPINGS[robot], licenses[robot], f"google-deepmind/mujoco_menagerie/{robot}"))

    q1_defaults = dict(zip(Q1_JOINT_NAMES, Q1_DEFAULT))
    profiles.append(_extract("qyro_q1", args.q1_xml, QYRO_Q1_MAP, "official QyroTech asset (see notice)", "QyroTech Q1", q1_defaults, Q1_HOME_HEIGHT))
    profiles.append(_extract("qyro_t1_pro", args.t1_xml, QYRO_T1_MAP, "official QyroTech asset (see notice)", "QyroTech T1", QYRO_T1_DEFAULT, 0.7127))
    assert [p["name"] for p in profiles] == list(ROBOT_NAMES)
    payload = {"format": "metarobot_profiles_v1", "num_slots": NUM_SLOTS, "num_robots": len(profiles), "robots": profiles}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    for profile in profiles:
        print(profile["name"], "actuators", sum(profile["action_mask"]), "height", round(profile["root_height"], 3), "mass", round(profile["mass"], 2))


if __name__ == "__main__":
    main()
