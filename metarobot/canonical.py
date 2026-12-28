"""Canonical humanoid slot schema shared by all 13 robot profiles.

Every robot is padded to 32 semantic joint slots.  Missing slots are represented
by a validity mask instead of duplicated robot-specific tensors.
"""
from __future__ import annotations

CANONICAL_JOINT_NAMES = (
    # Left leg (0-5)
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch",
    "left_knee", "left_ankle_pitch", "left_ankle_roll",
    # Right leg (6-11)
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch",
    "right_knee", "right_ankle_pitch", "right_ankle_roll",
    # Waist (12-14)
    "waist_yaw", "waist_roll", "waist_pitch",
    # Left arm (15-21)
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw",
    "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    # Right arm (22-28)
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw",
    "right_elbow", "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
    # Head (29-31)
    "head_yaw", "head_roll", "head_pitch",
)
NUM_SLOTS = len(CANONICAL_JOINT_NAMES)
assert NUM_SLOTS == 32

SLOT_INDEX = {name: i for i, name in enumerate(CANONICAL_JOINT_NAMES)}

# Desired positive rotation axis in a conventional standing robot frame
# (+x forward, +y left, +z up).
SLOT_AXIS = tuple(
    "z" if i in {0, 6, 12, 17, 21, 24, 28, 29}
    else "x" if i in {1, 7, 13, 16, 19, 23, 26, 30}
    else "y"
    for i in range(NUM_SLOTS)
)
AXIS_VECTOR = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}

ROBOT_NAMES = (
    "unitree_h1",
    "robotis_op3",
    "unitree_g1",
    "pal_talos",
    "booster_t1",
    "toddlerbot_2xc",
    "pndbotics_adam_lite",
    "apptronik_apollo",
    "berkeley_humanoid",
    "fourier_n1",
    "toddlerbot_2xm",
    "qyro_q1",
    "qyro_t1_pro",
)
ROBOT_TO_ID = {name: i for i, name in enumerate(ROBOT_NAMES)}
NUM_ROBOTS = len(ROBOT_NAMES)

# Existing Q1 BONES-SEED store order and standing defaults.
Q1_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
)
Q1_DEFAULT = (
    -0.09, -0.02, -0.02, 0.22, -0.13, 0.0,
    -0.09, 0.02, 0.02, 0.22, -0.13, 0.0,
    0.0, 0.0,
    0.0, 0.18, 0.0, 1.4,
    0.0, -0.18, 0.0, 1.4,
)
Q1_SLOT_MAP = (
    2, 1, 0, 3, 4, 5,
    8, 7, 6, 9, 10, 11,
    13, 12,
    15, 16, 17, 18,
    22, 23, 24, 25,
)
Q1_HOME_HEIGHT = 0.42

