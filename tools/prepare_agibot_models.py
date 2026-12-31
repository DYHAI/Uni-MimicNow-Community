#!/usr/bin/env python3
"""Prepare AgiBot A3/A3 Ultra/X2 Ultra/X2 EDU/X1 for MimicNow training."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from metarobot.canonical import (  # noqa: E402
    AXIS_VECTOR,
    CANONICAL_JOINT_NAMES,
    NUM_SLOTS,
    SLOT_AXIS,
)
from simplify_passive_models import (  # noqa: E402
    axis_angle_quat,
    bake_negative_mesh_scales,
    quat_from_text,
    quat_mul,
    quat_text,
)


DEFAULT_CACHE = ROOT.parent / "agibot_assets"
REPOS = {
    "a3": {
        "url": "https://github.com/AgibotTech/A3-A3U-robot-model.git",
        "commit": "4a7d69bd5d09a1d4f92e3954dcd60bfbb98d2a77",
    },
    "x2": {
        "url": "https://github.com/AgibotTech/agibot_x2_urdf.git",
        "commit": "575cc6b988f976c23550e0db85aa1e5475d3652d",
    },
    "x1": {
        "url": "https://github.com/AgibotTech/agibot_x1_infer.git",
        "commit": "9e0b818804d644fb9c9663e932dd33b03b24dfa4",
    },
}

COMMON_HUMANOID_MAP = {
    "left_hip_yaw_joint": 0,
    "left_hip_roll_joint": 1,
    "left_hip_pitch_joint": 2,
    "left_knee_joint": 3,
    "left_ankle_pitch_joint": 4,
    "left_ankle_roll_joint": 5,
    "right_hip_yaw_joint": 6,
    "right_hip_roll_joint": 7,
    "right_hip_pitch_joint": 8,
    "right_knee_joint": 9,
    "right_ankle_pitch_joint": 10,
    "right_ankle_roll_joint": 11,
    "waist_yaw_joint": 12,
    "waist_roll_joint": 13,
    "waist_pitch_joint": 14,
    "left_shoulder_pitch_joint": 15,
    "left_shoulder_roll_joint": 16,
    "left_shoulder_yaw_joint": 17,
    "left_elbow_joint": 18,
    "left_wrist_roll_joint": 19,
    "left_wrist_pitch_joint": 20,
    "left_wrist_yaw_joint": 21,
    "right_shoulder_pitch_joint": 22,
    "right_shoulder_roll_joint": 23,
    "right_shoulder_yaw_joint": 24,
    "right_elbow_joint": 25,
    "right_wrist_roll_joint": 26,
    "right_wrist_pitch_joint": 27,
    "right_wrist_yaw_joint": 28,
}

MAPPINGS = {
    "agibot_a3": {
        **COMMON_HUMANOID_MAP,
        "head_yaw_joint": 29,
        "head_pitch_joint": 31,
    },
    "agibot_a3_ultra": {
        **COMMON_HUMANOID_MAP,
        "head_yaw_joint": 29,
        "ultra_head_pitch_joint": 31,
    },
    "agibot_x2_ultra": {
        **COMMON_HUMANOID_MAP,
        "head_yaw_joint": 29,
        "head_pitch_joint": 31,
    },
    "agibot_x2_edu": dict(COMMON_HUMANOID_MAP),
    "agibot_x1": {
        "left_hip_yaw_joint": 0,
        "left_hip_roll_joint": 1,
        "left_hip_pitch_joint": 2,
        "left_knee_pitch_joint": 3,
        "left_ankle_pitch_joint": 4,
        "left_ankle_roll_joint": 5,
        "right_hip_yaw_joint": 6,
        "right_hip_roll_joint": 7,
        "right_hip_pitch_joint": 8,
        "right_knee_pitch_joint": 9,
        "right_ankle_pitch_joint": 10,
        "right_ankle_roll_joint": 11,
        "lumbar_yaw_joint": 12,
        "lumbar_roll_joint": 13,
        "lumbar_pitch_joint": 14,
        "left_shoulder_pitch_joint": 15,
        "left_shoulder_roll_joint": 16,
        "left_shoulder_yaw_joint": 17,
        "left_elbow_pitch_joint": 18,
        "left_elbow_yaw_joint": 19,
        "left_wrist_pitch_joint": 20,
        "left_wrist_roll_joint": 21,
        "right_shoulder_pitch_joint": 22,
        "right_shoulder_roll_joint": 23,
        "right_shoulder_yaw_joint": 24,
        "right_elbow_pitch_joint": 25,
        "right_elbow_yaw_joint": 26,
        "right_wrist_pitch_joint": 27,
        "right_wrist_roll_joint": 28,
    },
}

USD_JOINT_ORDERS = {
    "agibot_a3": (
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "head_yaw_joint", "head_pitch_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
        "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
        "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    ),
    "agibot_a3_ultra": (
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "head_yaw_joint", "ultra_head_pitch_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
        "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
        "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    ),
    "agibot_x2_ultra": (
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint",
        "head_yaw_joint", "head_pitch_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_yaw_joint",
        "left_wrist_pitch_joint", "left_wrist_roll_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_yaw_joint",
        "right_wrist_pitch_joint", "right_wrist_roll_joint",
    ),
    "agibot_x2_edu": (
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_yaw_joint",
        "left_wrist_pitch_joint", "left_wrist_roll_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_yaw_joint",
        "right_wrist_pitch_joint", "right_wrist_roll_joint",
    ),
    "agibot_x1": (
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_pitch_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "lumbar_yaw_joint", "lumbar_roll_joint", "lumbar_pitch_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint", "left_elbow_pitch_joint",
        "left_elbow_yaw_joint", "left_wrist_pitch_joint",
        "left_wrist_roll_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint", "right_elbow_pitch_joint",
        "right_elbow_yaw_joint", "right_wrist_pitch_joint",
        "right_wrist_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_pitch_joint", "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
    ),
}

USD_ROOT_BODIES = {
    "agibot_x1": "tn__x1body_c9",
}

ROBOT_SPECS = {
    "agibot_a3": {
        "repo": "a3",
        "relative_model": "a3_p1d0/mjcf/a3_p1d0.xml",
        "mesh_relative": "a3_p1d0/meshes",
        "source_url": (
            "https://github.com/AgibotTech/A3-A3U-robot-model/"
            "tree/main/a3_p1d0"
        ),
        "version": "A3 P1.0",
        "display_name": "AgiBot A3",
        "root_height": 1.06995,
        "strip_a3_include": True,
    },
    "agibot_a3_ultra": {
        "repo": "a3",
        "relative_model": "a3_ultra_p1d0/mjcf/a3_ultra_t3d0.xml",
        "mesh_relative": "a3_ultra_p1d0/meshes",
        "source_url": (
            "https://github.com/AgibotTech/A3-A3U-robot-model/"
            "tree/main/a3_ultra_p1d0"
        ),
        "version": "A3 Ultra P1.0",
        "display_name": "AgiBot A3 Ultra",
        "root_height": 1.0772,
        "strip_a3_include": True,
        "remove_hand_joints": True,
    },
    "agibot_x2_ultra": {
        "repo": "x2",
        "relative_model": "X2_URDF-v1.4.0/X2-Ultra.xml",
        "mesh_relative": "X2_URDF-v1.4.0/meshes",
        "source_url": (
            "https://github.com/AgibotTech/agibot_x2_urdf/"
            "blob/main/X2_URDF-v1.4.0/X2-Ultra.xml"
        ),
        "version": "X2 Ultra v1.4 (new version)",
        "display_name": "AgiBot X2 Ultra",
        "root_height": 0.67495,
    },
    "agibot_x2_edu": {
        "repo": "x2",
        "relative_model": "X2_URDF-v1.4.0/X2-EDU.xml",
        "mesh_relative": "X2_URDF-v1.4.0/meshes",
        "source_url": (
            "https://github.com/AgibotTech/agibot_x2_urdf/"
            "blob/main/X2_URDF-v1.4.0/X2-EDU.xml"
        ),
        "version": "X2 EDU v1.4",
        "display_name": "AgiBot X2 EDU",
        "root_height": 0.67495,
    },
    "agibot_x1": {
        "repo": "x1",
        "relative_model": (
            "src/module/sim_module/model/mjcf/robot/xyber_x1/"
            "xyber_x1_serial.xml"
        ),
        "mesh_relative": "src/module/sim_module/model/meshes",
        "source_url": (
            "https://github.com/AgibotTech/agibot_x1_infer/"
            "blob/main/src/module/sim_module/model/mjcf/robot/"
            "xyber_x1/xyber_x1_serial.xml"
        ),
        "version": "X1",
        "display_name": "AgiBot X1",
        "root_height": 0.6275,
    },
}


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def prepare_checkout(cache: Path, key: str) -> Path:
    info = REPOS[key]
    target = cache / Path(info["url"]).stem
    if not (target / ".git").exists():
        cache.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", info["url"], str(target)])
    head = subprocess.check_output(
        ["git", "-C", str(target), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if head != info["commit"]:
        run(["git", "-C", str(target), "fetch", "origin", info["commit"]])
        run(["git", "-C", str(target), "checkout", info["commit"]])
    return target


def _joint_default(model, joint_id: int, qpos0: np.ndarray) -> float:
    return float(qpos0[int(model.jnt_qposadr[joint_id])])


def _set_relative_meshdir(
    root: ET.Element,
    clean_model: Path,
    source_mesh_dir: Path,
) -> None:
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    relative = os.path.relpath(
        source_mesh_dir.resolve(),
        clean_model.parent.resolve(),
    )
    compiler.set("meshdir", relative + "/")


def _remove_sensors(root: ET.Element) -> None:
    for tag in ("sensor",):
        for element in list(root.findall(tag)):
            root.remove(element)


def _strip_hand_joints(
    root: ET.Element,
    model,
    output_xml: Path,
) -> list[str]:
    qpos0 = (
        model.key_qpos[0].copy()
        if model.nkey else model.qpos0.copy()
    )
    ctrl0 = (
        model.key_ctrl[0].copy()
        if model.nkey and model.key_ctrl.size
        else np.zeros(model.nu, dtype=np.float64)
    )
    hand_joints = {
        model.joint(i).name
        for i in range(model.njnt)
        if (
            model.joint(i).name
            and model.joint(i).name.startswith(("L_", "R_"))
            and any(
                part in model.joint(i).name
                for part in (
                    "thumb_", "index_", "middle_", "ring_", "pinky_",
                )
            )
        )
    }
    if not hand_joints:
        raise RuntimeError("A3 Ultra: no hand joints found")
    passive_actuators = {
        i for i in range(model.nu)
        if model.joint(int(model.actuator_trnid[i, 0])).name
        in hand_joints
    }
    baked = {}

    def visit(body: ET.Element, inherited_hand: bool = False) -> None:
        hand_body = inherited_hand or any(
            child.tag == "joint"
            and child.attrib.get("name") in hand_joints
            for child in list(body)
        )
        if hand_body:
            for geom in list(body):
                if geom.tag != "geom":
                    continue
                geom.set("contype", "0")
                geom.set("conaffinity", "0")
        for joint in list(body):
            if joint.tag != "joint":
                continue
            name = joint.attrib.get("name")
            if name not in hand_joints:
                continue
            angle = _joint_default(
                model,
                int(model.joint(name).id),
                qpos0,
            )
            if abs(angle) > 1e-10:
                jid = int(model.joint(name).id)
                current = quat_from_text(body.attrib.get("quat"))
                rotation = axis_angle_quat(
                    model.jnt_axis[jid],
                    angle,
                )
                body.set(
                    "quat",
                    quat_text(quat_mul(current, rotation)),
                )
                baked[name] = angle
            body.remove(joint)
        for child in list(body):
            if child.tag == "body":
                visit(child, hand_body)

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("A3 Ultra: missing worldbody")
    for body in list(worldbody):
        if body.tag == "body":
            visit(body)
    for tag in ("equality", "tendon"):
        for element in list(root.findall(tag)):
            root.remove(element)
    actuator = root.find("actuator")
    if actuator is not None:
        for i, child in enumerate(list(actuator)):
            if i in passive_actuators:
                actuator.remove(child)
    keyframe = root.find("keyframe")
    if keyframe is not None:
        for element in list(keyframe):
            keyframe.remove(element)
        kept_qpos = []
        for jid in range(model.njnt):
            name = model.joint(jid).name
            if int(model.jnt_type[jid]) == int(
                mujoco.mjtJoint.mjJNT_FREE,
            ):
                adr = int(model.jnt_qposadr[jid])
                kept_qpos.extend(
                    float(x) for x in qpos0[adr:adr + 7]
                )
            elif name not in hand_joints:
                kept_qpos.append(
                    _joint_default(model, jid, qpos0),
                )
        kept_ctrl = [
            float(ctrl0[i])
            for i in range(model.nu)
            if i not in passive_actuators
        ]
        attrs = {
            "name": "default",
            "qpos": " ".join(f"{x:.12g}" for x in kept_qpos),
        }
        if kept_ctrl:
            attrs["ctrl"] = " ".join(
                f"{x:.12g}" for x in kept_ctrl
            )
        ET.SubElement(keyframe, "key", attrs)
    return sorted(hand_joints)


def make_clean_xml(
    robot: str,
    source_repo: Path,
    source_xml: Path,
    source_mesh_dir: Path,
    output_xml: Path,
    spec: dict,
) -> list[str]:
    output_xml.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(source_xml)
    root = tree.getroot()
    if spec.get("strip_a3_include"):
        for include in list(root.findall("include")):
            root.remove(include)
    _remove_sensors(root)
    _set_relative_meshdir(root, output_xml, source_mesh_dir)
    ET.indent(tree, space="  ")
    tree.write(output_xml, encoding="utf-8", xml_declaration=True)
    removed_hands = []
    if spec.get("remove_hand_joints"):
        model = mujoco.MjModel.from_xml_path(str(output_xml))
        removed_hands = _strip_hand_joints(
            root,
            model,
            output_xml,
        )
    ET.indent(tree, space="  ")
    tree.write(output_xml, encoding="utf-8", xml_declaration=True)
    # Ensure the committed/clean XML is self-contained once its mesh cache
    # directory exists, and fail early with a useful parser error otherwise.
    mujoco.MjModel.from_xml_path(str(output_xml))
    return removed_hands


def convert_usd(xml_path: Path, output_dir: Path, robot: str) -> tuple[Path, int]:
    if output_dir.exists():
        resolved = output_dir.resolve()
        allowed = (ROOT / "assets/usd").resolve()
        if resolved.parent != allowed:
            raise RuntimeError(
                f"Refusing to replace unexpected path {resolved}",
            )
        shutil.rmtree(resolved)
    with tempfile.TemporaryDirectory(prefix=f"usd-{robot}-") as tmp:
        target = Path(tmp) / robot
        converter = Path(sys.executable).parent / "mujoco_usd_converter"
        if not converter.exists():
            raise FileNotFoundError(converter)
        run([
            str(converter),
            str(xml_path),
            str(target),
            "--comment",
            f"Official robot source converted for MimicNow: {robot}",
        ])
        root = ET.parse(xml_path).getroot()
        model_name = root.attrib.get("model", robot)
        primary = target / f"{model_name}.usda"
        if not primary.exists():
            candidates = sorted(target.glob("*.usda"))
            if not candidates:
                raise FileNotFoundError(
                    f"{robot}: converter produced no root USDA",
                )
            primary = candidates[0]
        shutil.copytree(target, output_dir)
        copied = output_dir / primary.name
        final = output_dir / f"{robot}.usda"
        copied.replace(final)
        baked = bake_negative_mesh_scales(final)
        return final, baked


def _axis_sign(axis: np.ndarray, slot: int) -> float:
    desired = np.asarray(AXIS_VECTOR[SLOT_AXIS[slot]])
    return 1.0 if float(np.dot(axis, desired)) >= 0.0 else -1.0


def build_profile(robot: str, spec: dict, clean_xml: Path) -> dict:
    model = mujoco.MjModel.from_xml_path(str(clean_xml))
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
        default_qpos = model.key_qpos[0].copy()
    else:
        default_qpos = model.qpos0.copy()
    data.qpos[:] = default_qpos
    mujoco.mj_forward(model, data)
    mapping = MAPPINGS[robot]

    defaults = np.zeros(NUM_SLOTS, np.float32)
    lo = np.full(NUM_SLOTS, -np.pi, np.float32)
    hi = np.full(NUM_SLOTS, np.pi, np.float32)
    scale = np.full(NUM_SLOTS, 0.25, np.float32)
    mask = np.zeros(NUM_SLOTS, np.int8)
    actuators = []
    for actuator_id in range(model.nu):
        joint_id = int(model.actuator_trnid[actuator_id, 0])
        if joint_id < 0:
            continue
        joint_name = model.joint(joint_id).name
        if joint_name not in mapping:
            continue
        slot = int(mapping[joint_name])
        if mask[slot]:
            raise RuntimeError(
                f"{robot}: duplicate canonical slot {slot}",
            )
        qadr = int(model.jnt_qposadr[joint_id])
        default = float(default_qpos[qadr])
        sign = _axis_sign(data.xaxis[joint_id], slot)
        if bool(model.jnt_limited[joint_id]):
            a, b = map(float, model.jnt_range[joint_id])
        else:
            a, b = -math.pi, math.pi
        ca = default + sign * (a - default)
        cb = default + sign * (b - default)
        defaults[slot] = default
        lo[slot], hi[slot] = min(ca, cb), max(ca, cb)
        mask[slot] = 1
        ctrl_limited = bool(
            model.actuator_ctrllimited[actuator_id],
        )
        force_limited = bool(
            model.actuator_forcelimited[actuator_id],
        )
        joint_force_limited = bool(
            model.jnt_actfrclimited[joint_id],
        )
        force_range = model.actuator_forcerange[actuator_id].tolist()
        joint_force_range = model.jnt_actfrcrange[joint_id].tolist()
        ctrl_range = model.actuator_ctrlrange[actuator_id].tolist()
        actuators.append({
            "actuator_index": actuator_id,
            "actuator_name": model.actuator(actuator_id).name,
            "joint_id": joint_id,
            "joint_name": joint_name,
            "qpos_address": qadr,
            "canonical_slot": slot,
            "sign": sign,
            "default": default,
            "source_limit": [a, b],
            "canonical_limit": [min(ca, cb), max(ca, cb)],
            "ctrl_limited": ctrl_limited,
            "ctrl_range": ctrl_range,
            "force_limited": force_limited,
            "force_range": force_range,
            "joint_force_limited": joint_force_limited,
            "joint_force_range": joint_force_range,
            "control_mode": "position",
            "torque_scale": 0.0,
        })
    if not actuators:
        raise RuntimeError(f"{robot}: no mapped actuators")
    usd_joint_order = list(USD_JOINT_ORDERS[robot])
    actuator_by_joint = {
        item["joint_name"]: item
        for item in actuators
    }
    if set(actuator_by_joint) != set(usd_joint_order):
        raise RuntimeError(
            f"{robot}: actuator set differs from USD joint order: "
            f"{sorted(set(usd_joint_order) - set(actuator_by_joint))}",
        )
    actuators = [
        actuator_by_joint[name]
        for name in usd_joint_order
    ]
    free = [
        j for j in range(model.njnt)
        if int(model.jnt_type[j]) == int(
            mujoco.mjtJoint.mjJNT_FREE,
        )
    ]
    if not free:
        raise RuntimeError(f"{robot}: missing floating root")
    root_body = model.body(
        int(model.jnt_bodyid[free[0]]),
    ).name
    root_body = USD_ROOT_BODIES.get(robot, root_body)
    repo = REPOS[spec["repo"]]
    return {
        "id": 13 + list(ROBOT_SPECS).index(robot),
        "name": robot,
        "display_name": spec["display_name"],
        "source": spec["source_url"],
        "license": "Mulan PSL v2",
        "version": spec["version"],
        "source_commit": repo["commit"],
        "model_path": str(clean_xml.resolve()),
        "usd_joint_order": usd_joint_order,
        "root_body": root_body,
        "root_height": float(spec["root_height"]),
        "mass": float(model.body_subtreemass[1]),
        "canonical_joint_names": list(CANONICAL_JOINT_NAMES),
        "default_q": defaults.tolist(),
        "q_lo": lo.tolist(),
        "q_hi": hi.tolist(),
        "action_scale": scale.tolist(),
        "joint_mask": mask.astype(int).tolist(),
        "action_mask": mask.astype(int).tolist(),
        "reference_mask": mask.astype(int).tolist(),
        "wheel_torque_scale": 0.0,
        "actuators": actuators,
        "root_frame": "control_z_up",
    }


def render_preview(
    xml_path: Path,
    output_png: Path,
    root_z: float | None = None,
) -> None:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 640
    model.vis.headlight.active = 1
    model.vis.headlight.ambient[:] = (0.18, 0.18, 0.18)
    model.vis.headlight.diffuse[:] = (0.48, 0.48, 0.48)
    model.vis.headlight.specular[:] = (0.10, 0.10, 0.10)
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    else:
        data.qpos[:] = model.qpos0
    if root_z is not None:
        free = [
            joint_id
            for joint_id in range(model.njnt)
            if int(model.jnt_type[joint_id]) == int(
                mujoco.mjtJoint.mjJNT_FREE,
            )
        ]
        if not free:
            raise RuntimeError(f"{xml_path}: missing floating root")
        data.qpos[int(model.jnt_qposadr[free[0]]) + 2] = float(root_z)
    mujoco.mj_forward(model, data)

    points, radii = [], []
    for gid in range(model.ngeom):
        if (
            model.geom_rgba[gid, 3] <= 0.02
            and (model.geom_contype[gid] or model.geom_conaffinity[gid]) == 0
        ):
            continue
        points.append(data.geom_xpos[gid])
        radii.append(max(float(model.geom_rbound[gid]), 0.01))
    points = np.asarray(points)
    radii = np.asarray(radii)
    low = (points - radii[:, None]).min(0)
    high = (points + radii[:, None]).max(0)
    center = 0.5 * (low + high)
    extent = float((high - low).max())
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = center
    camera.distance = max(extent * 1.22, 1.0)
    camera.azimuth = 158.0
    camera.elevation = -7.0
    renderer = mujoco.Renderer(model, height=500, width=500)
    renderer.update_scene(data, camera=camera)
    renderer.enable_segmentation_rendering()
    segmentation = renderer.render()
    renderer.disable_segmentation_rendering()
    renderer.update_scene(data, camera=camera)
    image = renderer.render()
    renderer.close()
    foreground = segmentation[..., 0] >= 0
    canvas = np.empty_like(image)
    canvas[:] = (224, 228, 231)
    canvas[foreground] = image[foreground]
    output_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(output_png, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_CACHE,
    )
    parser.add_argument(
        "--robots",
        nargs="+",
        choices=tuple(ROBOT_SPECS),
        default=list(ROBOT_SPECS),
    )
    args = parser.parse_args()
    cache = args.cache.resolve()
    checkouts = {}
    for robot in args.robots:
        spec = ROBOT_SPECS[robot]
        key = spec["repo"]
        if key not in checkouts:
            checkouts[key] = prepare_checkout(cache, key)
        repo_dir = checkouts[key]
        source_xml = repo_dir / spec["relative_model"]
        mesh_dir = repo_dir / spec["mesh_relative"]
        clean_xml = ROOT / "data/agibot" / robot / "model.xml"
        removed = make_clean_xml(
            robot,
            repo_dir,
            source_xml,
            mesh_dir,
            clean_xml,
            spec,
        )
        usd_path, baked = convert_usd(
            clean_xml,
            ROOT / "assets/usd" / robot,
            robot,
        )
        render_preview(
            clean_xml,
            ROOT / "docs/robots" / f"{robot}.png",
        )
        metadata = {
            **spec,
            "robot": robot,
            "source_repo": REPOS[key]["url"],
            "source_commit": REPOS[key]["commit"],
            "source_xml": spec["relative_model"],
            "clean_xml": str(clean_xml.relative_to(ROOT)),
            "usd": str(usd_path.relative_to(ROOT)),
            "license": "Mulan PSL v2",
            "removed_hand_joints": removed,
            "baked_mirrored_meshes": baked,
        }
        (clean_xml.parent / "source.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        )
        print(robot, "->", usd_path.relative_to(ROOT), flush=True)

    base_profiles = json.loads(
        (ROOT / "data/profiles.json").read_text(),
    )
    by_name = {
        row["name"]: row
        for row in base_profiles["robots"]
    }
    for robot in ROBOT_SPECS:
        clean_xml = ROOT / "data/agibot" / robot / "model.xml"
        if clean_xml.exists():
            by_name[robot] = build_profile(
                robot,
                ROBOT_SPECS[robot],
                clean_xml,
            )
    ordered = [
        by_name[name]
        for name in list(
            [row["name"] for row in base_profiles["robots"]],
        ) + list(ROBOT_SPECS)
        if name in by_name
    ]
    payload = {
        "format": "mimicnow_profiles_v2",
        "num_slots": NUM_SLOTS,
        "num_robots": len(ordered),
        "robots": ordered,
    }
    output = ROOT / "data/mimicnow_profiles.json"
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )
    print(output, f"{len(ordered)} profiles", flush=True)


if __name__ == "__main__":
    main()
