#!/usr/bin/env python3
"""Prepare EngineAI T800, T800 Pro and PM01 for MimicNow training."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from metarobot.canonical import (  # noqa: E402
    AXIS_VECTOR,
    CANONICAL_JOINT_NAMES,
    NUM_SLOTS,
    SLOT_AXIS,
)
from prepare_agibot_models import (  # noqa: E402
    convert_usd,
    render_preview,
)
from simplify_passive_models import (  # noqa: E402
    axis_angle_quat,
    quat_from_text,
    quat_mul,
    quat_text,
)


DEFAULT_CACHE = (
    ROOT.parent
    / "engineai_assets"
    / "engineai_robotics_native_sdk"
)
SOURCE_REPO = "https://github.com/engineai-robotics/engineai_robotics_native_sdk.git"
SOURCE_WEB = (
    "https://github.com/engineai-robotics/"
    "engineai_robotics_native_sdk"
)
SOURCE_COMMIT = "3f7565e18a4c3a93e48702c77e7664ff0b43883f"
LICENSE_NAME = "BSD-3-Clause"

ROBOT_SPECS = {
    "engineai_t800": {
        "source_model": (
            "assets/resource/robot/t800/xml/serial_t800.xml"
        ),
        "source_robot_dir": "assets/resource/robot/t800",
        "version": "T800 native SDK 25-DoF",
        "display_name": "EngineAI T800",
        "root_height": 1.03,
        "expected_actuators": 25,
        "strip_hands": False,
    },
    "engineai_t800_pro": {
        "source_model": (
            "assets/resource/robot/t800pro/xml/serial_t800pro.xml"
        ),
        "source_robot_dir": "assets/resource/robot/t800pro",
        "version": "T800 Pro 29-DoF body (hands fixed at default)",
        "display_name": "EngineAI T800 Pro",
        "root_height": 1.03,
        "expected_actuators": 29,
        "strip_hands": True,
    },
    "engineai_pm01": {
        "source_model": (
            "assets/resource/robot/pm01_edu/xml/serial_pm01_edu.xml"
        ),
        "source_robot_dir": "assets/resource/robot/pm01_edu",
        "version": "PM01 EDU 24-DoF",
        "display_name": "EngineAI PM01",
        "root_height": 0.82,
        "expected_actuators": 24,
        "strip_hands": False,
    },
}

COMMON_LEGS_AND_WAIST = {
    "J00_HIP_PITCH_L": 2,
    "J01_HIP_ROLL_L": 1,
    "J02_HIP_YAW_L": 0,
    "J03_KNEE_PITCH_L": 3,
    "J04_ANKLE_PITCH_L": 4,
    "J05_ANKLE_ROLL_L": 5,
    "J06_HIP_PITCH_R": 8,
    "J07_HIP_ROLL_R": 7,
    "J08_HIP_YAW_R": 6,
    "J09_KNEE_PITCH_R": 9,
    "J10_ANKLE_PITCH_R": 10,
    "J11_ANKLE_ROLL_R": 11,
}

MAPPINGS = {
    "engineai_t800": {
        **COMMON_LEGS_AND_WAIST,
        "J12_TORSO_YAW": 12,
        "J13_SHOULDER_PITCH_L": 15,
        "J14_SHOULDER_ROLL_L": 16,
        "J15_SHOULDER_YAW_L": 17,
        "J16_ELBOW_PITCH_L": 18,
        "J17_ELBOW_YAW_L": 19,
        "J18_SHOULDER_PITCH_R": 22,
        "J19_SHOULDER_ROLL_R": 23,
        "J20_SHOULDER_YAW_R": 24,
        "J21_ELBOW_PITCH_R": 25,
        "J22_ELBOW_YAW_R": 26,
        "J23_HEAD_PITCH": 31,
        "J24_HEAD_YAW": 29,
    },
    "engineai_t800_pro": {
        **COMMON_LEGS_AND_WAIST,
        "J12_TORSO_YAW": 12,
        "J13_SHOULDER_PITCH_L": 15,
        "J14_SHOULDER_ROLL_L": 16,
        "J15_SHOULDER_YAW_L": 17,
        "J16_ELBOW_PITCH_L": 18,
        "J17_ELBOW_YAW_L": 21,
        "J18_WRIST_PITCH_L": 20,
        "J19_WRIST_ROLL_L": 19,
        "J27_SHOULDER_PITCH_R": 22,
        "J28_SHOULDER_ROLL_R": 23,
        "J29_SHOULDER_YAW_R": 24,
        "J30_ELBOW_PITCH_R": 25,
        "J31_ELBOW_YAW_R": 28,
        "J32_WRIST_PITCH_R": 27,
        "J33_WRIST_ROLL_R": 26,
        "J41_HEAD_PITCH": 31,
        "J42_HEAD_YAW": 29,
    },
    "engineai_pm01": {
        **COMMON_LEGS_AND_WAIST,
        "J12_WAIST_YAW": 12,
        "J13_SHOULDER_PITCH_L": 15,
        "J14_SHOULDER_ROLL_L": 16,
        "J15_SHOULDER_YAW_L": 17,
        "J16_ELBOW_PITCH_L": 18,
        "J17_ELBOW_YAW_L": 19,
        "J18_SHOULDER_PITCH_R": 22,
        "J19_SHOULDER_ROLL_R": 23,
        "J20_SHOULDER_YAW_R": 24,
        "J21_ELBOW_PITCH_R": 25,
        "J22_ELBOW_YAW_R": 26,
        "J23_HEAD_YAW": 29,
    },
}

USD_JOINT_ORDER_OVERRIDES = {
    "engineai_t800": [
        "J00_HIP_PITCH_L",
        "J01_HIP_ROLL_L",
        "J02_HIP_YAW_L",
        "J03_KNEE_PITCH_L",
        "J04_ANKLE_PITCH_L",
        "J05_ANKLE_ROLL_L",
        "J06_HIP_PITCH_R",
        "J07_HIP_ROLL_R",
        "J08_HIP_YAW_R",
        "J09_KNEE_PITCH_R",
        "J10_ANKLE_PITCH_R",
        "J11_ANKLE_ROLL_R",
        "J12_TORSO_YAW",
        "J23_HEAD_PITCH",
        "J24_HEAD_YAW",
        "J13_SHOULDER_PITCH_L",
        "J14_SHOULDER_ROLL_L",
        "J15_SHOULDER_YAW_L",
        "J16_ELBOW_PITCH_L",
        "J17_ELBOW_YAW_L",
        "J18_SHOULDER_PITCH_R",
        "J19_SHOULDER_ROLL_R",
        "J20_SHOULDER_YAW_R",
        "J21_ELBOW_PITCH_R",
        "J22_ELBOW_YAW_R",
    ],
    "engineai_t800_pro": [
        "J00_HIP_PITCH_L",
        "J01_HIP_ROLL_L",
        "J02_HIP_YAW_L",
        "J03_KNEE_PITCH_L",
        "J04_ANKLE_PITCH_L",
        "J05_ANKLE_ROLL_L",
        "J06_HIP_PITCH_R",
        "J07_HIP_ROLL_R",
        "J08_HIP_YAW_R",
        "J09_KNEE_PITCH_R",
        "J10_ANKLE_PITCH_R",
        "J11_ANKLE_ROLL_R",
        "J12_TORSO_YAW",
        "J41_HEAD_PITCH",
        "J42_HEAD_YAW",
        "J13_SHOULDER_PITCH_L",
        "J14_SHOULDER_ROLL_L",
        "J15_SHOULDER_YAW_L",
        "J16_ELBOW_PITCH_L",
        "J17_ELBOW_YAW_L",
        "J18_WRIST_PITCH_L",
        "J19_WRIST_ROLL_L",
        "J27_SHOULDER_PITCH_R",
        "J28_SHOULDER_ROLL_R",
        "J29_SHOULDER_YAW_R",
        "J30_ELBOW_PITCH_R",
        "J31_ELBOW_YAW_R",
        "J32_WRIST_PITCH_R",
        "J33_WRIST_ROLL_R",
    ],
    "engineai_pm01": [
        "J00_HIP_PITCH_L",
        "J01_HIP_ROLL_L",
        "J02_HIP_YAW_L",
        "J03_KNEE_PITCH_L",
        "J04_ANKLE_PITCH_L",
        "J05_ANKLE_ROLL_L",
        "J06_HIP_PITCH_R",
        "J07_HIP_ROLL_R",
        "J08_HIP_YAW_R",
        "J09_KNEE_PITCH_R",
        "J10_ANKLE_PITCH_R",
        "J11_ANKLE_ROLL_R",
        "J12_WAIST_YAW",
        "J23_HEAD_YAW",
        "J13_SHOULDER_PITCH_L",
        "J14_SHOULDER_ROLL_L",
        "J15_SHOULDER_YAW_L",
        "J16_ELBOW_PITCH_L",
        "J17_ELBOW_YAW_L",
        "J18_SHOULDER_PITCH_R",
        "J19_SHOULDER_ROLL_R",
        "J20_SHOULDER_YAW_R",
        "J21_ELBOW_PITCH_R",
        "J22_ELBOW_YAW_R",
    ],
}


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def prepare_checkout(cache: Path) -> Path:
    target = cache.resolve()
    if not (target / ".git").exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        run([
            "git",
            "clone",
            "--filter=blob:none",
            "--sparse",
            SOURCE_REPO,
            str(target),
        ])
        run([
            "git",
            "-C",
            str(target),
            "sparse-checkout",
            "set",
            "assets/resource",
            "LICENSE.txt",
        ])
    head = subprocess.check_output(
        ["git", "-C", str(target), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if head != SOURCE_COMMIT:
        run([
            "git",
            "-C",
            str(target),
            "fetch",
            "origin",
            SOURCE_COMMIT,
        ])
        run([
            "git",
            "-C",
            str(target),
            "checkout",
            SOURCE_COMMIT,
        ])
    return target


def _relative_dir(clean_xml: Path, target: Path) -> str:
    return os.path.relpath(target.resolve(), clean_xml.parent.resolve()) + "/"


def _expand_includes(
    element: ET.Element,
    base_dir: Path,
) -> None:
    expanded: list[ET.Element] = []
    for child in list(element):
        if child.tag == "include":
            include_path = (base_dir / child.attrib["file"]).resolve()
            include_root = ET.parse(include_path).getroot()
            _expand_includes(include_root, include_path.parent)
            expanded.extend(copy.deepcopy(list(include_root)))
            continue
        _expand_includes(child, base_dir)
        expanded.append(child)
    element[:] = expanded


def _strip_nonphysics(root: ET.Element) -> None:
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag in {"sensor", "camera", "light"}:
                parent.remove(child)


def _strip_hand_joints(
    tree: ET.ElementTree,
    model: mujoco.MjModel,
) -> dict[str, list[str]]:
    root = tree.getroot()
    hand_joints = {
        model.joint(joint_id).name
        for joint_id in range(model.njnt)
        if any(
            token in (model.joint(joint_id).name or "")
            for token in (
                "THUMB_",
                "INDEX_",
                "MIDDLE_",
                "RING_",
                "PINKY_",
            )
        )
    }
    if len(hand_joints) != 14:
        raise RuntimeError(
            f"T800 Pro: expected 14 hand joints, found {len(hand_joints)}",
        )
    if model.nkey:
        raise RuntimeError(
            "T800 Pro: unexpected keyframe; reindex qpos while fixing hands",
        )
    hand_actuator_indices = {
        actuator_id
        for actuator_id in range(model.nu)
        if model.joint(
            int(model.actuator_trnid[actuator_id, 0]),
        ).name in hand_joints
    }
    qpos0 = model.qpos0.copy()
    baked: dict[str, float] = {}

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
            joint_id = int(model.joint(name).id)
            angle = float(qpos0[int(model.jnt_qposadr[joint_id])])
            if abs(angle) > 1e-10:
                current = quat_from_text(body.attrib.get("quat"))
                rotation = axis_angle_quat(
                    model.jnt_axis[joint_id],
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
        raise RuntimeError("T800 Pro: missing worldbody")
    for body in list(worldbody):
        if body.tag == "body":
            visit(body)

    for tag in ("equality", "tendon"):
        for element in list(root.findall(tag)):
            root.remove(element)
    for actuator in list(root.findall("actuator")):
        for motor in list(actuator):
            joint = motor.attrib.get("joint")
            if joint in hand_joints:
                actuator.remove(motor)
    for keyframe in list(root.findall("keyframe")):
        for key in list(keyframe):
            if key.attrib.get("ctrl"):
                key.attrib["ctrl"] = " ".join(
                    value
                    for index, value in enumerate(
                        key.attrib["ctrl"].split(),
                    )
                    if index not in hand_actuator_indices
                )
    return {
        "joints": sorted(hand_joints),
        "meshes": [],
        "materials": [],
        "textures": [],
    }


def make_clean_xml(
    robot: str,
    source_xml: Path,
    source_robot_dir: Path,
    output_xml: Path,
    spec: dict,
) -> tuple[list[str], dict[str, list[str]]]:
    tree = ET.parse(source_xml)
    root = tree.getroot()
    _expand_includes(root, source_xml.parent)
    _strip_nonphysics(root)

    mesh_dir = source_robot_dir / "meshes"
    texture_dir = source_robot_dir / "texture"
    referenced_meshes: list[str] = []
    referenced_textures: list[str] = []
    for mesh in root.findall(".//mesh"):
        filename = mesh.attrib.get("file")
        if not filename:
            continue
        basename = Path(filename).name
        if basename.lower().endswith(".dae"):
            obj_name = Path(basename).with_suffix(".obj").name
            if not (mesh_dir / obj_name).exists():
                raise FileNotFoundError(
                    f"{robot}: missing OBJ twin for {filename}",
                )
            basename = obj_name
        if not (mesh_dir / basename).exists():
            raise FileNotFoundError(
                f"{robot}: missing mesh {mesh_dir / basename}",
            )
        mesh.set("file", basename)
        referenced_meshes.append(basename)
    for texture in root.findall(".//texture"):
        filename = texture.attrib.get("file")
        if not filename:
            continue
        basename = Path(filename).name
        if not (texture_dir / basename).exists():
            raise FileNotFoundError(
                f"{robot}: missing texture {texture_dir / basename}",
            )
        texture.set("file", basename)
        referenced_textures.append(basename)

    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.set("meshdir", _relative_dir(output_xml, mesh_dir))
    compiler.set("texturedir", _relative_dir(output_xml, texture_dir))
    compiler.set("autolimits", "true")
    output_xml.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(output_xml, encoding="utf-8", xml_declaration=True)

    model = mujoco.MjModel.from_xml_path(str(output_xml))
    removed: dict[str, list[str]] = {
        "joints": [],
        "meshes": [],
        "materials": [],
        "textures": [],
    }
    if spec["strip_hands"]:
        tree = ET.parse(output_xml)
        removed = _strip_hand_joints(tree, model)
        ET.indent(tree, space="  ")
        tree.write(output_xml, encoding="utf-8", xml_declaration=True)
        model = mujoco.MjModel.from_xml_path(str(output_xml))
    if model.nu != int(spec["expected_actuators"]):
        raise RuntimeError(
            f"{robot}: expected {spec['expected_actuators']} actuators, "
            f"found {model.nu}",
        )
    clean_root = ET.parse(output_xml).getroot()
    remaining_meshes = sorted({
        mesh.attrib["file"]
        for mesh in clean_root.findall(".//mesh")
        if mesh.attrib.get("file")
    })
    return remaining_meshes, removed


def _axis_sign(axis: np.ndarray, slot: int) -> float:
    desired = np.asarray(AXIS_VECTOR[SLOT_AXIS[slot]])
    return 1.0 if float(np.dot(axis, desired)) >= 0.0 else -1.0


def build_profile(
    robot: str,
    spec: dict,
    clean_xml: Path,
    removed_hands: list[str],
    removed_hand_meshes: list[str],
) -> dict:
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
            raise RuntimeError(
                f"{robot}: unmapped actuator joint {joint_name}",
            )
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
            "ctrl_limited": bool(model.actuator_ctrllimited[actuator_id]),
            "ctrl_range": model.actuator_ctrlrange[actuator_id].tolist(),
            "force_limited": bool(model.actuator_forcelimited[actuator_id]),
            "force_range": model.actuator_forcerange[actuator_id].tolist(),
            "joint_force_limited": bool(
                model.jnt_actfrclimited[joint_id],
            ),
            "joint_force_range": model.jnt_actfrcrange[joint_id].tolist(),
            "control_mode": "position",
            "torque_scale": 0.0,
        })
    if len(actuators) != int(spec["expected_actuators"]):
        raise RuntimeError(
            f"{robot}: mapped {len(actuators)} actuators, "
            f"expected {spec['expected_actuators']}",
        )
    usd_joint_order = USD_JOINT_ORDER_OVERRIDES.get(
        robot,
        [
            model.joint(joint_id).name
            for joint_id in range(model.njnt)
            if int(model.jnt_type[joint_id]) == int(
                mujoco.mjtJoint.mjJNT_HINGE,
            )
        ],
    )
    by_joint = {
        row["joint_name"]: row
        for row in actuators
    }
    if set(by_joint) != set(usd_joint_order):
        raise RuntimeError(
            f"{robot}: actuator set differs from USD joint order: "
            f"missing={sorted(set(usd_joint_order) - set(by_joint))}, "
            f"extra={sorted(set(by_joint) - set(usd_joint_order))}",
        )
    actuators = [by_joint[name] for name in usd_joint_order]
    free = [
        joint_id
        for joint_id in range(model.njnt)
        if int(model.jnt_type[joint_id])
        == int(mujoco.mjtJoint.mjJNT_FREE)
    ]
    if not free:
        raise RuntimeError(f"{robot}: missing floating root")
    root_body_id = int(model.jnt_bodyid[free[0]])
    root_body = model.body(root_body_id).name
    return {
        "id": 23 + list(ROBOT_SPECS).index(robot),
        "name": robot,
        "display_name": spec["display_name"],
        "source": (
            f"{SOURCE_WEB}/blob/{SOURCE_COMMIT}/"
            f"{spec['source_model']}"
        ),
        "license": LICENSE_NAME,
        "version": spec["version"],
        "source_commit": SOURCE_COMMIT,
        "model_path": str(clean_xml.resolve()),
        "usd_joint_order": usd_joint_order,
        "root_body": root_body,
        "root_height": float(spec["root_height"]),
        "mass": float(model.body_subtreemass[root_body_id]),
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
        "removed_hand_joints": removed_hands,
        "removed_hand_meshes": removed_hand_meshes,
    }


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
    repo = prepare_checkout(args.cache)
    license_source = repo / "LICENSE.txt"
    license_target = (
        ROOT / "assets/licenses/engineai_native_sdk.LICENSE"
    )
    license_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(license_source, license_target)

    for robot in args.robots:
        spec = ROBOT_SPECS[robot]
        source_xml = repo / spec["source_model"]
        source_robot_dir = repo / spec["source_robot_dir"]
        clean_xml = ROOT / "data/engineai" / robot / "model.xml"
        referenced_meshes, removed_hands = make_clean_xml(
            robot,
            source_xml,
            source_robot_dir,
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
            root_z=float(spec["root_height"]),
        )
        metadata = {
            "robot": robot,
            "display_name": spec["display_name"],
            "version": spec["version"],
            "source_repo": SOURCE_REPO,
            "source_url": (
                f"{SOURCE_WEB}/blob/{SOURCE_COMMIT}/"
                f"{spec['source_model']}"
            ),
            "source_commit": SOURCE_COMMIT,
            "source_model": spec["source_model"],
            "clean_xml": str(clean_xml.relative_to(ROOT)),
            "usd": str(usd_path.relative_to(ROOT)),
            "license": LICENSE_NAME,
            "license_file": "assets/licenses/engineai_native_sdk.LICENSE",
            "expected_actuators": spec["expected_actuators"],
            "removed_hand_joints": removed_hands["joints"],
            "removed_hand_meshes": removed_hands["meshes"],
            "removed_hand_materials": removed_hands["materials"],
            "removed_hand_textures": removed_hands["textures"],
            "referenced_meshes": referenced_meshes,
            "baked_mirrored_meshes": baked,
        }
        (clean_xml.parent / "source.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        )
        print(robot, "->", usd_path.relative_to(ROOT), flush=True)

    profiles_path = ROOT / "data/mimicnow_profiles.json"
    if not profiles_path.exists():
        profiles_path = ROOT / "data/profiles.json"
    payload = json.loads(profiles_path.read_text())
    by_name = {
        row["name"]: row
        for row in payload["robots"]
    }
    for robot in ROBOT_SPECS:
        clean_xml = ROOT / "data/engineai" / robot / "model.xml"
        if not clean_xml.exists():
            continue
        source_meta = json.loads(
            (clean_xml.parent / "source.json").read_text(),
        )
        by_name[robot] = build_profile(
            robot,
            ROBOT_SPECS[robot],
            clean_xml,
            source_meta.get("removed_hand_joints", []),
            source_meta.get("removed_hand_meshes", []),
        )
    base_names = [
        row["name"]
        for row in payload["robots"]
        if row["name"] not in ROBOT_SPECS
    ]
    ordered = [
        by_name[name]
        for name in [*base_names, *ROBOT_SPECS]
        if name in by_name
    ]
    output = {
        "format": "mimicnow_profiles_v2",
        "num_slots": NUM_SLOTS,
        "num_robots": len(ordered),
        "robots": ordered,
    }
    profiles_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
    )
    print(profiles_path, f"{len(ordered)} profiles", flush=True)


if __name__ == "__main__":
    main()
