#!/usr/bin/env python3
"""Prepare Unitree H2/H2 Plus/H1-2/R1/G1+ for MimicNow training."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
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


DEFAULT_CACHE = ROOT.parent / "unitree_assets/unitree_ros"
SOURCE_COMMIT = "aba18f45d1bc4398b9e78293c63f4e2e6c520b71"
SOURCE_URL = "https://github.com/unitreerobotics/unitree_ros"

COMMON = {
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


def _r1_mapping():
    mapping = {
        name: slot
        for name, slot in COMMON.items()
        if not any(
            part in name
            for part in (
                "waist_pitch",
                "wrist_pitch",
                "wrist_yaw",
            )
        )
    }
    mapping.update({
        "head_yaw_joint": 29,
        "head_pitch_joint": 31,
    })
    return mapping


MAPPINGS = {
    "unitree_g1_plus": {
        **{
            name: slot
            for name, slot in COMMON.items()
        },
        "neck_yaw_joint": 29,
        "neck_pitch_joint": 31,
    },
    "unitree_h1_2": {
        name: slot
        for name, slot in COMMON.items()
        if not any(
            part in name
            for part in ("waist_roll", "waist_pitch")
        )
    },
    "unitree_h2": {
        **COMMON,
        "head_yaw_joint": 29,
        "head_pitch_joint": 31,
    },
    "unitree_h2_plus": {
        **COMMON,
        "head_yaw_joint": 29,
        "head_pitch_joint": 31,
    },
    "unitree_r1": _r1_mapping(),
}
MAPPINGS["unitree_h1_2"]["torso_joint"] = 12
MAPPINGS["unitree_h1_2"].pop("waist_yaw_joint", None)

USD_JOINT_ORDER_OVERRIDES = {
    "unitree_g1_plus": [
        "left_hip_pitch_joint", "left_hip_roll_joint",
        "left_hip_yaw_joint", "left_knee_joint",
        "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint",
        "right_hip_yaw_joint", "right_knee_joint",
        "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint", "left_elbow_joint",
        "left_wrist_roll_joint", "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "neck_pitch_joint", "neck_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint", "right_elbow_joint",
        "right_wrist_roll_joint", "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ],
    "unitree_h1_2": [
        "left_hip_yaw_joint", "left_hip_pitch_joint",
        "left_hip_roll_joint", "left_knee_joint",
        "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_yaw_joint", "right_hip_pitch_joint",
        "right_hip_roll_joint", "right_knee_joint",
        "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "torso_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint", "left_elbow_joint",
        "left_wrist_roll_joint", "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint", "right_elbow_joint",
        "right_wrist_roll_joint", "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ],
    "unitree_h2": [
        "left_hip_pitch_joint", "left_hip_roll_joint",
        "left_hip_yaw_joint", "left_knee_joint",
        "left_ankle_roll_joint", "left_ankle_pitch_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint",
        "right_hip_yaw_joint", "right_knee_joint",
        "right_ankle_roll_joint", "right_ankle_pitch_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "head_pitch_joint", "head_yaw_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint", "left_elbow_joint",
        "left_wrist_roll_joint", "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint", "right_elbow_joint",
        "right_wrist_roll_joint", "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ],
    "unitree_r1": [
        "left_hip_pitch_joint", "left_hip_roll_joint",
        "left_hip_yaw_joint", "left_knee_joint",
        "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint",
        "right_hip_yaw_joint", "right_knee_joint",
        "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_roll_joint", "waist_yaw_joint",
        "head_pitch_joint", "head_yaw_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint", "left_elbow_joint",
        "left_wrist_roll_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint", "right_elbow_joint",
        "right_wrist_roll_joint",
    ],
}
USD_JOINT_ORDER_OVERRIDES["unitree_h2_plus"] = list(
    USD_JOINT_ORDER_OVERRIDES["unitree_h2"],
)

SPECS = {
    "unitree_g1_plus": {
        "kind": "mjcf",
        "relative_model": "robots/g1_description/g1_pl.xml",
        "mesh_relative": "robots/g1_description/meshes",
        "robot_relative": "robots/g1_description",
        "source_url": (
            "https://github.com/unitreerobotics/unitree_ros/"
            "blob/master/robots/g1_description/g1_pl.xml"
        ),
        "version": "G1+ 31-DoF",
        "display_name": "Unitree G1+",
        "root_height": 0.78472,
    },
    "unitree_h1_2": {
        "kind": "mjcf",
        "relative_model": "robots/h1_2_description/h1_2_handless.xml",
        "mesh_relative": "robots/h1_2_description/meshes",
        "robot_relative": "robots/h1_2_description",
        "source_url": (
            "https://github.com/unitreerobotics/unitree_ros/"
            "blob/master/robots/h1_2_description/h1_2_handless.xml"
        ),
        "version": "H1-2 handless 27-DoF",
        "display_name": "Unitree H1-2",
        "root_height": 1.00372,
    },
    "unitree_h2": {
        "kind": "urdf",
        "relative_model": "robots/h2_description/H2.urdf",
        "mesh_relative": "robots/h2_description/meshes",
        "robot_relative": "robots/h2_description",
        "source_url": (
            "https://github.com/unitreerobotics/unitree_ros/"
            "blob/master/robots/h2_description/H2.urdf"
        ),
        "version": "H2 31-DoF",
        "display_name": "Unitree H2",
        "root_height": 1.01013,
    },
    "unitree_h2_plus": {
        "kind": "urdf",
        "relative_model": "robots/h2_plus/H2_Plus.urdf",
        "mesh_relative": "robots/h2_plus/meshes",
        "robot_relative": "robots/h2_plus",
        "source_url": (
            "https://github.com/unitreerobotics/unitree_ros/"
            "blob/master/robots/h2_plus/H2_Plus.urdf"
        ),
        "version": "H2 Plus body 31-DoF (hands fixed)",
        "display_name": "Unitree H2 Plus",
        "root_height": 1.01013,
        "fix_hands": True,
    },
    "unitree_r1": {
        "kind": "urdf",
        "relative_model": "robots/r1_description/R1.urdf",
        "mesh_relative": "robots/r1_description/meshes",
        "robot_relative": "robots/r1_description",
        "source_url": (
            "https://github.com/unitreerobotics/unitree_ros/"
            "blob/master/robots/r1_description/R1.urdf"
        ),
        "version": "R1 26-DoF",
        "display_name": "Unitree R1",
        "root_height": 0.72555,
    },
}


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def prepare_checkout(cache: Path) -> Path:
    target = cache
    if not (target / ".git").exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        run([
            "git", "clone", "--depth", "1", "--filter=blob:none",
            "--sparse", "--branch", "master", SOURCE_URL, str(target),
        ])
        run([
            "git", "-C", str(target), "sparse-checkout", "set",
            "robots/g1_description", "robots/h1_2_description",
            "robots/h2_description", "robots/h2_plus",
            "robots/r1_description",
        ])
    head = subprocess.check_output(
        ["git", "-C", str(target), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if head != SOURCE_COMMIT:
        run(["git", "-C", str(target), "fetch", "origin", SOURCE_COMMIT])
        run(["git", "-C", str(target), "checkout", SOURCE_COMMIT])
    return target


def _relative_meshdir(clean_xml: Path, mesh_dir: Path) -> str:
    return os.path.relpath(
        mesh_dir.resolve(),
        clean_xml.parent.resolve(),
    ) + "/"


def _strip_nonphysics_xml(root: ET.Element) -> None:
    nonphysics = {"sensor", "camera", "light"}
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag in nonphysics:
                parent.remove(child)


def clean_mjcf(source: Path, clean: Path, mesh_dir: Path) -> None:
    tree = ET.parse(source)
    root = tree.getroot()
    for include in list(root.findall("include")):
        root.remove(include)
    _strip_nonphysics_xml(root)
    for asset in root.findall("asset"):
        for item in list(asset):
            if item.attrib.get("name") == "groundplane":
                asset.remove(item)
    for worldbody in root.findall("worldbody"):
        # Several Unitree MJCF files include a scene floor.  MimicNow adds
        # its own floor, and a static plane embedded under a floating-root USD
        # is cloned at an invalid height by Newton.
        for geom in list(worldbody.findall("geom")):
            name = geom.attrib.get("name", "").lower()
            if (
                geom.attrib.get("type") == "plane"
                or name in {"floor", "ground", "groundplane"}
            ):
                worldbody.remove(geom)
        if len(worldbody) == 0:
            root.remove(worldbody)
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.set("meshdir", _relative_meshdir(clean, mesh_dir))
    ET.indent(tree, space="  ")
    tree.write(clean, encoding="utf-8", xml_declaration=True)


def _inject_free_base_and_actuators(
    source_urdf: Path,
    temp_urdf: Path,
    clean_xml: Path,
    robot_dir: Path,
    fix_hands: bool,
) -> None:
    tree = ET.parse(source_urdf)
    root = tree.getroot()
    mujoco_tag = root.find("mujoco")
    if mujoco_tag is None:
        mujoco_tag = ET.SubElement(root, "mujoco")
    compiler = mujoco_tag.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(mujoco, "compiler")
    compiler.set("meshdir", str(robot_dir.resolve()) + "/")
    compiler.set("discardvisual", "false")
    for visual in root.findall(".//visual"):
        materials = visual.findall("material")
        for material in materials[1:]:
            visual.remove(material)
        for mesh in visual.findall(".//mesh"):
            filename = mesh.attrib.get("filename", "")
            if filename.lower().endswith(".dae"):
                mesh.set("filename", filename[:-4] + ".stl")
    for joint in root.findall("joint"):
        name = joint.attrib.get("name", "")
        if fix_hands and any(
            token in name
            for token in (
                "thumb_", "index_", "middle_", "ring_", "pinky_",
            )
        ):
            joint.set("type", "fixed")
            for tag in ("axis", "limit", "dynamics"):
                child = joint.find(tag)
                if child is not None:
                    joint.remove(child)
    first_link = root.find("link")
    if first_link is None:
        raise RuntimeError(f"{source_urdf}: missing root link")
    root_link = first_link.attrib["name"]
    insert_at = list(root).index(first_link)
    root.insert(insert_at, ET.Element("link", {"name": "world"}))
    floating = ET.Element(
        "joint",
        {"name": "floating_base_joint", "type": "floating"},
    )
    ET.SubElement(floating, "parent", {"link": "world"})
    ET.SubElement(floating, "child", {"link": root_link})
    root.insert(insert_at + 1, floating)
    ET.indent(tree, space="  ")
    tree.write(temp_urdf, encoding="utf-8", xml_declaration=True)

    model = mujoco.MjModel.from_xml_path(str(temp_urdf))
    raw_xml = clean_xml.with_suffix(".mjcf")
    mujoco.mj_saveLastXML(str(raw_xml), model)
    saved = ET.parse(raw_xml)
    saved_root = saved.getroot()
    saved_root.find("compiler").set(
        "meshdir",
        _relative_meshdir(clean_xml, robot_dir),
    )
    for tag in ("sensor", "camera", "light"):
        for element in list(saved_root.findall(tag)):
            saved_root.remove(element)
    for actuator in list(saved_root.findall("actuator")):
        saved_root.remove(actuator)
    actuator = ET.Element("actuator")
    for joint in saved_root.findall(".//joint"):
        if joint.attrib.get("type") in (None, "hinge"):
            name = joint.attrib.get("name")
            if name and name != "floating_base_joint":
                ET.SubElement(
                    actuator,
                    "motor",
                    {"name": f"motor_{name}", "joint": name},
                )
    if len(actuator):
        saved_root.append(actuator)
    ET.indent(saved, space="  ")
    saved.write(clean_xml, encoding="utf-8", xml_declaration=True)
    raw_xml.unlink()
    mujoco.MjModel.from_xml_path(str(clean_xml))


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
            raise RuntimeError(f"{robot}: duplicate slot {slot}")
        qadr = int(model.jnt_qposadr[joint_id])
        default = float(default_qpos[qadr])
        sign = (
            1.0
            if float(
                np.dot(
                    data.xaxis[joint_id],
                    np.asarray(AXIS_VECTOR[SLOT_AXIS[slot]]),
                ),
            ) >= 0
            else -1.0
        )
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
    usd_order = USD_JOINT_ORDER_OVERRIDES.get(
        robot,
        [
            model.joint(i).name
            for i in range(model.njnt)
            if int(model.jnt_type[i]) == int(
                mujoco.mjtJoint.mjJNT_HINGE,
            )
        ],
    )
    by_joint = {row["joint_name"]: row for row in actuators}
    if set(by_joint) != set(usd_order):
        raise RuntimeError(
            f"{robot}: mismatch {sorted(set(usd_order) - set(by_joint))}",
        )
    actuators = [by_joint[name] for name in usd_order]
    free = [
        i for i in range(model.njnt)
        if int(model.jnt_type[i]) == int(
            mujoco.mjtJoint.mjJNT_FREE,
        )
    ]
    if not free:
        raise RuntimeError(f"{robot}: missing free root")
    root_body = model.body(int(model.jnt_bodyid[free[0]])).name
    return {
        "id": 18 + list(SPECS).index(robot),
        "name": robot,
        "display_name": spec["display_name"],
        "source": spec["source_url"],
        "license": "BSD-3-Clause",
        "version": spec["version"],
        "source_commit": SOURCE_COMMIT,
        "model_path": str(clean_xml.resolve()),
        "usd_joint_order": usd_order,
        "root_body": root_body,
        "root_height": float(spec["root_height"]),
        "mass": float(model.body_subtreemass[1]),
        "canonical_joint_names": list(CANONICAL_JOINT_NAMES),
        "default_q": defaults.tolist(),
        "q_lo": lo.tolist(),
        "q_hi": hi.tolist(),
        "action_scale": [0.25] * NUM_SLOTS,
        "joint_mask": mask.astype(int).tolist(),
        "action_mask": mask.astype(int).tolist(),
        "reference_mask": mask.astype(int).tolist(),
        "wheel_torque_scale": 0.0,
        "actuators": actuators,
        "root_frame": "control_z_up",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--robots",
        nargs="+",
        choices=tuple(SPECS),
        default=list(SPECS),
    )
    args = parser.parse_args()
    repo = prepare_checkout(args.cache.resolve())
    for robot in args.robots:
        spec = SPECS[robot]
        source = repo / spec["relative_model"]
        source_robot = repo / spec["robot_relative"]
        mesh_dir = repo / spec["mesh_relative"]
        out_dir = ROOT / "data/unitree" / robot
        out_dir.mkdir(parents=True, exist_ok=True)
        clean_xml = out_dir / "model.xml"
        if spec["kind"] == "mjcf":
            clean_mjcf(source, clean_xml, mesh_dir)
        else:
            with tempfile.TemporaryDirectory(
                prefix=f"unitree-{robot}-",
            ) as tmp:
                _inject_free_base_and_actuators(
                    source,
                    Path(tmp) / f"{robot}.urdf",
                    clean_xml,
                    source_robot,
                    bool(spec.get("fix_hands")),
                )
        usd_path, baked = convert_usd(
            clean_xml,
            ROOT / "assets/usd" / robot,
            robot,
        )
        render_preview(
            clean_xml,
            ROOT / "docs/robots" / f"{robot}.png",
            root_z=(
                float(spec["root_height"])
                if spec["kind"] == "urdf"
                else None
            ),
        )
        metadata = {
            **spec,
            "robot": robot,
            "source_repo": SOURCE_URL,
            "source_commit": SOURCE_COMMIT,
            "source_model": spec["relative_model"],
            "clean_xml": str(clean_xml.relative_to(ROOT)),
            "usd": str(usd_path.relative_to(ROOT)),
            "license": "BSD-3-Clause",
            "baked_mirrored_meshes": baked,
        }
        (out_dir / "source.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        )
        print(robot, "->", usd_path.relative_to(ROOT), flush=True)

    profiles_path = ROOT / "data/mimicnow_profiles.json"
    if not profiles_path.exists():
        profiles_path = ROOT / "data/profiles.json"
    payload = json.loads(profiles_path.read_text())
    by_name = {row["name"]: row for row in payload["robots"]}
    for robot in SPECS:
        clean_xml = ROOT / "data/unitree" / robot / "model.xml"
        if clean_xml.exists():
            by_name[robot] = build_profile(
                robot,
                SPECS[robot],
                clean_xml,
            )
    order = [
        name
        for name in (
            list(by_name)
        )
    ]
    ordered = [by_name[name] for name in order]
    payload = {
        "format": "mimicnow_profiles_v2",
        "num_slots": NUM_SLOTS,
        "num_robots": len(ordered),
        "robots": ordered,
    }
    profiles_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )
    print(profiles_path, len(ordered), flush=True)


if __name__ == "__main__":
    main()
