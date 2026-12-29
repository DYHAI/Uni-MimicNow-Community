#!/usr/bin/env python3
"""Build simplified USD variants for the three 44-joint Menagerie robots.

The original Menagerie assets remain untouched.  Each simplified variant:

- keeps only the 30 actuated joints used by the BONES action interface;
- fixes the 14 passive/mimic joints at their original default position and
  bakes non-zero defaults into the parent body orientation;
- removes mimic/connect equalities and fixed tendons;
- disables non-essential self-collision groups (arms and grippers for TALOS;
  head and arm links for ToddlerBot) while retaining torso/leg collision and
  ground contact;
- converts the simplified MJCF to a standalone Newton/Isaac USD asset.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from pxr import Gf, Usd, UsdGeom

ROOT = Path(__file__).resolve().parents[1]

SPECS = {
    "pal_talos": {
        "collision_disable_keywords": (
            "arm",
            "gripper",
        ),
    },
    "toddlerbot_2xc": {
        "collision_disable_keywords": (
            "hand",
            "wrist",
            "elbow",
            "shoulder",
            "neck",
            "head",
        ),
    },
    "toddlerbot_2xm": {
        "collision_disable_keywords": (
            "hand",
            "wrist",
            "elbow",
            "shoulder",
            "neck",
            "head",
        ),
    },
}


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def axis_angle_quat(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        axis = np.array([0.0, 0.0, 1.0])
    else:
        axis = axis / norm
    half = 0.5 * float(angle)
    return np.concatenate((
        [math.cos(half)],
        axis * math.sin(half),
    ))


def quat_from_text(text: str | None) -> np.ndarray:
    if not text:
        return np.array([1.0, 0.0, 0.0, 0.0])
    value = np.fromstring(text, sep=" ", dtype=np.float64)
    if value.shape != (4,):
        return np.array([1.0, 0.0, 0.0, 0.0])
    return value / np.linalg.norm(value)


def quat_text(q: np.ndarray) -> str:
    q = q / np.linalg.norm(q)
    return " ".join(f"{x:.12g}" for x in q)


def _joint_default(model, joint_id: int, qpos0: np.ndarray) -> float:
    return float(qpos0[int(model.jnt_qposadr[joint_id])])


def build_xml(
    robot: str,
    profile: dict,
    all_joints: list[str],
    active_joints: list[str],
    work_dir: Path,
) -> tuple[Path, dict]:
    source_path = Path(profile["model_path"])
    model = mujoco.MjModel.from_xml_path(str(source_path))
    qpos0 = (
        model.key_qpos[0].copy()
        if model.nkey
        else model.qpos0.copy()
    )
    ctrl0 = (
        model.key_ctrl[0].copy()
        if model.nkey and model.key_ctrl.size
        else np.zeros(model.nu, dtype=np.float64)
    )

    active_set = set(active_joints)
    passive = [name for name in all_joints if name not in active_set]
    passive_set = set(passive)
    fixed_defaults = {
        name: _joint_default(
            model,
            int(model.joint(name).id),
            qpos0,
        )
        for name in passive
    }
    passive_actuators = {
        int(i)
        for i in range(model.nu)
        if model.joint(
            int(model.actuator_trnid[i, 0]),
        ).name in passive_set
    }

    flat = work_dir / f"{robot}.xml"
    mujoco.mj_saveLastXML(str(flat), model)
    tree = ET.parse(flat)
    root = tree.getroot()

    # Converter needs a resolvable mesh directory.  This path only lives in
    # the temporary MJCF; the returned USD embeds/converts the geometry.
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    meshdir = compiler.attrib.get("meshdir", ".")
    resolved_meshdir = (
        Path(meshdir)
        if Path(meshdir).is_absolute()
        else source_path.parent / meshdir
    ).resolve()
    compiler.set("meshdir", str(resolved_meshdir) + "/")

    keywords = tuple(
        word.lower()
        for word in SPECS[robot]["collision_disable_keywords"]
    )
    disabled_bodies: list[str] = []
    baked: dict[str, float] = {}

    def disable_keyword(name: str) -> bool:
        lowered = name.lower()
        return any(word in lowered for word in keywords)

    def visit_body(body: ET.Element, inherited_disable: bool) -> None:
        body_name = body.attrib.get("name", "")
        disable_collision = inherited_disable or disable_keyword(body_name)
        if disable_collision and body_name:
            disabled_bodies.append(body_name)

        joints = [
            child
            for child in list(body)
            if child.tag == "joint"
        ]
        for joint in joints:
            joint_name = joint.attrib.get("name")
            if joint_name not in passive_set:
                continue
            angle = fixed_defaults[joint_name]
            if abs(angle) > 1e-10:
                jid = int(model.joint(joint_name).id)
                current = quat_from_text(body.attrib.get("quat"))
                rotation = axis_angle_quat(
                    model.jnt_axis[jid],
                    angle,
                )
                body.set(
                    "quat",
                    quat_text(quat_mul(current, rotation)),
                )
                baked[joint_name] = angle
            body.remove(joint)

        if disable_collision:
            for child in list(body):
                if child.tag != "geom":
                    continue
                child.set("contype", "0")
                child.set("conaffinity", "0")

        for child in list(body):
            if child.tag == "body":
                visit_body(child, disable_collision)

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError(f"{robot}: missing worldbody")
    for body in list(worldbody):
        if body.tag == "body":
            visit_body(body, False)

    for tag in ("equality", "tendon"):
        for element in list(root.findall(tag)):
            root.remove(element)

    actuator = root.find("actuator")
    if actuator is not None:
        for i, child in enumerate(list(actuator)):
            joint_name = child.attrib.get("joint")
            if joint_name in passive_set:
                actuator.remove(child)

    keyframe = root.find("keyframe")
    if keyframe is not None:
        for element in list(keyframe):
            keyframe.remove(element)
        kept_qpos: list[float] = []
        for jid in range(model.njnt):
            name = model.joint(jid).name
            if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                adr = int(model.jnt_qposadr[jid])
                kept_qpos.extend(
                    float(x)
                    for x in qpos0[adr:adr + 7]
                )
            elif name not in passive_set:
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

    ET.indent(tree, space="  ")
    tree.write(flat, encoding="utf-8", xml_declaration=True)
    metadata = {
        "source_model": str(source_path),
        "active_joints": active_joints,
        "passive_joints": passive,
        "fixed_defaults": fixed_defaults,
        "baked_rotations": baked,
        "disabled_collision_keywords": list(keywords),
        "disabled_collision_bodies": sorted(set(disabled_bodies)),
        "removed_equalities": int(model.neq),
        "removed_tendons": int(model.ntendon),
        "removed_passive_actuators": sorted(passive_actuators),
    }
    return flat, metadata


def convert_to_usd(
    robot: str,
    xml_path: Path,
    output_root: Path,
) -> tuple[Path, int]:
    target = output_root / robot
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    converter = Path(sys.executable).parent / "mujoco_usd_converter"
    if not converter.exists():
        raise FileNotFoundError(f"Missing converter: {converter}")
    subprocess.run(
        [
            str(converter),
            str(xml_path),
            str(target),
            "--comment",
            f"Simplified 30-DOF passive-chain variant of {robot}",
        ],
        check=True,
    )
    root = ET.parse(xml_path).getroot()
    model_name = root.attrib.get("model", robot)
    primary = target / f"{model_name}.usda"
    if not primary.exists():
        candidates = sorted(target.glob("*.usda"))
        if not candidates:
            raise FileNotFoundError(
                f"{robot}: converter produced no .usda in {target}",
            )
        primary = candidates[0]
    baked_scales = bake_negative_mesh_scales(primary)
    return primary, baked_scales


def bake_negative_mesh_scales(primary: Path) -> int:
    """Bake mirrored mesh xform scales into points.

    Newton's USD reader propagates a negative mesh xform scale as ``(-1,-1,-1)``
    in some cases, which the MuJoCo-Warp bridge rejects as a zero-sized
    collider.  Baking the mirror into mesh points preserves the exact geometry
    while leaving every shape scale positive.
    """
    stage = Usd.Stage.Open(str(primary))
    changed = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        scale_attr = prim.GetAttribute("xformOp:scale")
        if not scale_attr:
            continue
        scale = scale_attr.Get()
        if scale is None:
            continue
        if not hasattr(scale, "__len__"):
            scale = Gf.Vec3f(float(scale))
        else:
            scale = Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2]))
        if scale[0] > 0 and scale[1] > 0 and scale[2] > 0:
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        if points is None:
            continue
        baked = [
            Gf.Vec3f(
                float(point[0]) * scale[0],
                float(point[1]) * scale[1],
                float(point[2]) * scale[2],
            )
            for point in points
        ]
        mesh.GetPointsAttr().Set(baked)
        scale_attr.Set(Gf.Vec3f(1.0, 1.0, 1.0))
        changed += 1
    if changed:
        stage.GetRootLayer().Save()
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robots",
        nargs="+",
        choices=tuple(SPECS),
        default=list(SPECS),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "assets/usd_simplified",
    )
    args = parser.parse_args()

    profiles = {
        p["name"]: p
        for p in json.loads(
            (ROOT / "data/profiles.json").read_text(),
        )["robots"]
    }
    checks = json.loads(
        (ROOT / "results/asset_checks.json").read_text(),
    )
    args.output_root.mkdir(parents=True, exist_ok=True)

    for robot in args.robots:
        profile = profiles[robot]
        all_joints = list(checks[robot]["joints"])
        active = {
            item["joint_name"]
            for item in profile["actuators"]
        }
        active_joints = [
            name
            for name in all_joints
            if name in active
        ]
        if len(active_joints) != 30:
            raise RuntimeError(
                f"{robot}: expected 30 active joints, "
                f"found {len(active_joints)}",
            )
        with tempfile.TemporaryDirectory(
            prefix=f"simplify-{robot}-",
        ) as tmp:
            xml_path, metadata = build_xml(
                robot,
                profile,
                all_joints,
                active_joints,
                Path(tmp),
            )
            simplified = mujoco.MjModel.from_xml_path(str(xml_path))
            metadata.update({
                "simplified_nq": int(simplified.nq),
                "simplified_nv": int(simplified.nv),
                "simplified_nu": int(simplified.nu),
                "simplified_neq": int(simplified.neq),
                "simplified_ntendon": int(simplified.ntendon),
            })
            primary, baked_scales = convert_to_usd(
                robot,
                xml_path,
                args.output_root,
            )
        metadata["usd"] = str(primary.relative_to(ROOT))
        metadata["baked_mirrored_meshes"] = baked_scales
        (primary.parent / "simplification.json").write_text(
            json.dumps(metadata, indent=2) + "\n",
        )
        print(
            f"{robot}: {len(active_joints)} DOF, "
            f"passive={len(metadata['passive_joints'])}, "
            f"disabled_collision_bodies="
            f"{len(metadata['disabled_collision_bodies'])}, "
            f"usd={primary.relative_to(ROOT)}",
        )


if __name__ == "__main__":
    main()
