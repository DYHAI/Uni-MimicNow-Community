#!/usr/bin/env python3
"""Build the static multi-robot assets consumed by the Uni-MimicNow web viewer.

The viewer keeps the Q1 browser interaction model (search, 200-clip dropdown,
failure dropdown, playback controls and full-evaluation statistics), but adds a
robot selector.  Each trained robot gets:

* visual body/joint metadata plus a compact mesh/primitive binary;
* 50 Hz reference trajectories packed as root position + quaternion + active
  joint angles + a per-frame visual ground-clearance lift;
* a browser demo JSON with the shared 200-clip catalog, robot-specific success /
  failure ordering, and selected real full-library failures.

The exporter intentionally writes one model/motion pair per robot so the page
loads only the selected robot.  Retargeted Menagerie robots use the same
canonical Q1 motion mapping as training; H1, G1, Q1 and T1 Pro use their native
training stores.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
PROGRAM_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from metarobot.canonical import (  # noqa: E402
    Q1_DEFAULT,
    Q1_HOME_HEIGHT,
    Q1_SLOT_MAP,
)

CONTROL_FPS = 50
GROUND_CLEARANCE_EPS_M = 0.005
DEFAULT_CLIP = "turn_jump_360_002__A054_M"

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
    "agibot_a3",
    "agibot_a3_ultra",
    "agibot_x2_ultra",
    "agibot_x2_edu",
    "agibot_x1",
    "unitree_g1_plus",
    "unitree_h1_2",
    "unitree_h2",
    "unitree_h2_plus",
    "unitree_r1",
    "engineai_t800",
    "engineai_t800_pro",
    "engineai_pm01",
)

# Complete 129,514-clip evaluations and public weights for all 26 robots.
# Pass --robots to build a partial preview.
TRAINED_ROBOTS = ROBOT_NAMES

DISPLAY_NAMES = {
    "unitree_h1": "Unitree H1",
    "robotis_op3": "Robotis OP3",
    "unitree_g1": "Unitree G1",
    "pal_talos": "PAL TALOS",
    "booster_t1": "Booster T1",
    "toddlerbot_2xc": "ToddlerBot 2XC",
    "pndbotics_adam_lite": "PNDbotics Adam Lite",
    "apptronik_apollo": "Apptronik Apollo",
    "berkeley_humanoid": "Berkeley Humanoid",
    "fourier_n1": "Fourier N1",
    "toddlerbot_2xm": "ToddlerBot 2XM",
    "qyro_q1": "启元 Q1",
    "qyro_t1_pro": "启元 T1 Pro",
    "agibot_a3": "AgiBot A3",
    "agibot_a3_ultra": "AgiBot A3 Ultra",
    "agibot_x2_ultra": "AgiBot X2 Ultra",
    "agibot_x2_edu": "AgiBot X2 EDU",
    "agibot_x1": "AgiBot X1",
    "unitree_g1_plus": "Unitree G1+",
    "unitree_h1_2": "Unitree H1-2",
    "unitree_h2": "Unitree H2",
    "unitree_h2_plus": "Unitree H2 Plus",
    "unitree_r1": "Unitree R1",
    "engineai_t800": "EngineAI T800",
    "engineai_t800_pro": "EngineAI T800 Pro",
    "engineai_pm01": "EngineAI PM01",
}

VENDOR_NAMES = {
    "unitree_h1": "Unitree Robotics",
    "unitree_g1": "Unitree Robotics",
    "unitree_g1_plus": "Unitree Robotics",
    "unitree_h1_2": "Unitree Robotics",
    "unitree_h2": "Unitree Robotics",
    "unitree_h2_plus": "Unitree Robotics",
    "unitree_r1": "Unitree Robotics",
    "robotis_op3": "Robotis",
    "pal_talos": "PAL Robotics",
    "booster_t1": "Booster Robotics",
    "toddlerbot_2xc": "ToddlerBot",
    "toddlerbot_2xm": "ToddlerBot",
    "pndbotics_adam_lite": "PNDbotics",
    "apptronik_apollo": "Apptronik",
    "berkeley_humanoid": "Berkeley Humanoid",
    "fourier_n1": "Fourier",
    "qyro_q1": "启元 QyroTech",
    "qyro_t1_pro": "启元 QyroTech",
    "agibot_a3": "AgiBot",
    "agibot_a3_ultra": "AgiBot",
    "agibot_x2_ultra": "AgiBot",
    "agibot_x2_edu": "AgiBot",
    "agibot_x1": "AgiBot",
    "engineai_t800": "EngineAI",
    "engineai_t800_pro": "EngineAI",
    "engineai_pm01": "EngineAI",
}

# Keep sibling robots from the same manufacturer adjacent in the selector,
# catalog and comparison interactions while preserving the training order.
DISPLAY_ROBOT_ORDER = (
    "unitree_h1",
    "unitree_g1",
    "unitree_g1_plus",
    "unitree_h1_2",
    "unitree_h2",
    "unitree_h2_plus",
    "unitree_r1",
    "qyro_q1",
    "qyro_t1_pro",
    "agibot_a3",
    "agibot_a3_ultra",
    "agibot_x2_ultra",
    "agibot_x2_edu",
    "agibot_x1",
    "engineai_t800",
    "engineai_t800_pro",
    "engineai_pm01",
    "robotis_op3",
    "pal_talos",
    "booster_t1",
    "toddlerbot_2xc",
    "toddlerbot_2xm",
    "pndbotics_adam_lite",
    "apptronik_apollo",
    "berkeley_humanoid",
    "fourier_n1",
)

Q1_STORE = (
    PROGRAM_ROOT
    / "Q1-MimicNow-Community/data/bones_seed/q1_50hz"
)
T1_STORE = (
    PROGRAM_ROOT
    / "t1-mimicnow-community/data/bones_seed/t1_50hz"
)
H1_STORE = ROOT / "data/bones_seed/unitree_h1_50hz"
G1_STORE = PROGRAM_ROOT / "MimicNow/data/bones_seed/g1_50hz"

Q1_STYLE_CATALOG = (
    ROOT / "tools/unimimicnow_web_catalog.json"
)

MODEL_OVERRIDES = {
    "unitree_g1": (
        PROGRAM_ROOT
        / "MimicNow/data/g1_description/g1_29dof.xml"
    ),
    "qyro_t1_pro": (
        PROGRAM_ROOT
        / "t1-mimicnow-community/data/t1_description/xml/T1-V2-sim.xml"
    ),
}

MOTION_SOURCE = {
    "qyro_q1": ("q1", Q1_STORE),
    "unitree_h1": ("h1", H1_STORE),
    "unitree_g1": ("g1", G1_STORE),
    "qyro_t1_pro": ("t1", T1_STORE),
}

EVALUATION_OVERRIDES = {
    "qyro_q1": (
        ROOT
        / "runs/mimicnow_13x5100/11_qyro_q1/final_evaluation.json"
    ),
    "qyro_t1_pro": (
        ROOT
        / "runs/mimicnow_13x5100/12_qyro_t1_pro/final_evaluation.json"
    ),
}

# T1's reference store uses MimicNow's conventional control root frame.  The
# MuJoCo asset root frame is related by this fixed rotation.
T1_ROOT_FRAME_ROTATION = np.asarray(
    [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]],
    dtype=np.float64,
)

G1_JOINT_NAMES = [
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
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

WEIGHT_URLS = {
    "qyro_q1": (
        "https://github.com/DYHAI/Q1-MimicNow-Community/blob/main/"
        "weights/q1_5100steps_129514.pt"
    ),
    "qyro_t1_pro": (
        "https://github.com/DYHAI/t1-mimicnow-community/blob/main/"
        "weights/t1_5100steps_129514.pt"
    ),
}


def json_num(value, digits=6):
    value = float(value)
    if not math.isfinite(value):
        return None
    return round(value, digits)


def human_label(name: str) -> str:
    base = name.removesuffix("_M")
    stem = base.rsplit("__", 1)[0]
    text = stem.replace("_R", "").replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def eval_record(rec: dict | None):
    if not rec:
        return None
    return {
        "failed": bool(rec["failed"]),
        "norm_return": json_num(rec.get("norm_return", 0.0), 5),
        "body_position_rmse_m": json_num(
            rec.get("body_position_rmse_m", 0.0),
            5,
        ),
        "first_failure_seconds": (
            json_num(rec["first_failure_seconds"], 2)
            if rec.get("first_failure_seconds") is not None
            else None
        ),
        "max_termination_margin": json_num(
            rec.get("max_termination_margin", 0.0),
            4,
        ),
        "survived_steps": int(rec.get("survived_steps", 0)),
        "full_reference_steps": int(
            rec.get("full_reference_steps", 0),
        ),
    }


def model_path(robot: str, profile: dict) -> Path:
    return Path(
        MODEL_OVERRIDES.get(robot, profile["model_path"]),
    ).resolve()


def evaluation_path(robot: str) -> Path:
    if robot in EVALUATION_OVERRIDES:
        return EVALUATION_OVERRIDES[robot]
    return (
        ROOT
        / "results/mimicnow_13x5100/evaluations"
        / f"{robot}.json"
    )


def summary_path(robot: str) -> Path:
    return (
        ROOT
        / "results/mimicnow_13x5100/summaries"
        / f"{robot}.json"
    )


def load_catalog(path: Path) -> list[dict]:
    demo = json.loads(path.read_text())
    entries = []
    seen = set()
    for category in demo["categories"]:
        if category["name"] == "失败动作":
            base_name, base_en = "高难动作", "Hard motions"
        else:
            base_name = category["name"]
            base_en = category.get("name_en", category["name"])
        for clip in category["clips"]:
            name = clip["name"]
            if name in seen:
                continue
            seen.add(name)
            entries.append({
                "name": name,
                "label": clip["label"],
                "base_category": base_name,
                "base_category_en": base_en,
            })
    if len(entries) != 200:
        raise RuntimeError(
            f"Expected the curated 200-clip catalog, got {len(entries)}",
        )
    return entries


def select_failures(
    evaluation: dict,
    main_entries: list[dict],
    main_records: dict[str, dict | None],
    limit: int = 50,
) -> list[dict]:
    per_clip = evaluation.get("per_clip_precise", {})
    chosen = []
    seen = set()

    def add(name: str, label: str, source: str):
        rec = eval_record(per_clip.get(name))
        if not rec or not rec["failed"] or name in seen:
            return
        seen.add(name)
        chosen.append({
            "name": name,
            "label": label,
            "source": source,
            "eval": rec,
        })

    for entry in main_entries:
        if main_records.get(entry["name"], {}).get("failed"):
            add(entry["name"], entry["label"], "showcase")
            if len(chosen) >= limit:
                return chosen

    candidates = []
    for name, rec in per_clip.items():
        if not rec.get("failed") or name in seen:
            continue
        fail_s = rec.get("first_failure_seconds")
        if fail_s is None:
            continue
        family = name.removesuffix("_M").rsplit("__", 1)[0]
        duration = rec.get("full_reference_steps", 1) * 0.02
        score = (
            min(max(float(fail_s), 0.0), 3.5)
            + min(duration, 8.0) * 0.08
            + (0.3 if not name.endswith("_M") else 0.0)
        )
        candidates.append((score, name, family))
    candidates.sort(reverse=True)

    used_families = {
        row["name"].removesuffix("_M").rsplit("__", 1)[0]
        for row in chosen
    }
    for _, name, family in candidates:
        if family in used_families:
            continue
        add(name, human_label(name), "full_library")
        used_families.add(family)
        if len(chosen) >= limit:
            break
    for _, name, _ in candidates:
        if len(chosen) >= limit:
            break
        add(name, human_label(name), "full_library")
    return chosen[:limit]


def prepare_robot_demo(
    robot: str,
    profile: dict,
    catalog: list[dict],
    evaluation: dict,
) -> tuple[dict, list[str]]:
    per_clip = evaluation.get("per_clip_precise", {})
    main_records = {
        entry["name"]: eval_record(per_clip.get(entry["name"]))
        for entry in catalog
    }
    failures = select_failures(
        evaluation,
        catalog,
        main_records,
    )

    success_by_category: dict[str, list[dict]] = defaultdict(list)
    success_order = []
    failed_main = []
    for entry in catalog:
        rec = main_records[entry["name"]]
        row = {
            "name": entry["name"],
            "label": entry["label"],
            "category": entry["base_category"],
            "category_en": entry["base_category_en"],
            "evaluation": rec,
        }
        if rec and rec["failed"]:
            failed_main.append({
                **row,
                "category": "失败动作",
                "category_en": "Failed",
            })
            continue
        category = entry["base_category"]
        if category not in success_by_category:
            success_order.append(category)
        success_by_category[category].append(row)

    categories = [
        {
            "name": category,
            "name_en": success_by_category[category][0]["category_en"],
            "clips": success_by_category[category],
        }
        for category in success_order
    ]
    if failed_main:
        categories.append({
            "name": "失败动作",
            "name_en": "Failed",
            "clips": failed_main,
        })

    failure_rows = []
    for failure in failures:
        failure_rows.append({
            "name": failure["name"],
            "label": failure["label"],
            "category": "失败动作",
            "category_en": "Failed motions",
            "evaluation": failure["eval"],
            "failure_source": failure["source"],
        })

    main_names = [entry["name"] for entry in catalog]
    union = list(main_names)
    for failure in failures:
        if failure["name"] not in union:
            union.append(failure["name"])

    summary = eval_record({
        "failed": False,
        "norm_return": evaluation["norm_return"],
        "body_position_rmse_m": evaluation[
            "mean_body_position_rmse_m"
        ],
        "max_termination_margin": 0.0,
        "survived_steps": 0,
        "full_reference_steps": 0,
    })
    assert summary is not None
    demo = {
        "format": "unimimicnow_web_demo_v1",
        "robot": robot,
        "dof": len(profile["actuators"]),
        "default_clip": (
            DEFAULT_CLIP if DEFAULT_CLIP in union else union[0]
        ),
        "main_clip_count": len(main_names),
        # These are filled after the motion jet is packed.
        "joint_names": [],
        "stride": 0,
        "control_fps": CONTROL_FPS,
        "categories": categories,
        "failures": failure_rows,
        "failure_group_pending": False,
        "failure_protocol": None,
        "workspace_evaluation": {
            "evaluated_clips": int(evaluation["evaluated_clips"]),
            "n_failed": int(evaluation["n_failed"]),
            "failure_rate": json_num(
                evaluation["n_failed"]
                / max(1, evaluation["evaluated_clips"]),
                6,
            ),
            "norm_return": json_num(evaluation["norm_return"], 6),
            "mean_body_position_rmse_m": json_num(
                evaluation["mean_body_position_rmse_m"],
                6,
            ),
            "evaluation_s": json_num(
                evaluation.get("evaluation_s", 0.0),
                2,
            ),
            "n_margin_over_0p8": int(
                evaluation.get("n_margin_over_0p8", 0),
            ),
            "n_margin_over_0p9": int(
                evaluation.get("n_margin_over_0p9", 0),
            ),
            "checkpoint_sha256": evaluation.get(
                "checkpoint_sha256",
            ),
        },
    }
    return demo, union


def compile_with_ground(path: Path):
    spec = mujoco.MjSpec.from_file(str(path))
    ground = spec.worldbody.add_geom()
    ground.name = "__web_ground__"
    ground.type = mujoco.mjtGeom.mjGEOM_PLANE
    ground.size = [100.0, 100.0, 0.01]
    ground.contype = 0
    ground.conaffinity = 0
    model = spec.compile()
    data = mujoco.MjData(model)
    return model, data


def root_and_body_subtree(model) -> tuple[int, set[int]]:
    free_bodies = [
        int(model.jnt_bodyid[j])
        for j in range(model.njnt)
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
    ]
    if not free_bodies:
        raise RuntimeError("Visual model has no free root joint")
    root = free_bodies[0]
    children = defaultdict(list)
    for body_id in range(1, model.nbody):
        children[int(model.body_parentid[body_id])].append(body_id)
    subtree = set()
    stack = [root]
    while stack:
        body_id = stack.pop()
        if body_id in subtree:
            continue
        subtree.add(body_id)
        stack.extend(children.get(body_id, ()))
    return root, subtree


def visual_geom_kind(model, geom_id: int) -> str | None:
    if int(model.geom_contype[geom_id]) != 0:
        return None
    if int(model.geom_conaffinity[geom_id]) != 0:
        return None
    if float(model.geom_rgba[geom_id, 3]) <= 0.02:
        return None
    return {
        int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
        int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
        int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
        int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
        int(mujoco.mjtGeom.mjGEOM_BOX): "box",
        int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
    }.get(int(model.geom_type[geom_id]))


def export_model(robot: str, profile: dict, out_dir: Path) -> dict:
    path = model_path(robot, profile)
    model, _ = compile_with_ground(path)
    root_body_id, subtree = root_and_body_subtree(model)

    bodies = []
    for body_id in sorted(subtree):
        bodies.append({
            "id": body_id,
            "name": model.body(body_id).name,
            "parent": int(model.body_parentid[body_id]),
            "pos": [
                json_num(x) for x in model.body_pos[body_id]
            ],
            "quat_wxyz": [
                json_num(x) for x in model.body_quat[body_id]
            ],
        })

    joints = []
    for joint_id in range(model.njnt):
        if int(model.jnt_type[joint_id]) != int(
            mujoco.mjtJoint.mjJNT_HINGE,
        ):
            continue
        body_id = int(model.jnt_bodyid[joint_id])
        if body_id not in subtree:
            continue
        qpos_adr = int(model.jnt_qposadr[joint_id])
        joints.append({
            "name": model.joint(joint_id).name,
            "body": body_id,
            "axis": [
                json_num(x) for x in model.jnt_axis[joint_id]
            ],
            "pos": [
                json_num(x) for x in model.jnt_pos[joint_id]
            ],
            "zero": json_num(model.qpos0[qpos_adr]),
        })

    visual_geoms = []
    for geom_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[geom_id])
        if body_id not in subtree:
            continue
        kind = visual_geom_kind(model, geom_id)
        if kind is not None:
            visual_geoms.append((geom_id, kind))

    mesh_ids = sorted({
        int(model.geom_dataid[geom_id])
        for geom_id, kind in visual_geoms
        if kind == "mesh"
    })
    compact_mesh = {
        mesh_id: index for index, mesh_id in enumerate(mesh_ids)
    }

    blob = bytearray()
    meshes = []
    for mesh_id in mesh_ids:
        vertex_adr = int(model.mesh_vertadr[mesh_id])
        vertex_count = int(model.mesh_vertnum[mesh_id])
        face_adr = int(model.mesh_faceadr[mesh_id])
        face_count = int(model.mesh_facenum[mesh_id])
        vertices = (
            model.mesh_vert[
                vertex_adr:vertex_adr + vertex_count
            ].astype("<f4")
        )
        faces = (
            model.mesh_face[
                face_adr:face_adr + face_count
            ].astype("<u4")
        )
        vert_offset = len(blob)
        blob += vertices.tobytes()
        face_offset = len(blob)
        blob += faces.tobytes()
        meshes.append({
            "name": model.mesh(mesh_id).name,
            "vert_offset": vert_offset,
            "vert_count": vertex_count,
            "face_offset": face_offset,
            "face_count": face_count,
        })

    geoms = []
    for geom_id, kind in visual_geoms:
        entry = {
            "body": int(model.geom_bodyid[geom_id]),
            "type": kind,
            "pos": [
                json_num(x) for x in model.geom_pos[geom_id]
            ],
            "quat_wxyz": [
                json_num(x) for x in model.geom_quat[geom_id]
            ],
            "rgba": [
                json_num(x, 4) for x in model.geom_rgba[geom_id]
            ],
        }
        if kind == "mesh":
            entry["mesh"] = compact_mesh[
                int(model.geom_dataid[geom_id])
            ]
        entry["size"] = [
            json_num(x) for x in model.geom_size[geom_id]
        ]
        geoms.append(entry)

    model_meta = {
        "format": "unimimicnow_visual_assets_v1",
        "robot": robot,
        "source": profile["source"],
        "root_body_id": root_body_id,
        "root_body": model.body(root_body_id).name,
        "bodies": bodies,
        "joints": joints,
        "meshes": meshes,
        "geoms": geoms,
    }
    robot_dir = out_dir / "models" / robot
    robot_dir.mkdir(parents=True, exist_ok=True)
    (robot_dir / "model.json").write_text(
        json.dumps(model_meta, separators=(",", ":")) + "\n",
    )
    (robot_dir / "model.bin").write_bytes(blob)
    print(
        f"{robot}: model bodies={len(bodies)} joints={len(joints)} "
        f"meshes={len(meshes)} geoms={len(geoms)} "
        f"bytes={len(blob):,}",
        flush=True,
    )
    return {
        "model_meta": model_meta,
        "root_body_id": root_body_id,
        "subtree": subtree,
        "blob_bytes": len(blob),
    }


def load_store(path: Path):
    library = json.loads((path / "library.json").read_text())
    states = np.load(path / "states.npy", mmap_mode="r")
    by_name = {
        clip["name"]: clip for clip in library["motions"]
    }
    return library, states, by_name


def retarget_mapping(profile: dict) -> list[dict]:
    slot_to_q1 = {
        int(slot): q1_index
        for q1_index, slot in enumerate(Q1_SLOT_MAP)
    }
    mapping = []
    for item in profile["actuators"]:
        joint_name = item["joint_name"]
        slot = int(item.get("canonical_slot", -1))
        sign = float(item.get("sign", 1.0))
        default = float(item.get("default", 0.0))
        source_index = (
            slot_to_q1.get(slot)
            if item.get("control_mode") != "effort"
            else None
        )
        if source_index is None:
            source_index = -1
            sign = 0.0
            offset = default
        else:
            offset = default - sign * float(Q1_DEFAULT[source_index])
        mapping.append({
            "joint_name": joint_name,
            "source_index": source_index,
            "sign": sign,
            "offset": offset,
        })
    return mapping


def motion_frame_arrays(robot: str, profile: dict):
    if robot in MOTION_SOURCE:
        mode, store_path = MOTION_SOURCE[robot]
        library, states, clips = load_store(store_path)
        if mode == "q1":
            joint_names = list(library["joint_names"])
        elif mode in ("h1", "t1", "g1"):
            # The store's q columns follow the same order as the profile
            # actuators.  Use the profile's MJCF joint names so aliases such
            # as H1's `torso_1` store joint map to the model's `torso`.
            joint_names = [
                item["joint_name"]
                for item in profile["actuators"]
            ]
        else:
            raise AssertionError(mode)

        def pack(robot_name, motion, raw):
            n_joints = len(joint_names)
            packed = np.empty((len(raw), 7 + n_joints), dtype="<f4")
            packed[:, 0:3] = raw[:, 0:3]
            matrices = raw[:, 3:12].reshape(-1, 3, 3).astype(np.float64)
            if mode == "t1":
                matrices = matrices @ T1_ROOT_FRAME_ROTATION
            packed[:, 3:7] = Rotation.from_matrix(
                matrices,
            ).as_quat().astype("<f4")
            packed[:, 7:7 + n_joints] = raw[:, 18:18 + n_joints]
            return packed

        return {
            "mode": mode,
            "library": library,
            "states": states,
            "clips": clips,
            "joint_names": joint_names,
            "pack": pack,
        }

    library, states, clips = load_store(Q1_STORE)
    mapping = retarget_mapping(profile)
    joint_names = [item["joint_name"] for item in mapping]
    scale = float(profile["root_height"]) / Q1_HOME_HEIGHT
    min_root = 0.12 * scale

    def pack(robot_name, motion, raw):
        n = len(raw)
        n_joints = len(mapping)
        packed = np.empty((n, 7 + n_joints), dtype="<f4")
        packed[:, 0:2] = raw[:, 0:2] * scale
        packed[:, 2] = np.maximum(
            float(profile["root_height"])
            + (raw[:, 2] - Q1_HOME_HEIGHT) * scale,
            min_root,
        )
        matrices = raw[:, 3:12].reshape(-1, 3, 3)
        packed[:, 3:7] = Rotation.from_matrix(
            matrices,
        ).as_quat().astype("<f4")
        source_q = raw[:, 18:40]
        for target_index, item in enumerate(mapping):
            source_index = item["source_index"]
            if source_index < 0:
                packed[:, 7 + target_index] = item["offset"]
            else:
                packed[:, 7 + target_index] = (
                    item["offset"]
                    + item["sign"] * source_q[:, source_index]
                )
        return packed

    return {
        "mode": "retarget_from_q1",
        "library": library,
        "states": states,
        "clips": clips,
        "joint_names": joint_names,
        "pack": pack,
    }


def compute_lifts(
    packed_without_lift: np.ndarray,
    joint_names: list[str],
    model,
    data,
    visual_geom_ids: list[int],
) -> np.ndarray:
    n, stride_minus_lift = packed_without_lift.shape
    qpos_all = np.broadcast_to(
        model.qpos0,
        (n, model.nq),
    ).copy()
    free_joint = next(
        j for j in range(model.njnt)
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
    )
    free_adr = int(model.jnt_qposadr[free_joint])
    qpos_all[:, free_adr:free_adr + 3] = packed_without_lift[:, 0:3]
    xu = packed_without_lift[:, 3:7]
    qpos_all[:, free_adr + 3:free_adr + 7] = np.stack(
        (xu[:, 3], xu[:, 0], xu[:, 1], xu[:, 2]),
        axis=-1,
    )
    name_to_qpos = {
        model.joint(j).name: int(model.jnt_qposadr[j])
        for j in range(model.njnt)
        if int(model.jnt_type[j]) == int(
            mujoco.mjtJoint.mjJNT_HINGE,
        )
    }
    for joint_index, joint_name in enumerate(joint_names):
        qpos_adr = name_to_qpos.get(joint_name)
        if qpos_adr is None:
            raise RuntimeError(
                f"Motion joint {joint_name!r} is absent from visual model",
            )
        qpos_all[:, qpos_adr] = (
            packed_without_lift[:, 7 + joint_index]
        )
    ground_id = model.geom("__web_ground__").id
    lifts = np.zeros(n, dtype="<f4")
    for frame in range(n):
        data.qpos[:] = qpos_all[frame]
        mujoco.mj_kinematics(model, data)
        min_dist = 10.0
        for geom_id in visual_geom_ids:
            dist = mujoco.mj_geomDistance(
                model,
                data,
                geom_id,
                ground_id,
                10.0,
                None,
            )
            if dist < min_dist:
                min_dist = dist
        lifts[frame] = max(
            0.0,
            GROUND_CLEARANCE_EPS_M - min_dist,
        )
    return lifts


def export_motion(
    robot: str,
    profile: dict,
    clip_names: list[str],
    demo: dict,
    model_info: dict,
    out_dir: Path,
) -> tuple[int, int]:
    source = motion_frame_arrays(robot, profile)
    visual_model, visual_data = compile_with_ground(
        model_path(robot, profile),
    )
    ground_id = visual_model.geom("__web_ground__").id
    subtree = model_info["subtree"]
    visual_geom_ids = []
    for geom_id in range(visual_model.ngeom):
        if geom_id == ground_id:
            continue
        if int(visual_model.geom_bodyid[geom_id]) not in subtree:
            continue
        if visual_geom_kind(visual_model, geom_id) is not None:
            visual_geom_ids.append(geom_id)

    joint_names = source["joint_names"]
    clips = source["clips"]
    states = source["states"]
    packed_clips = []
    offsets = {}
    blob = bytearray()
    total_frames = 0
    started = time.time()
    for clip_index, name in enumerate(clip_names):
        motion = clips.get(name)
        if motion is None:
            raise RuntimeError(
                f"{robot}: motion {name!r} absent from source store",
            )
        start = int(motion["start"])
        stop = int(motion["end_inclusive"]) + 1
        raw = np.asarray(states[start:stop], dtype=np.float32)
        packed = source["pack"](robot, motion, raw)
        lifts = compute_lifts(
            packed,
            joint_names,
            visual_model,
            visual_data,
            visual_geom_ids,
        )
        with_lift = np.empty(
            (len(raw), packed.shape[1] + 1),
            dtype="<f4",
        )
        with_lift[:, :-1] = packed
        with_lift[:, -1] = lifts
        offsets[name] = {
            "frame_offset": len(blob) // (with_lift.shape[1] * 4),
            "frames": len(with_lift),
        }
        blob += with_lift.tobytes()
        total_frames += len(with_lift)
        packed_clips.append(name)
        if (clip_index + 1) % 25 == 0 or clip_index + 1 == len(clip_names):
            print(
                f"{robot}: motion {clip_index + 1}/{len(clip_names)} "
                f"clips, {total_frames:,} frames "
                f"({time.time() - started:.1f}s)",
                flush=True,
            )

    stride = 8 + len(joint_names)
    for category in demo["categories"]:
        for clip in category["clips"]:
            clip.update(offsets[clip["name"]])
            clip["stride"] = stride
            clip["frames"] = offsets[clip["name"]]["frames"]
            clip["duration"] = round(
                offsets[clip["name"]]["frames"] / CONTROL_FPS,
                2,
            )
    for clip in demo["failures"]:
        clip.update(offsets[clip["name"]])
        clip["stride"] = stride
        clip["frames"] = offsets[clip["name"]]["frames"]
        clip["duration"] = round(
            offsets[clip["name"]]["frames"] / CONTROL_FPS,
            2,
        )
    demo["joint_names"] = joint_names
    demo["stride"] = stride
    demo["motion_source"] = source["mode"]
    demo["library_motion_count"] = int(
        source["library"]["motion_count"],
    )
    demo["ground_clearance_epsilon_m"] = (
        GROUND_CLEARANCE_EPS_M
    )
    robot_dir = out_dir / "motions" / robot
    robot_dir.mkdir(parents=True, exist_ok=True)
    (robot_dir / "motion.bin").write_bytes(blob)
    (robot_dir / "demo.json").write_text(
        json.dumps(demo, ensure_ascii=False, separators=(",", ":"))
        + "\n",
    )
    print(
        f"{robot}: saved {len(packed_clips)} clips / "
        f"{total_frames:,} frames, {len(blob):,} bytes",
        flush=True,
    )
    return total_frames, len(blob)


def load_profiles() -> dict[str, dict]:
    data = json.loads(
        (ROOT / "data/mimicnow_profiles.json").read_text(),
    )
    return {robot["name"]: robot for robot in data["robots"]}


def robot_statuses(ready: set[str]) -> dict[str, dict]:
    status = {}
    for name in ROBOT_NAMES:
        if name in ready:
            status[name] = {
                "status": "ready",
                "status_label": "已评测",
                "selectable": True,
            }
        elif name == "pal_talos":
            status[name] = {
                "status": "retry",
                "status_label": "待重新训练",
                "selectable": False,
            }
        elif name == "toddlerbot_2xc":
            status[name] = {
                "status": "training",
                "status_label": "训练中",
                "selectable": False,
            }
        else:
            status[name] = {
                "status": "pending",
                "status_label": "待训练",
                "selectable": False,
            }
    return status


def source_url(robot: str, profile: dict) -> str:
    if str(profile.get("source", "")).startswith("https://"):
        return str(profile["source"])
    if robot == "qyro_q1":
        return (
            "https://github.com/QyroTech/qyro-q1-urdf"
        )
    if robot == "qyro_t1_pro":
        return (
            "https://github.com/QyroTech/qyro-t1-urdf"
        )
    source = profile["source"]
    prefix = "google-deepmind/mujoco_menagerie/"
    if source.startswith(prefix):
        model = source.removeprefix(prefix)
        return (
            "https://github.com/google-deepmind/"
            f"mujoco_menagerie/tree/main/{model}"
        )
    return "https://github.com/google-deepmind/mujoco_menagerie"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "docs/assets/viewer"),
        type=Path,
    )
    parser.add_argument(
        "--robots",
        nargs="+",
        choices=ROBOT_NAMES,
        default=list(TRAINED_ROBOTS),
    )
    parser.add_argument(
        "--catalog",
        default=str(Q1_STYLE_CATALOG),
        type=Path,
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Keep already exported model/motion files for incremental runs.",
    )
    args = parser.parse_args()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    profiles = load_profiles()
    catalog = load_catalog(args.catalog.resolve())
    ready = set(args.robots)

    print(
        f"Exporting {len(args.robots)} robots to {out_dir}",
        flush=True,
    )
    robot_payloads = {}
    global_clip_names = []
    for robot in args.robots:
        profile = profiles[robot]
        eval_path = evaluation_path(robot)
        if not eval_path.exists():
            raise FileNotFoundError(eval_path)
        evaluation = json.loads(eval_path.read_text())
        demo, union = prepare_robot_demo(
            robot,
            profile,
            catalog,
            evaluation,
        )
        model_info = export_model(robot, profile, out_dir)
        total_frames, motion_bytes = export_motion(
            robot,
            profile,
            union,
            demo,
            model_info,
            out_dir,
        )
        summary = json.loads(
            summary_path(robot).read_text(),
        ) if summary_path(robot).exists() else {
            "robot": robot,
            "iterations": 5100,
            "environment_steps": 55_356_480,
            "evaluated_clips": int(evaluation["evaluated_clips"]),
            "n_failed": int(evaluation["n_failed"]),
            "norm_return": float(evaluation["norm_return"]),
            "mean_body_position_rmse_m": float(
                evaluation["mean_body_position_rmse_m"],
            ),
        }
        weight_url = WEIGHT_URLS.get(
            robot,
            "https://github.com/DYHAI/Uni-MimicNow-Community/"
            f"blob/main/weights/{robot}_mimicnow_5100.pt",
        )
        status_label = "已评测"
        robot_payloads[robot] = {
            "name": robot,
            "id": int(profile["id"]),
            "display_name": DISPLAY_NAMES[robot],
            "group": VENDOR_NAMES[robot],
            "status": "ready",
            "status_label": status_label,
            "selectable": True,
            "source": profile["source"],
            "source_url": source_url(robot, profile),
            "license": profile["license"],
            "height_m": json_num(profile["root_height"], 4),
            "mass_kg": json_num(profile["mass"], 3),
            "active_dofs": len(profile["actuators"]),
            "image": f"robots/{robot}.png",
            "weight_url": weight_url,
            "summary": {
                "iterations": int(summary.get("iterations", 5100)),
                "environment_steps": int(
                    summary.get("environment_steps", 55_356_480),
                ),
                "evaluated_clips": int(
                    summary.get(
                        "evaluated_clips",
                        evaluation["evaluated_clips"],
                    ),
                ),
                "n_failed": int(summary["n_failed"]),
                "failure_rate": json_num(
                    int(summary["n_failed"])
                    / max(1, int(summary["evaluated_clips"])),
                    6,
                ),
                "norm_return": json_num(
                    summary["norm_return"],
                    6,
                ),
                "mean_body_position_rmse_m": json_num(
                    summary["mean_body_position_rmse_m"],
                    6,
                ),
                "n_margin_over_0p8": int(
                    summary.get("n_margin_over_0p8", 0),
                ),
                "n_margin_over_0p9": int(
                    summary.get("n_margin_over_0p9", 0),
                ),
            },
            "model_json": f"models/{robot}/model.json",
            "model_bin": f"models/{robot}/model.bin",
            "demo_json": f"motions/{robot}/demo.json",
            "motion_bin": f"motions/{robot}/motion.bin",
            "model_bytes": int(model_info["blob_bytes"]),
            "motion_bytes": int(motion_bytes),
            "motion_frames": int(total_frames),
            "main_clip_count": 200,
        }
        robot_payloads[robot]["status_label"] = status_label
        global_clip_names.extend(union)
    global_clip_names = list(dict.fromkeys(global_clip_names))

    # Per-clip cross-robot comparison data.  Only the clip union exposed by the
    # site is retained, so this stays compact despite full evaluations being
    # about 40 MB per robot.
    clip_eval = {name: {} for name in global_clip_names}
    for robot in args.robots:
        evaluation = json.loads(
            evaluation_path(robot).read_text(),
        )
        per_clip = evaluation.get("per_clip_precise", {})
        for name in global_clip_names:
            rec = eval_record(per_clip.get(name))
            if rec is not None:
                clip_eval[name][robot] = rec
        print(f"{robot}: comparison records indexed", flush=True)

    statuses = robot_statuses(ready)
    payload = {
        "format": "unimimicnow_web_viewer_v1",
        "title": "Uni-MimicNow Community",
        "repo_url": (
            "https://github.com/DYHAI/Uni-MimicNow-Community"
        ),
        "site_url": (
            "https://dyhai.github.io/Uni-MimicNow-Community/"
        ),
        "default_robot": (
            "unitree_g1" if "unitree_g1" in ready else args.robots[0]
        ),
        "default_clip": DEFAULT_CLIP,
        "robot_order": list(DISPLAY_ROBOT_ORDER),
        "robots": {
            name: {
                **statuses[name],
                "name": name,
                "display_name": DISPLAY_NAMES[name],
                "group": VENDOR_NAMES[name],
                "image": f"robots/{name}.png",
                **(
                    robot_payloads[name]
                    if name in robot_payloads else {}
                ),
            }
            for name in ROBOT_NAMES
        },
        "clip_eval": clip_eval,
    }
    (out_dir / "data.js").write_text(
        "window.UNI_MIMICNOW_VIEWER = "
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        + ";\n"
    )
    print(out_dir / "data.js", flush=True)


if __name__ == "__main__":
    main()
