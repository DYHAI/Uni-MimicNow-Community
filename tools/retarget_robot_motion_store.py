#!/usr/bin/env python3
"""Create a per-robot MimicNow motion store from the 62-column Q1 BONES-SEED store."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metarobot.canonical import (  # noqa: E402
    Q1_DEFAULT,
    Q1_HOME_HEIGHT,
    Q1_JOINT_NAMES,
    Q1_SLOT_MAP,
)

SIMPLIFIED_ROBOTS = {
    "pal_talos",
    "toddlerbot_2xc",
    "toddlerbot_2xm",
}


def _usd_joint_name(robot, joint):
    if robot == "unitree_h1" and joint == "torso":
        return "torso_1"
    if robot == "booster_t1" and joint == "Waist":
        return "Waist_1"
    return joint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", required=True)
    p.add_argument(
        "--source",
        default="/home/ding/main/Program/Q1-MimicNow-Community/data/bones_seed/q1_50hz",
    )
    default_profiles = ROOT / "data/mimicnow_profiles.json"
    if not default_profiles.exists():
        default_profiles = ROOT / "data/profiles.json"
    p.add_argument("--profiles", default=str(default_profiles))
    p.add_argument(
        "--asset-checks",
        default=str(ROOT / "results/asset_checks.json"),
    )
    p.add_argument("--output", required=True)
    args = p.parse_args()

    profiles = json.loads(Path(args.profiles).read_text())["robots"]
    profile = next(p for p in profiles if p["name"] == args.robot)
    if "usd_joint_order" in profile:
        usd_joints = list(profile["usd_joint_order"])
    else:
        checks = json.loads(Path(args.asset_checks).read_text())
        usd_joints = list(checks[args.robot]["joints"])
    simplified = args.robot in SIMPLIFIED_ROBOTS
    if simplified:
        active = {
            item["joint_name"]
            for item in profile["actuators"]
        }
        usd_joints = [
            name for name in usd_joints
            if name in active
        ]
        if len(usd_joints) != 30:
            raise RuntimeError(
                f"{args.robot}: expected 30 active joints, "
                f"found {len(usd_joints)}",
            )

    source = Path(args.source)
    source_library = json.loads((source / "library.json").read_text())
    source_states = np.load(source / "states.npy", mmap_mode="r")
    if source_states.shape[1] != 62:
        raise ValueError("Expected the 62-column Q1 motion store")
    frames = source_states.shape[0]

    slot_to_q1 = {
        int(slot): q1_idx
        for q1_idx, slot in enumerate(Q1_SLOT_MAP)
    }
    item_by_usd = {
        _usd_joint_name(args.robot, item["joint_name"]): item
        for item in profile["actuators"]
    }

    model = mujoco.MjModel.from_xml_path(profile["model_path"])
    qpos0 = model.key_qpos[0].copy() if model.nkey else model.qpos0.copy()
    alias = {"torso_1": "torso", "Waist_1": "Waist"}
    source_index = np.full(len(usd_joints), -1, dtype=np.int64)
    sign = np.ones(len(usd_joints), dtype=np.float32)
    offset = np.zeros(len(usd_joints), dtype=np.float32)
    for j, usd_name in enumerate(usd_joints):
        item = item_by_usd.get(usd_name)
        if item is None or item.get("control_mode") == "effort":
            jid = model.joint(alias.get(usd_name, usd_name)).id
            offset[j] = float(qpos0[model.jnt_qposadr[jid]])
            sign[j] = 0.0
            continue
        slot = int(item["canonical_slot"])
        if slot not in slot_to_q1:
            offset[j] = float(item["default"])
            sign[j] = 0.0
            continue
        source_index[j] = slot_to_q1[slot]
        sign[j] = float(item["sign"])
        offset[j] = (
            float(item["default"])
            - sign[j] * Q1_DEFAULT[source_index[j]]
        )

    n_joints = len(usd_joints)
    width = 18 + 2 * n_joints
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    target = np.lib.format.open_memmap(
        output / "states.npy",
        mode="w+",
        dtype=np.float32,
        shape=(frames, width),
    )
    height_scale = float(profile["root_height"]) / Q1_HOME_HEIGHT
    min_root = 0.12 * height_scale
    started = time.time()
    chunk = 1 << 18
    for start in range(0, frames, chunk):
        stop = min(start + chunk, frames)
        src = np.array(source_states[start:stop], dtype=np.float32)
        dst = np.empty((stop - start, width), dtype=np.float32)
        dst[:, 0:2] = src[:, 0:2] * height_scale
        dst[:, 2] = np.maximum(
            float(profile["root_height"])
            + (src[:, 2] - Q1_HOME_HEIGHT) * height_scale,
            min_root,
        )
        dst[:, 3:18] = src[:, 3:18]
        dst[:, 12:15] *= height_scale
        q = np.broadcast_to(offset, (stop - start, n_joints)).copy()
        qd = np.zeros_like(q)
        for j, src_j in enumerate(source_index):
            if src_j >= 0:
                q[:, j] += sign[j] * src[:, 18 + src_j]
                qd[:, j] = sign[j] * src[:, 40 + src_j]
        dst[:, 18:18 + n_joints] = q
        dst[:, 18 + n_joints:] = qd
        target[start:stop] = dst
        if (start // chunk) % 40 == 0:
            print(
                f"{args.robot}: {stop:,}/{frames:,} frames "
                f"({time.time() - started:.1f}s)",
                flush=True,
            )
    target.flush()
    del target

    library = {
        k: v for k, v in source_library.items()
        if k not in ("states_sha256", "retarget")
    }
    library.update({
        "robot": args.robot,
        "joint_names": usd_joints,
        "num_frames": int(frames),
        "state_width": int(width),
        "dtype": "float32",
        "retarget": {
            "method": (
                "deterministic Q1 BONES-SEED canonical-slot mapping; "
                + (
                    "14 passive/mimic joints removed from the simplified "
                    "30-DOF physics variant"
                    if simplified else
                    "unmapped and passive joints held at the robot default"
                )
            ),
            "simplified_passive_removed": simplified,
            "height_scale": height_scale,
            "q1_home_height": Q1_HOME_HEIGHT,
            "target_home_height": float(profile["root_height"]),
            "min_root_height": min_root,
        },
    })
    (output / "library.json").write_text(
        json.dumps(library, separators=(",", ":")) + "\n",
    )
    print(
        f"saved {output}: {frames:,} frames, width {width}, "
        f"{time.time() - started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
