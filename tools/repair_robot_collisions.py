#!/usr/bin/env python3
"""Build USD variants whose MuJoCo collision class is enabled.

The upstream Apptronik Apollo MJCF deliberately leaves its collision default
class at ``contype=0, conaffinity=0``.  The USD converter therefore imports
the robot without active collision shapes, so the simulated robot falls
through the ground without any contact force.  This tool keeps the upstream
asset untouched and converts a temporary copy with the collision class
enabled.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import mujoco
from pxr import Usd, UsdPhysics

from simplify_passive_models import bake_negative_mesh_scales


ROOT = Path(__file__).resolve().parents[1]
ROBOTS = ("apptronik_apollo",)


def enabled_collision_count(path: Path) -> tuple[int, int]:
    stage = Usd.Stage.Open(str(path))
    prim_count = 0
    enabled = 0
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        prim_count += 1
        attr = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr()
        if attr and bool(attr.Get()):
            enabled += 1
    return enabled, prim_count


def repair(robot: str, profile: dict, output_root: Path) -> Path:
    source = Path(profile["model_path"])
    if not source.exists():
        raise FileNotFoundError(source)
    with tempfile.TemporaryDirectory(prefix=f"repair-{robot}-") as tmp:
        tree = ET.parse(source)
        root = tree.getroot()
        compiler = root.find("compiler")
        if compiler is None:
            compiler = ET.SubElement(root, "compiler")
        meshdir = Path(compiler.attrib.get("meshdir", "."))
        resolved_meshdir = (
            meshdir
            if meshdir.is_absolute() else source.parent / meshdir
        ).resolve()
        compiler.set("meshdir", str(resolved_meshdir) + "/")

        collision = root.find(
            "./default/default[@class='collision']/geom",
        )
        if collision is None:
            raise RuntimeError(
                f"{robot}: collision default class not found",
            )
        collision.set("contype", "1")
        collision.set("conaffinity", "1")
        collision.set("group", "3")
        collision.set("condim", "3")

        xml_path = Path(tmp) / f"{robot}.xml"
        ET.indent(tree, space="  ")
        tree.write(xml_path, encoding="utf-8", xml_declaration=True)
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        mjcf_enabled = int(
            (
                (model.geom_contype != 0)
                | (model.geom_conaffinity != 0)
            ).sum()
        )
        if mjcf_enabled == 0:
            raise RuntimeError(
                f"{robot}: repaired MJCF still has no active collisions",
            )

        target = output_root / robot
        if target.exists():
            resolved = target.resolve()
            allowed = output_root.resolve()
            if resolved.parent != allowed:
                raise RuntimeError(
                    f"Refusing to replace unexpected path {resolved}",
                )
            shutil.rmtree(resolved)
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
                f"Collision-enabled variant of {robot}",
            ],
            check=True,
        )
        primary = target / f"{robot}.usda"
        if not primary.exists():
            candidates = sorted(target.glob("*.usda"))
            if not candidates:
                raise FileNotFoundError(
                    f"{robot}: converter produced no .usda",
                )
            primary = candidates[0]
        baked = bake_negative_mesh_scales(primary)
        usd_enabled, usd_colliders = enabled_collision_count(primary)
        if usd_enabled == 0:
            raise RuntimeError(
                f"{robot}: USD contains {usd_colliders} colliders, "
                "none enabled",
            )
        metadata = {
            "source_model": str(source),
            "robot": robot,
            "mjcf_enabled_collision_geoms": mjcf_enabled,
            "usd_enabled_colliders": usd_enabled,
            "usd_total_colliders": usd_colliders,
            "baked_mirrored_meshes": baked,
            "reason": (
                "Upstream Apollo collision default has "
                "contype=0 and conaffinity=0."
            ),
        }
        (primary.parent / "collision_repair.json").write_text(
            json.dumps(metadata, indent=2) + "\n",
        )
        return primary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robots",
        nargs="+",
        choices=ROBOTS,
        default=list(ROBOTS),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "assets/usd_repaired",
    )
    args = parser.parse_args()
    profiles = {
        row["name"]: row
        for row in json.loads(
            (ROOT / "data/profiles.json").read_text(),
        )["robots"]
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    for robot in args.robots:
        primary = repair(robot, profiles[robot], args.output_root)
        print(primary.relative_to(ROOT))


if __name__ == "__main__":
    main()
