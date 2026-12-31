#!/usr/bin/env python3
"""Load all 26 converted USD assets in Isaac Newton and verify floating roots."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

USD_FILES = {
    "unitree_h1": "unitree_h1/h1.usda",
    "robotis_op3": "robotis_op3/robotis_op3.usda",
    "unitree_g1": "unitree_g1/g1_29dof_rev_1_0.usda",
    "pal_talos": "pal_talos/talos.usda",
    "booster_t1": "booster_t1/T1.usda",
    "toddlerbot_2xc": "toddlerbot_2xc/toddlerbot_2xc.usda",
    "pndbotics_adam_lite": "pndbotics_adam_lite/adam_lite.usda",
    "apptronik_apollo": "apptronik_apollo/apptronik_apollo.usda",
    "berkeley_humanoid": "berkeley_humanoid/berkeley_humanoid.usda",
    "fourier_n1": "fourier_n1/N1.usda",
    "toddlerbot_2xm": "toddlerbot_2xm/toddlerbot_2xm.usda",
    "qyro_q1": "qyro_q1/q1_v3.usda",
    "qyro_t1_pro": "qyro_t1_pro/QD1_T1-V2.usda",
    "agibot_a3": "agibot_a3/agibot_a3.usda",
    "agibot_a3_ultra": "agibot_a3_ultra/agibot_a3_ultra.usda",
    "agibot_x2_ultra": "agibot_x2_ultra/agibot_x2_ultra.usda",
    "agibot_x2_edu": "agibot_x2_edu/agibot_x2_edu.usda",
    "agibot_x1": "agibot_x1/agibot_x1.usda",
    "unitree_g1_plus": "unitree_g1_plus/unitree_g1_plus.usda",
    "unitree_h1_2": "unitree_h1_2/unitree_h1_2.usda",
    "unitree_h2": "unitree_h2/unitree_h2.usda",
    "unitree_h2_plus": "unitree_h2_plus/unitree_h2_plus.usda",
    "unitree_r1": "unitree_r1/unitree_r1.usda",
    "engineai_t800": "engineai_t800/engineai_t800.usda",
    "engineai_t800_pro": "engineai_t800_pro/engineai_t800_pro.usda",
    "engineai_pm01": "engineai_pm01/engineai_pm01.usda",
}
REPAIRED_USD_FILES = {
    "apptronik_apollo": (
        "usd_repaired/apptronik_apollo/apptronik_apollo.usda"
    ),
}


def check_one(robot_id, profile, usd_path):
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.app import launch_simulation
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationContext
    from isaaclab.utils import configclass, instantiate
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    joints = {}
    for item in profile["actuators"]:
        a, b = item["source_limit"]
        name = item["joint_name"]
        if robot_id == "unitree_h1" and name == "torso":
            name = "torso_1"
        if robot_id == "booster_t1" and name == "Waist":
            name = "Waist_1"
        joints[name] = float(
            min(max(item["default"], min(a, b)), max(a, b)),
        )

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
        robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(usd_path),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False, linear_damping=0.0, angular_damping=0.0,
                ),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=True),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, float(profile["root_height"])),
                rot=(0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5))
                if robot_id == "qyro_t1_pro" else (1.0, 0.0, 0.0, 0.0),
                joint_pos=joints,
            ),
            soft_joint_pos_limit_factor=0.95,
            actuators={},
        )

    cfg = sim_utils.SimulationCfg(
        dt=0.02, device="cuda:0",
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=600, nconmax=100, cone="pyramidal",
                integrator="implicitfast", use_mujoco_contacts=True,
            ),
            num_substeps=4, use_cuda_graph=False,
        ),
    )
    with launch_simulation(cfg, {}):
        sim = SimulationContext(cfg)
        scene = instantiate(SceneCfg(num_envs=1, env_spacing=0.0, replicate_physics=True))
        sim.reset()
        robot = scene["robot"]
        before = robot.data.root_link_pose_w.torch.clone()
        for _ in range(15):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(0.02)
        after = robot.data.root_link_pose_w.torch.clone()
        torch.cuda.synchronize()
        delta = float((after[0, :3] - before[0, :3]).abs().max())
        return {
            "joints": list(robot.joint_names),
            "num_joints": len(robot.joint_names),
            "root_delta_m": delta,
            "floating": delta > 1e-4,
        }


def main():
    default_profiles = ROOT / "data/mimicnow_profiles.json"
    if not default_profiles.exists():
        default_profiles = ROOT / "data/profiles.json"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profiles", default=str(default_profiles))
    p.add_argument("--output", default=str(ROOT / "results/asset_checks.json"))
    p.add_argument("--robots", nargs="*")
    args = p.parse_args()
    profiles = {x["name"]: x for x in json.loads(Path(args.profiles).read_text())["robots"]}
    results = {}
    selected = args.robots or list(USD_FILES)
    for robot_id in selected:
        try:
            relative = (
                f"usd/{USD_FILES[robot_id]}"
                if USD_FILES[robot_id].startswith(("agibot_",))
                else REPAIRED_USD_FILES.get(
                    robot_id,
                    f"usd/{USD_FILES[robot_id]}",
                )
            )
            result = check_one(
                robot_id,
                profiles[robot_id],
                ROOT / "assets" / relative,
            )
            results[robot_id] = result
            print(robot_id, json.dumps(result), flush=True)
        except Exception as exc:
            results[robot_id] = {"error": f"{type(exc).__name__}: {exc}"}
            print(robot_id, "ERROR", results[robot_id], flush=True)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    if not all("floating" in v and v["floating"] for v in results.values()):
        raise SystemExit("One or more robot assets failed floating-root validation")


if __name__ == "__main__":
    main()
