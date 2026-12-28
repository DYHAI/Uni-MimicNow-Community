#!/usr/bin/env python3
"""Build the static data file consumed by the Uni-MimicNow RL website."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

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
}
GROUPS = {
    "qyro": "启元机器人",
    "menagerie": "MuJoCo Menagerie",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--profiles",
        default=str(ROOT / "data/profiles.json"),
    )
    p.add_argument(
        "--eval",
        default=str(
            ROOT / "results/unimimicnow_rl_13robot_eval.json",
        ),
    )
    p.add_argument(
        "--summary",
        default=str(
            ROOT
            / "runs/unimimicnow_rl_13robot_final/summary.json"
        ),
    )
    p.add_argument(
        "--output",
        default=str(ROOT / "docs/rl_data.js"),
    )
    args = p.parse_args()

    profiles = json.loads(
        Path(args.profiles).read_text(),
    )["robots"]
    evaluation = json.loads(Path(args.eval).read_text())
    summary = json.loads(Path(args.summary).read_text())
    args_path = Path(args.summary).with_name("args.json")
    train_args = (
        json.loads(args_path.read_text())
        if args_path.exists() else {}
    )

    robots = {}
    for profile in profiles:
        name = profile["name"]
        metrics = {
            policy: evaluation["results"][policy][name]
            for policy in ("warm_start", "live", "ema")
        }
        robots[name] = {
            "id": profile["id"],
            "name": name,
            "display_name": DISPLAY_NAMES[name],
            "group": (
                GROUPS["qyro"]
                if name.startswith("qyro_")
                else GROUPS["menagerie"]
            ),
            "source": profile["source"],
            "license": profile["license"],
            "height_m": profile["root_height"],
            "mass_kg": profile["mass"],
            "active_dofs": sum(profile["action_mask"]),
            "joint_mask": profile["joint_mask"],
            "action_mask": profile["action_mask"],
            "metrics": metrics,
            "return_delta": (
                metrics["live"]["normalized_return"]
                - metrics["warm_start"]["normalized_return"]
            ),
        }

    policies = ("warm_start", "live", "ema")
    aggregates = {}
    for policy in policies:
        rows = [
            robot["metrics"][policy] for robot in robots.values()
        ]
        aggregates[policy] = {
            "normalized_return": sum(
                x["normalized_return"] for x in rows
            ) / len(rows),
            "failure_rate": sum(
                x["failure_rate"] for x in rows
            ) / len(rows),
            "survival_rate": sum(
                x["survival_rate"] for x in rows
            ) / len(rows),
            "mean_survival_fraction": sum(
                x["mean_survival_fraction"] for x in rows
            ) / len(rows),
        }

    baseline = aggregates["warm_start"]["normalized_return"]
    live = aggregates["live"]["normalized_return"]
    payload = {
        "title": "Uni-MimicNow-Community",
        "repo_url": "https://github.com/DYHAI/Uni-MimicNow-Community",
        "site_url": "https://dyhai.github.io/Uni-MimicNow-Community/",
        "weights": {
            "live": {
                "name": "RL live policy",
                "file": "weights/unimimicnow_rl_policy.pt",
                "url": "https://github.com/DYHAI/Uni-MimicNow-Community/blob/main/weights/unimimicnow_rl_policy.pt",
            },
            "ema": {
                "name": "RL EMA policy",
                "file": "weights/unimimicnow_rl_ema_policy.pt",
                "url": "https://github.com/DYHAI/Uni-MimicNow-Community/blob/main/weights/unimimicnow_rl_ema_policy.pt",
            },
            "full": {
                "name": "Full RL checkpoint",
                "file": "weights/unimimicnow_rl_full.pt",
                "url": "https://github.com/DYHAI/Uni-MimicNow-Community/blob/main/weights/unimimicnow_rl_full.pt",
            },
            "onnx": {
                "name": "ONNX policy",
                "file": "weights/unimimicnow_rl_policy.onnx",
                "url": "https://github.com/DYHAI/Uni-MimicNow-Community/blob/main/weights/unimimicnow_rl_policy.onnx",
            },
        },
        "training": {
            "iterations": summary["iterations"],
            "vector_steps": summary["vector_steps"],
            "environment_steps": summary["environment_steps"],
            "wall_seconds": summary["wall_seconds"],
            "robot_blocks": summary["complete_robot_blocks"],
            "num_envs": train_args.get("num_envs"),
            "block_iters": train_args.get("block_iters"),
            "vector_steps_per_iter": train_args.get(
                "vector_steps",
            ),
            "wm_batch": train_args.get("wm_batch"),
            "wm_length": train_args.get("wm_length"),
            "actor_horizon": train_args.get("actor_horizon"),
        },
        "evaluation": {
            "held_out_clips_per_robot": evaluation[
                "held_out_clip_count"
            ],
            "total_held_out_clips": (
                evaluation["held_out_clip_count"] * len(robots)
            ),
            "aggregates": aggregates,
            "live_return_improvement": live / baseline - 1.0,
            "live_survival_fraction_improvement": (
                aggregates["live"]["mean_survival_fraction"]
                / aggregates["warm_start"][
                    "mean_survival_fraction"
                ]
                - 1.0
            ),
        },
        "robots": robots,
        "robot_order": [p["name"] for p in profiles],
        "plots": {
            "training": "rl_training_curve.png",
            "evaluation": "rl_per_robot_eval.png",
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "window.UNIMIMICNOW_RL_DATA = "
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + ";\n"
    )
    print(output)


if __name__ == "__main__":
    main()
