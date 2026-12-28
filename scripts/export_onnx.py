#!/usr/bin/env python3
"""Export the 13-robot conditioned masked policy to ONNX."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metarobot.model import GOAL_DIM, OBS_DIM, RobotConditionedPolicy  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default=str(ROOT / "weights/universal13_policy.pt"))
    p.add_argument("--output", default=str(ROOT / "weights/universal13_policy.onnx"))
    args = p.parse_args()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    a = ck["architecture"]
    model = RobotConditionedPolicy(
        num_robots=a["num_robots"], embedding_dim=a["embedding_dim"],
        hidden=tuple(a["hidden"]), encoder_hidden=tuple(a["encoder_hidden"]),
        latent_dim=a["latent_dim"],
    ).eval()
    model.load_state_dict(ck["model"])
    obs = torch.zeros(2, 10, OBS_DIM)
    goal = torch.zeros(2, GOAL_DIM)
    robot_ids = torch.tensor([0, 12], dtype=torch.long)
    joint_mask = torch.ones(2, 32)
    actuator_mask = torch.ones(2, 32)
    torch.onnx.export(
        model,
        (obs, goal, robot_ids, joint_mask, actuator_mask),
        args.output,
        input_names=["obs_hist", "goal", "robot_id", "joint_mask", "actuator_mask"],
        output_names=["masked_action"],
        dynamic_axes={
            "obs_hist": {0: "batch"}, "goal": {0: "batch"}, "robot_id": {0: "batch"},
            "joint_mask": {0: "batch"}, "actuator_mask": {0: "batch"}, "masked_action": {0: "batch"},
        },
        opset_version=18,
    )
    print(args.output)


if __name__ == "__main__":
    main()
