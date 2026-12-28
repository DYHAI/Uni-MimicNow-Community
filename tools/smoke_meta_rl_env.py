#!/usr/bin/env python3
"""Real-physics smoke test for one canonical robot profile."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isaaclab.app import launch_simulation  # noqa: E402
from metarobot.rl_env import MetaTrackingSim, make_meta_sim_cfg  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", default="unitree_g1")
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument(
        "--motion-dir",
        default="/home/ding/main/Program/Q1-MimicNow-Community/data/bones_seed/q1_50hz",
    )
    args = p.parse_args()
    profiles = json.loads((ROOT / "data/profiles.json").read_text())["robots"]
    profile = next(x for x in profiles if x["name"] == args.robot)
    sim_cfg = make_meta_sim_cfg("cuda:0")
    with launch_simulation(sim_cfg, {}), torch.no_grad():
        env = MetaTrackingSim(profile, args.motion_dir, args.envs, sim_cfg)
        action = torch.zeros(args.envs, 32, device="cuda:0")
        action[:, profile["action_mask"]] = 0.0
        for _ in range(args.steps):
            out = env.step(action)
        S = env.state()
        print(json.dumps({
            "robot": args.robot,
            "joints": env.robot.num_joints,
            "active": len(env.active_indices),
            "reward": out["reward"].tolist(),
            "done": out["done"].tolist(),
            "finite": bool(torch.isfinite(S[0]).all() and torch.isfinite(S[4]).all()),
            "root": S[0][0].tolist(),
        }))


if __name__ == "__main__":
    main()
