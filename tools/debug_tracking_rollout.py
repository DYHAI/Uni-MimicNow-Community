#!/usr/bin/env python3
"""Roll out one reference clip in the native tracking simulator."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", required=True)
    parser.add_argument("--motion-dir", required=True)
    parser.add_argument("--clip", type=int, default=0)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument(
        "--action",
        choices=("reference_pd", "zero"),
        default="reference_pd",
    )
    args = parser.parse_args()

    os.environ["MIMICNOW_ROBOT"] = args.robot
    os.environ.setdefault("MIMICNOW_NCONMAX", "256")
    os.environ.setdefault("MIMICNOW_NJMAX", "1024")
    if args.robot == "pal_talos":
        os.environ.setdefault("MIMICNOW_SOLVER_ITERS", "1000")
        os.environ.setdefault("MIMICNOW_LS_ITERS", "200")

    import torch
    from isaaclab.app import launch_simulation

    from mimicnow.action_prior import ReferenceActionPrior
    from mimicnow.compact_motion import CompactMotionLib
    from mimicnow.env import TrackingSim, make_sim
    from mimicnow.kinematics import RobotKinematics
    from mimicnow.mdp import MDP
    from mimicnow.robot import (
        NUM_JOINTS,
        default_joint_pos_list,
    )
    from mimicnow.start_state import install

    dev = "cuda:0"
    kin = RobotKinematics(dev)
    motion = CompactMotionLib(
        args.motion_dir,
        kin,
        dev,
        reserve_gib=0.2,
    )
    mdp = MDP(
        kin,
        motion,
        torch.tensor(default_joint_pos_list(), device=dev),
    )
    sim_cfg = make_sim(dev)
    prior = ReferenceActionPrior("reference_pd", 0.25).to(dev)
    clip = min(max(args.clip, 0), len(motion.names) - 1)
    env_id = torch.tensor([0], device=dev)
    start = motion.clip_start[clip:clip + 1].clone()
    end = int(motion.clip_end[clip])

    with launch_simulation(sim_cfg, {}), torch.no_grad():
        env = TrackingSim(
            sim_cfg,
            1,
            motion,
            mdp,
            eval_mode=True,
        )
        install(env, kin, 0.01)
        env.done_eval[:] = False
        env.failed_eval[:] = False
        env.reset(env_id, start)
        print(
            f"clip={motion.names[clip]} start={int(start[0])} "
            f"end={end} full_steps={end - int(start[0])}",
            flush=True,
        )
        for step in range(args.steps):
            goal = motion.goal(env.f, 10)
            if args.action == "reference_pd":
                action = prior(
                    torch.zeros(
                        1,
                        NUM_JOINTS,
                        device=dev,
                    ),
                    goal,
                )
            else:
                action = torch.zeros(1, NUM_JOINTS, device=dev)
            out = env.step(action)
            S1 = env.state()
            f = env.f.clamp_max(end)
            root_z = float(S1[0][0, 2])
            tilt = float(
                (motion.root_R[f, 2, 2] - S1[1][0, 2, 2]).abs(),
            )
            z_error = float(
                (motion.root_p[f, 2] - root_z).abs(),
            )
            if step % 10 == 0 or bool(out["done"][0]):
                print(
                    f"{step + 1:4d} f={int(f[0])} "
                    f"r={float(out['r'][0]):+.4f} "
                    f"root_z={root_z:.3f} "
                    f"z_err={z_error:.3f} "
                    f"tilt_err={tilt:.3f} "
                    f"term={bool(out['term'][0])} "
                    f"done={bool(out['done'][0])}",
                    flush=True,
                )
            if bool(out["done"][0]):
                break


if __name__ == "__main__":
    main()
