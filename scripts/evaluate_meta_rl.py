#!/usr/bin/env python3
"""Closed-loop held-out clip evaluation for Uni-MimicNow policy checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isaaclab.app import launch_simulation  # noqa: E402
from metarobot.canonical import ROBOT_NAMES  # noqa: E402
from metarobot.model import HISTORY, RobotConditionedPolicy  # noqa: E402
from metarobot.rl_env import MetaTrackingSim, make_meta_sim_cfg  # noqa: E402

MAX_STEP_REWARD = 0.08


def load_policy(path: str | Path, device) -> RobotConditionedPolicy:
    ck = torch.load(path, map_location=device, weights_only=False)
    if "policy_architecture" in ck:
        arch = ck["policy_architecture"]
        state = ck["policy"]
    else:
        arch = ck["architecture"]
        state = ck["model"]
    model = RobotConditionedPolicy(
        num_robots=arch["num_robots"],
        embedding_dim=arch["embedding_dim"],
        hidden=tuple(arch["hidden"]),
        encoder_hidden=tuple(arch["encoder_hidden"]),
        latent_dim=arch["latent_dim"],
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def evaluate_clips(policy, env, clip_ids, device):
    n = len(clip_ids)
    env.set_eval_mode()
    frames = env.motion.clip_start[clip_ids].to(device)
    env.reset(torch.arange(n, device=device), frames=frames)
    full_steps = env.motion.clip_end[clip_ids] - frames
    active = torch.ones(n, dtype=torch.bool, device=device)
    terminated_early = torch.zeros(n, dtype=torch.bool, device=device)
    running_return = torch.zeros(n, device=device)
    lived_steps = torch.zeros(n, dtype=torch.long, device=device)
    history = None
    max_steps = int(full_steps.max().item())

    for _ in range(max_steps):
        if not bool(active.any()):
            break
        S = env.state()
        f = env.f
        fresh = env.ep_step == 0
        obs = env.obs(S, env.a_prev, f)
        if history is None:
            history = obs[:, None].expand(-1, HISTORY, -1).clone()
        else:
            repeated = obs[:, None].expand(-1, HISTORY, -1)
            history = torch.where(
                fresh[:, None, None],
                repeated,
                torch.cat((history[:, 1:], obs[:, None]), 1),
            )
        goal = env.goal(f)
        action = policy(
            history,
            goal,
            torch.full(
                (n,),
                env.robot_id,
                dtype=torch.long,
                device=device,
            ),
            env.joint_mask_batch,
            env.action_mask_batch,
            update_norm=False,
        ).clamp(-12.0, 12.0)
        out = env.step(action)
        live = active.clone()
        running_return = running_return + out["reward"] * live
        lived_steps = lived_steps + live.long()
        terminated_early = terminated_early | (
            out["term"] & live
        )
        active = active & ~out["done"]

    normalized = running_return / (
        full_steps.clamp_min(1).float() * MAX_STEP_REWARD
    )
    survival_fraction = (
        lived_steps.float() / full_steps.clamp_min(1).float()
    ).clamp(0.0, 1.0)
    return {
        "clips": int(n),
        "normalized_return": float(normalized.mean()),
        "normalized_return_std": float(normalized.std(unbiased=False)),
        "mean_episode_return": float(running_return.mean()),
        "failures": int(terminated_early.sum()),
        "failure_rate": float(terminated_early.float().mean()),
        "survival_rate": float((~terminated_early).float().mean()),
        "mean_survival_fraction": float(survival_fraction.mean()),
        "mean_clip_steps": float(lived_steps.float().mean()),
        "full_reference_steps_mean": float(full_steps.float().mean()),
        "normalized_return_median": float(normalized.median()),
        "normalized_return_p10": float(
            normalized.quantile(0.1),
        ),
        "normalized_return_p90": float(
            normalized.quantile(0.9),
        ),
    }


def select_heldout_clips(num_clips, count, device):
    pool = torch.arange(
        0,
        num_clips,
        50,
        dtype=torch.long,
        device=device,
    )
    if count <= 0 or count >= len(pool):
        return pool
    ids = torch.linspace(
        0,
        len(pool) - 1,
        steps=count,
        device=device,
    ).round().long()
    return pool[ids].unique()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="Ordered policy/RL checkpoints to compare.",
    )
    p.add_argument("--names", nargs="+")
    p.add_argument("--robots", nargs="*", default=list(ROBOT_NAMES))
    p.add_argument("--clips", type=int, default=128)
    p.add_argument("--profiles", default=str(ROOT / "data/profiles.json"))
    p.add_argument(
        "--motion-dir",
        default="/home/ding/main/Program/Q1-MimicNow-Community/data/bones_seed/q1_50hz",
    )
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if args.names is None:
        args.names = [
            Path(x).stem for x in args.checkpoints
        ]
    if len(args.names) != len(args.checkpoints):
        p.error("--names must have the same length as --checkpoints")

    dev = "cuda:0"
    profiles = json.loads(Path(args.profiles).read_text())["robots"]
    by_name = {x["name"]: x for x in profiles}
    policies = {
        name: load_policy(path, dev)
        for name, path in zip(args.names, args.checkpoints)
    }
    metadata = json.loads(
        (Path(args.motion_dir) / "library.json").read_text(),
    )
    clip_ids = select_heldout_clips(
        len(metadata["motions"]),
        args.clips,
        dev,
    )
    num_envs = len(clip_ids)
    results = {}
    for robot_name in args.robots:
        print(
            f"=== evaluate {robot_name} on {num_envs} held-out clips ===",
            flush=True,
        )
        sim_cfg = make_meta_sim_cfg(dev)
        with launch_simulation(sim_cfg, {}):
            env = MetaTrackingSim(
                by_name[robot_name],
                args.motion_dir,
                num_envs,
                sim_cfg,
                training=False,
                reset_noise=0.0,
                max_episode_steps=100000,
            )
            for name, policy in policies.items():
                metrics = evaluate_clips(
                    policy,
                    env,
                    clip_ids,
                    dev,
                )
                results.setdefault(name, {})[robot_name] = metrics
                print(
                    f"{name} {robot_name}: norm_return "
                    f"{metrics['normalized_return']:.4f}, fail "
                    f"{metrics['failure_rate']:.4f}, survival "
                    f"{metrics['survival_rate']:.4f}",
                    flush=True,
                )

    payload = {
        "checkpoints": dict(zip(args.names, args.checkpoints)),
        "held_out_clip_count": num_envs,
        "results": results,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
