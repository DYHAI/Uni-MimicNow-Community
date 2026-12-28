#!/usr/bin/env python3
"""Full-library MimicNow evaluation of a single-robot checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_START_GAP = 0.01


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--motion-dir", default=None)
    p.add_argument("--start-gap", type=float, default=None)
    p.add_argument("--width", type=int, default=4096)
    p.add_argument("--refill-every", type=int, default=10)
    p.add_argument("--limit", type=int)
    p.add_argument("--names", nargs="+")
    p.add_argument("--seed", type=int, default=0)
    from isaaclab.app import add_launcher_args

    add_launcher_args(p)
    args = p.parse_args()
    if Path(args.output).exists():
        p.error("Output exists; use a new path")
    started = time.monotonic()
    import torch

    dev = "cuda:0"
    ck = torch.load(
        args.checkpoint,
        map_location=dev,
        weights_only=False,
    )
    arch, run_args = ck["architecture"], ck["args"]
    os.environ["MIMICNOW_ROBOT"] = run_args.get("robot", "g1")
    if args.motion_dir is None:
        motion_dir = Path(
            run_args.get(
                "motion_dir",
                f'data/bones_seed/{os.environ["MIMICNOW_ROBOT"]}_50hz',
            ),
        )
        args.motion_dir = str(
            motion_dir if motion_dir.is_absolute() else ROOT / motion_dir,
        )
    from isaaclab.app import launch_simulation
    import mimicnow.networks as networks
    from mimicnow import start_state
    from mimicnow.env import TrackingSim, make_sim
    from mimicnow.kinematics import RobotKinematics
    from mimicnow.mdp import (
        GOAL_FRAME_DIM,
        MAX_STEP_REWARD,
        MDP,
        OBS_DIM,
    )
    from mimicnow.compact_motion import CompactMotionLib
    from mimicnow.motion import MotionLib
    from mimicnow.networks import Policy
    from mimicnow.robot import default_joint_pos_list

    K = run_args["goal_frames"]
    history = run_args["hist"]
    action_noise = float(
        os.environ.get("MIMICNOW_EVAL_ACTION_NOISE", "0"),
    )
    eval_friction = float(
        os.environ.get("MIMICNOW_EVAL_FRICTION", "1"),
    )
    if action_noise:
        torch.manual_seed(args.seed)
    start_gap = (
        args.start_gap
        if args.start_gap is not None
        else run_args.get("start_gap", DEFAULT_START_GAP)
    )
    kin = RobotKinematics(dev)
    compact = os.environ.get("MIMICNOW_COMPACT_EVAL", "1") == "1"
    motion = (
        CompactMotionLib(
            args.motion_dir,
            kin,
            dev,
            reserve_gib=2.0,
        )
        if compact else MotionLib(
            args.motion_dir,
            kin,
            dev,
            reserve_gib=4.0,
        )
    )
    mdp = MDP(
        kin,
        motion,
        torch.tensor(default_joint_pos_list(), device=dev),
    )
    order = list(range(len(motion.names)))
    if args.names:
        lookup = {n: i for i, n in enumerate(motion.names)}
        order = [lookup[n] for n in args.names]
    elif args.limit is not None:
        order = order[: args.limit]
    queue = torch.tensor(order, device=dev)
    total = len(order)
    width = min(args.width, total)
    networks.AMP_DTYPE = None
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pi = Policy(
        OBS_DIM,
        GOAL_FRAME_DIM * K,
        hist=history,
        hidden=tuple(arch["policy_hidden"]),
        encoder_hidden=arch.get("encoder_hidden"),
        action_prior=arch.get("action_prior", "off"),
        action_prior_rho=arch.get("action_prior_rho", 0.0),
    ).to(dev)
    pi.load_state_dict(ck["pi"])
    pi.eval()
    clip_ret = torch.zeros(total, device=dev)
    clip_steps = torch.zeros(total, device=dev)
    clip_failed = torch.zeros(total, device=dev, dtype=torch.bool)
    clip_pos_sq = torch.zeros(total, device=dev)
    clip_margin = torch.zeros(total, device=dev)
    sim_cfg = make_sim(dev)
    steps_run = 0
    with launch_simulation(sim_cfg, {}), torch.no_grad():
        env = TrackingSim(sim_cfg, width, motion, mdp, eval_mode=True)
        if start_gap:
            start_state.install(env, kin, start_gap)
        slot_clip = torch.arange(width, device=dev)
        env.done_eval[:] = False
        env.failed_eval[:] = False
        env.reset(
            torch.arange(width, device=dev),
            motion.clip_start[queue[slot_clip]].clone(),
        )
        slot_end = motion.clip_end[queue[slot_clip]].clone()
        ret = torch.zeros(width, device=dev)
        steps = torch.zeros(width, device=dev)
        pos_sq = torch.zeros(width, device=dev)
        margin = torch.zeros(width, device=dev)
        fresh = torch.ones(width, device=dev, dtype=torch.bool)
        active = torch.ones(width, device=dev, dtype=torch.bool)
        hist = None
        next_clip = width
        completed = failed_so_far = 0
        while True:
            S = env.state()
            obs = mdp.obs(S, env.a_prev, env.xi, env.f)
            m = torch.maximum(
                (
                    motion.root_p[env.f, 2] - S[0][:, 2]
                ).abs()
                / mdp.cfg.term_height,
                (
                    motion.root_R[env.f, 2, 2] - S[1][:, 2, 2]
                ).abs()
                / mdp.cfg.term_tilt,
            )
            margin = torch.where(
                active & ~env.done_eval,
                torch.maximum(margin, m),
                margin,
            )
            repeated = obs.unsqueeze(1).repeat(1, history, 1)
            hist = (
                repeated
                if hist is None else torch.where(
                    fresh[:, None, None],
                    repeated,
                    torch.cat((hist[:, 1:], obs.unsqueeze(1)), 1),
                )
            )
            fresh.zero_()
            action = pi(hist, motion.goal(env.f, K))
            if action_noise:
                action = action + action_noise * torch.randn_like(action)
            alive = ~env.done_eval & active
            out = env.step(action)
            ret += torch.where(alive, out["r"], 0.0)
            pos_sq += torch.where(
                alive,
                out["terms"]["e_body_pos"],
                0.0,
            )
            steps += alive.float()
            env.f = torch.minimum(env.f, slot_end - 1)
            steps_run += 1
            if steps_run % args.refill_every:
                continue
            finished = (env.done_eval & active).nonzero().flatten()
            if len(finished):
                clips = slot_clip[finished]
                clip_ret[clips] = ret[finished]
                clip_steps[clips] = steps[finished]
                clip_pos_sq[clips] = pos_sq[finished]
                clip_margin[clips] = torch.where(
                    env.failed_eval[finished],
                    torch.ones_like(margin[finished]).clamp_min(
                        margin[finished],
                    ),
                    margin[finished],
                )
                clip_failed[clips] = env.failed_eval[finished]
                active[finished] = False
                count = min(len(finished), total - next_clip)
                if count > 0:
                    ids = finished[:count]
                    position = torch.arange(
                        next_clip,
                        next_clip + count,
                        device=dev,
                    )
                    next_clip += count
                    slot_clip[ids] = position
                    new = queue[position]
                    slot_end[ids] = motion.clip_end[new]
                    env.reset(
                        ids,
                        motion.clip_start[new].clone(),
                    )
                    env.done_eval[ids] = False
                    env.failed_eval[ids] = False
                    ret[ids] = 0.0
                    steps[ids] = 0.0
                    pos_sq[ids] = 0.0
                    margin[ids] = 0.0
                    fresh[ids] = True
                    active[ids] = True
                completed += len(finished)
                failed_so_far += int(
                    env.failed_eval[finished].sum(),
                )
                if steps_run % 500 == 0:
                    print(
                        json.dumps({
                            "steps": steps_run,
                            "assigned": next_clip,
                            "active": int(active.sum()),
                            "completed": completed,
                            "failed_so_far": failed_so_far,
                        }),
                        flush=True,
                    )
            if not bool(active.any()):
                break
        torch.cuda.synchronize()
    full_steps = (motion.clip_len[queue] - 1).cpu().tolist()
    norm = (
        clip_ret / ((motion.clip_len[queue] - 1).float() * MAX_STEP_REWARD)
    ).cpu().tolist()
    failed = clip_failed.cpu().tolist()
    survived = clip_steps.cpu().tolist()
    body_rmse = (clip_pos_sq / clip_steps.clamp_min(1)).sqrt().cpu().tolist()
    max_margin = clip_margin.cpu().tolist()
    per_clip = {
        motion.names[c]: {
            "norm_return": norm[i],
            "failed": failed[i],
            "full_reference_steps": int(full_steps[i]),
            "survived_steps": int(survived[i]),
            "body_position_rmse_m": body_rmse[i],
            "first_failure_seconds": (
                survived[i] * 0.02 if failed[i] else None
            ),
            "max_termination_margin": max_margin[i],
        }
        for i, c in enumerate(order)
    }
    result = {
        "norm_return": sum(norm) / total,
        "n_failed": int(sum(failed)),
        "evaluated_clips": total,
        "mean_body_position_rmse_m": sum(body_rmse) / total,
        "n_margin_over_0p8": sum(x > 0.8 for x in max_margin),
        "n_margin_over_0p9": sum(x > 0.9 for x in max_margin),
        "failed": [n for n, v in per_clip.items() if v["failed"]],
        "per_clip_precise": per_clip,
        "width": width,
        "refill_every": args.refill_every,
        "vector_steps": steps_run,
        "start_gap": start_gap,
        "motion_dir": str(Path(args.motion_dir).resolve()),
        "evaluation_s": time.monotonic() - started,
        "motion_reference_precision": (
            "compact_float16" if compact else "float32"
        ),
        "eval_friction": eval_friction,
        "eval_action_noise": action_noise,
        "eval_seed": args.seed,
        "checkpoint_path": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{output}.tmp{os.getpid()}"
    Path(tmp).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
    )
    os.replace(tmp, output)
    print(
        json.dumps({
            "norm_return": result["norm_return"],
            "n_failed": result["n_failed"],
            "vector_steps": steps_run,
            "evaluation_s": result["evaluation_s"],
        }),
        flush=True,
    )


if __name__ == "__main__":
    main()
