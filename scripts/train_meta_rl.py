#!/usr/bin/env python3
"""Closed-loop MimicNow-RL across 13 robots with shared embedding and masks."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isaaclab.app import launch_simulation  # noqa: E402
from metarobot.canonical import NUM_SLOTS, ROBOT_NAMES  # noqa: E402
from metarobot.collision import load_collision_barrier  # noqa: E402
from metarobot.model import HISTORY, RobotConditionedPolicy  # noqa: E402
from metarobot.rl_env import MetaTrackingSim, make_meta_sim_cfg  # noqa: E402
from metarobot.rl_models import (  # noqa: E402
    RobotConditionedWorldModel,
    RobotTensorBank,
    RobotValueCritic,
    ordered_lambda_targets,
    survival_probability,
    tracking_reward,
    vector_to_state,
)
from metarobot.rl_replay import MetaReplay  # noqa: E402


def policy_architecture(policy: RobotConditionedPolicy) -> dict:
    return {
        "name": RobotConditionedPolicy.architecture,
        "num_robots": policy.num_robots,
        "embedding_dim": policy.embedding_dim,
        "hidden": list(policy.hidden),
        "encoder_hidden": list(policy.encoder_hidden),
        "latent_dim": policy.latent_dim,
    }


def make_policy(arch: dict, device) -> RobotConditionedPolicy:
    return RobotConditionedPolicy(
        num_robots=arch["num_robots"],
        embedding_dim=arch["embedding_dim"],
        hidden=tuple(arch["hidden"]),
        encoder_hidden=tuple(arch["encoder_hidden"]),
        latent_dim=arch["latent_dim"],
    ).to(device)


def load_policy(path: str | Path, device) -> RobotConditionedPolicy:
    ck = torch.load(path, map_location=device, weights_only=False)
    if "policy_architecture" in ck:
        arch = ck["policy_architecture"]
        state = ck["policy"]
    else:
        arch = ck["architecture"]
        state = ck["model"]
    model = make_policy(arch, device)
    model.load_state_dict(state)
    return model


def save_checkpoint(
    out: Path,
    policy,
    ema_policy,
    wm,
    critic,
    target_critic,
    profiles,
    args,
    counts,
    history_summary,
    started,
    final=False,
    progress=None,
    optimizers=None,
    wall_offset=0.0,
    collision_barrier=None,
):
    arch = policy_architecture(policy)
    common = {
        "checkpoint_type": "unimimicnow_rl",
        "iteration": counts["iteration"],
        "vector_steps": counts["vector_steps"],
        "env_steps": counts["env_steps"],
        "wall_seconds": wall_offset + time.monotonic() - started,
        "args": vars(args),
        "profiles": profiles,
        "policy_architecture": arch,
        "policy": policy.state_dict(),
        "ema_policy": ema_policy.state_dict(),
        "world_model": wm.state_dict(),
        "critic": critic.state_dict(),
        "target_critic": target_critic.state_dict(),
        "history_summary": history_summary,
        "progress": progress or {},
        "optimizers": optimizers or {},
    }
    if collision_barrier is not None:
        common["collision_barrier"] = collision_barrier.state_dict()
    torch.save(common, out / "latest.pt")
    snapshot_dir = out / "checkpoints"
    snapshot_dir.mkdir(exist_ok=True)
    snapshot = snapshot_dir / f"step_{counts['iteration']:06d}.pt"
    torch.save(common, snapshot)
    for old in sorted(snapshot_dir.glob("step_*.pt"))[:-4]:
        old.unlink()
    if final:
        torch.save(common, out / "final.pt")
    policy_ck = {
        "checkpoint_type": "unimimicnow_rl_policy",
        "step": counts["iteration"],
        "env_steps": counts["env_steps"],
        "architecture": arch,
        "profiles": profiles,
        "model": policy.state_dict(),
        "world_model": wm.state_dict(),
        "critic": critic.state_dict(),
        "history_summary": history_summary,
    }
    torch.save(policy_ck, out / "policy.pt")
    ema_ck = dict(policy_ck)
    ema_ck["checkpoint_type"] = "unimimicnow_rl_ema_policy"
    ema_ck["model"] = ema_policy.state_dict()
    torch.save(ema_ck, out / "ema_policy.pt")
    if final:
        torch.save(policy_ck, out / "final_policy.pt")
        torch.save(ema_ck, out / "final_ema_policy.pt")


@torch.no_grad()
def update_policy_ema(ema_policy, policy, halflife):
    decay = 0.5 ** (1.0 / max(float(halflife), 1.0))
    for dst, src in zip(
        ema_policy.parameters(),
        policy.parameters(),
    ):
        dst.lerp_(src, 1.0 - decay)


def learning_rate_factor(
    schedule,
    iteration,
    total_iterations,
    floor,
):
    if schedule == "constant" or total_iterations <= 0:
        return 1.0
    progress = min(max(iteration / total_iterations, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return floor + (1.0 - floor) * cosine


def state_vector_valid(x):
    """Reject non-finite and physically exploded replay rows."""
    return (
        torch.isfinite(x).all(-1)
        & (x[:, :3].abs().amax(-1) < 100.0)
        & (x[:, 12:18].abs().amax(-1) < 500.0)
        & (x[:, 18:50].abs().amax(-1) < 50.0)
        & (x[:, 50:].abs().amax(-1) < 1000.0)
    )


def state_tuple_valid(S):
    return (
        torch.isfinite(S[0]).all(-1)
        & (S[0].abs().amax(-1) < 100.0)
        & torch.isfinite(S[2]).all(-1)
        & (S[2].abs().amax(-1) < 500.0)
        & torch.isfinite(S[3]).all(-1)
        & (S[3].abs().amax(-1) < 500.0)
        & torch.isfinite(S[4]).all(-1)
        & (S[4].abs().amax(-1) < 50.0)
        & torch.isfinite(S[5]).all(-1)
        & (S[5].abs().amax(-1) < 1000.0)
    )


@torch.no_grad()
def observe_world_model(wm, replay, batch, length, device):
    data = replay.sample_windows(batch, length, device)
    if data is None:
        return
    for j in range(length):
        valid = data["mask"][:, j] > 0.5
        S_vec = data["s"][:, j]
        S1_vec = data["s1"][:, j]
        finite = state_vector_valid(S_vec) & state_vector_valid(S1_vec)
        valid = valid & finite
        if not bool(valid.any()):
            continue
        S = vector_to_state(S_vec[valid])
        S1 = vector_to_state(S1_vec[valid])
        wm.observe(
            S,
            S1,
            data["a"][:, j][valid],
            data["robot_id"][:, j][valid],
            data["jmask"][:, j][valid].float(),
            data["amask"][:, j][valid].float(),
        )


def world_update(
    wm,
    optimizer,
    replay,
    batch,
    length,
    device,
):
    data = replay.sample_windows(batch, length, device)
    if data is None:
        return 0.0
    S = vector_to_state(data["s"][:, 0])
    sample_alive = (
        data["mask"][:, 0]
        * state_tuple_valid(S).float()
    )
    scale = wm.error_scale()
    total_loss = torch.zeros((), device=device)
    total_weight = torch.zeros((), device=device)
    last_error = torch.zeros((), device=device)
    for j in range(length):
        rid = data["robot_id"][:, j]
        jmask = data["jmask"][:, j].float()
        amask = data["amask"][:, j].float()
        target = vector_to_state(data["s1"][:, j])
        target_ok = state_vector_valid(data["s1"][:, j])
        base_ok = state_tuple_valid(S)
        if not bool(base_ok.all()):
            S = tuple(
                torch.where(
                    base_ok[(slice(None),) + (None,) * (p.ndim - 1)],
                    p,
                    target_p,
                )
                for p, target_p in zip(S, target)
            )
        action = torch.nan_to_num(
            data["a"][:, j],
            nan=0.0,
            posinf=12.0,
            neginf=-12.0,
        ).clamp(-12.0, 12.0)
        pred = wm.step(S, action, rid, jmask, amask)
        pred_inc = wm.increments(S, pred)
        true_inc = wm.increments(S, target)
        err = (((pred_inc - true_inc) / scale) ** 2).mean(-1)
        finite = (
            torch.isfinite(err)
            & torch.isfinite(pred_inc).all(-1)
            & state_tuple_valid(pred)
        )
        err = torch.where(
            finite,
            100.0 * torch.log1p(err.clamp_min(0.0) / 100.0),
            torch.zeros_like(err),
        )
        mask = data["mask"][:, j]
        weight_mask = (
            mask
            * sample_alive
            * target_ok.float()
            * finite.float()
        )
        weight = weight_mask.sum()
        total_loss = total_loss + (err * weight_mask).sum()
        total_weight = total_weight + weight
        if bool(finite.any()):
            raw_error = (
                pred_inc.detach() - true_inc.detach()
            ).square().mean(-1)
            last_error = (
                raw_error[finite].mean()
            )
        sample_alive = (
            sample_alive
            * finite.float()
            * target_ok.float()
        )
        # Invalid predictions fall back to teacher forcing only inside the
        # training window; they remain masked from the loss.
        if not bool(finite.all()):
            pred = tuple(
                torch.where(
                    finite[(slice(None),) + (None,) * (p.ndim - 1)],
                    p,
                    target_p,
                )
                for p, target_p in zip(pred, target)
            )
        S = pred
    loss = total_loss / total_weight.clamp_min(1.0)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
    optimizer.step()
    return {
        "loss": float(loss.detach()),
        "last_mse": float(last_error.detach()),
        "valid_predictions": int(total_weight.detach()),
    }


def sample_actor_starts(
    replay,
    bank,
    batch,
    horizon,
    device,
):
    candidate = replay.sample_starts(
        max(batch * 2, batch + 1),
        HISTORY,
        device,
    )
    if candidate is None:
        return None
    end = bank.clip_end[bank.clip_ids(candidate["f"])]
    valid = candidate["f"] + horizon <= end
    indices = valid.nonzero().flatten()
    if indices.numel() == 0:
        return None
    if indices.numel() < batch:
        extra = indices[
            torch.randint(
                0,
                indices.numel(),
                (batch - indices.numel(),),
                device=device,
            )
        ]
        indices = torch.cat((indices, extra))
    indices = indices[:batch]
    return {
        key: value[indices]
        for key, value in candidate.items()
    }


def actor_critic_update(
    policy,
    wm,
    critic,
    target_critic,
    opt_pi,
    opt_v,
    replay,
    bank,
    batch,
    horizon,
    gamma,
    lam,
    critic_updates,
    critic_tau,
    min_survival,
    collision_barrier,
    device,
):
    start = sample_actor_starts(
        replay,
        bank,
        batch,
        horizon,
        device,
    )
    if start is None:
        return None

    S = vector_to_state(start["s"])
    rid = start["robot_id"]
    jmask = start["jmask"].float()
    amask = start["amask"].float()
    f = start["f"]
    clip_end = bank.clip_end[bank.clip_ids(f)]
    a_prev = start["a_prev"]
    hist = start["obs_hist"]

    for p in wm.parameters():
        p.requires_grad_(False)
    for p in critic.parameters():
        p.requires_grad_(False)

    states = [S]
    refs = [bank.reference_state(f, rid)]
    rewards = []
    survives = []
    collision_costs = []
    alive = torch.ones(batch, device=device)
    discount = torch.ones(batch, device=device)
    returns = torch.zeros(batch, device=device)

    for _ in range(horizon):
        ref_cur = refs[-1]
        future = bank.future(f, rid)
        goal = bank.goal_from_reference(ref_cur, future)
        obs = bank.obs(S, a_prev, rid, ref_cur)
        hist = torch.cat((hist[:, 1:], obs[:, None]), 1)
        action = policy(
            hist,
            goal,
            rid,
            jmask,
            amask,
            update_norm=False,
        ).clamp(-12.0, 12.0)
        S_next = wm.step(S, action, rid, jmask, amask)
        f_next = torch.minimum(f + 1, clip_end)
        ref_next = bank.reference_state(f_next, rid)
        raw_reward = tracking_reward(
            bank,
            S_next,
            rid,
            ref_next,
            action,
            a_prev,
        )
        collision_cost = collision_barrier.cost(
            S_next,
            rid,
            ref_next,
        )
        collision_costs.append(collision_cost)
        reward = raw_reward - collision_cost
        survive = survival_probability(
            bank,
            S_next,
            rid,
            ref_next,
        )
        returns = returns + alive * discount * reward
        alive = alive * survive
        discount = discount * gamma
        rewards.append(reward)
        survives.append(survive)
        states.append(S_next)
        refs.append(ref_next)
        S, a_prev, f = S_next, action, f_next

    v1, v2 = critic(S, rid, refs[-1])
    bootstrap = 0.5 * (v1 + v2)
    objective = returns + (gamma ** horizon) * alive * bootstrap
    mean_survival = float(alive.mean().detach())
    update_finite = bool(
        torch.isfinite(objective).all()
        and torch.isfinite(returns).all()
        and torch.isfinite(alive).all()
    )
    if not update_finite or mean_survival < min_survival:
        for p in wm.parameters():
            p.requires_grad_(True)
        for p in critic.parameters():
            p.requires_grad_(True)
        print(
            f"actor update skipped: finite={update_finite}, "
            f"horizon survival={mean_survival:.3f}",
            flush=True,
        )
        return None
    actor_loss = -objective.mean()
    opt_pi.zero_grad(set_to_none=True)
    actor_loss.backward()
    actor_grad_norm = torch.nn.utils.clip_grad_norm_(
        policy.parameters(),
        1.0,
    )
    torch.nn.utils.clip_grad_value_(policy.parameters(), 0.1)
    opt_pi.step()

    for p in wm.parameters():
        p.requires_grad_(True)
    for p in critic.parameters():
        p.requires_grad_(True)

    # MimicNow trains the twin critic on ordered λ-returns from the same
    # imagined rollout, bootstrapped by a Polyak target critic.
    detached_states = [
        tuple(x.detach() for x in state) for state in states
    ]
    detached_refs = [
        tuple(x.detach() for x in ref) for ref in refs
    ]
    with torch.no_grad():
        features = torch.stack(
            [
                critic.features(
                    detached_states[t],
                    rid,
                    detached_refs[t],
                )
                for t in range(horizon + 1)
            ],
            1,
        )
        target_v1, target_v2 = target_critic.forward_features(features)
        values = 0.5 * (target_v1 + target_v2)
        reward_t = torch.stack(
            [x.detach() for x in rewards],
            1,
        )
        done_t = torch.stack(
            [1.0 - x.detach() for x in survives],
            1,
        )
        targets = ordered_lambda_targets(
            reward_t.transpose(0, 1),
            done_t.transpose(0, 1),
            values.transpose(0, 1),
            gamma,
            lam,
        ).transpose(0, 1)

    y_targets = targets.reshape(-1)
    critic_loss = torch.zeros((), device=device)
    explained = torch.zeros((), device=device)
    for _ in range(critic_updates):
        # Rebuild features each update when the critic embedding is trainable.
        features = torch.stack(
            [
                critic.features(
                    detached_states[t],
                    rid,
                    detached_refs[t],
                )
                for t in range(horizon + 1)
            ],
            1,
        )
        x_features = features[:, :-1].reshape(-1, features.shape[-1])
        cv1, cv2 = critic.forward_features(x_features)
        critic_loss = F.mse_loss(cv1, y_targets) + F.mse_loss(
            cv2,
            y_targets,
        )
        opt_v.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        opt_v.step()
        with torch.no_grad():
            for dst, src in zip(
                target_critic.parameters(),
                critic.parameters(),
            ):
                dst.lerp_(src, critic_tau)
            pred = 0.5 * (cv1 + cv2).detach()
            explained = 1.0 - F.mse_loss(pred, y_targets) / (
                y_targets.var().clamp_min(1e-6)
            )

    return {
        "actor_objective": float(objective.mean().detach()),
        "imagined_return": float(returns.mean().detach()),
        "imagined_survival": float(alive.mean().detach()),
        "collision_cost": float(
            torch.stack(collision_costs).mean().detach(),
        ),
        "actor_grad_norm": float(actor_grad_norm.detach()),
        "critic_loss": float(critic_loss.detach()),
        "critic_explained_variance": float(explained.detach()),
    }


@torch.no_grad()
def collect_phase(
    policy,
    env,
    replay,
    steps,
    noise,
    noise_share,
    device,
    history=None,
):
    rewards = []
    terms = []
    dones = []
    clamps = []
    noise_mask = None
    if noise > 0 and noise_share > 0:
        ranks = torch.arange(env.N, device=device).float() / max(env.N, 1)
        noise_mask = ranks < noise_share
    for _ in range(steps):
        S = env.state()
        f = env.f
        fresh = env.ep_step == 0
        obs = env.obs(S, env.a_prev, f)
        if history is None:
            history = obs[:, None].expand(-1, HISTORY, -1).clone()
        else:
            repeated = obs[:, None].expand(-1, HISTORY, -1)
            shifted = torch.cat((history[:, 1:], obs[:, None]), 1)
            history = torch.where(
                fresh[:, None, None],
                repeated,
                shifted,
            )
        goal = env.goal(f)
        action = policy(
            history,
            goal,
            torch.full(
                (env.N,),
                env.robot_id,
                device=device,
                dtype=torch.long,
            ),
            env.joint_mask_batch,
            env.action_mask_batch,
            update_norm=False,
        ).clamp(-12.0, 12.0)
        if noise_mask is not None:
            sample = torch.randn_like(action) * noise
            action = torch.where(
                noise_mask[:, None],
                (action + sample).clamp(-12.0, 12.0),
                action,
            )
        out = env.step(action)
        replay.add(out)
        rewards.append(float(out["reward"].mean()))
        terms.append(float(out["term"].float().mean()))
        dones.append(float(out["done"].float().mean()))
        clamps.append(float((out["a"].abs() > 11.9).float().mean()))
    return history, {
        "reward": sum(rewards) / max(len(rewards), 1),
        "term_rate": sum(terms) / max(len(terms), 1),
        "done_rate": sum(dones) / max(len(dones), 1),
        "clamp_fraction": sum(clamps) / max(len(clamps), 1),
    }


@torch.no_grad()
def rollout_eval(policy, env, steps, device):
    env.set_eval_mode()
    env.reset(torch.arange(env.N, device=device))
    history = None
    running_return = torch.zeros(env.N, device=device)
    completed_returns = []
    completed_count = 0
    step_returns = []
    terms = 0
    dones = 0
    action_rate = []
    for _ in range(steps):
        S = env.state()
        f = env.f
        fresh = env.ep_step == 0
        obs = env.obs(S, env.a_prev, f)
        if history is None:
            history = obs[:, None].expand(-1, HISTORY, -1).clone()
        else:
            repeated = obs[:, None].expand(-1, HISTORY, -1)
            shifted = torch.cat((history[:, 1:], obs[:, None]), 1)
            history = torch.where(
                fresh[:, None, None],
                repeated,
                shifted,
            )
        goal = env.goal(f)
        action = policy(
            history,
            goal,
            torch.full(
                (env.N,),
                env.robot_id,
                device=device,
                dtype=torch.long,
            ),
            env.joint_mask_batch,
            env.action_mask_batch,
            update_norm=False,
        ).clamp(-12.0, 12.0)
        prev_action = env.a_prev
        out = env.step(action)
        running_return = running_return + out["reward"]
        done = out["done"]
        if bool(done.any()):
            completed_returns.append(
                running_return[done].detach().cpu(),
            )
            completed_count += int(done.sum())
            running_return = torch.where(
                done,
                torch.zeros_like(running_return),
                running_return,
            )
        step_returns.append(float(out["reward"].mean()))
        terms += int(out["term"].sum())
        dones += int(done.sum())
        action_rate.append(
            float(
                (out["a"] - prev_action).square().mean(),
            ),
        )
    completed_flat = (
        torch.cat(completed_returns)
        if completed_returns else torch.zeros(0)
    )
    return {
        "mean_step_reward": sum(step_returns) / max(len(step_returns), 1),
        "normalized_step_reward": (
            sum(step_returns) / max(len(step_returns), 1) / 0.08
        ),
        "termination_rate": terms / max(steps * env.N, 1),
        "survival_rate": 1.0
        - terms / max(steps * env.N, 1),
        "done_rate": dones / max(steps * env.N, 1),
        "completed_episodes": completed_count,
        "completed_return_mean": (
            float(completed_flat.mean())
            if completed_flat.numel() else None
        ),
        "mean_action_rate": (
            sum(action_rate) / max(len(action_rate), 1)
        ),
        "eval_steps": steps,
        "eval_envs": env.N,
    }


@torch.no_grad()
def world_model_exam(
    policy,
    wm,
    bank,
    motion,
    robot_id,
    clip_ids,
    horizon,
    device,
    chunk_size=128,
    risk_threshold=0.6,
):
    rid = torch.full(
        (),
        robot_id,
        dtype=torch.long,
        device=device,
    )
    jmask = bank.joint_mask[rid].expand(len(clip_ids), -1)
    amask = bank.action_mask[rid].expand(len(clip_ids), -1)
    failed_bins = []
    risks = []
    was_training = policy.training
    policy.eval()
    for start in range(0, len(clip_ids), chunk_size):
        clips = clip_ids[start:start + chunk_size]
        n = len(clips)
        rid_b = torch.full(
            (n,),
            robot_id,
            dtype=torch.long,
            device=device,
        )
        f = motion.clip_start[clips].clone()
        end = motion.clip_end[clips]
        S = motion.ref_state(f)
        a_prev = torch.zeros(n, NUM_SLOTS, device=device)
        obs = bank.obs(S, a_prev, rid_b, S)
        hist = obs[:, None].expand(-1, HISTORY, -1).clone()
        peak = torch.zeros(n, device=device)
        active = torch.ones(n, dtype=torch.bool, device=device)
        for _ in range(horizon):
            goal = motion.goals(f)
            action = policy(
                hist,
                goal,
                rid_b,
                jmask[:n],
                amask[:n],
                update_norm=False,
            ).clamp(-12.0, 12.0)
            S_next = wm.step(S, action, rid_b, jmask[:n], amask[:n])
            f_next = torch.minimum(f + 1, end)
            ref = motion.ref_state(f_next)
            risk = 1.0 - survival_probability(
                bank,
                S_next,
                rid_b,
                ref,
            )
            peak = torch.where(
                active,
                torch.maximum(peak, risk),
                peak,
            )
            obs_next = bank.obs(S_next, action, rid_b, ref)
            hist = torch.cat((hist[:, 1:], obs_next[:, None]), 1)
            active = active & (f_next < end)
            S, f = S_next, f_next
            if not bool(active.any()):
                break
        risks.append(peak)
        failed = peak > risk_threshold
        if bool(failed.any()):
            failed_bins.append(
                motion.frame_bin(motion.clip_start[clips[failed]]),
            )
    if was_training:
        policy.train()
    all_risk = torch.cat(risks)
    failed = all_risk > risk_threshold
    bins = (
        torch.cat(failed_bins).unique()
        if failed_bins else torch.zeros(
            0,
            dtype=torch.long,
            device=device,
        )
    )
    return {
        "clips": int(len(clip_ids)),
        "failed_clips": int(failed.sum()),
        "failed_rate": float(failed.float().mean()),
        "mean_peak_risk": float(all_risk.mean()),
        "max_peak_risk": float(all_risk.max()),
        "failed_bins": bins,
    }


def exam_clip_ids(bank, count, device):
    if count <= 0 or count >= bank.num_clips:
        return torch.arange(bank.num_clips, device=device)
    # Deterministic, evenly spaced clips cover the whole library without
    # charging every iteration for an all-clip screen.
    ids = torch.linspace(
        0,
        bank.num_clips - 1,
        steps=count,
        device=device,
    ).round().long()
    return ids.unique()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profiles", default=str(ROOT / "data/profiles.json"))
    p.add_argument(
        "--motion-dir",
        default="/home/ding/main/Program/Q1-MimicNow-Community/data/bones_seed/q1_50hz",
    )
    p.add_argument(
        "--init-policy",
        default=str(ROOT / "weights/universal13_policy.pt"),
    )
    p.add_argument(
        "--collision-barrier",
        default=str(ROOT / "weights/collision_barrier.pt"),
    )
    p.add_argument("--resume", default=None)
    p.add_argument(
        "--init-full-checkpoint",
        default=None,
        help=(
            "Initialize policy/EMA/world-model/critic from a full RL "
            "checkpoint while starting a new iteration budget and progress."
        ),
    )
    p.add_argument(
        "--output-dir",
        default=str(ROOT / "runs/unimimicnow_rl"),
    )
    p.add_argument("--robots", nargs="*", default=list(ROBOT_NAMES))
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--block-iters", type=int, default=256)
    p.add_argument(
        "--mix-block-iters",
        type=int,
        default=0,
        help=(
            "If >0, interleave shuffled per-robot micro-blocks of this "
            "length and train on a robot-balanced mixed replay."
        ),
    )
    p.add_argument("--vector-steps", type=int, default=4)
    p.add_argument(
        "--replay-steps",
        type=int,
        default=0,
        help="Vector steps kept in host replay; 0 keeps every planned robot block.",
    )
    p.add_argument("--max-episode-steps", type=int, default=300)
    p.add_argument("--reset-noise", type=float, default=0.15)
    p.add_argument("--hard-share", type=float, default=0.4)
    p.add_argument("--carry-share", type=float, default=0.2)
    p.add_argument("--noise", type=float, default=0.10)
    p.add_argument("--noise-share", type=float, default=0.5)
    p.add_argument("--wm-batch", type=int, default=128)
    p.add_argument("--wm-length", type=int, default=8)
    p.add_argument("--wm-updates", type=int, default=2)
    p.add_argument("--wm-warmup-iters", type=int, default=2)
    p.add_argument(
        "--wm-pretrain-at",
        type=int,
        default=-1,
        help="Local iteration at which to run extra world-model batches.",
    )
    p.add_argument("--wm-pretrain-steps", type=int, default=0)
    p.add_argument("--actor-batch", type=int, default=64)
    p.add_argument("--actor-horizon", type=int, default=16)
    p.add_argument("--actor-every", type=int, default=1)
    p.add_argument("--critic-updates", type=int, default=2)
    p.add_argument("--critic-tau", type=float, default=0.005)
    p.add_argument("--actor-min-survival", type=float, default=0.20)
    p.add_argument("--ema-halflife", type=float, default=100.0)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--policy-lr", type=float, default=5e-5)
    p.add_argument("--wm-lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=1e-4)
    p.add_argument(
        "--lr-schedule",
        choices=("constant", "cosine"),
        default="constant",
    )
    p.add_argument("--lr-floor", type=float, default=0.1)
    p.add_argument("--exam-every", type=int, default=25)
    p.add_argument("--exam-clips", type=int, default=256)
    p.add_argument("--exam-horizon", type=int, default=32)
    p.add_argument("--exam-risk", type=float, default=0.6)
    p.add_argument("--review-recent", type=int, default=3)
    p.add_argument("--eval-steps", type=int, default=50)
    p.add_argument("--time-limit-sec", type=float, default=0.0)
    p.add_argument("--checkpoint-every", type=int, default=100)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.mix_block_iters < 0:
        p.error("--mix-block-iters must be nonnegative")
    if args.replay_steps <= 0:
        replay_block = (
            args.mix_block_iters
            if args.mix_block_iters > 0
            else args.block_iters
        )
        replay_cap = (
            24576 if args.mix_block_iters > 0 else 8192
        )
        args.replay_steps = min(
            max(
                replay_block
                * args.vector_steps
                * len(args.robots)
                + 16,
                args.wm_length,
                HISTORY,
            ),
            replay_cap,
        )
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    dev = "cuda:0"
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2) + "\n")

    log_path = out / "train_log.csv"
    append_log = (
        args.resume is not None
        and log_path.exists()
        and log_path.stat().st_size > 0
    )
    log_f = log_path.open("a" if append_log else "w", buffering=1)
    fieldnames = [
        "global_iter",
        "robot",
        "vector_step",
        "env_steps",
        "wall_seconds",
        "collect_reward",
        "collect_term_rate",
        "collect_done_rate",
        "collect_clamp_fraction",
        "wm_loss",
        "wm_last_mse",
        "actor_objective",
        "imagined_return",
        "imagined_survival",
        "collision_cost",
        "actor_grad_norm",
        "critic_loss",
        "critic_explained_variance",
        "exam_failed_rate",
        "eval_step_reward",
        "eval_termination_rate",
        "eval_survival_rate",
    ]
    writer = csv.DictWriter(log_f, fieldnames=fieldnames)
    if not append_log:
        writer.writeheader()

    profiles = json.loads(Path(args.profiles).read_text())["robots"]
    by_name = {x["name"]: x for x in profiles}
    unknown = [x for x in args.robots if x not in by_name]
    if unknown:
        p.error(f"Unknown robots: {unknown}")
    active_robot_ids = [
        int(by_name[name]["id"]) for name in args.robots
    ]
    bank = RobotTensorBank(args.profiles, args.motion_dir, dev)
    collision_barrier = load_collision_barrier(
        args.collision_barrier,
        profiles,
        dev,
    )

    started = time.monotonic()
    if args.resume and args.init_full_checkpoint:
        p.error("--resume and --init-full-checkpoint are mutually exclusive")
    resume_ck = (
        torch.load(args.resume, map_location=dev, weights_only=False)
        if args.resume else None
    )
    init_full_ck = (
        torch.load(
            args.init_full_checkpoint,
            map_location=dev,
            weights_only=False,
        )
        if args.init_full_checkpoint else None
    )
    source_ck = resume_ck if resume_ck is not None else init_full_ck
    wall_offset = (
        float(resume_ck.get("wall_seconds", 0.0))
        if resume_ck is not None else 0.0
    )
    if resume_ck is not None:
        policy = make_policy(
            resume_ck["policy_architecture"],
            dev,
        )
        policy.load_state_dict(resume_ck["policy"])
        counts = {
            "iteration": int(resume_ck.get("iteration", 0)),
            "vector_steps": int(resume_ck.get("vector_steps", 0)),
            "env_steps": int(resume_ck.get("env_steps", 0)),
        }
        history_summary = dict(
            resume_ck.get("history_summary", {}),
        )
        progress = dict(resume_ck.get("progress", {}))
    elif init_full_ck is not None:
        policy = make_policy(
            init_full_ck["policy_architecture"],
            dev,
        )
        policy.load_state_dict(init_full_ck["policy"])
        counts = {"iteration": 0, "vector_steps": 0, "env_steps": 0}
        history_summary = {}
        progress = {}
    else:
        policy = load_policy(args.init_policy, dev)
        counts = {"iteration": 0, "vector_steps": 0, "env_steps": 0}
        history_summary = {}
        progress = {}
    completed_robots = set(
        progress.get(
            "completed_robots",
            list(history_summary) if resume_ck is not None else [],
        ),
    )
    resume_robot = progress.get("current_robot")
    resume_local_iter = int(progress.get("current_local_iter", 0))
    saved_robot_iters = progress.get("robot_iters", {})
    robot_iters = {
        name: int(saved_robot_iters.get(name, 0))
        for name in args.robots
    }
    if resume_ck is not None and not saved_robot_iters:
        for name in completed_robots:
            if name in robot_iters:
                robot_iters[name] = args.block_iters
        if resume_robot in robot_iters:
            robot_iters[resume_robot] = resume_local_iter
    ema_policy = copy.deepcopy(policy)
    if source_ck is not None and "ema_policy" in source_ck:
        ema_policy.load_state_dict(source_ck["ema_policy"])
    ema_policy.requires_grad_(False)
    ema_policy.eval()

    wm = RobotConditionedWorldModel(bank).to(dev)
    critic = RobotValueCritic(bank).to(dev)
    if source_ck is not None:
        wm.load_state_dict(source_ck["world_model"])
        critic.load_state_dict(source_ck["critic"])
        target_critic = copy.deepcopy(critic)
        target_critic.load_state_dict(source_ck["target_critic"])
        target_critic.requires_grad_(False)
    else:
        target_critic = copy.deepcopy(critic)
        target_critic.requires_grad_(False)
    opt_pi = torch.optim.AdamW(
        policy.parameters(),
        lr=args.policy_lr,
        weight_decay=0.0,
    )
    opt_wm = torch.optim.AdamW(
        wm.parameters(),
        lr=args.wm_lr,
        weight_decay=0.0,
    )
    opt_v = torch.optim.AdamW(
        critic.parameters(),
        lr=args.critic_lr,
        weight_decay=0.0,
    )
    if resume_ck is not None and resume_ck.get("optimizers"):
        optimizers_state = resume_ck["optimizers"]
        for key, opt, lr in (
            ("policy", opt_pi, args.policy_lr),
            ("world_model", opt_wm, args.wm_lr),
            ("critic", opt_v, args.critic_lr),
        ):
            if key in optimizers_state:
                opt.load_state_dict(optimizers_state[key])
                for group in opt.param_groups:
                    group["lr"] = lr
    def optimizer_snapshot():
        return {
            "policy": opt_pi.state_dict(),
            "world_model": opt_wm.state_dict(),
            "critic": opt_v.state_dict(),
        }

    def progress_snapshot(
        current_robot=None,
        current_local_iter=0,
    ):
        return {
            "completed_robots": [
                name for name in args.robots
                if name in completed_robots
            ],
            "robot_iters": {
                name: int(robot_iters.get(name, 0))
                for name in args.robots
            },
            "current_robot": current_robot,
            "current_local_iter": int(current_local_iter),
        }
    replay = MetaReplay(
        args.replay_steps,
        args.num_envs,
        balanced=args.mix_block_iters > 0,
    )
    exam_recent_by_robot = {
        name: [] for name in args.robots
    }
    curriculum_cache = {}
    mixed_pretrain_done = args.mix_block_iters == 0
    chunks = []
    if args.mix_block_iters > 0:
        planned = {name: 0 for name in args.robots}
        wave = 0
        while any(
            count < args.block_iters
            for count in planned.values()
        ):
            pending = [
                name for name in args.robots
                if planned[name] < args.block_iters
            ]
            minimum = min(planned[name] for name in pending)
            due = [
                name for name in pending
                if planned[name] == minimum
            ]
            generator = torch.Generator().manual_seed(
                args.seed + wave * 1009,
            )
            for index in torch.randperm(
                len(due), generator=generator,
            ).tolist():
                name = due[index]
                start = planned[name]
                end = min(
                    start + args.mix_block_iters,
                    args.block_iters,
                )
                chunks.append((name, start, end))
                planned[name] = end
            wave += 1
        print(
            f"mixed-random schedule: {len(chunks)} chunks "
            f"({args.mix_block_iters} iter/chunk, wave=13 robots)",
            flush=True,
        )
    else:
        chunks = [
            (name, 0, args.block_iters)
            for name in args.robots
        ]

    for robot_name, chunk_start, chunk_end in chunks:
        if args.time_limit_sec > 0 and time.monotonic() - started >= args.time_limit_sec:
            break
        done_iters = int(robot_iters.get(robot_name, 0))
        if (
            robot_name in completed_robots
            and done_iters >= args.block_iters
        ):
            if args.mix_block_iters == 0:
                print(
                    f"skip completed robot {robot_name}",
                    flush=True,
                )
            continue
        if done_iters >= chunk_end and chunk_end < args.block_iters:
            continue
        if done_iters > chunk_start:
            local_start = done_iters
        else:
            local_start = chunk_start
        if local_start > chunk_end:
            continue
        if (
            local_start == chunk_end
            and robot_name in completed_robots
        ):
            print(
                f"skip completed robot {robot_name}",
                flush=True,
            )
            continue
        profile = by_name[robot_name]
        replay.begin_segment()
        exam_recent = exam_recent_by_robot[robot_name]
        wm_block_backup = {
            key: value.detach().cpu().clone()
            for key, value in wm.state_dict().items()
        }
        wm_restored = False
        sim_cfg = make_meta_sim_cfg(dev)
        with launch_simulation(sim_cfg, {}):
            env = MetaTrackingSim(
                profile,
                args.motion_dir,
                args.num_envs,
                sim_cfg,
                training=True,
                reset_noise=args.reset_noise,
                max_episode_steps=args.max_episode_steps,
                hard_share=args.hard_share,
                carry_share=args.carry_share,
            )
            cached_curriculum = curriculum_cache.get(robot_name)
            if cached_curriculum is not None:
                env.curriculum.failures.copy_(
                    cached_curriculum["failures"].to(dev),
                )
                env.curriculum.visits.copy_(
                    cached_curriculum["visits"].to(dev),
                )
                env.curriculum.exam_flags.copy_(
                    cached_curriculum["exam_flags"].to(dev),
                )
                env.curriculum.steps = int(
                    cached_curriculum["steps"],
                )
                env.curriculum.refresh()
            elif exam_recent:
                env.curriculum.set_exam_flags(
                    torch.cat(exam_recent),
                )
            hist = None
            if local_start > chunk_start:
                print(
                    f"resume {robot_name} at local iteration "
                    f"{local_start}/{chunk_end}",
                    flush=True,
                )
            for local_it in range(local_start, chunk_end):
                if (
                    args.time_limit_sec > 0
                    and time.monotonic() - started >= args.time_limit_sec
                ):
                    break
                counts["iteration"] += 1
                global_it = counts["iteration"]
                robot_iters[robot_name] = local_it + 1
                lr_factor = learning_rate_factor(
                    args.lr_schedule,
                    global_it,
                    args.block_iters * len(args.robots),
                    args.lr_floor,
                )
                for opt, base_lr in (
                    (opt_pi, args.policy_lr),
                    (opt_wm, args.wm_lr),
                    (opt_v, args.critic_lr),
                ):
                    for group in opt.param_groups:
                        group["lr"] = base_lr * lr_factor
                hist, collect = collect_phase(
                    policy,
                    env,
                    replay,
                    args.vector_steps,
                    args.noise,
                    args.noise_share,
                    dev,
                    hist,
                )
                counts["vector_steps"] += args.vector_steps
                counts["env_steps"] += args.vector_steps * args.num_envs

                mixed_ready = (
                    args.mix_block_iters == 0
                    or replay.covers(active_robot_ids)
                )
                wm_losses = []
                wm_last = []
                if mixed_ready and replay.size >= args.wm_length:
                    observe_world_model(
                        wm,
                        replay,
                        args.wm_batch,
                        args.wm_length,
                        dev,
                    )
                    for _ in range(args.wm_updates):
                        result = world_update(
                            wm,
                            opt_wm,
                            replay,
                            args.wm_batch,
                            args.wm_length,
                            dev,
                        )
                        wm_losses.append(result["loss"])
                        wm_last.append(result["last_mse"])
                wm_loss = sum(wm_losses) / max(len(wm_losses), 1) if wm_losses else 0.0
                wm_last_mse = sum(wm_last) / max(len(wm_last), 1) if wm_last else 0.0
                if (
                    args.wm_pretrain_steps > 0
                    and mixed_ready
                    and replay.size >= args.wm_length
                    and (
                        (
                            args.mix_block_iters > 0
                            and not mixed_pretrain_done
                        )
                        or (
                            args.mix_block_iters == 0
                            and local_it == args.wm_pretrain_at
                        )
                    )
                ):
                    pretrain_losses = []
                    for _ in range(args.wm_pretrain_steps):
                        result = world_update(
                            wm,
                            opt_wm,
                            replay,
                            args.wm_batch,
                            args.wm_length,
                            dev,
                        )
                        pretrain_losses.append(result["loss"])
                    print(
                        f"world-model pretrain {robot_name}: "
                        f"{args.wm_pretrain_steps} batches, "
                        f"loss {pretrain_losses[0]:.4f} -> "
                        f"{pretrain_losses[-1]:.4f}",
                        flush=True,
                    )
                    if args.mix_block_iters > 0:
                        mixed_pretrain_done = True

                actor = None
                if (
                    mixed_ready
                    and local_it >= args.wm_warmup_iters
                    and global_it % args.actor_every == 0
                    and replay.size >= HISTORY
                ):
                    actor = actor_critic_update(
                        policy,
                        wm,
                        critic,
                        target_critic,
                        opt_pi,
                        opt_v,
                        replay,
                        bank,
                        args.actor_batch,
                        args.actor_horizon,
                        args.gamma,
                        args.lam,
                        args.critic_updates,
                        args.critic_tau,
                        args.actor_min_survival,
                        collision_barrier,
                        dev,
                    )
                    if actor is not None:
                        update_policy_ema(
                            ema_policy,
                            policy,
                            args.ema_halflife,
                        )

                exam_failed_rate = ""
                if (
                    env.curriculum is not None
                    and args.exam_every > 0
                    and (local_it + 1) % args.exam_every == 0
                ):
                    clips = exam_clip_ids(
                        bank,
                        args.exam_clips,
                        dev,
                    )
                    exam = world_model_exam(
                        policy,
                        wm,
                        bank,
                        env.motion,
                        env.robot_id,
                        clips,
                        args.exam_horizon,
                        dev,
                        risk_threshold=args.exam_risk,
                    )
                    exam_failed_rate = exam["failed_rate"]
                    catastrophic_exam = (
                        exam["failed_rate"] > 0.95
                        and exam["mean_peak_risk"] > 0.90
                    )
                    if catastrophic_exam and not wm_restored:
                        wm.load_state_dict(
                            {
                                key: value.to(dev)
                                for key, value in wm_block_backup.items()
                            },
                        )
                        opt_wm = torch.optim.AdamW(
                            wm.parameters(),
                            lr=args.wm_lr,
                            weight_decay=0.0,
                        )
                        wm_restored = True
                        exam_recent.clear()
                        env.curriculum.set_exam_flags(
                            torch.zeros(
                                0,
                                dtype=torch.long,
                                device=dev,
                            ),
                        )
                    elif not catastrophic_exam:
                        exam_recent.append(exam["failed_bins"])
                        del exam_recent[:-args.review_recent]
                        flags = (
                            torch.cat(exam_recent)
                            if exam_recent else torch.zeros(
                                0,
                                dtype=torch.long,
                                device=dev,
                            )
                        )
                        env.curriculum.set_exam_flags(flags)
                    print(
                        f"world-model exam {robot_name}: "
                        f"{exam['failed_clips']}/{exam['clips']} fail, "
                        f"mean risk {exam['mean_peak_risk']:.4f}"
                        + (" [restored block start]" if catastrophic_exam else ""),
                        flush=True,
                    )

                row = {
                    "global_iter": global_it,
                    "robot": robot_name,
                    "vector_step": counts["vector_steps"],
                    "env_steps": counts["env_steps"],
                    "wall_seconds": (
                        wall_offset + time.monotonic() - started
                    ),
                    "collect_reward": collect["reward"],
                    "collect_term_rate": collect["term_rate"],
                    "collect_done_rate": collect["done_rate"],
                    "collect_clamp_fraction": collect["clamp_fraction"],
                    "wm_loss": wm_loss,
                    "wm_last_mse": wm_last_mse,
                    "actor_objective": actor["actor_objective"] if actor else "",
                    "imagined_return": actor["imagined_return"] if actor else "",
                    "imagined_survival": actor["imagined_survival"] if actor else "",
                    "collision_cost": actor["collision_cost"] if actor else "",
                    "actor_grad_norm": actor["actor_grad_norm"] if actor else "",
                    "critic_loss": actor["critic_loss"] if actor else "",
                    "critic_explained_variance": (
                        actor["critic_explained_variance"] if actor else ""
                    ),
                    "exam_failed_rate": exam_failed_rate,
                    "eval_step_reward": "",
                    "eval_termination_rate": "",
                    "eval_survival_rate": "",
                }
                writer.writerow(row)
                if (local_it + 1) % args.log_every == 0 or local_it == 0:
                    actor_text = (
                        f" actor {actor['actor_objective']:.4f} "
                        f"surv {actor['imagined_survival']:.3f} "
                        f"clear {actor['collision_cost']:.5f} "
                        f"v {actor['critic_loss']:.4f}"
                        if actor else ""
                    )
                    print(
                        f"{robot_name} {local_it + 1}/{args.block_iters} | "
                        f"env {counts['env_steps']} | "
                        f"r {collect['reward']:.4f} "
                        f"term {collect['term_rate']:.3f} "
                        f"wm {wm_loss:.4f}{actor_text}",
                        flush=True,
                    )
                if (
                    args.checkpoint_every > 0
                    and global_it % args.checkpoint_every == 0
                ):
                    save_checkpoint(
                        out,
                        policy,
                        ema_policy,
                        wm,
                        critic,
                        target_critic,
                        profiles,
                        args,
                        counts,
                        history_summary,
                        started,
                        progress=progress_snapshot(
                            robot_name,
                            local_it + 1,
                        ),
                        optimizers=optimizer_snapshot(),
                        wall_offset=wall_offset,
                        collision_barrier=collision_barrier,
                    )

            curriculum_cache[robot_name] = {
                "failures": (
                    env.curriculum.failures.detach().cpu().clone()
                ),
                "visits": (
                    env.curriculum.visits.detach().cpu().clone()
                ),
                "exam_flags": (
                    env.curriculum.exam_flags.detach().cpu().clone()
                ),
                "steps": int(env.curriculum.steps),
            }
            if (
                chunk_end >= args.block_iters
                and robot_name not in completed_robots
            ):
                result = rollout_eval(
                    policy,
                    env,
                    args.eval_steps,
                    dev,
                )
                history_summary[robot_name] = result
                writer.writerow(
                    {
                        "global_iter": counts["iteration"],
                        "robot": robot_name,
                        "vector_step": counts["vector_steps"],
                        "env_steps": counts["env_steps"],
                        "wall_seconds": (
                            wall_offset + time.monotonic() - started
                        ),
                        "collect_reward": "",
                        "collect_term_rate": "",
                        "collect_done_rate": "",
                        "collect_clamp_fraction": "",
                        "wm_loss": "",
                        "wm_last_mse": "",
                        "actor_objective": "",
                        "imagined_return": "",
                        "imagined_survival": "",
                        "collision_cost": "",
                        "actor_grad_norm": "",
                        "critic_loss": "",
                        "critic_explained_variance": "",
                        "exam_failed_rate": "",
                        "eval_step_reward": result["mean_step_reward"],
                        "eval_termination_rate": result["termination_rate"],
                        "eval_survival_rate": result["survival_rate"],
                    },
                )
                print(
                    f"eval {robot_name}: "
                    f"reward {result['mean_step_reward']:.4f}, "
                    f"survival {result['survival_rate']:.4f}, "
                    f"termination {result['termination_rate']:.4f}",
                    flush=True,
                )
                robot_iters[robot_name] = args.block_iters
                completed_robots.add(robot_name)
                save_checkpoint(
                    out,
                    policy,
                    ema_policy,
                    wm,
                    critic,
                    target_critic,
                    profiles,
                    args,
                    counts,
                    history_summary,
                    started,
                    progress=progress_snapshot(),
                    optimizers=optimizer_snapshot(),
                    wall_offset=wall_offset,
                    collision_barrier=collision_barrier,
                )

    save_checkpoint(
        out,
        policy,
        ema_policy,
        wm,
        critic,
        target_critic,
        profiles,
        args,
        counts,
        history_summary,
        started,
        final=True,
        progress=progress_snapshot(),
        optimizers=optimizer_snapshot(),
        wall_offset=wall_offset,
        collision_barrier=collision_barrier,
    )
    summary = {
        "iterations": counts["iteration"],
        "vector_steps": counts["vector_steps"],
        "environment_steps": counts["env_steps"],
        "wall_seconds": wall_offset + time.monotonic() - started,
        "robots": args.robots,
        "eval": history_summary,
        "checkpoint": str(out / "final.pt"),
        "policy_checkpoint": str(out / "final_policy.pt"),
        "ema_policy_checkpoint": str(out / "final_ema_policy.pt"),
        "complete_robot_blocks": len(history_summary),
        "completed_robots": progress_snapshot()["completed_robots"],
        "robot_iters": robot_iters,
        "mix_block_iters": args.mix_block_iters,
        "sampling": (
            "robot-balanced-random-mixed-replay"
            if args.mix_block_iters > 0
            else "sequential-robot-blocks"
        ),
        "target_iterations": args.block_iters * len(args.robots),
        "remaining_iterations": max(
            args.block_iters * len(args.robots)
            - counts["iteration"],
            0,
        ),
        "note": (
            "Shared policy/world-model/critic RL on real "
            "Newton/MuJoCo-Warp physics. Iterations and environment steps "
            "reported here are measured, not projected."
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log_f.close()
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
