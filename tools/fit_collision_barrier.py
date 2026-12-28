#!/usr/bin/env python3
"""Fit the 13-robot self-clearance network from exact MuJoCo geometry distances."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metarobot.collision import RobotCollisionBarrier  # noqa: E402
from metarobot.rl_models import RobotTensorBank  # noqa: E402

DMAX = 0.12
PAIR_RANGE = (-0.08, 0.10)


def _collision_geom_map(model):
    geoms = [
        g for g in range(model.ngeom)
        if (
            model.geom_contype[g]
            or model.geom_conaffinity[g]
            or int(model.geom_group[g]) == 3
        )
    ]
    by_body = {}
    for g in geoms:
        by_body.setdefault(int(model.geom_bodyid[g]), []).append(g)
    return by_body


def _geom_pairs_for_bodies(model, body_a, body_b, geoms_a, geoms_b):
    pairs = []
    for a in geoms_a:
        for b in geoms_b:
            if (
                (
                    int(model.geom_group[a]) == 3
                    and int(model.geom_group[b]) == 3
                )
                or
                (model.geom_contype[a] & model.geom_conaffinity[b])
                or (model.geom_contype[b] & model.geom_conaffinity[a])
            ):
                pairs.append((a, b))
    return pairs


def _candidate_body_pairs(model):
    by_body = _collision_geom_map(model)
    bodies = sorted(b for b in by_body if b != 0)
    candidates = []
    for i, a in enumerate(bodies):
        for b in bodies[i + 1:]:
            if int(model.body_rootid[a]) != int(model.body_rootid[b]):
                continue
            if (
                int(model.body_parentid[a]) == b
                or int(model.body_parentid[b]) == a
            ):
                continue
            geom_pairs = _geom_pairs_for_bodies(
                model,
                a,
                b,
                by_body[a],
                by_body[b],
            )
            if geom_pairs:
                candidates.append((a, b, geom_pairs))
    return candidates


def _set_qpos(model, data, profile, qcanonical):
    qpos = model.qpos0.copy()
    for item in profile["actuators"]:
        slot = int(item["canonical_slot"])
        address = int(item["qpos_address"])
        qpos[address] = float(qcanonical[slot])
    data.qpos[:] = qpos


def _label_candidates(model, data, mujoco, profile, q_canonical, candidates):
    out = np.full(
        (len(q_canonical), len(candidates)),
        DMAX,
        dtype=np.float32,
    )
    for row, q in enumerate(q_canonical):
        _set_qpos(model, data, profile, q)
        mujoco.mj_kinematics(model, data)
        for p_idx, (_, _, geom_pairs) in enumerate(candidates):
            best = DMAX
            for ga, gb in geom_pairs:
                bound = model.geom_rbound[ga] + model.geom_rbound[gb]
                center_dist = np.linalg.norm(
                    data.geom_xpos[ga] - data.geom_xpos[gb],
                )
                if center_dist - bound >= best:
                    continue
                distance = mujoco.mj_geomDistance(
                    model,
                    data,
                    int(ga),
                    int(gb),
                    min(DMAX, best + 1e-5),
                    None,
                )
                best = min(best, float(distance))
            out[row, p_idx] = best
    return out


def _label_selected(model, data, mujoco, profile, q_canonical, selected):
    out = np.full(
        (len(q_canonical), len(selected)),
        DMAX,
        dtype=np.float32,
    )
    for row, q in enumerate(q_canonical):
        _set_qpos(model, data, profile, q)
        mujoco.mj_kinematics(model, data)
        for p_idx, (_, _, geom_pairs) in enumerate(selected):
            best = DMAX
            for ga, gb in geom_pairs:
                bound = model.geom_rbound[ga] + model.geom_rbound[gb]
                center_dist = np.linalg.norm(
                    data.geom_xpos[ga] - data.geom_xpos[gb],
                )
                if center_dist - bound >= best:
                    continue
                distance = mujoco.mj_geomDistance(
                    model,
                    data,
                    int(ga),
                    int(gb),
                    min(DMAX, best + 1e-5),
                    None,
                )
                best = min(best, float(distance))
            out[row, p_idx] = best
    return out


def _is_leg_pair(name_a, name_b):
    def leg(name):
        n = name.lower()
        return any(k in n for k in ("hip", "knee", "ankle", "thigh", "shin", "foot"))

    def side(name):
        n = name.lower()
        if "left" in n or n.startswith(("fl_", "rl_")):
            return "left"
        if "right" in n or n.startswith(("fr_", "rr_")):
            return "right"
        return ""

    sa, sb = side(name_a), side(name_b)
    return leg(name_a) and leg(name_b) and sa and sb and sa != sb


def _fit_one(task):
    import mujoco

    profile, q_train, q_val, max_pairs = task
    model = mujoco.MjModel.from_xml_path(profile["model_path"])
    data = mujoco.MjData(model)
    candidates = _candidate_body_pairs(model)
    if len(candidates) < max_pairs:
        raise RuntimeError(
            f"{profile['name']}: only {len(candidates)} candidate body pairs",
        )

    # Pilot a spread of motion and uniform samples, then keep the 32 pairs
    # that come closest and are therefore relevant to self-clearance.
    pilot_idx = np.linspace(
        0,
        len(q_train) - 1,
        num=min(320, len(q_train)),
    ).astype(np.int64)
    pilot = _label_candidates(
        model,
        data,
        mujoco,
        profile,
        q_train[pilot_idx],
        candidates,
    )
    ranking = np.argsort(pilot.min(0))[:max_pairs]
    selected = [candidates[int(i)] for i in ranking]
    names = [
        (
            model.body(a).name,
            model.body(b).name,
        )
        for a, b, _ in selected
    ]
    leg_flags = [_is_leg_pair(a, b) for a, b in names]
    y_train = _label_selected(
        model,
        data,
        mujoco,
        profile,
        q_train,
        selected,
    )
    y_val = _label_selected(
        model,
        data,
        mujoco,
        profile,
        q_val,
        selected,
    )
    return {
        "robot": profile["name"],
        "q_train": q_train,
        "y_train": y_train,
        "q_val": q_val,
        "y_val": y_val,
        "pairs": names,
        "leg_flags": leg_flags,
    }


def _sample_qs(bank, profile, rng, n_motion, n_uniform):
    rid = int(profile["id"])
    robot_ids = torch.full((n_motion,), rid, dtype=torch.long)
    frames = bank.sample_frames(n_motion, validation=False)
    q = bank.reference_state(frames, robot_ids)[4].cpu().numpy()
    q = q + rng.normal(size=q.shape) * rng.choice(
        [0.0, 0.05, 0.12, 0.25],
        size=(n_motion, 1),
    )
    lo = np.asarray(profile["q_lo"], np.float32)
    hi = np.asarray(profile["q_hi"], np.float32)
    mask = np.asarray(profile["action_mask"], np.float32)
    q = np.clip(q, lo, hi)
    uniform = lo + (hi - lo) * rng.random((n_uniform, 32))
    q = np.concatenate((q, np.where(mask > 0, uniform, 0.0)), 0)
    return q.astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profiles", default=str(ROOT / "data/profiles.json"))
    p.add_argument(
        "--motion-dir",
        default="/home/ding/main/Program/Q1-MimicNow-Community/data/bones_seed/q1_50hz",
    )
    p.add_argument(
        "--output",
        default=str(ROOT / "weights/collision_barrier.pt"),
    )
    p.add_argument("--max-pairs", type=int, default=32)
    p.add_argument("--train-motion", type=int, default=12000)
    p.add_argument("--train-uniform", type=int, default=2000)
    p.add_argument("--val-motion", type=int, default=1500)
    p.add_argument("--val-uniform", type=int, default=500)
    p.add_argument("--workers", type=int, default=13)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--hidden", type=int, nargs="+", default=[512, 512, 512])
    p.add_argument("--embedding-dim", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    profiles = json.loads(Path(args.profiles).read_text())["robots"]
    bank = RobotTensorBank(args.profiles, args.motion_dir, "cpu")

    tasks = []
    for profile in profiles:
        q_train = _sample_qs(
            bank,
            profile,
            rng,
            args.train_motion,
            args.train_uniform,
        )
        q_val = _sample_qs(
            bank,
            profile,
            rng,
            args.val_motion,
            args.val_uniform,
        )
        tasks.append((profile, q_train, q_val, args.max_pairs))

    started = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(_fit_one, tasks):
            results.append(result)
            print(
                f"labelled {result['robot']}: "
                f"{len(result['q_train'])} train, "
                f"{len(result['q_val'])} val",
                flush=True,
            )
    results.sort(key=lambda x: next(
        p["id"] for p in profiles if p["name"] == x["robot"]
    ))
    print(f"exact MuJoCo geometry labels in {time.time() - started:.1f}s", flush=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = RobotCollisionBarrier(
        profiles,
        max_pairs=args.max_pairs,
        embedding_dim=args.embedding_dim,
        hidden=tuple(args.hidden),
    ).to(device)
    pair_names = [x["pairs"] for x in results]
    leg_flags = [x["leg_flags"] for x in results]
    model.set_pairs(pair_names, leg_flags)

    q_train = torch.from_numpy(
        np.concatenate([x["q_train"] for x in results]),
    ).to(device)
    y_train = torch.from_numpy(
        np.concatenate([x["y_train"] for x in results]),
    ).clamp(*PAIR_RANGE).to(device)
    rid_train = torch.cat([
        torch.full(
            (len(x["q_train"]),),
            int(profiles[i]["id"]),
            dtype=torch.long,
        )
        for i, x in enumerate(results)
    ]).to(device)
    q_val = torch.from_numpy(
        np.concatenate([x["q_val"] for x in results]),
    ).to(device)
    y_val = torch.from_numpy(
        np.concatenate([x["y_val"] for x in results]),
    ).clamp(*PAIR_RANGE).to(device)
    rid_val = torch.cat([
        torch.full(
            (len(x["q_val"]),),
            int(profiles[i]["id"]),
            dtype=torch.long,
        )
        for i, x in enumerate(results)
    ]).to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=2e-3,
        weight_decay=0.0,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=3e-3,
        total_steps=args.steps,
    )
    for step in range(args.steps):
        index = torch.randint(0, len(q_train), (args.batch,), device=device)
        pred = model(q_train[index], rid_train[index])
        target = y_train[index]
        mask = model.pair_mask[rid_train[index]]
        weight = mask * (1.0 + 4.0 * (target < 0.06).float())
        loss = (
            torch.nn.functional.smooth_l1_loss(
                pred,
                target,
                beta=0.005,
                reduction="none",
            )
            * weight
        ).sum() / weight.sum().clamp_min(1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
        if step % 1000 == 0 or step == args.steps - 1:
            with torch.no_grad():
                pred_val = model(q_val, rid_val)
                mask_val = model.pair_mask[rid_val] > 0.5
                error = (pred_val - y_val).abs()[mask_val]
                near = mask_val & (y_val < 0.06)
                print(
                    f"step {step}: mae {1e3 * error.mean():.2f} mm, "
                    f"near {1e3 * (pred_val - y_val).abs()[near].mean():.2f} mm",
                    flush=True,
                )

    with torch.no_grad():
        pred_val = model(q_val, rid_val)
        error = (pred_val - y_val).abs()
        mask_val = model.pair_mask[rid_val] > 0.5
        near = mask_val & (y_val < 0.06)
        mae = float(error[mask_val].mean())
        near_mae = float(error[near].mean())
        p99 = float(error[near].quantile(0.99))
        per_robot = {}
        for i, result in enumerate(results):
            selected = rid_val == int(profiles[i]["id"])
            robot_error = error[selected][mask_val[selected]]
            per_robot[result["robot"]] = {
                "near_contact_mae_m": float(
                    error[
                        selected[:, None] & (y_val < 0.06)
                    ].mean(),
                ),
                "pairs": result["pairs"],
                "structural": [
                    pair for pair, flag in zip(
                        result["pairs"],
                        np.asarray(result["y_val"]).max(0) < 0.03,
                    ) if flag
                ],
            }
            print(
                f"{result['robot']}: near-contact MAE "
                f"{1e3 * per_robot[result['robot']]['near_contact_mae_m']:.2f} mm",
                flush=True,
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": RobotCollisionBarrier.architecture,
            "state": model.cpu().state_dict(),
            "max_pairs": args.max_pairs,
            "embedding_dim": args.embedding_dim,
            "hidden": list(args.hidden),
            "pair_names": pair_names,
            "pair_is_leg": leg_flags,
            "mean_abs_error_m": mae,
            "near_contact_mae_m": near_mae,
            "near_contact_p99_m": p99,
            "per_robot": per_robot,
            "train_samples": int(len(q_train)),
            "val_samples": int(len(q_val)),
        },
        output,
    )
    print(
        f"saved {output}: near-contact MAE "
        f"{1e3 * near_mae:.2f} mm, p99 {1e3 * p99:.1f} mm, "
        f"total {time.time() - started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
