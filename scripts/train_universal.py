#!/usr/bin/env python3
"""Train one robot-conditioned policy over 13 robots with masked action outputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metarobot.canonical import ROBOT_NAMES  # noqa: E402
from metarobot.dataset import UniversalMotionSampler  # noqa: E402
from metarobot.model import RobotConditionedPolicy  # noqa: E402


@torch.no_grad()
def evaluate(model, sampler, batches: int, batch_size: int, noise: float):
    model.eval()
    totals = torch.zeros(len(ROBOT_NAMES), 4, device=sampler.device)
    for _ in range(batches):
        batch = sampler.sample(batch_size, validation=True, noise=noise)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(
                batch["obs_hist"], batch["goal"], batch["robot_ids"],
                batch["joint_mask"], batch["actuator_mask"],
            ).float()
        mask = batch["actuator_mask"]
        abs_err = (pred - batch["target_action"]).abs() * mask
        sq_err = (pred - batch["target_action"]).square() * mask
        rad_err = abs_err * batch["scale_action"]
        robot = batch["robot_ids"]
        for r in range(len(ROBOT_NAMES)):
            sel = robot == r
            if not bool(sel.any()):
                continue
            n = mask[sel].sum()
            totals[r, 0] += abs_err[sel].sum()
            totals[r, 1] += sq_err[sel].sum()
            totals[r, 2] += rad_err[sel].sum()
            totals[r, 3] += n
    metrics = {}
    valid_mae, valid_rmse, valid_rad, valid_n = 0.0, 0.0, 0.0, 0.0
    for r, name in enumerate(ROBOT_NAMES):
        n = max(float(totals[r, 3]), 1.0)
        mae = float(totals[r, 0] / n)
        rmse = float(torch.sqrt(totals[r, 1] / n))
        rad = float(totals[r, 2] / n)
        metrics[name] = {"masked_action_mae": mae, "masked_action_rmse": rmse, "joint_mae_rad": rad}
        valid_mae += float(totals[r, 0])
        valid_rmse += float(totals[r, 1])
        valid_rad += float(totals[r, 2])
        valid_n += float(totals[r, 3])
    valid_n = max(valid_n, 1.0)
    return {
        "masked_action_mae": valid_mae / valid_n,
        "masked_action_rmse": float(torch.sqrt(torch.tensor(valid_rmse / valid_n))),
        "joint_mae_rad": valid_rad / valid_n,
        "per_robot": metrics,
    }, totals[:, 3].cpu().tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profiles", default=str(ROOT / "data/profiles.json"))
    p.add_argument("--motion-dir", default="/home/ding/main/Program/Q1-MimicNow-Community/data/bones_seed/q1_50hz")
    p.add_argument("--output-dir", default=str(ROOT / "runs/universal13"))
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--embedding-dim", type=int, default=64)
    p.add_argument("--hidden", type=int, nargs="+", default=[2048, 1024, 512, 256])
    p.add_argument("--encoder-hidden", type=int, nargs="+", default=[1024, 512, 256])
    p.add_argument("--noise", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", help="Resume from a saved universal checkpoint")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = "cuda:0"
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    sampler = UniversalMotionSampler(args.motion_dir, args.profiles, dev, args.seed)
    model = RobotConditionedPolicy(
        embedding_dim=args.embedding_dim,
        hidden=tuple(args.hidden),
        encoder_hidden=tuple(args.encoder_hidden),
    ).to(dev)
    if args.resume:
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.03)
    log_path = out / "train_log.csv"
    if not log_path.exists():
        log_path.write_text(
            "step,wall_s,loss,action_loss,aux_loss,lr,masked_action_mae,joint_mae_rad\n"
        )
    log_f = log_path.open("a", buffering=1)
    best = float("inf")
    started = time.monotonic()
    for step in range(1, args.steps + 1):
        model.train()
        batch = sampler.sample(args.batch_size, validation=False, noise=args.noise)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred, aux = model(
                batch["obs_hist"], batch["goal"], batch["robot_ids"],
                batch["joint_mask"], batch["actuator_mask"],
                update_norm=True, return_aux=True,
            )
        pred = pred.float()
        mask = batch["actuator_mask"]
        target = batch["target_action"]
        action_loss = ((pred - target).square() * mask).sum() / mask.sum().clamp_min(1.0)
        aux_loss = F.cross_entropy(aux["robot_logits"].float(), batch["robot_ids"])
        loss = action_loss + 0.02 * aux_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step % args.log_every == 0 or step == args.steps:
            mae = float((((pred - target).abs() * mask).sum() / mask.sum().clamp_min(1.0)).detach())
            rad = float((((pred - target).abs() * mask * batch["scale_action"]).sum() / mask.sum().clamp_min(1.0)).detach())
            loss_value, action_value, aux_value = map(
                lambda x: float(x.detach()), (loss, action_loss, aux_loss),
            )
            row = [step, time.monotonic() - started, loss_value, action_value, aux_value,
                   scheduler.get_last_lr()[0], mae, rad]
            log_f.write(",".join(f"{x:.8g}" if isinstance(x, (float, int)) else str(x) for x in row) + "\n")
            print(f"step {step}/{args.steps} | {time.monotonic() - started:.1f} s | "
                  f"loss {loss_value:.4f} action {action_value:.4f} aux {aux_value:.4f} | "
                  f"masked MAE {mae:.4f} | joint MAE {rad:.4f} rad", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            eval_started = time.monotonic()
            metrics, counts = evaluate(model, sampler, args.eval_batches, args.batch_size, args.noise)
            metrics["step"] = step
            metrics["evaluation_s"] = time.monotonic() - eval_started
            metrics["valid_slots_seen"] = counts
            (out / "latest_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
            print(f"eval {step}: action MAE {metrics['masked_action_mae']:.4f}, "
                  f"joint MAE {metrics['joint_mae_rad']:.4f} rad, {metrics['evaluation_s']:.1f} s", flush=True)
            score = metrics["masked_action_mae"]
            if score < best:
                best = score
                checkpoint = {
                    "checkpoint_type": "metarobot_policy",
                    "architecture": {
                        "name": model.architecture,
                        "num_robots": model.num_robots,
                        "embedding_dim": model.embedding_dim,
                        "hidden": list(model.hidden),
                        "encoder_hidden": list(model.encoder_hidden),
                        "latent_dim": model.latent_dim,
                    },
                    "step": step,
                    "metrics": metrics,
                    "profiles": json.loads(Path(args.profiles).read_text()),
                    "model": model.state_dict(),
                }
                torch.save(checkpoint, out / "best.pt")
                (out / "best_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    checkpoint = {
        "checkpoint_type": "metarobot_policy",
        "architecture": {
            "name": model.architecture,
            "num_robots": model.num_robots,
            "embedding_dim": model.embedding_dim,
            "hidden": list(model.hidden),
            "encoder_hidden": list(model.encoder_hidden),
            "latent_dim": model.latent_dim,
        },
        "step": args.steps,
        "metrics": json.loads((out / "latest_metrics.json").read_text()),
        "profiles": json.loads(Path(args.profiles).read_text()),
        "model": model.state_dict(),
    }
    torch.save(checkpoint, out / "final.pt")
    summary = {
        "steps": args.steps,
        "wall_seconds": time.monotonic() - started,
        "best_masked_action_mae": best,
        "robots": len(ROBOT_NAMES),
        "clips": sampler.num_clips,
        "train_clips": len(sampler.train_clips),
        "validation_clips": len(sampler.val_clips),
        "metrics": json.loads((out / "latest_metrics.json").read_text()),
        "checkpoint": "final.pt",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
