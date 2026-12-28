#!/usr/bin/env python3
"""Evaluate a saved 13-robot conditioned policy on held-out BONES-SEED clips."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metarobot.dataset import UniversalMotionSampler  # noqa: E402
from metarobot.model import RobotConditionedPolicy  # noqa: E402
from scripts.train_universal import evaluate  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--motion-dir", default="/home/ding/main/Program/Q1-MimicNow-Community/data/bones_seed/q1_50hz")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--batches", type=int, default=64)
    p.add_argument("--noise", type=float, default=0.1)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    ck = torch.load(args.checkpoint, map_location="cuda:0", weights_only=False)
    arch = ck["architecture"]
    model = RobotConditionedPolicy(
        num_robots=arch["num_robots"],
        embedding_dim=arch["embedding_dim"],
        hidden=tuple(arch["hidden"]),
        encoder_hidden=tuple(arch["encoder_hidden"]),
        latent_dim=arch["latent_dim"],
    ).to("cuda:0")
    model.load_state_dict(ck["model"])
    profiles = ROOT / "data/profiles.json"
    profiles.write_text(json.dumps(ck["profiles"], indent=2) + "\n")
    sampler = UniversalMotionSampler(args.motion_dir, profiles, "cuda:0", seed=123)
    metrics, counts = evaluate(model, sampler, args.batches, args.batch_size, args.noise)
    emb = model.robot_embedding.weight.detach().float()
    norm = emb / emb.norm(dim=-1, keepdim=True)
    similarity = norm @ norm.T
    off_diag = similarity[~torch.eye(len(emb), dtype=torch.bool, device=emb.device)]
    metrics["embedding_mean_off_diagonal_cosine"] = float(off_diag.mean())
    metrics["embedding_max_off_diagonal_cosine"] = float(off_diag.max())
    metrics["valid_slots_seen"] = counts
    metrics["checkpoint_step"] = ck["step"]
    Path(args.output).write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
