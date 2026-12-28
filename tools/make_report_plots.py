#!/usr/bin/env python3
"""Generate mask, training and per-robot evaluation figures for the README."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    profiles = json.loads((ROOT / "data/profiles.json").read_text())["robots"]
    metrics = json.loads((ROOT / "results/universal13_30k/full_eval.json").read_text())

    fig, ax = plt.subplots(figsize=(12, 5.5))
    masks = np.asarray([p["action_mask"] for p in profiles])
    ax.imshow(masks, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_yticks(range(len(profiles)), [p["name"] for p in profiles])
    ax.set_xticks(range(32), [str(i) for i in range(32)], fontsize=7)
    ax.set_xlabel("Canonical humanoid slot")
    ax.set_ylabel("Robot profile")
    ax.set_title("Actuator masks: one shared 32-slot action head for 13 robots")
    fig.tight_layout()
    fig.savefig(out / "robot_action_masks.png", dpi=160)
    plt.close(fig)

    rows = list(csv.DictReader((ROOT / "results/universal13_30k/train_log.csv").open()))
    step = np.asarray([int(r["step"]) for r in rows])
    loss = np.asarray([float(r["loss"]) for r in rows])
    mae = np.asarray([float(r["masked_action_mae"]) for r in rows])
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(step, loss, label="training loss", lw=1.5)
    ax.plot(step, mae, label="masked action MAE", lw=1.2, alpha=.8)
    ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss / normalized MAE (log)")
    ax.grid(alpha=.25)
    ax.legend()
    ax.set_title("13-robot conditioned policy training")
    fig.tight_layout()
    fig.savefig(out / "training_curve.png", dpi=160)
    plt.close(fig)

    per = metrics["per_robot"]
    names = [p["name"] for p in profiles]
    rmse = [per[n]["masked_action_rmse"] for n in names]
    order = np.argsort(rmse)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(np.arange(len(names)), [rmse[i] for i in order],
           color=plt.cm.viridis(np.linspace(.25, .85, len(names))))
    ax.set_xticks(np.arange(len(names)), [names[i] for i in order], rotation=35, ha="right")
    ax.set_ylabel("Held-out masked action RMSE")
    ax.set_title("Per-robot validation error of the single shared policy")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(out / "per_robot_evaluation.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
