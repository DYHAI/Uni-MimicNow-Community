#!/usr/bin/env python3
"""Generate training-curve and closed-loop per-robot comparison figures."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metarobot.canonical import ROBOT_NAMES  # noqa: E402


def moving_average(x, window):
    if len(x) < 2:
        return x
    window = min(window, len(x))
    kernel = np.ones(window) / window
    padded = np.pad(x, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def training_plot(log_path: Path, output: Path):
    rows = []
    with log_path.open() as f:
        for row in csv.DictReader(f):
            if not row["collect_reward"]:
                continue
            rows.append(row)
    if not rows:
        raise ValueError(f"No training rows in {log_path}")
    steps = np.asarray([int(r["env_steps"]) for r in rows])
    reward = np.asarray([float(r["collect_reward"]) for r in rows])
    term = np.asarray([float(r["collect_term_rate"]) for r in rows])
    wm = np.asarray([float(r["wm_loss"]) for r in rows])
    actor_rows = [r for r in rows if r["actor_objective"]]
    actor_steps = np.asarray([int(r["env_steps"]) for r in actor_rows])
    objective = np.asarray([float(r["actor_objective"]) for r in actor_rows])
    survival = np.asarray([float(r["imagined_survival"]) for r in actor_rows])
    critic = np.asarray([float(r["critic_loss"]) for r in actor_rows])

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    axes = axes.ravel()
    axes[0].plot(steps, reward, alpha=0.25, color="#2563eb")
    axes[0].plot(
        steps,
        moving_average(reward, 20),
        color="#1d4ed8",
        linewidth=2,
    )
    axes[0].set_title("Real-physics collection reward")
    axes[0].set_xlabel("Environment steps")

    axes[1].plot(steps, term, alpha=0.25, color="#dc2626")
    axes[1].plot(
        steps,
        moving_average(term, 20),
        color="#b91c1c",
        linewidth=2,
    )
    axes[1].set_title("Real-physics termination rate")
    axes[1].set_xlabel("Environment steps")

    axes[2].plot(steps, np.maximum(wm, 1e-6), alpha=0.25, color="#059669")
    axes[2].plot(
        steps,
        moving_average(np.maximum(wm, 1e-6), 20),
        color="#047857",
        linewidth=2,
    )
    axes[2].set_yscale("log")
    axes[2].set_title("World-model normalized loss")
    axes[2].set_xlabel("Environment steps")

    axes[3].plot(actor_steps, objective, alpha=0.25, color="#7c3aed")
    axes[3].plot(
        actor_steps,
        moving_average(objective, 20),
        color="#6d28d9",
        linewidth=2,
    )
    axes[3].set_title("Imagined actor objective")
    axes[3].set_xlabel("Environment steps")

    axes[4].plot(actor_steps, survival, alpha=0.25, color="#ea580c")
    axes[4].plot(
        actor_steps,
        moving_average(survival, 20),
        color="#c2410c",
        linewidth=2,
    )
    axes[4].set_ylim(0, 1.02)
    axes[4].set_title("Imagined survival at horizon")
    axes[4].set_xlabel("Environment steps")

    axes[5].plot(actor_steps, critic, alpha=0.25, color="#0891b2")
    axes[5].plot(
        actor_steps,
        moving_average(critic, 20),
        color="#0e7490",
        linewidth=2,
    )
    axes[5].set_yscale("log")
    axes[5].set_title("Twin-critic λ-return loss")
    axes[5].set_xlabel("Environment steps")
    for ax in axes:
        ax.grid(alpha=0.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def evaluation_plot(eval_path: Path, output: Path):
    payload = json.loads(eval_path.read_text())
    names = list(payload["results"])
    robots = [r for r in ROBOT_NAMES if r in payload["results"][names[0]]]
    x = np.arange(len(robots))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), constrained_layout=True)
    width = 0.8 / max(len(names), 1)
    colors = ["#64748b", "#2563eb", "#059669", "#d97706"]
    for i, name in enumerate(names):
        returns = [
            payload["results"][name][r]["normalized_return"]
            for r in robots
        ]
        survival = [
            payload["results"][name][r]["mean_survival_fraction"]
            for r in robots
        ]
        offset = (i - (len(names) - 1) / 2) * width
        axes[0].bar(
            x + offset,
            returns,
            width,
            label=name,
            color=colors[i % len(colors)],
        )
        axes[1].bar(
            x + offset,
            survival,
            width,
            label=name,
            color=colors[i % len(colors)],
        )
    short = [
        r.replace("toddlerbot_", "toddler_")
        .replace("pndbotics_", "")
        .replace("apptronik_", "")
        .replace("berkeley_", "")
        .replace("qyro_", "")
        .replace("unitree_", "")
        .replace("_humanoid", "")
        .replace("_lite", "")
        for r in robots
    ]
    for ax, title in zip(
        axes,
        (
            "Held-out closed-loop normalized return",
            "Held-out mean survival fraction",
        ),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=40, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
    axes[1].set_ylim(
        0,
        max(
            0.05,
            max(
                payload["results"][name][r]["mean_survival_fraction"]
                for name in names for r in robots
            ) * 1.2,
        ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", required=True)
    p.add_argument("--eval", required=True)
    p.add_argument(
        "--train-output",
        default="docs/rl_training_curve.png",
    )
    p.add_argument(
        "--eval-output",
        default="docs/rl_per_robot_eval.png",
    )
    args = p.parse_args()
    training_plot(Path(args.log), Path(args.train_output))
    evaluation_plot(Path(args.eval), Path(args.eval_output))
    print(args.train_output)
    print(args.eval_output)


if __name__ == "__main__":
    main()
