#!/usr/bin/env python3
"""Print live progress, throughput and ETA for a resumable MimicNow-RL run."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def human_duration(seconds: float) -> str:
    seconds = max(float(seconds), 0.0)
    hours, rem = divmod(int(seconds), 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run",
        default="runs/unimimicnow_rl_mixed_13x5100",
    )
    args = p.parse_args()
    run = Path(args.run)
    run_args = json.loads((run / "args.json").read_text())
    target = (
        len(run_args["robots"])
        * int(run_args["block_iters"])
    )

    rows = []
    log_path = run / "train_log.csv"
    if log_path.exists():
        with log_path.open() as f:
            rows = [
                row for row in csv.DictReader(f)
                if row.get("collect_reward")
            ]
    if not rows:
        print("No completed training iterations yet.")
        return

    last = rows[-1]
    iteration = int(last["global_iter"])
    robust = rows[-min(256, len(rows)):]
    if len(robust) >= 2:
        elapsed = (
            float(robust[-1]["wall_seconds"])
            - float(robust[0]["wall_seconds"])
        )
        delta_iter = (
            int(robust[-1]["global_iter"])
            - int(robust[0]["global_iter"])
        )
        rate = delta_iter / elapsed if elapsed > 0 else 0.0
    else:
        rate = 0.0
    remaining = max(target - iteration, 0)
    eta = remaining / rate if rate > 0 else float("inf")

    if run_args.get("mix_block_iters", 0) > 0:
        robot = last["robot"]
        local_iter = Counter(
            row["robot"] for row in rows
        )[robot]
        sampling = "mixed-random"
    else:
        robot_index = min(
            iteration // int(run_args["block_iters"]),
            len(run_args["robots"]) - 1,
        )
        local_iter = iteration % int(run_args["block_iters"])
        if local_iter == 0 and iteration:
            local_iter = int(run_args["block_iters"])
        robot = run_args["robots"][robot_index]
        sampling = "sequential"
    pid_path = run / "train.pid"
    pid = (
        int(pid_path.read_text().strip())
        if pid_path.exists() else None
    )
    alive = process_alive(pid) if pid else False

    snapshots = sorted((run / "checkpoints").glob("step_*.pt"))
    latest_snapshot = snapshots[-1].name if snapshots else "none"

    actor_obj = last.get("actor_objective") or "n/a"
    survival = last.get("imagined_survival") or "n/a"
    print(f"process: {'running' if alive else 'not running'}"
          + (f" (pid {pid})" if pid else ""))
    print(
        f"progress: {iteration:,}/{target:,} "
        f"({iteration / target * 100:.2f}%)"
    )
    print(
        f"current: {robot} {local_iter}/{run_args['block_iters']} "
        f"({sampling}) "
        f"| env steps {int(last['env_steps']):,}"
    )
    print(
        f"robust rate: {rate:.3f} iter/s "
        f"| ETA: {human_duration(eta)}"
    )
    print(
        f"last: reward={last['collect_reward']} "
        f"term={last['collect_term_rate']} "
        f"wm={last['wm_loss']} "
        f"actor={actor_obj} survival={survival}"
    )
    print(f"latest snapshot: {latest_snapshot}")
    print(
        f"remaining: {remaining:,} iterations "
        f"| wall {float(last['wall_seconds']):.1f}s"
    )


if __name__ == "__main__":
    main()
