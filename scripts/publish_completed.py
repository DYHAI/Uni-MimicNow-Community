#!/usr/bin/env python3
"""Publish completed per-robot weights and evaluations to the git repository."""
from __future__ import annotations

import argparse
import filecmp
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

ROBOTS = (
    "unitree_h1",
    "robotis_op3",
    "unitree_g1",
    "pal_talos",
    "booster_t1",
    "toddlerbot_2xc",
    "pndbotics_adam_lite",
    "apptronik_apollo",
    "berkeley_humanoid",
    "fourier_n1",
    "toddlerbot_2xm",
    "qyro_q1",
    "qyro_t1_pro",
    "agibot_a3",
    "agibot_a3_ultra",
    "agibot_x2_ultra",
    "agibot_x2_edu",
    "agibot_x1",
    "unitree_g1_plus",
    "unitree_h1_2",
    "unitree_h2",
    "unitree_h2_plus",
    "unitree_r1",
    "engineai_t800",
    "engineai_t800_pro",
    "engineai_pm01",
)

# Q1 and T1 Pro already have standalone public repositories.
EXTERNAL_REPOS = {"qyro_q1", "qyro_t1_pro"}


def run(
    command: list[str],
    *,
    check: bool = True,
    capture_output: bool = False,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        check=check,
        capture_output=capture_output,
    )


def copy_if_changed(source: Path, target: Path) -> bool:
    if target.exists() and filecmp.cmp(source, target, shallow=False):
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return True


def completed_artifacts(robot: str) -> dict[str, Path] | None:
    run_dir = ROOT / "runs/mimicnow_13x5100" / f"{ROBOTS.index(robot):02d}_{robot}"
    summary = ROOT / "results/mimicnow_13x5100/summaries" / f"{robot}.json"
    weight = run_dir / "final.pt"
    evaluation = run_dir / "final_evaluation.json"
    if not (summary.exists() and weight.exists() and evaluation.exists()):
        return None
    result = {
        "source_weight": weight,
        "source_evaluation": evaluation,
        "source_summary": summary,
        "target_weight": (
            ROOT / "weights" / f"{robot}_mimicnow_5100.pt"
        ),
        "target_evaluation": (
            ROOT
            / "results/mimicnow_13x5100/evaluations"
            / f"{robot}.json"
        ),
    }
    timing = run_dir / "timing.json"
    train_log = run_dir / "train_log.csv"
    if timing.exists():
        result["source_timing"] = timing
        result["target_timing"] = (
            ROOT / "results/mimicnow_13x5100/timings" / f"{robot}.json"
        )
    if train_log.exists():
        result["source_train_log"] = train_log
        result["target_train_log"] = (
            ROOT / "results/mimicnow_13x5100/train_logs" / f"{robot}.csv"
        )
    return result


def push_ahead() -> None:
    count = run(
        ["git", "rev-list", "--count", "origin/main..HEAD"],
        check=False,
        capture_output=True,
    )
    if count.returncode == 0 and int(count.stdout.strip() or "0") > 0:
        print("pushing existing unpublished commit(s)", flush=True)
        run(["git", "push", "origin", "main"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-commit", action="store_true")
    parser.add_argument("--push", action="store_true")
    parser.add_argument(
        "--robots",
        nargs="+",
        choices=ROBOTS,
        default=list(ROBOTS),
    )
    args = parser.parse_args()

    changed_paths: list[Path] = []
    published: list[str] = []
    for robot in args.robots:
        if robot in EXTERNAL_REPOS:
            continue
        artifacts = completed_artifacts(robot)
        if artifacts is None:
            continue
        robot_changed = False
        pairs = [
            (artifacts["source_weight"], artifacts["target_weight"]),
            (artifacts["source_evaluation"], artifacts["target_evaluation"]),
        ]
        if "source_timing" in artifacts:
            pairs.append(
                (artifacts["source_timing"], artifacts["target_timing"]),
            )
        if "source_train_log" in artifacts:
            pairs.append(
                (
                    artifacts["source_train_log"],
                    artifacts["target_train_log"],
                ),
            )
        for source, target in pairs:
            if args.dry_run:
                would_change = (
                    not target.exists()
                    or not filecmp.cmp(source, target, shallow=False)
                )
                changed = would_change
            else:
                changed = copy_if_changed(source, target)
            if changed:
                robot_changed = True
                changed_paths.append(target)
        if robot_changed:
            changed_paths.append(artifacts["source_summary"])
            published.append(robot)

    if args.dry_run:
        print(
            "would publish:",
            ", ".join(published) if published else "nothing",
        )
        for path in changed_paths:
            print(" ", path.relative_to(ROOT))
        return

    if not published:
        if args.push:
            push_ahead()
        print("no newly completed robots to publish")
        return

    compare = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/compare_13robots.py"),
            "--allow-partial",
        ],
        cwd=ROOT,
        check=False,
    )
    if compare.returncode:
        raise SystemExit(compare.returncode)

    stage = [
        path.relative_to(ROOT)
        for path in changed_paths
    ]
    stage += [
        Path("results/mimicnow_13x5100/comparison.json"),
        Path("results/mimicnow_13x5100/comparison.md"),
        Path("results/mimicnow_13x5100/progress.json"),
        Path("docs/PER_ROBOT_COMPARISON.md"),
        Path("docs/mimicnow_13x5100_failure_rate.png"),
        Path("docs/mimicnow_13x5100_return.png"),
        Path("docs/mimicnow_13x5100_body_vs_result.png"),
        Path("docs/mimicnow_13x5100_time.png"),
    ]
    for path in stage:
        if (ROOT / path).exists():
            run(["git", "add", "--", str(path)])

    staged = run(["git", "diff", "--cached", "--quiet"], check=False)
    if staged.returncode == 0:
        print("nothing staged after comparison update")
        if args.push:
            push_ahead()
        return
    if args.no_commit:
        print("artifacts staged; commit skipped by --no-commit")
        return

    message = (
        "Publish trained weights and evaluation for "
        + ", ".join(published)
    )
    run(["git", "commit", "-m", message])
    print(message, flush=True)
    if args.push:
        run(["git", "push", "origin", "main"])


if __name__ == "__main__":
    main()
