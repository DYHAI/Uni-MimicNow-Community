#!/usr/bin/env python3
"""Verify, publish, deploy the website, and push all 26 robot results."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen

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
EXTERNAL_REPOS = {"qyro_q1", "qyro_t1_pro"}
EXPECTED_CLIPS = 129_514
SITE_URL = "https://dyhai.github.io/Uni-MimicNow-Community/"
SITE_DATA_URL = SITE_URL + "assets/viewer/data.js"


def run(command: list[str], *, check: bool = True) -> int:
    print("$ " + " ".join(command), flush=True)
    result = subprocess.run(command, cwd=ROOT, check=check)
    return int(result.returncode)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_dir(robot: str) -> Path:
    return (
        ROOT
        / "runs/mimicnow_13x5100"
        / f"{ROBOTS.index(robot):02d}_{robot}"
    )


def verify_training_outputs() -> list[str]:
    issues = []
    for robot in ROBOTS:
        directory = run_dir(robot)
        checkpoint = directory / "final.pt"
        evaluation = directory / "final_evaluation.json"
        summary_path = (
            ROOT / "results/mimicnow_13x5100/summaries"
            / f"{robot}.json"
        )
        if not checkpoint.exists():
            issues.append(f"{robot}: missing {checkpoint}")
        if not evaluation.exists():
            issues.append(f"{robot}: missing {evaluation}")
        if not summary_path.exists():
            issues.append(f"{robot}: missing {summary_path}")
        if issues and any(issue.startswith(robot + ":") for issue in issues):
            continue
        evaluation_data = json.loads(evaluation.read_text())
        summary = json.loads(summary_path.read_text())
        if int(evaluation_data.get("evaluated_clips", -1)) != EXPECTED_CLIPS:
            issues.append(
                f"{robot}: evaluated "
                f"{evaluation_data.get('evaluated_clips')} clips",
            )
        if int(summary.get("evaluated_clips", -1)) != EXPECTED_CLIPS:
            issues.append(
                f"{robot}: summary evaluated "
                f"{summary.get('evaluated_clips')} clips",
            )
        digest = sha256(checkpoint)
        if digest != summary.get("checkpoint_sha256"):
            issues.append(f"{robot}: checkpoint SHA-256 mismatch")
    return issues


def verify_published() -> list[str]:
    issues = []
    for robot in ROBOTS:
        if robot in EXTERNAL_REPOS:
            continue
        weight = ROOT / "weights" / f"{robot}_mimicnow_5100.pt"
        evaluation = (
            ROOT / "results/mimicnow_13x5100/evaluations"
            / f"{robot}.json"
        )
        summary = (
            ROOT / "results/mimicnow_13x5100/summaries"
            / f"{robot}.json"
        )
        for path in (weight, evaluation, summary):
            if not path.exists():
                issues.append(f"{robot}: missing published {path}")
    return issues


def stage_paths() -> None:
    paths = [
        "README.md",
        "THIRD_PARTY_NOTICES.md",
        "assets/README.md",
        "docs/PER_ROBOT_COMPARISON.md",
        "docs/ROBOT_CATALOG.md",
        "docs/WEB_VIEWER.md",
        "docs/index.html",
        "docs/app.js",
        "docs/assets/viewer",
        "docs/robots/agibot_a3.png",
        "docs/robots/agibot_a3_ultra.png",
        "docs/robots/agibot_x2_ultra.png",
        "docs/robots/agibot_x2_edu.png",
        "docs/robots/agibot_x1.png",
        "docs/robots/unitree_g1_plus.png",
        "docs/robots/unitree_h1_2.png",
        "docs/robots/unitree_h2.png",
        "docs/robots/unitree_h2_plus.png",
        "docs/robots/unitree_r1.png",
        "docs/robots/engineai_t800.png",
        "docs/robots/engineai_t800_pro.png",
        "docs/robots/engineai_pm01.png",
        "docs/mimicnow_13x5100_failure_rate.png",
        "docs/mimicnow_13x5100_return.png",
        "docs/mimicnow_13x5100_body_vs_result.png",
        "docs/mimicnow_13x5100_time.png",
        "results/mimicnow_13x5100/comparison.json",
        "results/mimicnow_13x5100/comparison.md",
        "results/mimicnow_13x5100/progress.json",
        "results/mimicnow_13x5100/evaluations",
        "results/mimicnow_13x5100/summaries",
        "results/mimicnow_13x5100/timings",
        "results/mimicnow_13x5100/train_logs",
        "assets/licenses/agibot_a3_a3_ultra.LICENSE",
        "assets/licenses/agibot_x1.LICENSE",
        "assets/licenses/agibot_x2.LICENSE",
        "assets/licenses/unitree_ros.LICENSE",
        "assets/licenses/engineai_native_sdk.LICENSE",
        "assets/usd_repaired/apptronik_apollo",
        "assets/usd/agibot_a3",
        "assets/usd/agibot_a3_ultra",
        "assets/usd/agibot_x2_ultra",
        "assets/usd/agibot_x2_edu",
        "assets/usd/agibot_x1",
        "assets/usd/unitree_g1_plus",
        "assets/usd/unitree_h1_2",
        "assets/usd/unitree_h2",
        "assets/usd/unitree_h2_plus",
        "assets/usd/unitree_r1",
        "assets/usd/engineai_t800",
        "assets/usd/engineai_t800_pro",
        "assets/usd/engineai_pm01",
        "configs/mimicnow_full_budget.yaml",
        "data/agibot",
        "data/engineai",
        "data/unitree",
        "data/mimicnow_profiles.json",
        "mimicnow/actor_critic.py",
        "mimicnow/config.py",
        "mimicnow/env.py",
        "mimicnow/failure_segment_reset.py",
        "mimicnow/local_search.py",
        "mimicnow/masked_reset.py",
        "mimicnow/robot.py",
        "mimicnow/self_collision.py",
        "mimicnow/start_state.py",
        "mimicnow/world_learner.py",
        "scripts/compare_13robots.py",
        "scripts/publish_completed.py",
        "scripts/run_engineai_queue.sh",
        "scripts/train_13robots.py",
        "scripts/finalize_13robots.py",
        "tools/check_universal_assets.py",
        "tools/debug_tracking_rollout.py",
        "tools/export_unimimic_website.py",
        "tools/prepare_agibot_models.py",
        "tools/prepare_engineai_models.py",
        "tools/prepare_unitree_models.py",
        "tools/repair_robot_collisions.py",
        "tools/retarget_robot_motion_store.py",
        "tests/test_agibot_profiles.py",
    ]
    paths.extend(
        f"weights/{robot}_mimicnow_5100.pt"
        for robot in ROBOTS
        if robot not in EXTERNAL_REPOS
    )
    for relative in paths:
        path = ROOT / relative
        if not path.exists():
            raise FileNotFoundError(path)
        run(["git", "add", "--", relative])


def commit_and_push(message: str) -> None:
    staged = subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=ROOT,
    ).returncode
    if staged != 0:
        run(["git", "commit", "-m", message])
    else:
        print("No new changes to commit", flush=True)
    run(["git", "push", "origin", "main"])
    run(["git", "rev-parse", "HEAD"])


def verify_pages(timeout: int) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            text = urlopen(SITE_DATA_URL, timeout=20).read().decode()
            prefix = "window.UNI_MIMICNOW_VIEWER = "
            payload = json.loads(
                text[len(prefix):].strip().removesuffix(";"),
            )
            ready = [
                robot
                for robot in ROBOTS
                if payload["robots"][robot].get("selectable")
                and payload["robots"][robot].get("status") == "ready"
            ]
            print(
                f"GitHub Pages ready: {len(ready)}/{len(ROBOTS)} robots",
                flush=True,
            )
            if len(ready) == len(ROBOTS):
                return True
        except Exception as exc:
            print(f"waiting for GitHub Pages: {exc}", flush=True)
        time.sleep(15)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-push", action="store_true")
    parser.add_argument("--pages-timeout", type=int, default=900)
    args = parser.parse_args()

    issues = verify_training_outputs()
    if issues:
        print("Cannot finalize; incomplete training outputs:", file=sys.stderr)
        for issue in issues:
            print(f"  - {issue}", file=sys.stderr)
        raise SystemExit(2)
    if subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=ROOT,
    ).returncode != 0:
        print(
            "Refusing to finalize with pre-staged changes; "
            "inspect git status first.",
            file=sys.stderr,
        )
        raise SystemExit(5)

    run(
        [
            sys.executable,
            "scripts/publish_completed.py",
            "--no-commit",
        ],
    )
    issues = verify_published()
    if issues:
        print("Cannot finalize; incomplete published outputs:", file=sys.stderr)
        for issue in issues:
            print(f"  - {issue}", file=sys.stderr)
        raise SystemExit(3)

    run([sys.executable, "scripts/compare_13robots.py"])
    run(
        [
            sys.executable,
            "tools/export_unimimic_website.py",
            "--robots",
            *ROBOTS,
        ],
    )
    run([sys.executable, "-m", "pytest", "-q"])
    stage_paths()
    run(["git", "diff", "--cached", "--check"])
    if not args.skip_push:
        commit_and_push(
            "Complete all 26 independent robot weights and website",
        )
        if not verify_pages(args.pages_timeout):
            print(
                "GitHub Pages did not show all 26 robots before timeout",
                file=sys.stderr,
            )
            raise SystemExit(4)
    print("Finalized:", SITE_URL, flush=True)


if __name__ == "__main__":
    main()
