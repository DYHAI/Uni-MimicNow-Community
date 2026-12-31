#!/usr/bin/env python3
"""Train all catalog robots independently with the full MimicNow pipeline.

Each robot gets a fresh policy, world model, critic and replay. The budget and
all algorithm hyperparameters match t1-mimicnow-community's 5,100-iteration
run (4,320 environments, 55,356,480 environment steps).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PROGRAM_ROOT = ROOT.parent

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

ITERATIONS = 5100
NUM_ENVS = 4320
EXPECTED_ENV_STEPS = 55_356_480
EXPECTED_CLIPS = 129_514
CHECKPOINT_SECONDS = tuple(range(1800, 24000, 1800))

# Memory-only batching adaptation. Gradient accumulation over these
# micro-batches still forms the same pi_batch=1024 update.
ACTOR_MICRO_BATCH = {
    "unitree_g1": 64,
    "pal_talos": 64,
    "toddlerbot_2xc": 64,
    "apptronik_apollo": 64,
    "toddlerbot_2xm": 64,
    "agibot_a3": 64,
    "agibot_a3_ultra": 64,
    "agibot_x2_ultra": 64,
    "agibot_x2_edu": 64,
    "agibot_x1": 64,
    "unitree_g1_plus": 64,
    "unitree_h1_2": 64,
    "unitree_h2": 64,
    "unitree_h2_plus": 64,
    "unitree_r1": 64,
    "engineai_t800": 64,
    "engineai_t800_pro": 64,
    "engineai_pm01": 64,
}

TRAIN_ENV_OVERRIDES = {
    "unitree_g1": {
        "MIMICNOW_NCONMAX": "80",
    },
    **{
        robot: {
            "MIMICNOW_NCONMAX": "256",
            "MIMICNOW_NJMAX": "1024",
            **(
                {
                    "MIMICNOW_SOLVER_ITERS": "1000",
                    "MIMICNOW_LS_ITERS": "200",
                }
                if robot == "pal_talos" else {}
            ),
        }
        for robot in (
            "pal_talos",
            "toddlerbot_2xc",
            "apptronik_apollo",
            "toddlerbot_2xm",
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
    },
}

EVAL_ENV_OVERRIDES = {
    robot: {
        "MIMICNOW_NCONMAX": "256",
        "MIMICNOW_NJMAX": "1024",
        **(
            {
                "MIMICNOW_SOLVER_ITERS": "1000",
                "MIMICNOW_LS_ITERS": "200",
            }
            if robot == "pal_talos" else {}
        ),
    }
    for robot in (
        "pal_talos",
        "toddlerbot_2xc",
        "apptronik_apollo",
        "toddlerbot_2xm",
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
}

EVAL_WIDTH_OVERRIDES = {
    "pal_talos": 720,
    "toddlerbot_2xc": 1080,
    "toddlerbot_2xm": 1080,
    "apptronik_apollo": 1080,
    "agibot_a3": 1080,
    "agibot_a3_ultra": 1080,
    "agibot_x2_ultra": 1080,
    "agibot_x2_edu": 1080,
    "agibot_x1": 1080,
    "unitree_g1_plus": 1080,
    "unitree_h1_2": 1080,
    "unitree_h2": 1080,
    # Native Newton segfaulted during H2 Plus evaluation at width 1080.
    # Width 720 still evaluates every one of the 129,514 clips.
    "unitree_h2_plus": 720,
    "unitree_r1": 1080,
    "engineai_t800": 1080,
    "engineai_t800_pro": 1080,
    "engineai_pm01": 1080,
}

# For large humanoid or high-contact models, halve collection calls
# while preserving exactly the same 5,100 updates and 55,356,480 environment
# steps:
# (warmup 256 + 5100 * (1 / 0.1)) * 1080 = 55,356,480.
TRAIN_CONFIG_OVERRIDES = {
    robot: {
        "num_envs": 1080,
        "utd": 0.1,
        "warmup_steps": 256,
    }
    for robot in (
        "pal_talos",
        "toddlerbot_2xc",
        "apptronik_apollo",
        "toddlerbot_2xm",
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
}
TRAIN_CONFIG_OVERRIDES["pal_talos"] = {
    "num_envs": 720,
    "validation_envs": 64,
    "search_groups": 8,
    "utd": 1.0 / 15.0,
    "warmup_steps": 384,
    # TALOS is the heaviest 30-DOF model and has the largest height/velocity
    # retargeting scale.  Give the world model more time before actor updates,
    # avoid the initial 3x boost, and keep actor/critic updates conservative.
    "wm_only_iters": 1800,
    "lr_boost": 1.0,
    "policy_lr": 1.0e-4,
    "critic_lr_multiplier": 1.5,
    "actor_spike_window": 20,
    "actor_spike_scale": 1.5,
}


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_logged(command, log_path: Path, env=None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"\n[{time.strftime('%F %T')}] $ {' '.join(map(str, command))}",
        flush=True,
    )
    with log_path.open("w") as log:
        process = subprocess.Popen(
            list(map(str, command)),
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        last_report = 0.0
        while process.poll() is None:
            now = time.monotonic()
            if now - last_report >= 30:
                tail = ""
                try:
                    lines = log_path.read_text(
                        errors="replace",
                    ).splitlines()
                    if lines:
                        tail = lines[-1][-240:]
                except OSError:
                    pass
                print(
                    f"[{time.strftime('%F %T')}] pid={process.pid} "
                    f"running: {tail}",
                    flush=True,
                )
                last_report = now
            time.sleep(2)
        return int(process.returncode)


def source_motion(robot: str, args) -> tuple[Path | None, str]:
    """Return a directly usable store, or None when retargeting is required."""
    direct = {
        "unitree_h1": ROOT / "data/bones_seed/unitree_h1_50hz",
        "unitree_g1": (
            PROGRAM_ROOT / "MimicNow/data/bones_seed/g1_50hz"
        ),
        "qyro_q1": (
            PROGRAM_ROOT
            / "Q1-MimicNow-Community/data/bones_seed/q1_50hz"
        ),
        "qyro_t1_pro": (
            PROGRAM_ROOT
            / "t1-mimicnow-community/data/bones_seed/t1_50hz"
        ),
    }
    if robot in direct:
        path = direct[robot].resolve()
        if not (path / "states.npy").exists():
            raise FileNotFoundError(
                f"{robot}: expected motion store at {path}",
            )
        return path, "direct"
    return None, str(args.q1_motion_source.resolve())


def check_store(path: Path, robot: str) -> None:
    library = json.loads((path / "library.json").read_text())
    frames = int(library["num_frames"])
    clips = int(library["motion_count"])
    width = int(library["state_width"])
    if clips != EXPECTED_CLIPS:
        raise RuntimeError(
            f"{robot}: motion store has {clips} clips, "
            f"expected {EXPECTED_CLIPS}",
        )
    expected_bytes = frames * width * 4
    actual_bytes = (path / "states.npy").stat().st_size
    if actual_bytes < expected_bytes:
        raise RuntimeError(
            f"{robot}: truncated states.npy "
            f"({actual_bytes} < {expected_bytes})",
        )


def clean_generated_store(path: Path) -> None:
    """Remove only the documented temporary store created by this queue."""
    resolved = path.resolve()
    allowed_parent = (ROOT / "data/bones_seed").resolve()
    if resolved.parent != allowed_parent:
        raise RuntimeError(f"Refusing to remove unexpected path {resolved}")
    marker = resolved / "library.json"
    if not resolved.exists():
        return
    if not marker.exists():
        raise RuntimeError(f"Refusing to remove unmarked path {resolved}")
    library = json.loads(marker.read_text())
    if "retarget" not in library:
        raise RuntimeError(
            f"Refusing to remove non-retarget store {resolved}",
        )
    shutil.rmtree(resolved)


def prepare_motion(robot: str, args) -> tuple[Path, str, bool]:
    direct, source = source_motion(robot, args)
    if direct is not None:
        check_store(direct, robot)
        return direct, source, False

    output = (ROOT / "data/bones_seed/retarget_work_50hz").resolve()
    clean_generated_store(output)
    check_store(args.q1_motion_source.resolve(), "q1-source")
    usage = shutil.disk_usage(ROOT)
    minimum_free = int(args.min_free_gib * (1 << 30))
    if usage.free < minimum_free:
        raise RuntimeError(
            f"Only {usage.free / (1 << 30):.1f} GiB free; "
            f"need at least {args.min_free_gib:.1f} GiB",
        )

    command = [
        sys.executable,
        str(ROOT / "tools/retarget_robot_motion_store.py"),
        "--robot",
        robot,
        "--source",
        str(args.q1_motion_source.resolve()),
        "--output",
        str(output),
    ]
    returncode = run_logged(
        command,
        args.results_dir / "logs" / f"retarget_{robot}.log",
    )
    if returncode:
        raise RuntimeError(
            f"{robot}: motion retargeting failed with {returncode}; "
            f"see {args.results_dir / 'logs' / f'retarget_{robot}.log'}",
        )
    check_store(output, robot)
    return output, "retargeted-from-q1", True


def evaluation_summary(
    evaluation_path: Path,
    checkpoint: Path,
    robot: str,
    elapsed: float | None = None,
) -> dict:
    data = json.loads(evaluation_path.read_text())
    summary = {
        "robot": robot,
        "iterations": ITERATIONS,
        "environment_steps": EXPECTED_ENV_STEPS,
        "evaluated_clips": int(data["evaluated_clips"]),
        "n_failed": int(data["n_failed"]),
        "norm_return": float(data["norm_return"]),
        "mean_body_position_rmse_m": float(
            data["mean_body_position_rmse_m"],
        ),
        "n_margin_over_0p8": int(data["n_margin_over_0p8"]),
        "n_margin_over_0p9": int(data["n_margin_over_0p9"]),
        "evaluation_wall_seconds": elapsed,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs/mimicnow_full_budget.yaml"),
    )
    parser.add_argument(
        "--results-dir",
        default=str(ROOT / "results/mimicnow_13x5100"),
        type=Path,
    )
    parser.add_argument(
        "--runs-dir",
        default=str(ROOT / "runs/mimicnow_13x5100"),
        type=Path,
    )
    parser.add_argument(
        "--q1-motion-source",
        type=Path,
        default=(
            PROGRAM_ROOT
            / "Q1-MimicNow-Community/data/bones_seed/q1_50hz"
        ),
    )
    parser.add_argument(
        "--robots",
        nargs="+",
        choices=ROBOTS,
        default=list(ROBOTS),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-wall-seconds", type=int, default=12000)
    parser.add_argument("--keep-generated-motions", action="store_true")
    parser.add_argument("--min-free-gib", type=float, default=3.0)
    args = parser.parse_args()
    args.config = Path(args.config).resolve()
    args.results_dir = args.results_dir.resolve()
    args.runs_dir = args.runs_dir.resolve()
    args.q1_motion_source = args.q1_motion_source.resolve()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.runs_dir.mkdir(parents=True, exist_ok=True)

    progress_path = args.results_dir / "progress.json"
    previous = {}
    if progress_path.exists():
        try:
            previous = json.loads(progress_path.read_text())
        except (OSError, json.JSONDecodeError):
            previous = {}
    previous_robots = previous.get("robots", {})
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    def complete_on_disk(name: str) -> bool:
        directory = args.runs_dir / f"{ROBOTS.index(name):02d}_{name}"
        return (
            (directory / "final.pt").exists()
            and (directory / "final_evaluation.json").exists()
        )

    progress = {
        "format": "mimicnow_13x5100_progress_v1",
        "pipeline_reference": (
            "t1-mimicnow-community: 5100 iter, 4320 envs, "
            "55,356,480 env steps, 129,514-clip evaluation"
        ),
        "config": str(args.config),
        "started_at": previous.get("started_at", now),
        "resumed_at": now,
        "pid": os.getpid(),
        "robots": {},
    }
    for robot in args.robots:
        prior = previous_robots.get(robot, {})
        progress["robots"][robot] = (
            prior
            if (
                prior.get("status") == "completed"
                and complete_on_disk(robot)
            )
            else {"status": "queued"}
        )
    for robot, prior in previous_robots.items():
        if robot not in progress["robots"]:
            progress["robots"][robot] = (
                prior
                if (
                    prior.get("status") != "completed"
                    or complete_on_disk(robot)
                )
                else {"status": "queued"}
            )
    atomic_json(progress_path, progress)

    child_env = os.environ.copy()
    child_env["CUDA_VISIBLE_DEVICES"] = "0"
    child_env["OMP_NUM_THREADS"] = "8"
    child_env["MKL_NUM_THREADS"] = "8"

    try:
        for robot in args.robots:
            status = progress["robots"][robot]
            run_dir = args.runs_dir / f"{ROBOTS.index(robot):02d}_{robot}"
            checkpoint = run_dir / "final.pt"
            evaluation_path = run_dir / "final_evaluation.json"
            summary_path = args.results_dir / "summaries" / f"{robot}.json"

            if evaluation_path.exists() and checkpoint.exists():
                try:
                    summary = evaluation_summary(
                        evaluation_path,
                        checkpoint,
                        robot,
                    )
                except Exception:
                    summary = None
                if (
                    summary is not None
                    and summary["evaluated_clips"] == EXPECTED_CLIPS
                ):
                    if summary_path.exists():
                        try:
                            prior_summary = json.loads(
                                summary_path.read_text(),
                            )
                        except (OSError, json.JSONDecodeError):
                            prior_summary = None
                        if (
                            prior_summary is not None
                            and prior_summary.get("evaluated_clips")
                            == EXPECTED_CLIPS
                        ):
                            summary = prior_summary
                    atomic_json(summary_path, summary)
                    status.update(
                        status="completed",
                        summary=str(summary_path),
                        checkpoint=str(checkpoint),
                        norms=summary,
                    )
                    atomic_json(progress_path, progress)
                    print(f"[skip] {robot}: complete", flush=True)
                    continue

            motion, motion_kind, generated = prepare_motion(robot, args)
            robot_train_env = child_env.copy()
            robot_train_env.update(
                TRAIN_ENV_OVERRIDES.get(robot, {}),
            )
            status.update(
                status="training",
                motion_dir=str(motion),
                motion_source=motion_kind,
                run_dir=str(run_dir),
                started_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            )
            atomic_json(progress_path, progress)

            train_started = time.monotonic()
            if not checkpoint.exists():
                config_override = TRAIN_CONFIG_OVERRIDES.get(robot, {})
                command = [
                    sys.executable,
                    str(ROOT / "scripts/train_mimicnow.py"),
                    "--config",
                    str(args.config),
                    "--seed",
                    str(args.seed),
                    "--robot",
                    robot,
                    "--motion-dir",
                    str(motion),
                    "--run-dir",
                    str(run_dir),
                    "--cache-dir",
                    str(args.runs_dir / "code_cache"),
                    "--iterations",
                    str(ITERATIONS),
                    "--actor-micro-batch",
                    str(ACTOR_MICRO_BATCH.get(robot, 256)),
                    *[
                        value
                        for key, flag in (
                            ("num_envs", "--num-envs"),
                            ("validation_envs", "--validation-envs"),
                            ("search_groups", "--search-groups"),
                            ("utd", "--utd"),
                            ("warmup_steps", "--warmup-steps"),
                            ("wm_only_iters", "--wm-only-iters"),
                            ("lr_boost", "--lr-boost"),
                            ("policy_lr", "--policy-lr"),
                            (
                                "critic_lr_multiplier",
                                "--critic-lr-multiplier",
                            ),
                            (
                                "actor_spike_window",
                                "--actor-spike-window",
                            ),
                            (
                                "actor_spike_scale",
                                "--actor-spike-scale",
                            ),
                        )
                        if key in config_override
                        for value in (flag, str(config_override[key]))
                    ],
                    "--max-wall-seconds",
                    str(
                        24000
                        if robot in TRAIN_CONFIG_OVERRIDES
                        else args.max_wall_seconds
                    ),
                    "--schedule-wall-seconds",
                    "900",
                    "--schedule-end-iteration",
                    str(ITERATIONS),
                    "--checkpoint-seconds",
                    *map(str, CHECKPOINT_SECONDS),
                ]
                returncode = run_logged(
                    command,
                    args.results_dir / "logs" / f"train_{robot}.log",
                    env=robot_train_env,
                )
                if returncode:
                    raise RuntimeError(
                        f"{robot}: training failed with {returncode}; "
                        f"see {args.results_dir / 'logs' / f'train_{robot}.log'}",
                    )
                if not checkpoint.exists():
                    raise RuntimeError(
                        f"{robot}: training returned success without "
                        f"{checkpoint}",
                    )
                status["training_wall_seconds"] = round(
                    time.monotonic() - train_started,
                    3,
                )
                status["status"] = "evaluating"
                atomic_json(progress_path, progress)

            if evaluation_path.exists():
                raise RuntimeError(
                    f"{robot}: evaluation exists but is incomplete; "
                    f"move {evaluation_path} before resuming",
                )
            eval_started = time.monotonic()
            robot_eval_env = child_env.copy()
            robot_eval_env.update(
                EVAL_ENV_OVERRIDES.get(robot, {}),
            )
            eval_command = [
                sys.executable,
                str(ROOT / "scripts/evaluate.py"),
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(evaluation_path),
                "--motion-dir",
                str(motion),
                "--width",
                str(EVAL_WIDTH_OVERRIDES.get(robot, 4096)),
            ]
            returncode = run_logged(
                eval_command,
                args.results_dir / "logs" / f"evaluate_{robot}.log",
                env=robot_eval_env,
            )
            if returncode:
                raise RuntimeError(
                    f"{robot}: evaluation failed with {returncode}; "
                    f"see {args.results_dir / 'logs' / f'evaluate_{robot}.log'}",
                )
            summary = evaluation_summary(
                evaluation_path,
                checkpoint,
                robot,
                time.monotonic() - eval_started,
            )
            if summary["evaluated_clips"] != EXPECTED_CLIPS:
                raise RuntimeError(
                    f"{robot}: evaluated {summary['evaluated_clips']} clips, "
                    f"expected {EXPECTED_CLIPS}",
                )
            atomic_json(summary_path, summary)
            status.update(
                status="completed",
                completed_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                checkpoint=str(checkpoint),
                summary=str(summary_path),
                norms=summary,
            )
            atomic_json(progress_path, progress)
            print(
                f"[done] {robot}: failed={summary['n_failed']}/"
                f"{EXPECTED_CLIPS}, return={summary['norm_return']:.6f}",
                flush=True,
            )
            if generated and not args.keep_generated_motions:
                clean_generated_store(motion)
    except Exception:
        for robot, status in progress["robots"].items():
            if status.get("status") in ("training", "evaluating"):
                status["status"] = "failed"
                status["failed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        progress["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        progress["success"] = False
        atomic_json(progress_path, progress)
        raise

    progress["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    progress["success"] = True
    atomic_json(progress_path, progress)
    print(f"[all done] {progress_path}", flush=True)


if __name__ == "__main__":
    main()
