#!/usr/bin/env python3
"""Train one Uni-MimicNow robot with the full t1-mimicnow-community pipeline."""
from __future__ import annotations

import time

PROCESS_START = time.monotonic()

import argparse
import os
from pathlib import Path
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mimicnow.config import ROBOT_CHOICES


def yaml_to_argv(config):
    argv = []
    for key, value in config.items():
        if isinstance(value, bool):
            argv.append(("--" if value else "--no-") + key)
        elif isinstance(value, list):
            argv += ["--" + key, *map(str, value)]
        else:
            argv += ["--" + key, str(value)]
    return argv


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-wall-seconds", type=float, default=900)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--cache-dir")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--iterations", type=int)
    p.add_argument("--init-policy")
    p.add_argument("--start-iteration", type=int)
    p.add_argument("--initial-sim-steps", type=int)
    p.add_argument("--checkpoint-seconds", type=float, nargs="*")
    p.add_argument("--robot", choices=ROBOT_CHOICES)
    p.add_argument("--motion-dir")
    p.add_argument("--schedule-wall-seconds", type=float)
    p.add_argument("--schedule-end-iteration", type=int)
    p.add_argument("--actor-micro-batch", type=int)
    p.add_argument("--num-envs", type=int)
    p.add_argument("--validation-envs", type=int)
    p.add_argument("--search-groups", type=int)
    p.add_argument("--utd", type=float)
    p.add_argument("--warmup-steps", type=int)
    p.add_argument("--wm-only-iters", type=float)
    p.add_argument("--lr-boost", type=float)
    p.add_argument("--policy-lr", type=float)
    p.add_argument("--critic-lr-multiplier", type=float)
    p.add_argument("--actor-spike-window", type=int)
    p.add_argument("--actor-spike-scale", type=float)
    args = p.parse_args()
    run_dir = Path(args.run_dir).resolve()
    if (run_dir / "final.pt").exists():
        p.error("The run directory already holds a trained policy; use a new one")
    if args.evaluate:
        child = [
            sys.executable,
            str(Path(__file__).resolve()),
            *(a for a in sys.argv[1:] if a != "--evaluate"),
        ]
        result = subprocess.run(child)
        if result.returncode:
            raise SystemExit(result.returncode)
        evaluate(run_dir, args.config, args.motion_dir)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = Path(args.config).resolve()
    cache = (
        Path(args.cache_dir).resolve()
        if args.cache_dir else run_dir / "code_cache"
    )
    cache.mkdir(parents=True, exist_ok=True)
    for key, sub in [
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TRITON_CACHE_DIR", "triton"),
        ("CUDA_CACHE_PATH", "cuda"),
        ("WARP_CACHE_PATH", "warp"),
    ]:
        os.environ[key] = str(cache / sub)
    os.environ["MIMICNOW_PROCESS_START"] = str(PROCESS_START)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("MKL_NUM_THREADS", "8")
    toolchain = ROOT / ".toolchain/root/usr"
    if toolchain.exists():
        os.environ["PATH"] = (
            str(toolchain / "bin")
            + os.pathsep + os.environ["PATH"]
        )
        os.environ["LD_LIBRARY_PATH"] = (
            str(toolchain / "lib/x86_64-linux-gnu")
            + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
        )
        os.environ["C_INCLUDE_PATH"] = os.pathsep.join([
            str(toolchain / "include"),
            str(toolchain / "include/python3.12"),
            str(toolchain / "include/x86_64-linux-gnu/python3.12"),
            os.environ.get("C_INCLUDE_PATH", ""),
        ])
        os.environ["CC"] = str(toolchain / "bin/gcc")
        os.environ["CXX"] = str(toolchain / "bin/g++")
    os.chdir(ROOT)
    import yaml
    import warp as wp

    wp.config.kernel_cache_dir = str(cache / "warp")
    config = yaml.safe_load(config_path.read_text()) or {}
    if args.iterations is not None:
        config["iterations"] = args.iterations
    if args.init_policy:
        import torch

        checkpoint_path = Path(args.init_policy).resolve()
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        if checkpoint.get("checkpoint_type") != "evaluation" or "pi" not in checkpoint:
            p.error("--init-policy expects an evaluation checkpoint with policy weights")
        config["init_policy"] = str(checkpoint_path)
        if args.start_iteration is None:
            config["start_iteration"] = int(checkpoint.get("iteration", 0))
        if args.initial_sim_steps is None:
            config["initial_sim_steps"] = int(checkpoint.get("sim_steps", 0))
    if args.start_iteration is not None:
        config["start_iteration"] = args.start_iteration
    if args.initial_sim_steps is not None:
        config["initial_sim_steps"] = args.initial_sim_steps
    if args.checkpoint_seconds is not None:
        config["checkpoint_seconds"] = args.checkpoint_seconds
    if args.robot is not None:
        config["robot"] = args.robot
    if args.motion_dir is not None:
        config["motion_dir"] = args.motion_dir
    if args.schedule_wall_seconds is not None:
        config["schedule_wall_seconds"] = args.schedule_wall_seconds
    if args.schedule_end_iteration is not None:
        config["schedule_end_iteration"] = args.schedule_end_iteration
    if args.actor_micro_batch is not None:
        config["actor_micro_batch"] = args.actor_micro_batch
    if args.num_envs is not None:
        config["num_envs"] = args.num_envs
    if args.validation_envs is not None:
        config["validation_envs"] = args.validation_envs
    if args.search_groups is not None:
        config["search_groups"] = args.search_groups
    if args.utd is not None:
        config["utd"] = args.utd
    if args.warmup_steps is not None:
        config["warmup_steps"] = args.warmup_steps
    if args.wm_only_iters is not None:
        config["wm_only_iters"] = args.wm_only_iters
    if args.lr_boost is not None:
        config["lr_boost"] = args.lr_boost
    if args.policy_lr is not None:
        config["policy_lr"] = args.policy_lr
    if args.critic_lr_multiplier is not None:
        config["critic_lr_multiplier"] = args.critic_lr_multiplier
    if args.actor_spike_window is not None:
        config["actor_spike_window"] = args.actor_spike_window
    if args.actor_spike_scale is not None:
        config["actor_spike_scale"] = args.actor_spike_scale
    argv = [
        str(ROOT / "mimicnow/train.py"),
        *yaml_to_argv(config),
        "--seed", str(args.seed),
        "--log_dir", str(run_dir),
        "--max_wall_seconds", str(args.max_wall_seconds),
    ]
    sys.argv = argv
    try:
        runpy.run_path(argv[0], run_name="__main__")
    finally:
        if "torch" in sys.modules:
            try:
                from mimicnow.compiler_cleanup import shutdown_inductor_workers
                shutdown_inductor_workers()
            except Exception as exc:
                print(
                    "compiler worker shutdown failed "
                    f"({type(exc).__name__}: {exc}); Torch exit applies",
                    flush=True,
                )


def evaluate(run_dir, config_path, motion_override=None):
    import yaml
    from mimicnow.config import build_parser

    config = yaml.safe_load(Path(config_path).read_text()) or {}
    motion_dir = (
        motion_override
        or config.get("motion_dir")
        or build_parser().get_default("motion_dir")
    )
    command = [
        sys.executable,
        str(ROOT / "scripts/evaluate.py"),
        "--motion-dir", motion_dir,
        "--checkpoint", str(run_dir / "final.pt"),
        "--output", str(run_dir / "final_evaluation.json"),
    ]
    with (run_dir / "final_evaluation.log").open("w") as log:
        result = subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print(
        f"evaluation of {run_dir / 'final.pt'}: return code {result.returncode}, "
        f"{run_dir / 'final_evaluation.json'}",
        flush=True,
    )
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
