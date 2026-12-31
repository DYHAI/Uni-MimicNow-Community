#!/usr/bin/env python3
"""Compare the 26 independently trained full-budget MimicNow policies."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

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

DISPLAY_ROBOT_ORDER = (
    "unitree_h1",
    "unitree_g1",
    "unitree_g1_plus",
    "unitree_h1_2",
    "unitree_h2",
    "unitree_h2_plus",
    "unitree_r1",
    "qyro_q1",
    "qyro_t1_pro",
    "agibot_a3",
    "agibot_a3_ultra",
    "agibot_x2_ultra",
    "agibot_x2_edu",
    "agibot_x1",
    "engineai_t800",
    "engineai_t800_pro",
    "engineai_pm01",
    "robotis_op3",
    "pal_talos",
    "booster_t1",
    "toddlerbot_2xc",
    "toddlerbot_2xm",
    "pndbotics_adam_lite",
    "apptronik_apollo",
    "berkeley_humanoid",
    "fourier_n1",
)

DISPLAY = {
    "unitree_h1": "Unitree H1",
    "robotis_op3": "Robotis OP3",
    "unitree_g1": "Unitree G1",
    "pal_talos": "PAL TALOS",
    "booster_t1": "Booster T1",
    "toddlerbot_2xc": "ToddlerBot 2XC",
    "pndbotics_adam_lite": "PNDbotics Adam Lite",
    "apptronik_apollo": "Apptronik Apollo",
    "berkeley_humanoid": "Berkeley Humanoid",
    "fourier_n1": "Fourier N1",
    "toddlerbot_2xm": "ToddlerBot 2XM",
    "qyro_q1": "启元 Q1",
    "qyro_t1_pro": "启元 T1 Pro",
    "agibot_a3": "AgiBot A3",
    "agibot_a3_ultra": "AgiBot A3 Ultra",
    "agibot_x2_ultra": "AgiBot X2 Ultra",
    "agibot_x2_edu": "AgiBot X2 EDU",
    "agibot_x1": "AgiBot X1",
    "unitree_g1_plus": "Unitree G1+",
    "unitree_h1_2": "Unitree H1-2",
    "unitree_h2": "Unitree H2",
    "unitree_h2_plus": "Unitree H2 Plus",
    "unitree_r1": "Unitree R1",
    "engineai_t800": "EngineAI T800",
    "engineai_t800_pro": "EngineAI T800 Pro",
    "engineai_pm01": "EngineAI PM01",
}

PLOT_DISPLAY = {
    **DISPLAY,
    "qyro_q1": "Qyro Q1",
    "qyro_t1_pro": "Qyro T1 Pro",
}

STATUS_LABEL = {
    "completed": "已完成",
    "training": "训练中",
    "evaluating": "全库评测中",
    "queued": "排队中",
    "failed": "失败/待重试",
}

ROBOT_SOURCE = {
    "unitree_h1": (
        "https://github.com/google-deepmind/mujoco_menagerie/"
        "tree/main/unitree_h1"
    ),
    "robotis_op3": (
        "https://github.com/google-deepmind/mujoco_menagerie/"
        "tree/main/robotis_op3"
    ),
    "unitree_g1": (
        "https://github.com/google-deepmind/mujoco_menagerie/"
        "tree/main/unitree_g1"
    ),
    "pal_talos": (
        "https://github.com/google-deepmind/mujoco_menagerie/"
        "tree/main/pal_talos"
    ),
    "booster_t1": (
        "https://github.com/google-deepmind/mujoco_menagerie/"
        "tree/main/booster_t1"
    ),
    "toddlerbot_2xc": (
        "https://github.com/google-deepmind/mujoco_menagerie/"
        "tree/main/toddlerbot_2xc"
    ),
    "pndbotics_adam_lite": (
        "https://github.com/google-deepmind/mujoco_menagerie/"
        "tree/main/pndbotics_adam_lite"
    ),
    "apptronik_apollo": (
        "https://github.com/google-deepmind/mujoco_menagerie/"
        "tree/main/apptronik_apollo"
    ),
    "berkeley_humanoid": (
        "https://github.com/google-deepmind/mujoco_menagerie/"
        "tree/main/berkeley_humanoid"
    ),
    "fourier_n1": (
        "https://github.com/google-deepmind/mujoco_menagerie/"
        "tree/main/fourier_n1"
    ),
    "toddlerbot_2xm": (
        "https://github.com/google-deepmind/mujoco_menagerie/"
        "tree/main/toddlerbot_2xm"
    ),
    "qyro_q1": "https://github.com/QyroTech/qyro-q1-urdf",
    "qyro_t1_pro": "https://github.com/QyroTech/qyro-t1-urdf",
    "agibot_a3": (
        "https://github.com/AgibotTech/A3-A3U-robot-model/"
        "tree/main/a3_p1d0"
    ),
    "agibot_a3_ultra": (
        "https://github.com/AgibotTech/A3-A3U-robot-model/"
        "tree/main/a3_ultra_p1d0"
    ),
    "agibot_x2_ultra": (
        "https://github.com/AgibotTech/agibot_x2_urdf/"
        "blob/main/X2_URDF-v1.4.0/X2-Ultra.xml"
    ),
    "agibot_x2_edu": (
        "https://github.com/AgibotTech/agibot_x2_urdf/"
        "blob/main/X2_URDF-v1.4.0/X2-EDU.xml"
    ),
    "agibot_x1": (
        "https://github.com/AgibotTech/agibot_x1_infer/"
        "blob/main/src/module/sim_module/model/mjcf/robot/"
        "xyber_x1/xyber_x1_serial.xml"
    ),
    "unitree_g1_plus": (
        "https://github.com/unitreerobotics/unitree_ros/"
        "blob/master/robots/g1_description/g1_pl.xml"
    ),
    "unitree_h1_2": (
        "https://github.com/unitreerobotics/unitree_ros/"
        "blob/master/robots/h1_2_description/h1_2_handless.xml"
    ),
    "unitree_h2": (
        "https://github.com/unitreerobotics/unitree_ros/"
        "blob/master/robots/h2_description/H2.urdf"
    ),
    "unitree_h2_plus": (
        "https://github.com/unitreerobotics/unitree_ros/"
        "blob/master/robots/h2_plus/H2_Plus.urdf"
    ),
    "unitree_r1": (
        "https://github.com/unitreerobotics/unitree_ros/"
        "blob/master/robots/r1_description/R1.urdf"
    ),
    "engineai_t800": (
        "https://github.com/engineai-robotics/"
        "engineai_robotics_native_sdk/blob/"
        "3f7565e18a4c3a93e48702c77e7664ff0b43883f/"
        "assets/resource/robot/t800/xml/serial_t800.xml"
    ),
    "engineai_t800_pro": (
        "https://github.com/engineai-robotics/"
        "engineai_robotics_native_sdk/blob/"
        "3f7565e18a4c3a93e48702c77e7664ff0b43883f/"
        "assets/resource/robot/t800pro/xml/serial_t800pro.xml"
    ),
    "engineai_pm01": (
        "https://github.com/engineai-robotics/"
        "engineai_robotics_native_sdk/blob/"
        "3f7565e18a4c3a93e48702c77e7664ff0b43883f/"
        "assets/resource/robot/pm01_edu/xml/serial_pm01_edu.xml"
    ),
}


def _json(path: Path):
    return json.loads(path.read_text())


def _rank(values):
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def _correlations(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return {"pearson": None, "spearman": None}
    pearson = float(np.corrcoef(x, y)[0, 1])
    spearman = float(np.corrcoef(_rank(np.asarray(x)), _rank(np.asarray(y)))[0, 1])
    return {
        "pearson": pearson,
        "spearman": spearman,
    }


def _get_timing(run_dir: Path) -> dict:
    path = run_dir / "timing.json"
    return _json(path) if path.exists() else {}


def load_rows(
    results_dir: Path,
    runs_dir: Path,
    profiles_path: Path,
    allow_partial: bool,
) -> tuple[list[dict], list[str]]:
    profiles = {
        p["name"]: p
        for p in _json(profiles_path)["robots"]
    }
    rows, missing = [], []
    for robot in DISPLAY_ROBOT_ORDER:
        summary_path = results_dir / "summaries" / f"{robot}.json"
        if not summary_path.exists():
            missing.append(robot)
            continue
        summary = _json(summary_path)
        profile = profiles[robot]
        run_dir = runs_dir / f"{ROBOTS.index(robot):02d}_{robot}"
        timing = _get_timing(run_dir)
        failures = int(summary["n_failed"])
        clips = int(summary["evaluated_clips"])
        rows.append({
            "robot": robot,
            "display_name": DISPLAY[robot],
            "plot_name": PLOT_DISPLAY[robot],
            "active_actuators": len(profile["actuators"]),
            "canonical_slots": int(sum(profile["action_mask"])),
            "mass_kg": float(profile["mass"]),
            "root_height_m": float(profile["root_height"]),
            "iterations": int(summary["iterations"]),
            "environment_steps": int(summary["environment_steps"]),
            "evaluated_clips": clips,
            "n_failed": failures,
            "failure_rate": failures / clips,
            "norm_return": float(summary["norm_return"]),
            "mean_body_position_rmse_m": float(
                summary["mean_body_position_rmse_m"],
            ),
            "n_margin_over_0p8": int(summary["n_margin_over_0p8"]),
            "n_margin_over_0p9": int(summary["n_margin_over_0p9"]),
            "training_wall_seconds": timing.get(
                "process_to_checkpoint_s",
                summary.get("training_wall_seconds"),
            ),
            "evaluation_wall_seconds": summary.get(
                "evaluation_wall_seconds",
            ),
            "peak_torch_allocated_bytes": timing.get(
                "peak_torch_allocated_bytes",
            ),
            "checkpoint": summary["checkpoint"],
            "checkpoint_sha256": summary["checkpoint_sha256"],
        })
    if missing and not allow_partial:
        raise RuntimeError(
            "Missing completed evaluations for: " + ", ".join(missing),
        )
    return rows, missing


def group_summary(rows, key, bins, labels):
    groups = []
    for label, lo, hi in zip(labels, bins[:-1], bins[1:]):
        selected = [
            row for row in rows
            if lo <= row[key] < hi
        ]
        if not selected:
            continue
        groups.append({
            "label": label,
            "n": len(selected),
            "robots": [row["robot"] for row in selected],
            "mean_failure_rate": float(np.mean(
                [row["failure_rate"] for row in selected],
            )),
            "mean_norm_return": float(np.mean(
                [row["norm_return"] for row in selected],
            )),
            "mean_rmse_m": float(np.mean(
                [row["mean_body_position_rmse_m"] for row in selected],
            )),
        })
    return groups


def markdown_report(
    payload: dict,
    path: Path,
    image_prefix: str,
    include_robot_images: bool,
) -> None:
    rows = payload["rows"]
    rows_by_robot = {row["robot"]: row for row in rows}
    complete = payload["complete"]
    catalog_target = (
        "ROBOT_CATALOG.md"
        if include_robot_images
        else "../../docs/ROBOT_CATALOG.md"
    )
    lines = [
        "# 26 台机器人独立权重性能比较",
        "",
        "> 本页由 `scripts/compare_13robots.py` 从真实训练与 129,514 段全库评测"
        f"结果自动生成。当前快照：{payload['snapshot_at']}，"
        f"已完成 **{payload['completed']} / {payload['expected']}** 台。",
        "",
        "所有机器人使用独立 policy、world model、critic 和 replay，按 "
        "`t1-mimicnow-community` 的 5,100 iter、55,356,480 环境步预算训练，"
        "并用同一 129,514 段动作库评测。默认使用 4,320 并行环境；TALOS 等"
        "高接触型号使用总步数完全相同的显存分块，精确配置见机器人目录。"
        "机器人图片来源、原始资产和官方文档见 "
        f"[ROBOT_CATALOG.md]({catalog_target})。",
        "",
        "## 26 台状态总览",
        "",
    ]
    if include_robot_images:
        lines += [
            "| 图片 | 机器人 | 源文档 | 状态 | 失败率 | 归一化回报 | 位置 RMSE |",
            "|---|---|---|---|---:|---:|---:|",
        ]
    else:
        lines += [
            "| 机器人 | 源文档 | 状态 | 失败率 | 归一化回报 | 位置 RMSE |",
            "|---|---|---|---:|---:|---:|",
        ]
    for item in payload["status"]:
        row = rows_by_robot.get(item["robot"])
        status = STATUS_LABEL.get(item["status"], item["status"])
        source = ROBOT_SOURCE[item["robot"]]
        if row is None:
            failure = ret = rmse = "—"
        else:
            failure = f"{row['failure_rate'] * 100:.3f}%"
            ret = f"{row['norm_return']:.6f}"
            rmse = f"{row['mean_body_position_rmse_m'] * 1000:.1f} mm"
        if include_robot_images:
            lines.append(
                f"| ![image](robots/{item['robot']}.png) | "
                f"**{item['display_name']}** | [资产与文档]({source}) | "
                f"{status} | {failure} | {ret} | {rmse} |",
            )
        else:
            lines.append(
                f"| **{item['display_name']}** | "
                f"[资产与文档]({source}) | {status} | "
                f"{failure} | {ret} | {rmse} |",
            )

    lines += [
        "",
        "## 已完成型号的性能明细",
        "",
        "| 机器人 | 执行器 | 质量 kg | 站高 m | 失败数 / 129,514 | "
        "失败率 | 归一化回报 | 位置 RMSE mm | 训练耗时 min | 评测耗时 min |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        train_min = (
            row["training_wall_seconds"] / 60
            if row["training_wall_seconds"] is not None else None
        )
        eval_min = (
            row["evaluation_wall_seconds"] / 60
            if row["evaluation_wall_seconds"] is not None else None
        )
        fmt = lambda value, digits: (
            "—" if value is None else f"{value:.{digits}f}"
        )
        lines.append(
            f"| {row['display_name']} | {row['active_actuators']} | "
            f"{row['mass_kg']:.2f} | {row['root_height_m']:.3f} | "
            f"{row['n_failed']} | {row['failure_rate'] * 100:.3f}% | "
            f"{row['norm_return']:.6f} | "
            f"{row['mean_body_position_rmse_m'] * 1000:.1f} | "
            f"{fmt(train_min, 1)} | {fmt(eval_min, 1)} |",
        )

    if not complete:
        pending = [
            f"{item['display_name']}（{STATUS_LABEL.get(item['status'], item['status'])}）"
            for item in payload["status"]
            if item["robot"] not in rows_by_robot
        ]
        lines += [
            "",
            "## 当前阶段说明",
            "",
            f"当前只有 {len(rows)} 台完成全库评测，尚未完成的型号："
            + "、".join(pending)
            + "。因此本页先给出已完成的真实结果，不提前给出跨机体相关性结论。"
            "训练队列结束后，等待器会重新运行同一脚本，自动覆盖为 26 台完整比较。",
            "",
        ]
    else:
        best_failure = min(rows, key=lambda row: row["failure_rate"])
        worst_failure = max(rows, key=lambda row: row["failure_rate"])
        best_return = max(rows, key=lambda row: row["norm_return"])
        worst_return = min(rows, key=lambda row: row["norm_return"])
        best_rmse = min(
            rows,
            key=lambda row: row["mean_body_position_rmse_m"],
        )
        lines += [
            "",
            "## 型号差异结论",
            "",
            f"- 最低失败率：**{best_failure['display_name']}**，"
            f"{best_failure['failure_rate'] * 100:.3f}%"
            f"（{best_failure['n_failed']} / 129,514）。",
            f"- 最高失败率：**{worst_failure['display_name']}**，"
            f"{worst_failure['failure_rate'] * 100:.3f}%"
            f"（{worst_failure['n_failed']} / 129,514）。",
            f"- 最高归一化回报：**{best_return['display_name']}**，"
            f"{best_return['norm_return']:.6f}。",
            f"- 最低归一化回报：**{worst_return['display_name']}**，"
            f"{worst_return['norm_return']:.6f}。",
            f"- 最低位置 RMSE：**{best_rmse['display_name']}**，"
            f"{best_rmse['mean_body_position_rmse_m'] * 1000:.1f} mm。",
            "",
            "### 机体属性与结果的相关性",
            "",
            "| 机体属性 | 与失败率 Pearson | 与失败率 Spearman | "
            "与归一化回报 Pearson | 与归一化回报 Spearman |",
            "|---|---:|---:|---:|---:|",
        ]
        for label, key in (
            ("执行器数量", "active_actuators"),
            ("质量", "mass_kg"),
            ("站立高度", "root_height_m"),
        ):
            correlation = payload["correlations"][key]
            fmt = lambda value: (
                "—" if value is None else f"{value:+.3f}"
            )
            lines.append(
                f"| {label} | "
                f"{fmt(correlation['failure_rate']['pearson'])} | "
                f"{fmt(correlation['failure_rate']['spearman'])} | "
                f"{fmt(correlation['norm_return']['pearson'])} | "
                f"{fmt(correlation['norm_return']['spearman'])} |",
            )
        lines += [
            "",
            "相关性只描述这 26 台样本的统计关系，不代表因果；"
            "执行器增益、质量分布、脚底几何和动作投影误差也会影响结果。",
            "",
            "### 分组平均表现",
            "",
        ]
        for title, groups in (
            ("按执行器数量", payload["groups"]["actuators"]),
            ("按质量", payload["groups"]["mass"]),
            ("按站立高度", payload["groups"]["height"]),
        ):
            lines += [
                f"#### {title}",
                "",
                "| 分组 | 台数 | 平均失败率 | 平均归一化回报 | 平均位置 RMSE mm |",
                "|---|---:|---:|---:|---:|",
            ]
            for group in groups:
                lines.append(
                    f"| {group['label']} | {group['n']} | "
                    f"{group['mean_failure_rate'] * 100:.3f}% | "
                    f"{group['mean_norm_return']:.6f} | "
                    f"{group['mean_rmse_m'] * 1000:.1f} |",
                )
            lines.append("")

    lines += [
        "## 图表",
        "",
        f"![失败率]({image_prefix}mimicnow_13x5100_failure_rate.png)",
        "",
        f"![归一化回报]({image_prefix}mimicnow_13x5100_return.png)",
        "",
        f"![机体属性与结果]({image_prefix}mimicnow_13x5100_body_vs_result.png)",
        "",
        f"![训练与评测耗时]({image_prefix}mimicnow_13x5100_time.png)",
        "",
    ]
    path.write_text("\n".join(lines))


def make_plots(payload: dict, docs_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    docs_dir.mkdir(parents=True, exist_ok=True)
    rows = payload["rows"]
    names = [row.get("plot_name", row["display_name"]) for row in rows]
    positions = np.arange(len(rows))
    stage = (
        ""
        if payload["complete"]
        else f" · partial {payload['completed']}/{payload['expected']}"
    )

    fig, axis = plt.subplots(figsize=(12, 6))
    values = [row["failure_rate"] * 100 for row in rows]
    axis.bar(positions, values, color="#2563eb")
    axis.set_xticks(positions, names, rotation=35, ha="right")
    axis.set_ylabel("Full-clip failure rate (%)")
    axis.set_title(
        "MimicNow 26x5100: failure rate on 129,514 clips" + stage,
    )
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(docs_dir / "mimicnow_13x5100_failure_rate.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(12, 6))
    values = [row["norm_return"] for row in rows]
    axis.bar(positions, values, color="#059669")
    axis.set_xticks(positions, names, rotation=35, ha="right")
    axis.set_ylabel("Normalized return")
    axis.set_title("MimicNow 26x5100: normalized return" + stage)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(docs_dir / "mimicnow_13x5100_return.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, key, xlabel in zip(
        axes,
        ("active_actuators", "mass_kg", "root_height_m"),
        ("Active actuators", "Mass (kg)", "Standing height (m)"),
    ):
        x = [row[key] for row in rows]
        y = [row["failure_rate"] * 100 for row in rows]
        returns = [row["norm_return"] for row in rows]
        scatter = axis.scatter(
            x,
            y,
            c=returns,
            cmap="viridis",
            s=75,
            edgecolors="black",
            linewidths=0.5,
        )
        for row, xi, yi in zip(rows, x, y):
            axis.annotate(
                row.get("plot_name", row["display_name"]),
                (xi, yi),
                fontsize=6,
                xytext=(3, 3),
                textcoords="offset points",
            )
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Failure rate (%)")
        axis.grid(alpha=0.25)
    fig.colorbar(
        scatter,
        ax=axes.ravel().tolist(),
        label="Normalized return",
    )
    fig.suptitle("Body attributes vs full-clip failure rate" + stage)
    fig.savefig(
        docs_dir / "mimicnow_13x5100_body_vs_result.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(12, 6))
    train_min = [
        (row["training_wall_seconds"] or 0.0) / 60
        for row in rows
    ]
    eval_min = [
        (row["evaluation_wall_seconds"] or 0.0) / 60
        for row in rows
    ]
    width = 0.38
    axis.bar(positions - width / 2, train_min, width, label="Training")
    axis.bar(positions + width / 2, eval_min, width, label="Evaluation")
    axis.set_xticks(positions, names, rotation=35, ha="right")
    axis.set_ylabel("Wall time (min)")
    axis.set_title(
        "RTX 5060 Ti 16 GB: training and evaluation time" + stage,
    )
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(docs_dir / "mimicnow_13x5100_time.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "results/mimicnow_13x5100",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=ROOT / "runs/mimicnow_13x5100",
    )
    parser.add_argument(
        "--profiles",
        type=Path,
        default=ROOT / "data/mimicnow_profiles.json",
    )
    parser.add_argument(
        "--progress",
        type=Path,
        default=ROOT / "results/mimicnow_13x5100/progress.json",
    )
    parser.add_argument("--docs-dir", type=Path, default=ROOT / "docs")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    args.results_dir = args.results_dir.resolve()
    args.runs_dir = args.runs_dir.resolve()
    args.profiles = args.profiles.resolve()
    args.progress = args.progress.resolve()
    args.docs_dir = args.docs_dir.resolve()

    rows, missing = load_rows(
        args.results_dir,
        args.runs_dir,
        args.profiles,
        args.allow_partial,
    )
    rows.sort(key=lambda row: row["failure_rate"])
    rows_by_robot = {row["robot"]: row for row in rows}
    progress = (
        _json(args.progress)
        if args.progress.exists()
        else {"robots": {}}
    )
    status = []
    for robot in DISPLAY_ROBOT_ORDER:
        if robot in rows_by_robot:
            state = "completed"
        else:
            state = (
                progress.get("robots", {})
                .get(robot, {})
                .get("status", "queued")
            )
        status.append({
            "robot": robot,
            "display_name": DISPLAY[robot],
            "status": state,
        })
    complete = len(rows) == len(ROBOTS)

    payload = {
        "format": "mimicnow_13x5100_comparison_v1",
        "snapshot_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "completed": len(rows),
        "expected": len(ROBOTS),
        "complete": complete,
        "missing": missing,
        "status": status,
        "config_alignment": (
            "48 shared fields identical to "
            "t1-mimicnow-community/configs/mimicnow.yaml; "
            "robot and motion_dir are selected per run"
        ),
        "budget": {
            "iterations": 5100,
            "default_num_envs": 4320,
            "environment_steps": 55_356_480,
            "evaluation_clips": 129_514,
        },
        "rows": rows,
        "correlations": {},
        "groups": {
            "actuators": group_summary(
                rows,
                "active_actuators",
                [-math.inf, 21, 30, math.inf],
                ["<=20", "21-29", ">=30"],
            ),
            "mass": group_summary(
                rows,
                "mass_kg",
                [-math.inf, 15, 40, math.inf],
                ["<15 kg", "15-40 kg", ">=40 kg"],
            ),
            "height": group_summary(
                rows,
                "root_height_m",
                [-math.inf, 0.6, 1.0, math.inf],
                ["<0.6 m", "0.6-1.0 m", ">=1.0 m"],
            ),
        },
    }
    if complete:
        for label, key in (
            ("active_actuators", "active_actuators"),
            ("mass_kg", "mass_kg"),
            ("root_height_m", "root_height_m"),
        ):
            x = np.asarray([row[key] for row in rows], dtype=float)
            payload["correlations"][label] = {
                "failure_rate": _correlations(
                    x,
                    np.asarray(
                        [row["failure_rate"] for row in rows],
                        dtype=float,
                    ),
                ),
                "norm_return": _correlations(
                    x,
                    np.asarray(
                        [row["norm_return"] for row in rows],
                        dtype=float,
                    ),
                ),
            }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.docs_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "comparison.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )
    markdown_report(
        payload,
        args.results_dir / "comparison.md",
        image_prefix="../../docs/",
        include_robot_images=False,
    )
    markdown_report(
        payload,
        args.docs_dir / "PER_ROBOT_COMPARISON.md",
        image_prefix="",
        include_robot_images=True,
    )
    if rows:
        make_plots(payload, args.docs_dir)
    print(
        f"wrote {args.results_dir / 'comparison.json'} and "
        f"{args.docs_dir / 'PER_ROBOT_COMPARISON.md'} "
        f"({len(rows)}/{len(ROBOTS)} robots)",
    )


if __name__ == "__main__":
    main()
