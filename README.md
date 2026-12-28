# Uni-MimicNow-Community

本仓库当前主线是为 **13 台异构机器人分别特训独立权重**：11 台 MuJoCo Menagerie
人形机器人，加上启元 Q1 和启元 T1 Pro。每台机器人分别训练自己的 policy、
world model、twin critic 和 replay，**不共享网络参数、优化器状态或最终权重**。

所有型号都使用同一套 MimicNow 训练流程与预算：129,514 段 BONES-SEED 动作、
5,100 iterations、55,356,480 环境步（默认 4,320 并行环境，高接触型号使用等总步数
显存分块，见机器人目录），并在本型号物理模型上完成
129,514 段全库评测。各型号只在官方资产、关节顺序、PD/力矩动力学、自碰撞代理和
动作重定向映射上适配。

**核心文档**

- [13 台机器人资产、图片与源文档](docs/ROBOT_CATALOG.md)
- [13 台机器人独立权重性能比较](docs/PER_ROBOT_COMPARISON.md)
- [实时训练进度](results/mimicnow_13x5100/progress.json)
- [逐机器人完整 MimicNow 训练配置](configs/mimicnow_full_budget.yaml)
- [逐机器人训练与评测队列](scripts/train_13robots.py)
- [旧共享模型研究原型](#共享模型研究原型legacy)

**交互展示网站：**
[https://dyhai.github.io/Uni-MimicNow-Community/](https://dyhai.github.io/Uni-MimicNow-Community/)
。网站当前展示的是早期共享模型中每个机器人的 mask、warm-start / live / EMA 对照；
独立特训结果以 [性能比较文档](docs/PER_ROBOT_COMPARISON.md) 和训练产物为准。

## 13 台机器人：独立权重目录

| 图片 | 机器人 | 源资产与官方文档 | 独立训练配置 |
|---|---|---|---|
| <img src="docs/robots/unitree_h1.png" width="84" alt="Unitree H1"> | **Unitree H1** | [MuJoCo Menagerie · H1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_h1) | 19 执行器，51.44 kg，高度 1.060 m |
| <img src="docs/robots/robotis_op3.png" width="84" alt="Robotis OP3"> | **Robotis OP3** | [MuJoCo Menagerie · OP3](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotis_op3) | 20 执行器，3.15 kg，高度 0.300 m |
| <img src="docs/robots/unitree_g1.png" width="84" alt="Unitree G1"> | **Unitree G1** | [MuJoCo Menagerie · G1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) | 29 执行器，33.34 kg，高度 0.790 m |
| <img src="docs/robots/pal_talos.png" width="84" alt="PAL TALOS"> | **PAL TALOS** | [MuJoCo Menagerie · TALOS](https://github.com/google-deepmind/mujoco_menagerie/tree/main/pal_talos) | 30 身体执行器，94.00 kg，高度 1.025 m |
| <img src="docs/robots/booster_t1.png" width="84" alt="Booster T1"> | **Booster T1** | [MuJoCo Menagerie · Booster T1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/booster_t1) | 23 执行器，31.61 kg，高度 0.665 m |
| <img src="docs/robots/toddlerbot_2xc.png" width="84" alt="ToddlerBot 2XC"> | **ToddlerBot 2XC** | [MuJoCo Menagerie · ToddlerBot 2XC](https://github.com/google-deepmind/mujoco_menagerie/tree/main/toddlerbot_2xc) | 30 驱动关节，3.45 kg，高度 0.310 m |
| <img src="docs/robots/pndbotics_adam_lite.png" width="84" alt="PNDbotics Adam Lite"> | **PNDbotics Adam Lite** | [MuJoCo Menagerie · Adam Lite](https://github.com/google-deepmind/mujoco_menagerie/tree/main/pndbotics_adam_lite) | 25 执行器，58.19 kg，高度 0.930 m |
| <img src="docs/robots/apptronik_apollo.png" width="84" alt="Apptronik Apollo"> | **Apptronik Apollo** | [MuJoCo Menagerie · Apollo](https://github.com/google-deepmind/mujoco_menagerie/tree/main/apptronik_apollo) | 32 执行器，80.90 kg，高度 1.016 m |
| <img src="docs/robots/berkeley_humanoid.png" width="84" alt="Berkeley Humanoid"> | **Berkeley Humanoid** | [MuJoCo Menagerie · Berkeley Humanoid](https://github.com/google-deepmind/mujoco_menagerie/tree/main/berkeley_humanoid) | 12 执行器，16.06 kg，高度 0.515 m |
| <img src="docs/robots/fourier_n1.png" width="84" alt="Fourier N1"> | **Fourier N1** | [MuJoCo Menagerie · Fourier N1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/fourier_n1) | 23 执行器，39.73 kg，高度 0.700 m |
| <img src="docs/robots/toddlerbot_2xm.png" width="84" alt="ToddlerBot 2XM"> | **ToddlerBot 2XM** | [MuJoCo Menagerie · ToddlerBot 2XM](https://github.com/google-deepmind/mujoco_menagerie/tree/main/toddlerbot_2xm) | 30 驱动关节，3.77 kg，高度 0.310 m |
| <img src="docs/robots/qyro_q1.png" width="84" alt="启元 Q1"> | **启元 Q1** | [QyroTech Q1 URDF](https://github.com/QyroTech/qyro-q1-urdf)、[Q1 SDK](https://github.com/QyroTech/qyro-q1-sdk)、[Q1-MimicNow-Community](https://github.com/DYHAI/Q1-MimicNow-Community) | 22 执行器，16.92 kg，高度 0.420 m |
| <img src="docs/robots/qyro_t1_pro.png" width="84" alt="启元 T1 Pro"> | **启元 T1 Pro** | [QyroTech T1 URDF](https://github.com/QyroTech/qyro-t1-urdf)、[T1 SDK](https://github.com/QyroTech/qyro-t1-sdk)、[T1-MimicNow-Community](https://github.com/DYHAI/t1-mimicnow-community) | 14 执行器，16.19 kg，高度 0.713 m；12 位置 + 2 轮力矩 |

Booster T1 与启元 T1 Pro 是两台完全不同的机器人。每个型号的资产来源、图片、输入输出
维度、执行器语义、许可和权重路径详见 [ROBOT_CATALOG.md](docs/ROBOT_CATALOG.md)。

## 独立权重训练与性能比较

每台机器人分别从零初始化网络和 replay，执行与
[`t1-mimicnow-community`](https://github.com/DYHAI/t1-mimicnow-community) 对齐的完整
MimicNow 流程：

| 项目 | 每台机器人配置 |
|---|---:|
| 参考动作 | 129,514 段 BONES-SEED |
| iterations | 5,100 |
| 并行环境 | 默认 4,320；高接触型号见显存适配表 |
| environment steps | 55,356,480 |
| world-model-only warmup | 1,200 iter |
| policy hidden | `[2048, 1024, 512, 256]` |
| world model hidden | `[2048, 2048, 2048]` |
| imagination horizon | 32 |
| 全库评测动作 | 129,514 |

RTX 5060 Ti 16 GB 下，G1 使用 actor micro-batch 64；TALOS 与高接触/高关节型号采用
`num_envs × vector_steps` 的等总步数显存适配，保证最终仍为同一 5,100 iter 和
55,356,480 环境步。精确分块与接触容量见
[ROBOT_CATALOG.md 的显存适配表](docs/ROBOT_CATALOG.md#rtx-5060-ti-16-gb-的等总步数显存适配)。

逐型号结果由 [`scripts/compare_13robots.py`](scripts/compare_13robots.py) 从训练日志与
129,514 段真实物理评测自动生成：

- [实时性能比较文档](docs/PER_ROBOT_COMPARISON.md)：失败率、归一化回报、位置 RMSE、
  训练/评测耗时、自由度/质量/身高相关性；
- [结果 JSON](results/mimicnow_13x5100/comparison.json)；
- [自动比较图表](docs/mimicnow_13x5100_failure_rate.png)。

未完成型号在比较页中明确标记为训练中、评测中或排队中；全部 13 台完成后，后台等待器会
自动重写为完整最终比较。启元 Q1 与启元 T1 Pro 复用各自公开仓库中相同 5,100 iter
预算的完整结果，不重复训练。

## 共享模型研究原型（legacy）

从本节到“逐机器人完整 MimicNow 对照训练（当前主线）”之前，内容保留用于复现早期
“一个共享神经网络条件化控制 13 台机器人”的研究原型。
该原型共享同一套 policy / world model、使用 32 槽 canonical action 和
`robot_id` embedding，只训练了 532,480 个真实环境步；它**不是当前逐机器人独立权重
交付方案，也不等价于 MimicNow 的 55,356,480 环境步单机预算**。

![Unified action masks](docs/robot_action_masks.png)

## 共享原型：13 台机器人与统一语义

| ID | 机器人 | 来源 | 可映射执行器槽位 |
|---:|---|---|---:|
| 0 | Unitree H1 | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_h1) | 19 |
| 1 | Robotis OP3 | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotis_op3) | 20 |
| 2 | Unitree G1 | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) | 29 |
| 3 | PAL TALOS | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/pal_talos) | 30 |
| 4 | Booster T1 | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/booster_t1) | 23 |
| 5 | ToddlerBot 2XC | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/toddlerbot_2xc) | 30 |
| 6 | PNDbotics Adam Lite | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/pndbotics_adam_lite) | 25 |
| 7 | Apptronik Apollo | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/apptronik_apollo) | 32 |
| 8 | Berkeley Humanoid | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/berkeley_humanoid) | 12 |
| 9 | Fourier N1 | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/fourier_n1) | 23 |
| 10 | ToddlerBot 2XM | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/toddlerbot_2xm) | 30 |
| 11 | 启元 Q1 | QyroTech Q1 v3 官方资产 | 22 |
| 12 | 启元 T1 Pro | QyroTech T1 Pro 官方资产 | 14 |

注意：

- **Booster T1 和启元 T1 Pro 是两台完全不同的机器人**。
- 表中是能映射进统一语义空间的身体执行器。Menagerie 页面中的部分 “DoF” 还包含
  浮动基、被动闭链或夹爪内部自由度，例如 TALOS 标为 44 DoF，但身体执行器为 30 个；
  gripper/finger 通道没有纳入本次统一动作头。
- QyroTech T1 Pro 的 14 个通道中包括 2 个轮电机。当前离线动作先验训练把它们映射到
  脚踝 pitch 语义槽；真机闭环时仍需换成轮端力矩/速度控制器。

## 统一语义空间

32 个 canonical 槽位依次是：

```text
0-5    left hip yaw/roll/pitch, knee, ankle pitch/roll
6-11   right hip yaw/roll/pitch, knee, ankle pitch/roll
12-14  waist yaw/roll/pitch
15-21  left shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw
22-28  right shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw
29-31  head yaw/roll/pitch
```

`tools/build_robot_profiles.py` 对每个 MJCF 自动提取：

- 执行器到 canonical slot 的映射；
- 站立 keyframe/默认关节角；
- 关节限位；
- 站立姿态下的世界旋转轴，并据此自动计算符号；
- 机器人站立高度、质量；
- `joint_mask` 和 `actuator_mask`。

每台机器人的完整 profile 在 [`data/profiles.json`](data/profiles.json)。

## 一个模型里的 robot embedding 和 mask

统一策略结构：

```text
motion goal (10 frames) ─┐
robot_id → Embedding(64) ├─→ motion encoder → z(32)
joint/actuator masks ────┘

z + 10-frame observation history + robot embedding
    → masked action decoder
    → 32-channel shared action
    → action * actuator_mask
```

具体维度：

| 项 | 尺寸 |
|---|---:|
| canonical joint slots | 32 |
| observation | 172 |
| goal | 10 × 79 = 790 |
| robot embedding | 64 |
| policy hidden | `[2048, 1024, 512, 256]` |
| encoder hidden | `[1024, 512, 256]` |
| latent | 32 |
| output | 32，随后应用 `actuator_mask` |

输出 mask 不是只在 loss 中忽略：网络前向也执行 `action = raw_action * actuator_mask`，
所以无效通道不会进入机器人适配器。

`metarobot/controller.py` 再把共享动作还原成当前机器人真实关节目标：

```python
adapter = RobotActionAdapter(profile)
joint_targets = adapter.target_positions(shared_action_32)
```

## 第一阶段：监督式 warm-start

本次正式本地训练配置：

| 项目 | 配置 |
|---|---|
| 机器人 | 13 |
| 动作库 | 129,514 段 BONES-SEED |
| 训练 / 验证 clips | 126,923 / 2,591（按 clip 每 50 段留 1 段） |
| training steps | 30,000 |
| batch size | 1,024 |
| 每步观测窗口 | 10 帧历史 + 10 帧未来 goal |
| 训练采样数 | 30.72M 个 robot-conditioned 样本窗口 |
| optimizer | AdamW，LR `3e-4`，weight decay `1e-4` |
| GPU | NVIDIA RTX 5060 Ti 16 GB |
| wall time | 176.3 秒 |
| 辅助损失 | robot-ID classification，权重 0.02 |

训练对当前关节位置加入 `σ=0.1` 的扰动，学习从含噪当前状态和未来参考动作恢复统一
动作目标。机器人均匀采样，因此每台机器人每批获得相同数量样本。

![Training curve](docs/training_curve.png)

## Warm-start 监督验证结果

独立验证集、每台机器人均覆盖的结果：

| 指标 | 数值 |
|---|---:|
| masked action MAE | **0.02663** |
| masked action RMSE | **0.04099** |
| joint MAE | **0.00666 rad**（约 0.38°） |
| robot embedding 平均非对角 cosine | 0.1568 |
| robot embedding 最大非对角 cosine | 0.8063 |

13 台机器人各自的 joint MAE 约为 `0.0055–0.0089 rad`；G1 为 0.00585 rad，Q1 为
0.00778 rad，T1 Pro 为 0.00889 rad。

![Per-robot evaluation](docs/per_robot_evaluation.png)

完整指标见 [`results/universal13_30k/full_eval.json`](results/universal13_30k/full_eval.json)。

## 第二阶段：完成的 MimicNow-RL 闭环训练

监督模型只作为 policy warm-start。`world model` 与 `twin critic` 从零开始，在真实
Newton / MuJoCo-Warp 物理闭环中训练。

### 算法链路

| 模块 | 实现 |
|---|---|
| 真实物理环境 | [`metarobot/rl_env.py`](metarobot/rl_env.py)：13 套 USD，128 并行环境，32 槽 canonical state，真实接触与 self-collision |
| Shared replay | [`metarobot/rl_replay.py`](metarobot/rl_replay.py)：跨机器人 host replay；按 episode done 与机器人 block segment 做 window mask；从真实轨迹重建 10 帧 observation history |
| World model | [`metarobot/rl_models.py`](metarobot/rl_models.py)：robot embedding、32 槽 mask、running input/output/inc normalizer、semi-implicit `0.625` 积分、8 步自回归窗口 |
| Actor | 从真实 replay 起点在冻结 world model 中 rollout 8 步，BPTT 优化 tracking reward、逐机器人自碰撞 clearance barrier 与软存活 |
| Critic | robot-conditioned twin critic； imagined rollout 上计算 ordered λ-return，用 Polyak target critic bootstrap |
| 混合随机训练 | 随机 shuffling 的 robot micro-block 采集；同一 replay 内使用 robot-balanced sampler，使每个 WM / actor / critic batch 均匀随机混合 13 种身体 |
| Reset curriculum | 40% Thompson hard-fragment review、25% reverse run-up、20% carried-state reset；另做 action noise（50% 环境） |
| World-model exam | 每 20 次迭代取 256 个片段，在 learned world model 中从首帧 rollout 32 步，把高风险片段送回 reset 池 |
| 交付权重 | live policy + half-life 100 actor updates 的 EMA policy |
| 数值保护 | pseudo-Huber world-model loss、异常轨迹过滤、NaN/爆炸状态 teacher-forcing mask、actor finite/survival gate、catastrophic exam 回滚 |

世界模型不是纯单步拟合：一个 8 步窗口的前向预测会逐帧作为下一步输入，actor 的 BPTT
也穿过同一个半隐式动力学模型。真实 replay 的起点会携带原始 10 帧观测历史，而不是把
当前观测重复 10 次。

### 正式本地训练配置

训练日志与汇总归档在
[`results/unimimicnow_rl_13robot_final`](results/unimimicnow_rl_13robot_final)；
完整 PyTorch checkpoint 位于 [`weights/unimimicnow_rl_full.pt`](weights/unimimicnow_rl_full.pt)。

| 项目 | 配置 |
|---|---:|
| 机器人 | 13，每台独立物理 block，共享 policy / world model / critic / replay |
| 并行环境 | 128 |
| 每台机器人 iterations | 80 |
| 每轮 vector steps | 4 |
| 总 vector steps | 4,160 |
| 真实环境步 | **532,480** |
| Host replay | 4,176 vector steps（覆盖全部 13 个 block） |
| World-model warmup | 每台 16 iterations；第 8 轮额外 80 个动力学 batch |
| World-model batch × window × updates | `256 × 8 × 2` |
| Actor batch × horizon | `64 × 8` |
| Learning rate | policy `3e-6` / world model `5e-5` / critic `5e-5` |
| Reset noise | 0.15 |
| EMA half-life | 100 actor updates |
| GPU / wall time | RTX 5060 Ti 16 GB / **870.7 秒（14.5 分钟）** |

![MimicNow-RL training curves](docs/rl_training_curve.png)

### 同条件 held-out 真实物理评测

评测协议：每台机器人从 2,591 个 held-out clips 中确定性等距抽取 128 个完整动作，
共 **1,664 个 full-clip rollouts**。三份策略用完全相同的初态、deterministic action、
观测协议与 termination 阈值，从 clip 第一帧运行到结束或提前终止。

完整数据见
[`results/unimimicnow_rl_13robot_eval.json`](results/unimimicnow_rl_13robot_eval.json)。

| 指标（13 机器人平均） | Warm-start | RL live | RL EMA |
|---|---:|---:|---:|
| Normalized return | 0.02040 | **0.04009（+96.5%）** | 0.03189 |
| Mean clip survival fraction | 0.07582 | **0.11207（+47.8%）** | 0.10299 |
| Full-clip early failure rate | 0.9982 | **0.9964** | 0.9976 |

| 机器人 | Warm return | Live return | EMA return | Live Δ | Survival fraction warm → live |
|---|---:|---:|---:|---:|---:|
| Unitree H1 | 0.0080 | **0.0313** | 0.0194 | +0.0233 | 0.077 → 0.109 |
| Robotis OP3 | 0.0488 | **0.0924** | 0.0734 | +0.0436 | 0.112 → 0.195 |
| Unitree G1 | 0.0822 | **0.1140** | 0.1023 | +0.0318 | 0.191 → 0.231 |
| PAL TALOS | 0.0350 | **0.0449** | 0.0440 | +0.0099 | 0.144 → 0.139 |
| Booster T1 | 0.0113 | **0.0420** | 0.0309 | +0.0307 | 0.046 → 0.138 |
| ToddlerBot 2XC | -0.0005 | **0.0187** | 0.0131 | +0.0192 | 0.049 → 0.062 |
| PNDbotics Adam Lite | 0.0069 | **0.0209** | 0.0151 | +0.0140 | 0.046 → 0.084 |
| Apptronik Apollo | 0.0349 | 0.0340 | 0.0346 | -0.0010 | 0.051 → 0.051 |
| Berkeley Humanoid | 0.0193 | **0.0560** | 0.0343 | +0.0367 | 0.087 → 0.156 |
| Fourier N1 | 0.0029 | **0.0212** | 0.0111 | +0.0183 | 0.036 → 0.106 |
| ToddlerBot 2XM | -0.0004 | **0.0165** | 0.0132 | +0.0169 | 0.051 → 0.052 |
| 启元 Q1 | 0.0052 | **0.0150** | 0.0105 | +0.0098 | 0.035 → 0.077 |
| 启元 T1 Pro | 0.0114 | **0.0143** | 0.0128 | +0.0029 | 0.061 → 0.058 |

![Closed-loop held-out evaluation](docs/rl_per_robot_eval.png)

结论：

- live policy 在 13 台机器人中的 **12 台**提升 held-out normalized return；
  Apptronik Apollo 基本持平（`-0.0010`）；
- 轨迹平均回报提升约 1.96×，但 full-clip early failure rate 仍很高，不能表述成
  “已掌握 129,514 段动作”；
- 训练 block 结束时 50-step reset-window 评测的 survival 为 92–98%，它衡量的是从
  任意可恢复帧继续运行；上表的 full-clip 评测从动作第一帧开始，难度显著更高。

### 交互展示网站

网站位于 [`docs/index.html`](docs/index.html)，可直接本地打开，也可以发布到 GitHub Pages：

```bash
cd docs
python -m http.server 8000
# http://localhost:8000
```

功能：

- 机器人下拉框，按 MuJoCo Menagerie / 启元机器人分组列出 13 台型号；
- 策略下拉框 / 卡片，切换 warm-start、RL live、RL EMA；
- 32 槽关节图随型号更新，直接用 action mask 显示哪些电机真实存在；
- 动态比较 normalized return、mean survival fraction、early failure 与 P10–P90；
- URL 参数可分享具体机器人，例如 `?robot=qyro_q1&policy=live`；
- 表格行点击后同步切换上方机器人；
- 数据由 [`tools/build_rl_site_data.py`](tools/build_rl_site_data.py) 从评测 JSON 自动生成，
  避免网页数字与实验结果不一致。

## 逐机器人完整 MimicNow 对照训练（当前主线）

上面的 13 机器人共享模型与 MimicNow 的单机器人训练预算**不等价**：它只训练了
532,480 个真实环境步，而完整 MimicNow 对照是每台机器人独立训练 5,100 iter、
4,320 并行环境、55,356,480 个环境步，再完成 129,514 段动作的全库评测。

逐机器人完整对照使用与
[`t1-mimicnow-community`](https://github.com/DYHAI/t1-mimicnow-community)
相同的闭环算法、网络宽度、采集/回放、world-model exam、reset curriculum、
EMA 和超参，配置文件为
[`configs/mimicnow_full_budget.yaml`](configs/mimicnow_full_budget.yaml)。每台机器人
都有全新的 policy、world model、critic 和 replay，只在机器人 profile、控制动力学、
自碰撞 proxy 与动作重定向映射上按型号适配。

每台机器人输出自己的 `final.pt`（EMA policy）与 `final_live.pt`，以及
`final_evaluation.json`；它们不共享参数，也不依赖共享原型的 `robot_id` embedding
或 canonical mask。启元 Q1 与启元 T1 Pro 复用各自公开仓库中同预算的权重与全库评测；
其余 11 台 Menagerie 机器人在本仓库依次特训。

顺序训练全部 13 台：

```bash
.venv/bin/python scripts/train_13robots.py
```

队列按 `unitree_h1`、`robotis_op3`、`unitree_g1`、`pal_talos`、`booster_t1`、
`toddlerbot_2xc`、`pndbotics_adam_lite`、`apptronik_apollo`、
`berkeley_humanoid`、`fourier_n1`、`toddlerbot_2xm`、`qyro_q1`、
`qyro_t1_pro` 的顺序串行执行；单台产物写入
`runs/mimicnow_13x5100/<序号>_<型号>/`，汇总写入
`results/mimicnow_13x5100/summaries/`，实时状态写入
`results/mimicnow_13x5100/progress.json`。未直接提供动作库的 9 台 Menagerie
机器人会先从 62 列 Q1 BONES-SEED store 确定性重定向到临时 store，并在该台训练与
全库评测完成后清理。

G1 在 RTX 5060 Ti 16 GB 上使用 actor micro-batch 64、梯度累积保持总 batch 1,024，
并使用验证过的 G1 资产与碰撞网络。该设置只改变显存分块，不改变网络、训练预算或更新
公式。完整逐台配置、图片与来源见 [ROBOT_CATALOG.md](docs/ROBOT_CATALOG.md)，实时
结果见 [PER_ROBOT_COMPARISON.md](docs/PER_ROBOT_COMPARISON.md)。

## 共享原型权重与 ONNX

```text
weights/universal13_policy.pt        # PyTorch checkpoint，含 profiles
weights/universal13_policy.onnx      # 动态 batch 图
weights/universal13_policy.onnx.data # ONNX 外置权重

weights/unimimicnow_rl_policy.pt       # RL live policy + world model + critic
weights/unimimicnow_rl_ema_policy.pt   # RL EMA policy + world model + critic
weights/unimimicnow_rl_full.pt         # 完整 RL checkpoint（policy / EMA / WM / twin critic）
weights/unimimicnow_rl_policy.onnx     # 最终 live policy ONNX
weights/unimimicnow_rl_policy.onnx.data
```

ONNX 输入：

```text
obs_hist      float32 [batch, 10, 172]
goal          float32 [batch, 790]
robot_id      int64   [batch]
joint_mask    float32 [batch, 32]
actuator_mask float32 [batch, 32]
```

输出：

```text
masked_action float32 [batch, 32]
```

## 共享原型复现（legacy）

准备 Menagerie、Q1、T1 资产路径后生成 profiles：

```bash
.venv/bin/python tools/build_robot_profiles.py \
  --menagerie /path/to/mujoco_menagerie \
  --q1-xml /path/to/q1_v3_mc_without_scene.xml \
  --t1-xml /path/to/T1-V2.xml
```

训练：

```bash
.venv/bin/python scripts/train_universal.py \
  --motion-dir /path/to/bones_seed/q1_50hz \
  --output-dir runs/universal13_30k \
  --steps 30000 --batch-size 1024
```

独立验证：

```bash
.venv/bin/python scripts/evaluate_universal.py \
  --checkpoint weights/universal13_policy.pt \
  --motion-dir /path/to/bones_seed/q1_50hz \
  --output results/universal13_30k/full_eval.json
```

导出 warm-start ONNX：

```bash
.venv/bin/python scripts/export_onnx.py
```

训练 13 机器人真实物理 MimicNow-RL：

```bash
.venv/bin/python scripts/train_meta_rl.py \
  --num-envs 128 --block-iters 80 --vector-steps 4 \
  --wm-batch 256 --wm-length 8 --wm-updates 2 \
  --wm-pretrain-at 8 --wm-pretrain-steps 80 --wm-warmup-iters 16 \
  --wm-lr 5e-5 --policy-lr 3e-6 --critic-lr 5e-5 \
  --actor-batch 64 --actor-horizon 8 --critic-updates 1 \
  --actor-min-survival 0.20 --ema-halflife 100 \
  --reset-noise 0.15 --hard-share 0.4 --carry-share 0.2 \
  --exam-every 20 --exam-clips 256 --exam-horizon 32 --exam-risk 0.6 \
  --eval-steps 50 --log-every 4 --checkpoint-every 160 \
  --seed 0 --output-dir runs/unimimicnow_rl_13robot_final
```

拟合逐机器人真实几何 clearance barrier：

```bash
.venv/bin/python tools/fit_collision_barrier.py \
  --output weights/collision_barrier.pt \
  --steps 30000
```

持续加大的 MimicNow 风格长预算为每台 5,100 iterations，总计 **66,300 iterations**；
使用 256 并行环境、每轮 4 vector steps，总计 **67,891,200 环境步**。机器人按 128-iter
micro-block 随机 wave 采集，首轮覆盖全部 13 台后才开始优化，此后每次更新使用
robot-balanced mixed replay。它从上一轮完整 checkpoint 继承网络，但 iteration budget
从 0 开始，并使用 cosine LR 衰减与完整 optimizer/分机器人进度恢复：

```bash
.venv/bin/python scripts/train_meta_rl.py \
  --init-full-checkpoint weights/unimimicnow_rl_full.pt \
  --collision-barrier weights/collision_barrier.pt \
  --num-envs 256 --block-iters 5100 --mix-block-iters 128 \
  --vector-steps 4 --replay-steps 0 \
  --wm-batch 256 --wm-length 8 --wm-updates 2 \
  --wm-pretrain-at -1 --wm-pretrain-steps 80 --wm-warmup-iters 16 \
  --wm-lr 5e-5 --policy-lr 3e-6 --critic-lr 5e-5 \
  --lr-schedule cosine --lr-floor 0.1 \
  --actor-batch 64 --actor-horizon 8 --critic-updates 1 \
  --actor-min-survival 0.20 --ema-halflife 150 \
  --reset-noise 0.15 --hard-share 0.4 --carry-share 0.2 \
  --exam-every 50 --exam-clips 256 --exam-horizon 32 --exam-risk 0.6 \
  --eval-steps 50 --checkpoint-every 1024 --log-every 100 \
  --seed 0 --output-dir runs/unimimicnow_rl_mixed_13x5100
```

实时查看进度、吞吐与 ETA：

```bash
.venv/bin/python tools/check_rl_progress.py \
  --run runs/unimimicnow_rl_mixed_13x5100
```

中断后从最近 snapshot 恢复：

```bash
.venv/bin/python scripts/train_meta_rl.py \
  --resume runs/unimimicnow_rl_mixed_13x5100/checkpoints/step_XXXXXX.pt \
  [与原始运行相同的配置参数]
```

同条件 held-out 完整动作评测：

```bash
.venv/bin/python scripts/evaluate_meta_rl.py \
  --checkpoints weights/universal13_policy.pt \
    runs/unimimicnow_rl_13robot_final/final_policy.pt \
    runs/unimimicnow_rl_13robot_final/final_ema_policy.pt \
  --names warm_start live ema \
  --clips 128 \
  --output results/unimimicnow_rl_13robot_eval.json
```

生成报告图表和交互网站数据：

```bash
.venv/bin/python tools/make_rl_report_plots.py \
  --log results/unimimicnow_rl_13robot_final/train_log.csv \
  --eval results/unimimicnow_rl_13robot_eval.json

.venv/bin/python tools/build_rl_site_data.py \
  --output docs/rl_data.js
```

导出最终 RL policy ONNX：

```bash
.venv/bin/python scripts/export_onnx.py \
  --checkpoint weights/unimimicnow_rl_policy.pt \
  --output weights/unimimicnow_rl_policy.onnx
```

## 共享原型当前边界（legacy）

已经完成的范围：

- 13 套 USD 资产均能在 Isaac Lab 3 / Newton / MuJoCo-Warp 中作为 floating-root
  articulation 加载；
- policy、world model、twin critic、replay、真实物理采集、actor BPTT、world-model
  exam、Thompson hard-fragment reset、carried-state reset 和 EMA 已组成闭环；
- 同一份共享模型在 1,664 个 held-out 完整动作上完成了 warm-start / live / EMA
  同条件物理对比；
- live policy 在平均 normalized return 上相对 warm-start 提升约 96.5%，13 台中有
  12 台提升。

本轮已修复的边界：

- **自碰撞想象 barrier**：[`tools/fit_collision_barrier.py`](tools/fit_collision_barrier.py)
  从 13 台 MJCF 的真实 collision geoms 采样 214,500 个姿态，用
  `mujoco.mj_geomDistance` 生成 32 对/机器人的 signed-distance 标签，训练共享
  [collision barrier](metarobot/collision.py)。validation MAE 3.44 mm，near-contact
  MAE 4.45 mm。Actor 的 imagined reward 已替换为 clearance/admissibility cost，
  不再使用 joint-limit + action-rate 代理；
- **启元 T1 Pro 混合控制**：12 个关节走 position-target，`RL_FOOT_Joint` 和
  `RR_FOOT_Joint` 通过零刚度 actuator 走 direct torque（10.5 N·m/action，15 N·m
  clamp）；`reference_mask` 不再要求轮角跟踪 BONES-SEED 脚踝，但 policy 观测仍包含
  轮角度和轮速度；
- **随机混合训练**：每个 128-iter robot micro-block 按随机 wave 调度，transition
  汇入同一个 mixed replay；`MetaReplay` 使用 robot-balanced sampler，使每个 WM、
  actor 和 critic batch 均匀混合 13 种身体。未覆盖全部 13 台前不进行优化；
- **新训练预算**：每台 5,100 iter，总计 66,300 iter；256 并行环境 × 4 vector steps，
  总计 **67,891,200 环境步（超过原论文约 5,500 万步）**，使用 cosine LR 到 10%。

新长训练仍在进行中，完成前网站与评测表继续展示已经完成的 1,040-iter / 532,480-step
基线结果。仍需明确的边界：

- 已发布评测的 full-clip early failure rate 仍接近 100%；67.9M-step 新模型的
  1,664-clip 评测要等训练完成；
- Newton 的 `ArticulationView` 拒绝每个 world 的 articulation 数量变化，因此不能在
  单个 Newton world 同时放不同关节拓扑。本实现通过随机 micro-block 采集 +
  robot-balanced mixed replay 实现模型更新的 13 体随机混训，而不是同时渲染
  13 种 articulation 的单一 scene；
- T1 wheel torque 已在 Newton 中验证方向响应和 limit，但仍需要在真机 SDK /
  PrimeConsole 上验证轮端标识、符号、总线延迟与直接 torque 权限；
- 交互网站已支持机器人、策略下拉切换和真实评测数据；逐机器人的最终策略渲染视频
  仍可继续补充到 `docs/media/`。

代码与数据许可说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
