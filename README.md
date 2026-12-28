# Uni-MimicNow-Community

Uni-MimicNow 把 **13 台异构人形机器人** 放进同一个神经策略：11 台 MuJoCo Menagerie 人形机器人，
再加启元 Q1 和启元 T1 Pro。所有机器人共享一套 32 槽语义关节空间，通过
`robot_id` embedding 条件化，并用 joint/actuator mask 屏蔽不存在或不适用的自由度。

数据来自 MimicNow 的 **129,514 段 BONES-SEED 动作**。同一段动作会按各机器人语义关节
映射重定向，因此训练数据包含 `129,514 × 13 = 1,683,682` 个 robot-motion pair。

![Unified action masks](docs/robot_action_masks.png)

## 13 台机器人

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

## 训练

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

## 结果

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

## 权重与 ONNX

```text
weights/universal13_policy.pt        # PyTorch checkpoint，含 profiles
weights/universal13_policy.onnx      # 动态 batch 图
weights/universal13_policy.onnx.data # ONNX 外置权重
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

## 复现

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

导出 ONNX：

```bash
.venv/bin/python scripts/export_onnx.py
```

## 当前边界

本次已经完成“统一网络、robot embedding、32 槽 mask、13 台机器人联合训练和 ONNX
导出”。它训练的是**多机器人 robot-conditioned 动作先验/策略初始化**：

- 观测中的当前状态由参考轨迹加合成扰动得到，属于多机器人监督训练；
- 还没有把 13 套 MuJoCo-Warp 物理环境同时放进一个 world-model RL 循环；
- 尚无 13 台机器人各自的全库闭环物理评测，不能把这里的关节 MAE 当成真实机器人
  129,514 段的零失败结论；
- 下一步需要为每台机器人建立独立的 actor/critic/world-model adapter，并用真正的
  physics reset/step 替换合成状态，共享这里的 embedding、mask 和 action head。

代码与数据许可说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
