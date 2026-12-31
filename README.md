# Uni-MimicNow-Community

本仓库为 **26 台异构机器人分别训练独立权重**。每台机器人都有独立的：

- policy
- world model
- twin critic
- replay buffer
- optimizer state
- EMA policy
- 129,514 段全库评测结果

不同机器人之间**不共享网络参数、训练状态或最终权重**。所有型号采用相同的 MimicNow
训练流程和总预算，但分别使用本型号的官方资产、关节顺序、PD/力矩参数、action scale、
自碰撞代理、动作重定向和独立推理权重。

每台机器人的固定预算为：

| 项目 | 配置 |
|---|---:|
| 参考动作库 | 129,514 段 BONES-SEED |
| iterations | 5,100 |
| 环境步 | 55,356,480 |
| world-model-only warmup | 1,200 iter |
| policy hidden | `[2048, 1024, 512, 256]` |
| world model hidden | `[2048, 2048, 2048]` |
| imagination horizon | 32 |
| 全库评测 | 129,514 段 |

**文档**

- [交互展示网站（26 种机器人动作浏览器）](https://dyhai.github.io/Uni-MimicNow-Community/)
- [历史共享策略研究归档](https://dyhai.github.io/Uni-MimicNow-Community/research.html)
- [网站功能与资源重建说明](docs/WEB_VIEWER.md)
- [26 台机器人资产、图片与源文档](docs/ROBOT_CATALOG.md)
- [26 台机器人独立权重性能比较](docs/PER_ROBOT_COMPARISON.md)
- [实时训练进度](results/mimicnow_13x5100/progress.json)
- [完整训练配置](configs/mimicnow_full_budget.yaml)
- [逐机器人训练队列](scripts/train_13robots.py)

## 26 台机器人独立权重目录

| 图片 | 机器人 | 源资产与官方文档 | 独立训练配置与权重 |
|---|---|---|---|
| <img src="docs/robots/unitree_h1.png" width="84" alt="Unitree H1"> | **Unitree H1** | [MuJoCo Menagerie · H1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_h1) | 19 执行器 · 51.44 kg · [独立权重](weights/unitree_h1_mimicnow_5100.pt) |
| <img src="docs/robots/unitree_g1.png" width="84" alt="Unitree G1"> | **Unitree G1** | [MuJoCo Menagerie · G1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) | 29 执行器 · 33.34 kg · [独立权重](weights/unitree_g1_mimicnow_5100.pt) |
| <img src="docs/robots/unitree_g1_plus.png" width="84" alt="Unitree G1+"> | **Unitree G1+** | [unitree_ros · G1+ 31-DoF](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_pl.xml) | 31 执行器 · 35.31 kg · [独立权重](weights/unitree_g1_plus_mimicnow_5100.pt) |
| <img src="docs/robots/unitree_h1_2.png" width="84" alt="Unitree H1-2"> | **Unitree H1-2** | [unitree_ros · H1-2 handless](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/h1_2_description/h1_2_handless.xml) | 27 执行器 · 66.98 kg · [独立权重](weights/unitree_h1_2_mimicnow_5100.pt) |
| <img src="docs/robots/unitree_h2.png" width="84" alt="Unitree H2"> | **Unitree H2** | [unitree_ros · H2](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/h2_description/H2.urdf) | 31 身体执行器 · 75.59 kg · [独立权重](weights/unitree_h2_mimicnow_5100.pt) |
| <img src="docs/robots/unitree_h2_plus.png" width="84" alt="Unitree H2 Plus"> | **Unitree H2 Plus** | [unitree_ros · H2 Plus](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/h2_plus/H2_Plus.urdf) | 31 身体执行器 · 77.24 kg · [独立权重](weights/unitree_h2_plus_mimicnow_5100.pt) |
| <img src="docs/robots/unitree_r1.png" width="84" alt="Unitree R1"> | **Unitree R1** | [unitree_ros · R1](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/r1_description/R1.urdf) | 26 执行器 · 29.14 kg · [独立权重](weights/unitree_r1_mimicnow_5100.pt) |
| <img src="docs/robots/qyro_q1.png" width="84" alt="启元 Q1"> | **启元 Q1** | [QyroTech Q1 URDF](https://github.com/QyroTech/qyro-q1-urdf)、[Q1 SDK](https://github.com/QyroTech/qyro-q1-sdk)、[Q1-MimicNow-Community](https://github.com/DYHAI/Q1-MimicNow-Community) | 22 执行器 · 16.92 kg · [Q1 独立权重](https://github.com/DYHAI/Q1-MimicNow-Community/blob/main/weights/q1_5100steps_129514.pt) |
| <img src="docs/robots/qyro_t1_pro.png" width="84" alt="启元 T1 Pro"> | **启元 T1 Pro** | [QyroTech T1 URDF](https://github.com/QyroTech/qyro-t1-urdf)、[T1 SDK](https://github.com/QyroTech/qyro-t1-sdk)、[T1-MimicNow-Community](https://github.com/DYHAI/t1-mimicnow-community) | 14 执行器 · 16.19 kg · [T1 Pro 独立权重](https://github.com/DYHAI/t1-mimicnow-community/blob/main/weights/t1_5100steps_129514.pt) |
| <img src="docs/robots/agibot_a3.png" width="84" alt="AgiBot A3"> | **AgiBot A3** | [A3-A3U-robot-model · A3 P1.0](https://github.com/AgibotTech/A3-A3U-robot-model/tree/main/a3_p1d0) | 31 身体执行器 · 56.80 kg · [独立权重](weights/agibot_a3_mimicnow_5100.pt) |
| <img src="docs/robots/agibot_a3_ultra.png" width="84" alt="AgiBot A3 Ultra"> | **AgiBot A3 Ultra** | [A3-A3U-robot-model · A3 Ultra P1.0](https://github.com/AgibotTech/A3-A3U-robot-model/tree/main/a3_ultra_p1d0) | 31 身体执行器 · 60.01 kg · [独立权重](weights/agibot_a3_ultra_mimicnow_5100.pt) |
| <img src="docs/robots/agibot_x2_ultra.png" width="84" alt="AgiBot X2 Ultra"> | **AgiBot X2 Ultra** | [agibot_x2_urdf · X2 Ultra v1.4](https://github.com/AgibotTech/agibot_x2_urdf/blob/main/X2_URDF-v1.4.0/X2-Ultra.xml) | 31 执行器 · 44.80 kg · [独立权重](weights/agibot_x2_ultra_mimicnow_5100.pt) |
| <img src="docs/robots/agibot_x2_edu.png" width="84" alt="AgiBot X2 EDU"> | **AgiBot X2 EDU** | [agibot_x2_urdf · X2 EDU v1.4](https://github.com/AgibotTech/agibot_x2_urdf/blob/main/X2_URDF-v1.4.0/X2-EDU.xml) | 29 执行器 · 41.20 kg · [独立权重](weights/agibot_x2_edu_mimicnow_5100.pt) |
| <img src="docs/robots/agibot_x1.png" width="84" alt="AgiBot X1"> | **AgiBot X1** | [agibot_x1_infer · X1 MJCF](https://github.com/AgibotTech/agibot_x1_infer/blob/main/src/module/sim_module/model/mjcf/robot/xyber_x1/xyber_x1_serial.xml) | 29 执行器 · 36.06 kg · [独立权重](weights/agibot_x1_mimicnow_5100.pt) |
| <img src="docs/robots/engineai_t800.png" width="84" alt="EngineAI T800"> | **EngineAI T800** | [engineai_robotics_native_sdk · T800](https://github.com/engineai-robotics/engineai_robotics_native_sdk/blob/3f7565e18a4c3a93e48702c77e7664ff0b43883f/assets/resource/robot/t800/xml/serial_t800.xml) | 25 身体执行器 · 84.92 kg · [独立权重](weights/engineai_t800_mimicnow_5100.pt) |
| <img src="docs/robots/engineai_t800_pro.png" width="84" alt="EngineAI T800 Pro"> | **EngineAI T800 Pro** | [engineai_robotics_native_sdk · T800 Pro](https://github.com/engineai-robotics/engineai_robotics_native_sdk/blob/3f7565e18a4c3a93e48702c77e7664ff0b43883f/assets/resource/robot/t800pro/xml/serial_t800pro.xml) | 29 身体执行器（双手固定默认姿势） · 85.23 kg · [独立权重](weights/engineai_t800_pro_mimicnow_5100.pt) |
| <img src="docs/robots/engineai_pm01.png" width="84" alt="EngineAI PM01"> | **EngineAI PM01** | [engineai_robotics_native_sdk · PM01 EDU](https://github.com/engineai-robotics/engineai_robotics_native_sdk/blob/3f7565e18a4c3a93e48702c77e7664ff0b43883f/assets/resource/robot/pm01_edu/xml/serial_pm01_edu.xml) | 24 执行器 · 40.92 kg · [独立权重](weights/engineai_pm01_mimicnow_5100.pt) |
| <img src="docs/robots/robotis_op3.png" width="84" alt="Robotis OP3"> | **Robotis OP3** | [MuJoCo Menagerie · OP3](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotis_op3) | 20 执行器 · 3.15 kg · [独立权重](weights/robotis_op3_mimicnow_5100.pt) |
| <img src="docs/robots/pal_talos.png" width="84" alt="PAL TALOS"> | **PAL TALOS** | [MuJoCo Menagerie · TALOS](https://github.com/google-deepmind/mujoco_menagerie/tree/main/pal_talos) | 30 身体执行器 · 94.00 kg · [独立权重](weights/pal_talos_mimicnow_5100.pt) |
| <img src="docs/robots/booster_t1.png" width="84" alt="Booster T1"> | **Booster T1** | [MuJoCo Menagerie · Booster T1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/booster_t1) | 23 执行器 · 31.61 kg · [独立权重](weights/booster_t1_mimicnow_5100.pt) |
| <img src="docs/robots/toddlerbot_2xc.png" width="84" alt="ToddlerBot 2XC"> | **ToddlerBot 2XC** | [MuJoCo Menagerie · ToddlerBot 2XC](https://github.com/google-deepmind/mujoco_menagerie/tree/main/toddlerbot_2xc) | 30 驱动关节 · 3.45 kg · [独立权重](weights/toddlerbot_2xc_mimicnow_5100.pt) |
| <img src="docs/robots/toddlerbot_2xm.png" width="84" alt="ToddlerBot 2XM"> | **ToddlerBot 2XM** | [MuJoCo Menagerie · ToddlerBot 2XM](https://github.com/google-deepmind/mujoco_menagerie/tree/main/toddlerbot_2xm) | 30 驱动关节 · 3.77 kg · [独立权重](weights/toddlerbot_2xm_mimicnow_5100.pt) |
| <img src="docs/robots/pndbotics_adam_lite.png" width="84" alt="PNDbotics Adam Lite"> | **PNDbotics Adam Lite** | [MuJoCo Menagerie · Adam Lite](https://github.com/google-deepmind/mujoco_menagerie/tree/main/pndbotics_adam_lite) | 25 执行器 · 58.19 kg · [独立权重](weights/pndbotics_adam_lite_mimicnow_5100.pt) |
| <img src="docs/robots/apptronik_apollo.png" width="84" alt="Apptronik Apollo"> | **Apptronik Apollo** | [MuJoCo Menagerie · Apollo](https://github.com/google-deepmind/mujoco_menagerie/tree/main/apptronik_apollo) | 32 执行器 · 80.90 kg · [独立权重](weights/apptronik_apollo_mimicnow_5100.pt) |
| <img src="docs/robots/berkeley_humanoid.png" width="84" alt="Berkeley Humanoid"> | **Berkeley Humanoid** | [MuJoCo Menagerie · Berkeley Humanoid](https://github.com/google-deepmind/mujoco_menagerie/tree/main/berkeley_humanoid) | 12 执行器 · 16.06 kg · [独立权重](weights/berkeley_humanoid_mimicnow_5100.pt) |
| <img src="docs/robots/fourier_n1.png" width="84" alt="Fourier N1"> | **Fourier N1** | [MuJoCo Menagerie · Fourier N1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/fourier_n1) | 23 执行器 · 39.73 kg · [独立权重](weights/fourier_n1_mimicnow_5100.pt) |

> Booster T1 与启元 T1 Pro 是两台完全不同的机器人。启元 T1 Pro 训练的是直立
> 14 执行器形态：12 个位置关节 + 2 个直驱轮电机。
>
> AgiBot A3/A3 Ultra 仅训练最新 P1.0 的 31-DOF 身体版本，灵巧手固定不重复训练；
> X2 Ultra 仅训练 v1.4 新版本，不重复训练旧版；全部 AgiBot 资产采用 Mulan PSL v2。
>
> Unitree G1+、H1-2、H2、H2 Plus 和 R1 使用 `unitreerobotics/unitree_ros`
> 固定提交的官方模型，采用 BSD-3-Clause。H2 Plus 的灵巧手关节固定为默认姿态，
> 训练 31 个身体轴；H1-2 使用无灵巧手版本。
>
> EngineAI T800、T800 Pro 和 PM01 使用官方
> `engineai-robotics/engineai_robotics_native_sdk` 固定提交 `3f7565e`，采用
> BSD-3-Clause。T800 为 25-DoF；T800 Pro 从 43-DoF 原生模型保留双手，把
> 14 个手部关节固定为默认姿势（不做手部控制），训练 29 个身体轴；PM01 为
> 24-DoF EDU 模型。三台各自独立训练。
>
> PAL TALOS、ToddlerBot 2XC 和 ToddlerBot 2XM 使用 30-DOF 简化训练 USD：移除
> 14 个夹爪/mimic 被动关节并烘焙默认姿态，同时关闭非必要肢体碰撞；官方 44 关节
> 资产保持原样，细节见 [ROBOT_CATALOG.md](docs/ROBOT_CATALOG.md)。

## 独立权重产物

每台机器人写入独立目录：

> 为保持历史权重路径与链接兼容，下面沿用最初的
> `mimicnow_13x5100` 目录名；其中当前实际收纳全部 26 台机器人的独立权重。

```text
runs/mimicnow_13x5100/<序号>_<机器人>/
├── final.pt                 # EMA policy，独立推理权重
├── final_live.pt            # live policy
├── final_evaluation.json    # 129,514 段真实物理评测
├── timing.json              # 训练与显存记录
└── train_log.csv            # 训练曲线
```

训练和 129,514 段评测完成后，发布产物为：

```text
weights/<robot>_mimicnow_5100.pt
results/mimicnow_13x5100/evaluations/<robot>.json
results/mimicnow_13x5100/summaries/<robot>.json
results/mimicnow_13x5100/timings/<robot>.json
results/mimicnow_13x5100/train_logs/<robot>.csv
```

汇总结果写入：

```text
results/mimicnow_13x5100/
├── progress.json
├── comparison.json
├── comparison.md
└── summaries/<robot>.json
```

Q1 和 T1 Pro 直接复用各自公开仓库中相同 5,100 iter / 55,356,480 环境步预算的完整
独立权重与评测结果。

## 训练

```bash
.venv/bin/python scripts/train_13robots.py
```

下面是训练脚本保持 run 编号稳定的固定索引顺序；实际执行时可用
`--robots` 调整先后：

```text
unitree_h1
robotis_op3
unitree_g1
pal_talos
booster_t1
toddlerbot_2xc
pndbotics_adam_lite
apptronik_apollo
berkeley_humanoid
fourier_n1
toddlerbot_2xm
qyro_q1
qyro_t1_pro
agibot_a3
agibot_a3_ultra
agibot_x2_ultra
agibot_x2_edu
agibot_x1
unitree_g1_plus
unitree_h1_2
unitree_h2
unitree_h2_plus
unitree_r1
engineai_t800
engineai_t800_pro
engineai_pm01
```

当前恢复队列在正在运行的 `agibot_a3_ultra` 完成后采用轻量优先顺序，减少等待
大型/高接触机型的时间：

```text
unitree_r1
unitree_g1_plus
agibot_x1
agibot_x2_edu
agibot_x2_ultra
unitree_h1_2
unitree_h2
unitree_h2_plus
```

每台训练完成后立即运行 129,514 段全库评测，然后进入下一台。Q1 和 T1 Pro 使用已有
公开结果。

EngineAI 三台在现有轻量队列之后按 `engineai_pm01`、`engineai_t800`、
`engineai_t800_pro` 顺序单独训练，分别生成独立权重和 129,514 段评测。

RTX 5060 Ti 16 GB 下，不同接触密度的机器人使用等总步数显存分块，仍严格保持
5,100 iter 和 55,356,480 环境步。G1、TALOS、ToddlerBot、Apollo、
AgiBot 五台、Unitree 五台和 EngineAI 三台新模型的
`nconmax / njmax / actor_micro_batch / num_envs` 配置见
[ROBOT_CATALOG.md](docs/ROBOT_CATALOG.md#rtx-5060-ti-16-gb-的等总步数显存适配)。

## 性能比较

运行：

```bash
.venv/bin/python scripts/compare_13robots.py
```

会生成：

- [PER_ROBOT_COMPARISON.md](docs/PER_ROBOT_COMPARISON.md)
- [comparison.json](results/mimicnow_13x5100/comparison.json)
- 失败率、归一化回报、位置 RMSE、训练/评测耗时对比图

比较指标包括：

- 129,514 段全库失败数与失败率
- 归一化回报
- 平均位置 RMSE
- 终止 margin 超过 0.8 / 0.9 的动作数
- 训练与评测耗时
- 执行器数量、质量、站立高度与性能的相关性

## 许可与来源

机器人图片来自 MuJoCo Menagerie、QyroTech、AgiBot、Unitree 和 EngineAI 公开资产；详细出处、
许可、独立配置与权重路径见 [ROBOT_CATALOG.md](docs/ROBOT_CATALOG.md) 和
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
