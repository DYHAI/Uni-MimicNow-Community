# 26 台机器人资产、图片来源与独立训练配置

本页是 `Uni-MimicNow-Community` 的机器人目录。当前主线不是把 26 台机器人塞进同一个
共享网络，而是**每台机器人单独训练一套 policy / world model / critic / replay，并交付
独立推理权重**。各台的网络宽度和 MimicNow 训练预算一致，但输入/输出关节维度、执行器
动力学、自碰撞代理、动作重定向与最终权重均按型号独立生成。

机器人信息和图片来自以下公开仓库：

- 11 台 MuJoCo Menagerie 机器人：
  [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)
- 启元 Q1：
  [QyroTech/qyro-q1-urdf](https://github.com/QyroTech/qyro-q1-urdf)、
  [QyroTech/qyro-q1-sdk](https://github.com/QyroTech/qyro-q1-sdk)、
  [QyroTech/qyro_rl_mjlab](https://github.com/QyroTech/qyro_rl_mjlab)
- 启元 T1：
  [QyroTech/qyro-t1-urdf](https://github.com/QyroTech/qyro-t1-urdf)、
  [QyroTech/qyro-t1-sdk](https://github.com/QyroTech/qyro-t1-sdk)
- Unitree G1+、H1-2、H2、H2 Plus、R1：
  [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros)
- EngineAI T800、T800 Pro、PM01：
  [engineai-robotics/engineai_robotics_native_sdk](https://github.com/engineai-robotics/engineai_robotics_native_sdk)

Menagerie 图片复制自其仓库 `assets/` 下的公开 PNG；Q1 与 T1 Pro 图片裁自
`Q1-MimicNow-Community` / `t1-mimicnow-community` 的公开网页渲染截图。

## 总览

| 图片 | 机器人 | 源资产与文档 | 独立训练配置 | 独立权重 / 状态 |
|---|---|---|---|---|
| <img src="robots/unitree_h1.png" width="96" alt="Unitree H1"> | **Unitree H1** | [MuJoCo Menagerie · H1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_h1) | 19 执行器，51.44 kg，站立高度 1.060 m，全位置控制 | [已完成 5,100 iter 评测](PER_ROBOT_COMPARISON.md)；`weights/unitree_h1_mimicnow_5100.pt` |
| <img src="robots/unitree_g1.png" width="96" alt="Unitree G1"> | **Unitree G1** | [MuJoCo Menagerie · G1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) | 29 执行器，33.34 kg，高度 0.790 m；使用官方 G1 反射电机参数与碰撞网络 | [已完成 5,100 iter 评测](PER_ROBOT_COMPARISON.md)；`weights/unitree_g1_mimicnow_5100.pt` |
| <img src="robots/unitree_g1_plus.png" width="96" alt="Unitree G1+"> | **Unitree G1+** | [unitree_ros · g1_pl.xml](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_pl.xml) | 31 执行器，35.31 kg，高度 0.785 m；G1+ 31-DOF 官方模型 | [独立权重](../weights/unitree_g1_plus_mimicnow_5100.pt)；[评测](PER_ROBOT_COMPARISON.md) |
| <img src="robots/unitree_h1_2.png" width="96" alt="Unitree H1-2"> | **Unitree H1-2** | [unitree_ros · h1_2_handless.xml](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/h1_2_description/h1_2_handless.xml) | 27 执行器，66.98 kg，高度 1.004 m；无灵巧手版本 | [独立权重](../weights/unitree_h1_2_mimicnow_5100.pt)；[评测](PER_ROBOT_COMPARISON.md) |
| <img src="robots/unitree_h2.png" width="96" alt="Unitree H2"> | **Unitree H2** | [unitree_ros · H2.urdf](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/h2_description/H2.urdf) | 31 身体执行器，75.59 kg，高度 1.010 m；官方简化身体资产 | [独立权重](../weights/unitree_h2_mimicnow_5100.pt)；[评测](PER_ROBOT_COMPARISON.md) |
| <img src="robots/unitree_h2_plus.png" width="96" alt="Unitree H2 Plus"> | **Unitree H2 Plus** | [unitree_ros · H2_Plus.urdf](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/h2_plus/H2_Plus.urdf) | 31 身体执行器，77.24 kg，高度 1.010 m；灵巧手固定默认姿态 | [独立权重](../weights/unitree_h2_plus_mimicnow_5100.pt)；[评测](PER_ROBOT_COMPARISON.md) |
| <img src="robots/unitree_r1.png" width="96" alt="Unitree R1"> | **Unitree R1** | [unitree_ros · R1.urdf](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/r1_description/R1.urdf) | 26 执行器，29.14 kg，高度 0.726 m；轻量人形模型 | [独立权重](../weights/unitree_r1_mimicnow_5100.pt)；[评测](PER_ROBOT_COMPARISON.md) |
| <img src="robots/qyro_q1.png" width="96" alt="启元 Q1"> | **启元 Q1** | [QyroTech Q1 URDF](https://github.com/QyroTech/qyro-q1-urdf)、[Q1 SDK](https://github.com/QyroTech/qyro-q1-sdk)、[Q1-MimicNow-Community](https://github.com/DYHAI/Q1-MimicNow-Community) | 22 执行器，16.92 kg，高度 0.420 m；官方 Q1 资产与 PD 参数 | [已完成 5,100 iter 评测](PER_ROBOT_COMPARISON.md)；已公开权重见 Q1 仓库 |
| <img src="robots/qyro_t1_pro.png" width="96" alt="启元 T1 Pro"> | **启元 T1 Pro** | [QyroTech T1 URDF](https://github.com/QyroTech/qyro-t1-urdf)、[T1 SDK](https://github.com/QyroTech/qyro-t1-sdk)、[T1-MimicNow-Community](https://github.com/DYHAI/t1-mimicnow-community) | 14 执行器，16.19 kg，高度 0.713 m；12 个位置关节 + 2 个直驱轮电机 | [已完成 5,100 iter 评测](PER_ROBOT_COMPARISON.md)；已公开权重见 T1 仓库 |
| <img src="robots/agibot_a3.png" width="96" alt="AgiBot A3"> | **AgiBot A3** | [A3-A3U-robot-model](https://github.com/AgibotTech/A3-A3U-robot-model/tree/main/a3_p1d0) | 31 身体执行器，56.80 kg，高度 1.070 m；只选最新 P1.0，避免训练 T2/T3 重复版本 | [独立权重](../weights/agibot_a3_mimicnow_5100.pt)；[评测](PER_ROBOT_COMPARISON.md) |
| <img src="robots/agibot_a3_ultra.png" width="96" alt="AgiBot A3 Ultra"> | **AgiBot A3 Ultra** | [A3-A3U-robot-model](https://github.com/AgibotTech/A3-A3U-robot-model/tree/main/a3_ultra_p1d0) | 31 身体执行器，60.01 kg，P1.0；固定 32 个灵巧手关节，保留手部几何 | [独立权重](../weights/agibot_a3_ultra_mimicnow_5100.pt)；[评测](PER_ROBOT_COMPARISON.md) |
| <img src="robots/agibot_x2_ultra.png" width="96" alt="AgiBot X2 Ultra"> | **AgiBot X2 Ultra** | [agibot_x2_urdf](https://github.com/AgibotTech/agibot_x2_urdf/blob/main/X2_URDF-v1.4.0/X2-Ultra.xml) | 31 执行器，44.80 kg，高度 0.675 m；只选 v1.4 新版本，跳过 v1.3 | [独立权重](../weights/agibot_x2_ultra_mimicnow_5100.pt)；[评测](PER_ROBOT_COMPARISON.md) |
| <img src="robots/agibot_x2_edu.png" width="96" alt="AgiBot X2 EDU"> | **AgiBot X2 EDU** | [agibot_x2_urdf](https://github.com/AgibotTech/agibot_x2_urdf/blob/main/X2_URDF-v1.4.0/X2-EDU.xml) | 29 执行器，41.20 kg，高度 0.675 m；教育开发版独立训练 | [独立权重](../weights/agibot_x2_edu_mimicnow_5100.pt)；[评测](PER_ROBOT_COMPARISON.md) |
| <img src="robots/agibot_x1.png" width="96" alt="AgiBot X1"> | **AgiBot X1** | [agibot_x1_infer](https://github.com/AgibotTech/agibot_x1_infer/blob/main/src/module/sim_module/model/mjcf/robot/xyber_x1/xyber_x1_serial.xml) | 29 执行器，36.06 kg，高度 0.628 m；官方开放 MJCF | [独立权重](../weights/agibot_x1_mimicnow_5100.pt)；[评测](PER_ROBOT_COMPARISON.md) |
| <img src="robots/engineai_t800.png" width="96" alt="EngineAI T800"> | **EngineAI T800** | [engineai_robotics_native_sdk · T800](https://github.com/engineai-robotics/engineai_robotics_native_sdk/blob/3f7565e18a4c3a93e48702c77e7664ff0b43883f/assets/resource/robot/t800/xml/serial_t800.xml) | 25 执行器，84.92 kg，高度 1.030 m；官方 native SDK MJCF，BSD-3-Clause | [独立权重](../weights/engineai_t800_mimicnow_5100.pt)；[评测](PER_ROBOT_COMPARISON.md) |
| <img src="robots/engineai_t800_pro.png" width="96" alt="EngineAI T800 Pro"> | **EngineAI T800 Pro** | [engineai_robotics_native_sdk · T800 Pro](https://github.com/engineai-robotics/engineai_robotics_native_sdk/blob/3f7565e18a4c3a93e48702c77e7664ff0b43883f/assets/resource/robot/t800pro/xml/serial_t800pro.xml) | 29 身体执行器，85.23 kg，高度 1.030 m；43-DoF 原生模型保留双手，14 个手部关节固定默认姿势 | [独立权重](../weights/engineai_t800_pro_mimicnow_5100.pt)；[评测](PER_ROBOT_COMPARISON.md) |
| <img src="robots/engineai_pm01.png" width="96" alt="EngineAI PM01"> | **EngineAI PM01** | [engineai_robotics_native_sdk · PM01 EDU](https://github.com/engineai-robotics/engineai_robotics_native_sdk/blob/3f7565e18a4c3a93e48702c77e7664ff0b43883f/assets/resource/robot/pm01_edu/xml/serial_pm01_edu.xml) | 24 执行器，40.92 kg，高度 0.820 m；官方 PM01 EDU 24-DoF 身体模型 | [独立权重](../weights/engineai_pm01_mimicnow_5100.pt)；[评测](PER_ROBOT_COMPARISON.md) |
| <img src="robots/robotis_op3.png" width="96" alt="Robotis OP3"> | **Robotis OP3** | [MuJoCo Menagerie · OP3](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotis_op3) | 20 执行器，3.15 kg，高度 0.300 m，全位置控制 | [已完成 5,100 iter 评测](PER_ROBOT_COMPARISON.md)；`weights/robotis_op3_mimicnow_5100.pt` |
| <img src="robots/pal_talos.png" width="96" alt="PAL TALOS"> | **PAL TALOS** | [MuJoCo Menagerie · TALOS](https://github.com/google-deepmind/mujoco_menagerie/tree/main/pal_talos) | 30 身体执行器，94.00 kg，高度 1.025 m；44 关节官方资产简化为 30-DOF，14 个夹爪被动关节移除并烘焙默认姿态，手臂/夹爪碰撞关闭 | [已完成 5,100 iter 评测](PER_ROBOT_COMPARISON.md)；`weights/pal_talos_mimicnow_5100.pt` |
| <img src="robots/booster_t1.png" width="96" alt="Booster T1"> | **Booster T1** | [MuJoCo Menagerie · Booster T1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/booster_t1) | 23 执行器，31.61 kg，高度 0.665 m，全位置控制 | [已完成 5,100 iter 评测](PER_ROBOT_COMPARISON.md)；`weights/booster_t1_mimicnow_5100.pt` |
| <img src="robots/toddlerbot_2xc.png" width="96" alt="ToddlerBot 2XC"> | **ToddlerBot 2XC** | [MuJoCo Menagerie · ToddlerBot 2XC](https://github.com/google-deepmind/mujoco_menagerie/tree/main/toddlerbot_2xc) | 30 驱动关节，3.45 kg，高度 0.310 m；44 关节官方资产简化为 30-DOF，14 个从动/mimic 关节移除并烘焙默认姿态，头颈/手臂碰撞关闭 | [已完成 5,100 iter 评测](PER_ROBOT_COMPARISON.md)；`weights/toddlerbot_2xc_mimicnow_5100.pt` |
| <img src="robots/toddlerbot_2xm.png" width="96" alt="ToddlerBot 2XM"> | **ToddlerBot 2XM** | [MuJoCo Menagerie · ToddlerBot 2XM](https://github.com/google-deepmind/mujoco_menagerie/tree/main/toddlerbot_2xm) | 30 驱动关节，3.77 kg，高度 0.310 m；44 关节官方资产简化为 30-DOF，14 个从动/mimic 关节移除并烘焙默认姿态，头颈/手臂碰撞关闭 | [已完成 5,100 iter 评测](PER_ROBOT_COMPARISON.md)；`weights/toddlerbot_2xm_mimicnow_5100.pt` |
| <img src="robots/pndbotics_adam_lite.png" width="96" alt="PNDbotics Adam Lite"> | **PNDbotics Adam Lite** | [MuJoCo Menagerie · Adam Lite](https://github.com/google-deepmind/mujoco_menagerie/tree/main/pndbotics_adam_lite) | 25 执行器，58.19 kg，高度 0.930 m，全位置控制 | [已完成 5,100 iter 评测](PER_ROBOT_COMPARISON.md)；`weights/pndbotics_adam_lite_mimicnow_5100.pt` |
| <img src="robots/apptronik_apollo.png" width="96" alt="Apptronik Apollo"> | **Apptronik Apollo** | [MuJoCo Menagerie · Apollo](https://github.com/google-deepmind/mujoco_menagerie/tree/main/apptronik_apollo) | 32 执行器，80.90 kg，高度 1.016 m；修复上游 MJCF 中默认禁用的碰撞几何并采用官方位置控制参数 | [已完成 5,100 iter 评测](PER_ROBOT_COMPARISON.md)；`weights/apptronik_apollo_mimicnow_5100.pt` |
| <img src="robots/berkeley_humanoid.png" width="96" alt="Berkeley Humanoid"> | **Berkeley Humanoid** | [MuJoCo Menagerie · Berkeley Humanoid](https://github.com/google-deepmind/mujoco_menagerie/tree/main/berkeley_humanoid) | 12 执行器，16.06 kg，高度 0.515 m；下肢专用动作策略 | [已完成 5,100 iter 评测](PER_ROBOT_COMPARISON.md)；`weights/berkeley_humanoid_mimicnow_5100.pt` |
| <img src="robots/fourier_n1.png" width="96" alt="Fourier N1"> | **Fourier N1** | [MuJoCo Menagerie · Fourier N1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/fourier_n1) | 23 执行器，39.73 kg，高度 0.700 m，全位置控制 | [已完成 5,100 iter 评测](PER_ROBOT_COMPARISON.md)；`weights/fourier_n1_mimicnow_5100.pt` |

> Booster T1 与启元 T1 Pro 是两台完全不同的机器人。启元 T1 Pro 本表训练的是直立
> 14 执行器形态，轮通道使用力矩控制，不是四足形态。

> PAL TALOS、ToddlerBot 2XC 和 ToddlerBot 2XM 的官方 Menagerie 模型包含 44 个关节，
> 其中 14 个是夹爪闭链从动关节或 mimic/被动关节。训练变体由
> [`tools/simplify_passive_models.py`](../tools/simplify_passive_models.py) 生成到
> `assets/usd_simplified/`：保留 BONES-SEED 可驱动的 30 个关节，将非零被动默认角烘焙到
> 父连杆，删除 equality / fixed tendon / 被动 actuator，并关闭不参与全身跟踪的肢体碰撞。
> 官方原始资产不被修改。

> AgiBot 5 台使用 `tools/prepare_agibot_models.py` 从官方仓库固定 commit
> 转换。A3/A3 Ultra 只保留最新 P1.0 的 31 个身体关节并固定 32 个手部关节；
> X2 Ultra 只选 v1.4 新版本；X1 直接使用官方 MJCF。图片均由这些官方模型本地渲染。

> Unitree 5 台使用 `tools/prepare_unitree_models.py` 从
> `unitreerobotics/unitree_ros` 固定 commit 转换。G1+ 与 H1-2 使用官方 MJCF；
> H2、H2 Plus、R1 使用官方 URDF 注入浮动根和 31/26 个位置电机。转换时移除
> 官方 MJCF 中自带的场景地板，避免与 MimicNow 地面重复；H2 Plus 固定手部关节，
> 保留 31 个身体轴。五台都按仿真器实际 USD articulation 顺序重排关节。
>
> EngineAI 3 台使用 `tools/prepare_engineai_models.py` 从官方
> `engineai-robotics/engineai_robotics_native_sdk` 固定 commit
> `3f7565e18a4c3a93e48702c77e7664ff0b43883f` 转换，采用 BSD-3-Clause。
> T800 使用 25-DoF 身体；T800 Pro 从 43-DoF 原生模型保留双手，将 14 个手部关节
> 固定为默认姿势（不做手部控制），训练 29 个身体轴；PM01 使用 24-DoF EDU 模型。
> 三台分别独立训练。

## 每台独立训练的实际含义

26 台机器人不共享权重、优化器状态、replay、world model 或 critic。每台分别执行：

1. 使用本型号官方资产构建物理 articulation；
2. 从 62 列 Q1 BONES-SEED store 按 semantic slot、轴向符号和站立姿态重定向；
3. 使用本型号的关节顺序、限位、PD / 力矩参数与 action scale；
4. 独立采集真实 Newton / MuJoCo-Warp 接触轨迹；
5. 独立拟合 world model 与 twin critic；
6. 独立优化 policy 与 EMA policy；
7. 在本型号物理模型上完整评测 129,514 段动作。

与共享原型不同，独立训练中的 action 维度等于该机器人 USD articulation 的关节数，而不是
共享 32 槽 canonical action：

- 观测：`3N + 12`，其中 `N` 是该型号 USD 关节数；
- 单帧 goal：`15 + 2N`，共 10 帧；
- policy 输出：`N`；
- policy hidden：`[2048, 1024, 512, 256]`；
- world model hidden：`[2048, 2048, 2048]`；
- imagination horizon：32；
- 训练预算：5,100 iter、4,320 环境、55,356,480 环境步。

TALOS 与两个 ToddlerBot 的官方资产包含 44 个关节，但 BONES-SEED 只能驱动其中 30 个。
正式训练使用简化后的 30-DOF USD：14 个被动/mimic 关节已删除而不是保留为零 action
通道，因此这三台的观测维度是 `3 × 30 + 12 = 102`，策略输出维度也是 30。

## 训练和评测协议

| 项目 | 配置 |
|---|---|
| 参考库 | 129,514 段 BONES-SEED |
| 控制频率 | 50 Hz |
| 并行环境 | 默认 4,320（4,064 训练 + 256 validation） |
| 训练预算 | 5,100 iterations / 55,356,480 environment steps |
| world-model-only warmup | 1,200 iterations |
| learning rate | world model / critic base `2e-4`，policy `2e-4` |
| action prior | `reference_pd`, `rho=0.25` |
| actor total batch | 1,024 |
| critic | 2 epochs × 4 minibatches |
| 全库评测 | 129,514 段，从第一帧播放至结尾或终止 |
| 终止条件 | 根高度误差 > 0.25 m 或倾斜误差 > 0.8 |

### RTX 5060 Ti 16 GB 的等总步数显存适配

不同型号的接触密度差异很大。G1、TALOS、ToddlerBot 2XC/2XM、Apollo 和
AgiBot 5 台在 CTA 并行
4,320 个高约束世界时会超过 16 GB 显存。适配只改变“每次收集多少个环境 × 连续收集多少
个向量步”的分块形状，**不改变 iterations、网络宽度、总环境步数或每次 actor/world-model
更新次数**：

| 型号 | 并行环境 | validation | utd | warmup vector steps | actor micro-batch | nconmax / njmax | 总环境步 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 默认型号、H1、OP3 | 4,320 | 256 | 0.4 | 64 | 256 | 100 / 500 | 55,356,480 |
| Unitree G1 | 4,320 | 256 | 0.4 | 64 | 64 | 80 / 500 | 55,356,480 |
| PAL TALOS | 720 | 64 | 1/15 | 384 | 64 | 256 / 1024 | 55,356,480 |
| ToddlerBot 2XC / 2XM、Apollo | 1,080 | 256 | 0.1 | 256 | 64 | 256 / 1024 | 55,356,480 |
| AgiBot A3 / A3 Ultra / X2 Ultra / X2 EDU / X1 | 1,080 | 256 | 0.1 | 256 | 64 | 256 / 1024 | 55,356,480 |
| Unitree G1+ / H1-2 / H2 / H2 Plus / R1 | 1,080 | 256 | 0.1 | 256 | 64 | 256 / 1024 | 55,356,480 |
| EngineAI T800 / T800 Pro / PM01 | 1,080 | 256 | 0.1 | 256 | 64 | 256 / 1024 | 55,356,480 |

精确计数：

- 默认：`(64 + 5,100 / 0.4) × 4,320 = 55,356,480`；
- TALOS：`(384 + 5,100 / (1/15)) × 720 = 55,356,480`；
- ToddlerBot / Apollo：`(256 + 5,100 / 0.1) × 1,080 = 55,356,480`。
- AgiBot：`(256 + 5,100 / 0.1) × 1,080 = 55,356,480`。
- Unitree 新五台：`(256 + 5,100 / 0.1) × 1,080 = 55,356,480`。
- EngineAI 三台：`(256 + 5,100 / 0.1) × 1,080 = 55,356,480`。

`actor_micro_batch` 通过梯度累积形成同一个 `pi_batch=1,024` 更新，不改变目标函数。
三台 44 关节官方资产简化为 30-DOF 并关闭非必要肢体碰撞后，位置目标会钳制到官方关节
限位，避免参考动作超出机构行程时持续对限位施加过大 PD 目标。训练保留
`nconmax=256 / njmax=1024` 作为接触容量余量；TALOS 使用 1,000 次求解迭代和 200 次
线搜索，ToddlerBot 使用默认 100 / 50。简化资产、被动关节烘焙和自碰撞关闭清单记录在
各资产目录的 `simplification.json` 中。

AgiBot 五台、Unitree 五台和 EngineAI 三台第一阶段尚无 26 台统一的拟合间隙网络，因此物理引擎中保留真实
self-collision，但训练辅助 clearance 代价和 reset 腿部间隙修正暂时关闭；这不改变
接触仿真、奖励、训练步数或评测协议。

TALOS 的训练重定向尺度和速度范围是三台简化模型中最大的，因此 actor 阶段使用专门的稳定性
配置：前 1,800 轮仅训练 world model，取消初期 3 倍学习率 boost，actor / world-model 学习率
分别使用 `1e-4 / 2e-4`，critic 乘数为 `1.5`，并把 actor 梯度尖峰窗口缩短到 20 轮。actor
的想象 rollout 同时执行与采集、评测一致的 `[-20, 20]` action 限幅，避免策略利用 world
model 的动作外推区间。

完整配置见
[`configs/mimicnow_full_budget.yaml`](../configs/mimicnow_full_budget.yaml)。
该配置的 48 个共享字段保持与
[`t1-mimicnow-community/configs/mimicnow.yaml`](https://github.com/DYHAI/t1-mimicnow-community/blob/main/configs/mimicnow.yaml)
一致；`robot`、`motion_dir`、显存分块以及上文的 TALOS 稳定性参数由
[`scripts/train_13robots.py`](../scripts/train_13robots.py) 按型号覆盖。

## 性能结果

逐台失败率、归一化回报、位置 RMSE、训练/评测耗时及机体属性相关性由
[`scripts/compare_13robots.py`](../scripts/compare_13robots.py) 直接从真实结果生成：

- [当前 26 台性能比较](PER_ROBOT_COMPARISON.md)
- [机器可读比较数据](../results/mimicnow_13x5100/comparison.json)
- [实时训练进度](../results/mimicnow_13x5100/progress.json)

训练队列全部结束后，后台等待器会重新生成 26 台完整比较，不会把缺失结果或占位值当成
最终性能。

## 许可与归属

各 Menagerie 模型遵循其模型目录内的许可：Unitree H1、G1、Berkeley Humanoid 为
BSD-3-Clause；Robotis OP3、PAL TALOS、Booster T1、Apptronik Apollo、Fourier N1
为 Apache-2.0；ToddlerBot 2XC/2XM、PNDbotics Adam Lite 为 MIT。

Unitree G1+、H1-2、H2、H2 Plus、R1 来自
[`unitreerobotics/unitree_ros`](https://github.com/unitreerobotics/unitree_ros)，
采用 BSD-3-Clause；许可全文见
[`assets/licenses/unitree_ros.LICENSE`](../assets/licenses/unitree_ros.LICENSE)。

EngineAI T800、T800 Pro、PM01 来自
[`engineai-robotics/engineai_robotics_native_sdk`](https://github.com/engineai-robotics/engineai_robotics_native_sdk)
固定提交，采用 BSD-3-Clause；许可全文见
[`assets/licenses/engineai_native_sdk.LICENSE`](../assets/licenses/engineai_native_sdk.LICENSE)。

启元 Q1 与 T1 Pro 的资产和 SDK 归属 QyroTech；具体派生关系与第三方声明见
[`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)、
[`Q1-MimicNow-Community`](https://github.com/DYHAI/Q1-MimicNow-Community) 和
[`T1-MimicNow-Community`](https://github.com/DYHAI/t1-mimicnow-community)。
