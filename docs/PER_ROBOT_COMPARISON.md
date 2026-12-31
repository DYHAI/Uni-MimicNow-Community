# 26 台机器人独立权重性能比较

> 本页由 `scripts/compare_13robots.py` 从真实训练与 129,514 段全库评测结果自动生成。当前快照：2027-01-01 00:42:55 CST，已完成 **26 / 26** 台。

所有机器人使用独立 policy、world model、critic 和 replay，按 `t1-mimicnow-community` 的 5,100 iter、55,356,480 环境步预算训练，并用同一 129,514 段动作库评测。默认使用 4,320 并行环境；TALOS 等高接触型号使用总步数完全相同的显存分块，精确配置见机器人目录。机器人图片来源、原始资产和官方文档见 [ROBOT_CATALOG.md](ROBOT_CATALOG.md)。

## 26 台状态总览

| 图片 | 机器人 | 源文档 | 状态 | 失败率 | 归一化回报 | 位置 RMSE |
|---|---|---|---|---:|---:|---:|
| ![image](robots/unitree_h1.png) | **Unitree H1** | [资产与文档](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_h1) | 已完成 | 0.605% | 0.833373 | 83.1 mm |
| ![image](robots/unitree_g1.png) | **Unitree G1** | [资产与文档](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) | 已完成 | 0.005% | 0.950845 | 28.9 mm |
| ![image](robots/unitree_g1_plus.png) | **Unitree G1+** | [资产与文档](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_pl.xml) | 已完成 | 0.001% | 0.945803 | 36.2 mm |
| ![image](robots/unitree_h1_2.png) | **Unitree H1-2** | [资产与文档](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/h1_2_description/h1_2_handless.xml) | 已完成 | 0.340% | 0.756730 | 96.4 mm |
| ![image](robots/unitree_h2.png) | **Unitree H2** | [资产与文档](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/h2_description/H2.urdf) | 已完成 | 0.150% | 0.784794 | 77.5 mm |
| ![image](robots/unitree_h2_plus.png) | **Unitree H2 Plus** | [资产与文档](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/h2_plus/H2_Plus.urdf) | 已完成 | 0.145% | 0.761515 | 81.8 mm |
| ![image](robots/unitree_r1.png) | **Unitree R1** | [资产与文档](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/r1_description/R1.urdf) | 已完成 | 0.012% | 0.893649 | 41.0 mm |
| ![image](robots/qyro_q1.png) | **启元 Q1** | [资产与文档](https://github.com/QyroTech/qyro-q1-urdf) | 已完成 | 1.154% | 0.852387 | 34.0 mm |
| ![image](robots/qyro_t1_pro.png) | **启元 T1 Pro** | [资产与文档](https://github.com/QyroTech/qyro-t1-urdf) | 已完成 | 0.407% | 0.812142 | 59.3 mm |
| ![image](robots/agibot_a3.png) | **AgiBot A3** | [资产与文档](https://github.com/AgibotTech/A3-A3U-robot-model/tree/main/a3_p1d0) | 已完成 | 0.351% | 0.907090 | 52.3 mm |
| ![image](robots/agibot_a3_ultra.png) | **AgiBot A3 Ultra** | [资产与文档](https://github.com/AgibotTech/A3-A3U-robot-model/tree/main/a3_ultra_p1d0) | 已完成 | 0.293% | 0.906295 | 55.1 mm |
| ![image](robots/agibot_x2_ultra.png) | **AgiBot X2 Ultra** | [资产与文档](https://github.com/AgibotTech/agibot_x2_urdf/blob/main/X2_URDF-v1.4.0/X2-Ultra.xml) | 已完成 | 0.002% | 0.876353 | 43.0 mm |
| ![image](robots/agibot_x2_edu.png) | **AgiBot X2 EDU** | [资产与文档](https://github.com/AgibotTech/agibot_x2_urdf/blob/main/X2_URDF-v1.4.0/X2-EDU.xml) | 已完成 | 0.006% | 0.934444 | 39.0 mm |
| ![image](robots/agibot_x1.png) | **AgiBot X1** | [资产与文档](https://github.com/AgibotTech/agibot_x1_infer/blob/main/src/module/sim_module/model/mjcf/robot/xyber_x1/xyber_x1_serial.xml) | 已完成 | 0.413% | 0.883668 | 58.8 mm |
| ![image](robots/engineai_t800.png) | **EngineAI T800** | [资产与文档](https://github.com/engineai-robotics/engineai_robotics_native_sdk/blob/3f7565e18a4c3a93e48702c77e7664ff0b43883f/assets/resource/robot/t800/xml/serial_t800.xml) | 已完成 | 0.205% | 0.866911 | 65.6 mm |
| ![image](robots/engineai_t800_pro.png) | **EngineAI T800 Pro** | [资产与文档](https://github.com/engineai-robotics/engineai_robotics_native_sdk/blob/3f7565e18a4c3a93e48702c77e7664ff0b43883f/assets/resource/robot/t800pro/xml/serial_t800pro.xml) | 已完成 | 0.189% | 0.859455 | 66.8 mm |
| ![image](robots/engineai_pm01.png) | **EngineAI PM01** | [资产与文档](https://github.com/engineai-robotics/engineai_robotics_native_sdk/blob/3f7565e18a4c3a93e48702c77e7664ff0b43883f/assets/resource/robot/pm01_edu/xml/serial_pm01_edu.xml) | 已完成 | 0.027% | 0.892858 | 56.1 mm |
| ![image](robots/robotis_op3.png) | **Robotis OP3** | [资产与文档](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotis_op3) | 已完成 | 3.266% | 0.693891 | 53.6 mm |
| ![image](robots/pal_talos.png) | **PAL TALOS** | [资产与文档](https://github.com/google-deepmind/mujoco_menagerie/tree/main/pal_talos) | 已完成 | 99.183% | -0.055297 | 227.6 mm |
| ![image](robots/booster_t1.png) | **Booster T1** | [资产与文档](https://github.com/google-deepmind/mujoco_menagerie/tree/main/booster_t1) | 已完成 | 0.098% | 0.912191 | 41.2 mm |
| ![image](robots/toddlerbot_2xc.png) | **ToddlerBot 2XC** | [资产与文档](https://github.com/google-deepmind/mujoco_menagerie/tree/main/toddlerbot_2xc) | 已完成 | 59.008% | 0.532542 | 56.6 mm |
| ![image](robots/toddlerbot_2xm.png) | **ToddlerBot 2XM** | [资产与文档](https://github.com/google-deepmind/mujoco_menagerie/tree/main/toddlerbot_2xm) | 已完成 | 39.552% | 0.629186 | 50.9 mm |
| ![image](robots/pndbotics_adam_lite.png) | **PNDbotics Adam Lite** | [资产与文档](https://github.com/google-deepmind/mujoco_menagerie/tree/main/pndbotics_adam_lite) | 已完成 | 0.095% | 0.886460 | 57.2 mm |
| ![image](robots/apptronik_apollo.png) | **Apptronik Apollo** | [资产与文档](https://github.com/google-deepmind/mujoco_menagerie/tree/main/apptronik_apollo) | 已完成 | 4.833% | 0.720407 | 102.1 mm |
| ![image](robots/berkeley_humanoid.png) | **Berkeley Humanoid** | [资产与文档](https://github.com/google-deepmind/mujoco_menagerie/tree/main/berkeley_humanoid) | 已完成 | 0.802% | 0.864089 | 57.0 mm |
| ![image](robots/fourier_n1.png) | **Fourier N1** | [资产与文档](https://github.com/google-deepmind/mujoco_menagerie/tree/main/fourier_n1) | 已完成 | 0.053% | 0.843038 | 55.2 mm |

## 已完成型号的性能明细

| 机器人 | 执行器 | 质量 kg | 站高 m | 失败数 / 129,514 | 失败率 | 归一化回报 | 位置 RMSE mm | 训练耗时 min | 评测耗时 min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unitree G1+ | 31 | 35.31 | 0.785 | 1 | 0.001% | 0.945803 | 36.2 | 123.8 | 32.9 |
| AgiBot X2 Ultra | 31 | 44.80 | 0.675 | 3 | 0.002% | 0.876353 | 43.0 | 129.3 | 35.5 |
| Unitree G1 | 29 | 33.34 | 0.790 | 6 | 0.005% | 0.950845 | 28.9 | 90.5 | 14.5 |
| AgiBot X2 EDU | 29 | 41.20 | 0.675 | 8 | 0.006% | 0.934444 | 39.0 | 125.5 | 34.3 |
| Unitree R1 | 26 | 29.14 | 0.726 | 16 | 0.012% | 0.893649 | 41.0 | 117.1 | 28.3 |
| EngineAI PM01 | 24 | 40.92 | 0.820 | 35 | 0.027% | 0.892858 | 56.1 | 137.7 | 49.9 |
| Fourier N1 | 23 | 39.73 | 0.700 | 68 | 0.053% | 0.843038 | 55.2 | 73.4 | 14.5 |
| PNDbotics Adam Lite | 25 | 58.19 | 0.930 | 123 | 0.095% | 0.886460 | 57.2 | 73.4 | 21.2 |
| Booster T1 | 23 | 31.61 | 0.665 | 127 | 0.098% | 0.912191 | 41.2 | 72.5 | 21.5 |
| Unitree H2 Plus | 31 | 77.24 | 1.010 | 188 | 0.145% | 0.761515 | 81.8 | 127.0 | 48.0 |
| Unitree H2 | 31 | 75.59 | 1.010 | 194 | 0.150% | 0.784794 | 77.5 | 123.5 | 33.8 |
| EngineAI T800 Pro | 29 | 85.23 | 1.030 | 245 | 0.189% | 0.859455 | 66.8 | 144.1 | 50.7 |
| EngineAI T800 | 25 | 84.92 | 1.030 | 265 | 0.205% | 0.866911 | 65.6 | 135.8 | 47.0 |
| AgiBot A3 Ultra | 31 | 60.01 | 1.077 | 380 | 0.293% | 0.906295 | 55.1 | 132.9 | 38.9 |
| Unitree H1-2 | 27 | 66.98 | 1.004 | 440 | 0.340% | 0.756730 | 96.4 | 119.0 | 31.3 |
| AgiBot A3 | 31 | 56.80 | 1.070 | 455 | 0.351% | 0.907090 | 52.3 | 127.0 | 35.5 |
| 启元 T1 Pro | 14 | 16.19 | 0.713 | 527 | 0.407% | 0.812142 | 59.3 | 78.8 | 37.7 |
| AgiBot X1 | 29 | 36.06 | 0.627 | 535 | 0.413% | 0.883668 | 58.8 | 121.3 | 31.2 |
| Unitree H1 | 19 | 51.44 | 1.060 | 784 | 0.605% | 0.833373 | 83.1 | 69.3 | 19.4 |
| Berkeley Humanoid | 12 | 16.06 | 0.515 | 1039 | 0.802% | 0.864089 | 57.0 | 61.0 | 18.7 |
| 启元 Q1 | 22 | 16.92 | 0.420 | 1494 | 1.154% | 0.852387 | 34.0 | 71.3 | 19.1 |
| Robotis OP3 | 20 | 3.15 | 0.300 | 4230 | 3.266% | 0.693891 | 53.6 | 62.8 | 12.6 |
| Apptronik Apollo | 32 | 80.90 | 1.016 | 6260 | 4.833% | 0.720407 | 102.1 | 131.4 | 42.4 |
| ToddlerBot 2XM | 30 | 3.77 | 0.310 | 51226 | 39.552% | 0.629186 | 50.9 | 134.2 | 27.9 |
| ToddlerBot 2XC | 30 | 3.45 | 0.310 | 76424 | 59.008% | 0.532542 | 56.6 | 130.0 | 23.3 |
| PAL TALOS | 30 | 94.00 | 1.025 | 128456 | 99.183% | -0.055297 | 227.6 | 113.6 | 3.2 |

## 型号差异结论

- 最低失败率：**Unitree G1+**，0.001%（1 / 129,514）。
- 最高失败率：**PAL TALOS**，99.183%（128456 / 129,514）。
- 最高归一化回报：**Unitree G1**，0.950845。
- 最低归一化回报：**PAL TALOS**，-0.055297。
- 最低位置 RMSE：**Unitree G1**，28.9 mm。

### 机体属性与结果的相关性

| 机体属性 | 与失败率 Pearson | 与失败率 Spearman | 与归一化回报 Pearson | 与归一化回报 Spearman |
|---|---:|---:|---:|---:|
| 执行器数量 | +0.230 | -0.086 | -0.152 | -0.006 |
| 质量 | +0.044 | -0.109 | -0.200 | -0.050 |
| 站立高度 | -0.155 | -0.112 | +0.028 | +0.123 |

相关性只描述这 26 台样本的统计关系，不代表因果；执行器增益、质量分布、脚底几何和动作投影误差也会影响结果。

### 分组平均表现

#### 按执行器数量

| 分组 | 台数 | 平均失败率 | 平均归一化回报 | 平均位置 RMSE mm |
|---|---:|---:|---:|---:|
| <=20 | 4 | 1.270% | 0.800874 | 63.2 |
| 21-29 | 12 | 0.216% | 0.877720 | 53.3 |
| >=30 | 10 | 20.352% | 0.700869 | 78.3 |

#### 按质量

| 分组 | 台数 | 平均失败率 | 平均归一化回报 | 平均位置 RMSE mm |
|---|---:|---:|---:|---:|
| <15 kg | 3 | 33.942% | 0.618540 | 53.7 |
| 15-40 kg | 9 | 0.327% | 0.884201 | 45.7 |
| >=40 kg | 14 | 7.602% | 0.780813 | 78.8 |

#### 按站立高度

| 分组 | 台数 | 平均失败率 | 平均归一化回报 | 平均位置 RMSE mm |
|---|---:|---:|---:|---:|
| <0.6 m | 5 | 20.757% | 0.714419 | 50.4 |
| 0.6-1.0 m | 11 | 0.102% | 0.893768 | 46.9 |
| >=1.0 m | 10 | 10.630% | 0.734127 | 90.8 |

## 图表

![失败率](mimicnow_13x5100_failure_rate.png)

![归一化回报](mimicnow_13x5100_return.png)

![机体属性与结果](mimicnow_13x5100_body_vs_result.png)

![训练与评测耗时](mimicnow_13x5100_time.png)
