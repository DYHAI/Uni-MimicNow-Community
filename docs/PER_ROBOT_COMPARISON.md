# 23 台机器人独立权重性能比较

> 本页由 `scripts/compare_13robots.py` 从真实训练与 129,514 段全库评测结果自动生成。当前快照：2026-12-30 10:48:28 CST，已完成 **13 / 23** 台。

所有机器人使用独立 policy、world model、critic 和 replay，按 `t1-mimicnow-community` 的 5,100 iter、55,356,480 环境步预算训练，并用同一 129,514 段动作库评测。默认使用 4,320 并行环境；TALOS 等高接触型号使用总步数完全相同的显存分块，精确配置见机器人目录。机器人图片来源、原始资产和官方文档见 [ROBOT_CATALOG.md](ROBOT_CATALOG.md)。

## 23 台状态总览

| 图片 | 机器人 | 源文档 | 状态 | 失败率 | 归一化回报 | 位置 RMSE |
|---|---|---|---|---:|---:|---:|
| ![image](robots/unitree_h1.png) | **Unitree H1** | [资产与文档](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_h1) | 已完成 | 0.605% | 0.833373 | 83.1 mm |
| ![image](robots/unitree_g1.png) | **Unitree G1** | [资产与文档](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) | 已完成 | 0.005% | 0.950845 | 28.9 mm |
| ![image](robots/unitree_g1_plus.png) | **Unitree G1+** | [资产与文档](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_pl.xml) | 排队中 | — | — | — |
| ![image](robots/unitree_h1_2.png) | **Unitree H1-2** | [资产与文档](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/h1_2_description/h1_2_handless.xml) | 排队中 | — | — | — |
| ![image](robots/unitree_h2.png) | **Unitree H2** | [资产与文档](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/h2_description/H2.urdf) | 排队中 | — | — | — |
| ![image](robots/unitree_h2_plus.png) | **Unitree H2 Plus** | [资产与文档](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/h2_plus/H2_Plus.urdf) | 排队中 | — | — | — |
| ![image](robots/unitree_r1.png) | **Unitree R1** | [资产与文档](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/r1_description/R1.urdf) | 排队中 | — | — | — |
| ![image](robots/qyro_q1.png) | **启元 Q1** | [资产与文档](https://github.com/QyroTech/qyro-q1-urdf) | 已完成 | 1.154% | 0.852387 | 34.0 mm |
| ![image](robots/qyro_t1_pro.png) | **启元 T1 Pro** | [资产与文档](https://github.com/QyroTech/qyro-t1-urdf) | 已完成 | 0.407% | 0.812142 | 59.3 mm |
| ![image](robots/agibot_a3.png) | **AgiBot A3** | [资产与文档](https://github.com/AgibotTech/A3-A3U-robot-model/tree/main/a3_p1d0) | 排队中 | — | — | — |
| ![image](robots/agibot_a3_ultra.png) | **AgiBot A3 Ultra** | [资产与文档](https://github.com/AgibotTech/A3-A3U-robot-model/tree/main/a3_ultra_p1d0) | 排队中 | — | — | — |
| ![image](robots/agibot_x2_ultra.png) | **AgiBot X2 Ultra** | [资产与文档](https://github.com/AgibotTech/agibot_x2_urdf/blob/main/X2_URDF-v1.4.0/X2-Ultra.xml) | 排队中 | — | — | — |
| ![image](robots/agibot_x2_edu.png) | **AgiBot X2 EDU** | [资产与文档](https://github.com/AgibotTech/agibot_x2_urdf/blob/main/X2_URDF-v1.4.0/X2-EDU.xml) | 排队中 | — | — | — |
| ![image](robots/agibot_x1.png) | **AgiBot X1** | [资产与文档](https://github.com/AgibotTech/agibot_x1_infer/blob/main/src/module/sim_module/model/mjcf/robot/xyber_x1/xyber_x1_serial.xml) | 排队中 | — | — | — |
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
| Unitree G1 | 29 | 33.34 | 0.790 | 6 | 0.005% | 0.950845 | 28.9 | 90.5 | 14.5 |
| Fourier N1 | 23 | 39.73 | 0.700 | 68 | 0.053% | 0.843038 | 55.2 | 73.4 | 14.5 |
| PNDbotics Adam Lite | 25 | 58.19 | 0.930 | 123 | 0.095% | 0.886460 | 57.2 | 73.4 | 21.2 |
| Booster T1 | 23 | 31.61 | 0.665 | 127 | 0.098% | 0.912191 | 41.2 | 72.5 | 21.5 |
| 启元 T1 Pro | 14 | 16.19 | 0.713 | 527 | 0.407% | 0.812142 | 59.3 | 78.8 | 37.7 |
| Unitree H1 | 19 | 51.44 | 1.060 | 784 | 0.605% | 0.833373 | 83.1 | 69.3 | 19.4 |
| Berkeley Humanoid | 12 | 16.06 | 0.515 | 1039 | 0.802% | 0.864089 | 57.0 | 61.0 | 18.7 |
| 启元 Q1 | 22 | 16.92 | 0.420 | 1494 | 1.154% | 0.852387 | 34.0 | 71.3 | 19.1 |
| Robotis OP3 | 20 | 3.15 | 0.300 | 4230 | 3.266% | 0.693891 | 53.6 | 62.8 | 12.6 |
| Apptronik Apollo | 32 | 80.90 | 1.016 | 6260 | 4.833% | 0.720407 | 102.1 | 131.4 | 42.4 |
| ToddlerBot 2XM | 30 | 3.77 | 0.310 | 51226 | 39.552% | 0.629186 | 50.9 | 134.2 | 27.9 |
| ToddlerBot 2XC | 30 | 3.45 | 0.310 | 76424 | 59.008% | 0.532542 | 56.6 | 130.0 | 23.3 |
| PAL TALOS | 30 | 94.00 | 1.025 | 128456 | 99.183% | -0.055297 | 227.6 | 113.6 | 3.2 |

## 当前阶段说明

当前只有 13 台完成全库评测，尚未完成的型号：Unitree G1+（排队中）、Unitree H1-2（排队中）、Unitree H2（排队中）、Unitree H2 Plus（排队中）、Unitree R1（排队中）、AgiBot A3（排队中）、AgiBot A3 Ultra（排队中）、AgiBot X2 Ultra（排队中）、AgiBot X2 EDU（排队中）、AgiBot X1（排队中）。因此本页先给出已完成的真实结果，不提前给出跨机体相关性结论。训练队列结束后，等待器会重新运行同一脚本，自动覆盖为 23 台完整比较。

## 图表

![失败率](mimicnow_13x5100_failure_rate.png)

![归一化回报](mimicnow_13x5100_return.png)

![机体属性与结果](mimicnow_13x5100_body_vs_result.png)

![训练与评测耗时](mimicnow_13x5100_time.png)
