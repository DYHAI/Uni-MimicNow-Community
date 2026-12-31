# Uni-MimicNow 交互展示网站

公开地址：

- 主站：<https://dyhai.github.io/Uni-MimicNow-Community/>
- 历史共享策略研究归档：<https://dyhai.github.io/Uni-MimicNow-Community/research.html>

![Uni-MimicNow 26 机器人动作浏览器](unimimicnow_web.png)

## 当前内容

页面以 Q1-MimicNow-Community 的三维动作浏览器为基础，增加了异构机器人切换：

- 下拉框列出全部 26 台机器人，覆盖 Menagerie、启元 QyroTech、
  AgiBot、Unitree 和 EngineAI 五组资产；26 台均使用独立的 5,100 iter 训练与 129,514 段
  全库评测结果。
- 下拉框按厂商分组，同一厂商的多款机器人保持相邻：
  Unitree H1/G1/G1+/H1-2/H2/H2 Plus/R1、
  启元 Q1/T1 Pro、AgiBot A3/A3 Ultra/X2 Ultra/X2 EDU/X1、
  EngineAI T800/T800 Pro/PM01、
  ToddlerBot 2XC/2XM。
- 每台已完成机器人都有独立视觉模型、独立 50 Hz 重定向轨迹、独立权重链接
  和独立失败率 / 归一化回报 / 位置 RMSE。
- 共 200 段主动作库，支持搜索、分类列表、下拉选择、失败动作下拉、播放速度、
  循环、残影、镜头跟随、自动环绕和逐帧地面贴合修正。
- 选中任意动作后，左侧显示所有已评测机器人在该动作上的真实结果，并支持点选
  排行行保持动作不变直接切换机器人。
- URL 支持分享当前机器人和动作：
  `?robot=unitree_g1&clip=turn_jump_360_002__A054_M`。

三维舞台播放的是各机器人对应的 BONES-SEED 参考轨迹；失败、归一化回报、终止
Margin 和位置 RMSE 来自该机器人独立策略的完整 129,514 段物理评测。页面中明确
区分为“参考动作播放”和“策略评测”，不会把参考轨迹当作策略真实 rollout。

## 资源结构

网站资源位于 `docs/assets/viewer/`：

```text
data.js                         # 26 台机器人目录、评测摘要、跨机器人 clip 对比
models/<robot>/model.json       # body / joint / geom 描述
models/<robot>/model.bin        # 网格顶点与三角面
motions/<robot>/demo.json       # 200 段动作、失败样例、评测记录
motions/<robot>/motion.bin      # root pose + joints + 地面贴合 lift
```

模型和动作按机器人分开加载，因此首屏只下载当前机器人，不需要一次下载全部
约 220 MB 的三维资源。

## 本地预览

```bash
python3 -m http.server 8080 --directory docs
# open http://localhost:8080/
```

页面使用 ES module、`fetch()` 和 WebGL，不能直接通过 `file://` 打开。

## 重新导出资源

仓库已经包含全部导出产物；需要重建时运行：

```bash
.venv/bin/python tools/export_unimimic_website.py
```

指定部分机器人：

```bash
.venv/bin/python tools/export_unimimic_website.py \
  --robots unitree_g1 qyro_q1 qyro_t1_pro
```

导出器会从各机器人 MJCF、训练用动作库和 `results/mimicnow_13x5100/`
真实评测重新生成浏览器资源。机器人完成后，把名称加入 `--robots` 重新运行即可
接入网站。
