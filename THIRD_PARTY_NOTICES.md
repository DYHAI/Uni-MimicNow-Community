# Third-party notices

This repository is the Uni-MimicNow extension of MimicNow and the community
Q1/T1 adaptations. Method and base training code are derived from MimicNow
(Wang et al., arXiv:2612.39768), under Apache License 2.0 in `LICENSE`.

## Humanoid models

The model profiles in `data/mimicnow_profiles.json` were extracted from the model files
listed below. Converted USD copies for exact local evaluation are included
under `assets/usd/`; the corresponding Menagerie license texts are copied to
`assets/licenses/`.

Robot thumbnails under `docs/robots/` are copied from the public Menagerie
`assets/` directory for the 11 Menagerie robots. The Q1 and T1 Pro thumbnails
are cropped from the public Q1-MimicNow-Community and
T1-MimicNow-Community web-render screenshots; they are used only to identify
the corresponding robots in the catalog and comparison pages. AgiBot, Unitree
G1+/H1-2/H2/H2 Plus/R1 and EngineAI thumbnails are rendered locally from their
official upstream model files.

| Robot | Source | License |
|---|---|---|
| Unitree H1 | `google-deepmind/mujoco_menagerie/unitree_h1` | BSD-3-Clause |
| Robotis OP3 | `google-deepmind/mujoco_menagerie/robotis_op3` | Apache-2.0 |
| Unitree G1 | `google-deepmind/mujoco_menagerie/unitree_g1` | BSD-3-Clause |
| PAL TALOS | `google-deepmind/mujoco_menagerie/pal_talos` | Apache-2.0 |
| Booster T1 | `google-deepmind/mujoco_menagerie/booster_t1` | Apache-2.0 |
| ToddlerBot 2XC | `google-deepmind/mujoco_menagerie/toddlerbot_2xc` | MIT |
| PNDbotics Adam Lite | `google-deepmind/mujoco_menagerie/pndbotics_adam_lite` | MIT |
| Apptronik Apollo | `google-deepmind/mujoco_menagerie/apptronik_apollo` | Apache-2.0 |
| Berkeley Humanoid | `google-deepmind/mujoco_menagerie/berkeley_humanoid` | BSD-3-Clause |
| Fourier N1 | `google-deepmind/mujoco_menagerie/fourier_n1` | Apache-2.0 |
| ToddlerBot 2XM | `google-deepmind/mujoco_menagerie/toddlerbot_2xm` | MIT |
| Unitree G1+ | `unitreerobotics/unitree_ros` `robots/g1_description/g1_pl.xml` | BSD-3-Clause |
| Unitree H1-2 | `unitreerobotics/unitree_ros` `robots/h1_2_description/h1_2_handless.xml` | BSD-3-Clause |
| Unitree H2 | `unitreerobotics/unitree_ros` `robots/h2_description/H2.urdf` | BSD-3-Clause |
| Unitree H2 Plus | `unitreerobotics/unitree_ros` `robots/h2_plus/H2_Plus.urdf` | BSD-3-Clause |
| Unitree R1 | `unitreerobotics/unitree_ros` `robots/r1_description/R1.urdf` | BSD-3-Clause |

Booster T1 is a robot from Booster Robotics; it is distinct from QyroTech's
T1 Pro wheel-legged robot used below.

## QyroTech Q1 and T1 Pro

The `qyro_q1` and `qyro_t1_pro` profiles use official assets from
`QyroTech/qyro-rl-mjlab` / `qyro-t1-urdf` snapshots. No separate license file
was present in the public snapshots used by the parent community repositories.
The converted floating-root USD files used by this repository's Newton
environment are included under `assets/usd/qyro_q1/` and
`assets/usd/qyro_t1_pro/`. Copyright and model rights remain with QyroTech;
contact the rights holder before commercial redistribution.

## AgiBot A3, A3 Ultra, X2 Ultra, X2 EDU and X1

Selected model revisions are converted from the official AgiBot repositories:

| Robot | Source revision | License |
|---|---|---|
| AgiBot A3 | `AgibotTech/A3-A3U-robot-model` `a3_p1d0` | Mulan PSL v2 |
| AgiBot A3 Ultra | `AgibotTech/A3-A3U-robot-model` `a3_ultra_p1d0` | Mulan PSL v2 |
| AgiBot X2 Ultra | `AgibotTech/agibot_x2_urdf` `X2_URDF-v1.4.0/X2-Ultra.xml` | Mulan PSL v2 |
| AgiBot X2 EDU | `AgibotTech/agibot_x2_urdf` `X2_URDF-v1.4.0/X2-EDU.xml` | Mulan PSL v2 |
| AgiBot X1 | `AgibotTech/agibot_x1_infer` `xyber_x1_serial.xml` | Mulan PSL v2 |

A3 Ultra finger joints are fixed at their official default pose so the
training interface covers the 31 body axes without duplicating a separate hand
policy. Converted USD copies live under `assets/usd/agibot_*`; upstream license
texts are copied to `assets/licenses/agibot_*.LICENSE`.

## Unitree G1+, H1-2, H2, H2 Plus and R1

These five models are converted from the official
`unitreerobotics/unitree_ros` repository at commit
`aba18f45d1bc4398b9e78293c63f4e2e6c520b71` under BSD-3-Clause. H1-2 uses the
handless MJCF; H2 Plus fixes the hand joints at their default pose so the
policy covers the 31 body axes. Source metadata is recorded under
`data/unitree/<robot>/source.json`; the upstream license is copied to
`assets/licenses/unitree_ros.LICENSE`.

## EngineAI T800, T800 Pro and PM01

These three models are converted from the official
`engineai-robotics/engineai_robotics_native_sdk` repository at commit
`3f7565e18a4c3a93e48702c77e7664ff0b43883f` under BSD-3-Clause:

| Robot | Source model | License |
|---|---|---|
| EngineAI T800 | `assets/resource/robot/t800/xml/serial_t800.xml` | BSD-3-Clause |
| EngineAI T800 Pro | `assets/resource/robot/t800pro/xml/serial_t800pro.xml` | BSD-3-Clause |
| EngineAI PM01 | `assets/resource/robot/pm01_edu/xml/serial_pm01_edu.xml` | BSD-3-Clause |

T800 uses the 25-DoF body. T800 Pro starts from the 43-DoF native model and
fixes its 14 hand joints at the default pose, leaving a 29-DoF body policy
while preserving the hand geometry. PM01 uses the 24-DoF EDU body. Source
metadata is recorded under `data/engineai/<robot>/source.json`; the upstream
license is copied to
`assets/licenses/engineai_native_sdk.LICENSE`.

## Motion data

BONES-SEED (`bones-studio/seed`) is a gated dataset and is not included in
this repository. The sampler reads the 129,514-clip Q1/BONES-SEED motion store
produced by Q1-MimicNow-Community.
