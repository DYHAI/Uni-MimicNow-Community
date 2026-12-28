# Third-party notices

This repository is the Uni-MimicNow extension of MimicNow and the community
Q1/T1 adaptations. Method and base training code are derived from MimicNow
(Wang et al., arXiv:2612.39768), under Apache License 2.0 in `LICENSE`.

## Humanoid models

The model profiles in `data/profiles.json` were extracted from the model files
listed below. Converted USD copies for exact local evaluation are included
under `assets/usd/`; the corresponding Menagerie license texts are copied to
`assets/licenses/`.

Robot thumbnails under `docs/robots/` are copied from the public Menagerie
`assets/` directory for the 11 Menagerie robots. The Q1 and T1 Pro thumbnails
are cropped from the public Q1-MimicNow-Community and
T1-MimicNow-Community web-render screenshots; they are used only to identify
the corresponding robots in the catalog and comparison pages.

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

## Motion data

BONES-SEED (`bones-studio/seed`) is a gated dataset and is not included in
this repository. The sampler reads the 129,514-clip Q1/BONES-SEED motion store
produced by Q1-MimicNow-Community.
