# Converted physics assets

`assets/usd/` contains the exact USD files consumed by the Isaac Lab 3 /
Newton / MuJoCo-Warp environments in `metarobot/rl_env.py`.

- The 11 Menagerie humanoids were converted from the corresponding
  `google-deepmind/mujoco_menagerie` MJCF models. Their source license texts
  are copied to `assets/licenses/<robot>.LICENSE`.
- `qyro_q1/q1_v3.usda` was converted from the QyroTech public Q1 URDF with
  the converter-added fixed root joint removed.
- `qyro_t1_pro/QD1_T1-V2.usda` is the floating-root T1 Pro USD from the
  public community T1 adaptation.
- `agibot_a3`, `agibot_a3_ultra`, `agibot_x2_ultra`, `agibot_x2_edu` and
  `agibot_x1` are converted from pinned official AgiBot model revisions;
  source repositories, commits and selected versions are recorded in
  `data/agibot/<robot>/source.json`.
- `unitree_g1_plus`, `unitree_h1_2`, `unitree_h2`, `unitree_h2_plus` and
  `unitree_r1` are converted from pinned `unitreerobotics/unitree_ros`
  revisions under BSD-3-Clause; source commits and selected files are recorded
  in `data/unitree/<robot>/source.json`.
- `engineai_t800`, `engineai_t800_pro` and `engineai_pm01` are converted from
  the official `engineai-robotics/engineai_robotics_native_sdk` repository at
  commit `3f7565e18a4c3a93e48702c77e7664ff0b43883f` under BSD-3-Clause.
  T800 Pro retains both hands with its 14 hand joints fixed at the default
  pose, exposing the 29 body axes. Source
  metadata is recorded in `data/engineai/<robot>/source.json`; the upstream
  license is copied to `assets/licenses/engineai_native_sdk.LICENSE`.
- PAL TALOS zero-size collision entries were removed and mirrored geometry
  transforms normalized to avoid invalid Newton extents.

No separate license file was present in the public QyroTech snapshots used by
the parent community repositories. QyroTech retains model copyright; contact
the rights holder before commercial redistribution. BONES-SEED motion data is
not included in this repository.
