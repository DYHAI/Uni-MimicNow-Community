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
- PAL TALOS zero-size collision entries were removed and mirrored geometry
  transforms normalized to avoid invalid Newton extents.

No separate license file was present in the public QyroTech snapshots used by
the parent community repositories. QyroTech retains model copyright; contact
the rights holder before commercial redistribution. BONES-SEED motion data is
not included in this repository.
