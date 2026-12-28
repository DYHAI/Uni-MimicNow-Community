# Tools

- `build_robot_profiles.py`: loads the 11 Menagerie MJCF files plus QyroTech
  Q1/T1 MJCF, extracts actuators, limits, keyframes, root height, mass and
  world-axis signs, and writes the shared `data/profiles.json`.
- `make_report_plots.py`: creates the action-mask, training-curve and
  per-robot evaluation figures in `docs/`.
- `download_bones_seed.py`, `prepare_bones_seed.py`, `prepare_curricula.py`:
  upstream BONES-SEED preparation utilities retained from MimicNow.
- `setup_env.sh`: creates the Isaac Lab/Newton Python environment.

The source robot assets are large and remain in their upstream repositories.
The local profile snapshot was built from:

- `google-deepmind/mujoco_menagerie` commit `71f066a`;
- QyroTech Q1 `q1_v3_mc_without_scene.xml`;
- QyroTech T1 `T1-V2.xml`.
