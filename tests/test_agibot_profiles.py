from __future__ import annotations

import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
AGIBOT_ROBOTS = {
    "agibot_a3": (13, 31, 31),
    "agibot_a3_ultra": (14, 31, 31),
    "agibot_x2_ultra": (15, 31, 31),
    "agibot_x2_edu": (16, 29, 29),
    "agibot_x1": (17, 29, 29),
}

UNITREE_ROBOTS = {
    "unitree_g1_plus": (18, 31, 31),
    "unitree_h1_2": (19, 27, 27),
    "unitree_h2": (20, 31, 31),
    "unitree_h2_plus": (21, 31, 31),
    "unitree_r1": (22, 26, 26),
}

ENGINEAI_ROBOTS = {
    "engineai_t800": (23, 25, 25),
    "engineai_t800_pro": (24, 29, 29),
    "engineai_pm01": (25, 24, 24),
}


def test_new_profiles_are_complete_and_ordered():
    payload = json.loads(
        (ROOT / "data/mimicnow_profiles.json").read_text(),
    )
    assert payload["num_robots"] == len(payload["robots"]) == 26
    profiles = {row["name"]: row for row in payload["robots"]}
    groups = (
        (
            AGIBOT_ROBOTS,
            "AgibotTech",
            "Mulan PSL v2",
        ),
        (
            UNITREE_ROBOTS,
            "unitreerobotics/unitree_ros",
            "BSD-3-Clause",
        ),
        (
            ENGINEAI_ROBOTS,
            "engineai-robotics/engineai_robotics_native_sdk",
            "BSD-3-Clause",
        ),
    )
    for robots, source_token, license_name in groups:
        for name, (robot_id, dofs, usd_joints) in robots.items():
            profile = profiles[name]
            assert profile["id"] == robot_id
            assert sum(profile["action_mask"]) == dofs
            assert len(profile["actuators"]) == usd_joints
            assert [row["joint_name"] for row in profile["actuators"]] == (
                profile["usd_joint_order"]
            )
            assert source_token in profile["source"]
            assert profile["license"] == license_name
            assert (ROOT / "docs/robots" / f"{name}.png").exists()
            assert (
                ROOT / "assets/usd" / name / f"{name}.usda"
            ).exists()


def test_unitree_source_metadata_and_license():
    assert (ROOT / "assets/licenses/unitree_ros.LICENSE").exists()
    for name in UNITREE_ROBOTS:
        metadata_path = ROOT / "data/unitree" / name / "source.json"
        metadata = json.loads(metadata_path.read_text())
        assert metadata["robot"] == name
        assert metadata["license"] == "BSD-3-Clause"
        assert metadata["source_repo"] == (
            "https://github.com/unitreerobotics/unitree_ros"
        )
        assert metadata["source_commit"] == (
            "aba18f45d1bc4398b9e78293c63f4e2e6c520b71"
        )
    assert (ROOT / "tools/prepare_unitree_models.py").exists()


def test_engineai_source_metadata_and_license():
    assert (ROOT / "assets/licenses/engineai_native_sdk.LICENSE").exists()
    payload = json.loads(
        (ROOT / "data/mimicnow_profiles.json").read_text(),
    )
    profiles = {row["name"]: row for row in payload["robots"]}
    for name in ENGINEAI_ROBOTS:
        metadata_path = ROOT / "data/engineai" / name / "source.json"
        metadata = json.loads(metadata_path.read_text())
        assert metadata["robot"] == name
        assert metadata["license"] == "BSD-3-Clause"
        assert metadata["source_repo"] == (
            "https://github.com/engineai-robotics/"
            "engineai_robotics_native_sdk.git"
        )
        assert metadata["source_commit"] == (
            "3f7565e18a4c3a93e48702c77e7664ff0b43883f"
        )
    pro = profiles["engineai_t800_pro"]
    assert len(pro["removed_hand_joints"]) == 14
    assert pro["removed_hand_meshes"] == []
    assert all(
        any(
            token in joint
            for token in (
                "THUMB_",
                "INDEX_",
                "MIDDLE_",
            )
        )
        for joint in pro["removed_hand_joints"]
    )
    metadata = json.loads(
        (
            ROOT / "data/engineai/engineai_t800_pro/source.json"
        ).read_text(),
    )
    assert all(
        any(mesh == f"LINK_{part}.obj" for mesh in metadata["referenced_meshes"])
        for part in (
            "THUMB_BASE_L",
            "INDEX_BASE_L",
            "MIDDLE_BASE_L",
            "WRIST_ROLL_L",
        )
    )
    assert profiles["engineai_t800"]["removed_hand_joints"] == []
    assert profiles["engineai_pm01"]["removed_hand_joints"] == []
    assert (ROOT / "tools/prepare_engineai_models.py").exists()


def test_unitree_profiles_use_expected_usd_order():
    payload = json.loads(
        (ROOT / "data/mimicnow_profiles.json").read_text(),
    )
    profiles = {row["name"]: row for row in payload["robots"]}
    for name in UNITREE_ROBOTS:
        profile = profiles[name]
        assert [row["joint_name"] for row in profile["actuators"]] == (
            profile["usd_joint_order"]
        )
    assert profiles["unitree_g1_plus"]["usd_joint_order"][-9:] == [
        "neck_pitch_joint",
        "neck_yaw_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ]
    assert profiles["unitree_r1"]["usd_joint_order"][12:16] == [
        "waist_roll_joint",
        "waist_yaw_joint",
        "head_pitch_joint",
        "head_yaw_joint",
    ]


def test_engineai_profiles_use_expected_body_axes():
    payload = json.loads(
        (ROOT / "data/mimicnow_profiles.json").read_text(),
    )
    profiles = {row["name"]: row for row in payload["robots"]}
    pro = profiles["engineai_t800_pro"]
    assert len(pro["actuators"]) == 29
    assert not any(
        token in row["joint_name"]
        for row in pro["actuators"]
        for token in ("THUMB_", "INDEX_", "MIDDLE_")
    )
    assert [row["joint_name"] for row in pro["actuators"]] == (
        pro["usd_joint_order"]
    )
    assert "J19_WRIST_ROLL_L" in pro["usd_joint_order"]
    assert "J33_WRIST_ROLL_R" in pro["usd_joint_order"]
    assert pro["usd_joint_order"][12:16] == [
        "J12_TORSO_YAW",
        "J41_HEAD_PITCH",
        "J42_HEAD_YAW",
        "J13_SHOULDER_PITCH_L",
    ]
    assert profiles["engineai_t800"]["usd_joint_order"][12:16] == [
        "J12_TORSO_YAW",
        "J23_HEAD_PITCH",
        "J24_HEAD_YAW",
        "J13_SHOULDER_PITCH_L",
    ]
    assert profiles["engineai_pm01"]["usd_joint_order"][12:15] == [
        "J12_WAIST_YAW",
        "J23_HEAD_YAW",
        "J13_SHOULDER_PITCH_L",
    ]


def test_agibot_excludes_duplicate_hardware_revisions():
    payload = json.loads(
        (ROOT / "data/mimicnow_profiles.json").read_text(),
    )
    names = {row["name"] for row in payload["robots"]}
    for duplicate in (
        "agibot_a3_t2d0",
        "agibot_a3_t2d5",
        "agibot_a3_t3d0",
        "agibot_a3_ultra_t3d0",
        "agibot_x2_ultra_v1_3",
    ):
        assert duplicate not in names


def test_zero_clearance_cost_shape():
    from mimicnow.self_collision import ZeroCost

    q = torch.zeros(32 * 4, 29)
    state = (
        torch.zeros_like(q),
        torch.eye(3).repeat(len(q), 1, 1),
        torch.zeros_like(q),
        torch.zeros_like(q),
        q,
        torch.zeros_like(q),
    )
    cost = ZeroCost().cost(state)
    assert cost.shape == (len(q),)
    assert torch.count_nonzero(cost) == 0


def test_website_order_keeps_vendors_contiguous():
    from tools.export_unimimic_website import (
        DISPLAY_ROBOT_ORDER,
        ROBOT_NAMES,
        VENDOR_NAMES,
    )

    assert set(DISPLAY_ROBOT_ORDER) == set(ROBOT_NAMES)
    seen = set()
    previous = None
    for robot in DISPLAY_ROBOT_ORDER:
        vendor = VENDOR_NAMES[robot]
        if vendor != previous:
            assert vendor not in seen
            seen.add(vendor)
            previous = vendor


def test_agibot_training_budget_matches_catalog():
    from scripts.train_13robots import (
        EXPECTED_ENV_STEPS,
        ITERATIONS,
        ROBOTS,
        TRAIN_CONFIG_OVERRIDES,
    )

    for robot in (*AGIBOT_ROBOTS, *UNITREE_ROBOTS, *ENGINEAI_ROBOTS):
        assert robot in ROBOTS
        config = TRAIN_CONFIG_OVERRIDES[robot]
        assert config["num_envs"] == 1080
        assert config["utd"] == 0.1
        steps = int(
            (config["warmup_steps"] + ITERATIONS / config["utd"])
            * config["num_envs"],
        )
        assert steps == EXPECTED_ENV_STEPS == 55_356_480


def test_new_robots_are_trainable_and_present_in_asset_maps():
    from mimicnow.config import ROBOT_CHOICES
    from mimicnow.robot import AUX_CLEARANCE_DISABLED_ROBOTS, USD_FILES
    from tools.check_universal_assets import USD_FILES as CHECK_USD_FILES

    for robot in (*AGIBOT_ROBOTS, *UNITREE_ROBOTS, *ENGINEAI_ROBOTS):
        assert robot in ROBOT_CHOICES
        assert robot in USD_FILES
        assert robot in CHECK_USD_FILES
        assert robot in AUX_CLEARANCE_DISABLED_ROBOTS


def test_critic_features_are_not_inductor_fused():
    """1016-d 31-DOF critic features crashed the generated Triton kernel."""
    source = (
        ROOT / "mimicnow" / "actor_critic.py"
    ).read_text()
    assert "self.critic_input_c = self._critic_input" in source
    assert (
        "self.critic_input_c = torch.compile(self._critic_input)"
        not in source
    )


def test_world_model_normalizer_guard_and_loss_limit():
    from mimicnow.networks import RunningNorm
    from mimicnow.world_learner import WorldModelLearner

    norm = RunningNorm(4)
    values = torch.tensor([
        [0.1, 0.2, -0.1, 0.0],
        [1.0e6, -1.0e6, 1.0e6, -1.0e6],
        [float("nan"), 0.0, 0.0, 0.0],
        [float("inf"), 0.0, 0.0, 0.0],
    ])
    safe, inlier = WorldModelLearner._safe_norm_rows(
        norm,
        values,
        max_sigma=20.0,
        min_width=25.0,
    )
    assert inlier.tolist() == [True, False, False, False]
    assert torch.isfinite(safe).all()
    assert torch.equal(safe[1], norm.mean)

    assert WorldModelLearner._abnormal_loss_limit(None, 0) == 1000.0
    assert WorldModelLearner._abnormal_loss_limit(0.5, 10) == 50.0
    assert WorldModelLearner._abnormal_loss_limit(5.0, 10) == 100.0

    import inspect

    clip_source = inspect.getsource(WorldModelLearner._clip_grads)
    assert "clip_grad_norm_" in clip_source
    assert "clip_grad_value_" in clip_source


def test_world_model_skips_nonfinite_and_outlier_updates():
    from contextlib import nullcontext
    from types import SimpleNamespace

    from mimicnow.world_learner import WorldModelLearner

    class DummyWM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(2.0))

        def zero_grad(self, set_to_none=False):
            if self.weight.grad is None:
                self.weight.grad = torch.zeros_like(self.weight)
            else:
                self.weight.grad.zero_()

    class FakeBuffer:
        def sample_windows(self, batch, window):
            return {"mask": torch.ones(batch, window, dtype=torch.bool)}

    def make_learner(loss, error, grad):
        wm = DummyWM()
        learner = object.__new__(WorldModelLearner)
        learner.wm = wm
        learner.opt = torch.optim.SGD(wm.parameters(), lr=1.0)
        learner.args = SimpleNamespace(wm_batch=8, wm_window=8)
        learner.clock = SimpleNamespace(
            phase=lambda name: nullcontext(),
            counters={
                "world_model_batches": 0,
                "sampled_model_windows": 0,
            },
        )
        learner.apply_step = learner._apply_step
        learner.valid_predictions = torch.zeros((), dtype=torch.int64)
        learner.accepted_updates = 0
        learner.loss_ema = None
        learner.skipped_nonfinite = 0
        learner.skipped_outlier = 0

        def graph(window):
            wm.weight.grad = torch.tensor(grad)
            return torch.tensor(loss), torch.tensor(error)

        learner.graph = graph
        return learner, wm

    outlier, wm = make_learner(2000.0, 2000.0, 1.0)
    outlier.update(FakeBuffer())
    assert wm.weight.item() == 2.0
    assert outlier.skipped_outlier == 1
    assert outlier.accepted_updates == 0

    nonfinite, wm = make_learner(float("nan"), 1.0, float("nan"))
    nonfinite.update(FakeBuffer())
    assert wm.weight.item() == 2.0
    assert nonfinite.skipped_nonfinite == 1

    normal, wm = make_learner(1.0, 1.0, 1.0)
    normal.update(FakeBuffer())
    assert torch.allclose(wm.weight, torch.tensor(1.0))
    assert normal.accepted_updates == 1
