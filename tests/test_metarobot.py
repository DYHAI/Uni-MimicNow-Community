from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metarobot.canonical import NUM_ROBOTS, NUM_SLOTS, ROBOT_NAMES  # noqa: E402
from metarobot.collision import RobotCollisionBarrier  # noqa: E402
from metarobot.controller import RobotActionAdapter  # noqa: E402
from metarobot.model import GOAL_DIM, OBS_DIM, RobotConditionedPolicy  # noqa: E402
from metarobot.rl_models import (  # noqa: E402
    ordered_lambda_targets,
)
from metarobot.rl_replay import MetaReplay  # noqa: E402
from metarobot.rl_env import HardFragmentCurriculum  # noqa: E402


def test_profiles_cover_all_robots_and_masks():
    profiles = json.loads((ROOT / "data/profiles.json").read_text())["robots"]
    assert [p["name"] for p in profiles] == list(ROBOT_NAMES)
    assert len(profiles) == NUM_ROBOTS == 13
    for profile in profiles:
        assert len(profile["default_q"]) == NUM_SLOTS
        assert sum(profile["action_mask"]) == len(profile["actuators"])
        assert len(profile["reference_mask"]) == NUM_SLOTS
        for slot, valid in enumerate(profile["action_mask"]):
            if not valid:
                assert profile["default_q"][slot] == 0.0
    t1 = next(p for p in profiles if p["name"] == "qyro_t1_pro")
    wheel_modes = {
        item["joint_name"]: item["control_mode"]
        for item in t1["actuators"]
        if item["control_mode"] == "effort"
    }
    assert wheel_modes == {
        "RL_FOOT_Joint": "effort",
        "RR_FOOT_Joint": "effort",
    }


def test_masked_head_never_emits_invalid_slots():
    model = RobotConditionedPolicy()
    model.eval()
    obs = torch.randn(4, 10, OBS_DIM)
    goal = torch.randn(4, GOAL_DIM)
    robot_ids = torch.tensor([0, 4, 11, 12])
    profiles = json.loads((ROOT / "data/profiles.json").read_text())["robots"]
    jmask = torch.tensor([profiles[i]["joint_mask"] for i in robot_ids], dtype=torch.float32)
    amask = torch.tensor([profiles[i]["action_mask"] for i in robot_ids], dtype=torch.float32)
    with torch.no_grad():
        action = model(obs, goal, robot_ids, jmask, amask)
    assert torch.count_nonzero(action * (1 - amask)) == 0


def test_adapter_returns_exact_actuator_count():
    profiles = json.loads((ROOT / "data/profiles.json").read_text())["robots"]
    shared = np.linspace(-1, 1, NUM_SLOTS, dtype=np.float32)
    for profile in profiles:
        adapter = RobotActionAdapter(profile)
        targets = adapter.target_positions(shared)
        assert len(targets) == len(profile["actuators"])
        assert adapter.robot_action_vector(shared).shape == (len(profile["actuators"]),)


def test_saved_policy_checkpoint_loads_and_respects_mask():
    path = ROOT / "weights/universal13_policy.pt"
    if not path.exists():
        return
    ck = torch.load(path, map_location="cpu", weights_only=False)
    arch = ck["architecture"]
    model = RobotConditionedPolicy(
        num_robots=arch["num_robots"], embedding_dim=arch["embedding_dim"],
        hidden=tuple(arch["hidden"]), encoder_hidden=tuple(arch["encoder_hidden"]),
        latent_dim=arch["latent_dim"],
    )
    model.load_state_dict(ck["model"])
    model.eval()
    ids = torch.arange(NUM_ROBOTS)
    masks = torch.stack([torch.tensor(p["action_mask"], dtype=torch.float32)
                         for p in ck["profiles"]["robots"]])
    with torch.no_grad():
        out = model(
            torch.zeros(NUM_ROBOTS, 10, OBS_DIM), torch.zeros(NUM_ROBOTS, GOAL_DIM),
            ids, masks, masks,
        )
    assert out.shape == (NUM_ROBOTS, NUM_SLOTS)
    assert torch.count_nonzero(out * (1 - masks)) == 0


def _fake_transition(n=2):
    p = torch.zeros(n, 3)
    R = torch.eye(3).expand(n, 3, 3).clone()
    v = torch.zeros(n, 3)
    w = torch.zeros(n, 3)
    q = torch.zeros(n, NUM_SLOTS)
    qd = torch.zeros(n, NUM_SLOTS)
    S = (p, R, v, w, q, qd)
    return {
        "s": S,
        "s1": S,
        "obs": torch.zeros(n, OBS_DIM),
        "a": torch.zeros(n, NUM_SLOTS),
        "a_prev": torch.zeros(n, NUM_SLOTS),
        "reward": torch.ones(n),
        "done": torch.zeros(n, dtype=torch.bool),
        "term": torch.zeros(n, dtype=torch.bool),
        "f": torch.arange(n),
        "f1": torch.arange(n) + 1,
        "robot_id": torch.full((n,), 2, dtype=torch.long),
        "joint_mask": torch.ones(n, NUM_SLOTS),
        "action_mask": torch.ones(n, NUM_SLOTS),
        "ep_step": torch.arange(n),
    }


def test_replay_histories_and_segment_masks():
    replay = MetaReplay(8, 2)
    replay.begin_segment()
    for step in range(4):
        tr = _fake_transition()
        tr["obs"].fill_(float(step + 1))
        tr["f"].fill_(step)
        tr["f1"].fill_(step + 1)
        tr["ep_step"].fill_(step)
        replay.add(tr)
    replay.begin_segment()
    for step in range(4):
        tr = _fake_transition()
        tr["obs"].fill_(float(step + 101))
        tr["f"].fill_(step + 100)
        tr["f1"].fill_(step + 101)
        tr["ep_step"].fill_(step)
        replay.add(tr)
    starts = replay.sample_starts(16, 3, torch.device("cpu"))
    assert starts["obs_hist"].shape == (16, 3, OBS_DIM)
    window = replay.sample_windows(32, 4, torch.device("cpu"))
    assert window["mask"].shape == (32, 4)
    same = (window["segment"] == window["segment"][:, :1]).all(-1)
    assert torch.all(window["mask"] <= same[:, None].float())


def test_ordered_lambda_targets_recurrence():
    rewards = torch.ones(2, 1)
    dones = torch.zeros(2, 1)
    values = torch.zeros(3, 1)
    targets = ordered_lambda_targets(
        rewards,
        dones,
        values,
        gamma=0.5,
        lam=1.0,
    )
    assert torch.allclose(targets[:, 0], torch.tensor([1.5, 1.0]))


def test_hard_fragment_partial_batch_shape():
    class FakeMotion:
        num_bins = 8
        bin_clip = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])

        @staticmethod
        def uniform_frames(n):
            return torch.zeros(n, dtype=torch.long)

        @staticmethod
        def frame_bin(frames):
            return frames.long() % 8

        @staticmethod
        def frames_from_bins(bins):
            return bins.long() + 10

    curriculum = HardFragmentCurriculum(
        FakeMotion(),
        torch.device("cpu"),
        hard_share=1.0,
        reverse_share=0.0,
    )
    curriculum.steps = 64
    curriculum.candidates[:3] = torch.tensor([1, 2, 3])
    curriculum.candidate_count = 3
    frames, bins = curriculum.sample_frames(6)
    assert frames.shape == bins.shape == (6,)
    assert torch.all(frames >= 10)


def test_balanced_replay_mixes_robots_uniformly():
    replay = MetaReplay(64 * NUM_ROBOTS, 2, balanced=True)
    replay.begin_segment()
    for robot_id in range(NUM_ROBOTS):
        for step in range(8):
            tr = _fake_transition()
            tr["robot_id"].fill_(robot_id)
            tr["f"].fill_(step)
            tr["f1"].fill_(step + 1)
            tr["ep_step"].fill_(step)
            replay.add(tr)
    windows = replay.sample_windows(
        13 * 16,
        4,
        torch.device("cpu"),
    )
    counts = torch.bincount(
        windows["robot_id"][:, 0],
        minlength=NUM_ROBOTS,
    )
    assert torch.all(counts == 16)
    starts = replay.sample_starts(
        13 * 16,
        3,
        torch.device("cpu"),
    )
    start_counts = torch.bincount(
        starts["robot_id"],
        minlength=NUM_ROBOTS,
    )
    assert torch.all(start_counts == 16)


def test_collision_barrier_cost_is_zero_at_reference_pose():
    profiles = json.loads(
        (ROOT / "data/profiles.json").read_text(),
    )["robots"]
    barrier = RobotCollisionBarrier(profiles)
    barrier.set_pairs(
        [[("a", "b")] * 2 for _ in profiles],
        [[True, False] for _ in profiles],
    )
    q = torch.tensor(
        [p["default_q"] for p in profiles],
        dtype=torch.float32,
    )
    rid = torch.arange(NUM_ROBOTS)
    S = (
        torch.zeros(NUM_ROBOTS, 3),
        torch.eye(3).expand(NUM_ROBOTS, 3, 3),
        torch.zeros(NUM_ROBOTS, 3),
        torch.zeros(NUM_ROBOTS, 3),
        q,
        torch.zeros_like(q),
    )
    cost = barrier.cost(
        S,
        rid,
        S,
        margin=0.12,
        floor=-0.10,
    )
    assert cost.shape == (NUM_ROBOTS,)
    assert torch.allclose(cost, torch.zeros_like(cost), atol=1e-6)

