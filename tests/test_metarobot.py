from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metarobot.canonical import NUM_ROBOTS, NUM_SLOTS, ROBOT_NAMES  # noqa: E402
from metarobot.controller import RobotActionAdapter  # noqa: E402
from metarobot.model import GOAL_DIM, OBS_DIM, RobotConditionedPolicy  # noqa: E402


def test_profiles_cover_all_robots_and_masks():
    profiles = json.loads((ROOT / "data/profiles.json").read_text())["robots"]
    assert [p["name"] for p in profiles] == list(ROBOT_NAMES)
    assert len(profiles) == NUM_ROBOTS == 13
    for profile in profiles:
        assert len(profile["default_q"]) == NUM_SLOTS
        assert sum(profile["action_mask"]) == len(profile["actuators"])
        for slot, valid in enumerate(profile["action_mask"]):
            if not valid:
                assert profile["default_q"][slot] == 0.0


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

