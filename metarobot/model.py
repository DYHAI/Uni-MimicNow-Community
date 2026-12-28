"""Robot-conditioned policy: model embedding + validity masks + masked action head."""
from __future__ import annotations

import torch
from torch import nn

from mimicnow.networks import RunningNorm, mlp

from .canonical import NUM_ROBOTS, NUM_SLOTS

HISTORY = 10
GOAL_FRAMES = 10
GOAL_FRAME_DIM = 3 + 6 + 3 + 3 + NUM_SLOTS + NUM_SLOTS
OBS_DIM = NUM_SLOTS + NUM_SLOTS + 3 + 3 + NUM_SLOTS + 6 + NUM_SLOTS + NUM_SLOTS
GOAL_DIM = GOAL_FRAME_DIM * GOAL_FRAMES


class RobotConditionedPolicy(nn.Module):
    """One policy for all robots.

    The robot identifier selects a learned embedding inserted into both the
    motion encoder and action decoder.  Independent joint and actuator masks
    mark which of the 32 canonical humanoid slots are physically present on
    the current robot.  Invalid output channels are multiplied by zero and
    excluded from the training objective.
    """

    architecture = "metarobot_conditioned_policy_v1"

    def __init__(
        self,
        num_robots: int = NUM_ROBOTS,
        embedding_dim: int = 64,
        hidden=(2048, 1024, 512, 256),
        encoder_hidden=(1024, 512, 256),
        latent_dim: int = 32,
    ):
        super().__init__()
        self.num_robots = num_robots
        self.embedding_dim = embedding_dim
        self.hidden = tuple(hidden)
        self.encoder_hidden = tuple(encoder_hidden)
        self.latent_dim = latent_dim
        self.robot_embedding = nn.Embedding(num_robots, embedding_dim)
        self.enc = mlp(
            GOAL_DIM + embedding_dim + 2 * NUM_SLOTS,
            list(self.encoder_hidden),
            latent_dim,
        )
        self.dec = mlp(
            latent_dim + OBS_DIM * HISTORY + embedding_dim,
            list(self.hidden),
            NUM_SLOTS,
        )
        self.robot_classifier = nn.Linear(latent_dim, num_robots)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
            nn.init.normal_(self.robot_embedding.weight, 0.0, 0.02)
        self.obs_norm = RunningNorm(OBS_DIM)
        self.goal_norm = RunningNorm(GOAL_DIM)

    def encode(self, goal, robot_ids, joint_mask, actuator_mask, update_norm: bool):
        if update_norm:
            self.goal_norm.update(goal.detach())
        emb = self.robot_embedding(robot_ids)
        x = torch.cat((self.goal_norm(goal), emb, joint_mask, actuator_mask), -1)
        return torch.tanh(self.enc(x)), emb

    def forward(
        self,
        obs_hist,
        goal,
        robot_ids,
        joint_mask,
        actuator_mask,
        *,
        update_norm: bool = False,
        return_aux: bool = False,
    ):
        if update_norm:
            self.obs_norm.update(obs_hist.detach().reshape(-1, OBS_DIM))
        z, emb = self.encode(goal, robot_ids, joint_mask, actuator_mask, update_norm)
        o = self.obs_norm(obs_hist).flatten(-2)
        raw = self.dec(torch.cat((z, o, emb), -1))
        action = raw * actuator_mask
        if return_aux:
            return action, {"robot_logits": self.robot_classifier(z), "latent": z, "embedding": emb}
        return action

    def set_exact(self, exact: bool = True):
        self.exact = exact
        return self

