"""Host-memory replay for mixed-robot real physics transitions."""
from __future__ import annotations

import torch

from .canonical import NUM_ROBOTS, NUM_SLOTS
from .model import OBS_DIM
from .rl_models import STATE_VECTOR_DIM, state_to_vector


class MetaReplay:
    """Circular replay laid out as ``(vector_step, environment)``.

    A segment id marks each contiguous robot physics block.  World-model
    windows are masked when they cross either an episode end or a block
    boundary.  Starts return the actual ten-frame observation history instead
    of repeating the current observation.
    """

    FIELDS = {
        "s": (STATE_VECTOR_DIM, torch.float32),
        "s1": (STATE_VECTOR_DIM, torch.float32),
        "obs": (OBS_DIM, torch.float32),
        "a": (NUM_SLOTS, torch.float32),
        "a_prev": (NUM_SLOTS, torch.float32),
        "r": ((), torch.float32),
        "done": ((), torch.bool),
        "term": ((), torch.bool),
        "f": ((), torch.long),
        "f1": ((), torch.long),
        "robot_id": ((), torch.long),
        "jmask": (NUM_SLOTS, torch.bool),
        "amask": (NUM_SLOTS, torch.bool),
        "ep_step": ((), torch.long),
        "segment": ((), torch.long),
    }

    WINDOW_KEYS = (
        "s",
        "s1",
        "a",
        "a_prev",
        "r",
        "done",
        "term",
        "f",
        "robot_id",
        "jmask",
        "amask",
        "segment",
    )

    def __init__(
        self,
        steps: int,
        envs: int,
        balanced: bool = False,
    ):
        self.T, self.N = steps, envs
        self.balanced_sampling = bool(balanced)
        self.data = {}
        for name, (shape, dtype) in self.FIELDS.items():
            shp = (steps, envs) + ((shape,) if isinstance(shape, int) else shape)
            self.data[name] = torch.zeros(shp, dtype=dtype)
        self.ptr = 0
        self.size = 0
        self.segment_id = 0
        self.row_robot = torch.full((steps,), -1, dtype=torch.long)
        self.row_segment = torch.zeros(steps, dtype=torch.long)
        self.seen_robots = set()

    def begin_segment(self):
        """Separate a new robot physics block in the circular time axis."""
        self.segment_id += 1

    @torch.no_grad()
    def add(self, out: dict):
        tr = {
            "s": state_to_vector(out["s"]),
            "s1": state_to_vector(out["s1"]),
            "obs": out["obs"],
            "a": out["a"],
            "a_prev": out["a_prev"],
            "r": out["reward"],
            "done": out["done"],
            "term": out["term"],
            "f": out["f"],
            "f1": out["f1"],
            "robot_id": out["robot_id"],
            "jmask": out["joint_mask"] > 0.5,
            "amask": out["action_mask"] > 0.5,
            "ep_step": out["ep_step"],
            "segment": torch.full_like(
                out["f"],
                self.segment_id,
            ),
        }
        for name in self.FIELDS:
            self.data[name][self.ptr].copy_(tr[name].detach().cpu())
        robot_id = out["robot_id"].detach().cpu()
        if robot_id.numel():
            self.seen_robots.update(
                int(x) for x in robot_id.unique().tolist()
            )
        self.row_robot[self.ptr] = (
            int(robot_id[0])
            if robot_id.numel() and bool((robot_id == robot_id[0]).all())
            else -1
        )
        self.row_segment[self.ptr] = self.segment_id
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def covers(self, robot_ids) -> bool:
        return set(map(int, robot_ids)).issubset(self.seen_robots)

    def _to(self, value, device):
        return value.pin_memory().to(device, non_blocking=True)

    def _row(self, age):
        return (self.ptr - self.size + age) % self.T

    def sample_windows(
        self,
        batch: int,
        length: int,
        device: torch.device,
        balanced: bool | None = None,
    ):
        if self.size < length:
            return None
        t0, env = self._sample_ages_and_envs(
            batch,
            length,
            self.balanced_sampling if balanced is None else balanced,
        )
        ages = t0[:, None] + torch.arange(length)
        rows = self._row(ages)
        e = env[:, None].expand_as(rows)
        out = {}
        for name in self.WINDOW_KEYS:
            out[name] = self._to(self.data[name][rows, e], device)

        same_segment = (
            out["segment"] == out["segment"][:, :1]
        ).all(-1)
        done = out["done"].float()
        no_prior_done = torch.cumprod(
            torch.cat(
                (
                    torch.ones(
                        batch,
                        1,
                        dtype=torch.float32,
                        device=device,
                    ),
                    1.0 - done[:, :-1],
                ),
                1,
            ),
            1,
        )
        out["mask"] = no_prior_done * same_segment[:, None].float()
        return out

    def _sample_ages_and_envs(
        self,
        batch: int,
        length: int,
        balanced: bool,
    ):
        max_start = self.size - length
        t0 = torch.randint(0, max_start + 1, (batch,))
        env = torch.randint(0, self.N, (batch,))
        if not balanced or max_start < 0:
            return t0, env
        starts = torch.arange(self.size - length + 1)
        rows = self._row(
            starts[:, None] + torch.arange(length),
        )
        robots = self.row_robot[rows]
        same_robot = (
            (robots == robots[:, :1]).all(-1)
            & (robots[:, 0] >= 0)
        )
        same_segment = (
            self.row_segment[rows]
            == self.row_segment[rows[:, :1]].expand_as(rows)
        ).all(-1)
        valid = same_robot & same_segment
        any_valid = valid.nonzero().flatten()
        if not any_valid.numel():
            return t0, env
        targets = (
            torch.arange(batch) % NUM_ROBOTS
        )[torch.randperm(batch)]
        chosen = any_valid[
            torch.randint(0, any_valid.numel(), (batch,))
        ]
        for robot_id in range(NUM_ROBOTS):
            selected = targets == robot_id
            if not bool(selected.any()):
                continue
            candidates = (
                valid & (robots[:, 0] == robot_id)
            ).nonzero().flatten()
            if candidates.numel():
                count = int(selected.sum())
                chosen[selected] = candidates[
                    torch.randint(
                        0,
                        candidates.numel(),
                        (count,),
                    )
                ]
        t0 = chosen
        return t0, env

    def sample_starts(
        self,
        batch: int,
        history: int,
        device: torch.device,
        balanced: bool | None = None,
    ):
        """Sample real states and reconstruct their in-episode observation history."""
        if self.size == 0 or history < 1:
            return None
        use_balanced = (
            self.balanced_sampling if balanced is None else balanced
        )
        age = torch.randint(0, self.size, (batch,))
        env = torch.randint(0, self.N, (batch,))
        if use_balanced:
            row_robots = self.row_robot[self._row(torch.arange(self.size))]
            valid_ages = row_robots >= 0
            targets = (
                torch.arange(batch) % NUM_ROBOTS
            )[torch.randperm(batch)]
            for robot_id in range(NUM_ROBOTS):
                selected = targets == robot_id
                if not bool(selected.any()):
                    continue
                candidates = (
                    valid_ages & (row_robots == robot_id)
                ).nonzero().flatten()
                if candidates.numel():
                    count = int(selected.sum())
                    age[selected] = candidates[
                        torch.randint(
                            0,
                            candidates.numel(),
                            (count,),
                        )
                    ]
        row = self._row(age)
        start = {
            name: self._to(self.data[name][row, env], device)
            for name in (
                "s",
                "a_prev",
                "f",
                "robot_id",
                "jmask",
                "amask",
            )
        }

        ep_step = self.data["ep_step"][row, env].long()
        back = torch.arange(history - 1, -1, -1)
        back = torch.minimum(
            back.unsqueeze(0).expand(batch, -1),
            ep_step[:, None].expand(batch, -1),
        )
        back = torch.minimum(
            back,
            age[:, None].expand(batch, -1),
        )
        hist_rows = self._row(age[:, None] - back)
        hist_env = env[:, None].expand_as(hist_rows)
        start["obs_hist"] = self._to(
            self.data["obs"][hist_rows, hist_env],
            device,
        )
        return start
