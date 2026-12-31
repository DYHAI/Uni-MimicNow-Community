"""World-model fitting: k-step autoregressive windows from real replay.

The forward/loss/backward of one window batch replays from a CUDA graph; norm clipping and Adam are a compiled
region outside it. The window loss is the normalized state error of every predicted step plus a body-position
error (forward kinematics of the predicted against the true states).
"""
import torch
import torch.nn as nn

from .mdp import normalize_xi, unflatten_state
from .robot import NUM_JOINTS
from .world_graph import WorldGraph

# Per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments).
ERROR_FLOOR = (
    (3e-3,) * 3 + (5e-3,) * 3 + (2e-2,) * 3 + (5e-2,) * 3
    + (3e-3,) * NUM_JOINTS + (5e-2,) * NUM_JOINTS
)


class WorldModelLearner:
    def __init__(self, wm, args, clock, device):
        self.wm, self.args, self.clock = wm, args, clock
        self.opt = torch.optim.Adam(wm.parameters(), lr=args.lr)
        # Python-float LR guards would recompile the compiled Adam step every cosine tick.
        self.opt.param_groups[0]["lr"] = torch.tensor(args.lr, device=device)
        self.floor = torch.tensor(ERROR_FLOOR, device=device)
        # Body-position loss: forward kinematics of the predicted states against that of the true states (the bodies
        # the reward and the termination are defined on), in units of the bodies' one-step displacement.
        self.body_weight = float(args.wm_body_loss)
        self.body_positions = None  # body_positions.BodyPositions, set by the trainer
        self.body_sum = torch.zeros((), device=device)
        self.body_count = torch.zeros((), device=device)
        self.rollout = torch.compile(self._rollout)
        self.error = torch.compile(self._error)
        self.apply_step = torch.compile(self._apply_step)
        self.graph = WorldGraph(wm, self.rollout, self.error)
        self.valid_predictions = torch.zeros((), device=device, dtype=torch.int64)
        self.rejected_normalizer_rows = torch.zeros((), device=device, dtype=torch.int64)
        self.accepted_updates = 0
        self.skipped_nonfinite = 0
        self.skipped_outlier = 0
        self.loss_ema = None

    def _rollout(self, s, a, xi):
        S = unflatten_state(s[:, 0])
        predictions = []
        for j in range(self.args.wm_window):
            S = self.wm.step(S, a[:, j], normalize_xi(xi[:, j]))
            predictions.append(S)
        return tuple(torch.stack([P[i] for P in predictions], 1) for i in range(6))

    def _error(self, predicted, s1, mask):
        std = torch.maximum(self.wm.error_std(), self.floor)
        e = ((self.wm.state_error(predicted, unflatten_state(s1)) / std) ** 2).mean(-1)
        true = unflatten_state(s1)
        # position-only kinematics; the true states' pass keeps no autograd graph (memory)
        P = self.body_positions(*(predicted[i].flatten(0, 1) for i in (0, 1, 4)))
        with torch.no_grad():
            Q = self.body_positions(*(true[i].flatten(0, 1) for i in (0, 1, 4)))
        scale = (self.body_sum / self.body_count.clamp_min(1.)).sqrt().clamp_min(1e-3)
        body = (((P - Q) / scale) ** 2).mean((-1, -2)).view(e.shape)
        return ((e + self.body_weight * body) * mask).sum() / s1.shape[0], e[:, -1]

    @staticmethod
    def _safe_norm_rows(norm, values, max_sigma, min_width):
        """Return rows safe for a running normalizer and their inlier mask.

        A single extreme transition can otherwise inflate a normalizer's variance,
        which then feeds back into every future world-model prediction.  Replace an
        outlier row with the current mean rather than passing its magnitude into
        the running statistics.
        """
        center = norm.mean.to(values.dtype)
        width = torch.maximum(
            norm.std().to(values.dtype) * float(max_sigma),
            torch.full_like(center, float(min_width)),
        )
        inlier = (
            torch.isfinite(values).all(-1)
            & ((values - center).abs() <= width).all(-1)
        )
        safe = torch.where(
            inlier.unsqueeze(-1),
            values,
            center.unsqueeze(0).expand_as(values),
        )
        return safe, inlier

    @staticmethod
    def _abnormal_loss_limit(loss_ema, accepted_updates):
        if loss_ema is None or accepted_updates < 5:
            return 1000.0
        return max(50.0, 20.0 * loss_ema)

    def _clip_grads(self):
        norm = nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
        nn.utils.clip_grad_value_(self.wm.parameters(), 1.0)
        return norm

    def _apply_step(self):
        self.opt.step()

    def observe(self, S0, S1, actions, xi):
        """Update the input/output normalizers and the body-displacement scale from new real training transitions."""
        inputs = self.wm.inputs(S0, actions, normalize_xi(xi))
        safe_inputs, input_inliers = self._safe_norm_rows(
            self.wm.in_norm,
            inputs,
            max_sigma=50.0,
            min_width=50.0,
        )
        self.wm.in_norm.update(safe_inputs)

        inc = self.wm.targets(S0, S1)
        safe_inc, inc_inliers = self._safe_norm_rows(
            self.wm.inc_norm,
            inc,
            max_sigma=20.0,
            min_width=25.0,
        )
        self.wm.inc_norm.update(safe_inc)

        targets = self.wm.net_targets(S0, S1, inc)
        safe_targets, target_inliers = self._safe_norm_rows(
            self.wm.out_norm,
            targets,
            max_sigma=20.0,
            min_width=25.0,
        )
        self.wm.out_norm.update(safe_targets)

        body_delta = (
            self.body_positions(S1[0], S1[1], S1[4])
            - self.body_positions(S0[0], S0[1], S0[4])
        )
        body_sq = body_delta.pow(2).mean((-1, -2))
        body_scale = (
            self.body_sum / self.body_count.clamp_min(1.0)
        ).sqrt().clamp_min(1e-3)
        body_limit = torch.maximum(
            body_scale * 50.0,
            torch.ones_like(body_scale),
        )
        body_inliers = (
            torch.isfinite(body_sq)
            & (body_sq.sqrt() <= body_limit)
        )
        self.body_sum.add_(
            torch.where(
                body_inliers,
                body_sq,
                torch.zeros_like(body_sq),
            ).sum(),
        )
        self.body_count.add_(
            body_inliers.sum().to(self.body_count.dtype),
        )
        self.rejected_normalizer_rows.add_(
            (~input_inliers).sum()
            + (~inc_inliers).sum()
            + (~target_inliers).sum()
            + (~body_inliers).sum(),
        )

    def update(self, buffer):
        clock, args = self.clock, self.args
        with clock.phase("replay_windows"):
            w = buffer.sample_windows(args.wm_batch, args.wm_window)
        with clock.phase("world_model_forward_backward_optimizer"):
            loss, error = self.graph(w)
            grad_norm = self._clip_grads()
            values = torch.stack((
                loss.detach().float(),
                error.detach().float(),
                grad_norm.detach().float(),
            )).cpu().tolist()
            loss_value, error_value, grad_norm_value = values
            finite = all(
                value == value and abs(value) != float("inf")
                for value in values
            )
            limit = self._abnormal_loss_limit(
                self.loss_ema,
                self.accepted_updates,
            )
            outlier = (
                finite
                and (
                    loss_value < 0.0
                    or max(loss_value, error_value) > limit
                )
            )
            accepted = finite and not outlier
            if accepted:
                self.apply_step()
                self.loss_ema = (
                    loss_value
                    if self.loss_ema is None
                    else 0.95 * self.loss_ema + 0.05 * loss_value
                )
                self.accepted_updates += 1
                self.valid_predictions.add_(
                    w["mask"].sum(dtype=torch.int64),
                )
            else:
                self.wm.zero_grad(set_to_none=False)
                if not finite:
                    self.skipped_nonfinite += 1
                    clock.counters["world_model_skipped_nonfinite"] = (
                        clock.counters.get(
                            "world_model_skipped_nonfinite",
                            0,
                        ) + 1
                    )
                    if self.skipped_nonfinite <= 5 or self.skipped_nonfinite % 100 == 0:
                        print(
                            "[world-model guard] skipped non-finite "
                            f"batch #{self.skipped_nonfinite}: "
                            f"loss={loss_value} error={error_value} "
                            f"grad_norm={grad_norm_value}",
                            flush=True,
                        )
                else:
                    self.skipped_outlier += 1
                    clock.counters["world_model_skipped_outlier"] = (
                        clock.counters.get(
                            "world_model_skipped_outlier",
                            0,
                        ) + 1
                    )
                    if self.skipped_outlier <= 5 or self.skipped_outlier % 100 == 0:
                        print(
                            "[world-model guard] skipped abnormal "
                            f"batch #{self.skipped_outlier}: "
                            f"loss={loss_value:.3f} "
                            f"error={error_value:.3f} limit={limit:.3f}",
                            flush=True,
                        )
        counters = clock.counters
        counters["nominal_model_predictions"] = counters.get("nominal_model_predictions", 0) + args.wm_batch * args.wm_window
        counters["world_model_batches"] += 1
        counters["sampled_model_windows"] += args.wm_batch
        # Graph outputs use persistent storage; logging must own each result.
        return loss.clone() / args.wm_window, error.clone()
