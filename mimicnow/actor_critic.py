"""Actor (BPTT through imagined rollouts of the frozen world model f_phi) and twin critic.

Per update: sample starts from real replay (shares re-weighted towards failing clips and the start memory), replay
the captured H-step imagination/backward graph, shrink a gradient spike, take a device-gated SOAP step (skipped on
nonfinite gradients without a host read), update the hand-in policy average, then fit the twin critic to ordered
lambda-returns over the same imagined transitions (bootstrapped from a Polyak-averaged target critic).
"""
import copy

import torch
import torch.nn as nn

from .actor_graph import ActorGraph
from .actor_optimizer import actor_param_groups
from .critic_graph import CriticGradGraph, CriticGraph
from .ordered_target_kernel import ordered_lambda_targets
from .self_collision import (
    Admissibility,
    LegClearance,
    SumCost,
    UnifiedRobotClearance,
    ZeroCost,
)
from .soap import SOAP
from .start_memory import StartMemory


class ActorCriticLearner:
    def __init__(self, pi, wm, critic, mdp, motion, args, clock, policy_average, device):
        self.pi, self.wm, self.critic, self.mdp, self.motion = pi, wm, critic, mdp, motion
        self.args, self.clock, self.policy_average = args, clock, policy_average
        # SOAP on the actor, encoder at a reduced learning rate; steps between basis refreshes replay a CUDA graph
        self.opt_pi = SOAP(actor_param_groups(pi, args.lr, args.encoder_lr_multiplier), lr=args.lr, betas=(.9, .95),
                           eps=args.actor_eps, precondition_every=args.soap_precondition_every)
        # Polyak-averaged copy of the critic for the bootstrap targets
        self.target_critic = copy.deepcopy(critic).requires_grad_(False)
        self.target_params = list(self.target_critic.parameters())
        # capturable Adam: the critic step runs inside the minibatch's CUDA graph (CriticGraph post)
        self.opt_v = torch.optim.Adam(critic.parameters(), lr=torch.tensor(args.lr, device=device), capturable=True)
        for p_ in critic.parameters():  # state created up front (as Adam's first step would), so capture covers it
            self.opt_v.state[p_] = {"step": torch.zeros((), dtype=torch.float32, device=device),
                                    "exp_avg": torch.zeros_like(p_, memory_format=torch.preserve_format),
                                    "exp_avg_sq": torch.zeros_like(p_, memory_format=torch.preserve_format)}
        # Keep critic-feature construction eager.  Inductor fuses the whole
        # forward-kinematics + goal layout into one very large Triton kernel;
        # on the 1016-dimensional feature layout shared by several 31-DOF
        # robots (AgiBot A3, Unitree G1+/H2) that generated kernel accesses
        # out of bounds.  The math is unchanged and this path is only called
        # once per actor update.
        self.critic_input_c = self._critic_input
        from .robot import (
            AUX_CLEARANCE_DISABLED_ROBOTS,
            GENERIC_ROBOT_NAMES,
            ROBOT,
        )

        # G1 has the upstream MimicNow gap networks and a 5060 Ti-validated
        # asset path in this repository; keep that proven path for G1.
        if ROBOT in AUX_CLEARANCE_DISABLED_ROBOTS:
            clearance_cost = ZeroCost()
            print(
                f"auxiliary clearance disabled for {ROBOT}; "
                "physical self-collision remains enabled",
                flush=True,
            )
        elif ROBOT in GENERIC_ROBOT_NAMES and ROBOT != "unitree_g1":
            clearance = UnifiedRobotClearance(
                device,
                motion,
                ROBOT,
                margin=args.leg_clearance_margin,
                floor=args.admissible_floor,
                weight=args.leg_clearance,
            )
            print(
                f"unified clearance barrier: robot {ROBOT}, "
                f"margin {args.leg_clearance_margin:g} m, "
                f"floor {args.admissible_floor:g} m",
                flush=True,
            )
            clearance_cost = clearance
        else:
            legs = LegClearance(
                device,
                args.leg_clearance_margin,
                args.leg_clearance,
            )
            print(
                f"leg clearance cost: weight {args.leg_clearance:g}, "
                f"margin {args.leg_clearance_margin:g} m",
                flush=True,
            )
            adm = Admissibility(
                device,
                motion,
                args.admissible_margin,
                args.admissible_cost,
                skip_leg_pairs=True,
                floor=args.admissible_floor,
            )
            print(
                f"admissibility cost: weight {args.admissible_cost:g}, "
                f"margin {args.admissible_margin:g} m, "
                f"{adm.pairs} body pairs (left-right leg pairs stay "
                f"with the leg cost)",
                flush=True,
            )
            clearance_cost = SumCost(legs, adm)
        self.actor_graph = ActorGraph(pi, critic, mdp, motion, torch.compile(self._imag_step),
                                      torch.compile(self._reward_term), self._critic_input,
                                      args.horizon, args.goal_frames, args.gamma, args.adjoint_clip, clearance_cost,
                                      micro_batch=args.actor_micro_batch)

        def critic_state():
            out = list(self.critic.parameters()) + self.target_params
            for st in self.opt_v.state.values():
                out += [v for v in st.values() if torch.is_tensor(v)]
            return out
        self.critic_graph = CriticGraph(critic, post=self._critic_apply_grads, state=critic_state)
        self.critic_grad_graph = CriticGradGraph(critic)
        # gradient-spike guard: ring of the last actor_spike_window pre-clip gradient norms
        self._gn_ring = torch.full((args.actor_spike_window,), float('nan'), device=device)
        self._gn_pos = 0
        self.start_hooks = []  # callables(frames) recording accepted actor starts
        self.adaptive_sampler = None
        self.start_memory = StartMemory(motion, args.actor_memory_share, device)

    # ---- compiled pieces -------------------------------------------------------------
    def _imag_step(self, S, o_hist, a_prev, f, xi, xi_n, g):
        """One imagined step: act, predict the next state with the world model, observe (with noise)."""
        # Collection and evaluation execute the policy through the same [-20, 20]
        # action clamp.  Keep the imagined rollout in that action domain too;
        # otherwise an unconstrained policy can exploit world-model
        # extrapolation and drive the critic to extreme returns.
        a = self.pi(o_hist, g).clamp(-20.0, 20.0)
        S1 = self.wm.step(S, a, xi_n)
        f1 = f + 1
        o1 = self.mdp.add_noise(self.mdp.obs(S1, a, xi, f1))
        return S1, a, torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1), f1, self.motion.goal(f1, self.args.goal_frames)

    def _reward_term(self, S, f, a, a_prev):
        return self.mdp.reward(S, f, a, a_prev), self.mdp.soft_termination(S, f)

    def _critic_input(self, S, f, xi_n, g):
        return torch.cat((self.mdp.critic_features(S, f, xi_n), g), -1)

    def _critic_apply_grads(self):
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.opt_v.step()
        torch._foreach_lerp_(self.target_params, list(self.critic.parameters()), self.args.critic_target_tau)

    # ---- starts --------------------------------------------------------------------
    def sample_starts(self, buffer):
        """One 2B draw, the first B starts whose imagination fits inside the clip, in draw order."""
        B, H, hist = self.args.pi_batch, self.args.imagination_steps, self.args.hist
        s, h = buffer.sample_starts(2 * B, hist)
        end = self.motion.clip_end[self.motion.clip_id[s["f"]]]
        # an imagination must fit inside the clip
        ok = s["f"] + H <= end
        order = torch.argsort((~ok).to(torch.uint8), stable=True)[:B]
        starts, history = {k: v[order] for k, v in s.items()}, {k: v[order] for k, v in h.items()}
        self.start_memory.write(starts, history, ok[order])
        starts, history = self.start_memory.replace(starts, history)
        if self.adaptive_sampler is not None:
            starts, history = self.adaptive_sampler.replace_actor_starts(starts, history, hist)
        for hook in self.start_hooks:
            hook(starts["f"])
        return starts, history

    # ---- update --------------------------------------------------------------------
    def update(self, buffer, cumulative_seconds):
        args, clock = self.args, self.clock
        clock.counters["actor_attempts"] += 1
        clock.counters["sampled_actor_starts"] += args.pi_batch
        with clock.phase("replay_starts_history"):
            s, h = self.sample_starts(buffer)
        frozen = (self.wm, self.critic)
        for module in frozen:
            module.requires_grad_(False)
        with clock.phase("actor_graph_forward_backward_clip"):
            out = self.actor_graph(s, h)
        with clock.phase("actor_optimizer_finite_gate"):
            finite = torch.isfinite(out["gn"])
            self.opt_pi.found_inf = (~finite).float()
            # An actor gradient whose (pre-clip) norm exceeds actor_spike_scale x the median of the last
            # actor_spike_window updates' is shrunk to that bound: clipping and the optimizer's normalisation
            # would otherwise give an unreliable gradient a full-size step. No change before the window fills.
            ring = self._gn_ring
            med = ring.nanmedian()
            bound = args.actor_spike_scale * med
            scale = torch.where(torch.isfinite(bound) & finite & (out["gn"] > bound) & ~torch.isnan(ring).any(),
                                bound / out["gn"].clamp_min(1e-12), torch.ones_like(bound))
            torch._foreach_mul_([p.grad for p in self.pi.parameters()], scale)
            ring[self._gn_pos] = torch.where(finite, out["gn"], med)
            self._gn_pos = (self._gn_pos + 1) % args.actor_spike_window
            self.opt_pi.step()
            self.policy_average.update_gated(self.pi, cumulative_seconds, finite)
        for module in frozen:
            module.requires_grad_(True)
        started = clock.elapsed()
        v_loss = self._fit_critic(s, out)
        clock.phases["critic_features_targets_optimizer"] = clock.phases.get("critic_features_targets_optimizer", 0.) + clock.elapsed() - started
        # Captured outputs use persistent storage; logging spans many replays.
        return (out["loss"].clone(), v_loss.detach(), (out["r_sum"] / args.imagination_steps / 0.1).mean(),
                out["gn"].clone(), out["c"].mean())

    def _fit_critic(self, s, out):
        args, H, B = self.args, self.args.imagination_steps, self.args.pi_batch
        with torch.no_grad():
            S_c = tuple(torch.cat((out["S0"][i].unsqueeze(0), torch.stack([St[i] for St in out["Ss"]])), 0).flatten(0, 1)
                        for i in range(6))
            f_c = torch.cat((s["f"].unsqueeze(0), torch.stack(out["Fs"])), 0).flatten()
            g_c = torch.cat((out["g0"].unsqueeze(0), torch.stack(out["Gs"])), 0).flatten(0, 1)
            xi_c = out["xi_n"].unsqueeze(0).expand(H + 1, -1, -1).flatten(0, 1)
            X = self.critic_input_c(S_c, f_c, xi_c, g_c).view(H + 1, B, -1)
        self.critic.norm.update(X)
        with torch.no_grad():
            # Input statistics are shared with the live critic, not averaged.
            self.target_critic.norm.load_state_dict(self.critic.norm.state_dict())
            # row-independent: evaluated in batch chunks only to bound peak memory; identical values
            value_chunk = 128
            values = torch.cat([self.target_critic(X[:, i:i + value_chunk])
                                for i in range(0, X.shape[1], value_chunk)], 1)
            targets = ordered_lambda_targets(out["rews"], out["dones"], values, args.gamma, args.lam)
        Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
        # Spread of the critic's targets: explained variance = 1 - value loss / this (logged).
        self.last_target_var = Yf.var()
        n = Xf.shape[0]
        mb = n // args.critic_minibatches
        # The actor graph is resident and leaves less than one minibatch of contiguous VRAM.
        # Keep the already-built critic rows on the host and stream microbatches back for the
        # same loss/gradient. Gradient accumulation below preserves the official
        # critic_epochs x critic_minibatches optimizer steps and their ordering.
        Xf, Yf = Xf.detach().cpu().pin_memory(), Yf.detach().cpu().pin_memory()
        del X
        torch.cuda.empty_cache()
        v_loss = torch.zeros((), device=Xf.device)
        for _ in range(args.critic_epochs):
            perm = torch.randperm(n, device=self.pi.dec[-1].weight.device).cpu()
            for i in range(args.critic_minibatches):
                idx = perm[i * mb:(i + 1) * mb]
                self.critic.zero_grad(set_to_none=False)
                loss = torch.zeros((), device=self.pi.dec[-1].weight.device)
                micro = 512
                if mb % micro:
                    raise ValueError(f"Critic minibatch {mb} must be divisible by micro-batch {micro}")
                for start in range(0, mb, micro):
                    part = idx[start:start + micro]
                    x = Xf[part].pin_memory().to(self.pi.dec[-1].weight.device, non_blocking=True)
                    y = Yf[part].pin_memory().to(self.pi.dec[-1].weight.device, non_blocking=True)
                    weight = part.numel() / mb
                    # The graph returns loss.detach() after accumulating into critic grads.
                    piece = self.critic_grad_graph(x, y, weight)
                    loss = loss + piece * weight
                self._critic_apply_grads()
                v_loss = loss
                self.clock.counters["critic_minibatch_updates"] += 1
        return v_loss
