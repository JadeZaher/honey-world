"""Stage 3: System-2 Recurrent-Depth Latent Deliberation (Huginn-style input-anchored rollout + per-token KL halting).

Reference:
  - Geiping et al. (2025, NeurIPS Spotlight), Scaling up Test-Time Compute with Latent Reasoning:
    A Recurrent Depth Approach (Huginn).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class DeliberationConfig:
    d_model: int = 256
    max_steps: int = 4
    mean_train_steps: float = 2.5
    depth_sigma: float = 0.5
    kl_threshold: float = 0.02
    halt_entropy_bits: float = 1.2
    ouro_mode: bool = False
    ouro_beta: float = 0.05


class DeliberationController(nn.Module):
    """Input-anchored recurrent latent rollout controller with log-normal Huginn or Ouro entropy-regularized halting."""

    def __init__(self, cfg: DeliberationConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.step_norm = nn.RMSNorm(cfg.d_model)
        self.anchor_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.step_gate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.exit_head = nn.Linear(cfg.d_model, 1, bias=True)
        nn.init.eye_(self.anchor_proj.weight)
        nn.init.normal_(self.step_gate.weight, std=0.02)
        nn.init.normal_(self.exit_head.weight, std=0.02)
        nn.init.constant_(self.exit_head.bias, -1.0)

    def gate_delta(self, injected: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Apply residual update gate (`1 + tanh` in Ouro mode for live step-0 gradient flow)."""
        g = torch.tanh(self.step_gate(injected))
        return ((1.0 + g) if self.cfg.ouro_mode else g) * delta

    def ouro_exit_probs(self, zs: list[torch.Tensor]) -> torch.Tensor:
        """Stick-breaking exit distribution `q` [B, L, S] over recurrent steps `0..S-1`."""
        s_count = len(zs)
        b_sz, seq_len = zs[0].size(0), zs[0].size(1)
        survival = torch.ones(b_sz, seq_len, device=zs[0].device, dtype=zs[0].dtype)
        qs: list[torch.Tensor] = []
        for s in range(s_count):
            if s < s_count - 1:
                lam = torch.sigmoid(self.exit_head(zs[s])).squeeze(-1)
                q_s = lam * survival
                survival = survival * (1.0 - lam)
            else:
                q_s = survival
            qs.append(q_s)
        q = torch.stack(qs, dim=-1).clamp(min=1e-6)
        return q / q.sum(dim=-1, keepdim=True)

    def ouro_loss(
        self,
        step_logits: list[torch.Tensor],
        q: torch.Tensor,
        tokens: torch.Tensor,
        target_loss_weight: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Ouro expected per-step CE minus entropy regularizer `beta * H(q)`."""
        s_count = len(step_logits)
        targets = tokens[:, 1:]
        ces = [
            F.cross_entropy(lg[:, :-1].transpose(1, 2), targets, reduction="none")
            for lg in step_logits
        ]
        ce_stack = torch.stack(ces, dim=-1)  # [B, L-1, S]
        q_pos = q[:, :-1, :]
        expected_ce = (q_pos * ce_stack).sum(dim=-1).mean()
        ent = -(q_pos * q_pos.clamp(min=1e-7).log()).sum(dim=-1).mean()
        depths = torch.arange(1, s_count + 1, device=q.device, dtype=q.dtype)
        mean_depth = float((q_pos * depths).sum(dim=-1).mean().item())
        return expected_ce - self.cfg.ouro_beta * ent, expected_ce.detach(), mean_depth

    def sample_train_depth(self, generator: torch.Generator | None = None) -> int:
        """Sample randomized training recurrence depth from a discretized log-normal distribution in [1, max_steps]."""
        mu = math.log(max(self.cfg.mean_train_steps, 1.0)) - 0.5 * (self.cfg.depth_sigma ** 2)
        z = float(torch.randn((), generator=generator).item())
        val = int(round(math.exp(mu + self.cfg.depth_sigma * z)))
        return max(1, min(self.cfg.max_steps, val))

    def rollout(
        self,
        z0: torch.Tensor,
        wave_fn: Callable[[torch.Tensor], torch.Tensor],
        readout_fn: Callable[[torch.Tensor], torch.Tensor],
        min_steps: int = 1,
        fixed_steps: int | None = None,
        halt_mode: str = "kl",
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Run latent refinement waves with continuous `z0` input re-injection; return (final_z, logits, steps_taken)."""
        anchor = self.anchor_proj(z0)
        z = z0
        logits: torch.Tensor | None = None
        prev_log_probs: torch.Tensor | None = None
        target_steps = max(1, fixed_steps) if fixed_steps is not None else self.cfg.max_steps
        steps_taken = 0
        survival = torch.ones(z0.size(0), device=z0.device, dtype=z0.dtype)
        cum_q = torch.zeros(z0.size(0), device=z0.device, dtype=z0.dtype)
        for s in range(1, target_steps + 1):
            injected = self.step_norm(z + anchor)
            delta = wave_fn(injected)
            z = z + self.gate_delta(injected, delta)
            steps_taken = s
            if fixed_steps is not None:
                if s == target_steps:
                    logits = readout_fn(z)
                continue
            logits = readout_fn(z)
            with torch.no_grad():
                should_halt = False
                if halt_mode == "ouro":
                    if s < target_steps:
                        z_last = z[:, -1, :] if z.dim() == 3 else z
                        lam = torch.sigmoid(self.exit_head(z_last)).squeeze(-1)
                        cum_q = cum_q + lam * survival
                        survival = survival * (1.0 - lam)
                        if s >= min_steps and float(cum_q.min().item()) >= 0.5:
                            should_halt = True
                else:
                    dec_logits = logits[:, -1, :] if logits.dim() == 3 else logits
                    cur_log_probs = F.log_softmax(dec_logits, dim=-1)
                    cur_probs = cur_log_probs.exp()
                    if s >= max(min_steps, 2) and halt_mode == "kl" and prev_log_probs is not None:
                        kl = (cur_probs * (cur_log_probs - prev_log_probs)).sum(dim=-1).max()
                        should_halt = float(kl.item()) < self.cfg.kl_threshold
                    elif s >= min_steps and halt_mode == "entropy":
                        ent = -(cur_probs * cur_log_probs / math.log(2.0)).sum(dim=-1).max()
                        should_halt = float(ent.item()) < self.cfg.halt_entropy_bits
                    prev_log_probs = cur_log_probs
            if should_halt:
                break
        assert logits is not None
        return z, logits, steps_taken
