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


class DeliberationController(nn.Module):
    """Input-anchored recurrent latent rollout controller with log-normal train depth and KL inference halting."""

    def __init__(self, cfg: DeliberationConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.step_norm = nn.RMSNorm(cfg.d_model)
        self.anchor_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.step_gate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        nn.init.eye_(self.anchor_proj.weight)
        nn.init.normal_(self.step_gate.weight, std=0.02)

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
        target_steps = max(1, min(self.cfg.max_steps, fixed_steps)) if fixed_steps is not None else self.cfg.max_steps
        steps_taken = 0
        for s in range(1, target_steps + 1):
            injected = self.step_norm(z + anchor)
            delta = wave_fn(injected)
            z = z + torch.tanh(self.step_gate(injected)) * delta
            steps_taken = s
            if fixed_steps is not None:
                if s == target_steps:
                    logits = readout_fn(z)
                continue
            logits = readout_fn(z)
            with torch.no_grad():
                dec_logits = logits[:, -1, :] if logits.dim() == 3 else logits
                cur_log_probs = F.log_softmax(dec_logits, dim=-1)
                cur_probs = cur_log_probs.exp()
                should_halt = False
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
