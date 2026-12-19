"""Stage 3: System-2 Latent Deliberation Waves (entropy-gated K-step rollout before byte emission).

Runs K in {1..max_steps} silent latent refinement steps z_0 -> z_1 -> ... -> z_K before emitting
next-byte logits, halting early on confident syntax (low predictive entropy) and spending extra
waves on uncertain deductions — preventing halting collapse to 1.00 steps.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class DeliberationConfig:
    d_model: int = 256
    max_steps: int = 4
    halt_entropy_bits: float = 1.2  # halt once mean predictive entropy drops below this threshold


class DeliberationController(nn.Module):
    """Adaptive entropy-gated latent rollout controller for multi-step System-2 reasoning."""

    def __init__(self, cfg: DeliberationConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.step_norm = nn.RMSNorm(cfg.d_model)
        self.step_gate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        nn.init.normal_(self.step_gate.weight, std=0.02)

    def rollout(
        self,
        z0: torch.Tensor,
        wave_fn: Callable[[torch.Tensor], torch.Tensor],
        readout_fn: Callable[[torch.Tensor], torch.Tensor],
        min_steps: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Run up to `max_steps` latent refinement waves; return (final_z, final_logits, steps_taken)."""
        z = z0
        logits = readout_fn(z)
        steps_taken = 0
        for s in range(1, self.cfg.max_steps + 1):
            delta = wave_fn(self.step_norm(z))
            z = z + torch.tanh(self.step_gate(z)) * delta
            logits = readout_fn(z)
            steps_taken = s
            if s >= min_steps:
                with torch.no_grad():
                    probs = F.softmax(logits, dim=-1)
                    ent = float((-(probs * (probs + 1e-9).log2()).sum(dim=-1)).mean())
                if ent < self.cfg.halt_entropy_bits:
                    break
        return z, logits, steps_taken
