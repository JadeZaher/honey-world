"""Unified causal backbone with StepJEPA latent transition loss and adaptive halting."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class StepJEPAConfig:
    vocab_size: int = 256
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    max_seq_len: int = 256
    num_classes: int = 2
    ema_decay: float = 0.99
    halt_threshold: float = 0.8


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = RMSNorm(d_model)
        hidden = d_model * 3
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + attn_out
        h = self.norm2(x)
        return x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))


class Backbone(nn.Module):
    """Unified causal encoder for prompts, target steps, and latent step rollouts."""

    def __init__(self, cfg: StepJEPAConfig) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(CausalBlock(cfg.d_model, cfg.n_heads) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)

    def forward_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        pos = torch.arange(seq_len, device=x.device)
        h = x + self.pos_emb(pos).unsqueeze(0)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        for block in self.blocks:
            h = block(h, mask)
        return self.norm(h)

    def encode_tokens(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        h = self.forward_embeddings(self.tok_emb(tokens))
        idx = (lengths - 1).clamp(min=0).view(-1, 1, 1).expand(-1, 1, h.size(-1))
        return h.gather(1, idx).squeeze(1)


class StepJEPAModel(nn.Module):
    """StepJEPA: unified backbone + latent step predictor + EMA target encoder + adaptive halting."""

    def __init__(self, cfg: StepJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = Backbone(cfg)
        self.target_encoder = copy.deepcopy(self.backbone)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        # <1% extra parameters: step predictor, adaptive halting gate, answer readout
        self.step_predictor = nn.Sequential(
            RMSNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_model, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model, bias=False),
        )
        self.halt_head = nn.Linear(cfg.d_model, 1)
        self.answer_head = nn.Linear(cfg.d_model, cfg.num_classes)

    @torch.no_grad()
    def update_ema(self) -> None:
        decay = self.cfg.ema_decay
        for p_ema, p in zip(self.target_encoder.parameters(), self.backbone.parameters()):
            p_ema.mul_(decay).add_(p, alpha=1.0 - decay)

    def rollout(self, tokens: torch.Tensor, lengths: torch.Tensor, max_steps: int) -> dict[str, torch.Tensor]:
        """Roll latent steps z_1..z_T through the unified causal backbone attending over the prompt."""
        base_emb = self.backbone.tok_emb(tokens)  # [B, L, D]
        B, L, D = base_emb.shape
        # Start from the prompt's final token representation, then append each latent step token
        # so subsequent steps attend directly over all prompt rules + prior latent steps.
        h_prompt = self.backbone.forward_embeddings(base_emb)
        idx = (lengths - 1).clamp(min=0).view(-1, 1, 1).expand(-1, 1, D)
        z = h_prompt.gather(1, idx).squeeze(1)

        seq = base_emb
        latents, halt_probs = [], []
        for _ in range(max_steps):
            step_in = (z + self.step_predictor(z)).unsqueeze(1)  # [B, 1, D]
            seq = torch.cat([seq, step_in], dim=1)
            h_all = self.backbone.forward_embeddings(seq)
            z = h_all[:, -1, :]
            latents.append(z)
            halt_probs.append(torch.sigmoid(self.halt_head(z)).squeeze(-1))
        latents_t = torch.stack(latents, dim=1)  # [B, T, D]
        halt_t = torch.stack(halt_probs, dim=1)  # [B, T]
        # Differentiable expected readout weighted by geometric halting distribution
        not_halted = torch.cumprod(1.0 - halt_t + 1e-6, dim=1)
        prev_not_halted = torch.cat([torch.ones_like(not_halted[:, :1]), not_halted[:, :-1]], dim=1)
        weights = prev_not_halted * halt_t
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
        z_final = (latents_t * weights.unsqueeze(-1)).sum(dim=1)
        logits = self.answer_head(z_final)
        expected_steps = (weights * torch.arange(1, max_steps + 1, device=z.device, dtype=z.dtype)).sum(dim=1)
        return {"latents": latents_t, "halt_probs": halt_t, "logits": logits, "expected_steps": expected_steps}

    def jepa_transition_loss(
        self,
        pred_latents: torch.Tensor,
        step_tokens: list[torch.Tensor],
        step_lengths: list[torch.Tensor],
        shuffle_control: bool = False,
    ) -> torch.Tensor:
        """Cosine transition loss against stop-grad EMA targets + variance floor anti-collapse."""
        losses = []
        for k, (toks, lens) in enumerate(zip(step_tokens, step_lengths)):
            with torch.no_grad():
                target = self.target_encoder.encode_tokens(toks, lens)
                if shuffle_control:
                    target = target[torch.randperm(target.size(0), device=target.device)]
                target_n = F.normalize(target, dim=-1)
            pred_k = pred_latents[:, k, :]
            pred_n = F.normalize(pred_k, dim=-1)
            cos_loss = (1.0 - (pred_n * target_n).sum(dim=-1)).mean()
            # VICReg-style variance floor prevents constant-vector collapse
            std = pred_k.std(dim=0, unbiased=False)
            var_loss = F.relu(1.0 - std).mean()
            losses.append(cos_loss + 0.1 * var_loss)
        return torch.stack(losses).mean()

    def contrastive_twin_loss(self, pred_latents: torch.Tensor, margin: float = 0.2) -> torch.Tensor:
        """Push mirrored twin latent trajectories (first half vs second half of batch) apart."""
        half = pred_latents.size(0) // 2
        z_a = F.normalize(pred_latents[:half], dim=-1)
        z_b = F.normalize(pred_latents[half : 2 * half], dim=-1)
        sim = (z_a * z_b).sum(dim=-1)  # [B/2, T]
        return F.relu(sim - margin).mean()
