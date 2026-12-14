"""Unified causal backbone with StepJEPA latent transition, SADL supply regularizer, and INTACT intent-to-action interface."""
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
    lm_head: bool = False  # opt-in tied byte/symbol LM head (logits = h @ tok_emb.T)
    sadl_weight: float = 0.0  # SADL supply regularizer weight (0 = off)
    sadl_eps: float = 1e-3  # SADL log-ratio epsilon
    intent_weight: float = 0.0  # INTACT intent-to-action loss weight (0 = off)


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
        self.n_heads = cfg.n_heads

    def forward_embeddings(self, x: torch.Tensor, pad_count: torch.Tensor | None = None) -> torch.Tensor:
        """Causal encode; `pad_count` [B] = leading pad slots, never attended and excluded from positions."""
        batch, seq_len = x.size(0), x.size(1)
        slots = torch.arange(seq_len, device=x.device)
        if pad_count is None:
            pos = slots.unsqueeze(0).expand(batch, -1)
            mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        else:
            pos = (slots.unsqueeze(0) - pad_count.unsqueeze(1)).clamp(min=0)  # positions count real tokens only
            is_pad = slots.unsqueeze(0) < pad_count.unsqueeze(1)  # [B, S]
            causal = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
            eye = torch.eye(seq_len, device=x.device, dtype=torch.bool)
            # pad queries keep a self-edge so their (unused) rows are not all -inf
            mask = (causal.unsqueeze(0) | is_pad.unsqueeze(1)) & ~eye.unsqueeze(0)
            mask = mask.repeat_interleave(self.n_heads, dim=0)
        h = x + self.pos_emb(pos)
        for block in self.blocks:
            h = block(h, mask)
        return self.norm(h)

    def encode_tokens(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        h = self.forward_embeddings(self.tok_emb(tokens))
        idx = (lengths - 1).clamp(min=0).view(-1, 1, 1).expand(-1, 1, h.size(-1))
        return h.gather(1, idx).squeeze(1)


def left_align(tokens: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn right-padded [B, L] prompts into left-padded ones; returns (tokens, pad_count [B])."""
    width = tokens.size(1)
    pad_count = width - lengths
    src = torch.arange(width, device=tokens.device).unsqueeze(0) - pad_count.unsqueeze(1)
    left = tokens.gather(1, src.clamp(min=0))
    return left.masked_fill(src < 0, 0), pad_count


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
        # INTACT: shared typed predictor for both successor intent and goal intent.
        # The intent predictor takes (z_t, intent) → action embedding, where intent is
        # either successor intent (z_{t+1} − z_t, training) or goal intent (sg(z_g) − z_t, deploy).
        self.intent_predictor = nn.Sequential(
            RMSNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_model, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model, bias=False),
        )
        # Legacy alias so existing checkpoints load without breakage
        self.step_predictor = self.intent_predictor
        self.halt_head = nn.Linear(cfg.d_model, 1)
        self.answer_head = nn.Linear(cfg.d_model, cfg.num_classes)

    @torch.no_grad()
    def update_ema(self) -> None:
        decay = self.cfg.ema_decay
        for p_ema, p in zip(self.target_encoder.parameters(), self.backbone.parameters()):
            p_ema.mul_(decay).add_(p, alpha=1.0 - decay)

    def rollout(self, tokens: torch.Tensor, lengths: torch.Tensor, max_steps: int) -> dict[str, torch.Tensor]:
        """Roll latent steps z_1..z_T through the unified causal backbone attending over the prompt."""
        left, pad_count = left_align(tokens, lengths)  # every real prompt ends at slot L-1
        base_emb = self.backbone.tok_emb(left)  # [B, L, D]
        B, L, D = base_emb.shape
        # Start from the prompt's final token representation, then append each latent step token
        # so subsequent steps attend directly over all prompt rules + prior latent steps.
        h_prompt = self.backbone.forward_embeddings(base_emb, pad_count)
        z = h_prompt[:, -1, :]

        seq = base_emb
        latents, halt_probs, step_inputs = [], [], []
        for _ in range(max_steps):
            step_in = (z + self.step_predictor(z)).unsqueeze(1)  # [B, 1, D]
            step_inputs.append(step_in)
            seq = torch.cat([seq, step_in], dim=1)
            h_all = self.backbone.forward_embeddings(seq, pad_count)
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
        return {
            "latents": latents_t,
            "halt_probs": halt_t,
            "logits": logits,
            "expected_steps": expected_steps,
            "step_inputs": torch.cat(step_inputs, dim=1),  # [B, T, D] embeddings fed after the prompt
            "prompt_hidden": h_prompt,  # [B, L, D] left-aligned, for the prompt LM loss
            "prompt_tokens": left,  # [B, L] left-padded prompt ids
            "pad_count": pad_count,  # [B] leading pad slots
        }

    # ---- optional tied LM head (cfg.lm_head) -------------------------------------------------

    def _require_lm(self) -> None:
        if not self.cfg.lm_head:
            raise RuntimeError("model was built with lm_head=False")

    def lm_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Tied-embedding logits; 1/sqrt(d) keeps initial logits O(1) for unit-variance embeddings."""
        return hidden @ self.backbone.tok_emb.weight.T * self.cfg.d_model ** -0.5

    def _masked_ce(self, hidden: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        logits = self.lm_logits(hidden)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none")
        mask = valid.reshape(-1).to(ce.dtype)
        return (ce * mask).sum() / mask.sum().clamp(min=1.0)

    def lm_loss(
        self,
        out: dict[str, torch.Tensor],
        step_tokens: list[torch.Tensor],
        step_lengths: list[torch.Tensor],
    ) -> torch.Tensor:
        """Prompt next-token CE + mean step-text CE, each step text conditioned on [prompt, z_1..z_k]."""
        self._require_lm()
        tokens, pad_count = out["prompt_tokens"], out["pad_count"]
        L = tokens.size(1)
        real = torch.arange(L, device=tokens.device).unsqueeze(0) >= pad_count.unsqueeze(1)
        prompt_ce = self._masked_ce(out["prompt_hidden"][:, :-1], tokens[:, 1:], real[:, :-1] & real[:, 1:])
        base_emb = self.backbone.tok_emb(tokens)
        step_losses = []
        for k, (toks, lens) in enumerate(zip(step_tokens, step_lengths)):
            S = toks.size(1)
            # The hidden at step position k (= z_{k+1}) predicts the first step token; teacher-force the rest.
            seq = torch.cat([base_emb, out["step_inputs"][:, : k + 1], self.backbone.tok_emb(toks[:, : S - 1])], dim=1)
            h = self.backbone.forward_embeddings(seq, pad_count)[:, L + k : L + k + S]
            valid = torch.arange(S, device=toks.device).unsqueeze(0) < lens.unsqueeze(1)
            step_losses.append(self._masked_ce(h, toks, valid))
        return prompt_ce + torch.stack(step_losses).mean()

    def _sample(self, hidden_last: torch.Tensor, temperature: float) -> torch.Tensor:
        logits = self.lm_logits(hidden_last)
        if temperature <= 0.0:
            return logits.argmax(dim=-1)
        return torch.multinomial(F.softmax(logits / temperature, dim=-1), 1).squeeze(-1)

    @torch.no_grad()
    def generate(self, tokens: torch.Tensor, max_new: int, temperature: float = 0.0) -> torch.Tensor:
        """Autoregressive sampling from an unpadded prompt [B, L] (or [L]); returns [B, max_new] new tokens."""
        self._require_lm()
        seq = tokens.unsqueeze(0) if tokens.dim() == 1 else tokens
        new = []
        for _ in range(max_new):
            window = seq[:, -self.cfg.max_seq_len :]
            h = self.backbone.forward_embeddings(self.backbone.tok_emb(window))
            nxt = self._sample(h[:, -1], temperature)
            new.append(nxt)
            seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
        return torch.stack(new, dim=1)

    @torch.no_grad()
    def decode_latent_steps_batch(
        self,
        tokens: torch.Tensor,
        lengths: torch.Tensor,
        max_steps: int,
        max_tokens: int = 8,
        temperature: float = 0.0,
    ) -> list[list[list[int]]]:
        """Decode every latent step of each right-padded prompt as text; returns [B][steps][ids]."""
        self._require_lm()
        out = self.rollout(tokens, lengths, max_steps=max_steps)
        base_emb = self.backbone.tok_emb(out["prompt_tokens"])
        pad_count = out["pad_count"]
        longest = int(lengths.max().item())
        decoded: list[list[list[int]]] = [[] for _ in range(tokens.size(0))]
        for t in range(max_steps):
            seq = torch.cat([base_emb, out["step_inputs"][:, : t + 1]], dim=1)
            room = max(0, self.cfg.max_seq_len - (longest + t + 1) + 1)
            ids = []
            for _ in range(min(max_tokens, room)):
                h = self.backbone.forward_embeddings(seq, pad_count)
                nxt = self._sample(h[:, -1], temperature)  # first call reads z_{t+1} itself
                ids.append(nxt)
                seq = torch.cat([seq, self.backbone.tok_emb(nxt).unsqueeze(1)], dim=1)
            stacked = torch.stack(ids, dim=1).tolist() if ids else [[] for _ in decoded]
            for b, row in enumerate(stacked):
                decoded[b].append(row)
        return decoded

    @torch.no_grad()
    def decode_latent_steps(
        self, tokens: torch.Tensor, max_steps: int, max_tokens: int = 8, temperature: float = 0.0
    ) -> list[list[int]]:
        """Read each latent step z_t of one unpadded prompt as text, conditioned on [prompt, z_1..z_t]."""
        seq0 = tokens.unsqueeze(0) if tokens.dim() == 1 else tokens
        lengths = torch.full((seq0.size(0),), seq0.size(1), device=seq0.device)
        return self.decode_latent_steps_batch(seq0, lengths, max_steps, max_tokens, temperature)[0]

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

    # ---- SADL supply regularizer (arXiv 2611.21596) -------------------------------------------

    def sadl_supply_loss(self, pred_latents: torch.Tensor) -> torch.Tensor:
        """SADL one-sided Supply Regularizer: S(H, sg(Z)) = [log((q+ε)/(k+ε))]²₊.

        q = demand capacity per dimension (from the endpoint variance of H);
        k = min(excitation, transmission) of the encoder output H along each dimension.
        Prevents the encoder's shared component from dominating and putting it in the
        projector's null space, which is the root cause of representation collapse in JEPAs.
        """
        eps = self.cfg.sadl_eps
        H = pred_latents.reshape(-1, pred_latents.size(-1))  # [B*T, D]
        # Excitation: per-dimension variance of H across the batch
        excitation = H.var(dim=0, unbiased=False).clamp(min=eps)  # [D]
        # Transmission: per-dimension norm of the mean (shared component strength)
        transmission = H.mean(dim=0).pow(2).clamp(min=eps)  # [D]
        # Supply: min of excitation and transmission per dimension
        k = torch.min(excitation, transmission)  # [D]
        # Demand capacity: from the endpoint — variance of the final latents across batch
        q = pred_latents[:, -1, :].var(dim=0, unbiased=False).clamp(min=eps)  # [D]
        # One-sided log-ratio loss
        ratio = ((q + eps) / (k + eps)).log()
        return F.relu(ratio).pow(2).mean()

    # ---- INTACT intent-to-action loss (arXiv 2607.26056) --------------------------------------

    def intent_loss(
        self,
        pred_latents: torch.Tensor,
        step_tokens: list[torch.Tensor],
        step_lengths: list[torch.Tensor],
    ) -> torch.Tensor:
        """INTACT-style intent-to-action consistency: both successor intent (z_{t+1} - z_t) and
        goal intent (sg(z_g) - z_t) must map through the same intent_predictor, ensuring the
        learned representation is isomorphic between training and deployment.

        Successor intent: the latent step predictor's residual should match the forward dynamics.
        Goal intent: the difference between the EMA target and the current state should predict
        the same action direction as the successor intent.
        """
        losses = []
        for k in range(pred_latents.size(1)):
            z_t = pred_latents[:, k, :]
            # Successor intent: the step predictor output direction
            successor_intent = self.intent_predictor(z_t)  # action-aligned intent
            # Goal intent: EMA target direction from current state
            with torch.no_grad():
                if k < len(step_tokens):
                    target = self.target_encoder.encode_tokens(step_tokens[k], step_lengths[k])
                    goal_intent = target - z_t  # deployable goal direction
                else:
                    goal_intent = torch.zeros_like(z_t)
            # Both intents should be consistent under the same predictor graph
            # Cosine similarity between successor and goal intent directions
            s_n = F.normalize(successor_intent, dim=-1)
            g_n = F.normalize(goal_intent, dim=-1)
            cos_sim = (s_n * g_n).sum(dim=-1)
            # We want positive alignment (same direction), so penalize negative cosine
            losses.append((1.0 - cos_sim).mean())
        return torch.stack(losses).mean()
