"""Titans-MAC Episodic Context Bank: bounded O(M) surprise-gated per-wave K/V memory with DOC_END reset.

Generalizes the single-slot `pheromone` context prepend in `Tile.forward` to an M-slot episodic bank
stored per wave (`mem [W, B, M, D]`) with 0 ALiBi distance penalty so any sparse tile's trained
induction heads (`q, k, v`) can retrieve salient facts across arbitrarily many evicted windows.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

DOC_END = 3


@dataclass(frozen=True)
class EpisodicConfig:
    slots: int = 48
    write_per_window: int = 48
    decay: float = 0.95
    reset_on_doc_end: bool = True
    momentum: float = 0.0


class EpisodicMemoryBank:
    """Bounded per-wave, per-stream episodic state bank `mem[W, B, M, D]` (no cross-stream leakage)."""

    def __init__(self, n_waves: int, d_model: int, cfg: EpisodicConfig | None = None,
                 device: torch.device | None = None, batch_size: int = 1) -> None:
        self.cfg = cfg or EpisodicConfig()
        self.n_waves = n_waves
        self.d_model = d_model
        self.slots = max(1, int(self.cfg.slots))
        self.batch_size = max(1, int(batch_size))
        self.mem = torch.zeros(n_waves, self.batch_size, self.slots, d_model, device=device)
        self.scores = torch.full((n_waves, self.batch_size, self.slots), -1e9, device=device)
        self.valid = torch.zeros(n_waves, self.batch_size, self.slots, dtype=torch.bool, device=device)

    def to(self, device: torch.device) -> EpisodicMemoryBank:
        self.mem = self.mem.to(device)
        self.scores = self.scores.to(device)
        self.valid = self.valid.to(device)
        return self

    def reset(self, batch_size: int | None = None) -> None:
        b = max(1, int(batch_size)) if batch_size is not None else self.batch_size
        dev = self.mem.device
        self.batch_size = b
        self.mem = torch.zeros(self.n_waves, b, self.slots, self.d_model, device=dev)
        self.scores = torch.full((self.n_waves, b, self.slots), -1e9, device=dev)
        self.valid = torch.zeros(self.n_waves, b, self.slots, dtype=torch.bool, device=dev)

    def _align_batch(self, batch_size: int, device: torch.device) -> None:
        if self.mem.device != device:
            self.to(device)
        if self.batch_size != batch_size:
            self.reset(batch_size)

    def wave_context(self, wave: int, device: torch.device, batch_size: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return `(mem_w [B, M, D], valid_w [B, M])` if any slot is valid for `wave`, else None."""
        if self.mem.device != device:
            self.to(device)
        if self.batch_size != batch_size:
            return None
        v = self.valid[wave]
        if not bool(v.any().item()):
            return None
        return self.mem[wave].detach(), v

    @torch.no_grad()
    def update(self, wave_states: list[torch.Tensor], salience: torch.Tensor, tokens: torch.Tensor,
               commit_from: int = 0) -> None:
        """Write top-`write_per_window` salient states per wave/stream into bounded `M`-slot banks."""
        if not wave_states:
            return
        b, t = tokens.shape
        dev = wave_states[0].device
        self._align_batch(b, dev)
        sal = salience.detach().reshape(b, t).to(dev)
        k_cap = min(max(1, int(self.cfg.write_per_window)), self.slots)
        n_w = min(self.n_waves, len(wave_states))
        decay = float(self.cfg.decay)
        for bi in range(b):
            tok_row = tokens[bi]
            has_eos = self.cfg.reset_on_doc_end and bool((tok_row == DOC_END).any().item())
            start = commit_from
            if has_eos:
                last_eos = int((tok_row == DOC_END).nonzero(as_tuple=True)[0][-1].item())
                start = max(start, last_eos + 1)
            cand_len = max(0, t - start)
            if cand_len > 0:
                k_take = min(k_cap, cand_len)
                seg = sal[bi, start:t]
                eta = float(self.cfg.momentum)
                if eta > 0.0:
                    # Strictly causal surprise momentum u[t] = eta * u[t-1] + sal[t] (reset at `start` past DOC_END).
                    u_vals = []
                    u_cur = torch.zeros((), dtype=seg.dtype, device=dev)
                    for idx in range(cand_len):
                        u_cur = eta * u_cur + seg[idx]
                        u_vals.append(u_cur)
                    prio = torch.stack(u_vals)
                else:
                    prio = seg
                local_keep = prio.topk(k_take).indices.sort().values
                pos_keep = local_keep + start
                new_sc = prio[local_keep]
            else:
                pos_keep = None
                new_sc = None
            for w in range(n_w):
                if has_eos:
                    self.mem[w, bi].zero_()
                    self.scores[w, bi].fill_(-1e9)
                    self.valid[w, bi].zero_()
                else:
                    self.scores[w, bi] = torch.where(self.valid[w, bi], self.scores[w, bi] * decay, self.scores[w, bi])
                if pos_keep is None or new_sc is None:
                    continue
                new_mem = wave_states[w][bi, pos_keep].detach()
                old_v = self.valid[w, bi]
                if bool(old_v.any().item()) and not has_eos:
                    cand_m = torch.cat([self.mem[w, bi, old_v], new_mem], dim=0)
                    cand_s = torch.cat([self.scores[w, bi, old_v], new_sc], dim=0)
                else:
                    cand_m, cand_s = new_mem, new_sc
                keep_n = min(self.slots, cand_m.size(0))
                top_idx = cand_s.topk(keep_n).indices.sort().values
                self.mem[w, bi].zero_()
                self.scores[w, bi].fill_(-1e9)
                self.valid[w, bi].zero_()
                self.mem[w, bi, :keep_n].copy_(cand_m[top_idx])
                self.scores[w, bi, :keep_n].copy_(cand_s[top_idx])
                self.valid[w, bi, :keep_n] = True
