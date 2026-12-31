"""Scale-ladder trainer for the tiled core: the model grows by adding tiles; the resident set stays at `resident` tiles."""
from __future__ import annotations

import argparse
import json
import math
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..hardware import detect_hardware
from ..text_data import ByteCorpus, decode
from . import step as S
from .checkpoint import copy_best_core, load_train_state, restore_best_core, save_train_state
from .continual import ContinualConfig, MicroReplayBuffer, wsd_lr
from .delta_pheromone import DeltaPheromoneConfig
from .episodic import EpisodicConfig
from .model import TilesConfig
from .pheromone import PheromoneConfig
from .specialist import mount_specialist_pack, save_specialist_pack, unmount_specialist_pack

WINDOW = 256


def parameters(cfg: TilesConfig) -> int:
    """Trainable parameters: core (embedding, router/PK, norm, optional write/delta heads) plus every tile."""
    d = cfg.d_model
    side = int(math.ceil(math.sqrt(cfg.n_tiles)))
    r_params = (2 * d * cfg.pk_dim + 2 * cfg.pk_dim * side) if cfg.product_key_routing else (d * cfg.n_tiles)
    base = cfg.vocab_size * d + r_params + d + cfg.n_tiles * (3 * d * d + 3 * d * d * cfg.ffn_mult + d)
    o_proj = (cfg.n_tiles * d * d) if cfg.attn_out_proj else 0
    diff_p = (cfg.n_tiles * cfg.n_heads) if cfg.diff_attn else 0
    vel_p = cfg.n_tiles if cfg.wave_velocity else 0
    dw = (d * d + d + 1) if cfg.diff_write else 0
    dp = (4 * d * cfg.delta_rank + d + 1) if cfg.delta_rank > 0 else 0
    return base + o_proj + diff_p + vel_p + dw + dp


def dev_bits(model: S.TiledModel, corpus: ByteCorpus, device: torch.device, windows: int = 32) -> float:
    """Held-out bits per byte on fixed dev windows, with no update (stashes/zeros pheromones for clean strided eval)."""
    saved = None
    if model.pheromone is not None:
        saved = (model.pheromone.batch_size, model.pheromone.field.clone(), model.pheromone.neg_field.clone())
    saved_d = None
    if model.delta_pheromone is not None:
        saved_d = (
            model.delta_pheromone.batch_size,
            model.delta_pheromone.S.detach().clone(),
            model.delta_pheromone.regions.detach().clone(),
            model.delta_pheromone.active_flower.detach().clone(),
        )
    saved_e = None
    if model.episodic_mem is not None:
        saved_e = (
            model.episodic_mem.batch_size,
            model.episodic_mem.mem.detach().clone(),
            model.episodic_mem.scores.detach().clone(),
            model.episodic_mem.valid.detach().clone(),
        )
    try:
        total, count = 0.0, 0
        dev_tail = len(corpus.data) - corpus.dev_start
        win = corpus.window
        if model.episodic_mem is not None and dev_tail >= 2 * win:
            # Score sequential (Win1 -> Win2) pairs from dev tail with WARM episodic memory.
            from .infer import commit_window_fast_state
            n_pairs = min(windows // 2, dev_tail // (2 * win))
            for pi in range(n_pairs):
                base = corpus.dev_start + pi * 2 * win
                w1 = torch.from_numpy(np.asarray(corpus.data[base : base + win], dtype=np.int64)).unsqueeze(0).to(device)
                w2 = torch.from_numpy(np.asarray(corpus.data[base + win : base + 2 * win], dtype=np.int64)).unsqueeze(0).to(device)
                model.episodic_mem.reset(1)
                commit_window_fast_state(model, w1, commit_from=0)
                if getattr(model, "patcher", None) is not None or getattr(model, "deliberation", None) is not None:
                    from .hierarchy import hierarchical_predict
                    logits, _ = hierarchical_predict(model, w2)
                else:
                    logits = S.predict(model, w2)
                total += F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), w2[:, 1:].reshape(-1), reduction="sum").item()
                count += w2[:, 1:].numel()
        else:
            for x in torch.chunk(corpus.dev_windows(windows).to(device), 8):
                if model.pheromone is not None:
                    model.pheromone.reset(x.size(0))
                if model.delta_pheromone is not None:
                    model.delta_pheromone.reset(x.size(0))
                if model.episodic_mem is not None:
                    model.episodic_mem.reset(x.size(0))
                if getattr(model, "patcher", None) is not None or getattr(model, "deliberation", None) is not None:
                    from .hierarchy import hierarchical_predict
                    logits, _ = hierarchical_predict(model, x)
                else:
                    logits = S.predict(model, x)
                total += F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item()
                count += x[:, 1:].numel()
        return total / count / math.log(2)
    finally:
        if saved is not None and model.pheromone is not None:
            bs, f_pos, f_neg = saved
            model.pheromone.reset(bs)
            model.pheromone.field.copy_(f_pos)
            model.pheromone.neg_field.copy_(f_neg)
        if saved_d is not None and model.delta_pheromone is not None:
            bs_d, s_old, reg_old, af_old = saved_d
            model.delta_pheromone.reset(bs_d)
            model.delta_pheromone.S.copy_(s_old)
            model.delta_pheromone.regions.copy_(reg_old)
            model.delta_pheromone.active_flower.copy_(af_old)
        if saved_e is not None and model.episodic_mem is not None:
            bs_e, m_old, sc_old, v_old = saved_e
            model.episodic_mem.reset(bs_e)
            model.episodic_mem.mem.copy_(m_old)
            model.episodic_mem.scores.copy_(sc_old)
            model.episodic_mem.valid.copy_(v_old)


def sample_text(model: S.TiledModel, prompt: bytes = b"Once upon a time", max_new: int = 80, window: int = WINDOW) -> str:
    """Compact greedy inference sample for live per-checkpoint checks (supports flat and Stage 2+3 hierarchy)."""
    if max_new <= 0:
        return ""
    if getattr(model, "patcher", None) is not None or getattr(model, "deliberation", None) is not None:
        from .hierarchy import hierarchical_predict

        dev = model.core.emb.weight.device
        seq = list(prompt)
        with torch.no_grad():
            for _ in range(max_new):
                logits, _ = hierarchical_predict(model, torch.tensor([seq[-window:]], dtype=torch.long, device=dev))
                seq.append(int(logits[0, -1].argmax().item()))
        return decode(seq[len(prompt) :])
    return decode(S.greedy(model, list(prompt), max_new))


def train(cfg: TilesConfig, corpus_path: str, steps: int, batch: int, resident: int, lr: float, seed: int, device: torch.device,
          root: Path, eval_every: int = 250, sample_bytes: int = 160, pheromone_cfg: PheromoneConfig | None = None,
          sequential: bool = False, jepa_weight: float = 0.0, detach_write: bool = False, l2_tiles: int = 0,
          resume: bool = False, delta_cfg: DeltaPheromoneConfig | None = None, delta_contrastive: float = 0.0,
          packed_slab: bool = False, quantized_adam: bool = False, continual_cfg: ContinualConfig | None = None,
          mount_pack: Path | None = None, freeze_base: bool = True, grad_clip: float = 1.0,
          stage2_patches: int = 0, stage3_delib: int = 0, save_every: int = 100,
          target_loss_weight: float = 1.0, contrastive_quads_path: str | None = None,
          wave_boost: float = 0.0, cautious_diff_adam: bool = False, stale_diff_adam: bool = False,
          episodic_cfg: EpisodicConfig | None = None, tile_opt: str = "adam",
          ouro_delib: bool = False, ouro_beta: float = 0.05, window: int = WINDOW,
          hnet_patcher: bool = False, hnet_ratio: float = 4.0, hnet_ratio_weight: float = 0.03,
          max_patch_bytes: int = 8) -> dict:
    """Runs `steps` next-byte steps on random or sequential windows; returns held-out loss over time and paging counts."""
    streams = batch if sequential else 1
    c_cfg = continual_cfg or ContinualConfig()
    if resume and (root / "core.pt").exists():
        model = S.load(root, capacity=resident, l2_tiles=l2_tiles, packed_slab=packed_slab)
        model.lr = lr
        model.jepa_weight = jepa_weight
        model.detach_write = detach_write
        model.delta_contrastive = delta_contrastive
        model.quantized_adam = quantized_adam
        model.core_lr_scale = c_cfg.core_lr_scale
        for name in list(model.core_adam.get("names", [])):
            if name in model.core_adam:
                m_t, v_t = model.core_adam[name]
                model.core_adam[name] = (
                    (m_t[0].to(device), m_t[1].to(device) if isinstance(m_t[1], torch.Tensor) else m_t[1]) if isinstance(m_t, tuple) else m_t.to(device),
                    (v_t[0].to(device), v_t[1].to(device) if isinstance(v_t[1], torch.Tensor) else v_t[1]) if isinstance(v_t, tuple) else v_t.to(device),
                )
        if episodic_cfg is not None and model.episodic_mem is None:
            from dataclasses import replace
            from .episodic import EpisodicMemoryBank
            model.cfg = replace(model.cfg, episodic_slots=episodic_cfg.slots)
            model.episodic_mem = EpisodicMemoryBank(model.cfg.waves, model.cfg.d_model, episodic_cfg, batch_size=streams)
    else:
        model = S.build(cfg, root, resident, seed, pheromone_cfg=pheromone_cfg, jepa_weight=jepa_weight,
                        pheromone_streams=streams, detach_write=detach_write, l2_tiles=l2_tiles,
                        delta_cfg=delta_cfg, delta_contrastive=delta_contrastive, packed_slab=packed_slab,
                        quantized_adam=quantized_adam, core_lr_scale=c_cfg.core_lr_scale,
                        episodic_cfg=episodic_cfg)
    model.grad_clip = grad_clip
    model.target_loss_weight = target_loss_weight
    model.wave_boost = wave_boost
    model.cautious_diff_adam = cautious_diff_adam
    model.stale_diff_adam = stale_diff_adam
    model.tile_opt = tile_opt
    model.core.to(device)
    model.cache.device = device
    if model.pheromone is not None:
        model.pheromone.to(device)
    if model.delta_pheromone is not None:
        model.delta_pheromone.to(device)
    if model.episodic_mem is not None:
        model.episodic_mem.to(device)
    if (stage2_patches > 0 or stage3_delib > 0) and getattr(model, "patcher", None) is None and getattr(model, "deliberation", None) is None:
        from .deliberate import DeliberationConfig
        from .hierarchy import attach_hierarchy
        from .patcher import PatcherConfig

        p_h = PatcherConfig(
            vocab_size=cfg.vocab_size, d_model=cfg.d_model, entropy_threshold=1.8,
            max_patch_bytes=max_patch_bytes, fixed_patches=stage2_patches,
            hnet_mode=hnet_patcher, target_ratio=hnet_ratio, ratio_loss_weight=hnet_ratio_weight,
        ) if stage2_patches > 0 else None
        d_h = DeliberationConfig(
            d_model=cfg.d_model, max_steps=stage3_delib, mean_train_steps=max(1.5, stage3_delib - 0.5),
            kl_threshold=0.05, ouro_mode=ouro_delib, ouro_beta=ouro_beta,
        ) if stage3_delib > 0 else None
        attach_hierarchy(model, patcher_cfg=p_h, delib_cfg=d_h, device=device)
    if mount_pack is not None:
        mount_specialist_pack(model, mount_pack, freeze_base=freeze_base)
    corpus = ByteCorpus.from_path(corpus_path, window, 0.02)
    quads = np.load(contrastive_quads_path, mmap_mode="r") if (contrastive_quads_path and batch >= 4) else None
    rng = np.random.default_rng(seed)
    replay = MicroReplayBuffer(c_cfg.replay_capacity, seed=seed) if c_cfg.replay_capacity > 0 else None
    ep_span = 2 * window
    if sequential and (corpus.dev_start - window) >= batch * ep_span:
        seq_limit = ((corpus.dev_start - window) // ep_span) * ep_span
        stride = max(ep_span, ((corpus.dev_start - window) // max(batch, 1) // ep_span) * ep_span)
    else:
        seq_limit = corpus.dev_start - window
        stride = max(1, (corpus.dev_start - window) // max(batch, 1))
    offsets = np.arange(batch, dtype=np.int64) * stride
    train_state = load_train_state(root) if (resume and (root / "train_state.pt").exists()) else None
    started, step_seconds = time.monotonic(), []
    if train_state is not None:
        start_step = int(train_state["global_step"]) + 1
        best_bpb: float | None = train_state["best_bpb"]
        lr_damp = float(train_state["lr_damp"])
        skipped_steps = int(train_state["skipped_steps"])
        rollbacks = int(train_state["rollbacks"])
        curve = list(train_state["curve"])
        offsets = np.asarray(train_state["offsets"], dtype=np.int64)
        rng.bit_generator.state = train_state["np_rng_state"]
        torch.set_rng_state(train_state["torch_rng_state"])
        if replay is not None and train_state.get("replay_state") is not None:
            replay.load_state_dict(train_state["replay_state"])
    else:
        start_step = 1
        torch.manual_seed(seed)
        curve, skipped_steps, rollbacks = [], 0, 0
        best_bpb = dev_bits(model, corpus, device) if (resume and (root / "core.pt").exists()) else None
        lr_damp = 1.0

    def _flush_state(step_idx: int, save_model_now: bool = True, mark_best: bool = False) -> None:
        if save_model_now and mount_pack is None:
            model.save(root)
            if mark_best:
                copy_best_core(root)
        save_train_state(root, {
            "global_step": step_idx, "best_bpb": best_bpb, "lr_damp": lr_damp,
            "skipped_steps": skipped_steps, "rollbacks": rollbacks, "curve": curve,
            "offsets": offsets, "np_rng_state": rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
            "replay_state": replay.state_dict() if replay is not None else None,
        })

    stop_requested = False
    def _handle_stop(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_sigterm = prev_sigint = None
    try:
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_stop)
        prev_sigint = signal.signal(signal.SIGINT, _handle_stop)
    except ValueError:
        prev_sigterm = prev_sigint = None

    try:
        for index in range(start_step, steps + 1):
            tick = time.monotonic()
            model.lr = wsd_lr(lr * lr_damp, index, c_cfg)
            if quads is not None and batch >= 4:
                q_idx = int(rng.integers(0, quads.shape[0]))
                q_rows = np.asarray(quads[q_idx], dtype=np.int64)
                if batch > 4:
                    bg_rows = np.asarray(corpus.sample_batch(rng, batch - 4), dtype=np.int64)
                    batch_tokens = torch.from_numpy(np.concatenate([q_rows, bg_rows], axis=0)).to(device)
                else:
                    batch_tokens = torch.from_numpy(q_rows).to(device)
            elif sequential:
                rows = [corpus.data[o : o + window] for o in offsets]
                batch_tokens = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
                offsets = (offsets + window) % seq_limit
            else:
                batch_tokens = torch.from_numpy(np.asarray(corpus.sample_batch(rng, batch))).to(device)
            if replay is not None:
                batch_tokens = replay.mix(batch_tokens, c_cfg.replay_ratio)
            metrics = model.step(batch_tokens, surprise_threshold_bpb=c_cfg.surprise_threshold_bpb)
            if metrics.get("skipped"):
                skipped_steps += 1
            elif replay is not None:
                replay.add(batch_tokens)
            step_seconds.append(time.monotonic() - tick)
            saved_this_step = False
            if index % eval_every == 0 or index == steps:
                cur_bpb = dev_bits(model, corpus, device)
                is_spike = math.isnan(cur_bpb) or (best_bpb is not None and cur_bpb > best_bpb * 1.25)
                if is_spike and mount_pack is None and ((root / "best_core.pt").exists() or (root / "core.pt").exists()):
                    rollbacks += 1
                    lr_damp *= 0.5
                    print(f"[spike-guard] step {index}: dev_bpb={cur_bpb:.4f} > 1.25 * best ({best_bpb:.4f}); rolling back & halving lr", flush=True)
                    restore_best_core(root)
                    model = S.load(root, capacity=resident, l2_tiles=l2_tiles, packed_slab=packed_slab)
                    model.grad_clip = grad_clip
                    model.target_loss_weight = target_loss_weight
                    model.wave_boost = wave_boost
                    model.cautious_diff_adam = cautious_diff_adam
                    model.stale_diff_adam = stale_diff_adam
                    model.tile_opt = tile_opt
                    model.quantized_adam = quantized_adam
                    model.core_lr_scale = c_cfg.core_lr_scale
                    model.core.to(device)
                    model.cache.device = device
                    if getattr(model, "patcher", None) is not None:
                        model.patcher.to(device)
                    if getattr(model, "deliberation", None) is not None:
                        model.deliberation.to(device)
                    if model.pheromone is not None:
                        model.pheromone.to(device)
                    if model.delta_pheromone is not None:
                        model.delta_pheromone.to(device)
                    cur_bpb = dev_bits(model, corpus, device)
                else:
                    improved = best_bpb is None or cur_bpb <= best_bpb
                    if improved:
                        best_bpb = cur_bpb
                    if mount_pack is not None:
                        save_specialist_pack(model, mount_pack)
                        if not freeze_base:
                            unmount_specialist_pack(model, save=False)
                            model.save(root)
                            mount_specialist_pack(model, mount_pack, freeze_base=False)
                    elif improved:
                        model.save(root)
                        copy_best_core(root)
                        saved_this_step = True
                ckpt_sample = sample_text(model, b"Once upon a time", min(sample_bytes, 80), window=window) if sample_bytes > 0 else None
                curve.append({"step": index, "dev_bpb": round(cur_bpb, 4), "seconds": round(time.monotonic() - started, 1),
                            "mean_step_seconds": round(float(np.mean(step_seconds[-eval_every:])), 2), "lr": round(model.lr, 7),
                            "skipped_steps": skipped_steps, "rollbacks": rollbacks, "sample": ckpt_sample})
                print(f"step {index}/{steps} dev_bpb={curve[-1]['dev_bpb']:.4f} lr={model.lr:.2e} skipped={skipped_steps} rb={rollbacks} elapsed={curve[-1]['seconds']}s", flush=True)
                if ckpt_sample is not None:
                    print(f"  [sample@{index}] {ckpt_sample!r}", flush=True)
            if stop_requested or (save_every > 0 and index % save_every == 0) or index == steps:
                _flush_state(index, save_model_now=not saved_this_step)
                if stop_requested:
                    print(f"[signal] graceful flush at step {index}/{steps}; exiting cleanly", flush=True)
                    break
    finally:
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        if prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
    if mount_pack is not None:
        save_specialist_pack(model, mount_pack)
    elif best_bpb is None and not (root / "core.pt").exists():
        model.save(root)
    return {"curve": curve, "best_dev_bpb": round(best_bpb, 4) if best_bpb is not None else None,
            "rollbacks": rollbacks, "parameters": parameters(model.cfg), "peak_resident_tiles": model.cache.peak_resident,
            "resident_bytes_before_save": model.cache.resident_bytes(), "pages_read": model.cache.store.reads if model.cache.store else 0,
            "pages_written": model.cache.store.writes if model.cache.store else 0,
            "skipped_steps": skipped_steps,
            "mean_step_seconds": round(float(np.mean(step_seconds)), 3) if step_seconds else 0.0,
            "sample": sample_text(model, b"Once upon a time", sample_bytes, window=window) if sample_bytes > 0 else None}


def main() -> None:
    """Entry point: python -m honey_world.tiles.train --corpus PATH --steps N --tiles K --resident R --out NAME"""
    p = argparse.ArgumentParser(description="Tiled-core scale ladder.")
    p.add_argument("--corpus", required=True)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--out", default="tiles-smoke")
    p.add_argument("--tiles", type=int, default=5)
    p.add_argument("--d-model", type=int, default=256, help="Model hidden dimension (e.g. 128 for fast CPU edge, 256 for GPU).")
    p.add_argument("--ffn-mult", type=int, default=4, help="Tile SwiGLU FFN expansion multiplier.")
    p.add_argument("--grad-clip", type=float, default=0.0, help="Per-tile and Core L2 gradient clipping norm (0=disabled, 1.0 recommended for continual).")
    p.add_argument("--resident", type=int, default=2)
    p.add_argument("--visits", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="auto", help="Compute device: auto, cuda, mps, or cpu.")
    p.add_argument("--auto-hw", action="store_true", help="Auto-scale batch, resident, and l2-tiles to local RAM/VRAM.")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=100, help="Flush atomic model + train_state.pt every N steps.")
    p.add_argument("--sample-bytes", type=int, default=160)  # 0 skips the sample; each generated byte pages every tile
    p.add_argument("--pheromone", action="store_true", help="Enable ant-colony stigmergic pheromone context.")
    p.add_argument("--pheromone-decay", type=float, default=0.10)
    p.add_argument("--pheromone-deposit", type=float, default=0.25)
    p.add_argument("--pheromone-bias", type=float, default=0.50)
    p.add_argument("--sequential", action="store_true", help="Advance batch streams sequentially by WINDOW bytes per step.")
    p.add_argument("--jepa-weight", type=float, default=0.0, help="Weight of StepJEPA pheromone-to-next-window latent loss.")
    p.add_argument("--heads", type=int, default=1, help="Number of attention heads per tile.")
    p.add_argument("--alibi", action="store_true", help="Enable parameter-free ALiBi linear positional distance bias (Press et al., 2022).")
    p.add_argument("--attn-out-proj", action="store_true", help="Enable cross-head attention output projection (Arm V7-A).")
    p.add_argument("--qk-norm", action="store_true", help="Enable per-head QK-RMSNorm before RoPE and dot-product scoring (Arm V7-A).")
    p.add_argument("--pos-mode", choices=["", "none", "alibi", "rope", "hybrid_rope_nope"], default="", help="Positional encoding mode (Arm V7-B).")
    p.add_argument("--diff-attn", action="store_true", help="Enable Differential Attention per-head subtraction (Arm V7-F1).")
    p.add_argument("--wave-velocity", action="store_true", help="Enable wave-velocity query conditioning (Arm V7-F2).")
    p.add_argument("--wave-boost", type=float, default=0.0, help="Wave-local residual-boosting & orthogonality activation signal weight (Arm V7-F3).")
    p.add_argument("--diff-route-vel", action="store_true", help="Enable velocity-delta & surprise-gain differential routing (Arm V7-F4).")
    p.add_argument("--cautious-diff-adam", action="store_true", help="Enable 0-byte cautious Nesterov-difference AdamW (Arm V7-F5).")
    p.add_argument("--stale-diff-adam", action="store_true", help="Enable paging staleness-differential momentum decay (Arm V7-F6).")
    p.add_argument("--waves", type=int, default=1, help="Number of sequential disjoint tile-streaming waves (Arm P1).")
    p.add_argument("--pre-norm", action="store_true", help="Apply parameter-free pre-attention/router RMSNorm.")
    p.add_argument("--residual-scale", type=float, default=None, help="Per-wave residual multiplier (defaults to 1/waves).")
    p.add_argument("--diff-write", action="store_true", help="Enable Arm P3 1-step differentiable cross-window pheromone write gate.")
    p.add_argument("--detach-write", action="store_true", help="Control C3: keep write_proj/write_gate params but detach cross-window grad.")
    p.add_argument("--chunk-size", type=int, default=0, help="Arm P4: causal lookback chunk size for routing (0=per-byte).")
    p.add_argument("--max-active-tiles", type=int, default=0, help="Arm P4: batch-level active tile cap per wave (0=uncapped).")
    p.add_argument("--l2-tiles", type=int, default=0, help="Arm P4: Host-RAM L2 LRU tile cache capacity (0=disk only).")
    p.add_argument("--resume", action="store_true", help="Resume/continue training from existing `work/runs/<out>/pages/core.pt`.")
    p.add_argument("--delta-rank", type=int, default=0, help="Arm P2: Delta-Rule fast-weight matrix pheromone rank (e.g. 32).")
    p.add_argument("--delta-decay", type=float, default=0.05)
    p.add_argument("--delta-alpha", type=float, default=0.20)
    p.add_argument("--delta-contrastive", type=float, default=0.0, help="Shuffled-stream contrastive margin weight for Delta-Rule S.")
    p.add_argument("--sparse-write-topk", type=int, default=0, help="Stage 1 B1 fix: write only top-k highest-salience tokens per stream/window.")
    p.add_argument("--flower-regions", type=int, default=1, help="Stage 1 D1 fix: isolated DeltaPheromoneField regions per flower family.")
    p.add_argument("--diff-route", action="store_true", help="Enable differentiable unbiased Top-K tile affinity gating.")
    p.add_argument("--aux-free-balance", action="store_true", help="Enable DeepSeek-V3 auxiliary-loss-free dynamic router_bias balancing.")
    p.add_argument("--bias-lr", type=float, default=1e-3, help="Out-of-autograd step size for dynamic router_bias load balancing.")
    p.add_argument("--delta-householder", action="store_true", help="Enable sequential contractive Householder fast-weight updates.")
    p.add_argument("--surprise-momentum", type=float, default=0.0, help="Titans causal exponential momentum on token surprise before top-k.")
    p.add_argument("--reset-on-doc-end", action="store_true", help="Reset stream fast-weight matrix S[b] across DOC_END (0x03) boundaries.")
    p.add_argument("--product-key-routing", action="store_true", help="Use O(sqrt(N)) Product-Key routing for large tile pools.")
    p.add_argument("--pk-dim", type=int, default=64, help="Sub-key projection dimension for Product-Key routing.")
    p.add_argument("--sliding-window", type=int, default=0, help="Sliding-window attention span (0=full causal).")
    p.add_argument("--hybrid-linear-ratio", type=int, default=0, help="Hybrid N:1 linear-to-full attention ratio (e.g., 3 for 3:1).")
    p.add_argument("--quantized-adam", action="store_true", help="Quantize per-tile Adam moments to INT8 (~4x smaller optimizer state).")
    p.add_argument("--slab-bits", type=int, choices=[0, 4, 8], default=0, help="Disk slab weight precision (0=FP32, 8=INT8, 4=INT4 packed, Arm V8-O2).")
    p.add_argument("--tile-opt", choices=["adam", "muon", "muon8"], default="adam", help="Per-tile optimizer (adam, muon, or 8-bit paged muon8, Arm V8-O1).")
    p.add_argument("--packed-slab", action="store_true", help="Use contiguous PackedSlabStore (tiles.slab) for sequential NVMe I/O.")
    p.add_argument("--wsd-warmup", type=int, default=0, help="WSD continual LR warmup steps.")
    p.add_argument("--wsd-stable", type=int, default=0, help="WSD continual LR stable steps.")
    p.add_argument("--wsd-decay", type=int, default=0, help="WSD continual LR cosine-decay steps.")
    p.add_argument("--surprise-threshold", type=float, default=0.0, help="Skip backward/paging when forward bpb < threshold.")
    p.add_argument("--replay-capacity", type=int, default=0, help="Micro-replay reservoir size (windows) for continual pretraining.")
    p.add_argument("--replay-ratio", type=float, default=0.25, help="Fraction of batch replaced by micro-replay windows.")
    p.add_argument("--core-lr-scale", type=float, default=1.0, help="LR multiplier for Core trunk (0.0 freezes core, 0.01 slow-clocks).")
    p.add_argument("--mount-pack", type=Path, default=None, help="Mount a Specialist Tile Pack directory for training/eval.")
    p.add_argument("--no-freeze-base", action="store_true", help="Allow base tiles & Core to update while a specialist pack is mounted.")
    p.add_argument("--stage2-patches", type=int, default=0, help="Attach Stage-2 EntropyBytePatcher with P fixed patches (e.g. 64).")
    p.add_argument("--window", type=int, default=WINDOW, help="Training/eval byte window size (default 256; e.g. 1024 for H-Net 4x context).")
    p.add_argument("--hnet-patcher", action="store_true", help="Use H-Net differentiable cosine-similarity dynamic chunking (Arm V8-C1).")
    p.add_argument("--hnet-ratio", type=float, default=4.0, help="H-Net target compression ratio (bytes/patch).")
    p.add_argument("--hnet-ratio-weight", type=float, default=0.03, help="H-Net load-balancing compression loss weight.")
    p.add_argument("--max-patch-bytes", type=int, default=8, help="Max byte span per dynamic patch.")
    p.add_argument("--stage3-delib", type=int, default=0, help="Attach Stage-3 Huginn DeliberationController with max_steps (e.g. 3).")
    p.add_argument("--ouro-delib", action="store_true", help="Enable Ouro entropy-regularized looped latent waves (Arm V8-D1).")
    p.add_argument("--ouro-beta", type=float, default=0.05, help="Ouro exit-distribution entropy regularization weight.")
    p.add_argument("--target-loss-weight", type=float, default=1.0, help="Loss weight multiplier on answer/trace target spans (Arm V7-D).")
    p.add_argument("--contrastive-quads", type=str, default=None, help="Path to contrastive_quads.npy [N, 4, 256] for 4-view micro-batching (Arm V7-D).")
    p.add_argument("--episodic-slots", type=int, default=0, help="Titans-MAC bounded per-wave episodic K/V slots (Arm V8-M1c).")
    p.add_argument("--episodic-write", type=int, default=48, help="Max salient tokens written per window into episodic bank.")
    p.add_argument("--episodic-momentum", type=float, default=0.0, help="Causal surprise momentum eta for contiguous Titans-MAC entity writes (Arm V9-C2).")
    args = p.parse_args()
    hw = detect_hardware(preferred_device=args.device, n_tiles=args.tiles)
    resolved_device = hw.device
    if args.auto_hw:
        args.batch = hw.recommended_batch
        args.resident = hw.recommended_resident
        args.l2_tiles = hw.recommended_l2_tiles
        print(f"[auto-hw] device={resolved_device} batch={args.batch} resident={args.resident} l2_tiles={args.l2_tiles}", flush=True)
    res_scale = args.residual_scale if args.residual_scale is not None else (1.0 / max(args.waves, 1))
    use_pre_norm = args.pre_norm or (args.waves > 1)
    bank = args.tiles // args.waves
    cfg = TilesConfig(
        d_model=args.d_model, ffn_mult=args.ffn_mult,
        n_tiles=args.tiles, visits=min(args.visits, bank), n_heads=args.heads, alibi=args.alibi,
        waves=args.waves, pre_norm=use_pre_norm, residual_scale=res_scale, diff_write=args.diff_write,
        chunk_size=args.chunk_size, max_active_tiles=args.max_active_tiles, delta_rank=args.delta_rank,
        diff_route=args.diff_route, aux_free_balance=args.aux_free_balance, bias_lr=args.bias_lr,
        product_key_routing=args.product_key_routing, pk_dim=args.pk_dim,
        sliding_window=args.sliding_window, hybrid_linear_ratio=args.hybrid_linear_ratio,
        attn_out_proj=args.attn_out_proj, qk_norm=args.qk_norm, pos_mode=args.pos_mode,
        diff_attn=args.diff_attn, wave_velocity=args.wave_velocity, diff_route_vel=args.diff_route_vel,
        episodic_slots=args.episodic_slots, slab_bits=args.slab_bits,
    )
    p_cfg = PheromoneConfig(args.pheromone_decay, args.pheromone_deposit, args.pheromone_bias) if args.pheromone else None
    ep_cfg = EpisodicConfig(
        slots=args.episodic_slots, write_per_window=args.episodic_write, reset_on_doc_end=args.reset_on_doc_end,
        momentum=args.episodic_momentum,
    ) if args.episodic_slots > 0 else None
    d_cfg = (DeltaPheromoneConfig(
        args.delta_rank, args.delta_decay, args.delta_alpha,
        sparse_topk=args.sparse_write_topk, flower_regions=args.flower_regions,
        householder=args.delta_householder, surprise_momentum=args.surprise_momentum,
        reset_on_doc_end=args.reset_on_doc_end,
    ) if args.delta_rank > 0 else None)
    c_cfg = ContinualConfig(
        wsd_warmup=args.wsd_warmup, wsd_stable=args.wsd_stable, wsd_decay=args.wsd_decay,
        surprise_threshold_bpb=args.surprise_threshold, replay_capacity=args.replay_capacity,
        replay_ratio=args.replay_ratio, core_lr_scale=args.core_lr_scale,
    )
    root = Path("work/runs") / args.out
    report = train(cfg, args.corpus, args.steps, args.batch, args.resident, args.lr, args.seed, torch.device(resolved_device), root / "pages", args.eval_every,
                   args.sample_bytes, pheromone_cfg=p_cfg, sequential=args.sequential, jepa_weight=args.jepa_weight,
                   detach_write=args.detach_write, l2_tiles=args.l2_tiles, resume=args.resume, delta_cfg=d_cfg,
                   delta_contrastive=args.delta_contrastive, packed_slab=args.packed_slab,
                   quantized_adam=args.quantized_adam, continual_cfg=c_cfg,
                   mount_pack=args.mount_pack, freeze_base=not args.no_freeze_base, grad_clip=args.grad_clip,
                   stage2_patches=args.stage2_patches, stage3_delib=args.stage3_delib, save_every=args.save_every,
                   target_loss_weight=args.target_loss_weight, contrastive_quads_path=args.contrastive_quads,
                   wave_boost=args.wave_boost, cautious_diff_adam=args.cautious_diff_adam,
                   stale_diff_adam=args.stale_diff_adam, episodic_cfg=ep_cfg, tile_opt=args.tile_opt,
                   ouro_delib=args.ouro_delib, ouro_beta=args.ouro_beta, window=args.window,
                   hnet_patcher=args.hnet_patcher, hnet_ratio=args.hnet_ratio,
                   hnet_ratio_weight=args.hnet_ratio_weight, max_patch_bytes=args.max_patch_bytes)
    root.mkdir(parents=True, exist_ok=True)
    (root / "report.json").write_text(json.dumps({"config": vars(cfg), "resident": args.resident, "steps": args.steps, "batch": args.batch,
                                                  "device": resolved_device, "sequential": args.sequential, "jepa_weight": args.jepa_weight,
                                                  "tile_opt": args.tile_opt, "ouro_delib": args.ouro_delib, "ouro_beta": args.ouro_beta,
                                                  "window": args.window, "hnet_patcher": args.hnet_patcher, "hnet_ratio": args.hnet_ratio,
                                                  "slab_bits": args.slab_bits,
                                                  "pheromone": vars(p_cfg) if p_cfg else None,
                                                  "delta_pheromone": vars(d_cfg) if d_cfg else None,
                                                  "continual": vars(c_cfg), **report}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
