"""Stage 2 + Stage 3 integration seam: wires EntropyBytePatcher & DeliberationController into TiledModel."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from .deliberate import DeliberationConfig, DeliberationController
from .infer import sum_tiles
from .patcher import EntropyBytePatcher, PatcherConfig

if TYPE_CHECKING:
    from .step import TiledModel


def attach_hierarchy(
    model: TiledModel,
    patcher_cfg: PatcherConfig | None = None,
    delib_cfg: DeliberationConfig | None = None,
    device: torch.device | None = None,
) -> None:
    """Attach optional Stage-2 `EntropyBytePatcher` and/or Stage-3 `DeliberationController` to `model`."""
    dev = device or model.core.emb.weight.device
    model.patcher = EntropyBytePatcher(patcher_cfg).to(dev) if patcher_cfg is not None else None
    model.deliberation = DeliberationController(delib_cfg).to(dev) if delib_cfg is not None else None
    if model.patcher is not None or model.deliberation is not None:
        params: list[torch.Tensor] = []
        if model.patcher is not None:
            params.extend(model.patcher.parameters())
        if model.deliberation is not None:
            params.extend(model.deliberation.parameters())
        model.hierarchy_opt = torch.optim.AdamW(params, lr=model.lr, weight_decay=model.weight_decay)


def hierarchical_predict(model: TiledModel, tokens: torch.Tensor, halt_mode: str = "kl") -> tuple[torch.Tensor, int]:
    """Run Stage-2 patched forward and/or Stage-3 Huginn latent deliberation through paged tiles."""
    patcher: EntropyBytePatcher | None = getattr(model, "patcher", None)
    delib: DeliberationController | None = getattr(model, "deliberation", None)
    boundaries = None
    if patcher is not None:
        u0, boundaries = patcher.encode_patches(tokens)
        grid_toks = tokens[:, : u0.size(1)]
    else:
        u0 = model.core.emb(tokens)
        grid_toks = tokens

    scale = model.cfg.residual_scale

    def wave_block(z_in: torch.Tensor) -> torch.Tensor:
        u = z_in
        for w in range(model.cfg.waves):
            delta = sum_tiles(model, u, grid_toks, wave=w)
            u = u + scale * delta.view_as(u)
        return u - z_in

    def readout(z_lat: torch.Tensor) -> torch.Tensor:
        if patcher is not None and boundaries is not None:
            return patcher.decode_bytes(tokens, z_lat, boundaries)
        return model.core.logits(z_lat)

    if delib is not None:
        _, logits, steps_taken = delib.rollout(u0, wave_block, readout, min_steps=2, halt_mode=halt_mode)
        return logits, steps_taken
    return readout(u0 + wave_block(u0)), 1


def hierarchical_step(model: TiledModel, tokens: torch.Tensor, aux_weight: float = 0.2) -> dict:
    """End-to-end training step with Stage-2 byte patcher and/or Stage-3 Huginn deliberation on `TiledModel`."""
    patcher: EntropyBytePatcher | None = getattr(model, "patcher", None)
    delib: DeliberationController | None = getattr(model, "deliberation", None)
    opt: torch.optim.Optimizer | None = getattr(model, "hierarchy_opt", None)
    if opt is not None:
        opt.zero_grad(set_to_none=True)

    boundaries = None
    aux_loss = torch.zeros((), device=tokens.device)
    if patcher is not None:
        boundaries = patcher.patch_boundaries(tokens)
        x_emb = patcher.emb(tokens)
        u0, _ = patcher.encode_from_embeddings(x_emb, boundaries)
        aux_loss = patcher.aux_entropy_loss(tokens)
        grid_toks = tokens[:, : u0.size(1)]
    else:
        u0 = model.core.emb(tokens)
        grid_toks = tokens

    scale = model.cfg.residual_scale
    steps_taken = delib.sample_train_depth() if delib is not None else 1

    def wave_block(z_in: torch.Tensor) -> torch.Tensor:
        u = z_in
        for w in range(model.cfg.waves):
            dw = sum_tiles(model, u, grid_toks, wave=w)
            u = u + scale * dw.view_as(u)
        return u - z_in

    def readout(z_lat: torch.Tensor) -> torch.Tensor:
        if patcher is not None and boundaries is not None:
            return patcher.decode_bytes(x_emb, z_lat, boundaries)
        return model.core.logits(z_lat)

    if delib is not None:
        _, logits, _ = delib.rollout(u0, wave_block, readout, fixed_steps=steps_taken)
    else:
        logits = readout(u0 + wave_block(u0))

    ce_loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1))
    total = ce_loss + aux_weight * aux_loss
    total.backward()
    if opt is not None:
        opt.step()
    return {
        "loss": float(ce_loss.detach()),
        "aux_entropy_loss": float(aux_loss.detach()),
        "delib_steps": steps_taken,
        "patch_count": u0.size(1) if patcher is not None else tokens.size(1),
        "peak_resident": model.cache.peak_resident,
    }
