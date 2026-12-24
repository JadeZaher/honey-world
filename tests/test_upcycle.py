"""Flow tests for Tiled-MoE Upcycling: Day-0 trunk identity, multi-pack co-mounting, PackedSlab persistence, and zero base drift."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from honey_world.tiles.upcycle import UpcycledTiledCoder, init_upcycle_pack


class _TinyAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.1 * torch.tanh(self.q_proj(x) + self.v_proj(x))


class _TinyBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.self_attn = _TinyAttn(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.self_attn(x)


class _TinyTrunk(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_TinyBlock(d) for _ in range(n_layers)])
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


def test_upcycle_day0_identity_multipack_and_zero_base_drift(tmp_path: Path) -> None:
    torch.manual_seed(7)
    trunk = _TinyTrunk(vocab=64, d=32, n_layers=4)
    toks = torch.randint(0, 64, (2, 16))
    base_logits = trunk(toks).detach().clone()

    coder = UpcycledTiledCoder(trunk)
    p1 = tmp_path / "pack_py"
    p2 = tmp_path / "pack_sql"
    init_upcycle_pack(p1, "pack_py", "tiny", d_model=32, d_ff=64, hook_layers=(1, 3), tiles_per_layer=4, top_k=2)
    init_upcycle_pack(p2, "pack_sql", "tiny", d_model=32, d_ff=64, hook_layers=(2, 3), tiles_per_layer=4, top_k=2)

    coder.mount_pack(p1, resident_tiles=4, l2_tiles=8)
    coder.mount_pack(p2, resident_tiles=4, l2_tiles=8)
    assert len(coder.packs) == 2

    # Day-0 exact identity: zero-initialized w_down leaves frozen trunk logits bit-identical
    with torch.no_grad():
        assert torch.allclose(coder.trunk(toks), base_logits, atol=1e-6)

    # Continual learning updates specialist FFN tiles & routers via per-row INT8 Adam inside PackedSlabStore
    loss_0 = coder.train_step(toks, lr=5e-3)["loss"]
    for _ in range(5):
        m = coder.train_step(toks, lr=5e-3)
    assert m["loss"] < loss_0 and m["updated_tiles"] > 0 and m["peak_resident"] <= 4

    coder.reset_memory()
    with torch.no_grad():
        trained_logits = coder.trunk(toks).detach().clone()
    assert not torch.allclose(trained_logits, base_logits, atol=1e-4)

    # Save & unmount: base trunk must remain 100% bit-identical to Day-0!
    coder.unmount_all(save=True)
    assert (p1 / "tiles.slab").exists() and (p2 / "tiles.slab").exists()
    with torch.no_grad():
        assert torch.equal(coder.trunk(toks), base_logits)

    # Re-mount both saved packs (including Q/V LoRA + Householder fast-weight weights) and verify exact reload
    coder.mount_pack(p1, resident_tiles=4, l2_tiles=8)
    coder.mount_pack(p2, resident_tiles=4, l2_tiles=8)
    assert len(coder.packs[0].qv_adapters) == 4  # 2 layers x (q, v)
    with torch.no_grad():
        assert torch.allclose(coder.trunk(toks), trained_logits, atol=1e-6)
