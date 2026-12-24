"""Flow tests for ContinualDaemon: initial scan/train, no-op tick, and replay-mixed edit tick."""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn

from honey_world.tiles.daemon import ContinualDaemon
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


def _tiny_tokenize(text: str, vocab: int = 64) -> torch.Tensor:
    return torch.tensor([[b % vocab for b in text.encode("utf-8")]], dtype=torch.long)


def test_continual_daemon_initial_noop_and_edit_replay_flow(tmp_path: Path) -> None:
    torch.manual_seed(17)
    watch_dir = tmp_path / "repo"
    watch_dir.mkdir()
    py_a = watch_dir / "alpha.py"
    py_b = watch_dir / "beta.py"
    py_a.write_text("def add(x, y):\n    return x + y\n" * 4, encoding="utf-8")
    py_b.write_text("def mul(x, y):\n    return x * y\n" * 4, encoding="utf-8")

    pack_dir = tmp_path / "pack_daemon"
    init_upcycle_pack(
        pack_dir, "pack_daemon", "tiny", d_model=32, d_ff=64,
        hook_layers=(1, 3), tiles_per_layer=4, top_k=2,
    )
    trunk = _TinyTrunk(vocab=64, d=32, n_layers=4)
    coder = UpcycledTiledCoder(trunk)
    pack = coder.mount_pack(pack_dir, resident_tiles=4, l2_tiles=8)

    daemon = ContinualDaemon(coder, pack, watch_dir, tokenize_fn=_tiny_tokenize, seed=7)

    # 1. First tick detects initial .py files, trains, populates replay_chunks, and saves pack
    t1 = daemon.tick(max_steps=4, seq_len=32, lr=5e-3, surprise_gate=0.0, replay_ratio=0.25)
    assert t1["changed_files"] == 2
    assert t1["steps"] == 4
    assert t1["skipped"] == 0
    assert t1["replay_size"] > 0
    assert len(daemon.replay_chunks) == t1["replay_size"]
    assert (pack_dir / "tiles.slab").exists()
    assert (pack_dir / "replay.pt").exists()

    # 2. Second tick with no edits is a fast no-op
    t2 = daemon.tick(max_steps=4, seq_len=32, lr=5e-3, surprise_gate=0.0, replay_ratio=0.25)
    assert t2 == {"changed_files": 0, "steps": 0, "skipped": 0}

    # 3. Editing a file triggers a third tick that mixes replay + new edit and updates the pack cleanly
    replay_before = len(daemon.replay_chunks)
    slab_mtime_before = (pack_dir / "tiles.slab").stat().st_mtime_ns
    py_a.write_text("def sub(x, y):\n    return x - y\nclass Calc:\n    pass\n" * 4, encoding="utf-8")
    # Bump mtime explicitly in case filesystem timestamp granularity is coarse
    st = py_a.stat()
    os.utime(py_a, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

    t3 = daemon.tick(max_steps=4, seq_len=32, lr=5e-3, surprise_gate=0.0, replay_ratio=0.25)
    assert t3["changed_files"] == 1
    assert t3["steps"] == 4
    assert t3["skipped"] == 0
    assert t3["replay_size"] > replay_before
    assert (pack_dir / "tiles.slab").stat().st_mtime_ns >= slab_mtime_before
    assert torch.isfinite(torch.tensor(t3["mean_loss"]))
