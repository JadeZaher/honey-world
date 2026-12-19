"""Flow tests for Stage 2: Tokenizer-Free Entropy Byte-Patcher."""
from __future__ import annotations

import torch

from honey_world.tiles.patcher import EntropyBytePatcher, PatcherConfig


def test_entropy_patcher_compresses_bytes_causally():
    """Patcher compresses T=32 bytes into fewer concept patches (P < T) with strictly causal boundaries."""
    cfg = PatcherConfig(vocab_size=64, d_model=16, entropy_threshold=10.0, max_patch_bytes=4)
    patcher = EntropyBytePatcher(cfg)
    torch.manual_seed(7)
    t1 = torch.randint(0, 64, (2, 32))
    patches, bounds = patcher.encode_patches(t1)
    assert patches.shape[0] == 2
    assert patches.shape[1] == 8  # 32 / 4 = 8 compressed patches
    assert bounds[0] == [0, 4, 8, 12, 16, 20, 24, 28]
