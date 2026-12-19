"""60-second GPU micro-diagnostic gate before 1-hour bounded runs.

Verifies on real `gi-flowers-v2` sequential batches:
  1. Non-zero CE router gradient (`router_grad_norm > 0`) under `diff_route=True, aux_free_balance=True, chunk_size=32`.
  2. Non-zero 1-step differentiable fast-weight gradient (`delta_write_grad_norm > 0`).
  3. Bounded fast-weight spectral norm (`max ||S_t||_2 < 5.0`) under sequential Householder contractions + surprise momentum.
  4. Active dynamic `router_bias` load balancing (`bias_l1 > 0` with `balance == 0.0`).
  5. Multi-compartment `D1` flower region population.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from honey_world.text_data import ByteCorpus
from honey_world.tiles import step as S
from honey_world.tiles.delta_pheromone import DeltaPheromoneConfig
from honey_world.tiles.model import TilesConfig


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus = ByteCorpus.from_path("work/corpora/gi-flowers-v2/train.txt", 256, 0.02)
    stride = max(1, (corpus.dev_start - 256) // 16)
    offsets = np.arange(16, dtype=np.int64) * stride
    cfg = TilesConfig(
        n_tiles=16, visits=4, n_heads=4, alibi=True, waves=2, pre_norm=True, residual_scale=0.5,
        chunk_size=32, max_active_tiles=16, delta_rank=32, diff_route=True, aux_free_balance=True,
    )
    dcfg = DeltaPheromoneConfig(
        rank=32, decay=0.05, alpha=0.20, sparse_topk=4, flower_regions=6,
        householder=True, surprise_momentum=0.75, reset_on_doc_end=True,
    )
    m = S.build(cfg, None, capacity=16, seed=7, pheromone_streams=16, delta_cfg=dcfg, delta_contrastive=0.25)
    m.core.to(device)
    m.cache.device = device
    assert m.delta_pheromone is not None
    m.delta_pheromone.to(device)

    r_gn, dw_gn, s_max, losses = [], [], [], []
    for _ in range(30):
        rows = [corpus.data[o : o + 256] for o in offsets]
        batch = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
        offsets = (offsets + 256) % (corpus.dev_start - 256)
        info = m.step(batch)
        losses.append(info["loss"])
        r_gn.append(info["router_grad_norm"])
        dw_gn.append(info["delta_write_grad_norm"])
        s_max.append(float(torch.linalg.svdvals(m.delta_pheromone.S).max().item()))

    act_reg = [r for r in range(6) if float(m.delta_pheromone.regions[:, r].abs().max().item()) > 0.0]
    elapsed = time.perf_counter() - t0
    report = {
        "device": str(device),
        "steps": 30,
        "seconds": round(elapsed, 2),
        "loss_start": round(losses[0], 4),
        "loss_end": round(losses[-1], 4),
        "balance_loss": info["balance"],
        "mean_router_grad_norm": round(sum(r_gn) / len(r_gn), 6),
        "mean_delta_write_grad_norm": round(sum(dw_gn) / len(dw_gn), 6),
        "max_spectral_norm_S": round(max(s_max), 4),
        "router_bias_l1": round(float(m.core.router_bias.abs().sum().item()), 4),
        "active_flower_regions": act_reg,
    }
    print(json.dumps(report, indent=2))
    assert report["balance_loss"] == 0.0
    assert report["mean_router_grad_norm"] > 0.0, "Dead router gradient!"
    assert report["mean_delta_write_grad_norm"] > 0.0, "Dead delta write gradient!"
    assert report["max_spectral_norm_S"] < 5.0, "Fast-weight spectral explosion!"
    assert report["router_bias_l1"] > 0.0, "Dynamic router_bias did not adjust!"
    assert len(act_reg) >= 3, "Flower compartments not populating!"


if __name__ == "__main__":
    main()
