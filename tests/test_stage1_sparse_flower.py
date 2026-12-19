"""Flow tests for Stage 1 (B1 sparse top-k writes + D1 isolated flower regions)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from honey_world.tiles.delta_pheromone import DeltaPheromoneConfig, DeltaPheromoneField


def test_sparse_topk_and_flower_region_isolation():
    """B1 sparse top-k writes select only high-salience tokens, and D1 flower regions isolate
    writes to flower f without overwriting flower f' != f."""
    r = 16
    cfg = DeltaPheromoneConfig(rank=r, decay=0.0, alpha=2.0, center_streams=False, sparse_topk=2, flower_regions=2)
    field = DeltaPheromoneField(n_tiles=2, cfg=cfg, batch_size=1)
    w_pk, w_pv = nn.Linear(r, r, bias=False), nn.Linear(r, r, bias=False)
    w_beta = nn.Linear(r, 1, bias=True)
    with torch.no_grad():
        w_pk.weight.copy_(torch.eye(r))
        w_pv.weight.copy_(torch.eye(r))
        w_beta.weight.zero_()
        w_beta.bias.fill_(10.0)

    keys = torch.eye(r)[:6]
    vals = torch.atanh(torch.eye(r)[:6] * 0.8)
    sal = torch.tensor([0.1, 9.0, 0.2, 8.0, 0.1, 0.1])  # only indices 1 and 3 should write!
    seq = torch.zeros(6, dtype=torch.long)

    field.update_out_of_place([(0, keys, vals, seq)], w_pk, w_pv, w_beta, detach=True,
                              salience_list=[sal], flower_ids=torch.tensor([1]))
    # Flower 0 region must remain untouched (all zero), Flower 1 region must be non-zero
    assert float(field.regions[0, 0].abs().sum()) == 0.0
    assert float(field.regions[0, 1].abs().sum()) > 0.0
    # Top-2 salient keys (1, 3) should have much stronger readout than low-salience key 0
    out = field.read(field.tile_matrix(0, torch.device("cpu"), 1), keys, seq)
    assert float(out[1].norm()) > float(out[0].norm()) * 5.0
    assert float(out[3].norm()) > float(out[0].norm()) * 5.0
