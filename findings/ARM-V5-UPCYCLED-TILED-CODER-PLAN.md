# Research Arm Plan: V5 Upcycled Tiled-MoE Coder Architecture (2026-12-24)

Grounded in the V4 CPU continual-edge proofs (`c33e11e`: 3-rung neurogenesis ladder reaching `1.3141 bpb` in `584 MiB` RSS at `345 tok/s` CPU decode) and the initial Tiled-MoE Upcycling landings (`c1f2e53`, `1ad8b51`: frozen `Qwen/Qwen2.5-Coder-0.5B` trunk + hybrid paged `FFNTile` slabs achieving Day-1 fluent Python and `-3.76` nats in `8` CPU steps).

---

## 1. Strategic Pivot: From-Scratch Byte Runs (V4) $\rightarrow$ Upcycled Frozen Coder Trunks (V5)

1. **What V4 Proved (and Where It Hit Diminishing Returns):**
   - V4 validated every systems primitive of Honey-World on a 2-core laptop (`<700 MiB` RSS): `L2PageStore`-over-`PackedSlabStore` (`pages_read=0` steady-state), per-row FP16-scaled unsigned `INT8 sqrt(v)` paged Adam (`05eaf12`), surprise-gated plasticity (`2.93×` faster wall-clock), and progressive tile splitting (`k16 → k32 → k64`).
   - However, training byte-level models from random initialization spends `>95%` of edge compute re-learning basic English/Python token morphology and syntax before acquiring software-engineering priors (`CODE` probe on `k32` vs Day-0 fluent `binary_search` on `Qwen2.5-Coder-0.5B`).
2. **The V5 Thesis (Tiled-MoE Upcycling):**
   - Freeze an open Apache-2.0 code trunk (`Qwen/Qwen2.5-Coder-0.5B` for CPU / `2–4 GiB` edge devices; `Qwen/Qwen2.5-Coder-1.5B` for `6–8 GiB` edge laptops/GPUs) to inherit native Code BPE tokenization, GQA RoPE attention, and Day-1 multi-language coding fluency.
   - Mount bounded-memory, disk-paged **Honey-World Specialist Tile Packs** (`src/honey_world/tiles/upcycle.py`) with zero-initialized output projections (`w_down = 0`, `w_mo = 0`, LoRA `B = 0`) so step 0 is **bit-identical** to the pretrained trunk and `unmount_all()` guarantees **`0.0000` catastrophic forgetting**.

---

## 2. V5 Architecture Stack (`UpcycledTiledCoder`)

| Subsystem | V5 Implementation (`upcycle.py` + `pager.py`) | Role & Day-0 Invariant |
| :--- | :--- | :--- |
| **Frozen Code Trunk** | `Qwen/Qwen2.5-Coder-0.5B` (`24L`, `d=896`) or `1.5B` (`28L`, `d=1536`), `requires_grad=False` | Supplies syntax, general code priors, Code BPE vocabulary, and GQA KV-cache decode |
| **Hybrid `FFNTile` (Slow Weights)** | `RMSNorm` + `SwiGLU` (`w_gate`, `w_up`, zero-init `w_down`) paged via `FFNTileCache` $\rightarrow$ `L2PageStore` $\rightarrow$ `PackedSlabStore` (`tiles.slab`), trained with per-row `INT8 sqrt(v)` Adam | Stores persistent domain/repository knowledge in bounded L1 RAM (`resident_tiles`) with sequential NVMe slab persistence |
| **Hybrid `FFNTile` (`O(1)` Fast Memory)** | Contractive Householder associative state $S_{\text{tile}} \in \mathbb{R}^{r \times r}$ ($r=32$, `4 KiB`/tile; $S \leftarrow 0.95 S + \beta (v - S k) k^\top$, zero-init `w_mo`) backed by `FFNTileCache.fast_S` | Compresses arbitrarily long evicted context chunks into per-expert $O(1)$ episodic fast weights that survive LRU tile paging without polluting saved `.slab` weights |
| **Q/V Attention `LoRAAdapter`** | Rank-16 `q_proj` / `v_proj` low-rank adapters on hooked layers ($A \sim \mathcal{N}(0, 0.02^2)$, $B = 0$) | Aligns attention retrieval heads toward domain symbols and `S_tile` readout subspaces while preserving Day-0 identity |
| **Dynamic Neurogenesis (`spawn_tiles`)** | Strided tile addressing `tile_id = layer_pos * layer_stride + local_k` (`layer_stride = 10000`); clones top-norm router keys + `1e-3` jitter and pads per-row INT8 router Adam moments | Expands `tiles_per_layer` on the fly during continual training or long-context ingestion with **zero `PackedSlabStore` ID collisions** and exact Day-0 output preservation on newly spawned tiles |
| **Sliding Long-Context Ingestion** | `UpcycledTiledCoder.ingest_long_context(window, stride, auto_spawn_every_chunks)` | Streams `[1, L]` multi-file repositories through frozen trunk + packs in bounded `O(window)` memory, populating $S_{\text{tile}}$ and auto-spawning episodic tile capacity as context grows |
| **Multi-Pack Co-Mounting** | Additive composition $h' = h + \sum_{p} \Delta_p(h)$ and $\Delta_{q,v} = \sum_p \text{LoRA}_p(x)$ across $N$ portable pack directories | Enables modular skill composition (e.g., `pack_repo` + `pack_sql` + `pack_verified_repair`) and instant hot-swapping |

---

## 3. Planned V5 Experimental Arms (Matched Controls)

| Arm | Hypothesis / Lever | Trunk & Pack Config | Falsifiable Success Criterion |
| :--- | :--- | :--- | :--- |
| **V5-A (Repo Continual Adaptation & Zero-Drift Audit)** | Training a 16-tile hybrid pack + rank-16 Q/V LoRA on an unseen repository internalizes internal APIs in minutes on CPU with zero trunk degradation | `Qwen2.5-Coder-0.5B`, `hook_layers=(18..23)`, `tiles_per_layer=4`, `d_ff=512`, `mem_rank=32`, `lora_r=16`, `lr=5e-4`, `200` steps on Honey-World repo | `>=40%` held-out repo token perplexity reduction + exact internal signature completion; `0.0000` logit drift on `unmount_all()` and `<1.0%` general Python eval drift while mounted |
| **V5-B (Long-Context Episodic Ingestion + Dynamic `spawn_tiles`)** | Streaming `32K–128K` multi-file repo context via `ingest_long_context` + `auto_spawn_every_chunks` beats truncated `1024`-token context on cross-file symbol recall at flat `O(1)` memory | `window=1024`, `stride=512`, `auto_spawn_every_chunks=8` (`4 → 12+` tiles/layer) vs `mem_rank=0` and truncated `1024`-window baselines | `>=25%` higher cross-file symbol/constant recall beyond `4K` token distance at flat `<2.0 GiB` RSS on `0.5B` CPU |
| **V5-C (Multi-Pack Co-Mounting Compositionality)** | Independently trained specialist slabs (`pack_python_repo`, `pack_sql_analytics`, `pack_abstention`) compose additively without joint retraining | `2–3` co-mounted packs (`resident_tiles=6` each) vs single packs and bare trunk on single-domain + mixed Python-SQL prompts | Co-mounted coder retains `>=90%` of each individual pack's in-domain loss gain on mixed prompts with zero cross-pack slab corruption |
| **V5-D (Offline MoE Teacher-Trace Distillation)** | Distilling execution-verified code-repair, test-generation, and calibrated `UNKNOWN` abstention traces from frontier MoE teachers lifts `0.5B`/`1.5B` edge pass@1 | `32–64` tile reasoning-coder pack (`hook_layers` top-8 layers) trained on AST/`pytest`-verified teacher traces (`CE + KL/trace` supervision) | Measurable pass@1 lift over bare `Qwen2.5-Coder-0.5B`/`1.5B` on held-out bug-repair tasks + `>=95%` abstention precision on underspecified prompts |
| **V5-E (`1.5B` Edge Scaling & EMA Surprise-Gated Daemon)** | Combining `Qwen2.5-Coder-1.5B` with dynamic `spawn_tiles()` and V4-B EMA surprise-gated backward updates scales specialist packs to `128+` tiles within `<4.5 GiB` | `Qwen2.5-Coder-1.5B` (`layers 20..27`), `d_ff=768`, `resident_tiles=8`, `l2_tiles=32`, per-row `INT8 sqrt(v)` Adam + EMA surprise gate | `>=2.5×` fewer slab writes and `>=2×` faster continual wall-time at matched held-out repo loss under `<4.5 GiB` RAM/VRAM |

---

## 4. Execution Workflow & CLI Reference

1. **Continual Specialist Training (with Dynamic Auto-Spawn):**
   ```bash
   .venv/bin/python -m honey_world.tiles.upcycle train \
     --model Qwen/Qwen2.5-Coder-0.5B \
     --pack work/packs/qwen-honey-v5a \
     --train-corpus work/corpora/local-code-v1/train.txt \
     --steps 200 --seq-len 256 --lr 5e-4 --auto-spawn 50
   ```
2. **Long-Context Repository Ingestion + Grounded Code Generation:**
   ```bash
   .venv/bin/python -m honey_world.tiles.upcycle ingest \
     --model Qwen/Qwen2.5-Coder-0.5B \
     --pack work/packs/qwen-honey-v5a \
     --ingest-file work/corpora/local-code-v1/train.txt \
     --window 1024 --stride 512 --auto-spawn 8 \
     --prompt "def spawn_tiles(self, extra_per_layer: int = 2"
   ```
3. **Offline MoE Teacher-Trace Pipeline (Arm V5-D):**
   - **Stage 1 (Generate & Verify):** Sample compact `(spec, concise_diagnosis, patch, unit_test)` and `(ambiguous_spec, UNKNOWN + missing_constraint)` traces from a frontier MoE teacher; keep **only** traces whose patch + test pass `.venv/bin/pytest` in an isolated sandbox.
   - **Stage 2 (Distill into Paged Pack):** Mount a dedicated `pack_verified_coder` slab onto frozen `Qwen2.5-Coder-0.5B` / `1.5B` and train via `upcycle.py train`, growing tile capacity via `--auto-spawn` as the verified trace corpus expands.
   - **Stage 3 (Co-Mount at Inference):** Co-mount `pack_verified_coder` alongside workspace-specific `pack_repo` slabs so general repair discipline and local repository memory combine without touching base trunk weights.
