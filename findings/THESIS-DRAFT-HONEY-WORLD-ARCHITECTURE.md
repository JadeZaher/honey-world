# Bounded-Memory Continual Intelligence via Paged Tiled-MoE Upcycling and Dual-Timescale Associative Fast Weights: The Honey-World Architecture from Data to Inference

**Draft Status:** Mathematical & Empirical Architecture Thesis (V1 $\rightarrow$ V6 Synthesis)  
**Date:** December 24, 2026  
**Repository:** `honey-world` (`src/honey_world/tiles/{upcycle,pager,daemon,model,continual,grow,specialist,step,infer,delta_pheromone}.py`)

---

## 1. Abstract & Problem Statement

### 1.1 Abstract

Classical autoregressive Transformers tightly couple three quantities to physical active working memory ($M_{\text{RAM}}$): total parameter capacity ($N_{\text{params}}$), context horizon ($L$), and continual gradient plasticity. Under standard dense training and inference, maintaining $N_{\text{params}}$ parameters with first- and second-order Adam moments requires $\Omega(N_{\text{params}})$ resident device memory ($12\text{–}16\text{ B/param}$), maintaining causal context requires $\Omega(L \cdot d_{\text{model}})$ KV-cache memory, and updating weights on a non-stationary local data stream $\mathcal{D}_t$ induces catastrophic forgetting of general priors ($\Delta \mathcal{L}_{\text{base}} > 0$).

This thesis presents the **Honey-World Architecture**, a mathematical and systems framework that decouples **total addressable parameter capacity on non-volatile storage** ($N_{\text{disk}} \to 10^9\text{–}10^{12}$) and **episodic context horizon** ($L \to \infty$) from **strictly bounded edge working memory** ($M_{\text{RAM}} \le 3\text{–}4\text{ GiB}$, and down to $447\text{–}584\text{ MiB}$ for standalone byte-tiled models) under always-on, non-stationary continual pretraining. Evolved through six empirically falsified generations (V1 $\rightarrow$ V6), Honey-World factors sequence modeling into:

1. **An Immutable Pretrained Trunk** ($\mathcal{T}_{\Theta_0}$, optionally dynamically quantized to INT8 with differentiable input-gradient bridges `_DiffDynamicLinear`), providing stable syntactic priors, Code BPE tokenization, and Grouped-Query Attention (GQA) local KV-caching with **provably zero catastrophic forgetting**;
2. **Co-Mountable Hybrid Specialist Tile Packs** ($\{\mathcal{P}_p\}_{p=1}^P$), each comprising rank-$r_{\text{attn}}$ Q/V attention LoRA adapters, sequence-pooled per-layer domain gates $g_p^{(\ell)}$, $O(\sqrt{K})$ **Product-Key Routers** with auxiliary-loss-free dynamic load-balancing biases, and collision-free strided **Dynamic Neurogenesis** (`spawn_tiles`);
3. **Dual-Timescale `FFNTile` Memory**, pairing persistent SwiGLU slow weights with an $O(1)$-sized ($r \times r$, $4\text{ KiB}$/tile) **Contractive Token-Level Delta-Rule Fast-Weight Matrix** $S_{\text{tile}}$ ($\|A_t\|_2 \le \gamma = 0.95 < 1$) that survives LRU tile eviction in host state and transmits cross-window episodic gradients via 2-chunk Backpropagation Through Time (`train_episode_step`); and
4. **A 3-Tier Virtual-Memory & Quantized Optimization Hierarchy** (`L1` pinned/LRU `FFNTileCache` $\leftrightarrow$ `L2PageStore` $\leftrightarrow$ `L3` 4 KiB-aligned `PackedSlabStore`), combining eviction-safe backward pinning (`begin_training_pin`), per-row FP16-scaled unsigned **`INT8 sqrt(v)` Paged AdamW** ($\approx 2.00\text{ B/param}$ optimizer state), and group-64 nibble-packed **INT4** ($0.531\text{ B/param}$ raw, $\approx 0.56\text{ B/param}$ on disk) or **INT8** ($1.002\text{ B/param}$) dormant slab storage, driven continuously by an EMA surprise-gated, reservoir-replayed file-watching daemon (`ContinualDaemon`).

Across live CPU and single-GPU validations, Honey-World demonstrates: $1.00\text{B}$-parameter paged execution inside $2.32\text{–}2.94\text{ GiB}$ ($1,199\times$ SSD read reduction via L2 caching); a 5-rung zero-shift neurogenesis scaling law reaching $1.3291\text{ bpb}$ ($251.9\text{M}$ params) inside $3.35\text{ GiB}$ and $1.3141\text{ bpb}$ inside $584\text{ MiB}$ Linux RSS at $345\text{ tok/s}$ on a 2-core laptop CPU; exact $0.00000000$ base-trunk drift upon unmounting; $98.6\%$ elimination of cross-domain co-mounting interference; $96.9\%$ ($31/32$) multi-layer specialist utilization under eviction-safe pinning; $1.78\times$ stronger cross-window episodic recall from token-level delta-rule writes; $2.31\times$ NVMe `.slab` compression; and $1.67\times$ faster CPU autoregressive decoding via differentiable INT8 trunk quantization.

---

### 1.2 Formal Problem Statement

Consider an edge compute node equipped with fast working memory (CPU RAM or unified/discrete VRAM) of strict capacity $M_{\text{RAM}}$ (target $M_{\text{RAM}} \le 3\text{–}4\text{ GiB}$), backed by byte-addressable non-volatile storage (NVMe SSD) of capacity $M_{\text{disk}} \gg M_{\text{RAM}}$ ($10^{11}\text{–}10^{12}$ bytes). The system observes a non-stationary, open-ended sequence of local document and code edits $\{\mathcal{D}_t\}_{t=1}^\infty$ while serving interactive autoregressive completions over arbitrarily long repository contexts $x_{1:L}$ ($L \to \infty$).

We seek a parameterized family of causal conditional distributions $p_{\Theta_t}(x_{\tau+1} \mid x_{1:\tau})$ satisfying five simultaneous invariants for all $t \ge 1$:

1. **Working-Memory Decoupling (Parameter Independence):**
   $$\operatorname{PeakRAM}(\text{Forward}, \text{Backward}, \text{Step}; \Theta_t) \le M_{\text{RAM}} = O(R \cdot P_{\text{tile}} + M_{\text{trunk}}), \quad \text{independent of } N_{\text{disk}} = |\Theta_t| \to 10^{12},$$
   where $R \ll K_{\text{total}}$ is the L1 resident tile budget and $P_{\text{tile}}$ is the per-tile parameter size.
2. **Horizon Decoupling ($O(1)$ Episodic State):**
   $$\operatorname{StateRAM}(x_{1:L}) \le O(W \cdot d_{\text{model}} + K_{\text{active}} \cdot r^2), \quad \text{independent of } L \to \infty,$$
   where $W$ is a bounded local attention window ($W \le 1024$) and $r \ll d_{\text{model}}$ ($r = 32$) is the fast-weight associative rank, with strict spectral stability $\sup_{L \ge 1} \|S_{\text{tile}}(x_{1:L})\|_2 < \infty$.
3. **Sub-Linear Routing Complexity:**
   $$\operatorname{Params}_{\text{route}}(K) = O(\sqrt{K} \cdot d_{\text{pk}}), \qquad \operatorname{FLOPs}_{\text{route}}(K) \ll O(d_{\text{model}} \cdot K).$$
4. **Day-0 Identity & Exact Zero Catastrophic Forgetting:**
   Initializing or dynamically expanding specialist capacity by $\Delta K$ tiles preserves exact functional equivalence at the expansion boundary ($p_{\Theta_t \oplus \Delta\Theta_0} \equiv p_{\Theta_t}$), and unmounting all specialist packs restores the pretrained base distribution bit-for-bit:
   $$\sup_{x \in \mathcal{V}^*} \left\| \operatorname{logits}_{\text{unmount}(\Theta_t)}(x) - \operatorname{logits}_{\Theta_0}(x) \right\|_\infty = 0.$$
5. **Non-Stationary Plasticity without Collapse:**
   Continual updates on correlated local edits $\mathcal{D}_t$ monotonically reduce target-domain cross-entropy while preventing both cold-tile gradient starvation ($\rho_i \to 1/K$) and repetitive low-entropy overfitting.

```mermaid
flowchart LR
    Stream["Non-IID Workspace Stream D_t + Reservoir replay.pt"] --> Gate["EMA Surprise Gate I[L >= tau * L_EMA]"]
    Gate --> Trunk["Frozen Trunk Theta_0 (FP32 or Diff-INT8) + Q/V LoRA"]
    Trunk --> Router["O(sqrt(N)) Product-Key Router + Aux-Free Bias b^(l)"]
    Router --> L1["L1 FFNTileCache (R Resident / Pinned Active Tiles)"]
    L1 <--> L2["L2PageStore (Host-RAM LRU)"]
    L2 <--> L3["L3 PackedSlabStore (4KB-Aligned INT4/INT8 + INT8 sqrt(v) Adam)"]
    L1 --> Dual["Dual-Timescale FFNTile: Slow SwiGLU + O(1) Token-Level S_tile"]
    Dual --> PackGate["Per-Layer Pack Gate g_p^(l) -> Residual Stream h'^(l)"]
```

---

## 2. Historical Lineage & Falsification Arc (V1 $\rightarrow$ V6)

Every mechanism in the V6 Honey-World architecture exists because a simpler precursor triggered an explicit mathematical or empirical falsifier recorded in `findings/LINEAGE.md`, `findings/textbook.html`, and `findings/INFERENCE-LOG.md`.

### 2.1 Pre-History (S0 $\rightarrow$ S9): From Finite Trit Algebra to Latent Rollout Limits

- **S0–S1 (`trits-memory-inference`, Sept 2026):** Proved exact finite-algebraic capacity bounds over balanced trits $S = \{-1, 0, +1\}$ ($\operatorname{bal}(n) = ((n+1)\bmod 3)-1$): charging mode trits to storage enforces the parity ceiling $N \cdot 3^{k-1} \le 3^k$, whereas per-block runtime dispatch across $N$ tables over $g$-trit blocks reaches up to $N^{k/g} \cdot 3^k$ distinct functions with structurally zero cross-family interference (`LINEAGE.md:33-54`).
- **S2–S8 (`hexweave-gpu`, Sept–Dec 2026):** Transitioned trits from lookup-table memory to BitNet-style Straight-Through Estimator (STE) quantization ($\tilde{W} = \operatorname{clip}(\lfloor W/\gamma \rceil, -1, 1)$) over a 19-tile hexagonal mesh ($1 + 3r(r+1)$ at $r=2$). Code-level bound derivation (`textbook.html` Ch. 5) exposed two structural ceilings before further training:
  1. *B1 FIFO Reach Ceiling:* Writing $19$ tile records per byte into a shared FIFO of capacity $C = 32$ caps memory horizon at $\lceil 32/19 \rceil = 2$ byte positions.
  2. *B3 Logarithmic Pooling Dilution:* `log_spans(L)` pools bytes at distance $d$ into rows of width $w(d) = \max(1, \lfloor d/16 \rfloor)$, diluting per-byte cue gradients by $1/w(d) \approx 16/d$ and extinguishing cue binding beyond $32\text{ B}$.
- **S9 (`honey-world` StepJEPA, Dec 10–14, 2026):** Tested multi-step latent rollout $u_t = z_t + P(z_t)$ with an EMA target encoder ($\mu = 0.99$). Halting collapsed to $1.00$ step; enforcing a 2-step halting floor (`arm20`/`arm21`, seeds 7 & 11) still scored $45.3\text{–}52.7\%$ OOD accuracy (chance $= 50.0\%$), falsifying ungrounded latent recurrence without scalable associative capacity (`INFERENCE-LOG.md:31-148`).

### 2.2 V1: Bounded Paged Byte Tiles, Stigmergic Pheromones & 4-Head ALiBi

- **Per-Sequence $O(n \cdot T)$ Paged Attention (`tiles/model.py:72-141`):** Replaced dense batch-cross-batch attention allocations with per-sequence masked gather over visited positions $n_b$, clearing the $3.82\text{ GiB}$ CUDA OOM and executing a **$1.000\text{B}$-parameter** model ($1,017$ tiles, batch $64$, `resident=2`) inside **`2,380 MiB`** peak commit (`tiles-1b-k1017-v2-probe-s7`).
- **Dual-Channel Stigmergy & Isometric Procrustes Geometry:** Per-stream signed pheromones $P^+ - w P^-$ (`tiles/pheromone.py`) expanded dev representation effective rank by $+38\text{–}45\%$ ($6.5 \to 9.4$ on seed 7, $9.0$ on seed 11). Closed-form Orthogonal Procrustes alignment ($R = U V^\top, \alpha = 1.012$) across independent seeds (`s7 → s11`) recovered **$99.6\%$** of the $4.637\text{ bpb}$ cross-seed gap (`7.8174 → 3.1980` vs `3.1802` native, CKA $0.8822$), establishing geometric representation invariance across tile seeds.
- **4-Head ALiBi Positional Breakthrough:** Single-head NoPE depth-1 tile sums suffered prefix permutation blindness (`3.1829 bpb`). Adding parameter-free 4-head ALiBi slopes $m_h = 2^{-8h/H} \in \{2^{-2}, 2^{-4}, 2^{-6}, 2^{-8}\}$ dropped TinyStories loss by **`-1.55 bpb`** (`3.1829 → 1.6359 bpb` inside `2,707 MiB`), surpassing non-paged Transformer baselines (`2.08 bpb`).

### 2.3 V2: Disjoint Multi-Wave Depth, 1B L2 Paging & Cold-Tile Starvation $\rightarrow$ Mitosis

- **Monotonic Disjoint Wave Depth Law (Arm P1 & Skate G3):** Partitioning $N_{\text{tiles}} = 16$ into $W$ sequential disjoint banks of $N_{\text{tiles}}/W$ tiles with $v = 8/W$ visits per wave (constant parameters, constant $8$ tile evaluations/byte, constant page I/O) proved strictly monotonic improvements with compositional depth: $1 \times 8$ (`1.7253 bpb`, `3,099 MiB`) $\to 2 \times 4$ (`1.6216 bpb`, `2,519 MiB`) $\to 4 \times 2$ (**`1.6178 bpb`**, `2,660 MiB`).
- **1B Throughput vs Cold-Tile Starvation (Arm P4):** Lookback chunk-32 routing + active-tile cap $M=16$ + host-RAM `L2PageStore(16)` accelerated $1.00\text{B}$ steps **$7.6\times$** (`14.95 → 1.96 s/step`) and cut SSD reads **$1,199\times$** (`8,390 → 7`). However, training $1,018$ randomly initialized tiles (`1.001B` params, $509$ tiles/wave, $M=8$/wave) for $1,000$ steps stalled at the context-free byte-unigram floor (**`4.4080 bpb`** vs `4.414` floor), because each tile received only $\mathbb{E}[\text{steps}] = 1000 \times (8/509) \approx 15.7$ Adam updates.
- **Mitosis Neurogenesis (`tiles/grow.py:split_checkpoint`):** Splitting warm trained parent tiles $2\times$ per wave bank with $10^{-3}$ symmetry-breaking jitter eliminated cold-tile starvation, driving `1.6216 → 1.5119 bpb` ($16 \to 32$ tiles) $\to$ **`1.4767 bpb`** ($32 \to 64$ tiles) inside `2,530 MiB`.
- **Global-Bias Collapse of Uncentered Fast Weights (Arm P2 $\rightarrow$ P2c):** Naive 1-step cross-window Delta-Rule $32 \times 32$ fast weights degraded `dev_bpb` (`2.1105` vs `1.8118` detached control) with `warm - cold = -0.0387` but `warm - shuf = -0.00002` ($\|S\|_F = 24.03$): backprop trained $S$ into a story-invariant constant bias rather than content-addressed memory. Stream-centering ($S \leftarrow S - \bar{S}_{\text{batch}}$), shuffled-stream contrastive margin (`--delta-contrastive 0.25`), and damped/Householder contractions ($\alpha_{\text{eff}} \le 0.20$) restored true associative gain (`1.5310` vs `1.6729 bpb` on `gi-flowers-v1`).

### 2.4 V3 & V4: Zero-Shift 500M Scaling, `INT8 sqrt(v)` Adam, `3:1` Hybrid Attention & CPU Edge Proofs

- **V3 Zero-Shift Neurogenesis Ladder (`15.8M → 503.7M`):** Skate G2 (`64 → 128` tiles) exposed a `+0.31 bpb` router shift tax when toggling `chunk_size=32` on unweighted hard Top-K routers (`0` CE router gradient). Introducing differentiable unbiased affinity gates (`DiffRoute`) and DeepSeek-V3 aux-free `router_bias` (`tiles/model.py:277-305`) produced a spike-free 5-rung scaling law on 6-family `gi-flowers-v2`: $16$ (`1.7082`) $\to 32$ (`1.5761`) $\to 64$ (`1.4605`) $\to 128$ (`1.4246`) $\to 256$ tiles (`251.89M` params, `1.4005 bpb`, annealed to **`1.3291 bpb`** inside `3,355 MiB`), plus $512$ tiles (**`503.68M` params** inside `3,473 MiB` at flat `3.29 s/step`).
- **V4 Continual CPU Edge Fixes (`ARM-V4-CONTINUAL-EDGE-PLAN.md`):**
  1. *`INT8 sqrt(v)` Adam Fix:* Signed symmetric INT8 quantization on Adam's $v$ underflowed small variances to zero (`NaN` at steps 50–100 in `tiles-v4-local-cpu-s7`); unsigned INT8 quantization over $\sqrt{\max(v, 0)}$ + QK `RMSNorm` before `ELU(·)+1` in a `3:1` linear-to-sliding-window ($W=128$) schedule eliminated divergence (`5.3860 bpb` vs `5.4166` FP32 dense control).
  2. *Contractive Guardrails:* Non-Householder continual runs at `lr=8e-4` spiked $\|S\|_2$ after step 500 (`4.9624 → 9.3052 bpb`), motivating L2 `clip_grads` (`grad_clip=1.0`), `[spike-guard]` automatic checkpoint rollback, and contractive Householder updates.
  3. *CPU Champion & Modular Specialist Proof:* Reached **`1.3141 bpb`** (`k32`, `7.93M` params) in **`584 MiB` Linux RSS** at **`345 tok/s`** on a 2-core CPU (`sticky_decode_span=16` giving `1.90×` decode speedup; surprise gating giving `2.93×` wall-clock speedup; `specialist.py` capturing `94.4%` of unfrozen Python adaptation in `447 MiB` RSS with `+0.000000 bpb` base drift vs `+0.3566 bpb` unfrozen catastrophic forgetting).
  4. *The Lexical Bottleneck:* Despite `1.3141 bpb` and exact `UNKNOWN` abstention, byte-from-scratch edge runs spent $>95\%$ of compute re-learning basic English/Python orthography (`in il to tepelestepenter...`), motivating V5.

### 2.5 V5 & V6: Tiled-MoE Upcycling, Eviction-Safe Pinning, Token-Level `S_tile`, `ContinualDaemon` & INT4/INT8 Compression

- **V5 Tiled-MoE Upcycling (`tiles/upcycle.py`, `ARM-V5-UPCYCLED-TILED-CODER-PLAN.md`):** Mounted zero-initialized hybrid `FFNTile` slabs (`SwiGLU` + $O(1)$ $32 \times 32$ Householder `S_tile` persisted across LRU eviction in `FFNTileCache.fast_S`), rank-16 Q/V `LoRAAdapter`s, per-layer `pack_gates` (cutting cross-pack co-mounting interference by **`98.6%`**), $O(\sqrt{N})$ `ProductKeyTileRouter`, collision-free strided `spawn_tiles()` (`layer_stride=10000`), 2-chunk episodic BPTT (`train_episode_step`, proving `warm < shuf < cold` with zero shared KV-cache), and per-row INT8 `.slab` compression (**`2.31×` smaller NVMe footprint**: `259 → 112 MiB`) onto frozen `Qwen/Qwen2.5-Coder-0.5B`.
- **V6 Closures (`c6ca9e4` $\rightarrow$ `f281656`):**
  - *V6-A Eviction-Safe Training Pinning:* Unpinned LRU eviction during a 4-layer forward pass (`layers 20..23`, `capacity=8`) evicted layer-20 tiles before `_step_from_loss` collected resident parameters, leaving layer 20 with $0$ trained tiles. `begin_training_pin()` / `unpin_and_trim()` + aux-free `router_bias` lifted active 4-layer utilization to **`96.9%` (`31/32` tiles across all 4 layers)**, calibrated at `lr=3e-5` (`-0.0207 nats`, zero overshoot).
  - *V6-B Token-Level Batched Delta-Rule `S_tile`:* Upgrading `FFNTile.forward` from chunk-mean rank-1 writes to vectorized token-level gated delta-rule writes strengthened cross-window episodic recall separation **`1.78×`** (`warm - shuf = -0.0153` vs `-0.0086`).
  - *V6-C `ContinualDaemon`:* File-watching workspace daemon (`tiles/daemon.py`) mixing `75%` new file edits with `25%` persistent `replay.pt` chunks under EMA surprise gating (`50%` redundant backward skips in live smoke test).
  - *V6-D Differentiable INT8 Trunk & Group-64 INT4 Slabs:* `_DiffDynamicLinear` cut CPU decode latency **`1.67×`** (`15.48s → 9.30s`) while supporting exact input-activation autograd, and `slab_bits=4` introduced group-64 nibble-packed INT4 dormant tile storage (`0.53125 B/param` raw).

### 2.6 Summary Table of Architectural Falsifiers (S9 $\rightarrow$ V6)

| Generation / Arm | Hypothesis or Mechanism Tested | Empirical Falsifier Triggered | Mathematical Root Cause | Architectural Resolution |
| :--- | :--- | :--- | :--- | :--- |
| **S8 / Hexweave** | Shared 32-slot FIFO + `log_spans` row pooling for far-gap binding | Zero cue effect at $\ge 32\text{ B}$ across $393\text{k}$ anchors | B1 FIFO holds $\lceil 32/19 \rceil = 2$ bytes; B3 pooling dilutes byte grads by $1/\lfloor d/16 \rfloor$ | Unpooled window / subword tokens + per-tile associative fast matrices $S_{\text{tile}} \in \mathbb{R}^{r \times r}$ |
| **S9 / Arms 14–21** | StepJEPA multi-hop latent tokens (`halting_floor=2`) | $45.3\text{–}52.7\%$ OOD probe accuracy (chance $= 50\%$) | Prompt-echo memorization; 1D vector bottleneck lacks key-value outer-product binding | Replaced with routed tiled experts + matrix associative memory |
| **V1 / NoPE Tiles** | Depth-1 additive tile sum with 1-head NoPE attention | Stalled at `3.1829 bpb` with word-fragment loops | Causal sum without distance bias is permutation-invariant over prefix keys | 4-Head ALiBi (`slopes` $2^{-2..2^{-8}}$, $0$ params) $\to$ **`1.6359 bpb`** (`-1.55 bpb`) |
| **V2 / Cold 1.001B** | Training $1,018$ cold random tiles (`1.001B`, $M=8$/wave) from step 0 | Stalled at byte-unigram floor `4.4080 bpb` (160 spaces) | Cold-tile starvation: $\mathbb{E}[\text{updates/tile}] = 1000 \cdot \frac{8}{509} \approx 15.7$ | Function-preserving mitosis (`split_checkpoint` / `spawn_tiles`) $\to$ **`1.3291 bpb`** at `251.9M` |
| **V2 / Arm P2** | Uncentered 1-step Delta-Rule $S \in \mathbb{R}^{32 \times 32}$ on TinyStories | `2.1105 bpb` (worse than `1.8118` detached); `warm - shuf = -0.00002` | `S` learned a high-norm (`24.03`) story-invariant constant bias instead of episodic KV recall | Stream centering + contrastive margin + contractive Householder / 2-chunk episodic BPTT |
| **V3 / Skate G2** | Switching `chunk_size` $0 \to 32$ on unweighted hard Top-K router | Regressed `1.4767 → 2.4527 bpb` across $64 \to 128$ split | Hard unweighted sum gives $\partial \mathcal{L}_{\text{CE}} / \partial W_{\text{router}} \equiv 0$; chunk pooling shifted routes | Differentiable unbiased Top-K affinity gates + DeepSeek-V3 aux-free `router_bias` |
| **V4 / CPU `s7` v1** | Symmetric signed INT8 absmax on Adam $v$ + unnormalized `ELU+1` | `NaN` divergence between steps 50–100 on CPU | $v \in [10^{-16}, 1]$ underflows signed INT8 to $0 \implies m / (\sqrt{0} + \epsilon)$ blowup | Per-row FP16-scaled unsigned **`INT8 sqrt(v)`** + QK `RMSNorm` before `ELU+1` |
| **V4-A Phase 2** | Unclipped non-Householder continual run at `lr=8e-4` (600 total steps) | Crossed `4.9624 bpb` @ 200, spiked to `9.3052 bpb` @ 300 | Non-contractive fast-weight spectral radius $\rho(A_t) > 1$ once $\|W_{po}\|$ grew | Contractive factor $\gamma = 0.95$, $\beta \in (0, 0.25)$, L2 `grad_clip=1.0`, `[spike-guard]` |
| **V4.3 / Byte Edge** | Byte-level from-scratch continual training for software engineering | `1.3141 bpb` (`345 tok/s`), but `CODE` probe emitted byte pseudowords | $>95\%$ of edge FLOPs spent re-learning lexical token morphology from bytes | **V5 Pivot:** Upcycle frozen `Qwen2.5-Coder` trunk + zero-init paged specialist packs |
| **V5-C Rev 1** | Un-gated additive multi-pack co-mounting (`PY + SQL`) | `SQL_ONLY` pack degraded pure Python loss `+0.3583 nats` | Out-of-domain pack continued injecting non-zero FFN deltas on pure Python | Sequence-pooled per-layer `pack_gates` $g_p^{(\ell)}$ (`98.6%` interference reduction) |
| **V5-D Rev 1** | Distilling 5 verified traces repeated $25\times$ without replay | Collapsed onto header repetition (`ANSWER\nANSWER...`) | Non-IID rank-collapse on low-entropy repeated chunks | `75%/25%` reservoir replay (`replay.pt`) + EMA surprise gate $\mathbb{I}[\mathcal{L} \ge \tau \bar{\mathcal{L}}_{\text{EMA}}]$ |
| **V5 $\rightarrow$ V6-A** | Unpinned `FFNTileCache(capacity=8)` across 4 hooked layers (`20..23`) | Layer 20 had **`0 / 8` trained tiles**; only layers `22..23` updated | Later layers evicted clean layer-20 tiles from `cache.tiles` before `_step_from_loss` | `begin_training_pin()` / `unpin_and_trim()` $\to$ **`96.9%` (`31/32`) 4-layer utilization** |

---

## 3. Data, Tokenization & Continual Stream Formalism

### 3.1 Dual Tokenization Regimes: Raw-Byte `ByteCorpus` Memmap vs Code BPE

Honey-World supports two mathematically distinct input morphisms mapping raw UTF-8 source files $f \in \Sigma^*$ ($\Sigma = \{0, \dots, 255\}$) into discrete token sequences:

1. **Zero-Copy Raw-Byte Streaming (`ByteCorpus`, `src/honey_world/text_data.py`):**
   Used by standalone byte-tiled models (`TiledModel`), a corpus file of length $N_{\text{bytes}}$ is memory-mapped directly via `np.memmap(path, dtype=np.uint8, mode="r")` over vocabulary $\mathcal{V}_{\text{byte}} = \{0, \dots, 255\} \cup \{\texttt{PAD}=256\}$ ($|\mathcal{V}_{\text{byte}}| = 257$, document separator $\texttt{DOC\_END} = \texttt{0x03}$), requiring $O(1)$ resident RAM regardless of corpus size on disk. To enforce strict zero-leakage evaluation, the final tail of length
   $$N_{\text{dev}} = \min\!\left(\lfloor \delta_{\text{dev}} N_{\text{bytes}} \rfloor,\; \max(16\text{ MiB},\; 64 W)\right), \qquad \delta_{\text{dev}} = 0.02,$$
   is permanently fenced off from `sample_batch()` (`starts` $\sim \operatorname{Unif}[0, N_{\text{bytes}} - N_{\text{dev}} - W]$), and `ByteCorpus.from_path()` raises a hard exception on any path containing `"heldout"` or `"private"`. Predictive loss is normalized in **bits per byte (bpb)**:
   $$\operatorname{bpb}(x_{1:T}) = -\frac{1}{(T-1)\ln 2} \sum_{t=1}^{T-1} \ln p_\Theta(x_{t+1} \mid x_{1:t}).$$
   *(Optional Stage-2 Causal Entropy Patching, `tiles/patcher.py`):* `EntropyBytePatcher` runs a local causal byte GRU to estimate next-byte Shannon entropy $H_2(p_t) = -\sum_{v=0}^{256} p_{t,v} \log_2 p_{t,v}$, placing a patch boundary at byte $t$ causally left-to-right iff $H_2(p_{t-1}) > \tau_H$ ($\tau_H = 1.8$ bits) or patch width reaches $L_{\max}$, and decoding byte $t$ in patch $m$ strictly from $(h_t^{\text{GRU}}, Z_{m-1})$ with zero intra-patch future leakage.

2. **Subword Code BPE Tokenization (`UpcycledTiledCoder`, `src/honey_world/tiles/upcycle.py`):**
   Used by V5–V6 upcycled models, the frozen trunk's byte-level Byte-Pair Encoding morphism $\phi_{\text{BPE}} : \Sigma^* \to \mathcal{V}_{\text{BPE}}^*$ (e.g., $|\mathcal{V}_{\text{BPE}}| = 151,643$ for `Qwen2.5-Coder`) maps UTF-8 source text of byte length $N_{\text{bytes}}$ to $N_{\text{tok}} \approx N_{\text{bytes}} / \bar{c}$ tokens ($\bar{c} \approx 3.8\text{–}4.4\text{ bytes/token}$ on Python/SQL/Rust). Subword cross-entropy in nats per token,
   $$\mathcal{L}(x_{1:T}) = -\frac{1}{T-1} \sum_{t=1}^{T-1} \ln p_\Theta(x_{t+1} \mid x_{1:t}), \qquad x_t \in \mathcal{V}_{\text{BPE}},$$
   relates asymptotically to byte-level compression via $\operatorname{bpb} \approx \mathcal{L} / (\bar{c} \ln 2)$ while preserving pretrained syntactic priors over multi-character identifiers and indentation spans.

---

### 3.2 Non-IID File-Watch Stream $\mathcal{D}_t$ (`ContinualDaemon`)

In local continual pretraining (`src/honey_world/tiles/daemon.py`), training data is not an IID stationary corpus, but an evolving workspace file tree $\mathcal{W}_t$ observed at discrete daemon ticks $t \in \{1, 2, \dots\}$ separated by wall-clock interval $\Delta \tau$ (default $60\text{ s}$, or single-shot `--once`).

Let $\mathcal{W}_t^*$ denote all regular files matching `WATCH_PATTERNS` $= \{\texttt{*.py}, \texttt{*.md}, \texttt{*.rs}, \texttt{*.ts}, \texttt{*.sql}\}$ whose relative directory components are disjoint from `IGNORED_DIRS` $= \{\texttt{.git}, \texttt{.venv}, \texttt{\_\_pycache\_\_}, \texttt{node\_modules}, \texttt{target}\}$. Each file $f \in \mathcal{W}_t^*$ is fingerprinted by its POSIX metadata tuple:
$$\sigma_t(f) = \big(\operatorname{mtime\_ns}_t(f),\; \operatorname{size}_t(f)\big) \in \mathbb{N}^2.$$
The daemon's state table tracks $\sigma_{t-1}(f)$ and emits the lexicographically ordered changed-file set:
$$\Delta \mathcal{F}_t = \left\{ f \in \mathcal{W}_t^* \;:\; \sigma_t(f) \neq \sigma_{t-1}(f) \right\}.$$
If $\Delta \mathcal{F}_t = \emptyset$, tick $t$ performs zero compute and zero disk I/O. Otherwise, each non-empty file $f \in \Delta \mathcal{F}_t$ is tokenized into $u^{(f)} = \phi_{\text{BPE}}(\operatorname{read}(f)) \in \mathcal{V}_{\text{BPE}}^{n_f}$ and partitioned into contiguous windows of maximum length $T = \texttt{seq\_len}$ (default $256$):
$$\mathcal{C}_t^{\text{new}} = \bigcup_{f \in \Delta \mathcal{F}_t} \left\{ u^{(f)}_{[m T \,:\, \min((m+1)T,\, n_f)]} \;\middle|\; 0 \le m < \lceil n_f / T \rceil,\; \min((m+1)T, n_f) - m T \ge 2 \right\}.$$
Because a developer edits one module or feature over many consecutive ticks, $\mathcal{D}_t = \mathcal{C}_t^{\text{new}}$ exhibits severe temporal autocorrelation and narrow support relative to the global codebase.

---

### 3.3 Reservoir Replay Mixture ($75\%$ New / $25\%$ `replay.pt`) & WSD Schedule

To prevent local temporal correlation in $\mathcal{C}_t^{\text{new}}$ from overwriting previously acquired repository knowledge inside active specialist tiles, `ContinualDaemon` maintains a persistent disk-backed replay buffer $\mathcal{R}_{t-1} = (r_1, \dots, r_{|\mathcal{R}_{t-1}|})$ serialized at `pack_dir/replay.pt` with maximum capacity $C_{\mathcal{R}} = \texttt{max\_replay} = 256$ chunks (`daemon.py:42-55`).

Given per-tick step budget $M = \texttt{max\_steps}$ (default $8$) and replay ratio $\alpha_{\text{rep}} = \texttt{replay\_ratio} = 0.25$:
$$M_{\text{rep}} = \begin{cases} \min\!\big(M - 1,\; \operatorname{round}(M \cdot \alpha_{\text{rep}})\big) & \text{if } |\mathcal{R}_{t-1}| > 0,\; \alpha_{\text{rep}} > 0,\; M > 1, \\ 0 & \text{otherwise}, \end{cases} \qquad M_{\text{new}} = M - M_{\text{rep}}.$$
For the default $(M=8, \alpha_{\text{rep}}=0.25)$ once $|\mathcal{R}_{t-1}| \ge 1$, $M_{\text{rep}} = 2$ ($25\%$) and $M_{\text{new}} = 6$ ($75\%$). A binary indicator vector $\pi \in \{0, 1\}^M$ containing exactly $M_{\text{rep}}$ ones is uniformly permuted (`rng.shuffle`), generating the $M$-step continual mixture:
$$x_{t, m} = \begin{cases} \operatorname{Unif}(\mathcal{R}_{t-1}) & \text{if } \pi_m = 1 \;\; (\text{historical replay, } 25\%), \\ \mathcal{C}_t^{\text{new}}[j_m \bmod |\mathcal{C}_t^{\text{new}}|] & \text{if } \pi_m = 0 \;\; (\text{fresh workspace edit, } 75\%), \end{cases}$$
where $j_m$ increments sequentially across $\pi_m = 0$ slots.

*(Note on Standalone Batch Replay & WSD, `tiles/continual.py`):* For batch-stream byte pretraining ($B > 1$), `MicroReplayBuffer` implements Vitter's Algorithm R unbiased reservoir sampling over all $N_{\text{seen}}$ non-skipped historical windows (inserting window $w$ into slot $j \sim \operatorname{Unif}\{0, \dots, N_{\text{seen}}-1\}$ whenever $j < C_{\mathcal{R}}$) and replaces $\operatorname{round}(B \cdot \alpha_{\text{rep}})$ rows per batch, paired with the cyclical Warmup-Stable-Decay (WSD) learning-rate schedule (`wsd_lr`) of period $P_{\text{WSD}} = T_w + T_s + T_d$:
$$\eta(k) = \eta_0 \cdot \begin{cases} \frac{p+1}{T_w} & 0 \le p < T_w, \\ 1 & T_w \le p < T_w + T_s, \\ \eta_{\min} + \frac{1 - \eta_{\min}}{2}\!\left(1 + \cos\!\left(\pi \frac{p - T_w - T_s + 1}{T_d}\right)\right) & T_w + T_s \le p < P_{\text{WSD}}, \end{cases} \quad p = (k-1) \bmod P_{\text{WSD}}.$$

---

### 3.4 EMA Surprise-Gated Plasticity Indicator

Even with $75\% / 25\%$ replay mixing, unchanged chunks inside an edited file (e.g., boilerplate imports in a modified `.py` module) carry low information gain and waste backward FLOPs and NVMe slab writes. Let $k \in \{1, 2, \dots\}$ index global continual forward evaluations (`_total_steps + 1` in `daemon.py`, `step` in `run_continual_train`), and let $\mathcal{L}(x_k)$ be the forward cross-entropy loss on chunk $x_k$.

The daemon tracks an exponential moving average loss baseline $\bar{\mathcal{L}}_{\text{EMA}}^{(k)}$ with smoothing factor $\beta_{\text{EMA}} = 0.9$:
$$\bar{\mathcal{L}}_{\text{EMA}}^{(1)} = \mathcal{L}(x_1), \qquad \bar{\mathcal{L}}_{\text{EMA}}^{(k)} = 0.9\,\bar{\mathcal{L}}_{\text{EMA}}^{(k-1)} + 0.1\,\mathcal{L}(x_k) \quad (k \ge 2).$$
Given surprise-gate multiplier $\tau = \texttt{surprise\_gate} > 0$ (default $\tau = 1.0$), define the active threshold after a 2-step calibration warmup:
$$\theta_k(\tau) = \begin{cases} 0 & \text{if } k \le 2 \text{ or } \tau \le 0, \\ \tau \cdot \bar{\mathcal{L}}_{\text{EMA}}^{(k-1)} & \text{if } k > 2 \text{ and } \tau > 0. \end{cases}$$
The **plasticity update indicator** $I_k \in \{0, 1\}$ (`upcycle.py:766`, `not skipped`) is:
$$I_k = \mathbb{I}\!\left[\mathcal{L}(x_k) \ge \theta_k(\tau)\right] = \mathbb{I}\!\left[\mathcal{L}(x_k) \ge \tau \cdot \bar{\mathcal{L}}_{\text{EMA}}^{(k-1)}\right] \quad (k > 2,\; \tau > 0).$$

- **When $I_k = 0$ ($\mathcal{L}(x_k) < \tau \cdot \bar{\mathcal{L}}_{\text{EMA}}^{(k-1)}$):** Backward differentiation, gradient clipping, `adam_step`, dirty-tile marking, `router_bias` updates, and `replay.pt` insertion are **completely bypassed**. Only $\bar{\mathcal{L}}_{\text{EMA}}^{(k)}$ updates, costing $1\times$ forward pass and **zero NVMe slab writes**.
- **When $I_k = 1$ ($\mathcal{L}(x_k) \ge \tau \cdot \bar{\mathcal{L}}_{\text{EMA}}^{(k-1)}$):** Full eviction-safe backward propagation updates active specialist parameters, and if $\pi_m = 0$ (novel workspace chunk), $x_k$ is pushed into the FIFO ring buffer $\mathcal{R}_t \leftarrow \operatorname{tail}_{C_{\mathcal{R}}}(\mathcal{R}_t \mathbin{\Vert} [x_k])$, ensuring `replay.pt` concentrates exclusively on high-surprise domain transitions.

---

## 4. Core Forward Architecture (Frozen Trunk + Co-Mounted Hybrid Specialist Packs)

### 4.1 Frozen Trunk Residual Stream & Rank-$r$ Q/V Attention LoRA Hooks

Let $\mathcal{T}_{\Theta_0}$ be a pretrained $L_{\text{trunk}}$-layer causal Transformer decoder with hidden dimension $d = d_{\text{model}}$, vocabulary embedding $E_0 \in \mathbb{R}^{|\mathcal{V}_{\text{BPE}}| \times d}$, final RMSNorm $\operatorname{RN}_{\text{final}}$, and language-modeling head $W_{\text{LM}} \in \mathbb{R}^{|\mathcal{V}_{\text{BPE}}| \times d}$. Upon constructing `UpcycledTiledCoder(trunk)` (`src/honey_world/tiles/upcycle.py:556-565`), every parameter $\theta \in \Theta_0$ is frozen (`requires_grad = False`) and placed in `.eval()` mode.

Suppose $P \ge 0$ modular specialist packs $\mathcal{P}_1, \dots, \mathcal{P}_P$ are co-mounted. Each pack $p \in \{1, \dots, P\}$ defines a subset of hooked layer indices $\mathcal{H}_p \subseteq \{0, \dots, L_{\text{trunk}}-1\}$ (e.g., $\mathcal{H}_p = (20, 21, 22, 23)$ for `Qwen2.5-Coder-0.5B` where $L_{\text{trunk}} = 24, d = 896$). Let $\mathcal{H} = \bigcup_{p=1}^P \mathcal{H}_p$.

For input token batch $X \in \mathcal{V}_{\text{BPE}}^{B \times T}$, set $h'^{(-1)} = E_0(X) \in \mathbb{R}^{B \times T \times d}$. At each layer $\ell \in \{0, \dots, L_{\text{trunk}}-1\}$ receiving residual input $u^{(\ell)} = h'^{(\ell-1)}$:

1. **Q/V Low-Rank Attention Adaptation (`LoRAAdapter`, `upcycle.py:166-177, 636-651`):**
   Let $z^{(\ell)} = \operatorname{RMSNorm}_1^{(\ell)}(u^{(\ell)}) \in \mathbb{R}^{B \times T \times d}$. Inside `self_attn`, forward hooks on `q_proj` ($W_{Q,0}^{(\ell)} \in \mathbb{R}^{d_Q \times d}$) and `v_proj` ($W_{V,0}^{(\ell)} \in \mathbb{R}^{d_V \times d}$, where $d_V \le d_Q$ under GQA) inject the sum of active pack adapters of rank $r_{\text{attn}, p} = \texttt{attn\_lora\_rank}$ (default $16$):
   $$Q^{(\ell)}\!\left(z^{(\ell)}\right) = z^{(\ell)} \left(W_{Q,0}^{(\ell)}\right)^\top + \sum_{p \,:\, \ell \in \mathcal{H}_p} \left(z^{(\ell)} \left(A_{p,Q}^{(\ell)}\right)^\top\right) \left(B_{p,Q}^{(\ell)}\right)^\top \in \mathbb{R}^{B \times T \times d_Q},$$
   $$K^{(\ell)}\!\left(z^{(\ell)}\right) = z^{(\ell)} \left(W_{K,0}^{(\ell)}\right)^\top \in \mathbb{R}^{B \times T \times d_K},$$
   $$V^{(\ell)}\!\left(z^{(\ell)}\right) = z^{(\ell)} \left(W_{V,0}^{(\ell)}\right)^\top + \sum_{p \,:\, \ell \in \mathcal{H}_p} \left(z^{(\ell)} \left(A_{p,V}^{(\ell)}\right)^\top\right) \left(B_{p,V}^{(\ell)}\right)^\top \in \mathbb{R}^{B \times T \times d_V},$$
   where $A_{p,\star}^{(\ell)} \in \mathbb{R}^{r_{\text{attn},p} \times d}$ is initialized i.i.d. $\mathcal{N}(0, 0.02^2)$ and $B_{p,\star}^{(\ell)} \in \mathbb{R}^{d_\star \times r_{\text{attn},p}}$ is initialized to $\mathbf{0}$. Applying rotary positional embeddings ($\operatorname{RoPE}$) to $(Q^{(\ell)}, K^{(\ell)})$ and causal GQA yields the intermediate trunk block output:
   $$\tilde{h}^{(\ell)} = u^{(\ell)} + \operatorname{GQA}_0^{(\ell)}\!\left(\operatorname{RoPE}\!\left(Q^{(\ell)}\right),\; \operatorname{RoPE}\!\left(K^{(\ell)}\right),\; V^{(\ell)}\right),$$
   $$h^{(\ell)} = \tilde{h}^{(\ell)} + \operatorname{SwiGLU}_0^{(\ell)}\!\left(\operatorname{RMSNorm}_2^{(\ell)}\!\left(\tilde{h}^{(\ell)}\right)\right) \in \mathbb{R}^{B \times T \times d}.$$

---

### 4.2 Additive Multi-Pack Composition & Sequence-Pooled `pack_gates`

If $\ell \notin \mathcal{H}$, then $h'^{(\ell)} = h^{(\ell)}$. If $\ell \in \mathcal{H}$, the layer forward hook (`_rebind_hooks`, `upcycle.py:623-635`) composes all packs hooked at layer $\ell$ additively onto the post-block trunk state $h^{(\ell)}$:
$$h'^{(\ell)} = h^{(\ell)} + \sum_{p \,:\, \ell \in \mathcal{H}_p} g_p^{(\ell)}\!\left(h^{(\ell)}\right) \cdot \Delta_p^{(\ell)}\!\left(h^{(\ell)}\right),$$
where:

- $\Delta_p^{(\ell)}\!\left(h^{(\ell)}\right) \in \mathbb{R}^{B \times T \times d}$ is the sparse top-$\kappa_p$ routed hybrid `FFNTile` output of pack $p$ at layer $\ell$ (defined in Sections 5–6); and
- $g_p^{(\ell)} : \mathbb{R}^{B \times T \times d} \to (0, 1)^{B \times 1 \times 1}$ is pack $p$'s learned **sequence-pooled domain gate** (`pack_gates[str(l)]`, `upcycle.py:345-351, 468-469`):
  $$\bar{h}^{(\ell)} = \frac{1}{T} \sum_{t=1}^T h_{:, t, :}^{(\ell)} \in \mathbb{R}^{B \times 1 \times d}, \qquad g_p^{(\ell)}\!\left(h^{(\ell)}\right) = \sigma\!\left(\bar{h}^{(\ell)} \left(w_{g,p}^{(\ell)}\right)^\top + b_{g,p}^{(\ell)}\right),$$
  with parameters $w_{g,p}^{(\ell)} \in \mathbb{R}^{1 \times d}$ initialized to $\mathbf{0}$ and scalar bias $b_{g,p}^{(\ell)} \in \mathbb{R}$ initialized to $+2.0$ ($g_p^{(\ell)}\big|_{t=0} = \sigma(2.0) \approx 0.8808$).

After layer $L_{\text{trunk}} - 1$, output logits are $\operatorname{logits}(X) = \operatorname{RN}_{\text{final}}\!\left(h'^{(L_{\text{trunk}}-1)}\right) W_{\text{LM}}^\top \in \mathbb{R}^{B \times T \times |\mathcal{V}_{\text{BPE}}|}$.

**Why Sequence-Pooled `pack_gates` Eliminate Cross-Domain Interference:** When independently trained packs (e.g., $\mathcal{P}_{\text{py}}$ and $\mathcal{P}_{\text{sql}}$) are co-mounted without domain gating ($g_p^{(\ell)} \equiv 1$), $\mathcal{P}_{\text{sql}}$ injects non-zero residual perturbations $\Delta_{\text{sql}}^{(\ell)}(h^{(\ell)})$ on pure-Python inputs (`+0.3583 nats` cross-domain degradation in Arm V5-C Rev 1). Sequence-mean pooling $\bar{h}^{(\ell)}$ provides a low-variance sufficient statistic of the prompt's domain register, enabling $g_{\text{sql}}^{(\ell)}(\bar{h}^{(\ell)}) \to 0$ on non-SQL inputs and eliminating **$98.6\%$** of cross-domain interference (`+0.3583 → +0.0050 nats` in Arm V5-C Rev 2), so the co-mounted ensemble simultaneously outperforms the bare trunk on *both* domains.

---

### 4.3 Proposition: Zero-Init Day-0 Identity & Bit-Exact Zero-Drift Unmount Invariant

**Proposition 1 (Day-0 Functional Identity & Zero Base Forgetting).** *Let $\mathcal{T}_{\Theta_0}$ be any frozen trunk and let $\{\mathcal{P}_p\}_{p=1}^P$ be newly initialized specialist packs with `FFNTile` output weights $W_{\text{down}} = \mathbf{0}$, fast-memory readout weights $W_{mo} = \mathbf{0}$, and Q/V LoRA output matrices $B_{p,Q}^{(\ell)} = \mathbf{0}, B_{p,V}^{(\ell)} = \mathbf{0}$. Then:*

1. *(Day-0 Bit-Exact Trunk Equivalence):* *At step $0$, for every input tensor $X \in \mathcal{V}_{\text{BPE}}^{B \times T}$ and every layer $\ell$, $Q^{(\ell)}(z^{(\ell)}) = z^{(\ell)} (W_{Q,0}^{(\ell)})^\top$, $V^{(\ell)}(z^{(\ell)}) = z^{(\ell)} (W_{V,0}^{(\ell)})^\top$, and $\Delta_p^{(\ell)}(h^{(\ell)}) = \mathbf{0}$, regardless of router scores, `pack_gates` values, or fast-memory state $S$. In IEEE-754 arithmetic (for finite trunk activations without `-0.0` sign sensitivity), $h'^{(\ell)} = h^{(\ell)} + \mathbf{0} = h_{\text{trunk}}^{(\ell)}$ identically.*
2. *(Non-Zero Initial Gradient Flow):* *Despite $\Delta_p^{(\ell)} \equiv \mathbf{0}$ at step $0$, the first backward pass yields non-zero gradients with respect to $W_{\text{down}}$, $W_{mo}$ (once $S \neq \mathbf{0}$), and $B_{p,\star}^{(\ell)}$ whenever $\partial \mathcal{L} / \partial h'^{(\ell)} \neq \mathbf{0}$, because $W_{\text{gate}}, W_{\text{up}}, W_{mq}, A_{p,\star}^{(\ell)} \sim \mathcal{N}(0, 0.02^2)$ and $g_p^{(\ell)} = \sigma(2.0) > 0$.*
3. *(Exact Zero-Drift Unmount Invariant):* *After any sequence of $T_{\text{steps}} \ge 1$ continual `train_step` or `train_episode_step` updates, calling `unmount_all()` satisfies*
   $$\left\| \operatorname{logits}_{\text{unmounted}}(X) - \operatorname{logits}_{\Theta_0}(X) \right\|_\infty = 0.00000000 \quad \forall X \in \mathcal{V}_{\text{BPE}}^{B \times T}.$$

*Proof.* (1) follows immediately from linearity: $(z A^\top) \mathbf{0}^\top = \mathbf{0}$ and $(\operatorname{SiLU}(H W_{\text{gate}}^\top) \odot H W_{\text{up}}^\top)\mathbf{0}^\top + (Q S^\top)\mathbf{0}^\top = \mathbf{0}$, so every weighted combination $\sum_i \alpha_i \cdot \mathbf{0} = \mathbf{0}$ and $g_p^{(\ell)} \cdot \mathbf{0} = \mathbf{0}$. For (2), by the chain rule, $\partial \mathcal{L} / \partial W_{\text{down}, i} = \left(g_p^{(\ell)} \alpha_i \frac{\partial \mathcal{L}}{\partial h'^{(\ell)}}\right)^\top \left(\operatorname{SiLU}(H_i W_{\text{gate}, i}^\top) \odot H_i W_{\text{up}, i}^\top\right) \neq \mathbf{0}$ almost surely under Gaussian initialization of $(W_{\text{gate}}, W_{\text{up}})$, and similarly $\partial \mathcal{L} / \partial B_{p,\star}^{(\ell)} = (\partial \mathcal{L} / \partial \text{proj}_\star)^\top (z^{(\ell)} (A_{p,\star}^{(\ell)})^\top) \neq \mathbf{0}$. For (3), `UpcycledTiledCoder.__init__` sets `p.requires_grad_(False)` and `.eval()` (disabling dropout/running-stat mutation) across all $\theta \in \Theta_0$, `_step_from_loss()` passes exclusively pack tensors to `adam_step()`, and `unmount_all()` removes all registered PyTorch forward hook handles (`self._handles`), restoring the unmodified $\mathcal{T}_{\Theta_0}$ execution graph. $\blacksquare$

---

### 4.4 Differentiable Dynamic INT8 Trunk Quantization (`_DiffDynamicLinear`)

On edge CPUs without discrete GPUs, holding a frozen FP32 trunk ($0.5\text{B} \approx 1.98\text{ GiB}$, $1.5\text{B} \approx 5.9\text{ GiB}$) dominates baseline RSS and memory-bandwidth latency. Applying dynamic INT8 linear quantization (`torch.ao.quantization.quantize_dynamic(trunk, {nn.Linear}, dtype=torch.qint8)`) compresses frozen trunk projections $\sim 4\times$ ($2\times$ total process RAM reduction and $1.67\times$ faster CPU decode).

However, standard quantized C++ linear operators break the autograd tape: for multi-layer packs hooked at $\mathcal{H}_p = (20, 21, 22, 23)$, training tiles and Q/V LoRAs at layer $20$ requires backpropagating $\partial \mathcal{L} / \partial h'^{(23)}$ backward through the frozen quantized `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` modules of layers $23, 22, 21$!

Honey-World resolves this via `_DiffDynamicLinear` and custom `torch.autograd.Function` `_QuantizedLinearFn` (`upcycle.py:488-550`):
- **Forward Pass:** Executes the native vectorized INT8 dynamic GEMM kernel (`qmod(x)`), quantizing activations $x$ on the fly:
  $$y = \operatorname{DynamicQuantLinear}_{\text{INT8}}\!\left(x;\; Q_{W_0}, s_{W_0}\right).$$
- **Backward Pass (invoked iff `torch.is_grad_enabled() and x.requires_grad`):** Ephemerally unpacks $\widehat{W}_0 = \texttt{qmod.weight().dequantize()} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ in the activation dtype for the single backward VJP and immediately releases it:
  $$\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y} \, \widehat{W}_0, \qquad \frac{\partial \mathcal{L}}{\partial Q_{W_0}} = \texttt{None}.$$
Because $\widehat{W}_0$ is materialized and freed one linear projection at a time during reverse-mode traversal, peak extra RAM during backward is bounded by a single trunk matrix $\max(d \cdot d_{\text{ff,trunk}})$ ($\approx 17\text{ MiB}$ on `0.5B`) rather than the full FP32 trunk.

---

## 5. Sparse Routing, Load Balancing & Dynamic Neurogenesis

### 5.1 $O(\sqrt{N})$ `ProductKeyTileRouter` Outer-Sum Formulation

To scale a specialist pack's per-layer expert pool from $K = 4$ to $K \in [10^3, 10^6]$ tiles without an $O(d \cdot K)$ resident router bottleneck, `ProductKeyTileRouter` (`upcycle.py:121-164`; cf. Lample et al., 2019; `Core._base_router_logits` in `model.py:251-258`) factorizes the $K$ tile addresses onto a 2D Cartesian grid of side
$$S = \max\!\left(1,\; \left\lceil \sqrt{K} \right\rceil\right), \qquad S^2 \ge K,$$
with sub-key projection dimension
$$d_{\text{pk}} = \max\!\big(16,\; \min(64,\; \lfloor d / 8 \rfloor)\big).$$
Let $W_{q1}, W_{q2} \in \mathbb{R}^{d_{\text{pk}} \times d}$ be linear sub-query projections and $K_1, K_2 \in \mathbb{R}^{S \times d_{\text{pk}}}$ be sub-key codebooks (all initialized i.i.d. $\mathcal{N}(0, 0.02^2)$). For any token state $x \in \mathbb{R}^d$, define the two $S$-dimensional sub-score vectors:
$$s_1(x) = K_1 (W_{q1} x) \in \mathbb{R}^S, \qquad s_2(x) = K_2 (W_{q2} x) \in \mathbb{R}^S.$$
The Cartesian outer sum $s_1(x) \oplus s_2(x) \in \mathbb{R}^{S \times S}$ assigns each grid cell $(u, v) \in \{0, \dots, S-1\}^2$ the additive score $s_{1,u}(x) + s_{2,v}(x)$. Flattening $(u, v) \mapsto i = u S + v$ and slicing to the first $K$ valid tile slots produces the router logit vector $r^{(\ell)}(x) \in \mathbb{R}^K$:
$$r_i^{(\ell)}(x) = \big(\operatorname{vec}(s_1(x) \oplus s_2(x))\big)_i = s_{1, \lfloor i / S \rfloor}(x) + s_{2, i \bmod S}(x), \qquad i \in \{0, \dots, K-1\}.$$

**Asymptotic Reduction:** A dense linear router requires $d \cdot K$ parameters per layer; `ProductKeyTileRouter` requires
$$N_{\text{PK}}(d, K) = 2 d d_{\text{pk}} + 2 \lceil \sqrt{K} \rceil d_{\text{pk}} = O\!\left(d d_{\text{pk}} + \sqrt{K}\, d_{\text{pk}}\right).$$
At $d = 1536, d_{\text{pk}} = 64, K = 10^6$ ($S = 1000$), a dense router consumes $1.536 \times 10^9$ parameters ($6.14\text{ GiB}$ FP32 per layer!), whereas `ProductKeyTileRouter` consumes $2(1536)(64) + 2(1000)(64) = \mathbf{324,608}$ parameters (**$1.30\text{ MiB}$** — a **$4,732\times$ reduction**).

---

### 5.2 Biased Selection, Unbiased Gating & DeepSeek-V3 Aux-Free Load Balancing

Classical MoE auxiliary load-balancing losses ($\lambda_{\text{bal}} K \sum_i \bar{p}_i \rho_i$) introduce an irreducible trade-off: large $\lambda_{\text{bal}}$ corrupts language-modeling gradients and forces semantically distinct tokens into uniform routing, while small $\lambda_{\text{bal}}$ suffers routing collapse onto a handful of hot tiles. Following DeepSeek-V3 (Wang et al., 2024), Honey-World (`upcycle.py:428-469`, `model.py:277-305`) decouples **tile selection** from **expert gating**:

1. **Biased Top-$\kappa$ Expert Selection:**
   Each hooked layer $\ell$ maintains a non-differentiable dynamic bias buffer $b^{(\ell)} \in \mathbb{R}^K$ (`router_bias`, initialized to $\mathbf{0}$). For budget $\kappa = \min(\texttt{top\_k}, K)$, the selected local tile index set for token $x_{b,t}$ is:
   $$\mathcal{I}_{b,t}^{(\ell)} = \operatorname{TopK}_\kappa\!\left(r^{(\ell)}(x_{b,t}) + b^{(\ell)}\right) \subset \{0, \dots, K-1\}.$$
2. **Unbiased Differentiable Softmax Gating:**
   Combination weights $\alpha_{b,t,i}^{(\ell)}$ are computed strictly from the **unbiased** router logits $r^{(\ell)}(x_{b,t})$ gathered onto $\mathcal{I}_{b,t}^{(\ell)}$:
   $$\alpha_{b,t,i}^{(\ell)} = \frac{\exp\!\left(r_i^{(\ell)}(x_{b,t})\right)}{\sum_{j \in \mathcal{I}_{b,t}^{(\ell)}} \exp\!\left(r_j^{(\ell)}(x_{b,t})\right)}, \qquad i \in \mathcal{I}_{b,t}^{(\ell)},$$
   and the sparse layer delta (grouped by unique visited `local_k` so each visited tile is fetched from `FFNTileCache` **at most once per layer**) is:
   $$\Delta_p^{(\ell)}(h)_{b,t,:} = \sum_{i \in \mathcal{I}_{b,t}^{(\ell)}} \alpha_{b,t,i}^{(\ell)} \, \operatorname{FFNTile}_{p, \operatorname{tile\_id}(\ell, i)}\!\left(h_{b,t,:}\right).$$
3. **Out-of-Autograd Sign-Error Bias Update (`update_router_bias`):**
   During any pinned training step (`cache.pin_active == True`), let $c_i^{(\ell)} = \sum_{b=1}^B \sum_{t=1}^T \mathbb{I}\!\left[i \in \mathcal{I}_{b,t}^{(\ell)}\right]$ be the empirical visit count of tile $i$, and let $N_{\text{slots}}^{(\ell)} = \sum_{i=0}^{K-1} c_i^{(\ell)} = B \cdot T \cdot \kappa$ be total routed slots (`_layer_load_tokens`). The empirical slot share is $\rho_i^{(\ell)} = c_i^{(\ell)} / N_{\text{slots}}^{(\ell)}$ with uniform target $\bar{\rho} = 1 / K$ ($\sum_{i=0}^{K-1} \rho_i^{(\ell)} = 1 = \sum_{i=0}^{K-1} \bar{\rho}$). Upon a non-skipped gradient step ($I_k = 1$), $b^{(\ell)}$ updates via:
   $$b_i^{(\ell)} \leftarrow b_i^{(\ell)} + \eta_b \operatorname{sign}\!\left(\bar{\rho} - \rho_i^{(\ell)}\right), \qquad \eta_b = 10^{-3}.$$
   *(In standalone multi-wave `TiledModel`, `step.py:277-282`, `router_bias` updates identically per wave bank with $\bar{\rho}_{\text{wave}} = \kappa / K_{\text{bank}}$ against per-position frequency $c_i / (B T)$ and clamps $b_i \in [-0.5, 0.5]$.)* Because $b^{(\ell)}$ enters only $\operatorname{TopK}_\kappa$ and not $\alpha_{b,t,i}^{(\ell)}$, $\nabla_\Theta \mathcal{L}$ remains an **unbiased gradient of pure cross-entropy**.

---

### 5.3 Collision-Free Strided Addressing & Dynamic Neurogenesis (`spawn_tiles`)

A continual learner operating over months or years cannot fix $K = \texttt{tiles\_per\_layer}$ at Day 0. Honey-World implements two complementary neurogenesis operators: offline $2\times$ wave mitosis (`grow.py:split_checkpoint` for standalone `TiledModel`) and live online tile spawning (`MountedFFNPack.spawn_tiles`, `upcycle.py:368-423`).

1. **Injective Strided Slab Addressing (`tile_id`):**
   Let $\mathcal{H}_p = (\ell_0, \ell_1, \dots, \ell_{H-1})$ be pack $p$'s ordered tuple of hooked layers, and fix `layer_stride` $\Lambda = 10,000$. Local tile $i \in \{0, \dots, K-1\}$ at layer $\ell_m$ ($m \in \{0, \dots, H-1\}$) maps to global `PackedSlabStore` ID:
   $$\operatorname{tile\_id}(\ell_m, i) = m \cdot \Lambda + i.$$
   **Invariance Property:** For any dynamic expansion $K \leftarrow K' = K + \Delta K$ ($\Delta K > 0$) satisfying $K' \le \Lambda$, every pre-existing tile $(m, i)$ ($0 \le i < K$) retains its exact global key $m \Lambda + i$ in `L1`, `L2PageStore`, `tiles.slab`, `tiles.idx.json`, and `fast_S`, requiring **zero disk relocation or re-indexing**. (Legacy packs serialized before strided addressing with dense keys $k \in [0, H K)$ are upgraded transparently on `mount_pack` via $k \mapsto \lfloor k/K \rfloor \Lambda + (k \bmod K)$.)

2. **Router Key Cloning & `ProductKeyTileRouter.expand`:**
   When `spawn_tiles(extra_per_layer = \Delta K, jitter = \sigma_{\text{jit}})` ($\sigma_{\text{jit}} = 10^{-3}$) is invoked at training step $t$ or ingestion chunk $c$:
   - *Dense Linear Router:* Ranks existing rows of $W_r^{(\ell)} \in \mathbb{R}^{K \times d}$ by descending $\ell_2$-norm $\pi = \operatorname{argsort}_{\downarrow}(\|w_{r,i}\|_2)$, clones top-norm parent rows $w_{\text{new}, j} = w_{r, \pi_{j \bmod K}} + \epsilon_j$ ($\epsilon_j \sim \mathcal{N}(\mathbf{0}, \sigma_{\text{jit}}^2 I_d)$) for $j \in \{0, \dots, \Delta K - 1\}$, and concatenates $W_r'^{(\ell)} = [W_r^{(\ell)}; W_{\text{new}}] \in \mathbb{R}^{K' \times d}$.
   - *Product-Key Router (`expand`):* Computes new grid side $S' = \lceil \sqrt{K'} \rceil$ and $\Delta S = S' - S$.
     - If $\Delta S = 0$ (i.e. $K' \le S^2$, slack cells already exist in the $S \times S$ outer-sum grid), $K_1, K_2$ are untouched and only the slice bound updates $K \leftarrow K'$.
     - If $\Delta S > 0$ (crossing a square-root boundary, e.g., $K: 4 \to 8 \implies S: 2 \to 3$, verified live in Arm V5-F and V5-H across $S: 2 \to 3 \to 4$), for each codebook $a \in \{1, 2\}$:
       $$K_a' = \begin{bmatrix} K_a \\ \widetilde{K}_a \end{bmatrix} \in \mathbb{R}^{S' \times d_{\text{pk}}}, \qquad (\widetilde{K}_a)_j = (K_a)_{j \bmod S} + \epsilon_{a,j}, \quad \epsilon_{a,j} \sim \mathcal{N}(\mathbf{0}, \sigma_{\text{jit}}^2 I_{d_{\text{pk}}}), \quad j \in \{0, \dots, \Delta S - 1\}.$$
       *Caution on Grid Re-Indexing Across $\Delta S > 0$:* When $S$ increments to $S' = S + \Delta S$, row-major flattening maps index $i < K$ to $(\lfloor i/S' \rfloor, i \bmod S')$ rather than $(\lfloor i/S \rfloor, i \bmod S)$ for $i \ge S$, while rows $0 \dots S-1$ remain bit-identical and aux-free `router_bias` + quantized router Adam moments (`_grow_router_moment`, appending $\Delta S$ zero rows to both `q_int8` and per-row FP16 `scale` tensors) smoothly re-equilibrate load within steps. Furthermore, because every newly addressable tile $i \in [K, K')$ initializes lazily on first L1 fault with $W_{\text{down}} = \mathbf{0}$ and $W_{mo} = \mathbf{0}$, **newly spawned tiles exert zero perturbation on model logits at the moment of neurogenesis**.

---

## 6. Dual-Timescale Tile Memory (Slow SwiGLU + $O(1)$ Token-Level Householder `S_tile`)

### 6.1 Exact Equations of Hybrid `FFNTile`

Each specialist tile (`FFNTile`, `src/honey_world/tiles/upcycle.py:53-107`) combines two coupled memory substrates operating at complementary timescales:
1. **Slow Parametric Weights** ($\theta_{\text{slow}} = \{g_{\text{norm}}, W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}\}$), updated via `INT8 sqrt(v)` AdamW and persisted to `tiles.slab`, encoding permanent domain syntax, APIs, and structural schemas; and
2. **Fast Associative Episodic Weights** ($S \in \mathbb{R}^{r \times r}$ with $r = \texttt{mem\_rank} = 32$, parameterized by $\theta_{\text{fast}} = \{W_{mq}, W_{mk}, W_{mv}, W_{mo}, w_{m\beta}, b_{m\beta}\}$), updated on **every forward pass** via a contractive gated token-level delta rule and held in volatile `L1` / `FFNTileCache.fast_S` ($32^2 \times 4\text{ B} = 4\text{ KiB}$/tile).

**Notation Convention (Batch-First vs Operator Form):** Let $N \ge 1$ tokens be routed to a specific `FFNTile` in the current layer evaluation, stacked row-wise as $X \in \mathbb{R}^{N \times d}$ (with row $n$ denoted $x_n^\top \in \mathbb{R}^{1 \times d}$, where $x_n \in \mathbb{R}^d$ is a column vector). For any weight matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, we write the row-batched linear operator shorthand $W(H) \equiv H W^\top \in \mathbb{R}^{N \times d_{\text{out}}}$ so every matrix dimension is unambiguous.

1. **Tile Pre-RMSNorm:**
   $$H = \operatorname{RMSNorm}(X) = \frac{X}{\sqrt{\frac{1}{d}\sum_{j=1}^d X_{:,j}^2 + \epsilon}} \odot g_{\text{norm}} \in \mathbb{R}^{N \times d}.$$

2. **Slow SwiGLU FFN Branch:**
   With $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d_{\text{ff}} \times d}$ ($\mathcal{N}(0, 0.02^2)$) and $W_{\text{down}} \in \mathbb{R}^{d \times d_{\text{ff}}}$ ($\mathbf{0}$ at Day 0):
   $$Y_{\text{slow}}(H) = W_{\text{down}}\!\Big(\operatorname{SiLU}\!\big(W_{\text{gate}}(H)\big) \odot W_{\text{up}}(H)\Big) = \Big(\operatorname{SiLU}\!\big(H W_{\text{gate}}^\top\big) \odot \big(H W_{\text{up}}^\top\big)\Big) W_{\text{down}}^\top \in \mathbb{R}^{N \times d}.$$

3. **Causal Readout from Prior Episodic State $S_{t-1} \in \mathbb{R}^{r \times r}$:**
   Let $S_{t-1}$ be the tile's fast-weight matrix entering evaluation step $t$ ($S_0 = \mathbf{0}_{r \times r}$). Queries are $\ell_2$-normalized per token row:
   $$Q = \operatorname{norm}_{\ell_2}\!\big(W_{mq}(H)\big) = \operatorname{norm}_{\ell_2}\!\big(H W_{mq}^\top\big) \in \mathbb{R}^{N \times r}, \qquad \|Q_{n,:}\|_2 = 1,$$
   and read out before mutating $S_{t-1}$:
   $$Y_{\text{fast}}(H; S_{t-1}) = W_{mo}\!\left(Q S_{t-1}^\top\right) = \left(Q S_{t-1}^\top\right) W_{mo}^\top \in \mathbb{R}^{N \times d},$$
   where for column vector $q_n = Q_{n,:}^\top \in \mathbb{R}^r$, row $n$ of $Q S_{t-1}^\top$ is $(S_{t-1} q_n)^\top$. The combined tile output is:
   $$Y(X; S_{t-1}) = Y_{\text{slow}}(H) + Y_{\text{fast}}(H; S_{t-1}) \in \mathbb{R}^{N \times d}.$$

4. **Gated Token-Level Batched Delta-Rule Write ($S_{t-1} \mapsto S_t$, `upcycle.py:98-105`):**
   Compute unit-norm keys $K$, unconstrained values $V$, and bounded per-token write gates $\beta$:
   $$K = \operatorname{norm}_{\ell_2}\!\big(W_{mk}(H)\big) = \operatorname{norm}_{\ell_2}\!\big(H W_{mk}^\top\big) \in \mathbb{R}^{N \times r} \quad \left(\|K_{n,:}\|_2 = 1\right),$$
   $$V = W_{mv}(H) = H W_{mv}^\top \in \mathbb{R}^{N \times r}, \qquad \beta = \frac{1}{4}\sigma\!\big(W_{m\beta}(H)\big) = \frac{1}{4}\sigma\!\big(H w_{m\beta}^\top + b_{m\beta}\big) \in \left(0, \frac{1}{4}\right)^{N \times 1}.$$
   Let $E = V - K S_{t-1}^\top \in \mathbb{R}^{N \times r}$ denote the per-token associative prediction residual (error between target value $v_n$ and current memory retrieval $S_{t-1} k_n$). The tile executes an **out-of-place** (autograd-safe) batched delta-rule state update with retention decay $\gamma = 0.95$:
   $$S_t = \gamma S_{t-1} + \frac{1}{N} \Big(\beta \odot \big(V - K S_{t-1}^\top\big)\Big)^\top K \in \mathbb{R}^{r \times r}.$$

**Why Vectorized Token-Level Writes Outperform Chunk-Mean Writes ($1.78\times$ Gain in V6-B):** Written in column-vector outer-product form over routed tokens $n \in \{1, \dots, N\}$ ($k_n = K_{n,:}^\top, v_n = V_{n,:}^\top \in \mathbb{R}^r$, $\beta_n \in (0, 0.25)$):
$$S_t = \gamma S_{t-1} + \frac{1}{N} \sum_{n=1}^N \beta_n \left(v_n - S_{t-1} k_n\right) k_n^\top = S_{t-1}\!\left(\gamma I_r - \frac{1}{N}\sum_{n=1}^N \beta_n k_n k_n^\top\right) + \frac{1}{N}\sum_{n=1}^N \beta_n v_n k_n^\top.$$
A V5-style chunk-mean write collapses $K, V$ to $(\bar{k}, \bar{v})$ prior to outer-product formation, restricting $\operatorname{rank}(\Delta S_t) \le 1$ per forward chunk and smearing distinct symbol bindings within a 256-token window. By contrast, V6-B's batched token-level matrix product $\frac{1}{N}(\beta \odot E)^\top K$ executes in $O(N r^2)$ FLOPs via a single BLAS GEMM while achieving $\operatorname{rank}(\Delta S_t) \le \min(N, r) = 32$, binding up to $r = 32$ orthogonal token associations simultaneously per chunk (`warm - shuf` separation improved from `-0.0086` to **`-0.0153 nats`**, $1.78\times$).

---

### 6.2 Theorem: Contractive Generalized Householder Spectral Stability

**Theorem 2 (Uniform Spectral Boundedness of $S_t$ as $t \to \infty$).** *Consider the fast-weight state recursion*
$$S_t = S_{t-1} A_t + B_t, \qquad A_t = \gamma I_r - \frac{1}{N_t}\sum_{n=1}^{N_t} \beta_{t,n} k_{t,n} k_{t,n}^\top, \qquad B_t = \frac{1}{N_t}\sum_{n=1}^{N_t} \beta_{t,n} v_{t,n} k_{t,n}^\top,$$
*with $S_0 = \mathbf{0}$, retention factor $\gamma = 0.95$, unit keys $\|k_{t,n}\|_2 = 1$, and gated step sizes $\beta_{t,n} = \frac{1}{4}\sigma(z_{t,n}) \in (0, \beta_{\max})$ where $\beta_{\max} = 0.25$. Suppose input activations are bounded such that $\|v_{t,n}\|_2 \le V_{\max} < \infty$ for all $t, n$. Then:*

1. *Every transition operator $A_t$ is symmetric positive definite with eigenvalues strictly bounded in*
   $$0.70 = \gamma - \beta_{\max} < \lambda_{\min}(A_t) \le \lambda_{\max}(A_t) \le \gamma = 0.95 < 1,$$
   *so $\|A_t\|_2 \le \gamma = 0.95$ is a strict contraction without sign inversion.*
2. *For all horizons $t \ge 0$ (including $t \to \infty$ over unbounded streaming context $L \to \infty$), the spectral norm and Frobenius norm of $S_t$ satisfy:*
   $$\|S_t\|_2 \le \frac{\beta_{\max} V_{\max}}{1 - \gamma} = 5\, V_{\max}, \qquad \|S_t\|_F \le \sqrt{r}\,\|S_t\|_2 \le 5\sqrt{r}\,V_{\max}.$$

*Proof.* Let $M_t = \frac{1}{N_t} \sum_{n=1}^{N_t} \beta_{t,n} k_{t,n} k_{t,n}^\top$. Clearly $M_t^\top = M_t$. For any unit vector $u \in \mathbb{R}^r$ ($\|u\|_2 = 1$),
$$0 \le u^\top M_t u = \frac{1}{N_t}\sum_{n=1}^{N_t} \beta_{t,n} (k_{t,n}^\top u)^2 \le \frac{1}{N_t}\sum_{n=1}^{N_t} \beta_{t,n} \|k_{t,n}\|_2^2 \|u\|_2^2 < \beta_{\max} = 0.25.$$
By Weyl's inequalities on $A_t = \gamma I_r - M_t$, $\lambda_j(A_t) = \gamma - \lambda_{r+1-j}(M_t) \in (\gamma - \beta_{\max}, \gamma] = (0.70, 0.95]$, proving $A_t \succ 0$ and $\|A_t\|_2 = \max_j |\lambda_j(A_t)| \le \gamma = 0.95$. Next, by the triangle inequality and $\|v k^\top\|_2 = \|v\|_2 \|k\|_2$:
$$\|B_t\|_2 \le \frac{1}{N_t}\sum_{n=1}^{N_t} \beta_{t,n} \|v_{t,n}\|_2 \|k_{t,n}\|_2 \le \beta_{\max} V_{\max} = 0.25\, V_{\max}.$$
By sub-multiplicativity, $\|S_t\|_2 \le \|S_{t-1}\|_2 \|A_t\|_2 + \|B_t\|_2 \le \gamma \|S_{t-1}\|_2 + \beta_{\max} V_{\max}$. Unrolling the geometric series from $\|S_0\|_2 = 0$ yields $\|S_t\|_2 \le \beta_{\max} V_{\max} \sum_{j=0}^{t-1} \gamma^j < \frac{\beta_{\max} V_{\max}}{1 - \gamma} = \frac{0.25}{0.05} V_{\max} = 5 V_{\max}$. $\blacksquare$

*(Note: When sequential per-token updates $S \leftarrow S(I_r - \beta_n k_n k_n^\top) + \beta_n v_n k_n^\top$ are used as in `DeltaPheromoneField` (`delta_pheromone.py:160-166`, Gated DeltaNet / Yang et al. 2025), each elementary factor $I_r - \beta_n k_n k_n^\top$ is a relaxed Householder contraction with spectrum $\{1 - \beta_n, 1, \dots, 1\} \subset (0.75, 1]$, whose product with $(1-\rho)$ decay satisfies the same uniform contraction guarantee.)*

---

### 6.3 Sliding-Window `ingest_long_context` & Cross-Window Episodic BPTT (`train_episode_step`)

1. **Eviction-Persistent Sliding-Window Ingestion (`ingest_long_context`, `upcycle.py:805-875`):**
   Given an arbitrarily long multi-file repository token sequence $x_{1:L}$ ($L \gg W$), `ingest_long_context(input_ids, window=W, stride=s, auto_spawn_every_chunks=M_{\text{spawn}})` (defaults $W = 1024, s = 512$) advances pointer $p_m = m \cdot s$ for $m = 0, 1, \dots, \lceil \max(0, L - W)/s \rceil$ under `@torch.no_grad()`, passing each slice $x_{[p_m : \min(p_m + W, L)]}$ through the frozen trunk and mounted packs:
   - Peak attention KV/activation memory per chunk is strictly bounded by $O(W \cdot d)$ — historical KV-caches are discarded after every window!
   - Every visited tile updates $S_t$ via Section 6.1. Whenever LRU paging evicts tile $i$ from L1 `FFNTileCache.tiles`, `evict(i)` stashes `self.fast_S[i] = tile.S.detach().cpu()` (`4 KiB`) and `get(i)` reloads `tile.S` on future page-ins (`upcycle.py:290-311`).
   - Optionally, every $M_{\text{spawn}}$ chunks, `pack.spawn_tiles(2)` expands per-layer tile capacity on the fly as episodic context volume grows (verified in Arm V5-B: $8,005$ tokens across $15$ windows, $3$ auto-spawn events growing $10 \to 16$ tiles/layer, $58$ active memory tiles with bounded `mean_s_norm = 1.2555`).

2. **2-Chunk Cross-Window Episodic BPTT (`train_episode_step`, `upcycle.py:778-803`):**
   Because $W_{mo} = \mathbf{0}$ at initialization, single-chunk training (`reset_mem=True` per window) only ever queries $S_0 = \mathbf{0}$ on the first visit of each tile in a step, giving weak or zero cross-window retrieval pressure. `train_episode_step(chunk1, chunk2)` trains $\theta_{\text{fast}}$ directly for cross-window recall across **evicted attention horizons**:
   - **Step 1 (Reset & Pin):** Set $S_i^{(0)} = \mathbf{0}$ for all tiles $i$ and call `begin_training_pin()`.
   - **Step 2 (Context Write Pass on `chunk1`):** Run `self.trunk(input_ids=chunk1)` *with autograd enabled* (discarding `chunk1`'s output logits and `chunk1`'s attention KV-cache). Visited tiles $i \in \mathcal{V}_1$ construct differentiable computation graphs $S_i^{(1)}\!\left(\text{chunk1};\, W_{mk,i}, W_{mv,i}, w_{m\beta,i}, b_{m\beta,i}\right) \neq \mathbf{0}$.
   - **Step 3 (Disjoint-KV Query Pass on `chunk2`):** Run `out2 = self.trunk(input_ids=chunk2)` with **zero attention access to `chunk1`**. Visited tiles $i \in \mathcal{V}_1 \cap \mathcal{V}_2$ read $Y_{\text{fast}}(\text{chunk2}; S_i^{(1)}) = (Q^{(2)} (S_i^{(1)})^\top) W_{mo,i}^\top$.
   - **Step 4 (Cross-Window Adjoint):** Minimize $\mathcal{L}_2 = \operatorname{CE}(\operatorname{logits}_2[:, :-1], \text{chunk2}[:, 1:])$. Reverse-mode differentiation propagates exact cross-window write credit across the $S_i^{(1)}$ fast-weight bridge:
     $$\frac{\partial \mathcal{L}_2}{\partial W_{mo, i}} = \left(\frac{\partial \mathcal{L}_2}{\partial Y_{\text{fast}, i}^{(2)}}\right)^\top \!\left(Q_i^{(2)} \big(S_i^{(1)}\big)^\top\right), \qquad \frac{\partial \mathcal{L}_2}{\partial S_i^{(1)}} = \left(\left(\frac{\partial \mathcal{L}_2}{\partial Y_{\text{fast}, i}^{(2)}}\right) W_{mo, i}\right)^\top Q_i^{(2)} + \gamma \left(\frac{\partial \mathcal{L}_2}{\partial S_i^{(2)}}\right) \dots$$
     $$\frac{\partial \mathcal{L}_2}{\partial \theta_{\text{write}, i}} = \sum_{a,b=1}^r \left(\frac{\partial \mathcal{L}_2}{\partial S_i^{(1)}}\right)_{a,b} \frac{\partial \big(S_i^{(1)}\big)_{a,b}}{\partial \theta_{\text{write}, i}}, \qquad \theta_{\text{write}, i} \in \{W_{mk,i}, W_{mv,i}, w_{m\beta,i}, b_{m\beta,i}\}.$$

---

## 7. Memory-Hierarchy Paging, Quantized Storage & Eviction-Safe Optimization

### 7.1 Three-Tier Virtual-Memory Hierarchy (`L1` $\leftrightarrow$ `L2` $\leftrightarrow$ `L3`)

Honey-World manages arbitrarily large tile pools through an explicit OS-inspired three-tier inclusive/write-back virtual-memory hierarchy (`src/honey_world/tiles/pager.py` and `upcycle.py:231-329`):

| Tier | Class | Backing Medium | Capacity | Stored Payload Format | Eviction & Write-Back Policy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L1** | `FFNTileCache` / `ResidentCache` | Active Compute Device (`cuda` VRAM or `cpu` RAM) | $R = \texttt{resident\_tiles}$ (e.g., $2\text{–}16$ tiles; dynamically pinned during V6 backward) | Instantiated FP32 `nn.Module` weights + active INT8 `sqrt(v)` Adam state + live `S_tile` | LRU (`dict` head), skipping `_pinned` set when `pin_active=True`; stashes `S_tile` in `fast_S`; writes back to L2 **iff** `idx in dirty` |
| **L2** | `L2PageStore` | Unpinned Host CPU RAM | $C_{\text{L2}} = \texttt{l2\_tiles}$ (e.g., $16\text{–}64$ tiles) | CPU-resident quantized weight dicts (`__q4__` / `__q8__` or FP32) + CPU INT8 Adam tuples | Write-back LRU cache; absorbs L1 evictions with **0 disk syscalls**; flushes to L3 only on L2 capacity eviction or `flush()` |
| **L3** | `PackedSlabStore` | Non-Volatile Disk (NVMe SSD) | $N_{\text{disk}} \le M_{\text{disk}} / B_{\text{tile}}$ ($10^3 \to 10^6+$ tiles) | Contiguous 4 KiB-aligned binary `tiles.slab` + JSON offset directory `tiles.idx.json` | In-place slot reuse (`r+b` seek) when `len(raw) <= cap`; 4 KiB-aligned `+12.5%` headroom append otherwise; offline `compact()` |

**L3 4 KiB-Aligned Slot Reuse Equation (`PackedSlabStore.save`, `pager.py:242-263`):**  
Let $\ell = \operatorname{len}(\text{raw})$ be the serialized byte length of tile $i$'s record `{"weights": ..., "adam": ..., "seed": ...}`. If tile $i$ already possesses an entry $[\text{offset}_i, \ell_{\text{old}}, \text{cap}_i]$ in `tiles.idx.json` with $\ell \le \text{cap}_i$, `PackedSlabStore` seeks directly to $\text{offset}_i$ and overwrites $\ell$ bytes in-place (`O(1)` sequential write, zero file growth). On initial allocation (or if lazy Adam moment creation causes $\ell > \text{cap}_i$), it allocates a 4,096-byte NVMe page-aligned slot with $12.5\%$ ($\lfloor \ell / 8 \rfloor$) slack headroom:
$$\operatorname{cap}(\ell) = \left\lceil \frac{\ell + \lfloor \ell / 8 \rfloor}{4096} \right\rceil \times 4096,$$
preventing repeated reallocation on minor dictionary metadata fluctuations, while `PackedSlabStore.compact()` reclaims any superseded slots via atomic rename.

---

### 7.2 Eviction-Safe Exact Backward (`begin_training_pin` / `unpin_and_trim`)

**The Multi-Layer LRU Eviction Hazard (V5 Bug):** Consider a forward pass over $H = 4$ hooked layers (`20..23`) visiting $8$ tiles per layer ($|\mathcal{V}_{\text{step}}| = 32$ distinct tiles) with L1 capacity $R = 8$. During forward execution of layers $21\text{–}23$, an unpinned LRU cache evicts the $24$ tiles visited in layers $20\text{–}22$ (`dirty` is still empty during forward, so they are dropped from `cache.tiles`). When `_step_from_loss()` subsequently collects active tile parameters via `for tid, tile in pack.cache.tiles.items()` (`upcycle.py:666`), all $24$ evicted tiles from layers $20\text{–}22$ are missing! Thus $\nabla_{\theta_i} \mathcal{L}$ is computed and applied **only** for the last $R = 8$ tiles (layer $23$), starving early layers completely.

**Proposition 3 (V6 Eviction-Safe Pinning Completeness & Post-Step Memory Restoration).** *Let $\mathcal{V}_{\text{step}} = \bigcup_{\ell \in \mathcal{H}_p} \bigcup_{b,t} \{\operatorname{tile\_id}(\ell, i) : i \in \mathcal{I}_{b,t}^{(\ell)}\}$ be the set of all tiles visited during a training step (`train_step` or `train_episode_step`). Under the `begin_training_pin()` $\dots$ `finally: unpin_and_trim()` protocol (`upcycle.py:252-296, 756-776`):*

1. *Every visited tile $u \in \mathcal{V}_{\text{step}}$ is inserted into `_pinned` upon `get(u)` and cannot be selected as an eviction victim (`victim = next((k for k in tiles if k not in _pinned), None)`) while `pin_active == True`, while any unvisited stale resident tile $w \notin \mathcal{V}_{\text{step}}$ is evicted first whenever $|\texttt{tiles}| \ge R$.*
2. *At the moment `_step_from_loss()` executes, $\mathcal{V}_{\text{step}} \subseteq \operatorname{keys}(\texttt{cache.tiles})$ with $100\%$ exact reverse-mode gradient coverage across all hooked layers $\ell \in \mathcal{H}_p$, and peak step residency is bounded by*
   $$|\texttt{cache.tiles}|_{\text{step}} \le \max\!\Big(R,\; |\mathcal{V}_{\text{step}}|\Big) \le \max\!\Big(R,\; H \cdot \min(K,\, B \cdot T \cdot \kappa)\Big),$$
   *which is strictly independent of total disk capacity $K \to \infty$ once $K \ge B T \kappa$.*
3. *Upon exiting the `try/finally` block (including on skipped steps or exceptions), `unpin_and_trim()` flushes dirty updated tiles to `L2PageStore` and restores $|\texttt{cache.tiles}| \le R$.*

*(Comparison with Standalone 2-Phase Wave Streaming, `tiles/step.py:92-193`):* In the standalone `TiledModel`, even the factor $|\mathcal{V}_{\text{step}}|$ is eliminated from L1 residency by splitting training into **Phase A** (`no_grad` forward wave streaming storing only $[B, T, d]$ wave boundary activations $u_w$ and discrete routes $rw$) and **Phase B** (streaming tiles **one by one** in reverse wave order, recomputing each tile's local autograd subgraph and immediately stepping `adam_step`), holding strictly $\le R$ (even $R = 1$ or $2$) tiles in RAM throughout backward!

---

### 7.3 Per-Row FP16-Scaled Unsigned `INT8 sqrt(v)` Paged AdamW

For a trainable parameter matrix $P \in \mathbb{R}^{M \times C}$, standard FP32 AdamW maintains $(m, v) \in \mathbb{R}^{M \times C} \times \mathbb{R}^{M \times C}$ ($8\text{ B/param}$). Naive symmetric INT8 absmax quantization of $v$ fails catastrophically: because $v_{i,j} \approx \mathbb{E}[g_{i,j}^2] \ge 0$ spans $[10^{-16}, 10^0]$, any entry satisfying $v_{i,j} < \frac{1}{254} \max_c v_{i,c}$ quantizes to $0$, causing division by $\epsilon = 10^{-8}$ in $\hat{m}_{i,j} / (\sqrt{\hat{v}_{i,j}} + \epsilon)$ and `NaN` divergence (`tiles-v4-local-cpu-s7`).

Honey-World's paged optimizer (`src/honey_world/tiles/pager.py:13-124`) resolves both cross-row outlier masking and small-variance zero-underflow via **per-row FP16 scaling** combined with the **square-root domain transform** $\phi(v) = \sqrt{\max(v, 0)}$:

1. **First Moment $m \in \mathbb{R}^{M \times C}$ (Per-Row Symmetric Signed INT8):**
   $$s_{m, i} = \operatorname{FP16}\!\left(\frac{1}{127} \max_{1 \le j \le C} |m_{i,j}|\right), \qquad q_{m, i, j} = \begin{cases} \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{m_{i,j}}{\max(s_{m,i}, 10^{-30})}\right), -127, 127\right) & s_{m,i} > 0, \\ 0 & s_{m,i} = 0, \end{cases}$$
   with $q_m \in \mathbb{Z}_{[-127, 127]}^{M \times C}$ (`torch.int8`), $s_m \in \mathbb{F}_{16}^{M \times 1}$, and dequantization $\tilde{m}_{i,j} = q_{m,i,j} \cdot \operatorname{FP32}(s_{m,i})$.

2. **Second Moment $v \in \mathbb{R}_{\ge 0}^{M \times C}$ (Per-Row Unsigned `INT8 sqrt(v)`):**
   Let $u_{i,j} = \sqrt{\max(v_{i,j}, 0)}$. Note that $u$ compresses dynamic range quadratically ($[10^{-16}, 1] \mapsto [10^{-8}, 1]$, directly quantizing the exact quantity $\sqrt{v}$ that enters the AdamW denominator!) and uses all $128$ non-negative levels $\{0, \dots, 127\}$ of `int8`:
   $$s_{v, i} = \operatorname{FP16}\!\left(\frac{1}{127} \max_{1 \le j \le C} u_{i,j}\right), \qquad q_{v, i, j} = \begin{cases} \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{u_{i,j}}{\max(s_{v,i}, 10^{-30})}\right), 0, 127\right) & s_{v,i} > 0, \\ 0 & s_{v,i} = 0, \end{cases}$$
   stored with sign-tagged scale $\tilde{s}_{v, i} = -s_{v, i} \le 0$ and unpacked as:
   $$\tilde{v}_{i,j} = \Big(q_{v,i,j} \cdot \big(-\operatorname{FP32}(\tilde{s}_{v,i})\big)\Big)^2 \ge 0.$$
   **Dynamic-Range Advantage:** The smallest non-zero representable variance in row $i$ improves from $\approx \frac{1}{127} v_{i,\max}$ (linear INT8, $7.87 \times 10^{-3} v_{i,\max}$) to $\left(\frac{1}{127}\sqrt{v_{i,\max}}\right)^2 = \frac{1}{16,129} v_{i,\max}$ (**$127\times$ finer variance resolution near zero**), completely eliminating `NaN` spikes!

3. **Clipped Decoupled AdamW Step (`adam_step`, `pager.py:98-124`):**
   Given gradients $\mathcal{G}$ clipped globally/per-tile via $g \leftarrow g \cdot \min\!\big(1, \frac{G_{\max}}{\|g\|_2 + 10^{-8}}\big)$, step counter $t \leftarrow t + 1$, and bias corrections $b_1(t) = 1 - \beta_1^t, b_2(t) = 1 - \beta_2^t$ ($\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$):
   $$m_t = \beta_1 \tilde{m}_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 \tilde{v}_{t-1} + (1 - \beta_2) (g_t \odot g_t),$$
   $$P_t = \left(P_{t-1} - \frac{\eta}{b_1(t)} \frac{m_t}{\sqrt{v_t} / \sqrt{b_2(t)} + \epsilon}\right) (1 - \eta \lambda_{\text{wd}}),$$
   followed by immediate re-quantization of $(m_t, v_t)$. Total optimizer memory per parameter is $2 \times \left(1 + \frac{2}{C}\right)$ bytes ($=\mathbf{2.004\text{ B/param}}$ at $C = 896$, a **$3.99\times$ reduction** over FP32 AdamW).

---

### 7.4 Group-64 Nibble-Packed INT4 & Per-Row INT8 Slab Quantization

When a dirty `FFNTile` is evicted from L1 (`FFNTileCache.evict`, `upcycle.py:180-228, 307-318`), any 2D weight tensor $W \in \mathbb{R}^{M \times C}$ with $M \cdot C \ge 1024$ (`w_gate`, `w_up`, `w_down`, `w_mq`, `w_mk`, `w_mv`, `w_mo`) is compressed before entering L2/L3 according to `slab_bits` $\in \{0, 8, 4\}$:

1. **Per-Row Signed INT8 (`slab_bits = 8` / `--quantize-slab`):**
   $$s_i = \operatorname{FP16}\!\left(\frac{1}{127}\max_{1 \le j \le C}|W_{i,j}|\right), \quad s_{i,\text{safe}} = \max(\operatorname{FP32}(s_i), 10^{-8}), \quad Q_{i,j} = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{W_{i,j}}{s_{i,\text{safe}}}\right), -127, 127\right) \in \mathbb{Z}_{[-127,127]},$$
   dequantizing on L1 page-in via $\widehat{W}_{i,j} = \operatorname{FP32}(Q_{i,j}) \cdot \operatorname{FP32}(s_i)$. Raw storage cost: $1 + \frac{2}{C} \approx \mathbf{1.002\text{ B/param}}$ ($3.99\times$ smaller than FP32).

2. **Group-64 Nibble-Packed INT4 (`slab_bits = 4`):**
   Pad $W$ on the right by $p = (-C) \bmod 64$ zero columns to $\widetilde{W} \in \mathbb{R}^{M \times C_{\text{pad}}}$ ($64 \mid C_{\text{pad}}$) and reshape into $G = \frac{M \cdot C_{\text{pad}}}{64}$ contiguous groups $w_g \in \mathbb{R}^{64}$ ($g \in \{0, \dots, G-1\}$). Compute per-group FP16 absmax scale over symmetric 4-bit range $\{-7, \dots, +7\}$:
   $$s_g = \max\!\left(\frac{1}{7}\max_{0 \le m < 64} |w_{g,m}|,\; 10^{-8}\right) \in \mathbb{F}_{16}, \qquad u_{g,m} = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{w_{g,m}}{\operatorname{FP32}(s_g)}\right), -7, 7\right) + 8 \in \{1, \dots, 15\}.$$
   Pack each pair of unsigned 4-bit nibbles $(u_{g, 2c}, u_{g, 2c+1})$ ($c \in \{0, \dots, 31\}$) into one `uint8` byte:
   $$B_{g, c} = \big(u_{g, 2c} \ll 4\big) \;\mathbin{\vert}\; u_{g, 2c+1} \in \{0, \dots, 255\},$$
   and dequantize transparently on L1 fault via bitwise shift-and-mask:
   $$\hat{u}_{g, 2c} = (B_{g,c} \gg 4) \mathbin{\&} \texttt{0xF}, \qquad \hat{u}_{g, 2c+1} = B_{g,c} \mathbin{\&} \texttt{0xF}, \qquad \widehat{w}_{g,m} = (\hat{u}_{g,m} - 8) \cdot \operatorname{FP32}(s_g),$$
   reshaping to $[M, C_{\text{pad}}]$ and slicing `[:, :C]`.  
   **Exact Storage Density:** Every 64 parameters require $32\text{ B}$ (`uint8` packed nibbles) $+ 2\text{ B}$ (`float16` scale) $= 34\text{ B}$, i.e., **`0.53125 B/param`** raw ($\approx \mathbf{0.56\text{ B/param}}$ on disk including unquantized 1D `RMSNorm`/`w_mbeta` vectors, `torch.save` container framing, and 4 KiB-aligned `+12.5%` slab slot padding — $>7.1\times$ weight compression vs FP32).

---

### 7.5 Explicit Asymptotic Memory & I/O Complexity Bounds

Let $N_{\text{trunk}}$ be frozen trunk parameters, $H = |\mathcal{H}_p|$ hooked layers, $K$ tiles per layer ($N_{\text{spec}} = H K P_{\text{tile}}$ total specialist parameters, where $P_{\text{tile}} = 3 d d_{\text{ff}} + d + (4 d r + d + 1)\mathbb{I}[r>0]$), $R$ L1 resident tile capacity, $C_{\text{L2}}$ L2 capacity, $W$ active sliding-window size, and $L$ total episodic stream length.

| Resource Dimension | Monolithic Dense Transformer | Honey-World Upcycled Architecture (V6) | Asymptotic Scaling in $(K, L)$ |
| :--- | :--- | :--- | :--- |
| **Active Device RAM (Inference / Streaming)** | $\Theta\big((N_{\text{trunk}} + N_{\text{spec}}) + L d L_{\text{trunk}}\big)$ | $N_{\text{trunk}}^{\text{INT8}} + O\!\left(R \cdot P_{\text{tile}} + H d_{\text{pk}}\sqrt{K} + N_{\text{mem}} r^2 + W d L_{\text{trunk}}\right)$ | **$O(R)$ tile weights, $O(\sqrt{K})$ router, $O(1)$ in $L$** |
| **Active Device RAM (Continual Training Step)** | $\Theta\big(16(N_{\text{trunk}} + N_{\text{spec}}) + B T d L_{\text{trunk}}\big)$ | $N_{\text{trunk}}^{\text{INT8}} + O\!\Big(\max(R, |\mathcal{V}_{\text{step}}|) P_{\text{tile}} + H d_{\text{pk}}\sqrt{K} + B T d L_{\text{trunk}}\Big)$ | **$O(\min(H K,\; R + H B T \kappa))$** ($O(R)$ in 2-phase `TiledModel`) |
| **Per-Layer Router Params & FLOPs/Token** | $\Theta(d \cdot K)$ | $2 d d_{\text{pk}} + 2 \lceil\sqrt{K}\rceil d_{\text{pk}}$ params; $O(d d_{\text{pk}} + \sqrt{K} d_{\text{pk}} + K)$ FLOPs | **$O(\sqrt{K})$ parameters** |
| **Per-Tile Episodic Context State** | $\Theta(L \cdot d)$ KV-cache | $r^2 \times 4\text{ B} = 32^2 \times 4\text{ B} = \mathbf{4,096\text{ B/tile}}$ | **$O(1)$ wrt $L \to \infty$** |
| **NVMe Disk Footprint (`tiles.slab`)** | $4.0\text{ B/param}$ (infer) / $12.0\text{ B/param}$ (FP32+Adam) | **$0.531\text{–}0.56\text{ B/param}$** (INT4 infer) / **$\approx 2.56\text{–}3.01\text{ B/param}$** (INT4/INT8 + `INT8 sqrt(v)` Adam) | Linear in $N_{\text{disk}}$ on cheap NVMe ($1\text{T}$ infer $\approx 560\text{ GB}$) |
| **NVMe I/O Reads & Writes per Step** | N/A (must fit in RAM or OS swap-thrash) | **$0$** when $I_k = 0$ (surprise-skipped) or $\mathcal{V}_{\text{step}} \subseteq \text{L1} \cup \text{L2}$; else $\le |\mathcal{V}_{\text{step}} \setminus (\text{L1} \cup \text{L2})|$ sequential 4 KiB-aligned reads | Amortized $\to 0$ under locality & L2 caching |

---

## 8. Inference & Empirical Synthesis

### 8.1 End-to-End Autoregressive Decode Pipeline

At inference time (`UpcycledTiledCoder.generate_code`, `upcycle.py:877-887`, optionally preceded by `ingest_long_context`), Honey-World fuses three memory horizons in a single autoregressive pass:

1. **Pre-Prompt Infinite-Horizon Compression (`ingest_long_context`):** Any multi-file workspace context $x_{-L_{\text{hist}} : 0}$ exceeding the prompt window is streamed in sliding windows $(W=1024, s=512)$ under `no_grad`, populating contractive $32 \times 32$ fast-weight matrices $\{S_{p,i}\}$ in `L1` and `FFNTileCache.fast_S` (`4 KiB`/tile) while discarding old attention KV states.
2. **Prompt Prefill ($x_{1:T_0}$):** The active prompt runs through the frozen (optionally dynamic INT8) trunk $\mathcal{T}_{\Theta_0}$, populating native GQA `past_key_values` (incorporating $\sum_p \operatorname{LoRA}_{p,Q/V}^{(\ell)}$ on hooked layers) while updating and reading $\{S_{p,i}\}$ across routed specialist tiles.
3. **Incremental Token-by-Token Decode ($t = T_0, T_0+1, \dots, T_0 + T_{\text{new}} - 1$):**
   For each newly sampled token $x_t \in \mathcal{V}_{\text{BPE}}$ ($[1, 1]$ tensor):
   - Trunk linear layers execute vectorized INT8 dynamic GEMMs (`_DiffDynamicLinear` with autograd disabled, skipping `_QuantizedLinearFn` overhead and achieving **`1.67×` faster CPU decode**: `15.48s → 9.30s` on `Qwen2.5-Coder-0.5B`).
   - GQA attention appends the single new $(k_t^{(\ell)}, v_t^{(\ell)})$ pair (with $\Delta V_p^{(\ell)}$ adapted) to `past_key_values` in $O(t)$ time.
   - At each hooked layer $\ell \in \mathcal{H}_p$, `ProductKeyTileRouter` selects $\kappa = 2$ tiles for $h_t^{(\ell)}$; `FFNTileCache.get()` fetches them from L1 (or pages and dequantizes INT4/INT8 weights from L2/L3 while reattaching `fast_S`); `FFNTile` computes slow SwiGLU + fast readout $W_{mo}(q_t S_{t-1}^\top)$ and updates $S_t$ in-place (`N=1` token delta rule); `pack_gates` scales by $\sigma(w_{g,p}^{(\ell)} h_t^{(\ell)} + b_{g,p}^{(\ell)})$; and the residual stream advances $h'^{(\ell)}_t = h^{(\ell)}_t + \sum_p g_p^{(\ell)} \Delta_p^{(\ell)}$.
   - *(Note on Standalone Byte-Tiled Decode, `tiles/infer.py:217-299`):* In `generate_fast()`, per-wave incremental prefix caching `_step_one_wave_cache` combined with `sticky_decode_span = 16` reuses the routed tile set across $16$-byte Intra-Line spans (re-routing immediately on newline `0x0A` or span boundary), accelerating 2-core CPU decode **`1.90×`** up to **`345.0 tok/s`**.

---

### 8.2 Consolidated Empirical Results Ledger (V3 $\rightarrow$ V6)

All measurements below are verbatim logged runs from `findings/INFERENCE-LOG.md` executed under hardware memory enforcement (`honey_world.bounded` Windows Job Objects / Linux `RLIMIT_AS` + `/proc/<pid>/status` `VmHWM` peak RSS):

| Gen / Arm | Run / Checkpoint ID | Architecture & Key Levers | Hardware & Peak RAM / Commit | Primary Quantitative Outcome | Key Falsifier / Invariant Verified |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **V2 / P4** | `tiles-p4-1b-k1017-s7` | `1.000B` byte-tiled ($1,017$ tiles, `resident=2`, `L2=16`, `chunk=32`, `M=16`) | GPU + Host, **`2,941 MiB`** | **`1.96 s/step`** ($7.6\times$ faster), **`7` SSD reads** ($1,199\times$ fewer), `479` writes | 1B params train with $>0.5\text{ GiB}$ headroom under $3.5\text{ GiB}$ cap |
| **V3 / Champ** | `tiles-v3-k256-cont-s7` (Ph. 4) | `251.89M` ($256$ tiles, 5-rung mitosis, `DiffRoute` + `AuxFreeBalance`, 4H-ALiBi) | GPU + Host, **`3,355 MiB`** | **`1.3291 bpb`** on 6-family `gi-flowers-v2`; `37.2–68.2 tok/s` | Monotonic 5-rung law (`1.7082 → 1.3291 bpb`); exact `UNKNOWN` abstention |
| **V3 / 0.5B** | `tiles-grow-v3-k256-to-k512-s7` | `503.68M` ($512$ tiles, $31.8\times$ parent capacity, `resident=2`, `L2=8`) | GPU + Host, **`3,473 MiB`** | **`1.4120 bpb`** at flat **`3.288 s/step`** ($O(1)$ step time vs tile count) | Half-billion parameter training under $3.5\text{ GiB}$ commit cap |
| **V4-E** | `tiles-v42-md-base` + `python-specialist` | `3.98M` base + `8`-tile frozen-base specialist pack (`5.94M` total) vs unfrozen ctrl | 2-core CPU, **`447 MiB` RSS** | **`-0.8181 bpb`** Python gain (**`94.4%`** of unfrozen `-0.8669`) in `12.5%` less RAM | **`+0.000000 bpb`** Markdown drift on unmount (vs **`+0.3566 bpb`** unfrozen forgetting) |
| **V4-B** | `tiles-v42-v4b-gated-s7` | Surprise-gated plasticity (`--surprise-threshold 4.25`) vs `0.0` control | 2-core CPU, **`501 MiB` RSS** | **`2.93×` faster wall-clock** (`90.5s` vs `265.6s`), **`3.12×` bpb drop/update** | Skipping $86.8\%$ low-surprise backward steps boosts update efficiency $3.12\times$ |
| **V4.3** | `tiles-v43-ladder-k32-s7` | `7.93M` ($32$ tiles, 3-rung CPU ladder, `INT8 sqrt(v)` Adam, `PackedSlabStore`) | 2-core CPU, **`584 MiB` RSS** | **`1.3141 bpb`** in `10m 56s`; **`61.8–345.0 tok/s`** (`sticky_span=16`) | `pages_read = 0` steady-state L2 hit rate; exact `UNKNOWN` & trace schemas |
| **V5-A/B** | `qwen-honey-v5a-lr1e4` | Frozen `Qwen2.5-Coder-0.5B` + hybrid pack (`4 → 10 → 16` tiles/layer) | 2-core CPU, **`4,050 MiB`** | Fluent Python + streamed **`8,005` tokens** ($15$ windows, $3$ auto-spawns) | Contractive `S_tile` bounded at **`mean_s_norm = 1.2555`** across 64 tiles |
| **V5-C (R1→R2)** | `PY_V5E + SQL_GATED` | Co-mounted Python & SQL packs + per-layer `pack_gates` + `--surprise-gate 1.0` | 2-core CPU, **`4,005 MiB`** | `py = 3.4104` (`-0.0457`), `sql = 1.4060` (`-0.4663`), beating bare trunk on **both** | **`98.6%`** cross-domain interference cut; **`0.00000000`** `unmount_all()` drift |
| **V5-G / H** | `qwen-honey-q8-v5g` & `v5h-200` | `ProductKeyTileRouter` + per-row **INT8 `.slab`** + `200` steps (`4 → 12` tiles/L) | 2-core CPU, **`3,885–4,408 MiB`** | **`2.31×` smaller NVMe `.slab`** (`259 → 112 MiB`, `-410 MiB` RAM); **`-0.1556 nats`** (`-14.4%` ppl) | Seamless `spawn_tiles` across PK `side = 2 → 3 → 4` boundaries ($48$ tiles in `168 MiB`) |
| **V6-A** | `qwen-honey-v6a-lr3e5` | `begin_training_pin()` / `unpin_and_trim()` + DeepSeek-V3 aux-free `router_bias` | 2-core CPU, **`4,948 MiB`** | **`96.9%` (`31 / 32`) active trained tiles across all 4 layers** (`[8, 7, 8, 8]`), `-0.0207 nats` | Eliminated V5's `0/8` layer-20 forward LRU eviction starvation |
| **V6-B** | `qwen-episodic-v6b` | Token-level batched delta-rule `S_tile` + `train_episode_step(chunk1, chunk2)` | 2-core CPU | **`warm - shuf = -0.0153 nats`** (`1.0249` vs `1.0402`, zero shared KV-cache) | **`1.78×` stronger** content-specific episodic recall vs V5 chunk-mean `-0.0086` |
| **V6-C** | `ContinualDaemon --once` | Live file-watch (`18` `.py` files) + `75%/25%` `replay.pt` + EMA surprise gate | 2-core CPU | Scanned `18` modules, ran `4` steps, **skipped `50%`**, saved `replay.pt` + INT8 slab | End-to-end autonomous local continual pretraining loop verified |
| **V6-D + Q4** | `qwen-honey-v6d-int8trunk` + `f281656` | `_DiffDynamicLinear` INT8 trunk + group-64 packed **INT4 `.slab`** (`slab_bits=4`) | 2-core CPU | **`1.67×` faster CPU decode** (`15.48s → 9.30s`); **`0.531 B/param`** raw INT4 slab ($\ge 2.2\times <$ FP32 in tests) | Exact input-activation autograd through quantized INT8 frozen trunk + INT4 reload |

---

### 8.3 Open Theoretical & Systems Frontiers for $100\text{B} \rightarrow 1\text{T}$ Local Scale

Scaling Honey-World from $0.5\text{B}\text{–}1.0\text{B}$ verified checkpoints to $N_{\text{disk}} \in [10^{11}, 10^{12}]$ addressable parameters on a single consumer laptop or workstation ($16\text{–}32\text{ GiB}$ host RAM, $1\text{–}2\text{ TB}$ PCIe Gen4/Gen5 NVMe SSD at $7\text{–}14\text{ GB/s}$) opens five concrete mathematical and systems frontiers:

1. **Exact Sub-Linear Factored Top-$\kappa$ Product-Key Search ($O(\sqrt{K}) \text{ Compute}$):**
   Currently `ProductKeyTileRouter.forward` achieves $O(\sqrt{K})$ parameters ($2 S d_{\text{pk}}$) while materializing the $S \times S$ outer sum `s1.unsqueeze(-1) + s2.unsqueeze(-2)` in $O(K)$ scalar additions. Because $(u, v) \mapsto s_{1,u} + b_{uS+v}^{(1)} + s_{2,v}$ is additively separable when biases are factored or bounded ($|b_i| \le B_{\max}$), selecting the top-$m$ candidates of $s_1$ and $s_2$ independently ($m = \lceil \sqrt{\kappa} \rceil + c$) reduces **both** parameter memory and routing FLOPs strictly to $O(d d_{\text{pk}} + \sqrt{K} \log m + m^2)$, enabling million-tile ($K = 10^6, S = 10^3$) per-layer pools in $< 50\,\mu\text{s}$ on CPU.

2. **Cross-Layer Lookahead Prefetching & Direct Asynchronous NVMe DMA (`io_uring` / `O_DIRECT`):**
   At $N_{\text{disk}} = 1\text{T}$ in group-64 INT4 (`~560 GB` on a 1 TB NVMe drive), an L2 cache miss on a $1.5\text{M}$-parameter `FFNTile` (`~840 KiB` packed INT4) requires $\approx 120\,\mu\text{s}$ on a $7\text{ GB/s}$ Gen4 NVMe SSD—smaller than a single trunk layer's compute time ($\sim 1\text{–}5\text{ ms}$). Predicting layer $\ell + 1$'s top-$\kappa$ tile IDs from layer $\ell - 1$'s residual state $h^{(\ell-1)}$ (exploiting residual stream cosine continuity $\cos(h^{(\ell-1)}, h^{(\ell)}) > 0.9$) enables asynchronous `io_uring` L3 $\to$ L2 prefetching that hides $100\%$ of NVMe page-fault latency behind trunk compute, paired with zero-copy C++/SIMD INT4-to-BF16 dequantization (replacing Python `torch.save` pickle framing with raw `mmap` / safetensors slab offsets).

3. **Two-Temperature Optimizer Eviction (Hot Plastic Tiles vs Cold Consolidated INT4 Archive):**
   Maintaining `INT8 sqrt(v)` Adam moments (`2.00 B/param`) across all $10^{12}$ parameters would consume $2.0\text{ TB}$ of disk alongside $560\text{ GB}$ of INT4 weights. In non-stationary continual learning, however, only the active working frontier ($K_{\text{hot}} \ll K_{\text{total}}$, e.g., $1\text{–}5\text{B}$ active domain parameters) receives frequent gradient updates. Reclaiming Adam moments from tiles dormant for $> \tau_{\text{sleep}}$ ticks—transitioning them from `2.56 B/param` trainable slots to `0.531 B/param` read-only INT4 archive slots (re-initializing lazy moments on rare future surprise-gated wakeup)—bounds total 1T-parameter disk usage under $600\text{ GB}$.

4. **Multi-Head Block-Householder Fast Weights ($S_{\text{tile}}^{(1..M)}$) & $K$-Chunk Truncated Episodic BPTT:**
   A single $r \times r$ ($r = 32$) matrix per tile caps linear associative rank at $32$ key-value bindings per expert ($4\text{ KiB}$). Factoring fast memory into $M_h$ orthogonal heads $S_{\text{tile}} \in \mathbb{R}^{M_h \times r_h \times r_h}$ (e.g., $M_h = 8, r_h = 32 \implies 32\text{ KiB}$/tile, total rank $256$) with composition of $n_h$ sequential Householder reflections per token (DeltaProduct; Siems et al., 2025) expands per-tile associative capacity linearly while preserving Theorem 2's exact spectral bound $\|A_t\|_2 \le \gamma < 1$, trained via multi-chunk truncated episodic BPTT ($C \ge 4$ consecutive windows).

5. **Procrustes Cross-Trunk Pack Portability ("Plato's Key" for Specialist Slabs):**
   Currently a `.slab` pack trained on `Qwen2.5-Coder-0.5B` ($d = 896$) is tied to its host trunk's coordinate basis. Combining V1's closed-form Orthogonal Procrustes transfer theorem ($R^* = \arg\min_{R^\top R = I} \|H_{\text{new}} R - H_{\text{old}}\|_F$, which recovered $99.6\%$ of predictive bpb across independent seeds with zero gradient steps) with truncated SVD dimension adapters ($d_1 \leftrightarrow d_2$) offers a principled mathematical pathway to **migrate years of accumulated personal `.slab` specialist memory across future open-weight base-model generations** without catastrophic forgetting or full retraining.

---

## References & Codebase Index

1. **Core Upcycling, Hybrid `FFNTile`, `ProductKeyTileRouter`, Eviction-Safe Pinning, `_DiffDynamicLinear` & INT4/INT8 Slabs:** `src/honey_world/tiles/upcycle.py` (`L1–L1057`).
2. **3-Tier Virtual-Memory Paging (`L2PageStore`, `PackedSlabStore`) & Per-Row `INT8 sqrt(v)` Paged AdamW:** `src/honey_world/tiles/pager.py` (`L1–L361`).
3. **Always-On File-Watched Continual Pretraining Daemon (`ContinualDaemon`, `replay.pt`, EMA Surprise Gate):** `src/honey_world/tiles/daemon.py` (`L1–L194`).
4. **Standalone Multi-Wave Tiled Core (`4H-ALiBi`, `3:1` Hybrid Linear/Sliding Attention, `DiffRoute`, `AuxFreeBalance`):** `src/honey_world/tiles/model.py` (`L1–L323`), `step.py` (`L1–L337`), `infer.py` (`L1–L318`).
5. **Cyclical WSD Schedule & Vitter Reservoir `MicroReplayBuffer`:** `src/honey_world/tiles/continual.py` (`L1–L77`).
6. **Function-Preserving Mitosis Neurogenesis (`split_checkpoint`) & Modular `OverlayPageStore` Specialist Packs:** `src/honey_world/tiles/grow.py` (`L1–L110`), `specialist.py` (`L1–L361`).
7. **Zero-Copy Memmap Byte Streaming (`ByteCorpus`), Stage-2 BLT Entropy Patching & Stage-3 Huginn KL Deliberation:** `src/honey_world/text_data.py` (`L1–L66`), `tiles/patcher.py` (`L1–L102`), `tiles/deliberate.py` (`L1–L88`).
8. **Historical Lineage, Proofs & Verbatim Empirical Ledger:** `findings/LINEAGE.md`, `findings/textbook.html`, `findings/INFERENCE-LOG.md`, `findings/ARM-V4-CONTINUAL-EDGE-PLAN.md`, `findings/ARM-V5-UPCYCLED-TILED-CODER-PLAN.md`.
