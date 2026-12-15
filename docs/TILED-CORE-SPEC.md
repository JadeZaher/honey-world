---
type: spec
status: proposed, not built
updated: 2026-12-14
---

# Tiled core for honey-world (proposed)

Owner direction 2026-12-14: honey-world needs a separate core that carries hexweave's learning rule and
tile paging into honey-world, so that training memory is a setting and total model size is not.
Nothing here is implemented. Every item is tagged planned.

## Goal

Train a byte-level model on flower corpora where the resident memory is chosen per run
(`--resident-mib`) and stays flat as the number of tiles grows.

## What is carried over from hexweave (planned)

- **Tile.** A small self-contained block: attention over the context rows it can see, then a gated
  feed-forward layer. Source: `hexweave/paper/main.tex`, section on the connected path.
- **Bounded routing.** A learned router sends each training position to at most four tiles or to a halt.
- **Exact per-tile credit.** Each position takes one exact Adam step on the tiles its route visited and on no others.
- **Paging.** At most R decoded tiles are resident; the rest, with their Adam state, live on disk and are paged in on demand.
- **Verified per-tile saved state.** Each tile's weights and optimizer state are saved and checked individually.

## What is not carried over

The ternary memory, the hex mesh layout, the ring geometry and the landmarks of hexweave are left out of the first
version. They change what a tile sees, not how paging bounds memory, and each adds a review burden.

## Boundaries (planned)

| Piece | Owner | Change |
|---|---|---|
| Tiled model, router, paged optimizer | honey-world, new package `honey_world.tiles` | New. No import from hexweave or hexweave-gpu. |
| Flower corpus builder, declared families | honey-world pipeline and the hexweave-gpu builder | Unchanged. |
| Bounded runner | `honey_world.bounded` | Adds `--resident-mib`, the number of tiles kept in memory. The commit cap stays as the outer limit. |
| Binding probes, inference records | honey-world | Unchanged. Add one held-out test per declared flower family. |
| Tiled core in Rust | hexweave, hexweave-gpu | Unchanged. Not called from honey-world. |

## Tests that gate each step (planned)

1. **Residency bound.** Peak resident memory does not grow with the number of tiles beyond the chosen R.
2. **All-resident equivalence.** With every tile resident, one training step equals a plain reference step on the same inputs.
3. **Credit isolation.** A step updates only the tiles its positions visited; every other tile's weights and Adam state are bit-identical.
4. **Restore.** Saving and reloading per-tile state reproduces the next step bit for bit.
5. **Cleanup.** No paging thread, handle or temp file survives a run, a crash or STOP.

## Build order (planned)

| Step | Deliverable | Exit condition |
|---|---|---|
| 1 | Tile, router, paged Adam, disk pages; tests 1-5 | Tests pass; independent review of numerics and resource use. |
| 2 | Equal-budget comparison against the plain model on the story corpus | Tiled and plain reach the same held-out bits per byte at the same memory and time, or the gap is recorded. |
| 3 | Flower training with a declared constitution and a held-out test per family | A planted, paired rule beats its unpaired control on two seeds. |
| 4 | Scale ladder: 5 M, 21 M, about 70 M parameters, then larger | Each step reviewed before the next; memory flat across steps. |

Step 3 is the point of the program. If step 3 fails at small scale, stop before step 4.

## Risks (planned, with a test for each)

- **Paging cost.** Disk reads per position may dominate. Measure tiles paged per step in step 1.
- **Router collapse.** Positions may all choose a few tiles. Measure visits per tile; treat a tile with no visits as a failed run.
- **Credit dilution.** With more tiles, each gets fewer updates per pass. Measure updates per tile in the scale ladder.
- **Drift from hexweave.** Two implementations of one idea will diverge. honey-world does not claim equivalence; hexweave stays the reference.

## Estimate

Step 1 is a focused author task plus an independent review. No time or memory figure is promised until step 1 measures them.
