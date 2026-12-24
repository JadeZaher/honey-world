"""Always-On Local Continual Pretraining Daemon for Tiled-MoE specialist packs."""
from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Callable
from pathlib import Path

import torch

from honey_world.hardware import detect_hardware
from honey_world.tiles.upcycle import MountedFFNPack, UpcycledTiledCoder, init_upcycle_pack, quantize_frozen_trunk

WATCH_PATTERNS = ("*.py", "*.md", "*.rs", "*.ts", "*.sql")
IGNORED_DIRS = {".git", ".venv", "__pycache__", "node_modules", "target"}


class ContinualDaemon:
    """Watches a local workspace and runs surprise-gated replay-mixed continual updates."""

    def __init__(
        self,
        coder: UpcycledTiledCoder,
        pack: MountedFFNPack,
        watch_dir: Path,
        max_replay: int = 256,
        tokenize_fn: Callable[[str], torch.Tensor] | None = None,
        seed: int = 7,
    ) -> None:
        self.coder = coder
        self.pack = pack
        self.watch_dir = Path(watch_dir)
        self.max_replay = max_replay
        self._tokenize_fn = tokenize_fn
        self._rng = random.Random(seed)
        self._file_state: dict[Path, tuple[int, int]] = {}
        self._ema_loss: float | None = None
        self._total_steps: int = 0
        self.replay_path = self.pack.pack_dir / "replay.pt"
        self.replay_chunks: list[torch.Tensor] = self._load_replay()

    def _load_replay(self) -> list[torch.Tensor]:
        if not self.replay_path.exists():
            return []
        data = torch.load(self.replay_path, map_location="cpu", weights_only=True)
        return [t.to(dtype=torch.long) for t in data[-self.max_replay :]]

    def _save_replay(self) -> None:
        self.pack.pack_dir.mkdir(parents=True, exist_ok=True)
        torch.save([t.detach().cpu() for t in self.replay_chunks[-self.max_replay :]], self.replay_path)

    def _append_replay(self, chunk: torch.Tensor) -> None:
        self.replay_chunks.append(chunk.detach().cpu())
        if len(self.replay_chunks) > self.max_replay:
            del self.replay_chunks[: len(self.replay_chunks) - self.max_replay]

    def _tokenize(self, text: str) -> torch.Tensor:
        if self._tokenize_fn is not None:
            ids = self._tokenize_fn(text)
        elif self.coder.tokenizer is not None:
            ids = self.coder.tokenizer(text, return_tensors="pt")["input_ids"]
        else:
            ids = torch.tensor(list(text.encode("utf-8", errors="replace")), dtype=torch.long)
        return ids.unsqueeze(0) if ids.ndim == 1 else ids

    def scan_changed_files(self) -> list[Path]:
        """Return newly added or modified watched files based on (mtime_ns, size)."""
        changed: list[Path] = []
        seen: set[Path] = set()
        for pat in WATCH_PATTERNS:
            for path in self.watch_dir.rglob(pat):
                if path in seen or not path.is_file():
                    continue
                if any(part in IGNORED_DIRS for part in path.relative_to(self.watch_dir).parts[:-1]):
                    continue
                seen.add(path)
                st = path.stat()
                sig = (st.st_mtime_ns, st.st_size)
                if self._file_state.get(path) != sig:
                    self._file_state[path] = sig
                    changed.append(path)
        return sorted(changed)

    def _chunk_files(self, files: list[Path], seq_len: int) -> list[torch.Tensor]:
        chunks: list[torch.Tensor] = []
        for path in files:
            text = path.read_text(encoding="utf-8", errors="replace")
            if not text.strip():
                continue
            ids = self._tokenize(text)
            n = int(ids.size(1))
            if n < 2:
                continue
            for off in range(0, n, seq_len):
                piece = ids[:, off : off + seq_len]
                if int(piece.size(1)) >= 2:
                    chunks.append(piece)
        return chunks

    def tick(self, max_steps: int = 8, seq_len: int = 256, lr: float = 3e-5,
             surprise_gate: float = 1.0, replay_ratio: float = 0.25) -> dict:
        """Scan for edits, run surprise-gated replay-mixed updates, and save the pack."""
        changed = self.scan_changed_files()
        if not changed:
            return {"changed_files": 0, "steps": 0, "skipped": 0}
        new_chunks = self._chunk_files(changed, seq_len)
        if not new_chunks:
            return {"changed_files": len(changed), "steps": 0, "skipped": 0, "mean_loss": 0.0, "replay_size": len(self.replay_chunks)}

        has_hist = len(self.replay_chunks) > 0
        n_replay = min(max_steps - 1, round(max_steps * replay_ratio)) if (has_hist and replay_ratio > 0.0 and max_steps > 1) else 0
        schedule = [True] * n_replay + [False] * (max_steps - n_replay)
        self._rng.shuffle(schedule)

        losses: list[float] = []
        skipped, new_idx = 0, 0
        for use_replay in schedule:
            if use_replay and self.replay_chunks:
                chunk = self._rng.choice(self.replay_chunks)
            else:
                chunk = new_chunks[new_idx % len(new_chunks)]
                new_idx += 1
            thresh = (surprise_gate * self._ema_loss) if (surprise_gate > 0.0 and self._total_steps >= 2 and self._ema_loss is not None) else 0.0
            m = self.coder.train_step(chunk, lr=lr, surprise_threshold=thresh)
            losses.append(m["loss"])
            self._ema_loss = m["loss"] if self._ema_loss is None else (0.9 * self._ema_loss + 0.1 * m["loss"])
            self._total_steps += 1
            if m.get("skipped"):
                skipped += 1
            elif not use_replay:
                self._append_replay(chunk)

        self.pack.save()
        self._save_replay()
        return {
            "changed_files": len(changed), "steps": len(losses), "skipped": skipped,
            "mean_loss": sum(losses) / len(losses), "replay_size": len(self.replay_chunks),
        }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Always-on local continual pretraining daemon for Tiled-MoE packs.")
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B")
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--watch-dir", type=Path, required=True)
    p.add_argument("--once", action="store_true", help="Run a single daemon tick and exit.")
    p.add_argument("--interval", type=float, default=60.0, help="Seconds between ticks in loop mode.")
    p.add_argument("--max-steps", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--surprise-gate", type=float, default=1.0)
    p.add_argument("--replay-ratio", type=float, default=0.25)
    p.add_argument("--device", default="auto")
    p.add_argument("--resident-tiles", type=int, default=8)
    p.add_argument("--l2-tiles", type=int, default=16)
    p.add_argument("--quantize-trunk", action="store_true",
                   help="Apply dynamic INT8 quantization to the frozen trunk on CPU (~2x less RAM).")
    args = p.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    hw = detect_hardware(preferred_device=args.device)
    dev = torch.device(hw.device)
    tok = AutoTokenizer.from_pretrained(args.model)
    trunk = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    if args.quantize_trunk:
        trunk = quantize_frozen_trunk(trunk)
        dev = torch.device("cpu")
    coder = UpcycledTiledCoder(trunk, tokenizer=tok, device=dev)
    if not (args.pack / "manifest.json").exists():
        n_layers = len(coder.layers)
        hooks = tuple(range(max(0, n_layers - 4), n_layers))
        init_upcycle_pack(
            args.pack, args.pack.name, args.model, trunk.config.hidden_size,
            min(1024, trunk.config.intermediate_size // 4), hooks,
        )
    pack = coder.mount_pack(args.pack, resident_tiles=args.resident_tiles, l2_tiles=args.l2_tiles)
    daemon = ContinualDaemon(coder, pack, args.watch_dir)

    while True:
        stats = daemon.tick(
            max_steps=args.max_steps, seq_len=args.seq_len, lr=args.lr,
            surprise_gate=args.surprise_gate, replay_ratio=args.replay_ratio,
        )
        print(json.dumps(stats), flush=True)
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
