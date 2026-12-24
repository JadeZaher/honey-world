"""Byte-level text corpus: deterministic fixed-length windows with an untouched dev tail.

See findings/WORLD-TEXT-SPEC.md section 1. Vocabulary: ids 0-255 are raw bytes, 256 is PAD.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

BYTE_VOCAB = 256
PAD_ID = 256
TEXT_VOCAB = 257  # 256 byte ids + PAD
DOC_END = 3  # the flower corpora separate documents with byte 0x03


class ByteCorpus:
    """Bytes of one train.txt (zero-copy `np.memmap` from disk); the last `dev_fraction` is the untouched dev tail."""

    def __init__(self, data: bytes | np.ndarray, window: int, dev_fraction: float = 0.02,
                 max_dev_bytes: int = 16 * 1024 * 1024) -> None:
        self.data = np.frombuffer(data, dtype=np.uint8) if isinstance(data, (bytes, bytearray)) else data
        self.window = window
        dev_len = min(int(len(self.data) * dev_fraction), max(max_dev_bytes, window * 64))
        self.dev_start = len(self.data) - dev_len
        if self.dev_start < window + 1 or len(self.data) - self.dev_start < window:
            raise ValueError("corpus too small for the window and dev split")

    @classmethod
    def from_path(cls, path: str | Path, window: int, dev_fraction: float = 0.02,
                  memmap: bool = True) -> "ByteCorpus":
        if "heldout" in str(path).lower() or "private" in str(path).lower():
            raise ValueError(f"refused: held-out or private text is never read ({path})")
        arr = np.memmap(path, dtype=np.uint8, mode="r") if memmap else np.fromfile(path, dtype=np.uint8)
        return cls(arr, window, dev_fraction)

    def sample_batch(self, rng: np.random.Generator, batch_size: int) -> torch.Tensor:
        """[B, window] int64 windows lying fully inside the train region."""
        starts = rng.integers(0, self.dev_start - self.window + 1, size=batch_size)
        return torch.from_numpy(np.stack([self.data[s : s + self.window] for s in starts]).astype(np.int64))

    def dev_windows(self, count: int) -> torch.Tensor:
        """Up to `count` non-overlapping, evenly strided windows from the dev tail (deterministic)."""
        fits = (len(self.data) - self.dev_start) // self.window
        picks = np.unique(np.linspace(0, fits - 1, min(count, fits)).astype(int))
        rows = [self.data[self.dev_start + i * self.window : self.dev_start + (i + 1) * self.window] for i in picks]
        return torch.from_numpy(np.stack(rows).astype(np.int64))

    def train_slice(self, start: int, length: int) -> bytes:
        """Raw bytes from the train region only (prompts and preambles)."""
        end = min(start + length, self.dev_start)
        return self.data[start:end].tobytes()

    def preamble_document(self, min_bytes: int = 400) -> bytes:
        """First plain document (>= min_bytes, no <unk>) near the file start; an in-register story preamble."""
        head = self.train_slice(0, 400_000)
        for doc in head.split(bytes([DOC_END])):
            if len(doc) >= min_bytes and b"<unk>" not in doc:
                return doc
        return head[:min_bytes]


def decode(ids: list[int] | torch.Tensor) -> str:
    """Bytes back to text; PAD and invalid UTF-8 render as replacement characters."""
    raw = bytes(i for i in (ids.tolist() if isinstance(ids, torch.Tensor) else ids) if i < BYTE_VOCAB)
    return raw.decode("utf-8", errors="replace")
