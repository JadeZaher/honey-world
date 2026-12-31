"""Pack gi-longctx-hop2-v1 episodes into DOC_END-terminated multiples of 256B for streaming Titans-MAC training.

Layout per episode (exact byte alignment with eval_longctx_probes.py):
- Windows 1..k-1: raw `Facts: ...` bytes (no DOC_END -> retained in EpisodicMemoryBank).
- Final window k: remaining `Facts:` + `Q: ... A: ... ANS: ...\n` + spaces up to byte 254 + `\\x03` (DOC_END) at byte 255.
  During Window k forward/backward, EpisodicMemoryBank holds Windows 1..k-1; after Window k, `DOC_END` resets memory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DOC_END = b"\x03"


def pack_corpus(src: Path, out_dir: Path, window: int = 256, tight: bool = False) -> dict:
    lines = [ln for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    chunks: list[bytes] = []
    win_hist: dict[int, int] = {}
    if tight:
        for ln in lines:
            raw = ln.encode("utf-8") + b"\n" + DOC_END
            assert raw.count(DOC_END) == 1 and raw[-1:] == DOC_END
            assert b"  " not in raw, f"Unexpected repeated space in tight episode: {raw[:80]!r}"
            chunks.append(raw)
        blob = b"".join(chunks)
        assert blob.count(DOC_END) == len(lines)
        assert b"  " not in blob
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "train.txt").write_bytes(blob)
        manifest = {
            "source": str(src),
            "mode": "tight",
            "window": window,
            "episodes": len(lines),
            "doc_end_count": blob.count(DOC_END),
            "bytes": len(blob),
            "trailing_pad_bytes": 0,
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    for ln in lines:
        raw = ln.encode("utf-8") + b"\n"
        # Reserve 1 byte for trailing DOC_END at position `k * window - 1`.
        n_win = (len(raw) + 1 + window - 1) // window
        target_len = n_win * window
        pad_len = target_len - len(raw) - 1
        assert pad_len >= 0
        packed = raw + (b" " * pad_len) + DOC_END
        assert len(packed) == target_len
        # Confirm DOC_END occurs only at the very last byte of the episode.
        assert packed.count(DOC_END) == 1 and packed[-1:] == DOC_END
        chunks.append(packed)
        win_hist[n_win] = win_hist.get(n_win, 0) + 1

    blob = b"".join(chunks)
    assert len(blob) % window == 0
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.txt").write_bytes(blob)
    manifest = {
        "source": str(src),
        "mode": "padded",
        "window": window,
        "episodes": len(lines),
        "total_windows": len(blob) // window,
        "bytes": len(blob),
        "windows_per_episode": {str(k): v for k, v in sorted(win_hist.items())},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Pack long-context episodes into DOC_END streaming chunks.")
    p.add_argument("--src", type=Path, default=Path("work/corpora/gi-longctx-hop2-v1/train.txt"))
    p.add_argument("--out-dir", type=Path, default=Path("work/corpora/gi-longctx-xwin-v1"))
    p.add_argument("--window", type=int, default=256)
    p.add_argument("--tight", action="store_true", help="Concatenate episode + '\\n\\x03' with zero trailing spaces.")
    args = p.parse_args()
    print(json.dumps(pack_corpus(args.src, args.out_dir, window=args.window, tight=args.tight), indent=2))


if __name__ == "__main__":
    main()
