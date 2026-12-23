"""Dynamic hardware detection and auto-scaling for honey-world (Windows, Linux, macOS; CUDA, MPS, CPU)."""
from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass

MIB = 1 << 20
GIB = 1 << 30


@dataclass(frozen=True)
class HardwareProfile:
    platform: str
    device: str
    cpu_count: int
    total_ram_bytes: int
    available_ram_bytes: int
    total_vram_bytes: int | None
    free_vram_bytes: int | None
    recommended_threads: int
    recommended_batch: int
    recommended_resident: int
    recommended_l2_tiles: int
    recommended_max_memory_mib: int


def host_memory_bytes() -> tuple[int, int]:
    """Return (total_bytes, available_bytes) of physical host RAM on Windows, Linux, or macOS."""
    if sys.platform == "win32":
        class _MemStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong)
                for n in ("total", "available", "total_page", "available_page", "total_virtual", "available_virtual", "extended")
            ]
        st = _MemStatus(length=ctypes.sizeof(_MemStatus))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return int(st.total), int(st.available)
    if sys.platform.startswith("linux"):
        info: dict[str, int] = {}
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 2 and parts[0].endswith(":"):
                        info[parts[0][:-1]] = int(parts[1]) * 1024
            total = info.get("MemTotal", 0)
            avail = info.get("MemAvailable", info.get("MemFree", 0))
            if total > 0:
                return total, avail
        except OSError:
            pass
    # POSIX fallback (macOS / BSD)
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        total = page * os.sysconf("SC_PHYS_PAGES")
        avail = page * os.sysconf("SC_AVPHYS_PAGES") if hasattr(os, "sysconf_names") and "SC_AVPHYS_PAGES" in os.sysconf_names else total // 2
        return int(total), int(avail)
    except (ValueError, OSError, AttributeError):
        return 8 * GIB, 4 * GIB


def gpu_memory_bytes() -> tuple[str, int | None, int | None]:
    """Detect best available torch accelerator and (total_vram, free_vram) in bytes."""
    try:
        import torch
    except ImportError:
        return "cpu", None, None
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        return "cuda", int(total), int(free)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", None, None
    return "cpu", None, None


def detect_hardware(preferred_device: str = "auto", n_tiles: int = 256) -> HardwareProfile:
    """Probe local hardware and compute safe training/inference defaults for this machine."""
    cpu_count = max(1, os.cpu_count() or 1)
    total_ram, avail_ram = host_memory_bytes()
    auto_dev, total_vram, free_vram = gpu_memory_bytes()
    device = auto_dev if preferred_device == "auto" else preferred_device
    if device.startswith("cuda") and auto_dev != "cuda":
        device = "cpu"

    threads = min(4, max(1, cpu_count // 2 if cpu_count >= 4 else cpu_count))
    if device == "cuda" and free_vram is not None:
        vram_gib = free_vram / GIB
        if vram_gib >= 8.0:
            batch, resident, l2_tiles = 16, min(n_tiles, 64), min(n_tiles, 128)
        elif vram_gib >= 3.0:
            batch, resident, l2_tiles = 8, min(n_tiles, 16), min(n_tiles, 32)
        else:
            batch, resident, l2_tiles = 4, min(n_tiles, 8), min(n_tiles, 16)
        max_mem_mib = min(3584, max(1536, int((avail_ram - 1 * GIB) / MIB)))
    else:
        avail_gib = avail_ram / GIB
        if avail_gib >= 8.0:
            batch, resident, l2_tiles = 4, min(n_tiles, 16), min(n_tiles, 32)
        elif avail_gib >= 3.0:
            batch, resident, l2_tiles = 2, min(n_tiles, 8), min(n_tiles, 16)
        else:
            batch, resident, l2_tiles = 1, min(n_tiles, 4), min(n_tiles, 8)
        max_mem_mib = max(1024, min(3584, int((avail_ram * 0.70) / MIB)))

    return HardwareProfile(
        platform=sys.platform,
        device=device,
        cpu_count=cpu_count,
        total_ram_bytes=total_ram,
        available_ram_bytes=avail_ram,
        total_vram_bytes=total_vram,
        free_vram_bytes=free_vram,
        recommended_threads=threads,
        recommended_batch=batch,
        recommended_resident=resident,
        recommended_l2_tiles=l2_tiles,
        recommended_max_memory_mib=max_mem_mib,
    )
