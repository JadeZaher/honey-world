"""Bounded runner: starts text runs as children under a Windows job object with a commit cap and a wall limit.

Design rationale is in AGENTS.md, section "Bounded runs".
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .hardware import host_memory_bytes

MIB = 1 << 20
JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
POLL_SECONDS = 5
CREATE_SUSPENDED = 0x00000004  # Win32 CREATE_SUSPENDED; not exposed by this Python's subprocess module


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (name, ctypes.c_ulonglong) for name in ("total", "available", "total_page", "available_page", "total_virtual", "available_virtual", "extended")
    ]


class BasicLimits(ctypes.Structure):
    _fields_ = [("per_process_time", ctypes.c_longlong), ("per_job_time", ctypes.c_longlong), ("flags", ctypes.c_ulong),
                ("min_working_set", ctypes.c_size_t), ("max_working_set", ctypes.c_size_t), ("active_processes", ctypes.c_ulong),
                ("affinity", ctypes.c_size_t), ("priority", ctypes.c_ulong), ("scheduling", ctypes.c_ulong)]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [("basic", BasicLimits), ("io", ctypes.c_ulonglong * 6)] + [
        (name, ctypes.c_size_t) for name in ("process_memory_limit", "job_memory_limit", "peak_process_memory", "peak_job_memory")
    ]


def available_bytes() -> int:
    """Physical memory available now (Windows, Linux, or macOS)."""
    return host_memory_bytes()[1]


def free_vram_bytes() -> int | None:
    """Free memory on the CUDA device, or None without CUDA."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return int(torch.cuda.mem_get_info()[0])


def admission(cap: int, floor: int, device: str, vram_floor: int) -> str | None:
    """Why a run may not start, or None. The host must hold the cap plus the floor; CUDA runs also need free VRAM."""
    need = cap + floor
    available = available_bytes()
    if available < need:
        return f"available memory {available / 2**30:.2f} GiB is below cap + floor {need / 2**30:.2f} GiB"
    free = free_vram_bytes()
    if device.startswith("cuda") and (free is None or free < vram_floor):
        return "CUDA device unavailable" if free is None else f"free VRAM {free / 2**30:.2f} GiB is below {vram_floor / 2**30:.2f} GiB"
    return None


class Job:
    """Cross-platform process memory limiter: Windows Job Object on win32, POSIX RLIMIT_AS on Linux/macOS."""

    def __init__(self, limit_bytes: int) -> None:
        self.limit = limit_bytes
        self.is_win32 = sys.platform == "win32"
        self.handle = None
        self._pid: int | None = None
        self._peak_rss = 0
        if self.is_win32:
            self.handle = ctypes.windll.kernel32.CreateJobObjectW(None, None)
            set_ = ctypes.windll.kernel32.SetInformationJobObject
            info = ExtendedLimits()
            info.basic.flags = JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            info.job_memory_limit = limit_bytes
            ok = bool(self.handle) and bool(set_(self.handle, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(info), ctypes.sizeof(info)))
            if not ok:
                raise OSError(f"job object refused (handle {self.handle}, error {ctypes.get_last_error()})")

    def add(self, process: subprocess.Popen) -> None:
        self._pid = process.pid
        if self.is_win32:
            if not ctypes.windll.kernel32.AssignProcessToJobObject(self.handle, int(process._handle)):
                raise OSError("could not place the run in the job")

    def sample_posix_peak(self) -> None:
        if self.is_win32 or self._pid is None:
            return
        try:
            with open(f"/proc/{self._pid}/status", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmHWM:"):
                        self._peak_rss = max(self._peak_rss, int(line.split()[1]) * 1024)
                        break
        except OSError:
            pass

    def peaks(self) -> dict[str, int]:
        """Largest commit/RSS of one process and of the whole job so far, in bytes."""
        if self.is_win32:
            info = ExtendedLimits()
            ctypes.windll.kernel32.QueryInformationJobObject(self.handle, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(info), ctypes.sizeof(info), None)
            return {"peak_process": int(info.peak_process_memory), "peak_job": int(info.peak_job_memory)}
        self.sample_posix_peak()
        peak = self._peak_rss
        if peak == 0:
            try:
                import resource
                ru = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
                peak = int(ru * (1 if sys.platform == "darwin" else 1024))
            except (ImportError, OSError):
                pass
        return {"peak_process": peak, "peak_job": peak}

    def close(self) -> None:
        if self.is_win32 and self.handle:
            ctypes.windll.kernel32.CloseHandle(self.handle)


def start_in_job(job: Job, command: list[str], env: dict | None, run_dir: Path) -> tuple[subprocess.Popen, list]:
    """Opens the two log files, starts the child under the memory cap, then lets it run."""
    logs = []
    try:
        logs = [open(run_dir / name, "w") for name in ("stdout.log", "stderr.log")]
    except OSError:
        for log in logs:
            log.close()
        raise
    if job.is_win32:
        process = subprocess.Popen(command, env=env, stdout=logs[0], stderr=logs[1], creationflags=CREATE_SUSPENDED)
        job.add(process)  # before the child's first instruction, so the cap covers everything it ever does
        ctypes.windll.ntdll.NtResumeProcess(int(process._handle))
    else:
        import resource

        def _preexec() -> None:
            try:
                resource.setrlimit(resource.RLIMIT_AS, (job.limit, job.limit))
            except (ValueError, OSError):
                pass

        process = subprocess.Popen(command, env=env, stdout=logs[0], stderr=logs[1], preexec_fn=_preexec)
        job.add(process)
    return process, logs


def wait_bounded(process: subprocess.Popen, wall_seconds: int, stop_file: Path, job: Job | None = None) -> str:
    """Blocks until the child exits, the wall limit passes or STOP appears; returns the reason it ended."""
    started = time.monotonic()
    if job is not None:
        job.sample_posix_peak()
    while process.poll() is None:
        if job is not None:
            job.sample_posix_peak()
        if stop_file.exists():
            process.kill()
            return "STOP"
        if time.monotonic() - started > wall_seconds:
            process.kill()
            return "wall limit"
        time.sleep(POLL_SECONDS)
    return "exit"


def run_bounded(path: Path, config: dict, args: argparse.Namespace, out_root: Path) -> dict | None:
    """Runs one text config under the cap; skips finished runs; writes bounded-start.json and bounded-end.json."""
    run_dir = out_root / config["name"]
    if (run_dir / "report.json").is_file():
        print(f"[bounded] skipping {config['name']} (finished)", flush=True)
        return None
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "bounded-start.json").is_file() and not (run_dir / "bounded-end.json").is_file():
        print(f"[bounded] refusing {config['name']}: started but not ended (running in another copy, or interrupted; "
              f"delete its bounded-start.json to allow a rerun)", flush=True)
        return {"name": config["name"], "refused": "started but not ended"}
    reason = admission(args.max_memory_mib * MIB, int(args.min_available_gb * 2**30), args.device, int(args.min_free_vram_gb * 2**30))
    start = {"config": str(path), "max_memory_mib": args.max_memory_mib, "wall_seconds": args.wall_seconds, "admission": reason}
    if reason:
        (run_dir / "bounded-refused.json").write_text(json.dumps(start, indent=2), encoding="utf-8")
        print(f"[bounded] refusing {config['name']}: {reason}", flush=True)
        return {"name": config["name"], "refused": reason}
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads), PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    command = [sys.executable, "-m", "honey_world.text_train", "--config", str(path), "--device", args.device]
    started, logs = time.monotonic(), []
    job = Job(args.max_memory_mib * MIB)
    try:
        process, logs[:] = start_in_job(job, command, env, run_dir)
        (run_dir / "bounded-start.json").write_text(json.dumps({**start, "pid": process.pid, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}), encoding="utf-8")
        print(f"[bounded] starting {config['name']} (cap {args.max_memory_mib} MiB, wall {args.wall_seconds} s)", flush=True)
        ended = wait_bounded(process, args.wall_seconds, Path(args.stop_file), job=job)
        record = {"name": config["name"], "exit_code": process.returncode, "elapsed_seconds": round(time.monotonic() - started), "ended_by": ended, **job.peaks()}
    finally:
        for log in logs:
            log.close()
        job.close()
    (run_dir / "bounded-end.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"[bounded] {config['name']} ended by {ended}, exit {process.returncode}, peak job commit {record['peak_job'] / MIB:.0f} MiB", flush=True)
    return record


def run_command(args: argparse.Namespace) -> int:
    """Runs `python <args.command>` under the cap with the admission, records and wall limit of a config run."""
    name = args.command[args.command.index("--out") + 1] if "--out" in args.command[:-1] else "command"
    run_dir = args.out_root / name
    reason = admission(args.max_memory_mib * MIB, int(args.min_available_gb * 2**30), args.device, int(args.min_free_vram_gb * 2**30))
    run_dir.mkdir(parents=True, exist_ok=True)
    if reason:
        (run_dir / "bounded-refused.json").write_text(json.dumps({"name": name, "admission": reason}, indent=2), encoding="utf-8")
        print(f"[bounded] refusing {name}: {reason}", flush=True)
        return 1
    started, logs = time.monotonic(), []
    job = Job(args.max_memory_mib * MIB)
    try:
        process, logs[:] = start_in_job(job, [sys.executable, "-W", "ignore", *args.command], None, run_dir)
        (run_dir / "bounded-start.json").write_text(json.dumps({"pid": process.pid, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                                 "max_memory_mib": args.max_memory_mib, "wall_seconds": args.wall_seconds}), encoding="utf-8")
        ended = wait_bounded(process, args.wall_seconds, Path(args.stop_file), job=job)
        record = {"name": name, "exit_code": process.returncode, "elapsed_seconds": round(time.monotonic() - started), "ended_by": ended, **job.peaks()}
    finally:
        for log in logs:
            log.close()
        job.close()
    (run_dir / "bounded-end.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"[bounded] {name} ended by {ended}, exit {process.returncode}, peak job commit {record['peak_job'] / MIB:.0f} MiB", flush=True)
    return process.returncode


def main() -> None:
    """Entry point: python -m honey_world.bounded --config <json or glob> [...]"""
    p = argparse.ArgumentParser(description="Run text configs under a memory cap and wall limit, one at a time.")
    p.add_argument("--config", nargs="+", help="config paths or globs (not used with --command)")
    p.add_argument("--max-memory-mib", type=int, default=3584)  # measured peak of a 40k-step text run is 2.77 GiB
    p.add_argument("--min-available-gb", type=float, default=2.0)
    p.add_argument("--min-free-vram-gb", type=float, default=1.0)
    p.add_argument("--wall-seconds", type=int, default=14400)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-root", type=Path, default=Path("work/runs"))
    p.add_argument("--stop-file", default="work/runs/STOP")
    p.add_argument("--command", nargs=argparse.REMAINDER, help="one child from a python command line: '-m honey_world.tiles.train --out NAME ...'")
    args = p.parse_args()
    if args.command:
        raise SystemExit(run_command(args))
    if not args.config:
        p.error("--config is required unless --command is given")
    paths: list[Path] = []
    for pattern in args.config:
        matched = sorted(glob.glob(pattern))
        paths += [Path(m) for m in (matched or [pattern])]
    stop_file = Path(args.stop_file)
    for path in paths:
        if stop_file.exists():
            print("[bounded] STOP seen; exiting", flush=True)
            return
        config = json.loads(path.read_text(encoding="utf-8"))
        run_bounded(path, config, args, args.out_root)


if __name__ == "__main__":
    main()
