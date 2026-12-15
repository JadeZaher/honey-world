"""Bounded runner: the job cap stops a child that over-commits, the wall limit and STOP end a sleeping child, admission refuses."""
import argparse
import subprocess
import sys

import pytest

from honey_world import bounded

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="job objects are Windows-only")

HOG = "blocks = [bytearray(64 << 20) for _ in range(80)]; print('allocated')"  # 5 GiB, far above a small cap
SLEEP = "import time; time.sleep(60)"


def run_child(code: str, cap_mib: int, wall: int, stop_file) -> tuple[int, dict]:
    """Starts `code` under a job of `cap_mib`; returns its exit code, why it ended and the job's peak commit."""
    job = bounded.Job(cap_mib * bounded.MIB)
    try:
        process = subprocess.Popen([sys.executable, "-c", code])
        job.add(process)
        ended = bounded.wait_bounded(process, wall, stop_file)
        peaks = job.peaks()
    finally:
        job.close()
    return process.returncode, {"ended_by": ended, **peaks}


def args(**overrides) -> argparse.Namespace:
    base = dict(max_memory_mib=2048, min_available_gb=4.0, min_free_vram_gb=1.0, device="cpu", wall_seconds=60, threads=4, stop_file="work/runs/STOP")
    return argparse.Namespace(**{**base, **overrides})


def test_job_cap_stops_a_child_that_overcommits(tmp_path) -> None:
    code, record = run_child(HOG, cap_mib=256, wall=60, stop_file=tmp_path / "STOP")
    assert code != 0 and record["ended_by"] == "exit"  # the child's own failed allocation, not a limit firing
    assert record["peak_job"] <= 256 * bounded.MIB + 64 * bounded.MIB  # slack of one failing 64 MiB block


@pytest.mark.parametrize("expect", ["wall limit", "STOP"])
def test_wall_limit_and_stop_end_a_sleeping_child(tmp_path, expect: str) -> None:
    stop_file = tmp_path / "STOP"
    wall = 1 if expect == "wall limit" else 60  # a sleeping child outlives both; only the named limit can fire
    if expect == "STOP":
        stop_file.write_text("", encoding="utf-8")
    code, record = run_child(SLEEP, cap_mib=512, wall=wall, stop_file=stop_file)
    assert record["ended_by"] == expect and code != 0


def test_admission_refuses_and_finished_runs_are_skipped(tmp_path) -> None:
    assert bounded.admission(2048 * bounded.MIB, 2**40, "cpu", 0) is not None  # an impossible floor
    run_dir = tmp_path / "done"
    run_dir.mkdir()
    (run_dir / "report.json").write_text("{}", encoding="utf-8")
    assert bounded.run_bounded(tmp_path / "c.json", {"name": "done"}, args(), tmp_path) is None


def test_child_starts_suspended_inside_the_job(tmp_path) -> None:
    """The real start path: the child is created, placed in the job, then resumed, and its log files are closed afterwards."""
    job = bounded.Job(512 * bounded.MIB)
    try:
        process, logs = bounded.start_in_job(job, [sys.executable, "-c", SLEEP], None, tmp_path)
        assert bounded.wait_bounded(process, 1, tmp_path / "STOP") == "wall limit"
        process.wait()  # the killed child must be gone before its log files can be removed
        assert process.returncode != 0
    finally:
        for log in logs:
            log.close()
        job.close()
    for name in ("stdout.log", "stderr.log"):
        (tmp_path / name).unlink()  # fails on Windows while a handle is still open

