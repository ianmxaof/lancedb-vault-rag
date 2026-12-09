"""ingest_lock must hold against a live PID on Windows (os.kill(pid, 0) is not a probe there)."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

import scripts.obsidian_bulk_ingest as bulk


def test_pid_alive_true_for_self():
    assert bulk._pid_alive(os.getpid()) is True


def test_pid_alive_false_for_exited_process():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    assert bulk._pid_alive(proc.pid) is False


def test_lock_refuses_when_holder_alive(tmp_path, monkeypatch):
    lock = tmp_path / "x.lock"
    monkeypatch.setattr(bulk, "LOCK_PATH", lock)
    lock.write_text(f"{os.getpid()} other\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="already running"):
        with bulk.ingest_lock():
            pass
    assert lock.exists(), "live holder's lock must not be removed"


def test_lock_reclaims_stale(tmp_path, monkeypatch):
    lock = tmp_path / "x.lock"
    monkeypatch.setattr(bulk, "LOCK_PATH", lock)
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    lock.write_text(f"{proc.pid} dead\n", encoding="utf-8")
    with bulk.ingest_lock():
        assert lock.read_text(encoding="utf-8").startswith(str(os.getpid()))
    assert not lock.exists()


def test_lock_reclaimed_when_pid_reused_by_newer_process(tmp_path, monkeypatch):
    """A crash leaves the lock; after reboot a new process gets the PID -> must not wedge the sync."""
    lock = tmp_path / "x.lock"
    monkeypatch.setattr(bulk, "LOCK_PATH", lock)
    lock.write_text(f"{os.getpid()} crashed-run\n", encoding="utf-8")
    os.utime(lock, (1_000_000_000, 1_000_000_000))  # lock written long before this process started
    with bulk.ingest_lock():
        assert lock.read_text(encoding="utf-8").startswith(str(os.getpid()))
