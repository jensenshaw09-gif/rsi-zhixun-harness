"""Resource accounting for a single owned process tree.

Windows job CPU is cumulative; RSS is sampled and short-lived peaks can be missed. Disk
is the apparent size of regular files under the attempt output directory only.
None of these measurements is a whole-container or official-platform charge.
"""
from __future__ import annotations

import math
import os
import stat
import time
from pathlib import Path

import psutil

POLL_SECONDS = 0.02


def validate_budget(budget):
    if not isinstance(budget, dict):
        raise ValueError("budget must be a mapping")
    supported = {"wall_seconds", "cpu_seconds", "memory_bytes", "disk_bytes"}
    if set(budget) - supported:
        raise ValueError("unsupported budget dimensions/scope: " + repr(list(set(budget) - supported)))
    for key in supported:
        value = budget.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
        if key.endswith("_bytes") and value != int(value):
            raise ValueError(f"{key} must be a positive whole number of bytes")


def directory_bytes(root, known_sizes=None):
    """Count apparent file bytes, without following links; reject unsafe trees."""
    total = 0
    stack = [os.fspath(root)]
    while stack:
        directory = stack.pop()
        try:
            entries = os.scandir(directory)
        except FileNotFoundError:
            if directory == os.fspath(root):
                raise
            # A previously enumerated child directory may be renamed/removed.
            continue
        with entries:
            for entry in entries:
                try:
                    info = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    # Live trainers atomically replace .baseline-* temporary files.
                    # Only ENOENT is transient; permissions and unsafe entries fail.
                    continue
                if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                    raise OSError("links/reparse points in output directory are unsupported")
                if stat.S_ISDIR(info.st_mode):
                    stack.append(entry.path)
                elif stat.S_ISREG(info.st_mode):
                    total += max(info.st_size, (known_sizes or {}).get(os.path.normcase(entry.path), 0))
                else:
                    raise OSError("non-regular output entry")
    return total


class TreeSampler:
    def __init__(self, root_pid):
        root = psutil.Process(root_pid)
        self.processes = {(root.pid, root.create_time()): root}
        self.cpu_by_identity = {}
        self.peak_rss_bytes = 0
        self.missed_or_inaccessible = False
        self.samples = 0

    def add_job_members(self, pids):
        for pid in pids:
            try:
                process = psutil.Process(pid)
                self.processes.setdefault((pid, process.create_time()), process)
            except psutil.NoSuchProcess:
                continue
            except (psutil.AccessDenied, psutil.Error):
                self.missed_or_inaccessible = True

    def sample(self):
        # Discover from every still-identical observed process, not from arbitrary PIDs.
        for identity, process in list(self.processes.items()):
            try:
                if not process.is_running() or psutil.Process(identity[0]).create_time() != identity[1]:
                    continue
                for child in process.children(recursive=True):
                    self.processes.setdefault((child.pid, child.create_time()), child)
            except psutil.NoSuchProcess:
                continue
            except (psutil.AccessDenied, psutil.Error):
                self.missed_or_inaccessible = True
        rss = 0
        for identity, process in list(self.processes.items()):
            try:
                if not process.is_running() or psutil.Process(identity[0]).create_time() != identity[1]:
                    continue
                with process.oneshot():
                    cpu = process.cpu_times()
                    self.cpu_by_identity[identity] = max(self.cpu_by_identity.get(identity, 0.0), cpu.user + cpu.system)
                    rss += process.memory_info().rss
            except psutil.NoSuchProcess:
                pass
            except (psutil.AccessDenied, psutil.Error):
                self.missed_or_inaccessible = True
        self.samples += 1
        self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
        return sum(self.cpu_by_identity.values()), rss

    def terminate_owned(self):
        # Creation time binds the identity; never signal a recycled PID.
        owned = []
        for (pid, created), process in list(self.processes.items()):
            try:
                if process.is_running() and psutil.Process(pid).create_time() == created:
                    owned.append(process)
            except psutil.NoSuchProcess:
                pass
        for process in reversed(owned):
            try:
                process.kill()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(owned, timeout=2)
        return [{"pid": p.pid, "create_time": p.create_time()} for p in alive if p.is_running()]

    def identities(self):
        return [{"pid": pid, "create_time": created} for pid, created in self.processes]

    def remaining_owned(self):
        remaining = []
        for (pid, created), process in self.processes.items():
            try:
                if process.is_running() and psutil.Process(pid).create_time() == created:
                    remaining.append({"pid": pid, "create_time": created})
            except psutil.NoSuchProcess:
                pass
        return remaining


def coverage(sampler, platform, job_cpu):
    return {
        "wall_seconds": "monotonic elapsed for subprocess invocation and cleanup",
        "cpu_seconds": ("Windows job cumulative user+kernel CPU including exited job members" if job_cpu else
                        "sampled observed process identities; short-lived descendants and final CPU may be missed"),
        "peak_rss_bytes": "maximum sampled sum of resident bytes of observed process identities; not exact instantaneous peak",
        "disk_bytes": "peak sampled apparent regular-file bytes under output_dir including captured streams; excludes external writes",
        "sample_interval_seconds": POLL_SECONDS,
        "sample_count": sampler.samples if sampler else 0,
        "inaccessible_processes": sampler.missed_or_inaccessible if sampler else None,
        "enforcement": ("Windows owned-job termination on sampled local thresholds; not OS hard quotas" if platform == "Windows" else "Linux isolated process group and sampled thresholds; outer cgroup enforced separately"),
        "disk_scope": "attempt output_dir only; no arbitrary filesystem sandbox",
        "exclusions": ["harness/coordinator CPU and RSS", "external filesystem writes and input files outside output_dir",
                       "filesystem allocation/metadata and open deleted files", "unsampled short-lived RSS/disk peaks",
                       "post-return attempt records and callback persistence", "official resource conversion and Linux/container totals"],
        "container_overall": "unverified",
        "platform": platform,
    }



