"""Sample the local coordinator and its owned subprocesses for one round.

Sampling is deliberately reported as sampled, not an OS-wide peak or an
official charge.  The final accounting write is outside the sample endpoint.
"""
import os
import threading
import time
from pathlib import Path

import psutil
from trainer_harness.executor.resources import directory_bytes


class RoundMeasurement:
    def __init__(self, output_root):
        self.root = Path(output_root)
        self.proc = psutil.Process(os.getpid())
        self.started = time.monotonic()
        self.identities = {}
        self.cpu = {}
        self.peak_rss = 0
        self.peak_disk = 0
        self.failed = []
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self._sample()
        self.start_cpu = dict(self.cpu)
        self.start_disk = self.peak_disk
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _sample(self):
        try:
            processes = [self.proc] + self.proc.children(recursive=True)
            rss = 0
            for process in processes:
                try:
                    with process.oneshot():
                        key = (process.pid, process.create_time())
                        cpu = process.cpu_times()
                        self.cpu[key] = max(self.cpu.get(key, 0), cpu.user + cpu.system)
                        rss += process.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
                except (psutil.AccessDenied, psutil.Error) as exc:
                    self.failed.append(type(exc).__name__)
            self.peak_rss = max(self.peak_rss, rss)
            # One scandir/stat per entry, including all business outputs. A
            # verified immutable SDK dependency mount, if configured, is outside
            # this root and must have its full physical bytes reported by Root.
            size = directory_bytes(self.root)
            self.peak_disk = max(self.peak_disk, size)
        except (OSError, psutil.Error) as exc:
            self.failed.append(type(exc).__name__)

    def _loop(self):
        while not self.stop_event.wait(.2):
            with self.lock:
                self._sample()

    def snapshot(self):
        with self.lock:
            self._sample()
            return {'wall_seconds': time.monotonic() - self.started,
                    'cpu_seconds': sum(max(0, value - self.start_cpu.get(key, 0))
                                       for key, value in self.cpu.items()),
                    'coordinator_cpu_seconds': max(0, self.cpu.get((self.proc.pid, self.proc.create_time()), 0)
                        - self.start_cpu.get((self.proc.pid, self.proc.create_time()), 0)),
                    'memory_bytes': self.peak_rss,
                    'disk_bytes': max(0, self.peak_disk - self.start_disk),
                    'sampling_errors': sorted(set(self.failed))}

    def finish(self):
        self.stop_event.set()
        self.thread.join()
        return self.snapshot()
