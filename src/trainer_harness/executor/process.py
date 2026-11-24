"""Frozen internal subprocess runner; each invocation executes at most once."""
from __future__ import annotations

import ctypes
import os
import platform
import signal
import shutil
import subprocess
import threading
import time
from pathlib import Path

from .resources import POLL_SECONDS, TreeSampler, coverage, directory_bytes, validate_budget

_CHUNK = 65536
_STDERR_LIMIT = 1024 * 1024


class _WindowsJob:
    """Own descendants via a job assigned while the new process is suspended."""
    def __init__(self):
        from ctypes import wintypes
        class BASIC_LIMIT(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]
        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
        class EXTENDED(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC_LIMIT), ("IoInfo", IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
        class ACCOUNTING(ctypes.Structure):
            _fields_ = [("TotalUserTime", ctypes.c_longlong), ("TotalKernelTime", ctypes.c_longlong),
                        ("ThisPeriodTotalUserTime", ctypes.c_longlong), ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
                        ("TotalPageFaultCount", wintypes.DWORD), ("TotalProcesses", wintypes.DWORD),
                        ("ActiveProcesses", wintypes.DWORD), ("TotalTerminatedProcesses", wintypes.DWORD)]
        self.accounting_type = ACCOUNTING
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self.kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self.kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self.kernel.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
        self.kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.handle = self.kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        info = EXTENDED()
        info.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        if not self.kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise error

    def assign_and_resume(self, process):
        if not self.kernel.AssignProcessToJobObject(self.handle, int(process._handle)):
            raise ctypes.WinError(ctypes.get_last_error())
        ntdll = ctypes.WinDLL("ntdll")
        ntdll.NtResumeProcess.argtypes = [ctypes.c_void_p]
        ntdll.NtResumeProcess.restype = ctypes.c_long
        status = ntdll.NtResumeProcess(int(process._handle))
        if status != 0:
            raise OSError(f"NtResumeProcess failed: {status}")

    def members(self):
        # Query the job itself, including descendants whose parent has exited.
        for capacity in (64, 256, 1024, 4096):
            class PROCESS_LIST(ctypes.Structure):
                _fields_ = [("assigned", ctypes.c_ulong), ("listed", ctypes.c_ulong),
                            ("pids", ctypes.c_size_t * capacity)]
            data = PROCESS_LIST()
            if self.kernel.QueryInformationJobObject(self.handle, 3, ctypes.byref(data), ctypes.sizeof(data), None):
                if data.assigned <= data.listed:
                    return list(data.pids[:data.listed])
            elif ctypes.get_last_error() != 234:  # ERROR_MORE_DATA
                raise ctypes.WinError(ctypes.get_last_error())
        raise OSError("too many job processes to account safely")

    def accounting(self):
        data = self.accounting_type()
        if not self.kernel.QueryInformationJobObject(self.handle, 1, ctypes.byref(data), ctypes.sizeof(data), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return (data.TotalUserTime + data.TotalKernelTime) / 10_000_000, data.ActiveProcesses

    def terminate(self):
        if self.handle and not self.kernel.TerminateJobObject(self.handle, 1):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def run_process(argv: list, cwd: str, env: dict, budget: dict, output_dir: str,
                stdin_path: str | None = None, event_callback=None, *, contest_sandbox=False) -> dict:
    """Run once, retain bounded streams and measured raw values, and return JSON data.

    Budgets are finite positive wall_seconds, cpu_seconds, memory_bytes and
    disk_bytes. A fresh output directory is required. Output and RSS enforcement
    are sampled; detection latency and overshoot are not hard-bounded.
    Supports Windows local controlled commands, not untrusted code containment
    or formal hard quotas. Other budget dimensions/scopes fail admission.
    Events report process lifecycle only; epoch history belongs to the trainer.
    """
    command = list(argv) if isinstance(argv, list) else argv
    start = time.monotonic()
    result = {"status": "failed", "exit_code": None, "resources": None, "stdout_path": None,
              "stderr_path": None, "command": command, "error": None}
    callback_errors = []
    process = None
    sampler = None
    job = None
    threads = []
    streams = []
    failure = None
    peak_disk = 0
    cpu = 0.0
    out = None
    launched = False
    cleanup = {"owned_processes": [], "remaining_owned": [], "job_active_processes": None}
    last_rss = 0
    io_state = {"stdout_bytes": 0, "stderr_bytes": 0, "stdout_discarded_bytes": 0,
                "stderr_discarded_bytes": 0, "stdin_bytes": 0,
                "max_stdin_chunk_bytes": 0, "max_stdout_chunk_bytes": 0, "max_stderr_chunk_bytes": 0,
                "disk_limit_hit": False, "error": None}
    io_lock = threading.Lock()
    stop_input = threading.Event()

    def emit(kind, **payload):
        if event_callback is not None:
            try:
                event_callback({"type": kind, "elapsed_seconds": time.monotonic() - start, **payload})
            except Exception as exc:
                callback_errors.append(f"{type(exc).__name__}: {exc}")

    def drain(pipe, stream, name, limit):
        try:
            while True:
                chunk = pipe.read(_CHUNK)
                if not chunk:
                    break
                with io_lock:
                    io_state["max_" + name + "_chunk_bytes"] = max(io_state["max_" + name + "_chunk_bytes"], len(chunk))
                    own_available = max(0, limit - io_state[name + "_bytes"])
                    total_available = max(0, int(budget["disk_bytes"]) - io_state["stdout_bytes"] - io_state["stderr_bytes"])
                    available = min(own_available, total_available)
                    if min(len(chunk), own_available) > total_available:
                        io_state["disk_limit_hit"] = True
                    kept = chunk[:available]
                    if kept:
                        stream.write(kept)
                        stream.flush()
                        io_state[name + "_bytes"] += len(kept)
                    io_state[name + "_discarded_bytes"] += len(chunk) - len(kept)
        except Exception as exc:
            with io_lock:
                io_state["error"] = f"{name}: {type(exc).__name__}: {exc}"
        finally:
            pipe.close()

    def feed(pipe, source):
        try:
            with open(source, "rb") as src:
                while not stop_input.is_set():
                    chunk = src.read(_CHUNK)
                    if not chunk:
                        break
                    # Raw unbuffered pipe writes may be short. Retain only one
                    # bounded chunk and finish it before reading the next one.
                    with io_lock:
                        io_state["max_stdin_chunk_bytes"] = max(io_state["max_stdin_chunk_bytes"], len(chunk))
                    pending = memoryview(chunk)
                    while pending and not stop_input.is_set():
                        written = pipe.write(pending)
                        if not written:
                            raise OSError("stdin pipe made no progress")
                        with io_lock:
                            io_state["stdin_bytes"] += written
                        pending = pending[written:]
        except (BrokenPipeError, OSError, ValueError) as exc:
            if not stop_input.is_set() and not isinstance(exc, BrokenPipeError):
                with io_lock:
                    io_state["error"] = f"stdin: {type(exc).__name__}: {exc}"
        finally:
            try:
                pipe.close()
            except OSError:
                pass

    try:
        validate_budget(budget)
        if os.name != 'nt' and not (os.name == 'posix' and contest_sandbox):
            if os.name != 'posix' or os.environ.get('TRAINER_WP08_LINUX_CGROUP') != '1':
                raise RuntimeError('Linux execution requires explicit WP08 constrained-container mode')
            cpu_max = Path('/sys/fs/cgroup/cpu.max').read_text().split()
            memory_max = Path('/sys/fs/cgroup/memory.max').read_text().strip()
            if len(cpu_max)!=2 or cpu_max[0]=='max' or int(cpu_max[0]) != 4 * int(cpu_max[1]) or memory_max!='8000000000':
                raise RuntimeError('WP08 requires cgroup v2 CPU4 and memory 8000000000')
        if not isinstance(argv, list) or not argv or any(not isinstance(x, str) or not x for x in argv):
            raise ValueError("argv must be a nonempty list of nonempty strings")
        if not isinstance(env, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in env.items()):
            raise ValueError("env must map strings to strings")
        if not Path(cwd).is_dir():
            raise ValueError("cwd must name an existing directory")
        if stdin_path is not None and not Path(stdin_path).is_file():
            raise ValueError("stdin_path must name an existing file")
        out = Path(output_dir).resolve()
        out.mkdir(parents=True, exist_ok=False)
        if shutil.disk_usage(out).free < budget["disk_bytes"]:
            raise RuntimeError("unsafe budget admission: insufficient available attempt volume space")
        stdout_path = out / "stdout.bin"
        stderr_path = out / "stderr.bin"
        result["stdout_path"] = str(stdout_path)
        result["stderr_path"] = str(stderr_path)
        streams = [open(stdout_path, "xb"), open(stderr_path, "xb")]
        if os.name == "nt":
            job = _WindowsJob()
        process = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.PIPE if stdin_path else subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
                                   creationflags=0x00000004 if job else 0,
                                   start_new_session=(os.name != "nt"))
        sampler = TreeSampler(process.pid)
        launched = True
        emit("start", command=argv, pid=process.pid, create_time=sampler.identities()[0]["create_time"])
        if job:
            job.assign_and_resume(process)
        for pipe, stream, name, limit in ((process.stdout, streams[0], "stdout", int(budget["disk_bytes"])),
                                          (process.stderr, streams[1], "stderr", min(_STDERR_LIMIT, int(budget["disk_bytes"])))):
            thread = threading.Thread(target=drain, args=(pipe, stream, name, limit), daemon=True)
            thread.start()
            threads.append(thread)
        if stdin_path:
            thread = threading.Thread(target=feed, args=(process.stdin, stdin_path), daemon=True)
            thread.start()
            threads.append(thread)
        next_heartbeat = time.monotonic() + 1.0
        while True:
            if job:
                sampler.add_job_members(job.members())
            observed_cpu, last_rss = sampler.sample()
            active = None
            if job:
                cpu, active = job.accounting()
            else:
                cpu = observed_cpu
            peak_disk = max(peak_disk, directory_bytes(out, {os.path.normcase(str(stdout_path)): io_state["stdout_bytes"], os.path.normcase(str(stderr_path)): io_state["stderr_bytes"]}))
            elapsed = time.monotonic() - start
            if sampler.missed_or_inaccessible:
                failure = ("failed", "process tree measurement inaccessible")
            elif io_state["error"]:
                failure = ("failed", io_state["error"])
            elif io_state["disk_limit_hit"] or io_state["stdout_discarded_bytes"]:
                failure = ("budget_exceeded", "stdout exceeded disk budget")
            elif elapsed >= budget["wall_seconds"]:
                failure = ("budget_exceeded", "wall_seconds budget exceeded")
            elif cpu >= budget["cpu_seconds"]:
                failure = ("budget_exceeded", "cpu_seconds budget exceeded")
            elif last_rss >= budget["memory_bytes"]:
                failure = ("budget_exceeded", "memory_bytes budget exceeded")
            elif peak_disk >= budget["disk_bytes"]:
                failure = ("budget_exceeded", "disk_bytes budget exceeded")
            if failure:
                break
            if process.poll() is not None and (active == 0 if job else not any(p.is_running() and p.status() != 'zombie' for p in sampler.processes.values() if p.pid != process.pid)):
                break
            if time.monotonic() >= next_heartbeat:
                emit("heartbeat", wall_seconds=elapsed, cpu_seconds=cpu, rss_bytes=last_rss, disk_bytes=peak_disk)
                next_heartbeat = time.monotonic() + 1.0
            time.sleep(POLL_SECONDS)
        if failure:
            if job:
                job.terminate()
            else:
                try: os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                sampler.terminate_owned()
        process.wait(timeout=5)
        stop_input.set()
        for thread in threads:
            thread.join(timeout=5)
        if any(t.is_alive() for t in threads):
            failure = ("failed", "stream worker did not terminate")
        if job:
            cpu, active = job.accounting()
            if active:
                job.terminate()
                failure = failure or ("failed", "owned descendants remained after root exit")
        peak_disk = max(peak_disk, directory_bytes(out, {os.path.normcase(str(stdout_path)): io_state["stdout_bytes"], os.path.normcase(str(stderr_path)): io_state["stderr_bytes"]}))
        if peak_disk >= budget["disk_bytes"] or io_state["disk_limit_hit"] or io_state["stdout_discarded_bytes"]:
            failure = failure or ("budget_exceeded", "disk_bytes budget exceeded")
        if io_state["error"]:
            failure = failure or ("failed", io_state["error"])
        if cpu >= budget["cpu_seconds"]:
            failure = failure or ("budget_exceeded", "cpu_seconds budget exceeded")
        if time.monotonic() - start >= budget["wall_seconds"]:
            failure = failure or ("budget_exceeded", "wall_seconds budget exceeded")
        result["exit_code"] = process.returncode
        if failure:
            result["status"], result["error"] = failure
        elif process.returncode != 0:
            result["error"] = f"process exited with code {process.returncode}"
        else:
            result["status"] = "completed"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        stop_input.set()
        try:
            # Always clean the job, even if its root exited before an exception.
            # A Popen handle covers assignment failure before the root resumes.
            if job:
                if sampler:
                    sampler.add_job_members(job.members())
                cpu, active = job.accounting()
                if active:
                    job.terminate()
            if process is not None:
                if process.poll() is None:
                    if not job and sampler:
                        try: os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError: pass
                        sampler.terminate_owned()
                    else:
                        process.kill()
                process.wait(timeout=5)
                result["exit_code"] = process.returncode
            if job:
                cleanup_deadline = time.monotonic() + 5
                while True:
                    cpu, active = job.accounting()
                    if not active or time.monotonic() >= cleanup_deadline:
                        break
                    time.sleep(POLL_SECONDS)
                cleanup["job_active_processes"] = active
                if active:
                    raise RuntimeError("owned job processes did not terminate")
        except Exception as exc:
            result["status"] = "failed"
            result["error"] = f"cleanup failed: {type(exc).__name__}: {exc}"
        finally:
            if job:
                job.close()
        for thread in threads:
            thread.join(timeout=2)
        if any(t.is_alive() for t in threads):
            result["status"], result["error"] = "failed", "stream worker did not terminate"
        for stream in streams:
            stream.close()
        try:
            if sampler:
                cleanup["owned_processes"] = sampler.identities()
                cleanup["remaining_owned"] = sampler.remaining_owned()
                if cleanup["remaining_owned"]:
                    result["status"], result["error"] = "failed", "owned process identity survived cleanup"
            if out is not None and out.is_dir():
                peak_disk = max(peak_disk, directory_bytes(out))
        except Exception as exc:
            result["status"], result["error"] = "failed", f"final measurement failed: {type(exc).__name__}: {exc}"
        actual = {"wall_seconds": time.monotonic() - start, "cpu_seconds": cpu if launched else None,
                  "peak_rss_bytes": sampler.peak_rss_bytes if sampler and sampler.samples else None,
                  "disk_bytes": peak_disk if out is not None and out.is_dir() else None}
        if result["status"] == "completed":
            for key, measured in (("wall_seconds", actual["wall_seconds"]), ("cpu_seconds", actual["cpu_seconds"]),
                                  ("memory_bytes", actual["peak_rss_bytes"]), ("disk_bytes", actual["disk_bytes"])):
                if measured is not None and measured >= budget[key]:
                    result["status"], result["error"] = "budget_exceeded", key + " budget exceeded during completion/cleanup"
                    break
        overshoot = {}
        for key, measured in (("wall_seconds", actual["wall_seconds"]), ("cpu_seconds", actual["cpu_seconds"]),
                              ("memory_bytes", actual["peak_rss_bytes"]), ("disk_bytes", actual["disk_bytes"])):
            limit = budget.get(key) if isinstance(budget, dict) else None
            overshoot[key] = max(0, measured - limit) if measured is not None and isinstance(limit, (int, float)) and limit > 0 else None
        result["resources"] = {**actual, "coverage": coverage(sampler, platform.system(), bool(job)), **io_state,
                               "overshoot": overshoot, "cleanup": cleanup, "launched": launched,
                               "callback_errors": callback_errors}
        emit("end" if result["status"] == "completed" else "failure", status=result["status"], error=result["error"], resources=result["resources"])
    return result




