"""Bounded Linux subprocesses with a per-job orphan-reaping supervisor.

The supervisor is an ordinary-user child, not a service or global subreaper.
It owns one command and adopts only that command's descendants. This also covers
children which call setsid(), and immediate parent exit before a polling sample.
Captured output is caller data, never automatically logged. Streaming logs are
bounded and redacted. This is resource supervision, not an untrusted-code sandbox.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import select
import selectors
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import psutil

if __name__ != "__main__":
    from personalstudio.core.errors import (
        DependencyUnavailableError,
        ProcessCancelledError,
        ProcessExecutionError,
        ProcessTimeoutError,
        ResourceAdmissionError,
    )
    from personalstudio.core.logging import redact
    from personalstudio.system.resources import ResourceMonitor

if TYPE_CHECKING:
    from personalstudio.core.config import ResourceLimits


@dataclass(frozen=True)
class ProcessResult:
    stdout: str
    stderr: str
    returncode: int
    duration_seconds: float
    stdout_truncated: bool
    stderr_truncated: bool
    pid: int
    peak_rss_bytes: int
    cpu_seconds: float


def controlled_environment(overrides: Mapping[str, str] | None = None) -> dict[str, str]:
    """Do not inherit credentials, shell functions, loader hooks or browser state."""
    result = {"PATH": os.environ.get("PATH", os.defpath), "LANG": "C.UTF-8"}
    result.update({"LC_ALL": "C.UTF-8", "PYTHONUTF8": "1"})
    if overrides:
        for key, value in overrides.items():
            if (
                not isinstance(key, str)
                or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
                or not isinstance(value, str)
                or "\x00" in value
            ):
                raise ValueError("Environment overrides must have valid string keys and values.")
            result[key] = value
    return result


class _Capture:
    def __init__(
        self, limit: int, stream: str, callback: Callable[[str, str], None] | None
    ) -> None:
        self.limit = limit
        self.stream = stream
        self.callback = callback
        self.data = bytearray()
        self.truncated = False
        self.line = bytearray()
        self.discard_line = False
        self.logged_bytes = 0

    def feed(self, data: bytes) -> None:
        room = max(0, self.limit - len(self.data))
        self.data.extend(data[:room])
        self.truncated |= len(data) > room
        if self.callback is None:
            return
        # Never expose a partial secret split across pipe reads. Overlong lines
        # are omitted, not emitted in chunks that could defeat redaction.
        for part in data.splitlines(keepends=True):
            if not self.discard_line:
                self.line.extend(part)
                if len(self.line) > 4096:
                    self.line.clear()
                    self.discard_line = True
            if part.endswith((b"\n", b"\r")):
                self.flush_line()

    def flush_line(self) -> None:
        if self.callback is None or self.logged_bytes >= 65536:
            self.line.clear()
            self.discard_line = False
            return
        text = (
            "[output line omitted: exceeds 4096 bytes]"
            if self.discard_line
            else self.line.decode("utf-8", errors="replace").rstrip("\r\n")
        )
        self.line.clear()
        self.discard_line = False
        if text:
            text = redact(re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text))
            self.logged_bytes += len(text.encode("utf-8"))
            self.callback(self.stream, text)


def _alive(process: psutil.Process) -> bool:
    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def _emergency_cleanup(
    tracked: dict[tuple[int, float], psutil.Process],
    target_status: dict,
    grace: float,
) -> None:
    """Kill recorded owned identities if the isolated subreaper itself fails.

    This fallback cannot reap grandchildren adopted by init, nor discover an
    adversarial detached descendant that escaped before any ownership sample.
    It never selects processes merely by executable name or user account.
    """
    leader = None
    try:
        leader = psutil.Process(target_status["started"])
        created = target_status["started_create_time"]
        if leader.create_time() != created:
            leader = None
        else:
            tracked[(leader.pid, created)] = leader
    except (KeyError, psutil.Error):
        leader = None
    for sig, duration in ((signal.SIGTERM, grace), (signal.SIGKILL, 1.0)):
        deadline = time.monotonic() + duration
        while True:
            # Expand owned identities before signalling their parents. Existing
            # identities remain tracked after reparenting or session changes.
            for process in list(tracked.values()):
                try:
                    if process.is_running():
                        for child in process.children(recursive=True):
                            tracked[(child.pid, child.create_time())] = child
                except psutil.Error:
                    pass
            # The unreaped/live leader pins the group identifier. Do not signal
            # a group using a stale PID after the identity has disappeared.
            if leader is not None:
                try:
                    if leader.is_running() and os.getpgid(leader.pid) == leader.pid:
                        os.killpg(leader.pid, sig)
                except (OSError, psutil.Error):
                    pass
            alive = [process for process in tracked.values() if _alive(process)]
            for process in reversed(alive):
                try:
                    process.send_signal(sig)
                except psutil.Error:
                    pass
            if not alive or time.monotonic() >= deadline:
                return_if_done = not any(_alive(process) for process in tracked.values())
                if return_if_done:
                    return
                break
            time.sleep(0.01)


def _supervisor_cleanup(target: subprocess.Popen, grace: float) -> bool:
    """Terminate owned descendants; the target PID is unreaped during killpg."""
    owner = psutil.Process()
    for sig, duration in ((signal.SIGTERM, grace), (signal.SIGKILL, 1.5)):
        try:
            os.killpg(target.pid, sig)
        except ProcessLookupError:
            pass
        end = time.monotonic() + duration
        while True:
            children = owner.children(recursive=True)
            alive = [child for child in children if _alive(child)]
            for child in alive:
                try:
                    child.send_signal(sig)  # psutil verifies process identity.
                except psutil.NoSuchProcess:
                    pass
            if not alive or time.monotonic() >= end:
                break
            time.sleep(0.01)
    try:
        target.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        return False
    # The only direct children of this isolated subreaper belong to this job.
    # Reap exited adopted grandchildren without touching the calling CLI's jobs.
    deadline = time.monotonic() + 0.5
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return True
        if pid == 0:
            if time.monotonic() >= deadline:
                return False
            for child in owner.children(recursive=True):
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            time.sleep(0.01)


def _supervisor_main() -> int:
    control_fd, status_fd = map(int, sys.argv[2:4])

    def status(payload: dict) -> None:
        os.write(status_fd, json.dumps(payload).encode() + b"\n")

    target = None
    try:
        data = sys.stdin.buffer.read(1_048_577)
        if len(data) > 1_048_576:
            raise ValueError("Supervisor request exceeds its bound")
        request = json.loads(data)
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
            raise OSError(ctypes.get_errno(), "Subreaper unavailable")
        if request["cpus"]:
            os.sched_setaffinity(0, set(request["cpus"]))
        target = subprocess.Popen(
            request["argv"],
            cwd=request["cwd"],
            env=request["env"],
            stdin=subprocess.DEVNULL,
            process_group=0,
            close_fds=True,
            pass_fds=tuple(request["pass_fds"]),
        )
        status(
            {"started": target.pid, "started_create_time": psutil.Process(target.pid).create_time()}
        )
        stopped = False
        while True:
            # WNOWAIT retains the leader PID until cleanup, preventing group-ID
            # reuse while killpg is used even if the leader has already exited.
            exited = os.waitid(os.P_PID, target.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            if exited is not None:
                break
            if select.select([control_fd], [], [], 0.02)[0]:
                os.read(control_fd, 1)  # cancellation byte or parent-death EOF
                stopped = True
                break
        cleaned = _supervisor_cleanup(target, request["grace"])
        status({"returncode": target.returncode, "cleanup_complete": cleaned, "stopped": stopped})
        return 0 if cleaned else 125
    except BaseException as exc:
        if target is not None:
            try:
                _supervisor_cleanup(target, 0.1)
            except BaseException:
                pass
        try:
            status({"supervisor_error": type(exc).__name__, "errno": getattr(exc, "errno", None)})
        except OSError:
            pass
        return 125
    finally:
        os.close(control_fd)
        os.close(status_fd)


class ProcessRunner:
    def __init__(
        self,
        limits: ResourceLimits | None = None,
        *,
        poll_interval: float = 0.05,
        terminate_grace: float = 0.5,
        monitor: ResourceMonitor | None = None,
    ) -> None:
        if not 0.005 <= poll_interval <= 1 or not 0 <= terminate_grace <= 5:
            raise ValueError("Invalid process polling or termination interval.")
        self.limits = limits if limits is not None else (monitor.limits if monitor else None)
        self.poll_interval = poll_interval
        self.terminate_grace = terminate_grace
        self.monitor = monitor

    def run(
        self,
        argv: Sequence[str | os.PathLike[str]],
        *,
        cwd: Path,
        timeout: float = 30.0,
        env: Mapping[str, str] | None = None,
        cancel_event: threading.Event | None = None,
        check: bool = True,
        capture_limit_bytes: int = 1_048_576,
        log_callback: Callable[[str, str], None] | None = None,
        pass_fds: Sequence[int] = (),
    ) -> ProcessResult:
        if sys.platform != "linux":
            raise DependencyUnavailableError(
                "Managed process-tree supervision is qualified on Linux only.",
                operation="process_start",
                next_step="Use the qualified Linux host; another OS needs its own supervisor adapter.",
            )
        if isinstance(argv, (str, bytes)) or not argv:
            raise ValueError("argv must be a nonempty structured argument sequence.")
        args = [os.fspath(value) for value in argv]
        if any(not isinstance(value, str) or "\x00" in value for value in args):
            raise ValueError("Arguments must be strings without NUL bytes.")
        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be finite and positive.")
        if type(capture_limit_bytes) is not int or not 0 <= capture_limit_bytes <= 64 * 1024**2:
            raise ValueError("Capture limit must be an integer from 0 to 64 MiB.")
        if (
            isinstance(pass_fds, (str, bytes))
            or len(pass_fds) > 16
            or any(type(fd) is not int or fd < 3 for fd in pass_fds)
            or len(set(pass_fds)) != len(pass_fds)
        ):
            raise ValueError("Pass at most 16 distinct open non-standard file descriptors.")
        for fd in pass_fds:
            try:
                os.fstat(fd)
            except OSError:
                raise ValueError("A requested inherited descriptor is not open.") from None
        try:
            directory = Path(cwd).resolve(strict=True)
            if not directory.is_dir():
                raise NotADirectoryError
        except OSError as exc:
            raise ProcessExecutionError(
                "The explicit working directory is unavailable.",
                operation="process_start",
                details={"cause": type(exc).__name__},
                next_step="Choose an existing accessible workspace directory.",
            ) from None
        child_env = controlled_environment(env)
        # Preserve the invocation path: resolving a Python executable symlink
        # bypasses its virtualenv and silently selects the base interpreter's
        # packages. Executables remain trusted; this is not a path sandbox.
        executable = (
            str(directory / args[0])
            if "/" in args[0]
            else shutil.which(args[0], path=child_env["PATH"])
        )
        if not executable or not Path(executable).is_file() or not os.access(executable, os.X_OK):
            raise DependencyUnavailableError(
                "The requested executable is unavailable.",
                operation="process_start",
                next_step="Install or configure the required executable in its isolated environment.",
            )
        args[0] = executable
        if cancel_event is not None and cancel_event.is_set():
            raise ProcessCancelledError(
                "Process was cancelled before launch.", operation="process_start"
            )
        monitor = self.monitor
        if monitor is None and self.limits is not None:
            monitor = ResourceMonitor(self.limits, directory)
        if monitor is not None:
            monitor.admit().require()
        cpus = []
        if self.limits is not None:
            cpus = sorted(os.sched_getaffinity(0))[: self.limits.cpu_budget]
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                child_env.setdefault(name, str(len(cpus)))
        request = json.dumps(
            {
                "argv": args,
                "cwd": str(directory),
                "env": child_env,
                "grace": self.terminate_grace,
                "cpus": cpus,
                "pass_fds": list(pass_fds),
            }
        ).encode()
        if len(request) > 1_048_576:
            raise ValueError("Process request exceeds 1 MiB.")
        control_read = control_write = status_read = status_write = -1
        start = time.monotonic()
        proc = None
        selector = selectors.DefaultSelector()
        captures = {
            name: _Capture(capture_limit_bytes, name, log_callback) for name in ("stdout", "stderr")
        }
        status_buffer = bytearray()
        target_status: dict = {}
        tracked: dict[tuple[int, float], psutil.Process] = {}
        cpu: dict[tuple[int, float], float] = {}
        peak_rss = 0
        stop_reason = None
        stop_time = None
        resource_failure = None
        try:
            control_read, control_write = os.pipe()
            status_read, status_write = os.pipe()
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    str(Path(__file__).resolve()),
                    "--supervisor",
                    str(control_read),
                    str(status_write),
                ],
                cwd=directory,
                env=controlled_environment(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                close_fds=True,
                pass_fds=(control_read, status_write, *pass_fds),
            )
            os.close(control_read)
            control_read = -1
            os.close(status_write)
            status_write = -1
            assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
            proc.stdin.write(request)
            proc.stdin.close()
            owner = psutil.Process(proc.pid)
            for name, pipe in (
                ("stdout", proc.stdout),
                ("stderr", proc.stderr),
                ("status", status_read),
            ):
                fd = pipe if isinstance(pipe, int) else pipe.fileno()
                os.set_blocking(fd, False)
                selector.register(fd, selectors.EVENT_READ, name)
            while selector.get_map() or proc.poll() is None:
                elapsed = time.monotonic() - start
                rss = 0
                try:
                    processes = [owner, *owner.children(recursive=True)]
                except psutil.Error:
                    processes = []
                for child in processes:
                    try:
                        identity = (child.pid, child.create_time())
                        tracked[identity] = child
                        rss += child.memory_info().rss
                        usage = child.cpu_times()
                        cpu[identity] = max(cpu.get(identity, 0), usage.user + usage.system)
                    except psutil.Error:
                        pass
                peak_rss = max(peak_rss, rss)
                if stop_reason is None and not target_status.get("cleanup_complete"):
                    if cancel_event is not None and cancel_event.is_set():
                        stop_reason = "cancelled"
                    elif elapsed >= timeout:
                        stop_reason = "timeout"
                    elif monitor is not None:
                        decision = monitor.check_running(rss)
                        if not decision.admitted:
                            stop_reason = "resource"
                            resource_failure = decision
                    if stop_reason is not None:
                        stop_time = time.monotonic()
                        try:
                            os.write(control_write, b"C")
                        except BrokenPipeError:
                            pass
                if (
                    stop_time is not None
                    and time.monotonic() - stop_time > self.terminate_grace + 4
                ):
                    raise ProcessExecutionError(
                        "The process supervisor did not complete cleanup within its bound.",
                        operation="process_cleanup",
                        next_step="Inspect the managed job for an uninterruptible process before retrying.",
                    )
                for key, _ in selector.select(self.poll_interval):
                    try:
                        data = os.read(key.fd, 65536)
                    except BlockingIOError:
                        continue
                    if not data:
                        selector.unregister(key.fd)
                    elif key.data == "status":
                        status_buffer.extend(data)
                        if len(status_buffer) > 16384:
                            raise ProcessExecutionError(
                                "Invalid supervisor response.", operation="process_protocol"
                            )
                        while b"\n" in status_buffer:
                            line, _, rest = status_buffer.partition(b"\n")
                            status_buffer[:] = rest
                            target_status.update(json.loads(line))
                    else:
                        captures[key.data].feed(data)
                # Read the private status pipe before judging an exited helper:
                # a successful cleanup message may be queued alongside its exit.
                if proc.poll() is not None and not target_status.get("cleanup_complete"):
                    try:
                        pending = os.read(status_read, 16384)
                    except BlockingIOError:
                        pending = b""
                    status_buffer.extend(pending)
                    while b"\n" in status_buffer:
                        line, _, rest = status_buffer.partition(b"\n")
                        status_buffer[:] = rest
                        target_status.update(json.loads(line))
                    if not target_status.get("cleanup_complete"):
                        raise ProcessExecutionError(
                            "The process supervisor exited before confirming owned-process cleanup.",
                            operation="process_cleanup",
                            details={"supervisor_returncode": proc.returncode},
                            next_step="Inspect the worker failure before retrying; cleanup of known owned processes was attempted.",
                        )
            proc.wait()
        except BaseException as exc:
            # Parent exceptions/callback failures also cancel and reap the job.
            try:
                os.close(control_write)
                control_write = -1
            except OSError:
                pass
            if proc is not None:
                try:
                    proc.wait(timeout=self.terminate_grace + 3)
                except subprocess.TimeoutExpired:
                    _emergency_cleanup(tracked, target_status, self.terminate_grace)
                    proc.kill()
                    proc.wait(timeout=1)
                # Waiting an already-dead helper does not clean its still-live
                # workers. Always run the identity-checked fallback on failure.
                _emergency_cleanup(tracked, target_status, self.terminate_grace)
            if isinstance(exc, OSError):
                raise ProcessExecutionError(
                    "Managed process I/O or startup failed.",
                    operation="process_run",
                    details={"cause": type(exc).__name__, "errno": exc.errno},
                    next_step="Check executable and workspace access before retrying.",
                ) from None
            raise
        finally:
            selector.close()
            for fd in (control_read, control_write, status_read, status_write):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            if proc is not None:
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        pipe.close()
        for capture in captures.values():
            capture.flush_line()
        duration = time.monotonic() - start
        safe_details = {
            "duration_seconds": round(duration, 6),
            "returncode": target_status.get("returncode"),
        }
        if not target_status.get("cleanup_complete"):
            raise ProcessExecutionError(
                "The managed process could not be started or fully cleaned up.",
                operation="process_cleanup",
                details={
                    **safe_details,
                    "supervisor_error": target_status.get("supervisor_error", "incomplete"),
                },
                next_step="Check executable access and Linux subreaper support.",
            )
        if stop_reason == "timeout":
            raise ProcessTimeoutError(
                "Managed process exceeded its timeout.",
                operation="process_run",
                details=safe_details,
                retryable=True,
            )
        if stop_reason == "cancelled":
            raise ProcessCancelledError(
                "Managed process was cancelled.", operation="process_run", details=safe_details
            )
        if resource_failure is not None:
            raise ResourceAdmissionError(
                resource_failure.reason,
                operation="process_monitor",
                details=resource_failure.to_dict(),
            )
        result = ProcessResult(
            stdout=captures["stdout"].data.decode("utf-8", errors="replace"),
            stderr=captures["stderr"].data.decode("utf-8", errors="replace"),
            returncode=target_status["returncode"],
            duration_seconds=duration,
            stdout_truncated=captures["stdout"].truncated,
            stderr_truncated=captures["stderr"].truncated,
            pid=target_status["started"],
            peak_rss_bytes=peak_rss,
            cpu_seconds=sum(cpu.values()),
        )
        if check and result.returncode != 0:
            raise ProcessExecutionError(
                "Managed process exited unsuccessfully.",
                operation="process_run",
                details=safe_details,
                next_step="Inspect the calling adapter's sanitized diagnostic evidence.",
            )
        return result


def run_process(
    argv: Sequence[str | os.PathLike[str]],
    *,
    cwd: Path,
    limits: ResourceLimits | None = None,
    **kwargs,
) -> ProcessResult:
    return ProcessRunner(limits).run(argv, cwd=cwd, **kwargs)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--supervisor":
        raise SystemExit("This module is an internal process supervisor, not a command interface.")
    raise SystemExit(_supervisor_main())
