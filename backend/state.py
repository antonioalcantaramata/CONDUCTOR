"""state.py — Typed application state, Reader-Writer Lock, and explicit StudyContext.

Replaces the uncoordinated module-level globals (`app_data`, `PG_MAX_DATA`,
`substations`, single exclusive `_STATE_LOCK`, and three `threading.local()`
objects) with:

1. `RWLock`: re-entrant writer-preferring Reader-Writer Lock allowing concurrent
   read-only studies (e.g., parallel tool calls and Reading Check re-runs) while
   serializing all state mutations (`upload_network`, `set_generators`,
   `discard_proposal`, `revert_settings`, `advance_time`, etc.) exclusively.
2. `StudyContext`: explicit per-study context carried via `ContextVar` (with
   thread-pool propagation via `wrap_worker`), replacing `_holds_state`,
   `_study`, `_tick_report`, and providing a typed `model_sink`.
3. `AppState`: typed facade owning the RWLock, internal cache lock, and the
   canonical `data` / `pg_max_data` / `substations` containers kept directly
   exposed on `main_backend` for full backward compatibility.
"""

from __future__ import annotations

import contextvars
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator


class StudyCancelledError(RuntimeError):
    """Raised cooperatively when an in-flight study is cancelled by the operator."""


# ---------------------------------------------------------------------------
# Re-entrant Writer-Preferring Reader-Writer Lock
# ---------------------------------------------------------------------------

class RWLock:
    """Re-entrant, writer-preferring Reader-Writer Lock.

    - Multiple threads may hold `read_lock()` concurrently while no writer is
      active or waiting.
    - A thread holding `write_lock()` has exclusive access; re-entering
      `write_lock()` or `read_lock()` on the same thread succeeds without
      deadlocking.
    - A thread holding `read_lock()` may re-enter `read_lock()` without
      deadlocking.
    - Calling `with rwlock:` acquires `write_lock()` for drop-in compatibility
      with code expecting a `threading.Lock`.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._readers_total: int = 0
        self._readers_by_tid: dict[int, int] = {}
        self._writer_tid: int | None = None
        self._writer_depth: int = 0
        self._writers_waiting: int = 0

    def acquire_read(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_tid == tid:
                # Writer already holds exclusive access: re-entrant read is safe.
                self._readers_by_tid[tid] = self._readers_by_tid.get(tid, 0) + 1
                return
            if self._readers_by_tid.get(tid, 0) > 0:
                # Already holding a read lock on this thread: allow re-entry even
                # if a writer is waiting, preventing self-deadlock.
                self._readers_by_tid[tid] += 1
                return
            while self._writer_tid is not None or self._writers_waiting > 0:
                self._cond.wait()
            self._readers_total += 1
            self._readers_by_tid[tid] = 1

    def release_read(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            depth = self._readers_by_tid.get(tid, 0)
            if depth <= 0:
                raise RuntimeError("release_read() called without matching acquire_read()")
            if depth == 1:
                del self._readers_by_tid[tid]
                if self._writer_tid != tid:
                    self._readers_total -= 1
                    if self._readers_total == 0:
                        self._cond.notify_all()
            else:
                self._readers_by_tid[tid] = depth - 1

    def acquire_write(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_tid == tid:
                self._writer_depth += 1
                return
            if self._readers_by_tid.get(tid, 0) > 0:
                raise RuntimeError(
                    "Cannot upgrade read_lock() to write_lock() on the same thread; "
                    "acquire write_lock() at the entry point instead."
                )
            self._writers_waiting += 1
            try:
                while self._writer_tid is not None or self._readers_total > 0:
                    self._cond.wait()
                self._writer_tid = tid
                self._writer_depth = 1
            finally:
                self._writers_waiting -= 1

    def release_write(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_tid != tid or self._writer_depth <= 0:
                raise RuntimeError("release_write() called by non-owner thread")
            self._writer_depth -= 1
            if self._writer_depth == 0:
                self._writer_tid = None
                self._cond.notify_all()

    @contextmanager
    def read_lock(self) -> Iterator[None]:
        self.acquire_read()
        try:
            yield
        finally:
            self.release_read()

    @contextmanager
    def write_lock(self) -> Iterator[None]:
        self.acquire_write()
        try:
            yield
        finally:
            self.release_write()

    # Drop-in `threading.Lock` compatibility -> exclusive write lock.
    def acquire(self) -> bool:
        self.acquire_write()
        return True

    def release(self) -> None:
        self.release_write()

    def __enter__(self) -> "RWLock":
        self.acquire_write()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release_write()

    def locked(self) -> bool:
        """Drop-in `threading.Lock.locked()` compatibility."""
        with self._cond:
            return self._writer_tid is not None or self._readers_total > 0

    @property
    def readers_active(self) -> int:
        with self._cond:
            return self._readers_total

    @property
    def writer_active(self) -> bool:
        with self._cond:
            return self._writer_tid is not None

    @property
    def holds_lock(self) -> bool:
        """True if the calling thread currently holds either a read or write lock."""
        tid = threading.get_ident()
        with self._cond:
            return self._writer_tid == tid or self._readers_by_tid.get(tid, 0) > 0

    @property
    def holds_write(self) -> bool:
        tid = threading.get_ident()
        with self._cond:
            return self._writer_tid == tid


# ---------------------------------------------------------------------------
# Explicit StudyContext (replaces threading.local() globals)
# ---------------------------------------------------------------------------

@dataclass
class StudyContext:
    """Explicit per-study execution context carried via `ContextVar`."""

    load_pf: float | None = None
    pf_used: bool = False
    q_share: tuple[float, float] | None = None
    tick_resolved: list | None = field(default_factory=list)
    renewables: Any = None
    assumed_sources: dict | None = None
    first_tick_report: dict | None = None
    model_sink: dict | None = None
    cancel_event: threading.Event | None = None
    job_id: str | None = None
    _merge_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def merge_from(self, child: "StudyContext") -> None:
        """Merge worker-thread observations back into the parent study context."""
        with self._merge_lock:
            if child.pf_used:
                self.pf_used = True
                if child.q_share:
                    seen = self.q_share or child.q_share
                    self.q_share = (min(seen[0], child.q_share[0]), max(seen[1], child.q_share[1]))
            if child.first_tick_report and self.first_tick_report is None:
                self.first_tick_report = child.first_tick_report


_STUDY_CTX: contextvars.ContextVar[StudyContext | None] = contextvars.ContextVar(
    "conductor_study_context", default=None
)

_ACTIVE_CANCELS_LOCK = threading.Lock()
_ACTIVE_CANCELS: dict[str, threading.Event] = {}


def register_study_cancel(job_id: str | None = None) -> tuple[str, threading.Event]:
    """Register an active study's cancellation event; returns `(token, event)`."""
    token = job_id or f"study_{uuid.uuid4().hex[:12]}"
    with _ACTIVE_CANCELS_LOCK:
        # Reuse an already-flagged event if cancel arrived just before registration.
        ev = _ACTIVE_CANCELS.get(token)
        if ev is None:
            ev = threading.Event()
            _ACTIVE_CANCELS[token] = ev
        return token, ev


def unregister_study_cancel(token: str | None) -> None:
    if not token:
        return
    with _ACTIVE_CANCELS_LOCK:
        _ACTIVE_CANCELS.pop(token, None)


def cancel_study(job_id: str | None = None) -> dict[str, Any]:
    """Signal cancellation for one `job_id` or for all active studies when `job_id is None`."""
    with _ACTIVE_CANCELS_LOCK:
        if job_id:
            ev = _ACTIVE_CANCELS.get(job_id)
            if ev is None:
                ev = threading.Event()
                _ACTIVE_CANCELS[job_id] = ev
            ev.set()
            return {"ok": True, "cancelled": 1, "jobs": [job_id]}
        jobs = list(_ACTIVE_CANCELS.keys())
        for ev in _ACTIVE_CANCELS.values():
            ev.set()
        return {"ok": True, "cancelled": len(jobs), "jobs": jobs}


def is_study_cancelled(job_id: str | None = None) -> bool:
    ctx = _STUDY_CTX.get()
    if ctx is not None and ctx.cancel_event is not None and ctx.cancel_event.is_set():
        return True
    if job_id:
        with _ACTIVE_CANCELS_LOCK:
            ev = _ACTIVE_CANCELS.get(job_id)
            return bool(ev is not None and ev.is_set())
    return False


def check_study_cancelled(job_id: str | None = None) -> None:
    if is_study_cancelled(job_id):
        raise StudyCancelledError("Study cancelled by operator.")


def current_study() -> StudyContext | None:
    return _STUDY_CTX.get()


def ensure_study() -> StudyContext:
    ctx = _STUDY_CTX.get()
    if ctx is None:
        ctx = StudyContext()
        _STUDY_CTX.set(ctx)
    return ctx


@contextmanager
def study_scope(ctx: StudyContext) -> Iterator[StudyContext]:
    reg_token: str | None = None
    if ctx.cancel_event is None:
        reg_token, ctx.cancel_event = register_study_cancel(ctx.job_id)
    token = _STUDY_CTX.set(ctx)
    try:
        yield ctx
    finally:
        _STUDY_CTX.reset(token)
        if reg_token is not None:
            unregister_study_cancel(reg_token)


def wrap_worker(fn: Callable) -> Callable:
    """Wrap a callable for a worker thread so it inherits the active `StudyContext`
    (or legacy thread-local `_study` fallback) and merges observations back safely."""
    parent = _STUDY_CTX.get()
    fallback_snap = None
    fallback_dict = None
    if parent is None:
        fb = object.__getattribute__(state.study_proxy, "_fallback")
        if fb.__dict__:
            fallback_dict = fb.__dict__
            fallback_snap = dict(fallback_dict)

    def run(*args, **kwargs):
        if parent is not None:
            child = StudyContext(
                load_pf=parent.load_pf,
                pf_used=False,
                q_share=None,
                tick_resolved=None,
                renewables=None,
                assumed_sources=parent.assumed_sources,
                first_tick_report=None,
                model_sink=parent.model_sink,
                cancel_event=parent.cancel_event,
                job_id=parent.job_id,
            )
            with study_scope(child):
                try:
                    return fn(*args, **kwargs)
                finally:
                    parent.merge_from(child)
        if fallback_snap is not None and fallback_dict is not None:
            child = StudyContext(
                load_pf=fallback_snap.get("load_pf"),
                pf_used=False,
                q_share=None,
                tick_resolved=None,
                renewables=fallback_snap.get("renewables"),
                assumed_sources=fallback_snap.get("assumed_sources"),
                first_tick_report=None,
            )
            with study_scope(child):
                try:
                    return fn(*args, **kwargs)
                finally:
                    if child.pf_used:
                        fallback_dict["pf_used"] = True
                        if child.q_share:
                            seen = fallback_dict.get("q_share") or child.q_share
                            fallback_dict["q_share"] = (
                                min(seen[0], child.q_share[0]),
                                max(seen[1], child.q_share[1]),
                            )
        return fn(*args, **kwargs)

    return run


class _StudyProxy:
    """Backward-compatible proxy exposing `StudyContext` attributes on `_study`."""

    _DEFAULTS = {
        "load_pf": None,
        "pf_used": False,
        "q_share": None,
        "tick_resolved": None,
        "renewables": "off",
        "assumed_sources": None,
    }

    def __init__(self) -> None:
        object.__setattr__(self, "_fallback", threading.local())

    def __getattr__(self, name: str) -> Any:
        ctx = _STUDY_CTX.get()
        if ctx is None:
            fb = object.__getattribute__(self, "_fallback")
            if hasattr(fb, name):
                return getattr(fb, name)
            if name in self._DEFAULTS:
                return self._DEFAULTS[name]
            raise AttributeError(name)
        return getattr(ctx, name)

    def __setattr__(self, name: str, value: Any) -> None:
        ctx = _STUDY_CTX.get()
        if ctx is None:
            setattr(object.__getattribute__(self, "_fallback"), name, value)
        else:
            setattr(ctx, name, value)


class _TickReportProxy:
    """Backward-compatible proxy exposing `first_tick_report` as `_tick_report.first`."""

    def __init__(self) -> None:
        self._fallback = threading.local()

    @property
    def first(self) -> dict | None:
        ctx = _STUDY_CTX.get()
        if ctx is None:
            return getattr(self._fallback, "first", None)
        return ctx.first_tick_report

    @first.setter
    def first(self, value: dict | None) -> None:
        ctx = _STUDY_CTX.get()
        if ctx is None:
            self._fallback.first = value
        else:
            ctx.first_tick_report = value


# ---------------------------------------------------------------------------
# Typed AppState container
# ---------------------------------------------------------------------------

def default_app_data() -> dict[str, Any]:
    return {
        "timestamps": [],
        "measurements": {},
        "current_index": 0,
        "forecast_timestamps": [],
        "forecasts": {},
        "measurements_source": "synthetic",
        "forecasts_source": "synthetic",
        "net": None,
        "db_full": None,
        "admittance_source": "generated",
        "ipopt_available": None,
        "grid_profile": {},
        "last_dispatch_result": [],
        "last_dispatch_timestamp": None,
        "last_dispatch_context": None,
        "default_vm_lower": 0.95,
        "default_vm_upper": 1.05,
        "proposals": {},
        "_proposal_cache": {},
        "_peaks_cache": {},
    }


class AppState:
    """Typed owner of the backend's shared state and concurrency locks."""

    def __init__(self) -> None:
        self.rwlock: RWLock = RWLock()
        # Fine-grained lock protecting lazy internal caches populated during reads
        # (`_proposal_cache`, `_peaks_cache`, `last_dispatch_*`, `option_sets`).
        self.cache_lock: threading.RLock = threading.RLock()
        self.data: dict[str, Any] = default_app_data()
        self.pg_max_data: dict[str, float] = {}
        self.substations: list[str] = []
        self.study_proxy = _StudyProxy()
        self.tick_report_proxy = _TickReportProxy()

    def read_lock(self):
        return self.rwlock.read_lock()

    def write_lock(self):
        return self.rwlock.write_lock()

    @property
    def net(self):
        return self.data.get("net")

    @property
    def db_full(self):
        return self.data.get("db_full")

    @property
    def timestamps(self) -> list[str]:
        return self.data.get("timestamps") or []

    @property
    def measurements(self):
        return self.data.get("measurements") or {}

    @property
    def forecast_timestamps(self) -> list[str]:
        return self.data.get("forecast_timestamps") or []

    @property
    def forecasts(self):
        return self.data.get("forecasts") or {}

    @property
    def current_index(self) -> int:
        return int(self.data.get("current_index") or 0)

    @property
    def proposals(self) -> dict[str, Any]:
        return self.data.setdefault("proposals", {})

    @property
    def grid_profile(self) -> dict[str, Any]:
        return self.data.get("grid_profile") or {}


# Singleton backend state shared across routers and `main_backend` facade.
state = AppState()
