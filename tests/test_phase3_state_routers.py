"""Phase 3 tests: AppState, RWLock concurrency, StudyContext, schemas, and 9 FastAPI routers."""

from __future__ import annotations

import inspect
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.routing import APIRoute

from backend import main_backend as mb
from backend import schemas
from backend.state import AppState, RWLock, StudyContext, current_study, study_scope, wrap_worker


def test_rwlock_allows_concurrent_readers_and_excludes_writers():
    lock = RWLock()
    both_in_read = threading.Barrier(2, timeout=2.0)
    writer_entered = threading.Event()
    reader_exited = threading.Event()

    def reader_a():
        with lock.read_lock():
            both_in_read.wait()  # Both readers MUST hold the lock simultaneously
            assert lock.readers_active >= 2
            time.sleep(0.05)
        reader_exited.set()

    def reader_b():
        with lock.read_lock():
            both_in_read.wait()
            time.sleep(0.05)

    t1 = threading.Thread(target=reader_a)
    t2 = threading.Thread(target=reader_b)
    t1.start()
    t2.start()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)
    assert reader_exited.is_set()
    assert lock.readers_active == 0

    # Writer waits for active reader to release, then has exclusive access
    reader_holding = threading.Event()
    release_reader = threading.Event()

    def slow_reader():
        with lock.read_lock():
            reader_holding.set()
            release_reader.wait(timeout=2.0)

    def writer():
        reader_holding.wait(timeout=2.0)
        with lock.write_lock():
            assert lock.readers_active == 0
            assert lock.writer_active
            writer_entered.set()

    tr = threading.Thread(target=slow_reader)
    tw = threading.Thread(target=writer)
    tr.start()
    tw.start()
    reader_holding.wait(timeout=2.0)
    time.sleep(0.03)
    assert not writer_entered.is_set()
    release_reader.set()
    tr.join(timeout=3.0)
    tw.join(timeout=3.0)
    assert writer_entered.is_set()
    assert not lock.writer_active


def test_rwlock_reentrancy_and_upgrade_guard():
    lock = RWLock()
    # Reader -> reader re-entrant
    with lock.read_lock():
        with lock.read_lock():
            assert lock.holds_lock and not lock.holds_write
        # Read -> write upgrade refused cleanly instead of deadlocking
        with pytest.raises(RuntimeError):
            with lock.write_lock():
                pass

    # Writer -> writer and writer -> reader re-entrant
    with lock.write_lock():
        assert lock.holds_write and lock.holds_lock
        with lock.write_lock():
            with lock.read_lock():
                assert lock.holds_write
    assert not lock.holds_lock


def test_study_context_propagates_and_merges_across_workers():
    parent = StudyContext(load_pf=0.92, assumed_sources={"Gen_1": "wind"})

    def worker(share_val: float, report: dict | None):
        ctx = current_study()
        assert ctx is not None
        assert ctx.load_pf == 0.92
        assert ctx.assumed_sources == {"Gen_1": "wind"}
        ctx.pf_used = True
        ctx.q_share = (share_val, share_val)
        if report is not None:
            ctx.first_tick_report = report
        return share_val

    with study_scope(parent):
        wrapped = wrap_worker(worker)
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(wrapped, 0.4, {"timestamp": "t0", "elements": ["A"]})
            f2 = pool.submit(wrapped, 0.8, None)
            assert sorted([f1.result(), f2.result()]) == [0.4, 0.8]

    assert parent.pf_used is True
    assert parent.q_share == (0.4, 0.8)
    assert parent.first_tick_report == {"timestamp": "t0", "elements": ["A"]}
    assert current_study() is None


def test_all_nine_routers_registered_as_sync_endpoints():
    from backend.routers import (
        contingency,
        flexibility,
        investigation,
        kpis,
        network_cim,
        proposals,
        robust,
        rsa,
        settings,
    )

    router_modules = (
        network_cim, settings, rsa, contingency,
        flexibility, robust, kpis, investigation, proposals,
    )
    routes = [
        r for mod in router_modules for r in mod.router.routes if isinstance(r, APIRoute)
    ]
    assert len(routes) == 77

    # OpenAPI schema generated from mb.app exposes every path across all 9 routers
    schema = mb.app.openapi()
    op_count = sum(
        len([m for m in methods if m in ("get", "post", "put", "delete", "patch")])
        for methods in schema["paths"].values()
    )
    assert op_count == 77

    tags = {t for r in routes for t in (r.tags or ())}
    expected_tags = {
        "network-cim", "settings", "rsa", "contingency",
        "flexibility", "robust", "kpis", "investigation", "proposals",
    }
    assert expected_tags <= tags

    # Zero async route handlers remain (FastAPI runs sync def natively in AnyIO threadpool)
    async_routes = [r.path for r in routes if inspect.iscoroutinefunction(r.endpoint)]
    assert async_routes == [], f"Unexpected async routes: {async_routes}"

    # Facade re-exports match schemas and AppState
    assert mb.GridRequest is schemas.GridRequest
    assert mb.FlexibilityRequest is schemas.FlexibilityRequest
    assert isinstance(mb._state, AppState)
    assert mb.app_data is mb._state.data
    assert mb.PG_MAX_DATA is mb._state.pg_max_data
    assert mb.substations is mb._state.substations
