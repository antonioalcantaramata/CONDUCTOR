"""
Tests for Phase 4 deliverables:
  1. Neutral JSON Schema tool definitions derived from backend/schemas.py (zero google.genai in core)
  2. Modular llm_agent/agent/renderers/ package preserving RENDERER_MAP
  3. Modular llm_agent/ui/ package replacing the 1,064-LOC st.iframe JS hack with native st.dialog
  4. End-to-end Cancel / Stop Study propagation (UI -> loop -> tools -> backend)
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
import threading

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Neutral JSON Schema tools & zero google.genai core coupling
# ---------------------------------------------------------------------------

def test_core_tool_schemas_does_not_import_google_genai():
    code = (
        "import sys; sys.path.insert(0, 'llm_agent'); "
        "from agent import tool_schemas, tool_registry, smoke_test; "
        "assert 'google.genai' not in sys.modules, 'google.genai leaked into core!'; "
        "assert len(tool_schemas.JSON_SCHEMA_TOOLS) == len(tool_schemas.TOOL_DISPATCH); "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"


def test_properties_from_pydantic_derives_types_and_enums():
    from backend import schemas as bs
    from llm_agent.agent.providers.schema import properties_from_pydantic

    props = properties_from_pydantic(
        bs.FlexibilityRequest,
        {
            "load_scaling_factor": "Load multiplier.",
            "n1": "N-1 mode.",
            "near_optimal_methods": "Methods.",
            "disabled_generators": "Units offline.",
        },
    )
    assert props["load_scaling_factor"] == {"type": "number", "description": "Load multiplier."}
    assert props["n1"]["type"] == "string"
    assert props["n1"]["enum"] == ["preventive", "corrective", "both"]
    assert props["near_optimal_methods"]["type"] == "array"
    assert props["near_optimal_methods"]["items"]["enum"] == ["hsj", "unit_ranges", "objectives", "random"]
    assert props["disabled_generators"]["type"] == "array"
    assert props["disabled_generators"]["items"] == {"type": "string"}
    # Internal fields are never leaked
    assert "remember" not in props
    assert "assume_unit_sources" not in props


def test_register_tool_decorator_and_gemini_lazy_conversion():
    from llm_agent.agent import tool_registry as reg
    from llm_agent.agent import tool_schemas as ts
    from llm_agent.agent.providers.schema import to_gemini_tools, to_json_schema_tools

    @reg.register_tool("_dummy_phase4_tool")
    def _dummy():
        return {"ok": True}

    try:
        assert reg.REGISTERED_HANDLERS["_dummy_phase4_tool"] is _dummy
    finally:
        reg.REGISTERED_HANDLERS.pop("_dummy_phase4_tool", None)

    json_tools = to_json_schema_tools(ts.TOOLS)
    assert len(json_tools) == len(ts.TOOL_DISPATCH) == len(reg.REGISTRY)

    gtools = to_gemini_tools(ts.TOOLS)
    assert len(gtools) == 1
    assert len(gtools[0].function_declarations) == len(ts.TOOL_DISPATCH)


# ---------------------------------------------------------------------------
# 2. Modular renderers package
# ---------------------------------------------------------------------------

def test_renderers_package_structure_and_api():
    pytest.importorskip("plotly")
    pkg = ROOT / "llm_agent" / "agent" / "renderers"
    assert pkg.is_dir()
    assert not (ROOT / "llm_agent" / "agent" / "renderers.py").exists()
    for mod in ("__init__", "theme", "rsa", "opf", "timeseries", "probabilistic", "investigation", "network"):
        assert (pkg / f"{mod}.py").is_file(), f"missing renderers/{mod}.py"

    from llm_agent.agent import renderers
    from llm_agent.agent import tool_registry as reg

    assert len(renderers.RENDERER_MAP) == 24
    assert set(renderers.RENDERER_MAP) <= set(reg.REGISTRY)
    assert callable(renderers.render_network_map)
    assert callable(renderers.render_network_diff)


# ---------------------------------------------------------------------------
# 3. Modular UI package & elimination of st.iframe JS injection hack
# ---------------------------------------------------------------------------

def test_ui_package_structure_and_no_iframe_js_hack():
    app_file = ROOT / "llm_agent" / "app.py"
    ui_dir = ROOT / "llm_agent" / "ui"
    assert ui_dir.is_dir()
    assert len(app_file.read_text(encoding="utf-8").splitlines()) < 160

    expected_modules = (
        "__init__",
        "theme",
        "state",
        "onboarding",
        "sidebar",
        "evidence_card",
        "advisor_panel",
        "system_tab",
        "data_tab",
        "chat_tab",
    )
    for mod in expected_modules:
        path = ui_dir / f"{mod}.py"
        assert path.is_file(), f"missing ui/{mod}.py"
        src = path.read_text(encoding="utf-8")
        assert "window.parent.document" not in src, f"legacy window.parent JS hack found in {path}"
        assert "st.iframe(" not in src, f"legacy st.iframe JS hack found in {path}"

    onboarding_src = (ui_dir / "onboarding.py").read_text(encoding="utf-8")
    assert "@st.dialog(" in onboarding_src
    assert "st.file_uploader(" in onboarding_src


# ---------------------------------------------------------------------------
# 4. End-to-end Cancel / Stop Study propagation
# ---------------------------------------------------------------------------

def test_backend_study_cancellation_scope_and_endpoints():
    from fastapi.testclient import TestClient

    from backend import main_backend as mb
    from backend import state as st_mod

    ctx = st_mod.StudyContext(job_id="job-cancel-test")
    with st_mod.study_scope(ctx):
        assert not st_mod.is_study_cancelled("job-cancel-test")
        st_mod.cancel_study("job-cancel-test")
        assert st_mod.is_study_cancelled("job-cancel-test")
        with pytest.raises(st_mod.StudyCancelledError):
            st_mod.check_study_cancelled("job-cancel-test")

    # Lock-free HTTP endpoints
    client = TestClient(mb.app)
    mb._report_progress("job-http-1", done=1, total=5)
    r = client.post("/api/progress/job-http-1/cancel")
    assert r.status_code == 200
    assert r.json()["ok"] is True
    prog = client.get("/api/progress/job-http-1").json()
    assert prog["known"] is True and prog["cancelled"] is True

    r2 = client.post("/api/progress/cancel_active")
    assert r2.status_code == 200
    assert r2.json()["ok"] is True


def test_tools_and_loop_respect_cancel_event(monkeypatch):
    from llm_agent.agent import loop as loop_mod
    from llm_agent.agent import tools as tools_mod

    # 1. tools._post aborts immediately if cancel_event is already set
    ev = threading.Event()
    ev.set()
    with tools_mod.with_cancel_event(ev):
        with pytest.raises(tools_mod.TurnCancelledError):
            tools_mod._post("/api/rsa", {})

    # 2. loop.run_agent_turn aborts cleanly and emits ("cancelled", ...)
    events: list[tuple[str, dict]] = []

    class _FakeProvider:
        name = "fake"
        model = "fake-1"

        def chat(self, *a, **k):
            raise AssertionError("Provider should not be called when already cancelled")

    monkeypatch.setattr(loop_mod, "get_provider", lambda: _FakeProvider())
    monkeypatch.setattr(loop_mod, "get_system_prompt", lambda: "SYS")
    monkeypatch.setattr(loop_mod, "_write_record", lambda rec: None)

    with pytest.raises(tools_mod.TurnCancelledError):
        loop_mod.run_agent_turn(
            "Run RSA",
            [],
            on_event=lambda name, data: events.append((name, data)),
            cancel_event=ev,
            reading_check=False,
        )
    assert any(name == "cancelled" for name, _ in events)


def test_loop_aborts_mid_stream_on_cancel(monkeypatch):
    from llm_agent.agent import loop as loop_mod
    from llm_agent.agent import tools as tools_mod

    ev = threading.Event()
    chunks_seen: list[str] = []

    class _StreamingProvider:
        name = "fake"
        model = "fake-stream"

        def stream_chat(self, messages, tools, system, on_event=None, on_text_chunk=None):
            on_text_chunk("hello ")
            ev.set()  # Operator clicks Stop mid-stream
            on_text_chunk("world")
            raise AssertionError("Stream should have aborted on second chunk")

    monkeypatch.setattr(loop_mod, "get_provider", lambda: _StreamingProvider())
    monkeypatch.setattr(loop_mod, "get_system_prompt", lambda: "SYS")
    monkeypatch.setattr(loop_mod, "_write_record", lambda rec: None)

    with pytest.raises(tools_mod.TurnCancelledError):
        loop_mod.run_agent_turn(
            "Explain",
            [],
            on_text_chunk=lambda d: chunks_seen.append(d),
            cancel_event=ev,
            reading_check=False,
        )
    assert chunks_seen == ["hello "]


def test_stop_button_cancels_background_turn_immediately_without_saving_answer():
    """Verify non-blocking `_poll_active_turn` allows clicking Stop while a study is
    running: cancels `cancel_event` immediately, discards the turn, and never appends
    an assistant reply to `st.session_state.messages`."""
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    started = threading.Event()
    cancelled = threading.Event()
    backend_cancel_called = threading.Event()

    def _script():
        import sys
        sys.path.insert(0, "llm_agent")
        import streamlit as st
        from agent import loop as loop_mod
        from agent import tools as tools_mod
        from ui import chat_tab

        st.session_state.setdefault("history", [])
        st.session_state.setdefault("messages", [])
        st.session_state.setdefault("ui_conversation_id", "test-stop")
        st.session_state.setdefault("current_ts", "2000-01-01 00:00:00")
        st.session_state.setdefault("_run_memo", {})

        ev_started = st.session_state["_test_started"]
        ev_cancelled = st.session_state["_test_cancelled"]
        ev_backend = st.session_state["_test_backend_cancel"]

        def _slow_turn(user_message, history, cancel_event=None, on_event=None, **kwargs):
            if on_event:
                on_event("tool_start", {"name": "flexibility_over_time"})
            ev_started.set()
            # Wait up to 5s for cancellation — if Stop works, this unblocks in <50ms!
            if cancel_event is not None and cancel_event.wait(timeout=5.0):
                ev_cancelled.set()
                raise tools_mod.TurnCancelledError("Study cancelled by operator.")
            return ("SHOULD NEVER BE SAVED", history)

        loop_mod.run_agent_turn = _slow_turn
        tools_mod.cancel_active_studies = lambda job_ids=None: ev_backend.set() or {"ok": True}
        chat_tab._reset_if_network_changed = lambda: None
        chat_tab._fetch_settings = lambda: None
        chat_tab._fetch_assumptions = lambda: None
        chat_tab._log_suggestion_outcome = lambda *a, **k: None
        chat_tab._chat_input_fragment()

    at = AppTest.from_function(_script, default_timeout=15)
    at.session_state["_test_started"] = started
    at.session_state["_test_cancelled"] = cancelled
    at.session_state["_test_backend_cancel"] = backend_cancel_called
    at.session_state["_pending_turn"] = "Run a slow study"
    at.run()
    assert not at.exception
    assert started.wait(timeout=3.0), "background worker did not start"
    # Stop button is visible right away while the worker is still running!
    stop_btns = [b for b in at.button if b.key == "stop_study_btn"]
    assert len(stop_btns) == 1
    stop_btns[0].click().run()
    assert not at.exception
    assert cancelled.wait(timeout=2.0), "cancel_event was not signalled when Stop was clicked"
    assert backend_cancel_called.wait(timeout=2.0), "backend cancel endpoint was not triggered"
    assert at.session_state["messages"] == [], "cancelled turn must NEVER save a reply"
    assert any("Study stopped by operator" in i.value for i in at.info)
