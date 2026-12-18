"""
Tests for persistent multi-conversation management & async agent title suggestions
(`llm_agent/agent/conversations.py` + `llm_agent/ui/sidebar.py` + `llm_agent/ui/state.py`).
"""

from __future__ import annotations

import pathlib
import time

import pytest

from llm_agent.agent import conversations as conv
from llm_agent.agent.providers.base import ModelResponse


def _sample_record() -> dict:
    return {
        "user": "Is the grid secure at 20:00?",
        "turn_key": "k1",
        "grid": {"name": "IEEE 30"},
        "tool_calls": [{"name": "run_rsa", "args": {"timestamp": "2000-01-01 20"}}],
        "tool_results": [{"name": "run_rsa", "result": {"system_secure": True, "total_violations": 0}}],
        "assistant": "The grid is secure with 0 violations.",
    }


def _sample_messages(user_text: str = "Is the grid secure at 20:00?") -> list[dict]:
    return [
        {"role": "user", "text": user_text, "charts": None},
        {
            "role": "assistant",
            "text": "The grid is secure with 0 violations.",
            "charts": [("run_rsa", {"system_secure": True, "total_violations": 0})],
            "trace": object(),  # non-JSON runtime object: stripped on save, rebuilt on load
            "record": _sample_record(),
            "attention": [],
        },
    ]


def test_save_load_list_filter_rename_delete(tmp_path, monkeypatch):
    monkeypatch.setenv("CONDUCTOR_CONVERSATIONS_DIR", str(tmp_path))

    # Empty conversations are never saved.
    assert conv.save_conversation("empty1", messages=[], history=[]) is None

    m1 = conv.save_conversation(
        "conv_a",
        messages=_sample_messages("Check N-1 security at evening peak"),
        history=[{"role": "user", "content": "Check N-1 security at evening peak"}],
        discussions=[{"id": "d1", "items": []}],
        network_fingerprint="fp_ieee30",
        scenario="ieee30",
        system_ts="2000-01-01 20:00:00",
    )
    assert m1 is not None
    assert m1["title"] == "Check N-1 security at evening peak"
    assert m1["title_source"] == "fallback"
    assert m1["turns"] == 1

    time.sleep(0.01)
    m2 = conv.save_conversation(
        "conv_b",
        messages=_sample_messages("What if we add 20 MW at Bus 9?"),
        history=[{"role": "user", "content": "What if we add 20 MW at Bus 9?"}],
        network_fingerprint="fp_cigre",
        scenario="cigre_mv",
    )
    assert m2 is not None

    # List filtered by network fingerprint vs all.
    ieee_rows = conv.list_conversations(network_fingerprint="fp_ieee30")
    assert [r["id"] for r in ieee_rows] == ["conv_a"]
    all_rows = conv.list_conversations()
    assert [r["id"] for r in all_rows] == ["conv_b", "conv_a"]

    # Load rehydrates TurnTrace cleanly from record.
    loaded = conv.load_conversation("conv_a")
    assert loaded is not None
    assert loaded["system_ts"] == "2000-01-01 20:00:00"
    assert len(loaded["discussions"]) == 1
    assert loaded["messages"][1]["trace"] is not None

    # Rename marks title_source='user' and is preserved across subsequent saves.
    renamed = conv.rename_conversation("conv_a", '  "Peak N-1 study."  ')
    assert renamed is not None
    assert renamed["title"] == "Peak N-1 study"
    assert renamed["title_source"] == "user"

    resaved = conv.save_conversation(
        "conv_a",
        messages=_sample_messages("Check N-1 security at evening peak"),
        history=[],
        title="Fallback should not win",
        title_source="fallback",
        network_fingerprint="fp_ieee30",
    )
    assert resaved["title"] == "Peak N-1 study"
    assert resaved["title_source"] == "user"

    # Delete removes from disk.
    assert conv.delete_conversation("conv_a") is True
    assert conv.load_conversation("conv_a") is None
    assert conv.delete_conversation("conv_a") is False


def test_async_agent_title_suggestion_and_user_override_protection(tmp_path, monkeypatch):
    monkeypatch.setenv("CONDUCTOR_CONVERSATIONS_DIR", str(tmp_path))
    monkeypatch.setenv("CONDUCTOR_AUTO_TITLE", "1")

    class _FakeProvider:
        def chat(self, messages, tools, system, on_event=None):
            assert tools == []
            return ModelResponse(text='Title: "Evening peak N-1 security."', tool_calls=[])

    conv.save_conversation(
        "conv_auto",
        messages=_sample_messages("Check N-1 at 20:00"),
        history=[],
        network_fingerprint="fp_1",
    )
    t = conv.start_async_title_suggestion(
        "conv_auto", "Check N-1 at 20:00", "Grid has 2 N-1 violations.", provider=_FakeProvider()
    )
    assert t is not None
    t.join(timeout=3.0)

    assert conv.pop_generated_title("conv_auto") == "Evening peak N-1 security"
    loaded = conv.load_conversation("conv_auto")
    assert loaded["title"] == "Evening peak N-1 security"
    assert loaded["title_source"] == "agent"

    # User-renamed conversation is NEVER overwritten by a background suggestion.
    conv.save_conversation(
        "conv_user",
        messages=_sample_messages("Voltage drop at Bus 29"),
        history=[],
        network_fingerprint="fp_1",
    )
    conv.rename_conversation("conv_user", "My custom title")
    t2 = conv.start_async_title_suggestion(
        "conv_user", "Voltage drop at Bus 29", "Demand rose.", provider=_FakeProvider()
    )
    assert t2 is not None
    t2.join(timeout=3.0)
    assert conv.load_conversation("conv_user")["title"] == "My custom title"
    assert conv.load_conversation("conv_user")["title_source"] == "user"


def test_suggest_title_handles_provider_failure_gracefully():
    class _BrokenProvider:
        def chat(self, *a, **k):
            raise RuntimeError("offline")

    assert conv.suggest_title("Run RSA", "Secure", provider=_BrokenProvider()) is None


def test_sidebar_switches_renames_and_deletes_conversations(tmp_path, monkeypatch):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CONDUCTOR_CONVERSATIONS_DIR", str(tmp_path))

    conv.save_conversation(
        "c1",
        messages=[
            {"role": "user", "text": "First thread question", "charts": None},
            {"role": "assistant", "text": "First thread answer", "charts": None, "trace": None, "record": None},
        ],
        history=[{"role": "user", "content": "First thread question"}],
        title="First thread",
        title_source="agent",
        network_fingerprint="fp_test",
    )
    time.sleep(0.01)
    conv.save_conversation(
        "c2",
        messages=[
            {"role": "user", "text": "Second thread question", "charts": None},
            {"role": "assistant", "text": "Second thread answer", "charts": None, "trace": None, "record": None},
        ],
        history=[{"role": "user", "content": "Second thread question"}],
        title="Second thread",
        title_source="agent",
        network_fingerprint="fp_test",
    )

    def _script():
        import sys
        sys.path.insert(0, "llm_agent")
        import streamlit as st
        from ui import sidebar

        st.session_state.setdefault("ui_conversation_id", "c2")
        st.session_state.setdefault("messages", [
            {"role": "user", "text": "Second thread question", "charts": None},
            {"role": "assistant", "text": "Second thread answer", "charts": None, "trace": None, "record": None},
        ])
        st.session_state.setdefault("history", [{"role": "user", "content": "Second thread question"}])
        st.session_state.setdefault("_network_fingerprint", "fp_test")
        st.session_state.setdefault("_run_memo", {})

        sidebar._render_conversations()

    at = AppTest.from_function(_script, default_timeout=15)
    at.run()
    assert not at.exception
    labels = {b.key: b.label for b in at.button}
    assert labels["conv_open_c1"] == "First thread"
    assert labels["conv_open_active_c2"] == "Second thread"
    order_before = [r["id"] for r in conv.list_conversations(network_fingerprint="fp_test")]
    assert order_before == ["c2", "c1"]

    # Switch to c1 — order in sidebar must NOT jump or reorder!
    btn_c1 = next(b for b in at.button if b.key == "conv_open_c1")
    btn_c1.click().run()
    assert not at.exception
    assert at.session_state["ui_conversation_id"] == "c1"
    assert at.session_state["messages"][0]["text"] == "First thread question"
    order_after = [r["id"] for r in conv.list_conversations(network_fingerprint="fp_test")]
    assert order_after == ["c2", "c1"]

    # Rename c1 in-place via pencil icon (replaces the title row, no duplicate row)
    ren_c1 = next(b for b in at.button if b.key == "conv_ren_c1")
    ren_c1.click().run()
    assert not at.exception
    assert not any(b.key == "conv_open_active_c1" for b in at.button)
    assert not any("Suggest" in (b.label or "") for b in at.button)
    rename_in = next(t for t in at.text_input if t.key == "conv_rename_in_c1")
    rename_in.set_value("Renamed in place").run()
    save_c1 = next(b for b in at.button if b.key == "conv_save_c1")
    save_c1.click().run()
    assert not at.exception
    assert conv.load_conversation("c1")["title"] == "Renamed in place"
    assert [r["id"] for r in conv.list_conversations(network_fingerprint="fp_test")] == ["c2", "c1"]

    # Delete c2 directly via trash icon
    del_c2 = next(b for b in at.button if b.key == "conv_del_c2")
    del_c2.click().run()
    assert not at.exception
    assert [r["id"] for r in conv.list_conversations(network_fingerprint="fp_test")] == ["c1"]

    # Verify corrupt json file doesn't crash listing
    pathlib.Path(tmp_path / "broken.json").write_text("{not valid json", encoding="utf-8")
    assert len(conv.list_conversations(network_fingerprint="fp_test")) == 1


def test_reloaded_conversation_with_cached_evidence_renders_cleanly(tmp_path, monkeypatch):
    """Regression: saving a turn after `_evidence_of` cached a NamedTuple on `msg['evidence']`
    used to persist it as a JSON list and crash `_render_answer_text` on reload."""
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    from llm_agent.agent import evidence as ev_mod

    monkeypatch.setenv("CONDUCTOR_CONVERSATIONS_DIR", str(tmp_path))
    rec = _sample_record()
    msgs = _sample_messages()
    msgs[1]["evidence"] = ev_mod.build(rec)  # simulate rendered message with cached NamedTuple

    conv.save_conversation("c_ev", messages=msgs, history=[], network_fingerprint="fp_ev")
    loaded = conv.load_conversation("c_ev")
    assert loaded is not None
    assert "evidence" not in loaded["messages"][1]
    assert loaded["messages"][1]["charts"] == [("run_rsa", {"system_secure": True, "total_violations": 0})]

    def _script():
        import sys
        sys.path.insert(0, "llm_agent")
        import streamlit as st
        from ui import evidence_card

        msg = st.session_state["_loaded_msg"]
        evidence_card._render_answer_text(msg, "m0")
        evidence_card._render_evidence(msg, "m0")

    at = AppTest.from_function(_script, default_timeout=15)
    at.session_state["_loaded_msg"] = loaded["messages"][1]
    at.run()
    assert not at.exception
