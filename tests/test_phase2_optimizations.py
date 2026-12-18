"""Unit tests for Phase 2 optimizations: parallel read-only tool calls,
streaming `call_provider`, async reading check + telemetry ordering, edge
batching on network/layer maps, and multi-session result isolation."""

from __future__ import annotations

import threading
import time

import pandapower.networks as pn

from llm_agent.agent import loop as loop_module
from llm_agent.agent import robustness as rb
from llm_agent.agent import tools as tools_module
from llm_agent.agent.providers.base import ModelResponse, ToolCall, call_provider
from llm_agent.agent import network_map as nm
from llm_agent.agent.renderers import render_network_map


def test_parallel_read_only_tool_calls_run_concurrently_and_preserve_order(monkeypatch):
    """When the model emits multiple independent read-only ToolCalls in one
    step, they execute concurrently while preserving exact call/result order."""
    barrier = threading.Barrier(2, timeout=2.0)
    ran_parallel = []

    def slow_read_a(**kwargs):
        barrier.wait()
        ran_parallel.append("a")
        return tools_module._record("run_rsa", {"total_violations": 0, "tag": "a"})

    def slow_read_b(**kwargs):
        barrier.wait()
        ran_parallel.append("b")
        return tools_module._record("get_current_conditions", {"total_load_mw": 10.0, "tag": "b"})

    class StubProvider:
        name, model = "stub", "stub-1"

        def __init__(self):
            self.replies = [
                ModelResponse(tool_calls=[
                    ToolCall("run_rsa", {}, id="c1"),
                    ToolCall("get_current_conditions", {}, id="c2"),
                ]),
                ModelResponse(text="Both done."),
            ]

        def preflight(self):
            pass

        def chat(self, messages, tools, system, on_event=None):
            return self.replies.pop(0)

    monkeypatch.setattr(loop_module, "get_provider", lambda *a, **k: StubProvider())
    monkeypatch.setattr(loop_module, "get_system_prompt", lambda: "SYSTEM")
    monkeypatch.setattr(loop_module, "TOOL_DISPATCH", {
        "run_rsa": slow_read_a,
        "get_current_conditions": slow_read_b,
    })
    monkeypatch.setattr(loop_module, "_append_to_log", lambda rec: None)
    monkeypatch.setattr(loop_module, "_network_facts", lambda *a, **k: {})
    monkeypatch.setattr(loop_module, "_cim_context", lambda *a, **k: {})

    text, history = loop_module.run_agent_turn("check both", [], reading_check=False, reflection="off")
    assert text == "Both done."
    # Both reached the barrier simultaneously -> truly ran in parallel!
    assert len(ran_parallel) == 2
    # Tool results in history & _last_tool_results preserve exact original order.
    tool_msgs = [m for m in history if m.get("role") == "tool"]
    assert [m["name"] for m in tool_msgs] == ["run_rsa", "get_current_conditions"]
    assert [n for n, _ in tools_module._last_tool_results] == ["run_rsa", "get_current_conditions"]


def test_call_provider_streams_when_supported_and_falls_back():
    chunks_streamed = []

    class StreamingProvider:
        def chat(self, messages, tools, system, on_event=None):
            raise AssertionError("should have called stream_chat")

        def stream_chat(self, messages, tools, system, on_event=None, on_text_chunk=None):
            for tok in ("Hel", "lo!"):
                on_text_chunk(tok)
            return ModelResponse(text="Hello!")

    resp = call_provider(StreamingProvider(), [], [], "SYS", on_text_chunk=chunks_streamed.append)
    assert resp.text == "Hello!" and chunks_streamed == ["Hel", "lo!"]

    chunks_fallback = []

    class PlainProvider:
        def chat(self, messages, tools, system, on_event=None):
            return ModelResponse(text="Fallback reply.")

    resp2 = call_provider(PlainProvider(), [], [], "SYS", on_text_chunk=chunks_fallback.append)
    assert resp2.text == "Fallback reply." and chunks_fallback == ["Fallback reply."]


def test_duration_s_includes_reading_check_and_async_mode(monkeypatch):
    logged = []

    class StubProvider:
        name, model = "stub", "stub-1"

        def __init__(self):
            self.replies = [
                ModelResponse(tool_calls=[ToolCall("run_rsa", {})]),
                ModelResponse(text="Grid is secure."),
            ]

        def preflight(self):
            pass

        def chat(self, messages, tools, system, on_event=None):
            return self.replies.pop(0)

    def fake_rsa(**kwargs):
        return tools_module._record("run_rsa", {"total_violations": 0})

    def slow_check(*a, **k):
        time.sleep(0.08)
        return rb.Report((), ())

    monkeypatch.setattr(loop_module, "get_provider", lambda *a, **k: StubProvider())
    monkeypatch.setattr(loop_module, "get_system_prompt", lambda: "SYSTEM")
    monkeypatch.setattr(loop_module, "TOOL_DISPATCH", {"run_rsa": fake_rsa})
    monkeypatch.setattr(loop_module, "_append_to_log", logged.append)
    monkeypatch.setattr(loop_module, "_network_facts", lambda *a, **k: {})
    monkeypatch.setattr(loop_module, "_cim_context", lambda *a, **k: {})
    monkeypatch.setattr(rb, "check", slow_check)

    # Synchronous reading check: total_s must be >= checks_s
    loop_module.run_agent_turn("check", [], conversation_id="c_sync", reading_check=True, reflection="off")
    rec = logged[-1]
    assert rec["timing"]["total_s"] >= rec["timing"]["checks_s"]

    # Async reading check: returns immediately and populates pending future
    monkeypatch.setattr(loop_module, "get_provider", lambda *a, **k: StubProvider())
    loop_module.run_agent_turn("check async", [], conversation_id="c_async", reading_check="async", reflection="off")
    rec_async = logged[-1]
    fut = loop_module.pop_pending_reading_check(rec_async["turn_key"])
    assert fut is not None
    rep, _note = fut.result(timeout=2.0)
    assert rep is not None and "reading_check" in rec_async


def test_network_map_batches_edges_into_few_traces():
    net = pn.case30()
    payload = {
        "name": "IEEE 30",
        "buses": [{"index": int(i), "name": f"Bus {i}", "vn_kv": float(r["vn_kv"]), "in_service": True}
                  for i, r in net.bus.iterrows()],
        "branches": [{"index": int(i), "name": f"L{i}", "from_bus": int(r.from_bus),
                      "to_bus": int(r.to_bus), "kind": "line", "in_service": True}
                     for i, r in net.line.iterrows()],
        "external_grids": [{"bus": int(net.ext_grid.bus.iloc[0])}],
    }
    net_map = nm.from_payload(payload)
    pos = nm.compute_layout(net_map)
    fig = render_network_map(net_map, pos)
    line_traces = [t for t in fig.data if t.mode == "lines"]
    # 41+ edges batched into just a handful of traces (instead of 41+ traces)
    assert len(line_traces) <= 6
    segments = sum(sum(1 for x in t.x if x is None) for t in line_traces)
    assert segments == len(net_map.edges)


def test_capture_results_isolates_concurrent_turns():
    b1, b2 = [], []
    barrier = threading.Barrier(2, timeout=2.0)

    def worker(bucket, tag):
        with tools_module.capture_results(bucket, mirror=False):
            barrier.wait()
            tools_module._record("run_rsa", {"tag": tag})

    t1 = threading.Thread(target=worker, args=(b1, "s1"))
    t2 = threading.Thread(target=worker, args=(b2, "s2"))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert b1 == [("run_rsa", {"tag": "s1"})]
    assert b2 == [("run_rsa", {"tag": "s2"})]


def test_openai_responses_streaming_emits_deltas_and_preserves_usage(monkeypatch):
    import json
    from llm_agent.agent.providers.openai import OpenAIProvider

    events = [
        'event: response.output_text.delta',
        'data: ' + json.dumps({"type": "response.output_text.delta", "delta": "Grid "}),
        'event: response.output_text.delta',
        'data: ' + json.dumps({"type": "response.output_text.delta", "delta": "is secure."}),
        'event: response.completed',
        'data: ' + json.dumps({
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "Grid is secure."}]}],
                "usage": {"input_tokens": 17000, "output_tokens": 12, "input_tokens_details": {"cached_tokens": 16500}},
            },
        }),
    ]

    class FakeStreamResp:
        status_code = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def iter_lines(self): return iter(events)

    class FakeClient:
        is_closed = False
        def stream(self, method, url, **kwargs):
            assert url.endswith("/responses") and kwargs["json"]["stream"] is True
            return FakeStreamResp()

    p = OpenAIProvider(api_key="sk-test", model="gpt-test")
    p.api = "responses"
    p._pooled_client = FakeClient()
    seen = []
    resp = p.stream_chat([{"role": "user", "content": "hi"}], [], "SYS", on_text_chunk=seen.append)
    assert seen == ["Grid ", "is secure."]
    assert resp.text == "Grid is secure."
    assert resp.raw["usage"]["input_tokens_details"]["cached_tokens"] == 16500


def test_provenance_ignores_digits_inside_known_element_names():
    from llm_agent.agent import provenance as pv

    record = {
        "grid": {"unit_names": ["WKA 7", "PV 9", "CHP diesel 1", "Residential fuel cell 2"]},
        "tool_calls": [{"name": "get_current_conditions", "args": {}}],
        "tool_results": [{"name": "get_current_conditions", "result": {
            "generators": [
                {"name": "WKA 7", "p_mw": 0.18},
                {"name": "PV 9", "p_mw": 0.10},
                {"name": "CHP diesel 1", "p_mw": 0.10},
                {"name": "Residential fuel cell 2", "p_mw": 0.00},
            ],
        }}],
        "assistant": "WKA 7 0.18 MW; PV 9 and CHP diesel 1 0.10 MW each; Residential fuel cell 2 0.00 MW.",
    }
    report = pv.check_turn(record)
    values = [v.claim.value for v in report.verdicts]
    assert values == [0.18, 0.10, 0.0]
    assert all(v.status == pv.GROUNDED for v in report.verdicts)


def test_without_form_blanks_strips_placeholder_option_values():
    from llm_agent.agent.validators import without_form_blanks

    assert "option" not in without_form_blanks({"option": "base", "network": "base"})
    assert "option" not in without_form_blanks({"option": "", "load_scaling_factor": 1.0})
    assert "option" not in without_form_blanks({"option": "none"})
    assert without_form_blanks({"option": "S2:cheapest"}) == {"option": "S2:cheapest"}
    assert without_form_blanks({"option": "S999:cheapest"}) == {"option": "S999:cheapest"}


def test_build_opf_model_survives_nonconverged_nan_results():
    """When a post-contingency AC power flow fails to converge, net.res_bus and
    net.res_sgen hold NaNs; build_opf_model must fall back to net_base / flat
    start and input p_mw/q_mvar rather than poisoning Pyomo/IPOPT with NaN."""
    import copy
    import math
    import pandapower as pp
    import pandapower.networks as pn
    from pyomo.environ import value
    from backend import flex_engine as fe, network_loader as nl

    net_base = pn.case14()
    pp.runpp(net_base)
    net_nan = copy.deepcopy(net_base)
    net_nan.res_bus["vm_pu"] = float("nan")
    net_nan.res_bus["va_degree"] = float("nan")
    if not net_nan.res_gen.empty:
        net_nan.res_gen["p_mw"] = float("nan")
        net_nan.res_gen["q_mvar"] = float("nan")
    if not net_nan.res_ext_grid.empty:
        net_nan.res_ext_grid["p_mw"] = float("nan")
        net_nan.res_ext_grid["q_mvar"] = float("nan")

    db = nl.build_ybus_full(net_base)
    m = fe.build_opf_model(
        net_nan, net_base,
        db["Yff_r"], db["Yff_i"], db["Yft_r"], db["Yft_i"],
        db["TAPS"], db["trafo_ranges"], db["trafo_defaults"], db["branch_to_trafo"],
    )
    for b in m.B:
        assert math.isfinite(float(value(m.V[b])))
        assert math.isfinite(float(value(m.theta[b])))
    for g in m.G:
        assert math.isfinite(float(value(m.Pg_base[g])))
        assert math.isfinite(float(value(m.Qg_base[g])))
        assert math.isfinite(float(value(m.Pg_new[g])))
        assert math.isfinite(float(value(m.Qg_new[g])))



