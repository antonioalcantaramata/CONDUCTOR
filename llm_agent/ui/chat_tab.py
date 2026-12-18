"""ui/chat_tab.py — Conversation view, Deep Research progress card, and chat input fragment."""

from __future__ import annotations

import html
import inspect as _inspect
import logging
import threading
import time
from dataclasses import dataclass, field

import streamlit as st

from agent import loop as _loop_module
from agent import network_map as _network_map
from agent import recommender as _recommender
from agent import staleness as _staleness
from agent import timeline as _tl
from agent import tool_registry as _tools_reg
from agent import tools as _tools_module
from agent import trace as _trace
from agent.config import READING_CHECK
from .advisor_panel import (
    _log_suggestion_outcome,
    _render_agent_panel,
    _render_answer_footer,
)
from .evidence_card import (
    _render_answer_text,
    _render_deep_badge,
    _render_evidence,
    _render_investigation,
    _render_report_download,
    render_charts,
)
from .onboarding import _privacy_reminder
from .state import (
    _agent_busy,
    _attempt,
    _dedupe_tool_results,
    _earlier_context_block,
    _fetch_assumptions,
    _fetch_settings,
    _invalidate_run_memo,
    _persist_current_conversation,
    _reflection_mode,
    _reset_if_network_changed,
    _settings_change_record,
    _ui_busy,
    _warn_if_grid_identity_unverified,
)
from .theme import _AVATARS, _BRAND_NAME, _MARK_URI

def _safe_attention(record: dict | None) -> list[str]:
    """`needs_attention`, never allowed to cost the answer it describes."""
    try:
        return _recommender.needs_attention(record)
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).warning("Could not compute the attention reasons.", exc_info=True)
        return []


# ---------------------------------------------------------------------------
# Deep Research — while the operator waits
#
# An investigation in depth runs a dozen studies. Listing each one buries the
# question under tool names; this card shows where the investigation is and
# what it has found so far, from the studies' own results. The full list stays
# in the collapsed box under it. If the model decides the question is not an
# investigation, the card says so and the usual list opens instead.
# ---------------------------------------------------------------------------

_DEEP_PHASES = (("question", "Reading the question"), ("cause", "Finding the cause"),
                ("references", "Checking the cause against other moments"),
                ("prevention", "Could it have been avoided?"), ("recurring", "Does it recur?"),
                ("record", "Recording what was tested"), ("answer", "Writing and checking the answer"))
# Calls that do not tell an investigation from an analysis.
_NEUTRAL_TOOLS = {"get_current_timestamp", "locate_network_element", "get_current_conditions",
                  "get_element_timeseries", "record_investigation"}


class _DeepProgress:
    """The Deep Research card: one row per phase, its state and what it found."""

    def __init__(self, slot, status_box):
        self.slot, self.status_box = slot, status_box
        self.state = {key: "todo" for key, _ in _DEEP_PHASES}
        self.detail: dict[str, str] = {}
        self.state["question"] = "run"
        self.known = ""
        self.studies = 0
        self.analysis = False
        self.started = time.time()
        self.render()

    def _set(self, key: str, state: str, detail: str | None = None) -> None:
        self.state[key] = state
        if detail:
            self.detail[key] = detail

    def on_event(self, event: str, data: dict) -> None:
        name = data.get("name")
        result = data.get("result") if isinstance(data.get("result"), dict) else {}
        if event == "tool_start" and not self.analysis and name not in _NEUTRAL_TOOLS \
                and name not in ("investigate", "test_prevention") and self.studies == 0:
            # The model judged the question not an investigation.
            self.analysis = True
            self.status_box.update(label="Answering as an analysis…", state="running", expanded=True)
        if self.analysis:
            self.render()
            return
        if event == "tool_start" and name == "investigate":
            self._set("question", "done")
            self._set("recurring" if (data.get("args") or {}).get("recurring") else "cause", "run")
        elif event == "tool_done" and name == "investigate" and not result.get("error"):
            self.studies += 1
            if result.get("mode") == "recurring":
                top = (result.get("causes") or [{}])[0]
                self._set("recurring", "done", (f"{top.get('cause')} is the main cause in {top.get('episodes')} "
                                                f"of the episodes" if result.get("recurs") else
                                                "no single cause recurs") if top else None)
            else:
                main = result.get("main_cause")
                share = next((f["share_pct"] for f in result.get("factors") or [] if f["factor"] == main), None)
                self._set("cause", "done", f"{self.studies} stud{'y' if self.studies == 1 else 'ies'} so far")
                if main and share is not None:
                    self.known = f"{main}: {share:.0f} % of the change" + (
                        f", against {(result.get('reference') or {}).get('label')}" if result.get("reference") else "")
                rr = result.get("reference_robustness")
                if rr:
                    self._set("references", "done", "the main cause holds" if rr.get("holds")
                              else "the main cause depends on the reference")
        elif event == "tool_start" and name == "test_prevention":
            self._set("question", "done")
            self._set("prevention", "run")
        elif event == "tool_done" and name == "test_prevention" and not result.get("error"):
            warn = result.get("warning") or {}
            enough = next((a["smallest"]["action"] for a in result.get("actions") or [] if a.get("smallest")), None)
            self._set("prevention", "done",
                      (f"{warn.get('lead_minutes')} min of warning · " if warn.get("seen") else "no warning · ")
                      + (f"enough: {enough}" if enough else "nothing tested was enough"))
        elif event == "tool_done" and name == "record_investigation" and result.get("status") == "recorded":
            counts = result.get("counts") or {}
            self._set("record", "done", " · ".join(f"{n} {w}" for w, n in (
                ("supported", counts.get("supported")), ("ruled out", counts.get("refuted")),
                ("not tested", counts.get("untested"))) if n))
        elif event in ("reflection", "reading_check"):
            self._set("answer", "run")
        self.render()

    def finish(self) -> None:
        for key, state in self.state.items():
            self.state[key] = "done" if state == "run" else ("skip" if state == "todo" else state)
        self.render()

    def render(self) -> None:
        # When it started, not a running count: the card redraws on each step,
        # and a count frozen between steps read as a stuck investigation.
        clock = "started " + time.strftime("%H:%M", time.localtime(self.started))
        if self.analysis:
            self.slot.markdown(
                "<div class='dr-card'><div class='dr-head'><span class='dr-title'>Deep Research</span>"
                f"<span class='dr-clock'>{clock}</span></div><div class='dr-note'>Not needed for this question: "
                "it is not a <i>why</i> about a problem in the grid, so CONDUCTOR is answering it as an "
                "analysis.</div></div>", unsafe_allow_html=True)
            return
        icons = {"todo": "<span class='dr-dot'></span>", "run": "<span class='conductor-spin dr-spin'></span>",
                 "done": "<span class='dr-ok'>✓</span>", "skip": "<span class='dr-skip'>–</span>"}
        rows = "".join(
            f"<div class='dr-row dr-{self.state[key]}'>{icons[self.state[key]]}<span class='dr-label'>{label}</span>"
            + (f"<span class='dr-detail'>{html.escape(self.detail[key])}</span>" if key in self.detail else "")
            + "</div>" for key, label in _DEEP_PHASES)
        known = (f"<div class='dr-known'><b>Found so far:</b> {html.escape(self.known)}</div>" if self.known else "")
        self.slot.markdown(
            f"<div class='dr-card'><div class='dr-head'><span class='dr-title'>Deep Research</span>"
            f"<span class='dr-clock'>{clock}</span></div>{rows}{known}</div>", unsafe_allow_html=True)


def _queue_turn() -> None:
    """Send's callback: record the question. The fragment's rerun then draws a
    waiting line instead of the box before the turn starts — a box that stays
    on screen during a turn looks ready to take the next question, and is not."""
    n = st.session_state.get('_box_n', 0)
    typed = (st.session_state.get(f"chat_box_{n}") or "").strip()
    if typed:
        st.session_state._pending_turn = typed
        # One question only: the switch is a new widget with every box.
        st.session_state._pending_deep = st.session_state.get(f"deep_{n}") == "deep"
        st.session_state._turn_redraw = True
        st.session_state.pop("_attempts_turn", None)


@dataclass
class _ActiveTurnJob:
    """In-flight agent turn executing on a background daemon thread so Streamlit
    stays idle between short polling ticks and the Stop button responds instantly."""

    effective_input: str
    llm_input: str
    deep: bool
    swapped: str | None
    settings_before: dict | None
    conversation_id: str
    cancel_ev: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    events: list[tuple[str, dict]] = field(default_factory=list)
    chunks: list[str] = field(default_factory=list)
    result: tuple[str, list] | None = None
    charts: list[tuple[str, dict]] | None = None
    exc: BaseException | None = None
    started_at: float = field(default_factory=time.time)


def _request_cancel() -> None:
    """Stop the active study cleanly and notify the backend to abort in-flight work."""
    st.session_state._cancel_requested = True
    job = st.session_state.pop("_active_job", None)
    if isinstance(job, _ActiveTurnJob):
        job.cancel_ev.set()
    ev = st.session_state.pop("_active_cancel_event", None)
    if isinstance(ev, threading.Event):
        ev.set()
    st.session_state.pop("_pending_turn", None)
    st.session_state.pop("_pending_deep", None)
    st.session_state.pop("_attempts_turn", None)
    threading.Thread(
        target=_tools_module.cancel_active_studies,
        daemon=True,
        name="conductor-cancel",
    ).start()


def _busy_bar(text: str, who: str = "conductor") -> None:
    """Where the chat box is, while CONDUCTOR (blue) or the AI agent (purple)
    is working: a spinner, one line, and (for CONDUCTOR) a Stop button."""
    with st.container(border=True, key="chat_busy"):
        if who == "conductor":
            c_msg, c_stop = st.columns([0.84, 0.16], vertical_alignment="center")
            c_msg.markdown(
                f"<div class='conductor-busy conductor-busy-{who}'><span class='conductor-spin'></span>"
                f"<span>{html.escape(text)}</span></div>",
                unsafe_allow_html=True,
            )
            c_stop.button(
                "Stop",
                icon=":material/stop_circle:",
                type="secondary",
                width="stretch",
                key="stop_study_btn",
                on_click=_request_cancel,
                help="Stop the active study and cancel any running backend calculation.",
            )
        else:
            st.markdown(f"<div class='conductor-busy conductor-busy-{who}'><span class='conductor-spin'></span>"
                        f"<span>{html.escape(text)}</span></div>", unsafe_allow_html=True)


def _render_event_line(event: str, data: dict, status_box, status_body, progress_lines: dict,
                       deep_progress: _DeepProgress | None) -> None:
    """Render one live loop event into the in-progress status box."""
    if deep_progress is not None:
        try:
            deep_progress.on_event(event, data)
        except Exception:  # noqa: BLE001 — the card must never stop the question
            logging.getLogger(__name__).warning("Deep Research card failed.", exc_info=True)
    with status_body:
        if event == "tool_progress":
            label = _tools_reg.label(data["name"])
            line = progress_lines.get(data["name"])
            if line is None:
                line = progress_lines[data["name"]] = st.empty()
            line.markdown(f"⏳ {label}: {data.get('text', '')}")
            status_box.update(label=f"{label}: {data.get('text', '')}", state="running", expanded=True)
            return
        if event == "tool_done" and data["name"] in progress_lines:
            progress_lines.pop(data["name"]).empty()
            status_box.update(label="Thinking…", state="running", expanded=True)
        if event == "llm_call":
            turn = data.get("turn", 1)
            st.write("⚡ Calling your LLM Orchestrator…" if turn == 1 else f"⚡ LLM Orchestrator reasoning (turn {turn})…")
        elif event == "tool_start":
            label = _tools_reg.label(data["name"])
            st.write(f"⚙️ Running **{label}**…")
        elif event == "tool_done":
            label = _tools_reg.label(data["name"])
            has_error = isinstance(data.get("result"), dict) and "error" in data["result"]
            took = (f" ({_trace.seconds(data['duration_s'])})"
                    if isinstance(data.get("duration_s"), (int, float)) else "")
            st.write(f"⚠️ **{label}** returned an error{took}" if has_error
                     else f"✅ **{label}** complete{took}")
        elif event == "tool_error":
            label = _tools_reg.label(data["name"])
            st.write(f"❌ **{label}** failed: {data.get('error', '')}")
        elif event == "tool_reused":
            label = _tools_reg.label(data["name"])
            st.write(f"↺ **{label}** already "
                     + ("failed" if data.get("failed") else "ran")
                     + f" with the same arguments (step {data.get('same_as')}) — not run again")
        elif event == "tool_rejected":
            label = _tools_reg.label(data["name"])
            st.write(f"🛑 **{label}** not run — invalid parameters: " + "; ".join(data.get("problems", [])))
        elif event == "parameter_warning":
            label = _tools_reg.label(data["name"])
            st.write(f"⚠️ **{label}** ran with unusual parameters: " + "; ".join(data.get("problems", [])))
        elif event == "integrity_warning":
            label = _tools_reg.label(data["name"])
            st.write(f"⚠️ **{label}** returned an internally inconsistent result: " + "; ".join(data.get("problems", [])))
        elif event == "reflection":
            n_g = data.get("n_findings", 0)
            n_c = data.get("n_conflicts", 0)
            n_m = data.get("n_gaps", 0)
            parts = []
            if n_g:
                parts.append(f"{n_g} figure(s) not traced to the evidence")
            if n_c:
                parts.append(f"{n_c} described against its own record")
            if n_m:
                parts.append(f"{n_m} thing(s) the question asked for and the answer omits")
            if not data.get("triggered"):
                st.write("🔎 Answer checks: every figure traced and consistent")
            elif data.get("shown"):
                st.write(f"🔎 Answer checks: {'; '.join(parts)} — returning to the agent")
            else:
                st.write(f"🔎 Answer checks: {'; '.join(parts)} (recorded only)")
        elif event == "deep_reminder":
            st.write("🔬 Deep Research: going deeper before answering — "
                     + "; ".join(m.split(" (`")[0] for m in data.get("missing", [])))
        elif event == "reading_check":
            st.write(f"🔁 Reading check: re-running the **{_tools_reg.label(data['name'])}** with "
                     f"{data.get('reading', 'another reading')}…")
        elif event == "reading_check_done":
            mark = "⚠️" if data.get("changes") else "✅"
            st.write(f"{mark} Reading check: {data.get('headline', '')}")
        elif event == "model_loading":
            st.write(
                f"⏳ Loading **{data.get('model', 'the model')}** into memory "
                "and reprocessing the prompt — this can take a few minutes "
                "when the model has been idle. Later questions are fast."
            )
        elif event == "retry":
            reason = data.get("reason", "Transient error")
            wait = data.get("wait_s", "?")
            attempt = data.get("attempt", "?")
            total = data.get("total", "?")
            st.write(f"⚠️ {reason} — waiting {wait}s before retry {attempt}/{total}…")
        elif event == "model_switch":
            how = "answered by" if data.get("temporary") else "switched to"
            st.write(f"🔁 {data.get('reason', 'Model unavailable')} — {how} "
                     f"`{data.get('to')}` (was `{data.get('from')}`).")
            if not data.get("temporary"):
                st.session_state._model_switch_note = (
                    f"Now using `{data.get('to')}`: {data.get('reason')}.")


def _finalize_turn(
    effective_input: str,
    llm_input: str,
    final_text: str,
    updated_history: list,
    worker_tool_results: list,
    settings_before: dict | None,
) -> None:
    """Persist a completed turn into `st.session_state`."""
    _invalidate_run_memo()
    st.session_state.history = updated_history

    if worker_tool_results:
        for tname, tres in worker_tool_results:
            if tname in ("get_current_timestamp", "advance_timestamp"):
                new_ts = tres.get("current_timestamp", tres.get("timestamp"))
                if new_ts:
                    st.session_state.current_ts = new_ts
                    break

    turn_point = _network_map.operating_point_of(worker_tool_results)
    if turn_point:
        st.session_state.system_ts = turn_point

    charts_this_turn = _dedupe_tool_results(worker_tool_results)
    assistant_text = final_text if final_text else "_No text response from agent._"

    turn_trace = None
    turn_record = None
    try:
        record = _loop_module.latest_record_for(llm_input, st.session_state.ui_conversation_id)
        if record is not None:
            turn_record = record
            turn_trace = _trace.build(record)
        elif _loop_module.session_log:
            logging.getLogger(__name__).warning(
                "Skipping the audit panel: the newest log record is for a different question.")
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).warning("Could not build the answer trace.", exc_info=True)

    st.session_state.messages.append({"role": "user", "text": effective_input, "charts": None})
    st.session_state.pop("_pending_turn", None)
    st.session_state.pop("_pending_deep", None)
    st.session_state.pop("_attempts_turn", None)
    st.session_state.pop("_active_job", None)
    st.session_state.pop("_active_cancel_event", None)
    st.session_state.messages.append({
        "role": "assistant",
        "text": assistant_text,
        "charts": charts_this_turn,
        "trace": turn_trace,
        "record": turn_record,
        "attention": _safe_attention(turn_record),
        "context": _staleness.stamp(charts_this_turn, _fetch_assumptions()),
        "settings_change": _settings_change_record(settings_before, _fetch_settings()),
    })
    _user_turns = sum(1 for m in st.session_state.messages if m.get("role") == "user")
    _real_turn = "cancel_event" in _inspect.signature(_loop_module.run_agent_turn).parameters
    _persist_current_conversation(trigger_auto_title=(_user_turns == 1 and _real_turn))
    _warn_if_grid_identity_unverified()


def _start_background_turn(effective_input: str) -> _ActiveTurnJob:
    """Launch `run_agent_turn` on a daemon thread and return its `_ActiveTurnJob`."""
    st.session_state._box_value = ""
    st.session_state._box_n = st.session_state.get("_box_n", 0) + 1
    swapped = _reset_if_network_changed()

    _view = st.session_state.get("op_view") or {}
    _note = _tl.agent_note(_view.get("mode", _tl.MEASURED), _view.get("ts"))
    llm_input = f"{_note}\n\n{effective_input}" if _note else effective_input

    try:
        _log_suggestion_outcome(effective_input)
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).warning("Could not log the suggestion outcome.", exc_info=True)

    deep = bool(st.session_state.get("_pending_deep"))
    settings_before = _fetch_settings()
    conv_id = st.session_state.ui_conversation_id

    job = _ActiveTurnJob(
        effective_input=effective_input,
        llm_input=llm_input,
        deep=deep,
        swapped=swapped,
        settings_before=settings_before,
        conversation_id=conv_id,
    )
    st.session_state._active_job = job
    st.session_state._active_cancel_event = job.cancel_ev

    _turn_params = _inspect.signature(_loop_module.run_agent_turn).parameters
    _supports_stream = "on_text_chunk" in _turn_params
    _want_rc = bool(st.session_state.get("reading_check", READING_CHECK))

    def _bg_on_event(event: str, data: dict) -> None:
        with job.lock:
            job.events.append((event, data))

    def _bg_on_chunk(delta: str) -> None:
        with job.lock:
            job.chunks.append(delta)

    bg_kwargs: dict = dict(
        user_message=llm_input,
        history=list(st.session_state.history),
        conversation_id=conv_id,
        on_event=_bg_on_event,
        reflection=_reflection_mode(),
        earlier_context=_earlier_context_block(),
        reading_check="async" if (_want_rc and _supports_stream) else _want_rc,
        deep=deep,
        cancel_event=job.cancel_ev,
    )
    if _supports_stream:
        bg_kwargs["on_text_chunk"] = _bg_on_chunk

    def _run_worker() -> None:
        try:
            res = _loop_module.run_agent_turn(**bg_kwargs)
            if not job.cancel_ev.is_set():
                job.result = res
                job.charts = list(_tools_module._last_tool_results)
        except BaseException as exc:  # noqa: BLE001
            job.exc = exc
        finally:
            job.done.set()

    threading.Thread(target=_run_worker, daemon=True, name="conductor-turn").start()
    return job


@st.fragment(run_every=0.35)
def _poll_active_turn() -> None:
    """Non-blocking poller for an in-flight background turn.

    Because Streamlit is idle between 0.35 s ticks, clicking Stop executes
    `_request_cancel()` immediately instead of waiting for the turn to finish.
    """
    job = st.session_state.get("_active_job")
    if not isinstance(job, _ActiveTurnJob):
        st.rerun(scope="app")
        return

    if job.cancel_ev.is_set():
        st.session_state.pop("_active_job", None)
        st.session_state.pop("_pending_turn", None)
        st.session_state.pop("_pending_deep", None)
        st.session_state.pop("_attempts_turn", None)
        st.session_state._cancel_requested = True
        st.rerun(scope="app")
        return

    if job.done.is_set():
        if isinstance(job.exc, _tools_module.TurnCancelledError):
            st.session_state.pop("_active_job", None)
            st.session_state.pop("_pending_turn", None)
            st.session_state.pop("_pending_deep", None)
            st.session_state.pop("_attempts_turn", None)
            st.session_state._cancel_requested = True
            st.rerun(scope="app")
            return
        if job.exc is not None:
            st.session_state.pop("_active_job", None)
            st.session_state.pop("_pending_turn", None)
            st.session_state.pop("_pending_deep", None)
            st.session_state.pop("_attempts_turn", None)
            st.session_state._turn_error = str(job.exc)
            st.rerun(scope="app")
            return
        if job.result is not None:
            final_text, updated_history = job.result
            _finalize_turn(
                job.effective_input,
                job.llm_input,
                final_text,
                updated_history,
                job.charts or [],
                job.settings_before,
            )
            st.rerun(scope="app")
            return

    # Still running: render in-progress conversation view + instant Stop button.
    if job.swapped:
        st.info(
            f"**Network changed — started a new conversation.**\n\n"
            f"Now analysing **{job.swapped}**. Earlier messages referred to a "
            f"different network, so they were cleared rather than mixed into this one."
        )
    with st.chat_message("user"):
        st.markdown(job.effective_input)
    with st.chat_message("assistant", avatar=_AVATARS["assistant"]):
        with job.lock:
            events_snap = list(job.events)
            chunks_snap = list(job.chunks)
        deep_slot = st.empty() if job.deep else None
        status_box = st.status("The studies it runs" if job.deep else "Thinking…", expanded=not job.deep)
        deep_progress = _DeepProgress(deep_slot, status_box) if job.deep else None
        if deep_progress is not None:
            deep_progress.started = job.started_at
            deep_progress.render()
        status_body = status_box.container()
        progress_lines: dict = {}
        for ev_name, ev_data in events_snap:
            _render_event_line(ev_name, ev_data, status_box, status_body, progress_lines, deep_progress)
        if chunks_snap:
            st.markdown("".join(chunks_snap) + "▌")

    _busy_bar("CONDUCTOR is working on your question — click Stop to cancel.")


@st.fragment
def _chat_input_fragment():
    """Input box + turn processing, isolated in a fragment.

    Submitting the form triggers a *fragment-scoped* rerun, so the slow agent
    call does not put the conversation history above into rerun-limbo — which is
    what greyed-out / "ghosted" the previous answer for the whole wait. Once the
    reply is ready we fold it into history with a fast full rerun.
    """
    # The in-progress turn renders here, just above the form.
    work = st.container()

    if st.session_state.pop("_cancel_requested", False):
        st.session_state.pop("_active_job", None)
        st.session_state.pop("_pending_turn", None)
        st.session_state.pop("_pending_deep", None)
        st.session_state.pop("_attempts_turn", None)
        st.session_state.pop("_active_cancel_event", None)
        st.info("⏹ Study stopped by operator.")

    turn_err = st.session_state.pop("_turn_error", None)
    if turn_err:
        st.error(turn_err)

    if isinstance(st.session_state.get("_active_job"), _ActiveTurnJob):
        with work:
            _poll_active_turn()
        return

    pending_turn = st.session_state.get("_pending_turn")
    if pending_turn is not None:
        if st.session_state.pop("_turn_redraw", False):
            # Sent from this fragment: redraw the whole page first, so the
            # panel's controls are disabled before the turn starts.
            st.rerun(scope="app")
        _turn_params = _inspect.signature(_loop_module.run_agent_turn).parameters
        if "cancel_event" in _turn_params:
            _start_background_turn(pending_turn)
            with work:
                _poll_active_turn()
            return
        if not _attempt("_turn"):
            st.session_state.pop("_pending_turn", None)
            st.session_state.pop("_attempts_turn", None)
            st.warning("The question was interrupted twice and was not answered — please send it again.")
        else:
            _busy_bar("CONDUCTOR is working on your question — you can ask the next one when it finishes.")
            _process_turn(pending_turn, work)
            return
    if _agent_busy():
        _busy_bar("The advisor is thinking — CONDUCTOR's chat box is back in a moment.", who="agent")
        return

    # Apply a pending prefill (example query, AI Agent Suggestion) BEFORE the
    # widget renders — as a new widget whose initial value is the text.
    #
    # Assigning the text to the widget's key instead looks equivalent and is
    # not: once the form has been submitted once, `clear_on_submit` leaves the
    # browser holding an empty value, the assignment never reaches the box, and
    # Send submits nothing — the operator had to type something before Send
    # worked. A fresh key per prefill sidesteps that; verified in a real
    # browser, which the headless app tests cannot do.
    st.session_state.setdefault("_box_n", 0)
    st.session_state.setdefault("_box_value", "")
    if st.session_state.get("_box_pending") is not None:
        st.session_state._box_value = st.session_state._box_pending
        st.session_state._box_pending = None
        st.session_state._box_n += 1

    with st.form("chat_form", clear_on_submit=True):
        # Labelled as CONDUCTOR's: the advisor has its own box in its panel,
        # and only this one runs studies.
        # One row sized by its content: the label only as wide as itself.
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            # The brand mark and wordmark: whose box this is (the advisor has its own).
            st.markdown(f"<span class='conductor-who'><img src='{_MARK_URI}' alt=''/>CONDUCTOR</span>",
                        unsafe_allow_html=True, width="content")
            typed = st.text_input(
                "Ask CONDUCTOR",
                key=f"chat_box_{st.session_state._box_n}",
                value=st.session_state._box_value,
                placeholder="Ask CONDUCTOR to run, compare or explain a study…",
                label_visibility="collapsed",
                width="stretch",
            )
            # One icon, filled when on: the box keeps its width. Off again after each question.
            st.pills("Deep Research", options=["deep"], format_func=lambda _: ":material/biotech:",
                     key=f"deep_{st.session_state._box_n}", label_visibility="collapsed",
                     help=("**Deep Research** — for *why* questions about a problem in the grid: CONDUCTOR "
                           "investigates in depth (its own hypotheses, other moments, could it have been "
                           "avoided, does it recur). One to three minutes. For analyses leave it off: the model "
                           "decides anyway. It switches itself off after each question."))
            st.form_submit_button("Run", width=96, type="primary", on_click=_queue_turn,
                                  help="CONDUCTOR runs the studies and answers with solver results.")
    del typed


def _process_turn(effective_input: str, work) -> None:
    """Synchronous turn fallback (used when `run_agent_turn` is a scripted stub without `cancel_event`)."""
    st.session_state._box_value = ""
    st.session_state._box_n += 1
    _swapped = _reset_if_network_changed()

    _view = st.session_state.get("op_view") or {}
    _note = _tl.agent_note(_view.get("mode", _tl.MEASURED), _view.get("ts"))
    llm_input = f"{_note}\n\n{effective_input}" if _note else effective_input

    try:
        _log_suggestion_outcome(effective_input)
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).warning("Could not log the suggestion outcome.", exc_info=True)

    with work:
        if _swapped:
            st.info(
                f"**Network changed — started a new conversation.**\n\n"
                f"Now analysing **{_swapped}**. Earlier messages referred to a "
                f"different network, so they were cleared rather than mixed into this one."
            )
        with st.chat_message("user"):
            st.markdown(effective_input)
        with st.chat_message("assistant", avatar=_AVATARS["assistant"]):
            deep = bool(st.session_state.get("_pending_deep"))
            deep_slot = st.empty() if deep else None
            status_box = st.status("The studies it runs" if deep else "Thinking…", expanded=not deep)
            deep_progress = _DeepProgress(deep_slot, status_box) if deep else None
            status_body = status_box.container()
            progress_lines: dict = {}

            def _on_event(event: str, data: dict) -> None:
                _render_event_line(event, data, status_box, status_body, progress_lines, deep_progress)

            settings_before = _fetch_settings()
            stream_slot = st.empty()
            stream_chunks: list[str] = []

            def _on_text_chunk(delta: str) -> None:
                stream_chunks.append(delta)
                stream_slot.markdown("".join(stream_chunks) + "▌")

            _turn_params = _inspect.signature(_loop_module.run_agent_turn).parameters
            _supports_stream = "on_text_chunk" in _turn_params
            _want_rc = bool(st.session_state.get("reading_check", READING_CHECK))
            _turn_kwargs: dict = dict(
                user_message=llm_input,
                history=st.session_state.history,
                conversation_id=st.session_state.ui_conversation_id,
                on_event=_on_event,
                reflection=_reflection_mode(),
                earlier_context=_earlier_context_block(),
                reading_check="async" if (_want_rc and _supports_stream) else _want_rc,
                deep=deep,
            )
            if _supports_stream:
                _turn_kwargs["on_text_chunk"] = _on_text_chunk

            try:
                final_text, updated_history = _loop_module.run_agent_turn(**_turn_kwargs)
                if deep_progress is not None:
                    deep_progress.finish()
                if stream_chunks:
                    stream_slot.markdown(final_text if final_text else "_No text response from agent._")
                _finalize_turn(
                    effective_input,
                    llm_input,
                    final_text,
                    updated_history,
                    list(_tools_module._last_tool_results),
                    settings_before,
                )
                status_box.update(label="Analysis complete", state="complete", expanded=False)
            except _tools_module.TurnCancelledError:
                st.session_state.pop("_pending_turn", None)
                st.session_state.pop("_pending_deep", None)
                st.session_state.pop("_attempts_turn", None)
                status_box.update(label="Study stopped", state="complete", expanded=False)
                st.info("⏹ Study stopped by operator.")
                st.rerun(scope="app")
            except RuntimeError as exc:
                st.session_state.pop("_pending_turn", None)
                st.session_state.pop("_pending_deep", None)
                st.session_state.pop("_attempts_turn", None)
                status_box.update(label="Error", state="error", expanded=True)
                with status_box:
                    st.error(str(exc))
                st.stop()

    st.rerun(scope="app")




def render_chat_tab() -> None:
    """Render the conversation column and collapsible advisor side panel."""
    # The AI agent starts closed — the conversation is the main work, and the
    # agent is something the operator opens (its launcher is flagged when an
    # answer has concerns). Its column is there from the start, so it can be
    # opened to plan before the first question.
    _privacy_reminder()
    _switch_note = st.session_state.pop("_model_switch_note", None)
    if _switch_note:
        st.info(_switch_note, icon=":material/swap_horiz:")
    _panel_open = st.session_state.get("agent_panel_open", False)
    with st.container(key="chat_layout"):
        _col_chat, _col_agent = st.columns([0.63, 0.37] if _panel_open else [0.955, 0.045],
                                           gap="large" if _panel_open else "small")
    if not st.session_state.messages:
        with _col_chat, st.container(key="welcome_card"):
            st.markdown(
                f"Ask **{_BRAND_NAME}** to run or compare solver-grounded studies — security, N-1, "
                "risk, flexibility, hosting capacity, or what-if proposals. "
                "**Open the advisor** (✨ on the right) to think results through."
            )
            _starters = [
                ("Is the grid secure at the current timestamp?", ":material/verified_user:"),
                ("Find the worst-case timestamp in this week's measurements.", ":material/trending_down:"),
                ("Which single N-1 outage is the most critical right now?", ":material/account_tree:"),
                ("Find a robust corrective dispatch to clear any violations.", ":material/tune:"),
            ]
            with st.container(key="welcome_starters"):
                c1, c2 = st.columns(2, gap="small")
                for idx, (prompt_text, prompt_icon) in enumerate(_starters):
                    col = c1 if idx % 2 == 0 else c2
                    if col.button(prompt_text, icon=prompt_icon, width="stretch",
                                  key=f"starter_{idx}", disabled=_ui_busy()):
                        st.session_state._box_pending = prompt_text
                        st.rerun()
    for _msg_idx, msg in enumerate(st.session_state.messages):
        with _col_chat, st.chat_message(msg["role"], avatar=_AVATARS.get(msg["role"])):
            _render_deep_badge(msg)
            _render_answer_text(msg, f"m{_msg_idx}")
            # Same rule as the audit panel below: the card must never take the
            # conversation view down with it.
            try:
                _render_investigation(msg, f"m{_msg_idx}")
                _render_evidence(msg, f"m{_msg_idx}")
                _render_report_download(msg, f"m{_msg_idx}")
            except Exception:  # noqa: BLE001
                logging.getLogger(__name__).warning(
                    "Could not render the evidence card for message %s.", _msg_idx, exc_info=True)
            if msg.get("charts"):
                render_charts(msg["charts"])
            if msg["role"] == "assistant":
                # Same rule as the audit panel: a failure here must not take
                # the conversation view down with it.
                try:
                    _render_answer_footer(msg, _msg_idx)
                except Exception:  # noqa: BLE001
                    logging.getLogger(__name__).warning(
                        "Could not render the AI agent notes for message %s.", _msg_idx, exc_info=True)
    if not _panel_open:
        # Collapsed: only the open button, where the hide button was, and in
        # view while the conversation scrolls. Highlighted when the latest
        # answer has something the AI agent would flag.
        _flag = bool((st.session_state.messages or [{}])[-1].get("attention"))
        with _col_agent, st.container(key="ai_panel_closed"):
            # A round launcher in the agent's colour (styled in CSS by its
            # key); filled, with a dot, when there is something to flag.
            st.button("✨",
                      key="agent_open_flag" if _flag else "agent_open", disabled=_ui_busy(),
                      help="Open the advisor" + (" — it has something to flag about the latest answer"
                                                  if _flag else ""),
                      on_click=lambda: st.session_state.update(agent_panel_open=True))
    else:
        with _col_agent, st.container(key="ai_panel"):
            try:
                _render_agent_panel()
            except Exception:  # noqa: BLE001
                logging.getLogger(__name__).warning("Could not render the AI agent panel.", exc_info=True)
                st.caption("⚠️ The advisor panel could not be rendered.")

