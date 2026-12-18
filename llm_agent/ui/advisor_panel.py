"""ui/advisor_panel.py — Export/context menus, AI advisor suggestions, discussions, and option handoffs."""

from __future__ import annotations

import difflib
import functools
import html
import logging
import re
import time
from datetime import datetime, timezone

import httpx
import pandas as pd
import streamlit as st

from agent import config as _cfg
from agent import loop as _loop_module
from agent import recommender as _recommender
from agent import session_context as _sc
from agent import settings_change as _settings_change
from agent import tailored_report as _tailored
from agent import timeline as _tl
from agent.config import HTTP_TIMEOUT, last_grid_constants_status
from agent.providers import describe_provider, get_provider
from .evidence_card import (
    _data_line,
    _render_settings_change,
    _render_staleness,
    _report_charts_html,
    _session_report,
)
from .onboarding import _render_context_choice
from .state import (
    _AGENT_SLOT,
    _agent_busy,
    _attempt,
    _context_in_use,
    _current_fingerprint,
    _earlier_context_block,
    _fetch_scenarios,
    _fetch_settings,
    _list_proposals,
    _persist_current_conversation,
    _ui_busy,
    _use_context,
)
from .theme import _active_model_label

_AI_SUGGESTION_CAPTION = ("Run in CONDUCTOR puts a suggestion in CONDUCTOR's chat box — edit it if "
                          "you like, then press Run.")


# ---------------------------------------------------------------------------
# Session context — what this session asked, found and decided, as a Markdown
# file kept for the network; a later start asks whether to continue from it.
# (logic in agent/session_context.py)
# ---------------------------------------------------------------------------

def _pending_studies() -> list[dict]:
    """Studies the advisor proposed that were never asked."""
    asked = {(m.get("text") or "").strip() for m in st.session_state.messages if m.get("role") == "user"}
    out, seen = [], set()
    for disc in _discussions():
        for item in disc.get("thread") or []:
            for study in item.get("studies") or [] if item.get("role") == "advisor" else []:
                prompt = (study.get("prompt") or "").strip()
                if prompt and prompt not in asked and prompt not in seen:
                    seen.add(prompt)
                    out.append(study)
    return out


def _settings_in_force() -> list[str]:
    """What differs from the network as loaded, in the note's own words."""
    now = _fetch_settings()
    if not now:
        return []
    as_loaded = {"load_power_factor": None, "generator_model": {}, "unit_costs": {}, "element_names": {},
                 "unit_names_now": now.get("unit_names_now"), "names_as_loaded": now.get("names_as_loaded"),
                 "default_load_power_factor": now.get("default_load_power_factor")}
    return _settings_change.lines(as_loaded, now)


def _build_session_context(with_summary: bool) -> dict:
    """The file for this session: written from the records, the model's
    summary on top when asked for. Saved for the network."""
    pairs = [(m["record"], m.get("text") or "") for m in st.session_state.messages
             if m.get("role") == "assistant" and m.get("record")]
    records, answers = [r for r, _ in pairs], [a for _, a in pairs]
    status = last_grid_constants_status()
    gc = dict(status.values) if status is not None else {}
    fingerprint = st.session_state.get("_network_fingerprint") or _current_fingerprint() or ""
    meta = {"saved": _sc.now_label(), "network": gc.get("name"), "fingerprint": fingerprint,
            "scenario": (_fetch_scenarios() or {}).get("label"),
            "data": _suggestion_context().get("data_source"),
            "settings": _settings_in_force(),
            "proposals": [f"{p['id']} ({'; '.join((p.get('summary') or {}).get('edits') or []) or 'no edits'})"
                          for p in (_list_proposals() or [])]}
    notes = [d["note"] for d in _discussions() if d.get("note")]
    pending = _pending_studies()
    plain = _sc.build(records, answers, meta=meta, notes=notes, pending=pending)
    summary, unverified, error = ("", (), "")
    if with_summary and records:
        summary, unverified, error = _sc.summarize(plain, records)
    text = _sc.build(records, answers, meta=meta, notes=notes, pending=pending,
                     summary=summary, summary_unverified=unverified) if summary else plain
    path = _sc.save(text, fingerprint)
    _loop_module.log_event({"kind": "context_saved", "conversation": st.session_state.get("ui_conversation_id"),
                            "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                            "path": path, "chars": len(text), "summary": bool(summary),
                            "summary_unverified": list(unverified), "error": error})
    return {"text": text, "path": path, "error": error, "unverified": list(unverified),
            "label": _sc.parse(text).label(), "file_name": f"conductor_context_{datetime.now():%Y%m%d_%H%M}.md"}


def _tailored_session_report() -> dict:
    """The session written up by the model (agent/tailored_report.py): one
    model call; the charts are the session's own and the figures are checked."""
    from plotly.offline import get_plotlyjs

    messages = list(st.session_state.messages)
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            grid = client.get(f"{_cfg.BASE_URL}/api/grid_constants").json()
    except Exception:  # noqa: BLE001 — the report says less, it is still written
        grid = {}
    meta = {"title": f"CONDUCTOR session report — {grid.get('name') or 'grid study'}",
            "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "scenario": (_fetch_scenarios() or {}).get("label"), "network": grid.get("name"),
            "model": _active_model_label(), "data": _data_line(grid), "settings": _settings_in_force(),
            "proposals": [f"{p['id']} ({'; '.join((p.get('summary') or {}).get('edits') or []) or 'no edits'})"
                          for p in (_list_proposals() or [])]}
    notes = [d["note"] for d in _discussions() if d.get("note")]
    body, error = _tailored.write(_tailored.request_text(messages, meta, notes))
    if error:
        return {"error": error}
    turns = _tailored.turn_records(messages)
    wanted = {int(n) for n in re.findall(r"\{\{\s*chart\s+T(\d+)", body, flags=re.IGNORECASE)}
    charts = {n: _report_charts_html(msg["charts"]) for n, msg, _ in turns if n in wanted and msg.get("charts")}
    unverified = _tailored.unverified_figures(body, [r for _, _, r in turns])
    page = _tailored.render(body, meta, charts_by_turn=charts, plotly_js=get_plotlyjs(), unverified=unverified,
                            questions=[(n, r.get("user") or "") for n, _, r in turns])
    _loop_module.log_event({"kind": "tailored_report", "conversation": st.session_state.get("ui_conversation_id"),
                            "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                            "chars": len(body), "charts": sorted(charts), "unverified": list(unverified)})
    return {"bytes": page.encode("utf-8"), "unverified": list(unverified),
            "file_name": f"conductor_report_{datetime.now():%Y%m%d_%H%M}.html"}


def _render_export_menu() -> None:
    """Two reports: the raw record, and the one the model writes from it."""
    empty = not st.session_state.messages
    with st.popover("Export", icon=":material/download:", width="stretch", disabled=empty,
                    help="Export session report (HTML)"):
        with st.container(key="sb_pop_export"):
            st.markdown("**Raw** — the complete record")
            st.caption("Every question and answer as given, with its charts and evidence, and the scenario, "
                       "assumptions and proposals. One HTML file that opens offline.")
            st.download_button(
                "Download the raw report", icon=":material/download:", width="stretch", key="export_report",
                data=functools.partial(_session_report, list(st.session_state.messages), _active_model_label()),
                file_name=f"conductor_session_{datetime.now():%Y%m%d_%H%M}.html", mime="text/html",
                on_click="ignore", disabled=empty)
            st.divider()
            st.markdown("**Tailored by the model** — for readers who were not there")
            st.caption("A summary, the context, the findings by theme, the decisions and the open questions, each "
                       "citing its turn; the session's own charts; every figure checked against the results. "
                       "One model call.")
            if st.button("Write it", key="export_tailored", type="primary", width="stretch",
                         disabled=empty or _ui_busy()):
                with st.spinner("The model is writing the report…"):
                    st.session_state._tailored_report = _tailored_session_report()
            done = st.session_state.get("_tailored_report")
            if done and done.get("error"):
                st.caption(f"⚠️ {done['error']}")
            elif done:
                st.download_button("Download the tailored report", data=done["bytes"], icon=":material/download:",
                                   file_name=done["file_name"], mime="text/html", key="export_tailored_download",
                                   width="stretch", on_click="ignore")
                if done.get("unverified"):
                    st.caption("⚠️ Figures not found in the session's results (flagged in the report too): "
                               + ", ".join(done["unverified"]))


def _render_session_context_menu() -> None:
    """The sidebar entry: save this session; continue from an earlier one."""
    in_use = _context_in_use()
    with st.popover("Context" + (" · on" if in_use else ""), icon=":material/history_edu:",
                    width="stretch", help="Save or load session context"):
        with st.container(key="sb_pop_context"):
            st.markdown("**Save this session**")
            st.caption("A Markdown file of what this session asked, found and decided, kept for this network: "
                       "the next start asks whether to continue from it.")
            with_summary = st.toggle("Add a summary by the model (one model call)", value=True, key="ctx_summary",
                                     disabled=not st.session_state.messages)
            if st.button("Save", key="ctx_save", type="primary", width="stretch",
                         disabled=not st.session_state.messages or _ui_busy()):
                with st.spinner("Writing the session context…"):
                    st.session_state._context_saved = _build_session_context(with_summary)
            done = st.session_state.get("_context_saved")
            if done:
                st.download_button("Download the file", data=done["text"].encode("utf-8"), icon=":material/download:",
                                   file_name=done["file_name"], mime="text/markdown", key="ctx_download",
                                   width="stretch", on_click="ignore")
                st.caption(f"Saved for this network · {done['label']}.")
                if done.get("error"):
                    st.caption(f"⚠️ {done['error']} The file has the record without a summary.")
                if done.get("unverified"):
                    st.caption("⚠️ The summary has figures not found in this session's results: "
                               + ", ".join(done["unverified"]))
            st.divider()
            st.markdown("**Continue from an earlier session**")
            _render_context_choice("sidebar")
            if in_use is not None and st.button("Stop using it", key="ctx_drop", type="tertiary"):
                _use_context(None)
                st.rerun()


def _suggestion_context() -> dict:
    """Session facts the suggestion agent needs to write runnable prompts."""
    status = last_grid_constants_status()
    gc = dict(status.values) if status is not None else {}
    names = list(gc.get("substation_names") or [])
    view = st.session_state.get("op_view") or {}
    mode = view.get("mode", _tl.MEASURED)
    ctx = {
        "network": gc.get("name"),
        "simulation_clock": st.session_state.get("current_ts"),
        "data_source": {_tl.FORECAST: "forecasts",
                        _tl.COMPARE: "measurements and forecasts",
                        _tl.NOMINAL: "nominal (the network's own operating point, no time)",
                        }.get(mode, "measurements"),
        "viewing_timestamp": view.get("ts") if mode not in (_tl.MEASURED, _tl.NOMINAL) else None,
        "default_voltage_band_pu": [gc.get("vm_lower"), gc.get("vm_upper")],
        "max_loading_pct": gc.get("max_loading_pct"),
        "substations": names[:40] + ([f"… and {len(names) - 40} more"] if len(names) > 40 else []),
        # Network proposals that exist now — read fresh: the grid constants
        # were fetched before the turn that may have created one.
        "proposals": [{"id": p["id"], "edits": (p.get("summary") or {}).get("edits") or []}
                      for p in (_list_proposals() or [])] or None,
        # An earlier session the operator continues from: background, framed.
        "earlier_session": _earlier_context_block(),
    }
    return {k: v for k, v in ctx.items() if v not in (None, [], [None, None])}


def _shown_suggestions() -> list[dict]:
    """Every suggestion displayed in this conversation, so none is repeated."""
    out: list[dict] = []
    for m in st.session_state.messages:
        for rnd in m.get("suggestion_rounds") or []:
            out.extend(rnd.get("suggestions") or [])
    return out


def _run_ai_suggestion(idx: int, trigger: str) -> None:
    """Call the suggestion agent for message `idx`, store and log the round."""
    msg = st.session_state.messages[idx]
    rounds = msg.setdefault("suggestion_rounds", [])
    upto = st.session_state.messages[: idx + 1]
    visible = [{"role": m["role"], "text": m.get("text", "")} for m in upto]
    records = [m["record"] for m in upto if m.get("record")]

    started = time.perf_counter()
    with st.spinner("The advisor is considering how to continue…"):
        try:
            result = _recommender.suggest(
                visible, msg.get("record"), records, _suggestion_context(),
                shown=_shown_suggestions(),
            )
        except Exception as exc:  # noqa: BLE001
            # Provider failures are already returned as results; this catches
            # anything else, so a suggestion can never take the page down.
            logging.getLogger(__name__).warning("AI Agent Suggestion failed.", exc_info=True)
            result = _recommender.SuggestionResult((), error=str(exc))

    round_id = f"{st.session_state.ui_conversation_id}-{idx}-{len(rounds) + 1}"
    entry = {
        "id": round_id,
        "comment": result.comment,
        "comment_unverified": list(result.comment_unverified),
        "comment_layer": list(result.comment_layer),
        "suggestions": [s.as_record() for s in result.suggestions],
        "note": result.note,
        "error": result.error,
    }
    rounds.append(entry)

    try:
        provider_info = describe_provider(get_provider())
    except Exception:  # noqa: BLE001
        provider_info = {}
    _loop_module.log_event({
        "kind": "suggestion",
        "round_id": round_id,
        "conversation": st.session_state.ui_conversation_id,
        "after_turn_key": (msg.get("record") or {}).get("turn_key"),
        "trigger": trigger,
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "duration_s": round(time.perf_counter() - started, 3),
        **provider_info,
        "attention": msg.get("attention") or [],
        "comment": result.comment,
        "comment_unverified": entry["comment_unverified"],
        "comment_layer": entry["comment_layer"],
        "suggestions": entry["suggestions"],
        "note": result.note,
        "error": result.error,
        # Kept only when parsing failed, to diagnose what the model returned.
        "raw": result.raw if result.error else "",
    })


def _log_suggestion_outcome(sent: str) -> None:
    """Record what the operator did after suggestions were shown.

    `used` — sent a suggestion unchanged; `edited` — chose one and changed it
    (similarity kept, so the threshold is the analyst's choice, not ours);
    `ignored` — suggestions were on screen and the operator asked something
    else.
    """
    used = st.session_state.pop("_suggestion_used", None)
    last = st.session_state.messages[-1] if st.session_state.messages else {}
    rounds = last.get("suggestion_rounds") or []
    if used is None and not rounds:
        return
    record = {
        "kind": "suggestion_outcome",
        "conversation": st.session_state.ui_conversation_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "sent": sent,
    }
    if used is not None:
        similarity = difflib.SequenceMatcher(None, used["prompt"].strip(), sent.strip()).ratio()
        record.update({
            "outcome": "used" if sent.strip() == used["prompt"].strip() else "edited",
            "round_id": used["round_id"],
            "index": used["index"],
            "similarity": round(similarity, 3),
        })
    else:
        record.update({"outcome": "ignored", "round_id": rounds[-1]["id"]})
    _loop_module.log_event(record)


def _layer_notes(item: dict) -> None:
    """Under an advisor's text: what the CIM layer contradicts or does not support in it, and each group its
    request names by meaning with the elements the layer resolves it to (advisor_layer)."""
    for flag in item.get("layer") or []:
        st.caption(("⚠️ Against the CIM layer: " + flag).replace("$", "\\$"))
    from agent.advisor_layer import group_line
    for g in item.get("groups") or []:
        st.caption(("⚠️ " if g.get("error") else "📍 ") + group_line(g).replace("$", "\\$"))


def _ai_box(label: str, text: str, key: str) -> None:
    """The AI agent's prose in its purple box, rendered as Markdown (bold,
    lists, code). Drawn as a keyed container styled by CSS rather than an
    HTML block: Markdown inside raw HTML is not rendered, and escaping it
    showed the asterisks. Raw HTML from the model stays escaped."""
    with st.container(key=f"aibox_{key}"):
        st.markdown(f"<div class='conductor-ai-comment-label'>{html.escape(label)}</div>",
                    unsafe_allow_html=True)
        st.markdown((text or "").replace("$", "\\$"))


def _render_suggestion_round(rnd: dict, idx: int, r_i: int, expanded: bool = True,
                             framed: bool = True) -> None:
    # Collapsible, so suggestions the operator has read or does not want can
    # be folded away. Unframed inside "Earlier in this conversation", where an
    # expander of its own could not be nested.
    frame = (st.expander(":violet[**✨ Next steps**]", expanded=expanded) if framed
             else st.container())
    with frame:
        st.caption(_AI_SUGGESTION_CAPTION)
        if rnd.get("error"):
            st.caption("The advisor could not produce suggestions this time. "
                       "Try again in a moment.")
            return
        if rnd.get("comment"):
            # Its reading of what happened, above the ways to continue.
            _ai_box("Advisor · comment", rnd["comment"], key=f"c_{idx}_{r_i}")
            if rnd.get("comment_unverified"):
                st.caption("⚠️ Not found in this conversation's results: "
                           + ", ".join(rnd["comment_unverified"]))
            _layer_notes({"layer": rnd.get("comment_layer")})
        if not rnd.get("suggestions"):
            st.caption(rnd.get("note") or "The advisor had nothing new to suggest.")
            return
        for s_i, sug in enumerate(rnd["suggestions"]):
            with st.container(key=f"card_s_{idx}_{r_i}_{s_i}", gap="small"):
                _suggestion_card(rnd, sug, idx, r_i, s_i)


def _suggestion_card(rnd: dict, sug: dict, idx: int, r_i: int, s_i: int) -> None:
    def _use(prompt=sug["prompt"], index=s_i) -> None:
        # Same path as the example queries: into the box, not sent.
        st.session_state._box_pending = prompt
        st.session_state._suggestion_used = {
            "round_id": rnd["id"], "index": index, "prompt": prompt,
        }

    # Title row sized by its content, like a study card; why below it.
    with st.container(horizontal=True, vertical_alignment="center", gap="small",
                      key=f"row_s_{idx}_{r_i}_{s_i}"):
        label = _recommender.ANGLE_LABELS.get(sug["angle"], sug["angle"])
        st.markdown(
            f"<span class='conductor-ai-badge'>{html.escape(label)}</span>"
            f"<strong>{html.escape(sug['title'])}</strong>",
            unsafe_allow_html=True, width="stretch",
        )
        # The full request on hover: the row stays one line.
        st.button(_RUN_IN_CONDUCTOR, key=f"ais_use_{idx}_{r_i}_{s_i}", disabled=_ui_busy(),
                  help=_handoff_help(sug["prompt"]), on_click=_use, width="content")
    if sug.get("why"):
        # `$` would otherwise be read as LaTeX.
        st.caption(sug["why"].replace("$", "\\$"))
    if sug.get("unverified"):
        st.caption("⚠️ Not found in this conversation's results: " + ", ".join(sug["unverified"]))
    _layer_notes(sug)


# ---------------------------------------------------------------------------
# Discussion with the AI agent — a side thread under an answer
#
# The same AI agent as the suggestions, in its discussion mode: the operator
# thinks a result through with it. It runs nothing. Studies it proposes go
# to the chat box through "Use", exactly like suggestions, and the operator
# sends them; their answers then reach the thread as evidence. Closing the
# thread records a decision note in the session log.
# ---------------------------------------------------------------------------
_DISCUSS_CAPTION = (
    "Think a result through with the advisor — e.g. *is this result reliable?*, *what should I "
    "check before deciding?* Studies it proposes go to CONDUCTOR with Run in CONDUCTOR, and you "
    "decide whether to send them."
)
# Open questions, not fixed ones: the box takes anything, and its placeholder
# shows the kind of thing worth asking when the discussion is empty.
_DISCUSS_PLACEHOLDER = ("Ask anything about this result — e.g. why might it be wrong, what to "
                        "check before deciding, what the concerns mean…")
# Before the first question there is no result yet: the discussion helps plan.
_PLAN_CAPTION = (
    "Talk a question through before asking CONDUCTOR — what to study, at which moment, against "
    "which limits. Studies the advisor proposes go to CONDUCTOR with Run in CONDUCTOR."
)
_PLAN_PLACEHOLDER = ("e.g. we are asked to connect a 30 MW data centre — how should we assess "
                     "it?")


def _discussions() -> list[dict]:
    """This conversation's discussions with the AI agent, oldest first:
    `{"thread", "note", "started_at", "closed_at"}` (message indices)."""
    return st.session_state.setdefault("discussions", [])


def _active_discussion() -> dict | None:
    """The open discussion. There is at most one, and it follows the
    conversation: it is drawn under the latest answer, so a study sent from
    it is answered just above where the discussion continues."""
    found = _discussions()
    return found[-1] if found and found[-1].get("note") is None else None


def _answered_turn(prompt: str, after: int) -> int | None:
    """The turn (1-based, counting questions) that answered a study sent from
    a discussion — the first question after `after` that matches it."""
    turn = 0
    for i, m in enumerate(st.session_state.messages):
        if m.get("role") != "user":
            continue
        turn += 1
        if i > after and difflib.SequenceMatcher(
                None, (m.get("text") or "").strip(), prompt.strip()).ratio() > 0.9:
            answered = i + 1 < len(st.session_state.messages) and \
                st.session_state.messages[i + 1].get("role") == "assistant"
            return turn if answered else None
    return None


_RUN_IN_CONDUCTOR = "Run in CONDUCTOR →"


def _handoff_help(prompt: str, why: str | None = None) -> str:
    """The hand-off's tooltip: why (for a study), the exact request, and what
    the click does."""
    parts = [f"**Why:** {why}"] if why else []
    parts += [f"**Request:** {prompt}", "Puts it in CONDUCTOR's chat box — you send it with **Run**."]
    return "\n\n".join(parts).replace("$", "\\$")


def _render_study_card(study: dict, key: str, disc: dict | None) -> None:
    """A study the advisor proposed; "Run in CONDUCTOR" only while its
    discussion is open — only CONDUCTOR runs studies."""
    with st.container(key=f"card_{key}", gap="small"):
        _study_card_body(study, key, disc)


def _study_card_body(study: dict, key: str, disc: dict | None) -> None:
    # One row sized by its content: the title takes what is left (and wraps),
    # the ⓘ and the hand-off only their own width.
    with st.container(horizontal=True, vertical_alignment="center", gap="small", key=f"row_{key}"):
        st.markdown("<span class='conductor-ai-badge'>Study</span>"
                    f"<span class='conductor-study-title'>{html.escape(study['title'])}</span>",
                    unsafe_allow_html=True, width="stretch")
        if disc is None:
            # A closed discussion: the request stays readable, nothing to send.
            with st.popover("", icon=":material/info:", type="tertiary", help="Why, and the full request"):
                if study.get("why"):
                    st.markdown(f"**Why:** {study['why']}".replace("$", "\\$"))
                st.caption(study["prompt"].replace("$", "\\$"))
        else:
            def _use() -> None:
                # A callback: it runs before the redraw, so the "sent" line
                # shows at once (set while drawing, it appeared a click later).
                st.session_state._box_pending = study["prompt"]
                disc["thread"].append({"role": "sent", "text": study["title"], "prompt": study["prompt"]})
                _loop_module.log_event({
                    "kind": "advisor_study_sent",
                    "conversation": st.session_state.ui_conversation_id,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    "study": study,
                })

            # Why it is proposed and the exact request on hover: the row stays one line.
            st.button(_RUN_IN_CONDUCTOR, key=key, disabled=_ui_busy(),
                      help=_handoff_help(study["prompt"], study.get("why")), on_click=_use,
                      width="content")
    if study.get("unverified"):
        st.caption("⚠️ Not found in this conversation's results: " + ", ".join(study["unverified"]))
    _layer_notes(study)


def _option_line(o: dict) -> str:
    """One corrective option in a line, its figures as the solver gave them."""
    def num(key, fmt, unit=""):
        v = o.get(key)
        return f"{v:{fmt}}{unit}" if isinstance(v, (int, float)) and not isinstance(v, bool) else "—"
    held = o.get("held_units") or {}
    parts = [f"{o.get('ref')} — {o.get('label')}",
             f"{len(o.get('units_changing_p') or [])} unit(s) moving MW ({', '.join(o.get('units_changing_p') or []) or 'none'})",
             f"{num('moved_mw', '.2f', ' MW')} moved", f"import {num('import_mw', '.1f', ' MW')}",
             f"{num('cost_eur_per_h', '.2f', ' €/h')} ({num('above_cheapest_eur_per_h', '+.2f', ' €/h')} above the cheapest)",
             f"lowest V {num('min_vm_pu', '.3f', ' p.u.')}", f"highest loading {num('max_loading_pct', '.1f', ' %')}"]
    if held:
        parts.append("held at schedule: " + ", ".join(held))
    n1 = o.get("n1") or {}
    screen = n1.get("screen") or {}
    if screen:
        parts.append(f"N-1: {screen.get('outages_with_violations')} of {screen.get('outages_tested')} outages with "
                     "violations" + (" before its action" if n1.get("screen_is") else "")
                     + (f", {n1['secured']} studied outage(s) secured" if "secured" in n1 else ""))
    check = o.get("power_flow_check") or {}
    if check:
        parts.append("confirmed by a power flow" if check.get("confirmed") else
                     "NOT confirmed by a power flow: " + "; ".join(check.get("violations") or []))
    return " · ".join(parts)


def _render_decision_note(note: dict) -> None:
    with st.container(border=True):
        st.markdown(":violet[**📝 Decision note**]")
        st.markdown(f"**Decision:** {note['decision']}".replace("$", "\\$"))
        chosen = note.get("chosen_option")
        if chosen:
            st.markdown(f"**Option chosen:** {_option_line(chosen)}".replace("$", "\\$"))
            st.caption(f"Figures copied from the solver result of turn {chosen.get('turn')}, not written by the "
                       "advisor.")
        elif note.get("chosen_unresolved"):
            st.caption(f"⚠️ The advisor named an option this conversation does not have: "
                       f"{note['chosen_unresolved']}.")
        if note.get("criteria"):
            st.markdown("**What mattered:** " + " · ".join(note["criteria"]).replace("$", "\\$"))
        for label, key in (("Evidence", "evidence"), ("Open risks", "open_risks"),
                           ("Studies run", "studies_run")):
            if note.get(key):
                st.markdown(f"**{label}:**\n" + "\n".join(f"- {x}" for x in note[key]).replace("$", "\\$"))
        if note.get("unverified"):
            st.caption("⚠️ Not found in this conversation's results: " + ", ".join(note["unverified"]))
        _layer_notes({"layer": note.get("layer")})
        st.caption("Written by the advisor from the discussion; recorded in the session log.")


def _render_operator_bubble(text: str, key: str) -> None:
    """The operator's message: a small right-aligned bubble — one element, so
    Streamlit's spacing between elements cannot push the text out of it."""
    body = html.escape(text).replace("\n", "<br>")
    st.markdown(f"<div class='conductor-you-row'><div class='conductor-you'>{body}</div></div>",
                unsafe_allow_html=True)


def _render_thread_item(disc: dict, k: int, t_i: int, item: dict, interactive: bool) -> None:
    role = item.get("role")
    if role == "operator":
        _render_operator_bubble(item["text"], key=f"{k}_{t_i}")
    elif role == "advisor":
        if item.get("error"):
            st.caption(f"The advisor could not reply: {item['error']}")
            return
        _ai_box("Advisor", item.get("text") or "", key=f"t_{k}_{t_i}")
        if item.get("unverified"):
            st.caption("⚠️ Not found in this conversation's results: " + ", ".join(item["unverified"]))
        _layer_notes({"layer": item.get("layer")})
        if item.get("criteria"):
            st.markdown("<div class='conductor-criteria'>Noted as what matters to you: "
                        + " · ".join(html.escape(c) for c in item["criteria"]) + "</div>",
                        unsafe_allow_html=True)
        for s_i, study in enumerate(item.get("studies") or []):
            _render_study_card(study, key=f"adv_use_{k}_{t_i}_{s_i}", disc=disc if interactive else None)
    elif role == "sent":
        turn = _answered_turn(item.get("prompt", ""), disc.get("started_at", -1))
        state = f"answered in turn {turn}" if turn else "not sent yet"
        st.markdown(f"<div class='conductor-sent'>↪ Sent: {html.escape(item['text'])} · {state}</div>",
                    unsafe_allow_html=True)


def _render_thread(disc: dict, k: int, interactive: bool) -> None:
    """The discussion as a chat. In the open discussion only the latest
    exchange — the operator's last message and what followed — is shown in
    full; earlier ones fold away, so a long discussion stays readable."""
    thread = disc.get("thread") or []
    last_ask = max((i for i, it in enumerate(thread) if it.get("role") == "operator"), default=0)
    if interactive and last_ask > 0:
        n_q = sum(1 for it in thread[:last_ask] if it.get("role") == "operator")
        with st.expander(f"{n_q} earlier question{'s' if n_q != 1 else ''} and the replies", expanded=False):
            for t_i in range(last_ask):
                _render_thread_item(disc, k, t_i, thread[t_i], interactive)
        start = last_ask
    else:
        start = 0
    for t_i in range(start, len(thread)):
        _render_thread_item(disc, k, t_i, thread[t_i], interactive)


def _render_discussion_input(disc: dict | None, k: int, idx: int) -> None:
    """The question box and the close button — or, while the AI agent is
    answering, the operator's message and the thinking indicator in their place."""
    thread = (disc or {}).get("thread") or []
    pending = st.session_state.get("_advisor_request")
    if pending:
        kind, text, _ = pending
        if kind == "ask":
            _render_operator_bubble(text, key=f"{k}_pending")
        _AGENT_SLOT["slot"] = st.empty()      # the reply's place, while it is written
        return
    if _agent_busy():
        return

    def _ask() -> None:
        question = (st.session_state.get(f"adv_q_{k}") or "").strip()
        if question:
            st.session_state._advisor_request = ("ask", question, idx)

    with st.container(key="adv_input"):
        with st.form(key=f"adv_form_{k}", clear_on_submit=True, border=False):
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.text_input("Discuss with the advisor", key=f"adv_q_{k}",
                              placeholder=(_PLAN_PLACEHOLDER if idx < 0 else _DISCUSS_PLACEHOLDER)
                              if not thread else "Ask a follow-up…", label_visibility="collapsed",
                              width="stretch")
                st.form_submit_button("Discuss", width="content", on_click=_ask)
        # A decision needs evidence: not before the first answer.
        if idx >= 0 and any(i.get("role") == "advisor" and not i.get("error") for i in thread):
            st.button("📝 Close and record a decision", key=f"adv_close_{k}", type="tertiary",
                      on_click=lambda: st.session_state.update(_advisor_request=("note", "", idx)))


def _run_advisor(kind: str, text: str, idx: int) -> None:
    """One call of the AI agent's discussion mode, on the open discussion
    (started here when there is none)."""
    disc = _active_discussion()
    if disc is None:
        disc = {"thread": [], "note": None, "started_at": idx, "closed_at": None}
        _discussions().append(disc)
    thread = disc["thread"]
    for item in thread:
        if item.get("role") == "sent":
            item["answered_turn"] = _answered_turn(item.get("prompt", ""), disc["started_at"])
    visible = [{"role": m["role"], "text": m.get("text", "")} for m in st.session_state.messages]
    records = [m["record"] for m in st.session_state.messages if m.get("record")]
    # The newest results are what the discussion is about now — including the
    # answers to studies sent from the thread.
    latest = records[-1] if records else None
    started = time.perf_counter()
    with st.spinner("The advisor is thinking…"):
        try:
            if kind == "note":
                result = _recommender.decision_note(thread, visible, latest, records, _suggestion_context())
            else:
                result = _recommender.discuss(text, thread, visible, latest, records, _suggestion_context())
        except Exception as exc:  # noqa: BLE001 — never takes the page down
            logging.getLogger(__name__).warning("AI agent discussion failed.", exc_info=True)
            result = (_recommender.DecisionNote("", error=str(exc)) if kind == "note"
                      else _recommender.AdvisorReply("", error=str(exc)))
    try:
        provider_info = describe_provider(get_provider())
    except Exception:  # noqa: BLE001
        provider_info = {}
    anchor = (st.session_state.messages[idx].get("record") or {}) if idx >= 0 else {}
    base = {"conversation": st.session_state.ui_conversation_id,
            "after_turn_key": anchor.get("turn_key"),
            "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "duration_s": round(time.perf_counter() - started, 3), **provider_info}
    if kind == "note":
        if result.ok:
            disc["note"] = result.as_record()
            disc["closed_at"] = idx
        else:
            thread.append({"role": "advisor", "text": "", "error": result.error})
        _loop_module.log_event({"kind": "decision_note", **base,
                                **(result.as_record() if result.ok else {"error": result.error})})
        return
    thread.append({"role": "operator", "text": text})
    thread.append({"role": "advisor", "text": result.text, "error": result.error,
                   "studies": [s.as_record() for s in result.studies],
                   "unverified": list(result.unverified), "criteria": list(result.criteria),
                   "layer": list(result.layer)})
    _loop_module.log_event({"kind": "advisor_message", **base, "question": text,
                            "reply": result.text, "studies": [s.as_record() for s in result.studies],
                            "unverified": list(result.unverified), "criteria": list(result.criteria),
                            "layer": list(result.layer), "error": result.error})


# The opening request "Discuss these options" sends; the advisor's rules for
# options say what it answers (recommender._OPTIONS_TASK).
_OPTIONS_OPENING = "Discuss these options with me (T{turn})."


def _options_turn(msg: dict, idx: int) -> int | None:
    """The turn number (as the advisor names options, "T3·cheapest") of an
    answer that offers two or more corrective options; None otherwise."""
    record = msg.get("record") or {}
    if not any(e.get("name") == "optimize_flexibility" and isinstance(e.get("result"), dict)
               and e["result"].get("mode") == "options" and len(e["result"].get("options") or []) >= 2
               for e in record.get("tool_results") or []):
        return None
    return sum(1 for m in st.session_state.messages[: idx + 1] if m.get("record"))


def _screenable_options(msg: dict) -> list[dict]:
    """The corrective options an answer offers, newest set last, each with its
    reference — what the N-1 screen can apply."""
    out = []
    for entry in (msg.get("record") or {}).get("tool_results") or []:
        result = entry.get("result") if isinstance(entry, dict) else None
        if isinstance(result, dict) and result.get("mode") == "options":
            # An N-1 set was screened at its post-outage limit: the same screen again.
            limit = (result.get("n1_study") or {}).get("emergency_loading_pct")
            out = [{**o, **({"screen_limit_pct": limit} if limit else {}), "set_timestamp": result.get("timestamp"),
                    "after_outage": bool(result.get("outage"))}
                   for o in result.get("options") or [] if isinstance(o, dict) and o.get("ref")]
    return out


# What an operator may do with a chosen option next — each a request for CONDUCTOR's box.
_OPTION_NEXT = {
    "n1": "N-1 screen with it applied",
    "assess": "Security assessment with it applied",
    "hold": "Hold it for the next hours",
    "kpis": "KPIs before and after it",
    "next": "Next corrective action, an hour later",
}


def _option_request(action: str, ref: str, label: str, option: dict) -> str:
    """The request for CONDUCTOR's box: what to do with option `ref`."""
    if action == "assess":
        return f"Run the security assessment with option {ref} ({label}) applied."
    if action == "hold":
        return f"Hold option {ref} ({label}) for the next 4 hours: until when does it keep every limit?"
    if action == "kpis":
        return (f"Evaluate the KPIs with option {ref} ({label}) against the schedule: what it needs, "
                "uses and leaves.")
    if action == "next":
        later = ""
        try:
            later = (pd.Timestamp(option.get("set_timestamp")) + pd.Timedelta(hours=1)).strftime("%Y-%m-%d %H:%M")
        except (ValueError, TypeError):
            pass
        return (f"Starting from option {ref} ({label}), give me the corrective options"
                + (f" at {later}." if later else " an hour later."))
    limit = option.get("screen_limit_pct")
    at = f", with lines and transformers allowed up to {limit:g} % of their rating" if limit else ""
    return f"Run the N-1 screen with option {ref} ({label}) applied{at}."


def _render_screen_an_option(options: list[dict], idx: int) -> None:
    """Carry a chosen option forward — its N-1 screen, the assessment with it,
    holding it over the next hours, the next corrective action from it: the
    request goes to CONDUCTOR's box, for the operator to send."""
    with st.popover("Use an option", icon=":material/east:", type="tertiary", disabled=_ui_busy(),
                    help="Study what follows from one option: its N-1 screen (a plain one screens the schedule), "
                         "the assessment with it applied, how long it holds, or the next action starting from it."):
        st.markdown("<span class='gen-head'>Option</span>", unsafe_allow_html=True)
        chosen = st.radio("Option", [o["ref"] for o in options], key=f"n1_pick_{idx}", label_visibility="collapsed",
                          format_func=lambda ref: next(f"{o['label']} · {ref}" for o in options if o["ref"] == ref))
        option = next(o for o in options if o["ref"] == chosen)
        # After an outage the OPF from it is the post-outage one: no "next action" here.
        actions = [a for a in _OPTION_NEXT if not (a in ("next", "kpis") and option.get("after_outage"))]
        st.markdown("<span class='gen-head'>Then</span>", unsafe_allow_html=True)
        action = st.radio("Then", actions, key=f"use_what_{idx}", label_visibility="collapsed",
                          format_func=_OPTION_NEXT.get)
        request = _option_request(action, chosen, option["label"], option)
        st.button(_RUN_IN_CONDUCTOR, key=f"n1_send_{idx}", type="primary", width="stretch",
                  on_click=lambda: st.session_state.update(_box_pending=request),
                  help="Puts the request in CONDUCTOR's box — you send it with **Run**.")


# A verdict field the engines state, as the operator says it ("system_secure is false" is the engine's).
_FALSE_IN_WORDS = {"secure": "the grid is not secure", "system_secure": "the grid is not secure",
                   "system_n1_secure": "the grid is not N-1 secure", "feasible": "no feasible solution was found",
                   "converged": "the power flow did not converge", "usable": "the result is not usable"}


def _attention_hint(attention: list[str]) -> str:
    # A proposal's gap and an answer check keep their subject; other reasons
    # drop the tool prefix.
    first = attention[0]
    if first.startswith(("proposal ", "answer check:")):
        return first
    hint = first.split(": ", 1)[-1]
    field = hint[:-len(" is false")] if hint.endswith(" is false") else None
    hint = _FALSE_IN_WORDS.get(field, hint)
    return hint[:1].upper() + hint[1:]


def _turn_of(idx: int) -> int:
    """The turn number (questions asked) a message index belongs to."""
    return sum(1 for m in st.session_state.messages[: idx + 1] if m.get("role") == "user")


def _turn_label(idx: int, width: int = 70) -> str:
    """'turn 2: "What if we connect a 45 MW data centre…"' — the number alone
    did not say which answer was meant."""
    question = next((m.get("text") or "" for m in reversed(st.session_state.messages[: idx + 1])
                     if m.get("role") == "user"), "")
    question = " ".join(question.split())
    if len(question) > width:
        question = question[: width - 1].rstrip() + "…"
    return f"turn {_turn_of(idx)}" + (f": “{question}”" if question else "")


def _render_answer_footer(msg: dict, idx: int) -> None:
    """Under an answer in the conversation: one line when the AI agent has
    something to flag about the latest answer, and the decision notes
    recorded here. Everything else of the AI agent lives in its panel."""
    is_last = idx == len(st.session_state.messages) - 1
    panel_open = st.session_state.get("agent_panel_open")
    _render_settings_change(msg, idx)
    _render_staleness(msg, idx)
    if is_last and msg.get("attention"):
        where = "the advisor (right) can help" if panel_open else "open the advisor (✨ on the right) to"
        st.caption(f"⚠️ {_attention_hint(msg['attention'])} — {where} decide what to check next.")
    options_turn = _options_turn(msg, idx)
    opening = _OPTIONS_OPENING.format(turn=options_turn) if options_turn else None
    if opening and any(item.get("role") == "operator" and item.get("text") == opening
                       for d in _discussions() for item in d.get("thread") or []):
        opening = None                       # already opened: the discussion carries on
    screenable = _screenable_options(msg) if is_last else []
    if is_last and (opening or screenable):
        with st.container(horizontal=True, vertical_alignment="center", gap="small", key=f"opt_actions_{idx}"):
            if opening:
                # Corrective options: one way in — the advisor opens on them, with a
                # reading of the trade-offs and questions about what the solver cannot see.
                st.button("💬 Discuss these options", key=f"discuss_options_{idx}", type="tertiary",
                          disabled=_ui_busy(),
                          help="Open the advisor on these options: it reads the trade-offs and asks what matters "
                               "to you before comparing them. It runs no studies and picks no option for you.",
                          on_click=lambda: st.session_state.update(
                              agent_panel_open=True, agent_mode="discuss",
                              _advisor_request=("ask", opening, idx)))
            if screenable:
                _render_screen_an_option(screenable, idx)
    if is_last and not opening and not (panel_open and st.session_state.get("agent_mode") == "discuss"):
        # The way from an answer to the advisor, about that answer.
        st.button("💬 Discuss with the advisor", key=f"discuss_{idx}", type="tertiary",
                  disabled=_ui_busy(),
                  help="Open the advisor to think this answer through. It runs no studies.",
                  on_click=lambda: st.session_state.update(agent_panel_open=True, agent_mode="discuss"))
    for disc in _discussions():
        if disc.get("note") is not None and disc.get("closed_at") == idx:
            _render_decision_note(disc["note"])


# Where a pending AI agent call draws its "thinking" indicator: a slot in the
# panel, exactly where its result will appear. The call itself runs at the end
# of the script, after the whole page — the chat box included — has been drawn
# in its waiting state; a request is set by a button's callback, so the run
# that handles it knows from the start that it is busy.
# `_AGENT_SLOT` is shared via `ui.state`.

def _panel_suggestions(msg: dict, idx: int) -> None:
    rounds = msg.get("suggestion_rounds") or []
    attention = msg.get("attention") or []
    if st.session_state.get("auto_suggest") and not rounds and not msg.get("auto_suggested"):
        msg["auto_suggested"] = True
        st.session_state._suggestion_request = (idx, "auto")
    pending = st.session_state.get("_suggestion_request")
    if attention and not rounds:
        st.caption(f"⚠️ {_attention_hint(attention)}")
    label = "✨ More ideas" if rounds else "✨ Suggest next steps"
    st.button(label, key=f"ais_{idx}_{len(rounds)}", width="stretch",
              type="primary" if attention and not rounds else "secondary",
              disabled=_ui_busy(),
              help="Ask the advisor how to continue from here. It reasons over the "
                   "conversation; it runs no analysis.",
              on_click=lambda: st.session_state.update(
                  _suggestion_request=(idx, "more" if rounds else "button")))
    if pending:
        _AGENT_SLOT["slot"] = st.empty()      # the new round's place, while it is written
    for r_i, rnd in enumerate(rounds):
        _render_suggestion_round(rnd, idx, r_i, expanded=r_i == len(rounds) - 1)


def _panel_discussion(idx: int) -> None:
    active = _active_discussion()
    k = len(_discussions()) - 1 if active is not None else len(_discussions())
    if active is None or not active.get("thread"):
        st.caption(_PLAN_CAPTION if idx < 0 else _DISCUSS_CAPTION)
    if active is not None:
        _render_thread(active, k, interactive=True)
    _render_discussion_input(active, k, idx)


def _panel_history(last_idx: int) -> None:
    """Suggestions under earlier answers and closed discussions, folded."""
    messages = st.session_state.messages
    earlier = [(i, m) for i, m in enumerate(messages) if i != last_idx and m.get("suggestion_rounds")]
    closed = [(k, d) for k, d in enumerate(_discussions()) if d.get("note") is not None]
    if not (earlier or closed):
        return
    with st.expander("Earlier in this conversation", expanded=False):
        for i, m in earlier:
            st.markdown(f"**Next steps after {_turn_label(i, 50)}**".replace("$", "\\$"))
            for r_i, rnd in enumerate(m["suggestion_rounds"]):
                _render_suggestion_round(rnd, i, r_i, framed=False)
        for k, d in closed:
            st.markdown(f"**Discussion · decision recorded at {_turn_label(d['closed_at'], 50)}**"
                        .replace("$", "\\$"))
            _render_thread(d, k, interactive=False)
            _render_decision_note(d["note"])


def _render_agent_panel() -> None:
    """The AI agent, beside the conversation: suggestions and discussion about
    the latest answer, with earlier ones folded below. The conversation on the
    left stays the record of questions, studies and answers."""
    messages = st.session_state.messages
    answers = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    c_title, c_hide = st.columns([6, 1], vertical_alignment="center")
    c_title.markdown(":violet[**✨ Advisor**]")
    with c_hide, st.container(horizontal=True, horizontal_alignment="right"):
        st.button("", key="agent_hide", icon=":material/keyboard_double_arrow_right:",
                  disabled=_ui_busy(),
                  help="Hide the advisor — reopen it with ✨ in the same place.",
                  on_click=lambda: st.session_state.update(agent_panel_open=False))
    st.caption("Thinks results through with you and suggests what to run next. Reasoning by an "
               "AI model, not a solver result — it runs no studies; CONDUCTOR does.")
    if not answers:
        # Before the first answer: a discussion only — there is no result to
        # suggest next steps from. The same discussion carries on afterwards.
        st.markdown("**Before you ask** — plan what to study")
        _panel_discussion(-1)
        return
    idx = answers[-1]
    st.markdown(f"**About the latest answer** — {_turn_label(idx)}".replace("$", "\\$"))
    st.session_state.setdefault("agent_mode", "discuss")
    mode = st.segmented_control(
        "Advisor", ["discuss", "suggest"], key="agent_mode", label_visibility="collapsed",
        format_func={"discuss": "💬 Discuss", "suggest": "✨ Next steps"}.get,
        selection_mode="single", disabled=_ui_busy()) or "discuss"
    if mode == "discuss":
        _panel_discussion(idx)
    else:
        _panel_suggestions(messages[idx], idx)
    _panel_history(idx)



def run_pending_advisor() -> None:
    """Execute any queued AI suggestion or advisor discussion call after the page renders."""
    _pending_suggestion = st.session_state.get("_suggestion_request")
    _pending_advice = st.session_state.get("_advisor_request")
    if _pending_suggestion is not None or _pending_advice is not None:
        if _attempt("_agent"):
            with _AGENT_SLOT.get("slot") or st.container():
                if _pending_suggestion is not None:
                    _run_ai_suggestion(*_pending_suggestion)
                else:
                    _run_advisor(*_pending_advice)
            _persist_current_conversation()
        st.session_state.pop("_suggestion_request", None)
        st.session_state.pop("_advisor_request", None)
        st.session_state.pop("_attempts_agent", None)
        _AGENT_SLOT.clear()
        st.rerun()
