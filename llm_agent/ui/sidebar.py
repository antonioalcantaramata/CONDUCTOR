"""ui/sidebar.py — Operating point controls, proposals, settings, uploads cleanup, and prompt starters."""

from __future__ import annotations

import html
import pathlib
import re

import streamlit as st

import launch_ui as _lui
from agent import conversations as _conversations
from agent import investigation_record as _investigation_record
from agent import timeline as _tl
from agent import update_check as _update_check
from agent.config import READING_CHECK
from agent.providers import active_provider_name, available_providers
from .onboarding import (
    _SETTINGS_RENDERERS,
    _render_ollama_settings,
    _render_scenario_picker,
)
from .state import (
    _collect_uploaded_cleanup_groups,
    _current_fingerprint,
    _delete_conversation,
    _delete_uploaded_artifacts,
    _env_reflection,
    _fetch_scenarios,
    _fetch_timeline,
    _jump_to_timestamp,
    _list_proposals,
    _path_within,
    _proposal_action,
    _rename_conversation,
    _reset_active_backend_profile,
    _reset_conversation_state,
    _set_load_pf,
    _switch_conversation,
    _sync_conversation_title,
    _ui_busy,
    _update_status,
)
from .theme import _PROVIDER_LABELS, _REPO_ROOT, _active_model_label

EXAMPLE_QUERIES: list[tuple[str, str]] = [
    ("Is the grid secure at the current timestamp?", ":material/verified_user:"),
    ("Find the worst-case timestamp in this week's measurements.", ":material/trending_down:"),
    ("Will the grid stay secure across the forecast horizon?", ":material/schedule:"),
    ("Which single N-1 outage is the most critical right now?", ":material/account_tree:"),
    ("Run a probabilistic risk assessment under load and generation uncertainty.",
     ":material/casino:"),
    ("Find a robust corrective dispatch to clear any violations.", ":material/tune:"),
    ("What is the hosting capacity at the most heavily loaded bus?", ":material/solar_power:"),
    ("Evaluate the KPIs now: what does the corrective action need, use and leave?", ":material/speed:"),
    ("Is the network secure at its nominal operating point, and how do the synthetic data "
     "compare with it?", ":material/push_pin:"),
]

# Questions that fit what is loaded, listed first under "For this scenario".
SCENARIO_QUERIES: dict[str, list[tuple[str, str]]] = {
    "resume": [
        ("Summarise the loaded network and data: what is there, and is anything missing or suspicious?",
         ":material/summarize:"),
        ("What does the data-quality report say about the uploaded data, and does any of it affect the "
         "studies?", ":material/fact_check:"),
    ],
    "ieee30": [
        ("When is the line from the external grid most loaded this week, and what are the options to "
         "relieve it then?", ":material/alt_route:"),
        ("Give me options to clear the violations at the worst hour of the week, and compare their cost.",
         ":material/balance:"),
        ("Is the network secure at its nominal operating point, and how do the synthetic data compare "
         "with it?", ":material/push_pin:"),
    ],
    "cigre_mv": [
        ("Where do the voltages sag at the evening peak, and which feeder is it?", ":material/trending_down:"),
        ("If Line 2-3 were out, which loads and units would lose supply, and which tie could restore them?",
         ":material/account_tree:"),
        ("Which units are solar, and how much of the evening peak can they cover?", ":material/solar_power:"),
    ],
    "smallgrid": [
        ("What does this CIM model hold that the studies do not use, and does its own solution match "
         "CONDUCTOR's power flow?", ":material/schema:"),
        ("When does the 220 kV corridor to Breed congest this week, and which units could relieve it?",
         ":material/trending_up:"),
        ("What does the data-quality report say about the reactive measurements, and how are the gaps "
         "filled?", ":material/fact_check:"),
    ],
}


_DATASET_COLOURS = {_tl.MEASURED: "#1D6FE8", _tl.FORECAST: "#8E5CD9"}
_OP_CAPTIONS = {
    _tl.MEASURED: "Moves the simulation clock.",
    _tl.FORECAST: "Query-only — the simulation clock does not move.",
    _tl.COMPARE: "Forecast against measured — moves the simulation clock.",
}


def _op_step(key: str, ticks: tuple, n: int) -> None:
    st.session_state[key] = _tl.step(ticks, st.session_state.get(key), n)


def _coverage_strip(timeline: _tl.Timeline, cursor: str | None, mode: str) -> str:
    """Bars for where each dataset has data, the cursor across them, a legend."""
    cov = _tl.coverage(timeline, cursor)
    bars, legend = [], []
    for row in cov["rows"]:
        colour = _DATASET_COLOURS[row["mode"]]
        active = mode in (row["mode"], _tl.COMPARE)
        width = max(row["end"] - row["start"], 0.008) * 100
        span = f"{_tl.LABELS[row['mode']]}: {row['first'][:16]} → {row['last'][:16]}"
        bars.append(
            f"<div class='op-track' title='{html.escape(span)}'><div class='op-fill' "
            f"style='left:{row['start'] * 100:.2f}%;width:{width:.2f}%;background:{colour};"
            f"opacity:{1 if active else 0.35}'></div></div>"
        )
        meta = " · ".join(x for x in (row["resolution"], row["source"]) if x)
        legend.append(
            f"<div class='op-legend{'' if active else ' op-dim'}'>"
            f"<span><span style='color:{colour}'>●</span> <b>{_tl.LABELS[row['mode']]}</b></span>"
            f"<span>{html.escape(meta)}</span></div>"
        )
    if not timeline.forecast:
        legend.append("<div class='op-legend op-dim'><span><span style='color:#8E5CD9'>●</span> "
                      "<b>Forecast</b></span><span>none loaded</span></div>")
    cursor_html = ("" if cov["cursor"] is None else
                   f"<div class='op-cursor' style='left:{cov['cursor'] * 100:.2f}%'></div>")
    ends = [r["first"] for r in cov["rows"]] + [r["last"] for r in cov["rows"]]
    scale = (f"<div class='op-scale'><span>{min(ends)[5:10]}</span><span>{max(ends)[5:10]}</span></div>"
             if ends else "")
    return f"<div class='op-strip'>{''.join(bars)}{cursor_html}</div>{scale}{''.join(legend)}"


def _nominal_switch(timeline: _tl.Timeline) -> bool:
    """The nominal point: beside the datasets, not on the timeline (it has no
    time). Off by itself when the loaded network has no usable one."""
    ss = st.session_state
    if not timeline.nominal_available:
        ss.op_nominal = False
    return st.toggle(
        "Nominal point", key="op_nominal", disabled=not timeline.nominal_available,
        help=("The network's own operating point as loaded — the case file's loads and generator "
              "set-points, which the synthetic data are built from. No time: studies run on those "
              "values, and the simulation clock stays where it is."
              if timeline.nominal_available else
              f"Not available for this network. {timeline.nominal_reason}"))


def _render_operating_point() -> None:
    ss = st.session_state
    timeline = _tl.Timeline.from_payload(_fetch_timeline())
    modes = timeline.modes()
    if not modes:
        st.warning("Timeline unavailable — the backend is not responding.")
        return

    if ss.get("op_nominal") and timeline.nominal_available:
        st.markdown("<div class='op-when'><span class='op-time'>Nominal</span></div>",
                    unsafe_allow_html=True)
        st.caption("The network's own values as loaded — no time. Studies use the case's own "
                   "operating point"
                   + (f"; the simulation clock stays at {timeline.clock[5:16]}." if timeline.clock else "."))
        _nominal_switch(timeline)
        ss.op_view = {"mode": _tl.NOMINAL, "ts": None}
        return

    # Which data.
    if ss.get("op_mode") not in modes:
        ss.op_mode = modes[0]
    if len(modes) > 1:
        st.segmented_control("Dataset", modes, format_func=_tl.LABELS.get, key="op_mode",
                             required=True, label_visibility="collapsed", width="stretch")
    mode = ss.op_mode
    ticks = timeline.ticks(mode)
    follows_clock = mode in (_tl.MEASURED, _tl.COMPARE) and bool(timeline.measured)

    # At what time: keep the moment across a dataset switch (nearest tick), and
    # follow the clock when a tool moved it while the view is on measured data.
    key = f"op_time_{mode}"
    target = ss.get(key)
    if ss.get("_op_mode_last") != mode or target not in ticks:
        target = _tl.nearest(ticks, ss.get("op_time") or timeline.clock)
    if (follows_clock and timeline.clock != ss.get("_op_clock_last")
            and timeline.clock in ticks):
        target = timeline.clock
    ss[key] = target

    when = _tl._parse(target)
    st.markdown(
        f"<div class='op-when'><span class='op-date'>{when:%a} {when.day} {when:%b %Y}</span>"
        f"<span class='op-time'>{when:%H:%M}</span></div>",
        unsafe_allow_html=True,
    )
    res = _tl.resolution(ticks) or "tick"
    c_prev, c_slide, c_next = st.columns([1, 5, 1], vertical_alignment="center", gap="xsmall")
    c_prev.button("", icon=":material/chevron_left:", type="tertiary", key="op_prev",
                  help=f"Back {res}", on_click=_op_step, args=(key, ticks, -1))
    value = c_slide.select_slider("Time", options=ticks, key=key,
                                  format_func=lambda t: t[5:16], label_visibility="collapsed")
    c_next.button("", icon=":material/chevron_right:", type="tertiary", key="op_next",
                  help=f"Forward {res}", on_click=_op_step, args=(key, ticks, 1))

    st.markdown(_coverage_strip(timeline, value, mode), unsafe_allow_html=True)
    if not timeline.measured:
        st.caption("No measurements loaded — the simulation clock is unavailable.")
    elif mode == _tl.FORECAST and timeline.clock:
        st.caption(f"Query-only — the simulation clock stays at {timeline.clock[5:16]}.")
    elif mode != _tl.MEASURED:
        st.caption(_OP_CAPTIONS[mode])

    # Measured data moves the backend clock; a forecast cannot hold it.
    if follows_clock and value in timeline.measured and value != timeline.clock:
        _jump_to_timestamp(value)
        ss.current_ts = value
        ss._op_clock_last = value  # our own move: not a tool's, so do not snap back
    else:
        ss._op_clock_last = timeline.clock
    ss._op_mode_last = mode
    ss.op_time = value
    ss.op_view = {"mode": mode, "ts": value}
    _nominal_switch(timeline)



def _render_proposals() -> None:
    proposals = _list_proposals()
    if proposals is None:
        st.caption("Proposals could not be read from the backend.")
        return
    error = st.session_state.pop("_proposal_error", None)
    if error:
        st.warning(error)
    if not proposals:
        st.markdown(
            "<div class='conductor-empty-hint' title='Ask e.g.: What if we connect a 50 MW data centre "
            "at Bus 9? The loaded network is never modified.'>None yet — ask a what-if question to test one.</div>",
            unsafe_allow_html=True,
        )
        return
    for prop in proposals:
        pid = prop["id"]
        summary = prop.get("summary") or {}
        with st.expander(f"{pid} · {summary.get('n_edits', len(prop.get('edits', [])))} edit(s)",
                         icon=":material/edit_note:", key=f"prop_{pid}"):
            for n, text in enumerate(summary.get("edits") or [], start=1):
                c_text, c_del = st.columns([0.86, 0.14], vertical_alignment="center")
                c_text.caption(f"{n}. {text}")
                c_del.button("", icon=":material/close:", type="tertiary", key=f"prop_{pid}_rm{n}",
                             help="Remove this edit", on_click=_proposal_action,
                             args=(f"/api/proposals/{pid}/edits/{n}",))
            st.button("Discard proposal", icon=":material/delete:", width="stretch",
                      key=f"prop_{pid}_discard", on_click=_proposal_action,
                      args=(f"/api/proposals/{pid}",))



_LOAD_PF_EXPLAINED = """
The measured (and forecast) data give each substation's **active power only** — MW of
consumption and production. A load's **reactive power** is therefore an assumption:
**Q = P · tan(acos pf)**, lagging (the load draws reactive power).

**What it changes:** every study that uses a measured moment — the security assessment,
N-1, probabilistic risk, hosting capacity, the OPF and flexibility studies, the scans over
time. A lower power factor means more reactive power drawn through the network: lower
voltages, higher currents (line and transformer loading), more losses, more reactive power
imported from the external grid, and a harder starting point for the OPF.

**What it does not change:** the data themselves (nothing is regenerated), and the
**nominal point**, which keeps the reactive power written in the network file.

CONDUCTOR can also run **one study** at another power factor without changing this
setting, and every result states the value it used.
"""


def _render_load_pf(assumptions: dict) -> None:
    """The load power factor every study uses."""
    pf = assumptions.get("load_power_factor")
    if pf is None:
        st.caption("Load power factor unavailable — the backend is not responding.")
        return
    changed = pf.get("source") != "default"
    st.markdown(f"##### Loads — reactive power · pf {pf['value']:.2f}" + (" (changed)" if changed else ""))
    c_set, c_why = st.columns([1, 2], gap="large")
    with c_set, st.container(border=True, key="sys_load_pf"):
        error = st.session_state.pop("_pf_error", None)
        if error:
            st.warning(error)
        # Keyed by the current value: a change made by CONDUCTOR resets the box.
        key = f"pf_input_{pf['value']:.4f}"
        st.number_input("Load power factor (lagging)", min_value=0.5, max_value=1.0,
                        value=float(pf["value"]), step=0.01, format="%.2f", key=key)
        c_apply, c_reset = st.columns(2)
        c_apply.button("Apply", key="pf_apply", width="stretch", type="primary",
                       disabled=st.session_state.get(key) == pf["value"],
                       on_click=lambda: _set_load_pf(float(st.session_state[key])))
        c_reset.button("Reset", key="pf_reset", width="stretch", help=f"Back to {pf['default']:.2f}",
                       disabled=not changed, on_click=lambda: _set_load_pf(None))
        st.caption(f"Default {pf['default']:.2f}. " + ("Set for this session and kept for this network."
                                                         if changed else "In use since the network was loaded."))
        measured = (assumptions.get("reactive_measured") or {}).get("measurements") or {}
        if measured.get("consumption"):
            st.info("The measured data carry reactive demand: it is used wherever it is given, and this "
                    "power factor only fills the gaps (see *Data quality* in the Data tab).",
                    icon=":material/sensors:")
    with c_why:
        st.markdown(_LOAD_PF_EXPLAINED)




_VISIBLE_CONVERSATIONS = 6


def _short_conv_title(title: str, limit: int = 24) -> str:
    clean = " ".join((title or "New conversation").split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "…"


def _render_conversation_row(row: dict, active_id: str, busy: bool) -> None:
    cid = row["id"]
    is_active = cid == active_id
    is_editing = st.session_state.get("_conv_editing_id") == cid
    title = row.get("title") or "New conversation"
    if is_editing:
        with st.container(key=f"conv_row_editing_{cid}"):
            c_in, c_save, c_cancel = st.columns(
                [0.74, 0.13, 0.13], vertical_alignment="center", gap="small"
            )
            new_name = c_in.text_input(
                "Title",
                value=title,
                label_visibility="collapsed",
                key=f"conv_rename_in_{cid}",
                max_chars=60,
                placeholder="Conversation title",
            )
            if c_save.button(
                "",
                icon=":material/check:",
                key=f"conv_save_{cid}",
                type="tertiary",
                disabled=busy or not new_name.strip() or new_name.strip() == title,
                help="Save",
            ):
                _rename_conversation(cid, new_name)
                st.rerun()
            if c_cancel.button(
                "",
                icon=":material/close:",
                key=f"conv_cancel_{cid}",
                type="tertiary",
                disabled=busy,
                help="Cancel",
            ):
                st.session_state.pop("_conv_editing_id", None)
                st.rerun()
        return

    label = _short_conv_title(title, 24)
    turns = row.get("turns") or 0
    updated = (row.get("updated_at") or "")[:16].replace("T", " ")
    tip = f"{title} · {turns} turn{'s' if turns != 1 else ''}" + (f" · {updated} UTC" if updated else "")
    row_key = f"conv_row_active_{cid}" if is_active else f"conv_row_{cid}"
    btn_key = f"conv_open_active_{cid}" if is_active else f"conv_open_{cid}"
    with st.container(key=row_key):
        c_open, c_ren, c_del = st.columns(
            [0.74, 0.13, 0.13], vertical_alignment="center", gap="small"
        )
        if c_open.button(
            label,
            key=btn_key,
            type="tertiary",
            width="stretch",
            disabled=busy,
            help=tip,
        ):
            if not is_active:
                _switch_conversation(cid)
                st.rerun()
        if c_ren.button(
            "",
            icon=":material/edit:",
            key=f"conv_ren_{cid}",
            type="tertiary",
            disabled=busy,
            help="Rename",
        ):
            st.session_state._conv_editing_id = cid
            st.rerun()
        if c_del.button(
            "",
            icon=":material/delete_outline:",
            key=f"conv_del_{cid}",
            type="tertiary",
            disabled=busy,
            help="Delete",
        ):
            _delete_conversation(cid)
            st.rerun()


@st.fragment(run_every=1.0)
def _poll_pending_title(conv_id: str) -> None:
    """Refresh once as soon as the background agent title suggestion finishes."""
    if not _conversations.is_title_pending(conv_id):
        _sync_conversation_title()
        st.rerun(scope="app")


def _render_conversations() -> None:
    """ChatGPT-style list of saved conversations for the active network."""
    _sync_conversation_title()
    active_id = st.session_state.get("ui_conversation_id") or ""
    if active_id and _conversations.is_title_pending(active_id):
        _poll_pending_title(active_id)
    fp = st.session_state.get("_network_fingerprint") or _current_fingerprint() or ""
    rows = _conversations.list_conversations(network_fingerprint=fp or None)
    all_rows = _conversations.list_conversations(network_fingerprint=None) if fp else rows
    other_count = max(0, len(all_rows) - len(rows))
    if not rows and not other_count:
        return

    busy = _ui_busy()
    st.markdown("<div class='conductor-sidebar-label'>Conversations</div>", unsafe_allow_html=True)
    with st.container(key="conversations_list"):
        for row in rows[:_VISIBLE_CONVERSATIONS]:
            _render_conversation_row(row, active_id, busy)
        if len(rows) > _VISIBLE_CONVERSATIONS:
            extra = rows[_VISIBLE_CONVERSATIONS:]
            with st.expander(f"More conversations ({len(extra)})", icon=":material/history:"):
                for row in extra:
                    _render_conversation_row(row, active_id, busy)
        if other_count:
            st.caption(
                f"{other_count} conversation{'s' if other_count != 1 else ''} saved on other "
                "networks (switch Scenario to open)."
            )


def render_sidebar():
    """Render the left sidebar and return `(export_slot, context_slot)`."""
    with st.sidebar:
        # The brand is already in the page header and the hero; a third copy here
        # pushed the controls an operator uses — the clock first — below the fold.
        # The most used action first.
        if st.button("New conversation", icon=":material/add_comment:", width="stretch",
                     type="secondary", key="new_conversation", disabled=_ui_busy()):
            _reset_conversation_state()
            st.rerun()
        _render_conversations()
        # Compact 2-column row for Export + Context (filled once conversation renders).
        with st.container(key="sb_session_tools"):
            _export_slot, _context_slot = st.columns(2, gap="small")

        _op_ts = st.session_state.get("op_time") or st.session_state.get("current_ts") or ""
        if st.session_state.get("op_nominal"):
            _op_label = "Operating point · Nominal"
        elif len(str(_op_ts)) >= 16:
            _op_label = f"Operating point · {str(_op_ts)[5:16]}"
        else:
            _op_label = "Operating point"
        with st.expander(_op_label, expanded=True, icon=":material/schedule:", key="op_card"):
            _render_operating_point()

        st.markdown("<div class='conductor-sidebar-label'>Proposals</div>", unsafe_allow_html=True)
        _render_proposals()

        st.divider()
        st.markdown("<div class='conductor-sidebar-label'>Settings</div>", unsafe_allow_html=True)
        _scn = _fetch_scenarios()
        _scenario_note = st.session_state.pop("_scenario_note", None)
        if _scenario_note:
            st.success(_scenario_note)
        with st.expander(f"Scenario · {(_scn or {}).get('label', 'unknown')}", icon=":material/dataset:",
                         key="sb_scenario"):
            _render_scenario_picker(key="sidebar", immediate=False)

        # Model settings stay reachable mid-session — switching backend or adjusting
        # a local model's context should not require a restart or a .env edit.
        _active = active_provider_name()
        # The header names the model in use, so it is visible without opening.
        try:
            _usage_note = _lui.usage_line()
        except Exception:  # noqa: BLE001 — a convenience, never worth the sidebar
            _usage_note = None
        with st.expander(f"Model · {_active_model_label()}", icon=":material/smart_toy:",
                         key="sb_model"):
            st.caption(_PROVIDER_LABELS.get(_active, _active))
            _backends = list(available_providers())
            _switch_to = st.selectbox(
                "Backend",
                _backends,
                index=_backends.index(_active) if _active in _backends else 0,
                format_func=lambda p: _PROVIDER_LABELS.get(p, p),
                key="sidebar_provider",
            )
            st.divider()
            _saved = _SETTINGS_RENDERERS.get(_switch_to, _render_ollama_settings)(
                key_prefix="sidebar"
            )
            if _saved:
                st.success("Saved — applies to your next message.")
                st.rerun()
        if _usage_note:
            st.caption(_usage_note)

        # Answer checks. Every answer is checked by deterministic rules — each
        # figure traced to the tool result that produced it, described as its own
        # record describes it, and the question's quantity present — and the audit
        # panel under the answer always shows what they found. The one choice an
        # operator makes is whether the agent sees the findings before answering
        # and may revise once. ("Recorded silently", which measures what would
        # have fired without changing any answer, is a research setting:
        # CONDUCTOR_REFLECTION=warn.) Off by default — the configuration every
        # reported result was produced under.
        _research_mode = _env_reflection() == "warn"
        _review_on = bool(st.session_state.get("answer_review", _env_reflection() == "inform"))
        with st.expander(f"Answer checks · {'Agent reviews' if _review_on else 'Report only'}",
                         icon=":material/fact_check:", key="sb_checks"):
            st.toggle(
                "Let the agent review its answer",
                value=_review_on, key="answer_review",
                help=(
                    "Every answer is checked: each figure is traced back to the tool result "
                    "that produced it, compared against the fields beside it (so an "
                    "undeliverable movement is not reported as an action), and the answer is "
                    "checked for the kind of quantity the question asked for. What they find "
                    "is always shown under the answer.\n\n"
                    "**On:** the agent sees the findings before the answer is delivered and may "
                    "keep it, revise it, or call another tool. It costs one more model call "
                    "when the checks find something."
                ),
            )
            if _research_mode and not st.session_state.get("answer_review"):
                st.caption("Research setting active: findings are recorded silently "
                           "(CONDUCTOR_REFLECTION=warn).")
            st.toggle(
                "Check other readings of the question",
                value=bool(st.session_state.get("reading_check", READING_CHECK)), key="reading_check",
                help=(
                    "After each answer, its decisive studies are re-run under what the question left "
                    "open — the load power factor, the loading limit, the voltage band, measured or "
                    "forecast data — and the conclusions compared. If one changes, CONDUCTOR says so "
                    "under the answer. Costs a few seconds of studies, no model call."
                ),
            )

        # The tools investigations needed and CONDUCTOR did not have, across
        # sessions: what to build next, from real questions. Never findings.
        _needed = _investigation_record.summarise_requests(_investigation_record.read_requests())
        with st.expander(f"Tools investigations needed · {len(_needed)}", icon=":material/construction:",
                         key="sb_tool_requests"):
            st.caption("When an investigation meets a cause no CONDUCTOR tool can test, what it would need is "
                       "noted here, most needed first: an analysis to build, or data to integrate. Nothing here is "
                       "a finding: those causes were not tested.")
            if not _needed:
                st.caption("None yet.")
            def _short(text: str, n: int) -> str:
                return text if len(text) <= n else text[:n - 1].rsplit(" ", 1)[0] + "…"
            for _kind, _title in ((_investigation_record.ANALYSIS, "Tools to build"),
                                  (_investigation_record.DATA, "Data to integrate")):
                _rows = [_r for _r in _needed if _r["kind"] == _kind]
                if not _rows:
                    continue
                st.markdown(f'<div class="tr-head">{_title}</div>', unsafe_allow_html=True)
                for _req in _rows[:5]:
                    _for = _req.get("for") or (_req["hypotheses"][0] if _req["hypotheses"] else "")
                    # The need first when it has one; the agent's own words shortened
                    # beneath it, the full text on hover.
                    _head = (f'<b>{html.escape(_req["need"])}</b> · {html.escape(_short(_req["tool"], 90))}'
                             if _req.get("need") else html.escape(_short(_req["tool"], 120)))
                    st.markdown(f'<div class="tr-row" title="{html.escape(_req["tool"], quote=True)}">'
                                f'<span class="tr-n">{_req["count"]}×</span><div><div class="tr-tool">'
                                f'{_head}</div><div class="tr-for">for: '
                                f'{html.escape(_short(_for, 80))}</div></div></div>', unsafe_allow_html=True)
                if len(_rows) > 5:
                    st.caption(f"…and {len(_rows) - 5} more: python -m evaluation.tool_requests")

        # AI Agent Suggestion. On demand by default: suggestions nobody asked for
        # are more to read, which is the opposite of what they are for.
        _suggest_now = "Auto" if st.session_state.get("auto_suggest") else "On click"
        with st.expander(f"Advisor suggestions · {_suggest_now}", icon=":material/auto_awesome:",
                         key="sb_suggest"):
            st.toggle(
                "Suggest after every answer",
                key="auto_suggest",
                value=False,
                help=(
                    "Off: the advisor suggests next steps only when you click ✨ Suggest "
                    "next steps in its panel. On: suggestions "
                    "are generated automatically after every answer, at the cost of "
                    "one extra model call each time."
                ),
            )

        with st.expander("Manage uploaded data", icon=":material/folder_open:", key="sb_uploads"):
            st.caption("Choose exactly what to remove from data_files and systems.")
            cleanup_groups = _collect_uploaded_cleanup_groups()
            if not cleanup_groups:
                st.info("No removable uploaded artifacts found.")
            else:
                selected_paths: list[pathlib.Path] = []
                for label, paths in cleanup_groups.items():
                    key_slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
                    checked = st.checkbox(f"{label} ({len(paths)})", key=f"cleanup_group_{key_slug}")
                    if checked:
                        selected_paths.extend(paths)

                if selected_paths:
                    reset_active_now = st.checkbox(
                        "Also reset active backend to default profile now",
                        key="cleanup_reset_active_now",
                    )
                    st.caption("Files to remove:")
                    for p in sorted(set(selected_paths)):
                        rel = p.relative_to(_REPO_ROOT) if _path_within(p, _REPO_ROOT) else p
                        st.markdown(f"- {rel}")

                    if st.button("Delete selected", type="secondary", width="stretch"):
                        deleted, errs = _delete_uploaded_artifacts(selected_paths)
                        if deleted:
                            st.success(f"Removed {deleted} file(s).")
                        if errs:
                            for err in errs:
                                st.warning(err)
                        if reset_active_now:
                            ok, msg = _reset_active_backend_profile()          # the default demo
                            if ok:
                                st.success(msg)
                            else:
                                st.warning(f"Could not reset active backend: {msg}")
                        if not deleted and not errs:
                            st.info("Nothing was removed.")
                        st.rerun()
                else:
                    st.caption("Select at least one group to enable deletion.")

        st.divider()
        st.markdown("<div class='conductor-sidebar-label'>Prompt Starters</div>", unsafe_allow_html=True)

        # ── Example queries ──────────────────────────────────────────────────
        with st.expander("Example queries", expanded=False, icon=":material/lightbulb:"):
            st.caption("Click to drop into CONDUCTOR's chat box — edit if you like, then press Run.")
            examples = st.container(key="examples_list")
            _for_scenario = SCENARIO_QUERIES.get((_scn or {}).get("current") or "", [])
            if _for_scenario:
                examples.markdown("<div class='conductor-eq-group'>For this scenario</div>", unsafe_allow_html=True)
                for q_i, (query, q_icon) in enumerate(_for_scenario):
                    # "eq_" keys: the list's own styling (left-aligned, compact) applies.
                    if examples.button(query, icon=q_icon, type="tertiary", width="stretch", key=f"eq_s{q_i}"):
                        st.session_state._box_pending = query
                examples.markdown("<div class='conductor-eq-group'>Any network</div>", unsafe_allow_html=True)
            _shown = {q for q, _ in _for_scenario}
            for q_i, (query, q_icon) in enumerate(EXAMPLE_QUERIES):
                if query in _shown:
                    continue
                if examples.button(query, icon=q_icon, type="tertiary", width="stretch",
                                   key=f"eq_{q_i}"):
                    # Copy into the input box (applied before the widget renders below);
                    # do NOT auto-run — the user sends it themselves.
                    st.session_state._box_pending = query

        _update_notice = _update_check.message(_update_status())
        if _update_notice:
            with st.container(key="sb_update"):
                with st.expander("Update available", icon=":material/system_update:"):
                    st.caption(_update_notice)

    # ---------------------------------------------------------------------------

    return _export_slot, _context_slot
