"""ui/evidence_card.py — Chart rendering, HTML report builders, staleness banners, and evidence cards."""

from __future__ import annotations

import html
import json
import logging
import re
from datetime import datetime

import httpx
import pandas as pd
import streamlit as st

from agent import config as _cfg
from agent import evidence as _evidence
from agent import grid_context as _grid_context
from agent import investigation_report as _investigation_report
from agent import loop as _loop_module
from agent import renderers as _renderers
from agent import report as _report
from agent import robustness as _robustness
from agent import settings_change as _settings_change
from agent import staleness as _staleness
from agent import tool_registry as _tools_reg
from agent import trace as _trace
from agent.config import HTTP_TIMEOUT
from .state import (
    _fetch_assumptions,
    _fetch_scenarios,
    _list_proposals,
    _persist_current_conversation,
    _rerun_answer,
    _safe_attention,
    _settings_now,
    _ui_busy,
    _undo_settings,
)

_CHARTS_PER_ROW = 2      # wider charts: three to a row cut every title off
_VISIBLE_CHART_ROWS = 2  # beyond this, charts go under "More charts"


def _polish(fig):
    """Presentation applied to every chart at draw time.

    Two things that cost readability across many renderers: legends drawn
    over the plot area, and a marker on every point of a week-long series
    (672 markers make a solid band). Applied here rather than in each renderer
    so they cannot drift apart; a renderer that positions its own legend keeps it.
    """
    try:
        legend = fig.layout.legend
        axis2 = fig.layout.to_plotly_json().get("yaxis2") or {}
        # Only charts with a second y-axis: there the default legend, outside
        # on the right, sits on top of that axis. Elsewhere it is fine.
        if axis2.get("overlaying") and legend.orientation is None \
                and legend.x is None and legend.y is None:
            fig.update_layout(legend={"orientation": "h", "yanchor": "top", "y": -0.42,
                                      "xanchor": "left", "x": 0, "font": {"size": 11}},
                              margin={"b": 130})
        # Horizontal legends with custom webfonts can mis-measure text widths in Plotly
        # and overlap/clip labels unless synchronous font metrics + pixel entrywidth are set.
        legend_now = fig.layout.legend
        if legend_now and legend_now.orientation == "h":
            names = [
                len(str(t.name or ""))
                for t in (fig.data or ())
                if getattr(t, "showlegend", True) is not False and getattr(t, "name", None)
            ]
            patch: dict = {"font": {"family": "Helvetica Neue, Arial, sans-serif", "size": 11}}
            if names and legend_now.entrywidth is None:
                patch["entrywidth"] = max(150, min(260, max(names) * 8 + 44))
                patch["entrywidthmode"] = "pixels"
            fig.update_layout(legend=patch)
    except Exception:  # noqa: BLE001 — polish must never cost a chart
        pass
    try:
        # One chart style for every figure, whichever renderer built it: many
        # never set a template and rendered on Plotly's grey default. Explicit
        # layout settings a renderer made still win over the template.
        fig.update_layout(template="conductor")
        # Streamlit's frontend paints its own secondary background into the
        # plot area even with theme=None; only an explicit value survives.
        if fig.layout.plot_bgcolor is None:
            fig.update_layout(plot_bgcolor="white")
        if fig.layout.paper_bgcolor is None:
            fig.update_layout(paper_bgcolor="white")
    except Exception:  # noqa: BLE001
        pass
    try:
        for trace in fig.data:
            mode = getattr(trace, "mode", None)
            x = getattr(trace, "x", None)
            if mode == "lines+markers" and x is not None and len(x) > 150:
                trace.mode = "lines"
    except Exception:  # noqa: BLE001 — polish must never cost a chart
        pass
    return fig


def _status_of(fig) -> dict | None:
    """The status a renderer returned in place of a chart, if any."""
    meta = getattr(getattr(fig, "layout", None), "meta", None)
    return meta if isinstance(meta, dict) and "conductor_status" in meta else None


def _non_converged_note(result: dict) -> str | None:
    """A warning when a scan skipped ticks whose power flow did not converge.

    Scans used to drop those ticks without a word; they now report them, and
    the operator should see it beside the charts — a tick with no converged
    power flow is often the most stressed moment in the window.
    """
    stamps = list(result.get("non_converged_timestamps") or [])
    n = result.get("n_non_converged") or 0
    for scenario in result.get("scenarios") or []:
        if isinstance(scenario, dict):
            n += scenario.get("n_non_converged") or 0
            stamps += scenario.get("non_converged_timestamps") or []
    if not n:
        return None
    shown = ", ".join(sorted(set(str(t)[:16] for t in stamps))[:3])
    more = " …" if len(set(stamps)) > 3 else ""
    return (f"⚠️ {n} tick(s) had no converged power flow and are not in these results — "
            f"often the most stressed moments{': ' + shown + more if shown else ''}.")


# How a differing argument reads on a chart caption. Keys shown elsewhere in
# the caption (the moment, the dataset, the proposal, the power factor) are
# not repeated; anything not listed is shown by its name.
_ARG_SHOWN_ELSEWHERE = {"timestamp", "data_source", "network", "load_power_factor"}


def _arg_bit(key: str, value, args: dict) -> str | None:
    def num(v):
        try:
            return f"{float(v):g}"
        except (TypeError, ValueError):
            return str(v)
    if value is None:
        return f"{key.replace('_', ' ')} default"
    if key == "load_scaling_factor":
        return f"load ×{num(value)}"
    if key in ("vm_lower_pu", "vm_upper_pu"):
        lo, hi = args.get("vm_lower_pu"), args.get("vm_upper_pu")
        return f"V limits {num(lo) if lo is not None else 'default'}–{num(hi) if hi is not None else 'default'}"
    if key == "max_line_loading_pct":
        return f"line limit {num(value)} %"
    if key == "max_trafo_loading_pct":
        return f"trafo limit {num(value)} %"
    if key in ("element_type", "element_index", "element_name"):
        label = args.get("element_name") or f"{args.get('element_type', 'element')} {args.get('element_index', '')}".strip()
        return f"outage {label}"
    if key == "n_samples":
        return f"{num(value)} samples"
    if key == "n_scenarios":
        return f"{num(value)} scenarios"
    if key == "n_steps":
        return f"{num(value)} steps"
    if key == "step_size":
        return f"step {num(value)}"
    if key == "metric":
        return f"metric: {value}"
    if key == "sgen_sigma":
        return f"σ generation {num(value)}"
    if key == "load_sigma":
        return f"σ load {num(value)}"
    text = value if isinstance(value, (str, int, float)) else json.dumps(value, default=str)
    return f"{key.replace('_', ' ')} {str(text)[:40]}"


def _varying_args(tool_results: list) -> dict:
    """{tool name: argument names whose values differ} between runs of the
    same tool in one answer."""
    by_tool: dict[str, list[dict]] = {}
    for name, result in tool_results or []:
        if isinstance(result, dict) and isinstance(result.get("_call_args"), dict):
            by_tool.setdefault(name, []).append(result["_call_args"])
    varying = {}
    for name, calls in by_tool.items():
        if len(calls) < 2:
            continue
        keys = {k for c in calls for k in c} - _ARG_SHOWN_ELSEWHERE
        diff = sorted(k for k in keys
                      if len({json.dumps(c.get(k), sort_keys=True, default=str) for c in calls}) > 1)
        if diff:
            varying[name] = diff
    return varying


def _arg_bits(tool_name: str, result: dict, varying: dict) -> list[str]:
    args = result.get("_call_args") if isinstance(result, dict) else None
    if not isinstance(args, dict):
        return []
    bits: list[str] = []
    for key in varying.get(tool_name, []):
        bit = _arg_bit(key, args.get(key), args)
        if bit and bit not in bits:
            bits.append(bit)
    return bits[:4]


def _non_default_pf(result: dict) -> bool:
    block = result.get("load_power_factor") if isinstance(result, dict) else None
    return isinstance(block, dict) and block.get("source") not in (None, "default")


def _chart_caption(tool_name: str, result: dict, show_pf: bool | None = None,
                   extra: list[str] | None = None) -> str:
    """Which analysis these charts come from and under which conditions: the
    moment, the dataset, the network (a proposal), and — when it is not the
    default, or when charts in one answer differ in it — the load power factor.
    Two charts of the same study must never look alike while describing
    different conditions."""
    parts = [f"**{_tools_reg.label(tool_name)}**"]
    when = result.get("timestamp") or result.get("worst_timestamp")
    start, end = result.get("window_start"), result.get("window_end")
    source = str(result.get("data_source", ""))
    if source == "nominal" or str(when) == "nominal":
        parts.append("nominal operating point")
    elif when:
        parts.append(str(when)[:16])
    elif start and end:
        parts.append(f"{str(start)[:16]} → {str(end)[:16]}")
    if source.startswith("forecast"):
        parts.append("forecast")
    network = result.get("network")
    if isinstance(network, dict) and network.get("id"):
        parts.append(f"proposal `{network['id']}`")
    block = result.get("load_power_factor")
    if isinstance(block, dict) and (show_pf if show_pf is not None else _non_default_pf(result)):
        measured = (block.get("measured_reactive_power") or {}).get("share_of_load")
        if measured == 1 or measured == 1.0:
            parts.append("reactive demand as measured")
        elif block.get("value") is not None:
            parts.append(f"loads at pf {float(block['value']):.2f}")
    if isinstance(result.get("generator_model"), dict):
        parts.append("generator model changed")
    parts.extend(extra or [])
    return " · ".join(parts)


def _table_of(fig) -> tuple[str, str, "pd.DataFrame"] | None:
    """A figure that is only a table, as (title, subtitle, rows); else None.

    A Plotly table is a picture: its cells cannot be selected or copied. Such
    figures are shown with `st.dataframe` instead — select and copy (Ctrl/Cmd+C),
    sort, search, download as CSV — while renderers keep returning figures.
    """
    try:
        if len(fig.data) != 1 or fig.data[0].type != "table":
            return None
        table = fig.data[0]
        headers = [re.sub(r"<[^>]+>", "", str(h)) for h in table.header.values]
        def text(cell):
            return re.sub(r"<[^>]+>", "", re.sub(r"<br\s*/?>", " ", cell)) if isinstance(cell, str) else cell

        frame = pd.DataFrame({h: [text(c) for c in col] for h, col in zip(headers, table.cells.values)})
        title, _, sub = (fig.layout.title.text or "").partition("<br>")
        return re.sub(r"<[^>]+>", "", title), re.sub(r"<[^>]+>", "", sub), frame
    except Exception:  # noqa: BLE001 — fall back to drawing the figure
        return None


@st.cache_data(ttl=30, show_spinner=False)
def _resolve_links(links_json: str) -> dict | None:
    """A result's links to the CIM layer, resolved by the backend (cached briefly: a rerun redraws every card)."""
    return _grid_context.resolve(json.loads(links_json))


def _render_where(result: dict, key: str) -> None:
    """Where the elements a study named sit in the network — from the CIM layer, through the result's links,
    as the layer says now (and whether it has changed since the study ran)."""
    links = result.get(_grid_context.LINKS_KEY) if isinstance(result, dict) else None
    if not links or not links.get("elements"):
        return
    n = len(links["elements"])
    with st.expander(f"📍 Where {'this element is' if n == 1 else f'these {n} elements are'} · CIM layer",
                     expanded=False):
        resolved = _resolve_links(json.dumps(links, sort_keys=True))
        if not resolved:
            st.caption("The CIM layer could not be reached to say where these elements are.")
            return
        if resolved.get("changed"):
            st.warning("The CIM layer has changed since this study ran (a declaration, or a proposal edited): "
                       "shown as it is now.", icon=":material/update:")
        table = _grid_context.rows(resolved, {e["mrid"]: e.get("role") for e in links["elements"]})
        if table:
            st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch",
                         height=min(38 + 35 * len(table), 353), key=key)
        if resolved.get("where"):
            st.caption("Together: " + "; ".join(resolved["where"]))
        for feeder, points in _grid_context.tie_lines(resolved.get("ties")).items():
            st.caption(f"Normally open points of feeder {feeder}: {points}")
        moment = resolved.get("moment")
        if moment:
            st.caption(f"MW: the loads' demand at {moment['timestamp']} ({moment.get('data_source')}), the moment "
                       "the study ran.")
        elif resolved.get("demand"):
            st.caption(resolved["demand"])
        if resolved.get("missing"):
            st.caption(f"{len(resolved['missing'])} element(s) the study named are no longer in the network.")
        st.caption("From the CIM layer through the study's links (by mRID). Feeders are inferred from the topology "
                   "as switched now; what loses supply is topology only.")


def render_charts(tool_results: list) -> None:
    """
    Render Plotly charts for a list of (tool_name, result) tuples.
    Works both for live results and stored results replayed from session state.

    A renderer may return one figure, a list (one row), or a list of lists
    (several rows) — or nothing at all, which several do on purpose (no
    violations to attribute, nothing infeasible to draw). An empty result used
    to reach `st.columns(0)`, which raises; and because the message is stored
    before its charts are drawn, every later rerun raised too and the whole
    conversation view was gone until the chat was reset. One failing chart now
    costs that chart, never the conversation.

    Presentation, for an operator reading the answer rather than the charts:
    each tool's charts carry a caption naming the analysis and its moment;
    status figures ("no violations", "infeasible") become one-line messages;
    charts wrap at two per row, and only the first rows are shown — the rest
    wait under "More charts" instead of pushing the conversation off screen.
    """
    # If any chart of this answer used a non-default load power factor, every
    # chart says which one it used: three runs at 0.90 / 0.95 / 1.00 must not
    # be told apart only by the table in the text.
    show_pf = any(_non_default_pf(r) for _, r in tool_results)
    # Likewise any other parameter that differs between runs of one study.
    varying = _varying_args(tool_results)
    for chart_idx, (tool_name, result) in enumerate(tool_results):
        renderer = _renderers.RENDERER_MAP.get(tool_name)
        if not isinstance(result, dict) or "error" in result:
            continue
        # Where the elements the study named are (CIM layer) — also when it has no chart: an N-1 sweep with no
        # violation draws nothing, yet its outages cut supply somewhere.
        where_key = f"where_{chart_idx}_{id(result)}"
        if renderer is None:
            _render_where(result, key=where_key)
            continue

        try:
            fig_cache = st.session_state.setdefault("_fig_cache", {})
            ckey = (tool_name, id(result))
            if ckey in fig_cache:
                figs = fig_cache[ckey]
            else:
                figs = renderer(result)
                if len(fig_cache) >= 128:
                    fig_cache.pop(next(iter(fig_cache)))
                fig_cache[ckey] = figs
        except Exception:  # noqa: BLE001
            logging.getLogger(__name__).warning(
                "Renderer for %s failed.", tool_name, exc_info=True)
            label = _tools_reg.label(tool_name)
            st.caption(f"⚠️ The chart for {label} could not be drawn; the answer above is unaffected.")
            _render_where(result, key=where_key)
            continue

        if figs is None or (isinstance(figs, list) and not figs):
            _render_where(result, key=where_key)
            continue
        if not isinstance(figs, list):
            figs = [figs]
        flat = [fig for row in figs for fig in (row if isinstance(row, list) else [row])
                if fig is not None]
        if not flat:
            _render_where(result, key=where_key)
            continue

        st.caption(_chart_caption(tool_name, result, show_pf=show_pf,
                                  extra=_arg_bits(tool_name, result, varying)))
        note = _non_converged_note(result)
        if note:
            st.warning(note)
        statuses = [s for s in (_status_of(fig) for fig in flat) if s]
        tables = [t for t in (_table_of(fig) for fig in flat) if t]
        charts = [fig for fig in flat if not _status_of(fig) and not _table_of(fig)]
        for status in {s["conductor_status"]: s for s in statuses}.values():
            show = {"ok": st.success, "error": st.error}.get(status["tone"], st.info)
            show(status["conductor_status"])
        for title, subtitle, frame in tables:
            if title:
                st.markdown(f"**{title}**")
            if subtitle:
                st.caption(subtitle)
            st.dataframe(frame, hide_index=True, width="stretch",
                         height=min(38 + 35 * len(frame), 458))
        _render_where(result, key=where_key)

        rows = [charts[i:i + _CHARTS_PER_ROW] for i in range(0, len(charts), _CHARTS_PER_ROW)]
        visible, hidden = rows[:_VISIBLE_CHART_ROWS], rows[_VISIBLE_CHART_ROWS:]

        def _draw(row_list, offset):
            for row_idx, row in enumerate(row_list, start=offset):
                cols = st.columns(_CHARTS_PER_ROW if len(rows) > 1 else len(row))
                for fig_idx, (col, fig) in enumerate(zip(cols, row)):
                    with col:
                        # theme=None: Streamlit's own chart theme would
                        # override the "conductor" template (fonts, colours).
                        st.plotly_chart(_polish(fig), width="stretch", theme=None,
                                        key=f"chart_{id(tool_results)}_{chart_idx}_{row_idx}_{fig_idx}")

        _draw(visible, 0)
        if hidden:
            n_hidden = sum(len(r) for r in hidden)
            with st.expander(f"More charts ({n_hidden})"):
                _draw(hidden, len(visible))



def _render_settings_change(msg: dict, idx: int) -> None:
    """A line under an answer that changed the session's settings — written
    by the app from the settings themselves, whatever the answer says — with
    Undo."""
    change = msg.get("settings_change")
    if not change:
        return
    text = html.escape(_settings_change.summary(change.get("lines") or []))
    undone = bool(change.get("undone"))
    with st.container(horizontal=True, vertical_alignment="center", gap=None,
                      key=f"{'setundone' if undone else 'setchg'}_{idx}"):
        if undone:
            st.markdown(f"<span class='conductor-settings undone'>↶ Undone — {text}</span>",
                        unsafe_allow_html=True, width="content")
        else:
            st.markdown(f"<span class='conductor-settings'>⚙ Changed the session's settings: {text}</span>",
                        unsafe_allow_html=True, width="content")
            st.button("↶ Undo", key=f"undo_{idx}", type="tertiary", disabled=_ui_busy(),
                      on_click=_undo_settings, args=(idx,),
                      help="Puts back exactly what this answer changed — only if none of it has been changed "
                           "again since. Every later study uses the restored settings; answers computed under "
                           "other settings are marked.")
    if change.get("error"):
        st.caption(change["error"])


def _render_staleness(msg: dict, idx: int) -> None:
    """A line under an answer whose studies ran under other settings, and a
    way to run it again."""
    why = _staleness.reasons(msg.get("context"), _settings_now())
    if not why:
        # A rename changes no figure: a quiet note, no rerun offered.
        for note in _staleness.notes(msg.get("context"), _settings_now()):
            st.markdown(f"<span class='conductor-stale'>🏷 {html.escape(note.capitalize())}</span>",
                        unsafe_allow_html=True)
        return
    question = next((m["text"] for m in reversed(st.session_state.messages[:idx]) if m["role"] == "user"), None)
    if (msg.get("settings_change") or {}).get("undone"):
        question = None      # asking again would redo the change that was just undone
    with st.container(horizontal=True, vertical_alignment="center", gap=None, key=f"stale_{idx}"):
        st.markdown(f"<span class='conductor-stale'>⏱ Computed under other settings: "
                    f"{html.escape('; '.join(why))}</span>", unsafe_allow_html=True, width="content")
        if question:
            st.button("↻ Rerun with the current settings", key=f"rerun_{idx}", type="tertiary",
                      disabled=_ui_busy(), on_click=_rerun_answer, args=(question, why),
                      help="Asks CONDUCTOR the same question again, as a new turn, so its studies run "
                           "under today's settings. The earlier answer stays for comparison.")


def _report_charts_html(tool_results: list) -> str:
    """One answer's charts for the report, as `render_charts` draws them:
    caption, status lines, tables, then the figures (interactive)."""
    out = []
    show_pf = any(_non_default_pf(r) for _, r in tool_results or [])
    varying = _varying_args(tool_results)
    for tool_name, result in tool_results or []:
        renderer = _renderers.RENDERER_MAP.get(tool_name)
        if not isinstance(result, dict) or "error" in result:
            continue
        # Where the elements the study named are (CIM layer) — also under a study with no chart.
        where = _where_html(result)
        try:
            figs = renderer(result) if renderer is not None else []
        except Exception:  # noqa: BLE001 — one chart, never the report
            figs = []
        figs = figs if isinstance(figs, list) else [figs] if figs is not None else []
        flat = [f for row in figs for f in (row if isinstance(row, list) else [row]) if f is not None]
        if not flat:
            if where:
                out.append(f"<div class='chart-caption'>{_report.markdown(_chart_caption(tool_name, result))}</div>"
                           + where)
            continue
        caption = _chart_caption(tool_name, result, show_pf=show_pf, extra=_arg_bits(tool_name, result, varying))
        out.append(f"<div class='chart-caption'>{_report.markdown(caption)}</div>")
        note = _non_converged_note(result)
        if note:
            out.append(f"<div class='status error'>{html.escape(note)}</div>")
        charts = []
        for fig in flat:
            status, table = _status_of(fig), _table_of(fig)
            if status:
                tone = {"ok": "", "error": " error"}.get(status.get("tone"), " info")
                out.append(f"<div class='status{tone}'>{html.escape(status['conductor_status'])}</div>")
            elif table:
                title, subtitle, frame = table
                out.append((f"<p><strong>{html.escape(title)}</strong></p>" if title else "")
                           + (f"<p class='limits'>{html.escape(subtitle)}</p>" if subtitle else "")
                           + frame.to_html(index=False, border=0))
            else:
                try:
                    fig = _polish(fig)
                    fig.update_layout(width=None, autosize=True)       # fill the report's column
                    charts.append(fig.to_html(full_html=False, include_plotlyjs=False, default_width="100%",
                                              config={"displaylogo": False, "responsive": True}))
                except Exception:  # noqa: BLE001
                    continue
        if charts:
            out.append(f"<div class='charts'>{''.join(charts)}</div>")
        out.append(where)
    return "".join(out)


def _where_html(result: dict) -> str:
    """The "Where" section of a result for the report: its links to the CIM layer, resolved now, as a table with
    the same notes as the card (`_render_where`). "" when the result has no links or the layer cannot be reached."""
    links = result.get(_grid_context.LINKS_KEY) if isinstance(result, dict) else None
    if not links or not links.get("elements"):
        return ""
    resolved = _resolve_links(json.dumps(links, sort_keys=True))
    if not resolved:
        return ""
    table = _grid_context.rows(resolved, {e["mrid"]: e.get("role") for e in links["elements"]})
    if not table:
        return ""
    notes = []
    if resolved.get("changed"):
        notes.append("The CIM layer has changed since this study ran: shown as it is now.")
    if resolved.get("where"):
        notes.append("Together: " + "; ".join(resolved["where"]))
    notes += [f"Normally open points of feeder {f}: {t}" for f, t in _grid_context.tie_lines(resolved.get("ties")).items()]
    moment = resolved.get("moment")
    if moment:
        notes.append(f"MW: the loads' demand at {moment['timestamp']} ({moment.get('data_source')}), the moment the "
                     "study ran.")
    elif resolved.get("demand"):
        notes.append(resolved["demand"])
    notes.append("From the CIM layer through the study's links (by mRID). Feeders are inferred from the topology as "
                 "switched now; what loses supply is topology only.")
    return ("<p><strong>📍 Where these elements are · CIM layer</strong></p>"
            + pd.DataFrame(table).to_html(index=False, border=0)
            + "".join(f"<p class='limits'>{html.escape(n)}</p>" for n in notes))


def _data_line(grid: dict) -> str | None:
    """The loaded series in one line, for the report."""
    parts = []
    for kind in ("measurements", "forecasts"):
        info = grid.get(kind) if isinstance(grid.get(kind), dict) else {}
        if info.get("n_timestamps"):
            parts.append(f"{kind} ({info.get('source')}): {info['n_timestamps']} ticks, "
                         f"{str(info.get('first_timestamp'))[:16]} → {str(info.get('last_timestamp'))[:16]}")
    return "; ".join(parts) or None


def _session_report(messages: list, model_label: str) -> bytes:
    """The conversation and what it ran on, as one standalone HTML file. Runs
    when the download is clicked (no Streamlit calls in here)."""
    from plotly.offline import get_plotlyjs

    assumptions = _fetch_assumptions()
    now = _staleness.current(assumptions)
    scenario = (_fetch_scenarios() or {}).get("label")
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            grid = client.get(f"{_cfg.BASE_URL}/api/grid_constants").json()
            quality = (client.get(f"{_cfg.BASE_URL}/api/data/quality").json().get("measurements") or {}).get("summary")
    except Exception:  # noqa: BLE001 — the report says less, it still downloads
        grid, quality = {}, None
    meta = {
        "title": f"CONDUCTOR session — {grid.get('name') or 'grid study'}",
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "scenario": scenario, "network": grid.get("name"), "model": model_label,
        "data": _data_line(grid),
        "assumptions": assumptions, "quality": quality, "proposals": _list_proposals(),
    }
    page = _report.build(messages, meta, charts_html=_report_charts_html, plotly_js=get_plotlyjs(),
                         stale=lambda m: (_staleness.reasons(m.get("context"), now)
                                          + _staleness.notes(m.get("context"), now)))
    return page.encode("utf-8")



# Evidence card — under an answer: what backs each of its claims
# (agent/evidence.py), and whether its conclusion depends on how the question
# was read (agent/robustness.py). Both are computed in code from the turn
# record; nothing on the card is model output.
# ---------------------------------------------------------------------------

# The (?) right after each of the card's two headings: what they mean, for a
# first reading. Drawn here rather than with Streamlit's `help`, which puts its
# icon at the far end of the row — away from the heading it explains, and
# beside the "Mark figures" switch's own.
_EVIDENCE_HELP = (
    "<b>What backs this answer.</b> Each claim in the answer, counted by the kind of evidence behind it, "
    "strongest first:<ul>"
    "<li><b>Proved</b> — a mathematical certificate: true for every possible dispatch.</li>"
    "<li><b>Power flow</b> — computed by an AC power flow of the network (physics, for the data given).</li>"
    "<li><b>Optimised</b> — found by the optimiser: a good solution, not proved to be the best.</li>"
    "<li><b>Estimated</b> — a statistic over sampled scenarios.</li>"
    "<li><b>Input</b> — your question, the data, or a setting the study used.</li>"
    "<li><b>Interpretation / Advice</b> — the agent's own reading, or a recommendation.</li>"
    "<li><b>Unsupported</b> — in no result, or worded more certainly than its evidence.</li></ul>"
    "It says what stands behind a claim, not that the claim is true. <b>Details</b> lists each claim "
    "with its source."
)
_READING_HELP = (
    "<b>Reading check.</b> Your question did not settle everything — the load power factor, the loading "
    "limit, the voltage band, measured or forecast data — so the studies used the defaults. CONDUCTOR "
    "re-ran them with other plausible values and compared the conclusions:<ul>"
    "<li>✓ <b>Holds</b> — the same conclusion with every other value.</li>"
    "<li>↗ <b>Shifts</b> — the same conclusion, but a figure moves by more than 10 %.</li>"
    "<li>⚠ <b>Changes</b> — another conclusion with that value: for example secure at the default power "
    "factor 0.95, not secure at 1.00.</li></ul>"
    "When it changes, the answer depends on that assumption: say which value applies to your case, or ask "
    "again with it. The <b>Readings</b> tab in Details lists every value tried.<br><br>"
    "It re-runs the security assessment, the N-1 screens and the two optimisations; other studies are not "
    "re-checked. It can be switched off under <b>Answer checks</b> in the sidebar."
)


def _ev_help(tip_html: str) -> str:
    """A (?) that shows `tip_html` on hover or keyboard focus."""
    return (f'<span class="ev-help" tabindex="0" role="note" aria-label="Help">?'
            f'<span class="ev-tip">{tip_html}</span></span>')


# Lookups: a turn that ran only these ran no study the reading check could cover.
_NOT_STUDIES = {"get_current_timestamp", "locate_network_element", "get_current_conditions",
                "get_element_timeseries", "get_data_quality", "advance_timestamp",
                # The CIM layer's own look-ups and declarations, and the raw-tables baseline's.
                "describe_network", "declare_network_facts", "read_network_tables"}

_READING_STATUS = {
    _robustness.HOLDS: ("✓", "Holds"),
    _robustness.SHIFTS: ("↗", "Shifts"),
    _robustness.CHANGES: ("⚠", "Changes"),
    _robustness.FAILED: ("–", "Not checked"),
}


def _evidence_of(msg: dict):
    """(evidence ledger, reading-check report) of an answer, from its turn
    record; the ledger is kept on the message once built."""
    record = msg.get("record")
    if msg.get("role") != "assistant" or not isinstance(record, dict):
        return None, None
    cached = msg.get("evidence")
    if "evidence" not in msg or (cached is not None and not hasattr(cached, "figures")):
        try:
            msg["evidence"] = _evidence.build(record)
        except Exception:  # noqa: BLE001 — no card is better than a broken answer
            logging.getLogger(__name__).warning("Could not grade the answer's evidence.", exc_info=True)
            msg["evidence"] = None
    return msg.get("evidence"), _robustness.from_record(record.get("reading_check"))


def _ev_chip(level: str, n: int | None = None) -> str:
    count = f'<span class="ev-n">{n}</span>' if n is not None else ""
    return (f'<span class="ev-chip ev-chip-{level}" title="{html.escape(_evidence.MEANINGS[level], quote=True)}">'
            f'<span class="ev-dot"></span>{count}{_evidence.LABELS[level]}</span>')


def _render_deep_badge(msg: dict) -> None:
    """Above an answer asked with Deep Research: whether it was one."""
    deep = (msg.get("record") or {}).get("deep_research") if isinstance(msg.get("record"), dict) else None
    if msg.get("role") != "assistant" or not deep:
        return
    if deep.get("investigated"):
        st.markdown("<span class='dr-badge'>🔬 Deep Research</span>", unsafe_allow_html=True)
    else:
        st.markdown("<span class='dr-badge dr-badge-off'>Deep Research not needed — answered as an analysis"
                    "</span>", unsafe_allow_html=True)


def _render_answer_text(msg: dict, key: str) -> None:
    """The answer; with its figures marked by evidence level when the
    operator turned marking on for it. CONDUCTOR's own reading-check note is
    not shown here: the card under the answer says the same, without
    outweighing the answer (it stays in the stored text, which the model and
    the reports read)."""
    prose = (msg.get("text") or "").partition(_robustness.NOTE_PREFIX)[0].rstrip()
    ledger, _ = _evidence_of(msg)
    if ledger is not None and ledger.figures and st.session_state.get(f"evmark_{key}"):
        st.markdown(_evidence.mark_figures(prose, ledger), unsafe_allow_html=True)
    else:
        st.markdown(prose)


def _ev_code(text: str) -> str:
    """Plain text for the card, its `code` spans kept as code."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(str(text)))


def _ev_claims_html(ledger) -> str:
    """The Claims tab: the figures grouped by evidence level and study, then
    the sentences graded by what they assert."""
    legend = ('<div class="ev-legend">Strongest first: <b>proved</b> (a certificate) · <b>power flow</b> (physics, '
              'for the data given) · <b>optimised</b> (a local optimum) · <b>estimated</b> (sampled scenarios) · '
              '<b>input</b> (data or a setting). Hover over a figure for the phrase it is in.</div>')
    rows = []
    for group in _evidence.groups(ledger):
        figs = "".join(
            f"<span class='ev-fig{' ev-flag' if group.level == _evidence.UNSUPPORTED else ''}' "
            f"title='{html.escape(c.context, quote=True)}'>{html.escape(c.text)}</span>"
            for c in group.figures)
        what = ", ".join(group.fields[:3]) + (" …" if len(group.fields) > 3 else "")
        notes = sorted({c.note for c in group.figures if c.note})
        rows.append(f"<tr><td>{_ev_chip(group.level)}</td><td><div class='ev-figs'>{figs}</div></td>"
                    f"<td class='ev-src'><span class='ev-what'>{html.escape(group.study)}</span>"
                    + (f"<br>{html.escape(what)}" if what else "")
                    + (f"<br><i>{html.escape('; '.join(notes))}</i>" if notes else "") + "</td></tr>")
    for claim in ledger.assertions:
        level = _evidence.UNSUPPORTED if claim.overstated else claim.level
        note = f"<br><i>{html.escape(claim.note)}</i>" if claim.note else ""
        rows.append(f"<tr><td>{_ev_chip(level)}</td><td><span class='ev-what'>“{html.escape(claim.text[:220])}”"
                    f"</span></td><td class='ev-src'>{html.escape(claim.source if claim.source != '—' else '')}"
                    f"{note}</td></tr>")
    return legend + f"<table class='ev-table'>{''.join(rows)}</table>"


def _ev_readings_html(reading) -> str:
    """The Readings tab: each other reading of the question and what it gave."""
    legend = ('<div class="ev-legend">The answer\'s studies, re-run under what the question left open; the '
              'conclusion compared from the studies\' own fields — ✓ holds, ↗ a figure moves by more than 10 %, '
              '⚠ the conclusion changes.</div>')
    rows = []
    for o in reading.outcomes:
        icon, word = _READING_STATUS.get(o.status, ("–", o.status))
        label = o.reading.label[:1].upper() + o.reading.label[1:]
        rows.append(
            f"<tr><td><span class='ev-chip ev-{o.status}'>{icon} {word}</span></td>"
            f"<td><span class='ev-what'>{html.escape(label)}</span><br><span class='ev-src'>instead of "
            f"{html.escape(o.reading.assumed)} · {html.escape(_robustness.NOUNS.get(o.tool, _tools_reg.label(o.tool)))}"
            f"</span></td><td class='ev-src'>{html.escape(o.before)}<span class='ev-arrow'>→</span>"
            f"<span class='ev-what'>{html.escape(o.after)}</span></td></tr>")
    skipped = (f"<div class='ev-legend'>Not re-run: {html.escape('; '.join(reading.skipped))}</div>"
               if reading.skipped else "")
    return legend + f"<table class='ev-table'>{''.join(rows)}</table>" + skipped


def _ev_steps_html(trace) -> str:
    """The How it ran tab: where the time went, then each study with its
    arguments as it actually ran, what was carried forward and any error."""
    parts = []
    timing = trace.timing_line()
    if timing:
        parts.append(f"<div class='ev-legend'>Time: {html.escape(timing)}</div>")
    for step in trace.steps:
        if step.reused_from is not None:
            state = f"<span class='ev-dur'>↺ same call as step {step.reused_from}, not run again</span>"
        else:
            mark = "<span class='ev-ok'>✓</span>" if step.ok else "<span class='ev-bad'>✕</span>"
            took = f"<span class='ev-dur'>{_trace.seconds(step.duration_s)}</span>" if step.duration_s is not None else ""
            state = mark + took
        args = "".join(f"<code class='ev-arg'>{html.escape(f'{k}={v}'[:90])}</code>" for k, v in step.args.items())
        carried = ""
        if step.inherited:
            items = "".join(
                f"<code class='ev-arg'>{html.escape(str(field))}={html.escape(str(d.get('value') if isinstance(d, dict) else d))}"
                f"</code><span class='ev-src'>from {html.escape(str(d.get('from')))}</span> "
                if isinstance(d, dict) else f"<code class='ev-arg'>{html.escape(f'{field}={d}')}</code>"
                for field, d in sorted(step.inherited.items(), key=lambda kv: str(kv[0])))
            carried = f"<div class='ev-carried'>↳ carried forward: {items}</div>"
        error = f"<div class='ev-err'>↳ {html.escape(step.error)}</div>" if step.error else ""
        parts.append(
            f"<div class='ev-step'><span class='ev-stepno'>{step.order}</span><div class='ev-stepbody'>"
            f"<div class='ev-steptitle'><b>{html.escape(_tools_reg.label(step.name))}</b>{state}</div>"
            + (f"<div class='ev-args'>{args}</div>" if args else "") + carried + error + "</div></div>")
    return "".join(parts) or "<div class='ev-legend'>No study ran for this answer.</div>"


def _ev_reading_line(reading) -> str:
    """The reading check in one line: the change itself when a reading changes
    the conclusion ("Changes with loads at power factor 1.00 (0.95 assumed):
    not secure: 1 violation"), else the headline."""
    if not reading.changes:
        return html.escape(reading.headline())
    first = reading.changes[0]
    more = len(reading.changes) - 1
    return (f"<b>Conclusion changes</b> with {html.escape(first.reading.label)} instead of "
            f"{html.escape(first.reading.assumed)}"
            f" — {html.escape(first.after)}"
            + (f" <span class='ev-src'>· +{more} more in Readings</span>" if more else ""))


def _ev_details_label(trace, ledger) -> str:
    """The Details label: what ran, figures traced, time — the old audit
    panel's headline, less its concerns (counted in the header)."""
    parts = []
    if trace is not None:
        ran = [s for s in trace.steps if s.reused_from is None]
        if ran:
            ok = sum(1 for s in ran if s.ok)
            parts.append(f"{ok} stud{'ies' if ok != 1 else 'y'}" if ok == len(ran)
                         else f"{ok}/{len(ran)} studies succeeded")
        if trace.figures:
            parts.append(f"{trace.n_traced}/{len(trace.figures)} figures traced")
        total = (trace.timing or {}).get("total_s")
        if isinstance(total, (int, float)):
            parts.append(_trace.seconds(total))
    return "Details" + (f" · {' · '.join(parts)}" if parts else "")


_INVESTIGATION_HELP = (
    "<b>Investigation.</b> The possible causes CONDUCTOR considered for this question, and how each one "
    "was tested:<ul>"
    "<li><b>Supported</b> — the studies named under it show it explains the problem.</li>"
    "<li><b>Ruled out</b> — the studies named under it show it does not.</li>"
    "<li><b>Not tested</b> — no tool can test it yet. It is not a finding, and the answer must not present "
    "it as one; the tool it would need is noted for the developers.</li></ul>"
    "The agent chooses what to test, but not what counts as tested: a record citing a study that did not "
    "run in this question is refused."
)
_VERDICTS = {"supported": "Supported", "refuted": "Ruled out", "untested": "Not tested"}


def _investigation_of(msg: dict) -> dict | None:
    """The investigation record of an answer (its last accepted one), if any."""
    record = msg.get("record")
    if msg.get("role") != "assistant" or not isinstance(record, dict):
        return None
    found = None
    for entry in record.get("tool_results") or []:
        result = entry.get("result") if isinstance(entry, dict) else None
        if entry.get("name") == "record_investigation" and isinstance(result, dict) \
                and result.get("status") == "recorded":
            found = result
    return found


def _render_investigation(msg: dict, key: str) -> None:
    """The investigation's record, as one card under the answer: each
    hypothesis with its verdict, what showed it and which studies, or — when
    no tool could test it — the tool it would need."""
    trail = _investigation_of(msg)
    if not trail or not trail.get("hypotheses"):
        return
    esc = html.escape
    counts = trail.get("counts") or {}
    tally = " · ".join(f"{counts[v]} {_VERDICTS[v].lower()}" for v in _VERDICTS if counts.get(v))
    rows = []
    for h in trail["hypotheses"]:
        verdict = h.get("verdict", "untested")
        detail = f'<div class="inv-find">{esc(h["finding"])}</div>' if h.get("finding") else ""
        if verdict == "untested":
            _need = {"analysis": "Would need a tool (an analysis CONDUCTOR does not do yet)",
                     "data": "Would need data CONDUCTOR does not have"}.get(h.get("missing_kind"), "Would need")
            detail += (f'<div class="inv-need"><b>{_need}:</b> {esc(h.get("missing_tool", ""))}</div>')
        elif h.get("evidence"):
            tools = " · ".join(esc(_tools_reg.label(t)) for t in h["evidence"])
            detail += f'<div class="inv-ev">Tested with {tools}</div>'
        rows.append(f'<div class="inv-row inv-{verdict}"><span class="inv-pill">{_VERDICTS.get(verdict, verdict)}'
                    f'</span><div class="inv-body"><div class="inv-hyp">{esc(h.get("hypothesis", ""))}</div>'
                    f'{detail}</div></div>')
    symptom = f'<span class="inv-symptom">{esc(trail.get("symptom", ""))}</span>' if trail.get("symptom") else ""
    st.markdown(f'<div class="inv-card"><div class="inv-head"><span class="ev-title">Investigation'
                f'{_ev_help(_INVESTIGATION_HELP)}</span>{symptom}<span class="inv-tally">{esc(tally)}</span></div>'
                + "".join(rows) + "</div>", unsafe_allow_html=True)


def _render_report_download(msg: dict, key: str) -> None:
    """A download of the investigation's detailed report, under an answer that
    investigated something (agent/investigation_report.py)."""
    record = msg.get("record")
    if msg.get("role") != "assistant" or not _investigation_report.has_investigation(record):
        return
    try:
        report = _investigation_report.build(record, msg.get("text"))
    except Exception:  # noqa: BLE001 — no button is better than a broken answer
        logging.getLogger(__name__).warning("Could not build the investigation report.", exc_info=True)
        return
    stamp = str(record.get("timestamp_utc") or "")[:16].replace(":", "").replace("-", "").replace("T", "-")
    st.download_button("Download the investigation report", data=report.encode("utf-8"),
                       file_name=f"conductor-investigation-{stamp or 'report'}.md", mime="text/markdown",
                       icon=":material/download:", key=f"invreport_{key}",
                       help="Everything the investigation found, step by step: the comparison, each factor's exact "
                            "share, the hypotheses tested, what backs it, the studies run, the method and its limits.")


def _drain_pending_reading_check(msg: dict) -> bool:
    """If an async reading check for `msg` is still running, return True; if it
    just finished, fold its report/note onto `msg` and return False."""
    record = msg.get("record")
    tkey = record.get("turn_key") if isinstance(record, dict) else None
    if not tkey:
        return False
    fut = _loop_module.pending_reading_check(tkey)
    if fut is None:
        return False
    if not fut.done():
        return True
    _loop_module.pop_pending_reading_check(tkey)
    try:
        rep, rnote = fut.result()
        if rnote and rnote not in (msg.get("text") or ""):
            msg["text"] = f"{(msg.get('text') or '').rstrip()}\n\n{rnote}"
        if rep is not None and isinstance(record, dict):
            msg["trace"] = _trace.build(record)
            msg.pop("evidence", None)
            msg["attention"] = _safe_attention(record)
        _persist_current_conversation()
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).warning("Could not fold async reading check.", exc_info=True)
    return False


@st.fragment(run_every=1.5)
def _poll_pending_reading_check(msg: dict, key: str) -> None:
    if not _drain_pending_reading_check(msg):
        st.rerun(scope="app")
    st.markdown(
        f'<div class="ev-reading"><span class="ev-title">Reading check{_ev_help(_READING_HELP)}</span>'
        '<span class="ev-none">⏳ re-running studies under alternative readings…</span></div>',
        unsafe_allow_html=True,
    )


def _render_evidence(msg: dict, key: str) -> None:
    """What backs this answer — one card under the answer, from its turn
    record: the claims per evidence level, anything worth checking and the
    reading check, always in view; then the details — each claim with what
    backs it, each other reading, how the answer ran (studies, arguments,
    time) and what the checks cannot see.

    Describes, never certifies: a level says what kind of evidence stands
    behind a claim, not that it is true; the Limits tab says what the checks
    miss. A concern is always counted in the header, which is never collapsed."""
    rc_pending = _drain_pending_reading_check(msg)
    ledger, reading = _evidence_of(msg)
    trace = msg.get("trace")
    judged = reading.judged if reading is not None else ()
    has_trace = trace is not None and bool(trace.steps or trace.figures or trace.concerns)
    if not ((ledger is not None and ledger.claims) or judged or has_trace or rc_pending):
        return
    concerns = tuple(trace.concerns) if has_trace else ()
    has_claims = ledger is not None and bool(ledger.claims)
    # Clarifying / metadata-only turns without graded claims, reading checks, or concerns:
    # render a single borderless collapsible line instead of an empty double-bordered card.
    if not has_claims and not judged and not concerns and not rc_pending:
        with st.container(key=f"evcompact_{key}"):
            with st.expander(_ev_details_label(trace if has_trace else None, ledger), icon=":material/fact_check:"):
                tabs = []
                if has_trace:
                    tabs.append(("How it ran", lambda: _ev_steps_html(trace)))
                limits = list(trace.limits) if has_trace else []
                if limits:
                    tabs.append(("Limits", lambda: "<ul class='ev-limits'>"
                                 + "".join(f"<li>{html.escape(item)}</li>" for item in limits) + "</ul>"))
                if len(tabs) == 1:
                    st.markdown(tabs[0][1](), unsafe_allow_html=True)
                elif tabs:
                    for (_name, body), tab in zip(tabs, st.tabs([name for name, _ in tabs])):
                        with tab:
                            st.markdown(body(), unsafe_allow_html=True)
        return
    with st.container(key=f"evcard_{key}"):
        chips = ""
        if ledger is not None:
            counts = ledger.counts()
            chips = "".join(_ev_chip(level, n) for level, n in counts.items() if level != _evidence.UNSUPPORTED)
            if counts.get(_evidence.UNSUPPORTED):
                chips += _ev_chip(_evidence.UNSUPPORTED, counts[_evidence.UNSUPPORTED])
        if not chips:
            chips = "<span class='ev-none'>no figures or claims to grade</span>"
        if concerns:
            chips += (f"<span class='ev-chip ev-concern' title='Listed at the top of Details'>⚠ "
                      f"<span class='ev-n'>{len(concerns)}</span> to check</span>")
        # The chips have the row to themselves, so they wrap (rarely) in place;
        # the switch sits at the right end of the row below.
        st.markdown(f'<div class="ev-chips"><span class="ev-title">What backs this answer'
                    f'{_ev_help(_EVIDENCE_HELP)}</span>{chips}</div>', unsafe_allow_html=True)
        marks = ledger is not None and bool(ledger.figures)
        studied = has_trace and any(s.name not in _NOT_STUDIES for s in trace.steps)
        if judged or marks or studied:
            with st.container(key=f"evrow_{key}"):
                left, right = st.columns([0.76, 0.24], vertical_alignment="center", gap="small")
                if judged:
                    state = (_robustness.CHANGES if reading.changes else
                             _robustness.SHIFTS if reading.shifts else _robustness.HOLDS)
                    icon, _word = _READING_STATUS[state]
                    left.markdown(f'<div class="ev-reading"><span class="ev-title">Reading check'
                                  f'{_ev_help(_READING_HELP)}</span>'
                                  f'<span class="ev-chip ev-{state}">{icon}</span>'
                                  f'<span>{_ev_reading_line(reading)}</span></div>', unsafe_allow_html=True)
                elif rc_pending:
                    with left:
                        _poll_pending_reading_check(msg, key)
                elif studied:
                    left.markdown(f'<div class="ev-reading"><span class="ev-title">Reading check'
                                  f'{_ev_help(_READING_HELP)}</span>'
                                  f'<span class="ev-none">not run for this answer</span></div>',
                                  unsafe_allow_html=True)
                if marks:
                    right.toggle("Mark figures", key=f"evmark_{key}",
                                 help="Colour each figure in the answer by what backs it; hover over one for "
                                      "its source.")
        with st.expander(_ev_details_label(trace if has_trace else None, ledger), icon=":material/fact_check:"):
            if concerns:
                items = "".join(f"<li>{_ev_code(c)}</li>" for c in concerns)
                st.markdown(f"<div class='ev-concerns'><div class='ev-sub'>Worth checking</div><ul>{items}</ul></div>",
                            unsafe_allow_html=True)
            tabs = []
            if ledger is not None and ledger.claims:
                tabs.append(("Claims", lambda: _ev_claims_html(ledger)))
            if reading is not None and reading.outcomes:
                tabs.append(("Readings", lambda: _ev_readings_html(reading)))
            if has_trace:
                tabs.append(("How it ran", lambda: _ev_steps_html(trace)))
            limits = (list(trace.limits) if has_trace else []) + (
                [_evidence.BLIND_SPOT] if ledger is not None and ledger.claims else []) + (
                [_robustness.BLIND_SPOT] if reading is not None and reading.outcomes else [])
            if limits:
                tabs.append(("Limits", lambda: "<ul class='ev-limits'>"
                             + "".join(f"<li>{html.escape(item)}</li>" for item in limits) + "</ul>"))
            for (_name, body), tab in zip(tabs, st.tabs([name for name, _ in tabs])):
                with tab:
                    st.markdown(body(), unsafe_allow_html=True)

