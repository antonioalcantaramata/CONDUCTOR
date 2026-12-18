"""ui/data_tab.py — Measurements & forecasts viewer, data quality panel, and synthetic data generator."""

from __future__ import annotations

import html
import json
import logging

import httpx
import pandas as pd
import streamlit as st

from agent import config as _cfg
from agent import data_view as _dv
from agent import synthetic_view as _syn_view
from agent import timeline as _tl
from agent.config import HTTP_TIMEOUT
from .evidence_card import _polish
from .state import (
    _api_request,
    _fetch_assumptions,
    _fetch_timeline,
    _ui_busy,
)

def _fetch_series(signature: str, data_source: str, substations: tuple) -> dict | None:
    """One dataset's series. `signature` changes when the loaded data does."""
    try:
        r = httpx.post(f"{_cfg.BASE_URL}/api/data/series", timeout=HTTP_TIMEOUT,
                       json={"data_source": data_source, "substations": list(substations)})
        r.raise_for_status()
        return r.json()
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(show_spinner=False, ttl=300)
def _fetch_quality(signature: str) -> dict | None:
    """The loaded datasets' quality reports. `signature` changes with the data."""
    try:
        r = httpx.get(f"{_cfg.BASE_URL}/api/data/quality", timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        return r.json()
    except Exception:  # noqa: BLE001
        return None


_QUALITY_BADGES = {
    "error": ("issue", "dq-err"),
    "warning": ("check", "dq-warn"),
    "info": ("note", "dq-info"),
}


def _quality_worst(reports: dict) -> str:
    shown = [reports.get(k) for k in ("measurements", "forecasts") if reports.get(k)]
    return min(
        (f["level"] for r in shown for f in r.get("findings") or []),
        key=["error", "warning", "info"].index,
        default="info",
    )


def _follow_measured(subs: tuple) -> None:
    """Switch the voltage-controlled units at `subs` to fixed Q (they then
    follow the measured reactive generation)."""
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            r = client.post(f"{_cfg.BASE_URL}/api/generators/follow_measured", json={"substations": list(subs)})
        st.session_state._dq_note = (("Switched to fixed Q: " + ", ".join(r.json().get("switched") or []))
                                     if r.status_code < 400 else r.json().get("detail", r.text))
    except Exception as exc:  # noqa: BLE001
        st.session_state._dq_note = str(exc)
    _fetch_quality.clear()


def _render_data_quality(signature: str, reports: dict | None = None) -> None:
    """What the loaded data look like — reactive columns, coverage, anything
    implausible. Nothing here changes the data."""
    reports = reports if reports is not None else (_fetch_quality(signature) or {})
    shown = [(label, reports.get(key)) for label, key in (("Measured", "measurements"), ("Forecast", "forecasts"))
             if reports.get(key)]
    if not shown:
        st.caption("No data quality report available.")
        return
    note = st.session_state.pop("_dq_note", None)
    if note:
        st.info(note, icon=":material/check_circle:")
    cols = st.columns(len(shown), gap="medium")
    for col, (label, report) in zip(cols, shown):
        with col, st.container(border=True, key=f"dq_card_{label.lower()}"):
            summary = str(report.get("summary") or "ok")
            st.markdown(
                f"<div class='dq-head'><span class='dq-title'>{html.escape(label)}</span>"
                f"<span class='dq-summary'>{html.escape(summary)}</span></div>",
                unsafe_allow_html=True,
            )
            findings = report.get("findings") or []
            if not findings:
                st.markdown("<div class='dq-row'><span class='dq-pill dq-ok'>ok</span>"
                            "<span class='dq-msg'>No issues found.</span></div>", unsafe_allow_html=True)
            for f in findings:
                pill_text, pill_cls = _QUALITY_BADGES.get(f["level"], ("note", "dq-info"))
                msg = html.escape(str(f.get("message") or ""))
                st.markdown(
                    f"<div class='dq-row'><span class='dq-pill {pill_cls}'>{pill_text}</span>"
                    f"<span class='dq-msg'>{msg}</span></div>",
                    unsafe_allow_html=True,
                )
                if f["code"] == "reactive_at_voltage_units" and label == "Measured":
                    st.button(
                        "Switch these units to follow the data (fixed Q)",
                        key="dq_follow",
                        icon=":material/sync_alt:",
                        help="They then take the measured reactive generation at every tick that has it; "
                             "the substation's median applies where it is missing. Undo in the System tab.",
                        on_click=_follow_measured,
                        args=(tuple(f.get("substations") or ()),),
                    )


# ---------------------------------------------------------------------------
# Synthetic data — how the data are generated, and generating them again
# (logic in agent/synthetic_view.py; data from /api/data/synthetic)
# ---------------------------------------------------------------------------

_SYN_KEYS = {"n_days": "syn_days", "resolution_min": "syn_res", "load_profile": "syn_load",
             "peak_load_factor": "syn_peak", "stress_events": "syn_stress", "generation_profile": "syn_gen",
             "load_error": "syn_lerr", "generation_error": "syn_gerr", "seed": "syn_seed"}
_SYN_PERCENT = {"peak_load_factor", "load_error", "generation_error"}   # edited in %
_SYN_STRESS_HELP = ("On about one day in three, a 2-hour window with 15 % more load and 3 % less generation: "
                    "a stressed hour is likely, a violation is not guaranteed.")
_SYN_SEED_HELP = "The same settings and seed give the same data; another seed, another week of the same kind."


def _seed_synthetic_widgets(settings: dict) -> None:
    """Set the dialog's fields to `settings` (before its widgets are drawn, or from a callback)."""
    for name, key in _SYN_KEYS.items():
        value = settings[name]
        st.session_state[key] = int(round(value * 100)) if name in _SYN_PERCENT else value


def _synthetic_from_widgets() -> dict:
    return {name: (st.session_state.get(key) / 100 if name in _SYN_PERCENT else st.session_state.get(key))
            for name, key in _SYN_KEYS.items()}


@st.cache_data(show_spinner=False, ttl=300)
def _fetch_synthetic_preview(settings_json: str, signature: str) -> dict:
    """The totals the settings would give, beside the data in use. `signature` changes with the data."""
    try:
        r = httpx.post(f"{_cfg.BASE_URL}/api/data/synthetic/preview", timeout=HTTP_TIMEOUT,
                       json={"settings": json.loads(settings_json)})
        if r.status_code >= 400:
            return {"error": r.json().get("detail", r.text)}
        return r.json()
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def _generate_synthetic_data(body: dict) -> bool:
    """POST /api/data/synthetic; a note for the panel, or the reason under `_syn_error`."""
    out = _api_request("post", "/api/data/synthetic", body, error_key="_syn_error")
    if out is None:
        return False
    if out.get("status") == "confirm_required":
        st.session_state._syn_error = out.get("message")
        return False
    st.session_state._syn_note = (f"Generated {out['n_timestamps']:,} ticks, {out['first_timestamp'][:16]} → "
                                  f"{out['last_timestamp'][:16]}, and the forecast. The clock is at "
                                  f"{out['clock'][:16]}.")
    _fetch_series.clear()
    _fetch_quality.clear()
    _fetch_synthetic_preview.clear()
    return True


def _syn_head(text: str) -> None:
    st.markdown(f"<span class='gen-head'>{html.escape(text)}</span>", unsafe_allow_html=True)


@st.dialog("Synthetic data", width="large")
def _synthetic_dialog(data: dict, signature: str) -> None:
    """The generator's settings on the left; the week they give, and Generate, on the right."""
    opts, base = data["options"], data["base"]
    limits = opts.get("limits") or {}
    st.caption("CONDUCTOR generates the measurements and the forecast from the network's own loads and units. "
               "Change how, and look at the week before you generate it.")
    left, right = st.columns([2, 3], gap="large")
    with left:
        _syn_head("Length")
        c_days, c_step = st.columns(2)
        c_days.number_input("Days", min_value=1, max_value=int((limits.get("n_days") or [1, 31])[1]), step=1,
                            key="syn_days")
        c_step.selectbox("Step", opts["resolution_min"], format_func=lambda m: f"{m} min", key="syn_res")
        _syn_head("Load")
        loads = opts["load_profile"]
        st.selectbox("Daily shape", list(loads), format_func=lambda k: _syn_view.title(loads[k]), key="syn_load",
                     help=_syn_view.detail(loads[st.session_state.syn_load]))
        if _syn_view.loads_line(data):
            st.caption(_syn_view.loads_line(data))
        lo, hi = (limits.get("peak_load_factor") or [0.3, 2.0])
        st.slider("Usual daily peak, % of the network's own load", int(lo * 100), int(hi * 100), step=5,
                  key="syn_peak")
        _syn_head("Generation")
        gens = opts["generation_profile"]
        st.selectbox("Units the network does not describe", list(gens), format_func=lambda k: _syn_view.title(gens[k]),
                     key="syn_gen", help=_syn_view.detail(gens[st.session_state.syn_gen]))
        st.caption(_syn_view.units_line(data, st.session_state.syn_gen))
        _syn_head("Forecast error")
        c_load, c_gen = st.columns(2)
        c_load.number_input("Load, %", min_value=0, max_value=int((limits.get("load_error") or [0, 0.5])[1] * 100),
                            step=1, key="syn_lerr")
        c_gen.number_input("Generation, %", min_value=0,
                           max_value=int((limits.get("generation_error") or [0, 1.0])[1] * 100), step=1,
                           key="syn_gerr")
        _syn_head("Variation")
        c_stress, c_seed = st.columns(2, vertical_alignment="bottom")
        c_seed.number_input("Seed", min_value=0, max_value=2**31 - 1, step=1, key="syn_seed", help=_SYN_SEED_HELP)
        c_stress.toggle("Stress windows", key="syn_stress", help=_SYN_STRESS_HELP)
    settings = _synthetic_from_widgets()
    preview = _fetch_synthetic_preview(json.dumps(settings, sort_keys=True), signature)
    with right:
        _syn_head("The measured period, system total")
        if preview.get("error"):
            st.warning(preview["error"])
        else:
            st.plotly_chart(_polish(_syn_view.preview_figure(preview)), width="stretch", theme=None,
                            key="syn_chart", config={"displayModeBar": False})
            peaks = preview.get("peaks") or {}
            diffs = _syn_view.differences(preview["settings"], base)
            st.caption(f"{preview['n_ticks']:,} ticks · peak consumption {peaks.get('consumption', 0):.1f} MW · "
                       f"peak production {peaks.get('production', 0):.1f} MW. "
                       + ("Solid: with these settings; dotted: the data in use." if _syn_view.comparable(preview)
                          else _syn_view.other_period(preview))
                       + "  \n"
                       + (("Differs from what the network loads with: " + "; ".join(diffs) + ".") if diffs
                          else "These are the settings the network loads with."))
        replacing = not data.get("in_use")
        confirmed = st.checkbox("Replace the data in use with these", key="syn_replace") if replacing else True
        st.caption("Generating replaces the measurements and the forecast. The clock keeps its moment when the "
                   "new data have it. Earlier answers are marked as computed on other data, with a Rerun. Kept for "
                   "this network across restarts.")
        error = st.session_state.pop("_syn_error", None)
        if error:
            st.warning(error)
        c_go, c_back, c_cancel = st.columns([1.1, 1.5, 0.8])
        if c_go.button("Generate", type="primary", icon=":material/autorenew:", width="stretch", key="syn_go",
                       disabled=bool(preview.get("error")) or not confirmed):
            with st.spinner("Generating the measurements and the forecast…"):
                done = _generate_synthetic_data({"settings": settings, "replace": replacing})
            if done:
                st.rerun()
            st.rerun(scope="fragment")              # keep the dialog open to show why
        c_back.button("Network's defaults", width="stretch", key="syn_back",
                      disabled=all(settings[k] == base.get(k) for k in settings),
                      on_click=_seed_synthetic_widgets, args=(base,),
                      help="Sets the fields to what the network loads with; Generate applies them.")
        if c_cancel.button("Cancel", width="stretch", key="syn_cancel"):
            st.rerun()


def _render_synthetic_panel(signature: str) -> None:
    """Compact header matching System: data source + right-aligned Change/Generate pill."""
    data = _api_request("get", "/api/data/synthetic", error_key="_syn_panel_error")
    st.session_state.pop("_syn_panel_error", None)
    if not data or not data.get("available"):
        return
    note = st.session_state.pop("_syn_note", None)
    in_use = data.get("in_use")
    with st.container(key="dv_header_row"):
        c_title, c_btn = st.columns([0.80, 0.20], vertical_alignment="center")
        with c_title:
            if in_use:
                subtitle = "your settings" if data.get("custom") else "the network's defaults"
                st.markdown(f"**Synthetic data** · {subtitle}")
            else:
                demo = data.get("measurements_source") == "demo"
                st.markdown("**Measured data in use** · " + ("the demo's own" if demo else "uploaded"))
        with c_btn, st.container(horizontal=True, horizontal_alignment="right", key="dv_syn_btn"):
            st.button(
                "Change…" if in_use else "Generate…",
                icon=":material/tune:",
                width="content",
                key="syn_open",
                disabled=_ui_busy(),
                on_click=lambda: st.session_state.update(_syn_open=True),
            )
    desc = (
        _syn_view.sentence(data.get("summary"))
        if in_use
        else "You can generate synthetic data from the network's own loads and units instead."
    )
    if desc:
        st.markdown(f"<div class='conductor-pane-desc'>{html.escape(desc)}</div>", unsafe_allow_html=True)
    stale = _syn_view.stale_line(data.get("stale") or [])
    if stale:
        c_warn, c_again = st.columns([5, 1.2], vertical_alignment="center")
        c_warn.warning(stale, icon=":material/sync_problem:")
        if c_again.button("Generate again", key="syn_again", width="stretch", disabled=_ui_busy()):
            with st.spinner("Generating the data again…"):
                _generate_synthetic_data({"settings": {}})
            st.rerun()
    error = st.session_state.pop("_syn_error", None)
    if error:
        st.warning(error)
    if note:
        st.success(note, icon=":material/check_circle:")
    if st.session_state.pop("_syn_open", False):
        _seed_synthetic_widgets(data["settings"])
        st.session_state.pop("syn_replace", None)
        _synthetic_dialog(data, signature)


def _render_data_view() -> None:
    timeline = _tl.Timeline.from_payload(_fetch_timeline())
    if not timeline.modes():
        st.warning("No data to show — the backend is not responding.")
        return
    # The names key: a rename relabels the series (the network's identity stays).
    assumptions = _fetch_assumptions() or {}
    signature = "|".join(str(x) for x in (
        st.session_state.get("_network_fingerprint"), assumptions.get("names_key"),
        # The data's own key: data generated again keep their length and range.
        assumptions.get("data_key"),
        timeline.measured_source, timeline.forecast_source,
        len(timeline.measured), timeline.measured[:1], timeline.measured[-1:],
        len(timeline.forecast), timeline.forecast[:1], timeline.forecast[-1:]))
    _render_synthetic_panel(signature)

    quality_reports = _fetch_quality(signature) or {}
    worst_q = _quality_worst(quality_reports)
    quality_label = "Data quality" + {"error": " · issues", "warning": " · check"}.get(worst_q, "")

    st.session_state.setdefault("dv_pane", "series")
    pane = st.segmented_control(
        "Data view",
        ["series", "table", "quality"],
        key="dv_pane",
        label_visibility="collapsed",
        format_func={"series": "Time series", "table": "Table", "quality": quality_label}.get,
        selection_mode="single",
    ) or "series"

    if pane == "quality":
        _render_data_quality(signature, quality_reports)
        return

    datasets = [d for d, ticks in (("Measured", timeline.measured), ("Forecast", timeline.forecast)) if ticks]
    if len(datasets) == 2:
        datasets.append("Both")
    base = _fetch_series(signature, "measurements" if timeline.measured else "forecasts", ())
    names = (base or {}).get("available_substations") or []

    with st.container(key="dv_controls"):
        c_ds, c_items, c_qty = st.columns([2.3, 3.9, 2.8], vertical_alignment="top", gap="medium")
        if st.session_state.get("dv_dataset") not in datasets:
            st.session_state.dv_dataset = datasets[-1]
        choice = c_ds.segmented_control(
            "Dataset", datasets, key="dv_dataset", required=True, width="stretch",
        )
        renamed = (base or {}).get("renamed") or {}
        picked = c_items.multiselect(
            "Substations",
            names,
            key="dv_items",
            placeholder="System total",
            format_func=lambda n: _dv.label(n, renamed),
            help="Leave empty for the system total. A renamed bus shows its name now, "
                 "with the name its data are filed under.",
        )
        offered = _dv.quantities(base)
        if st.session_state.get("dv_quantity") not in offered:
            st.session_state.dv_quantity = "consumption"
        if len(offered) > len(_dv.QUANTITIES):
            quantity = c_qty.selectbox("Quantity", list(offered), format_func=offered.get, key="dv_quantity")
        else:
            quantity = c_qty.segmented_control(
                "Quantity", list(offered), format_func=offered.get,
                required=True, key="dv_quantity", width="stretch",
            )
    items = list(picked) or [_dv.TOTAL]

    subs = tuple(sorted(picked))
    series = {
        "measured": (_fetch_series(signature, "measurements", subs)
                     if choice in ("Measured", "Both") and timeline.measured else None),
        "forecast": (_fetch_series(signature, "forecasts", subs)
                     if choice in ("Forecast", "Both") and timeline.forecast else None),
    }

    if pane == "table":
        columns = {}
        unit = _dv.unit(quantity)
        single_item = len(items) == 1
        for dataset, payload in series.items():
            for item in items:
                ys = _dv.values(payload, item, quantity)
                if ys:
                    col_name = (
                        f"{dataset.capitalize()} ({unit})"
                        if single_item
                        else f"{_dv.label(item, renamed)} · {dataset} ({unit})"
                    )
                    columns[col_name] = pd.Series(ys, index=payload["timestamps"])
        if not columns:
            st.caption("Nothing to show for this selection.")
            return
        frame = pd.DataFrame(columns)
        frame.index = [str(ts)[:16] for ts in frame.index]
        frame.index.name = "Timestamp"
        col_cfg = {
            "_index": st.column_config.TextColumn("Timestamp", width="medium"),
            **{
                col: st.column_config.NumberColumn(col, format="%.2f", width="small")
                for col in frame.columns
            },
        }
        narrow_table = len(frame.columns) <= 3
        if narrow_table:
            c_tbl, c_sum = st.columns([0.62, 0.38], gap="large")
            with c_tbl:
                st.dataframe(frame, width="stretch", height=420, column_config=col_cfg)
            with c_sum, st.container(border=True, key="dv_table_summary"):
                title_sub = _dv.label(items[0], renamed) if single_item else f"{len(items)} substations"
                st.markdown(
                    f"<div class='dq-head'><span class='dq-title'>Summary</span>"
                    f"<span class='dq-summary'>{html.escape(title_sub)} · {len(frame):,} rows</span></div>",
                    unsafe_allow_html=True,
                )
                for col_name in frame.columns:
                    s = frame[col_name].dropna()
                    if s.empty:
                        continue
                    st.markdown(
                        f"<div class='dv-stat-block'>"
                        f"<div class='sem-label'>{html.escape(col_name)}</div>"
                        f"<div class='dv-stat-row'>"
                        f"<span><b>Min</b> {s.min():.2f}</span>"
                        f"<span><b>Mean</b> {s.mean():.2f}</span>"
                        f"<span><b>Max</b> {s.max():.2f}</span>"
                        f"</div>"
                        f"<div class='sem-how'>{len(s):,} non-empty ticks</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                st.download_button(
                    "Download CSV",
                    data=frame.to_csv().encode("utf-8"),
                    file_name=f"conductor_{quantity}.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    key="dv_table_csv",
                    width="stretch",
                )
        else:
            st.dataframe(frame, width="stretch", height=440, column_config=col_cfg)
        return

    view = st.session_state.get("op_view") or {}
    st.plotly_chart(_polish(_dv.figure(series, items, quantity, marker=view.get("ts"), renamed=renamed)),
                    width="stretch", theme=None, key="dv_chart")

    cards: list[tuple[str, str, str]] = []
    for label, payload, ticks in (("Measured", series["measured"], timeline.measured),
                                  ("Forecast", series["forecast"], timeline.forecast)):
        if payload:
            res = _tl.resolution(ticks) or "—"
            span = f"{ticks[0][5:16]} → {ticks[-1][5:16]}"
            detail = (
                f"{len(ticks):,} ticks · {res} · {payload.get('source') or '—'}"
                + (f" · every {payload['stride']}th" if payload.get("stride", 1) > 1 else "")
            )
            cards.append((label, span, detail))
    if choice == "Both":
        for item in items:
            err = _dv.forecast_error(series["measured"], series["forecast"], item, quantity)
            if err:
                headline_val = (
                    f"MAPE {err['mape_pct']:.1f} %"
                    if err["mape_pct"] is not None
                    else f"MAE {err['mae']:.2f} {_dv.unit(quantity)}"
                )
                prefix = f"{_dv.label(item, renamed)} · " if len(items) > 1 else ""
                detail = (
                    f"{prefix}bias {err['bias']:+.2f} {_dv.unit(quantity)} · "
                    f"MAE {err['mae']:.2f} {_dv.unit(quantity)} · {err['n']} overlap ticks"
                )
                cards.append(("Forecast error", headline_val, detail))
    if cards:
        with st.container(key="dv_meta_cards"):
            for col, (lbl, val, detail) in zip(st.columns(len(cards), gap="small"), cards):
                col.markdown(
                    f"<div class='sem-label'>{html.escape(lbl)}</div>"
                    f"<div class='dv-meta-val'>{html.escape(val)}</div>"
                    f"<div class='sem-how'>{html.escape(detail)}</div>",
                    unsafe_allow_html=True,
                )



@st.fragment
def _data_tab_fragment() -> None:
    try:
        _render_data_view()
    except Exception:  # noqa: BLE001 — the viewer must never take the page down
        logging.getLogger(__name__).warning("Data view failed.", exc_info=True)
        st.caption("⚠️ The data view could not be drawn.")


