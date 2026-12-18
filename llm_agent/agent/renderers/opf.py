"""renderers/opf.py — OPF dispatch, corrective options, KPIs, and flexibility over time."""

from __future__ import annotations

import math
import re

import plotly.graph_objects as go

from ..config import grid_limits
from .theme import (
    CHART_THEME,
    OPTION_COLOURS,
    OPTION_PATTERNS,
    UNIT_COLOURS,
    _C,
    _PRICE_SOURCES,
    _TIME_AXIS,
    _WIDE_LEGEND,
    _empty_figure,
    _float_or_none,
    _hhmm,
    _plain_table,
    _safe_labels,
    _table_height,
    _tag,
    _times,
    _window_hours,
)

# 4.3 — Generator dispatch
# ---------------------------------------------------------------------------


def _render_post_opf_voltages(result: dict) -> go.Figure | None:
    """Scatter chart of post-OPF bus voltages with upper/lower limit lines."""
    bus_voltages = result.get("bus_voltages_post_opf")
    if not bus_voltages:
        return None

    bus_names = _safe_labels([bv.get("bus_name") or str(bv.get("bus", "")) for bv in bus_voltages], "Bus")
    vm_pu = [bv["vm_pu"] for bv in bus_voltages]
    vm_lower = result.get("opf_vm_lower_used", grid_limits().vm_lower)
    vm_upper = result.get("opf_vm_upper_used", grid_limits().vm_upper)

    # Dots are red when outside the OPF bounds (should not happen, but surface if so)
    colors = [
        _C.VIOLATION if (v < vm_lower - 1e-4 or v > vm_upper + 1e-4) else _C.PRIMARY
        for v in vm_pu
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=bus_names,
            y=vm_pu,
            mode="markers",
            marker={"color": colors, "size": 9},
            name="Vm post-OPF (p.u.)",
        )
    )
    fig.add_hline(
        y=vm_upper, line_dash="dash", line_color=_C.VIOLATION,
        annotation_text=f"Upper {vm_upper} p.u.", annotation_position="top right",
    )
    fig.add_hline(
        y=vm_lower, line_dash="dash", line_color=_C.VIOLATION,
        annotation_text=f"Lower {vm_lower} p.u.", annotation_position="bottom right",
    )
    y_pad = 0.02
    y_lo = min(vm_lower - y_pad, min(vm_pu) - y_pad)
    y_hi = max(vm_upper + y_pad, max(vm_pu) + y_pad)
    timestamp = result.get("timestamp", "")
    fig.update_layout(
        title="Post-OPF Bus Voltages (p.u.)" + (f" — {timestamp}" if timestamp else ""),
        xaxis={"title": "Bus", "tickangle": 45},
        yaxis={"title": "Voltage (p.u.)", "range": [y_lo, y_hi]},
        **CHART_THEME,
    )
    return fig


def _render_options(result: dict) -> list[go.Figure]:
    """optimize_flexibility(options=true): the options side by side — a
    copyable table of the same figures for every option, then the change each
    asks of every unit (active power; reactive power when any option moves it).
    No option is highlighted: the operator chooses."""
    when = str(result.get("timestamp") or "")[:16]
    if result.get("status") == "no_action_needed":
        return [_empty_figure(f"No corrective action needed at {when}: the schedule meets every limit", _C.OK)]
    options = [o for o in result.get("options") or [] if isinstance(o, dict)]
    if not options:
        return [_empty_figure("No corrective options were found")]

    def num(v, fmt):
        return format(v, fmt) if isinstance(v, (int, float)) and not isinstance(v, bool) else "—"

    headers = ["Option", "What it does", "Units called", "MW moved", "Mvar moved", "Import MW",
               "Cost €/h", "Above cheapest €/h", "Lowest V p.u.", "Highest loading %", "Power flow"]

    def checked(o):
        """The independent AC power flow with the option's dispatch applied."""
        check = o.get("power_flow_check") or {}
        if not check:
            return "—"
        if check.get("confirmed"):
            return "✓ confirmed"
        first = (check.get("violations") or ["not confirmed"])[0]
        return "✗ " + (first if len(first) <= 40 else first[:39] + "…")
    def name(o):
        also = " and ".join(o.get("also") or [])
        return o.get("label", o.get("id")) + (f" (also {also})" if also else "")

    rows = [[name(o), o.get("how", ""), str(o.get("n_units_called", "—")),
             num(o.get("moved_mw"), ".2f"), num(o.get("moved_mvar"), ".2f"), num(o.get("import_mw"), ".1f"),
             num(o.get("cost_eur_per_h"), ".2f"), num(o.get("above_cheapest_eur_per_h"), "+.2f"),
             num(o.get("min_vm_pu"), ".3f"), num(o.get("max_loading_pct"), ".1f"), checked(o)] for o in options]
    widths = [1.2, 2.8, 0.8, 0.8, 0.8, 0.8, 0.8, 1.0, 0.9, 1.0, 1.1]
    if any(o.get("load_reduction_mw") for o in options):
        # Load reduced (demand response and relief): beside the units called.
        headers.insert(3, "Load reduced MW")
        widths.insert(3, 0.8)
        for row, o in zip(rows, options):
            row.insert(3, num(o.get("load_reduction_mw") or 0.0, ".2f"))
    sources = [_PRICE_SOURCES.get(k, k) for k in (result.get("costs") or {}).get("prices_from") or {}]
    kept = list(result.get("held_units") or {})
    after = f" after the outage of {result['outage']['element']}" if (result.get("outage") or {}).get("element") else ""
    held = (f" with {', '.join(kept)} at {'its' if len(kept) == 1 else 'their'} schedule" if kept else "")
    caps = result.get("branch_limits") or {}
    if caps:
        held += (" and " if held else " with ") + ", ".join(f"{_tag(n)} at most {p:g} %" for n, p in caps.items())
    study = result.get("n1_study") or {}
    # The cheapest option against the relaxation's bound (backend relaxation.py).
    bound = result.get("optimality") or {}
    bound_note = ""
    if bound.get("lower_bound_eur_per_h") is not None:
        bound_note = (f" · no dispatch costs less than {bound['lower_bound_eur_per_h']:.2f} €/h"
                      + (": the cheapest is the best possible" if bound.get("best_possible")
                         else f", none saves more than {bound['gap_eur_per_h']:.2f} €/h on the cheapest"))
    table = go.Figure(go.Table(
        columnwidth=widths,
        header={"values": [f"<b>{h}</b>" for h in headers], "fill_color": "#eef1f7", "align": "left",
                "font": {"size": 12}},
        cells={"values": [list(col) for col in zip(*rows)], "align": "left", "height": 26, "font": {"size": 12}},
    ))
    table.update_layout(
        title=((f"Near-optimal alternatives{after} at {when}<br><sup>Each meets every limit{held} and costs at most "
                f"{result.get('budget_eur_per_h', 0):.2f} €/h ({result.get('near_optimal_pct', 0):g} % above the "
                f"cheapest) · prices from {', '.join(sources) or 'the cost table'}{bound_note}</sup>")
               if result.get("set") == "near_optimal" else
               (f"Options for N-1 security{after} at {when}<br><sup>{len(study.get('outages_studied') or [])} critical "
                f"outage(s) studied ({' and '.join(study.get('modes') or [])}) · each meets every limit{held} with "
                f"everything in service · prices from {', '.join(sources) or 'the cost table'}{bound_note}</sup>")
               if result.get("set") == "n1" else
               (f"Last resort{after} at {when}: options that also reduce load<br><sup>Redispatching the units alone "
                f"cannot clear the violations · demand response first, load relief only beyond it · each meets "
                f"every limit{held} · prices from {', '.join(sources) or 'the cost table'}{bound_note}</sup>")
               if result.get("set") == "last_resort" else
               (f"Corrective options{after} at {when}<br><sup>Each meets every limit{held} · cost of the action, "
                f"prices from {', '.join(sources) or 'the cost table'}{bound_note}</sup>")),
        height=_table_height(headers, rows, widths), **{**CHART_THEME, "margin": {"l": 10, "r": 10, "t": 70, "b": 10}})
    figures = [table]
    if result.get("set") == "n1":
        figures += _n1_tables(options, study, when)
    figures += _load_reduction_tables(options, when)
    if result.get("switching"):
        figures.append(_switching_table(result["switching"], when))

    for key, unit, title, threshold in (("dp_mw", "MW", "Change in active power by option", 0.01),
                                        ("dq_mvar", "Mvar", "Change in reactive power by option", 0.05)):
        units = []
        for o in options:
            for row in o.get("dispatch") or []:
                if abs(row.get(key) or 0.0) >= threshold and row.get("unit") not in units:
                    units.append(row.get("unit"))
        if not units:
            continue
        fig = go.Figure()
        for o in options:
            by_unit = {row.get("unit"): row.get(key) or 0.0 for row in o.get("dispatch") or []}
            fig.add_trace(go.Bar(
                name=o.get("label", o.get("id")), y=_safe_labels(units, "Unit"),
                x=[by_unit.get(u, 0.0) for u in units], orientation="h",
                marker={"color": OPTION_COLOURS.get(o.get("id"), _C.NEUTRAL), "cornerradius": 4,
                        **({"pattern": {"shape": OPTION_PATTERNS[o.get("id")], "fgcolor": "white", "size": 6}}
                           if o.get("id") in OPTION_PATTERNS else {})},
                hovertemplate="%{y}: %{x:+.2f} " + unit + "<extra>" + str(o.get("label", "")) + "</extra>"))
        fig.update_layout(**CHART_THEME, barmode="group", bargap=0.35, bargroupgap=0.08,
                          title=f"{title} ({unit}) — {when}", xaxis_title="", yaxis_title="",
                          height=max(260, 26 * len(units) * max(1, len(options)) + 160),
                          legend={"orientation": "h", "y": -0.12, "x": 0, "entrywidth": 150,
                                  "entrywidthmode": "pixels"})
        fig.add_vline(x=0, line={"color": _C.INK, "width": 1})
        figures.append(fig)
    # Last: the app shows charts two to a row, and the two power charts pair best.
    if result.get("near_optimal_ranges"):
        figures.append(_ranges_chart(result, when))
    return figures


def _load_reduction_tables(options: list[dict], when: str) -> list[go.Figure]:
    """Which loads an option reduces, and by how much — instructions to
    customers (demand response) or involuntary relief."""
    rows = [[o.get("label", o.get("id")), a.get("load", ""), a.get("bus") or "—",
             f"{a.get('demand_response_mw', 0):.2f}", f"{a.get('load_relief_mw', 0):.2f}"]
            for o in options for a in o.get("load_actions") or []]
    if not rows:
        return []
    return [_plain_table(["Option", "Load", "Bus", "Demand response MW", "Load relief MW"], rows,
                         [1.4, 0.9, 0.9, 1.1, 1.0],
                         f"Load reductions at {when}<br><sup>Demand response: the share of a load reduced on "
                         "request, at its price · load relief: involuntary, the last resort (cost table, per load)"
                         "</sup>")]


def _switching_table(candidates: list[dict], when: str, after: str = "") -> go.Figure:
    rows = [["Open " + c.get("open", ""), "✓ clears every violation" if c.get("clears_all") else
             f"relieves {c.get('relieves_pct', 0)} %", "; ".join(c.get("remaining") or []) or "—"]
            for c in candidates]
    return _plain_table(["Switching", "Power flow", "Still out of limits"], rows, [1.6, 1.2, 2.6],
                        f"Switching that may help{after} at {when}<br><sup>Single openings an AC power flow found to "
                        "clear or relieve the violations · a screen, not an optimisation: check protection and "
                        "supply before switching</sup>")


def _ranges_chart(result: dict, when: str) -> go.Figure:
    """Each unit's range within the near-optimal margin, with where the
    cheapest puts it and its schedule: what is fixed and what is free."""
    ranges = result.get("near_optimal_ranges") or []
    units = [r["unit"] for r in ranges]
    fig = go.Figure()
    for r in ranges:
        fig.add_trace(go.Scatter(x=[r["min_mw"], r["max_mw"]], y=[r["unit"], r["unit"]], mode="lines",
                                 line={"color": _C.PRIMARY, "width": 10}, showlegend=False,
                                 hovertemplate=f"{r['unit']}: {r['min_mw']:.1f}–{r['max_mw']:.1f} MW<extra></extra>"))
    fig.add_trace(go.Scatter(x=[r["schedule_mw"] for r in ranges], y=units, mode="markers", name="Schedule",
                             marker={"color": "white", "size": 10, "line": {"color": _C.INK, "width": 2}},
                             hovertemplate="%{y} scheduled: %{x:.1f} MW<extra></extra>"))
    fig.add_trace(go.Scatter(x=[r["cheapest_mw"] for r in ranges], y=units, mode="markers", name="Cheapest",
                             marker={"color": OPTION_COLOURS["cheapest"], "size": 11, "symbol": "diamond",
                                     "line": {"color": "white", "width": 2}},
                             hovertemplate="%{y} in the cheapest: %{x:.1f} MW<extra></extra>"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="Range within the margin",
                             line={"color": _C.PRIMARY, "width": 10}))
    fig.update_layout(**CHART_THEME, title=(f"What each unit can do within {result.get('near_optimal_pct', 0):g} % "
                                            f"of the cheapest — {when}"),
                      xaxis_title="Active power (MW)", yaxis_title="", height=max(240, 46 * len(units) + 150),
                      legend={**_WIDE_LEGEND, "y": -0.3},
                      yaxis={"categoryorder": "array", "categoryarray": units, "autorange": "reversed"})
    return fig


def _n1_tables(options: list[dict], study: dict, when: str) -> list[go.Figure]:
    """An N-1 set: each option's N-1 screen and what its study secured, then
    the corrective plan of a corrective option — what to do after each outage."""
    def table(headers, rows, widths, title, row_height=None):
        return _plain_table(headers, rows, widths, title)

    studied = study.get("outages_studied") or []
    figures, rows = [], []
    for o in options:
        n1 = o.get("n1") or {}
        screen = n1.get("screen") or {}
        if not screen:
            continue
        found = (f"{screen.get('outages_with_violations', '—')} of {screen.get('outages_tested', '—')}"
                 + (" before its action" if n1.get("screen_is") else ""))
        if "secured" in n1:
            secured = f"{n1['secured']} of {len(n1.get('studied') or studied)}"
            missing = ", ".join(_tag(x.get("outage")) for x in n1.get("not_secured") or []) or "none"
        else:
            secured, missing = "not studied", "—"
        cost = o.get("cost_eur_per_h")
        gap = o.get("above_cheapest_eur_per_h")
        rows.append([o.get("label", o.get("id")), found, str(screen.get("violations", "—")), secured, missing,
                     f"{cost:.2f}" if isinstance(cost, (int, float)) else "—",
                     f"{gap:+.2f}" if isinstance(gap, (int, float)) else "—"])
    if rows:
        band = study.get("post_outage_band_pu") or []
        limits = (f"after an outage up to {study.get('emergency_loading_pct', 100):g} % of rating"
                  + (f", voltages {band[0]:g}–{band[1]:g} p.u." if len(band) == 2 else ""))
        figures.append(table(
            ["Option", "Outages with violations", "Violations", "Studied outages secured", "Not secured",
             "Cost €/h", "Above cheapest €/h"], rows, [1.4, 1.3, 0.8, 1.1, 1.3, 0.8, 1.0],
            f"N-1 screen of each option at {when}<br><sup>Every line and transformer out in turn; {limits} · "
            "a corrective option is screened before its action</sup>", 28))
    for o in options:
        plan = (o.get("n1") or {}).get("corrective_plan") or []
        if not plan:
            continue
        units = sorted({str(a.get("unit")) for p in plan for a in p.get("actions") or []},
                       key=lambda u: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", u)])

        def cell(p, unit):
            a = next((a for a in p.get("actions") or [] if a.get("unit") == unit), None)
            if a is None:
                return "—"
            parts = [f"{a['dp_mw']:+.2f} MW"] if abs(a.get("dp_mw") or 0.0) >= 0.005 else []
            if "setpoint_vm_pu_after" in a:
                parts.append(f"V {a['setpoint_vm_pu_before']:.3f}→{a['setpoint_vm_pu_after']:.3f}")
            return ", ".join(parts) or "—"

        def outcome(p):
            if p.get("no_action_needed"):
                return "✓ no action needed"
            if p.get("checked_by_power_flow"):
                return "✓ confirmed"
            first = (p.get("after_action") or ["not confirmed"])[0]
            return "✗ " + (first if len(first) <= 40 else first[:39] + "…")

        def loads(p):
            parts = []
            for a in p.get("loads") or []:
                where = a.get("bus") or a.get("load")
                bits = ([f"−{a['demand_response_mw']:.2f} DR"] if a.get("demand_response_mw") else []) + (
                    [f"−{a['load_relief_mw']:.2f} relief"] if a.get("load_relief_mw") else [])
                parts.append(f"{where} {', '.join(bits)}")
            return "; ".join(parts) or "—"
        with_loads = any(p.get("loads") for p in plan)
        rows = [[p.get("outage", "")] + [cell(p, u) for u in units] + ([loads(p)] if with_loads else [])
                + [outcome(p)] for p in plan]
        reach = study.get("reach_pct")
        figures.append(table(
            ["After the outage of"] + units + (["Load reduced (MW)"] if with_loads else []) + ["Power flow"], rows,
            [1.6] + [1.0] * len(units) + ([2.0] if with_loads else []) + [1.4],
            f"Corrective plan of {o.get('label', o.get('id'))} at {when}<br><sup>What to do after each studied "
            f"outage: active power change{f' (at most {reach:g} % of capacity)' if reach else ''}, voltage "
            f"set-points{', load reduced when moving the units is not enough' if with_loads else ''} · each "
            "checked by a power flow without the outaged branch</sup>",
            48 if any("V " in c for r in rows for c in r[1:-1]) else 28))
    # What else might help where an outage could not be secured: switching.
    rows = [[o.get("label", o.get("id")), x.get("outage", ""), "; ".join((x.get("remaining") or [])[:2]),
             "; ".join(("open " + c["open"] + (" ✓ clears all" if c.get("clears_all") else
                                               f" (−{c.get('relieves_pct', 0)} %)")) for c in x.get("switching") or [])]
            for o in options for x in (o.get("n1") or {}).get("not_secured") or [] if x.get("switching")]
    if rows:
        figures.append(table(["Option", "Outage not secured", "Still out of limits", "Switching that helps"], rows,
                             [1.2, 1.5, 2.2, 2.4],
                             f"Outages the dispatch cannot secure — switching that may help, at {when}<br><sup>Single "
                             "openings after the outage, each checked by an AC power flow · a screen: check "
                             "protection and supply before switching</sup>", 40))
    return figures


def render_dispatch(result: dict) -> list[go.Figure]:
    """
    Grouped bar chart for optimize_flexibility / optimize_contingency results.

    Returns a list of figures:
      - Always contains the dispatch bar chart as the first element.
      - Appends a bus-voltage scatter chart when ``bus_voltages_post_opf``
        is present in the result (Issue 1).

    The dispatch chart shows two bars per element normally, or three bars
    when ``dispatch_pre_disable`` is present (Issue 3):
      1. Light grey — P before generators were disabled.
      2. Grey       — P_base (operating point OPF departs from).
      3. Green/orange — P_new (OPF result).
    """
    if result.get("mode") == "options" and result.get("feasible") is not False:
        return _render_options(result)
    # Any failed solve, not just the one spelled "infeasible": an iteration
    # limit or a capped solve that cannot meet its cap used to fall through to
    # "No dispatch data — run the optimizer first".
    if result.get("status") == "infeasible" or result.get("feasible") is False:
        reason = result.get("message") or "violations cannot be resolved by local flexibility"
        if str(reason).strip().rstrip(".").lower() == "infeasible":
            reason = "violations cannot be resolved by local flexibility"
        figures = [_empty_figure(f"❌ Optimizer did not find a usable dispatch — {reason}", color=_C.VIOLATION)]
        # Beyond redispatch: what reducing load — and switching — would take.
        rescue = result.get("last_resort") or {}
        if rescue.get("options"):
            figures += _render_options({**rescue, "timestamp": result.get("timestamp"),
                                        "outage": result.get("outage")})
        elif rescue.get("switching"):
            figures.append(_switching_table(rescue["switching"], str(result.get("timestamp") or "")[:16]))
        return figures

    resources = result.get("activated_resources", [])
    dispatch_pre_disable = result.get("dispatch_pre_disable")  # dict or None

    if not resources and not dispatch_pre_disable:
        robust_status = str(result.get("status", "")).lower()
        stop_reason = str(result.get("robust_loop_stop_reason", "")).lower()
        if robust_status == "already_secure" or stop_reason == "target_reached":
            return [_empty_figure("No redispatch required — the current operating point already meets the robust target")]
        return [_empty_figure("No dispatch data — run the optimizer first")]

    # Build a unified element ordering: pre-disable keys first (preserves disabled gens),
    # then any additional elements from the OPF result.
    resource_map = {r.get("element", str(i)): r for i, r in enumerate(resources)}
    if dispatch_pre_disable:
        all_elements = list(
            dict.fromkeys(
                list(dispatch_pre_disable.keys())
                + [r.get("element", "") for r in resources]
            )
        )
    else:
        all_elements = [r.get("element", "") for r in resources]
    all_elements = _safe_labels(all_elements, "Gen")

    pg_base = [resource_map[e]["Pg_base"] if e in resource_map else None for e in all_elements]
    pg_new = [resource_map[e]["Pg_new"] if e in resource_map else None for e in all_elements]

    pg_new_colors = [
        (_C.OK if (n >= b) else _C.WARN) if (n is not None and b is not None) else _C.NEUTRAL
        for n, b in zip(pg_new, pg_base)
    ]

    pg_up = [resource_map[e].get("Pg_up", 0.0) if e in resource_map else 0.0 for e in all_elements]
    pg_down = [-abs(resource_map[e].get("Pg_down", 0.0)) if e in resource_map else 0.0 for e in all_elements]

    qg_new  = [resource_map[e].get("Qg_new")  if e in resource_map else None for e in all_elements]
    has_q   = any(v is not None for v in qg_new)

    fig = go.Figure()

    # --- Optional pre-disable bar (Issue 3) ---
    if dispatch_pre_disable:
        pg_pre = [dispatch_pre_disable.get(e) for e in all_elements]
        fig.add_trace(
            go.Bar(
                name="P pre-disable (MW)",
                x=all_elements,
                y=pg_pre,
                marker_color=_C.NEUTRAL,
                opacity=0.9,
            )
        )

    fig.add_trace(
        go.Bar(
            name="P_base (MW)",
            x=all_elements,
            y=pg_base,
            marker_color=_C.NEUTRAL,
            opacity=0.7,
        )
    )
    fig.add_trace(
        go.Bar(
            name="P_new (MW)",
            x=all_elements,
            y=pg_new,
            marker_color=pg_new_colors,
        )
    )
    fig.add_trace(
        go.Bar(
            name="Pg_up headroom",
            x=all_elements,
            y=pg_up,
            marker_color="lightgreen",
            opacity=0.4,
            visible="legendonly",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Pg_down headroom",
            x=all_elements,
            y=pg_down,
            marker_color="lightsalmon",
            opacity=0.4,
            visible="legendonly",
        )
    )

    # --- Reactive power traces (hidden by default, revealed via toggle button) ---
    if has_q:
        qg_new_colors_q = [
            "teal" if (v is not None and v >= 0) else _C.WARN
            for v in qg_new
        ]
        fig.add_trace(
            go.Bar(
                name="Q_new (MVAR)",
                x=all_elements,
                y=qg_new,
                marker_color=qg_new_colors_q,
                visible=False,
            )
        )

    status_label = result.get("status", "")
    title = "Generator Dispatch — Base vs Optimized (MW)"
    if dispatch_pre_disable:
        disabled_list = [e for e in dispatch_pre_disable if e not in resource_map]
        if disabled_list:
            title += f"<br><sup>Disabled: {', '.join(disabled_list)}</sup>"
    if status_label:
        title += f"<br><sup>Status: {status_label}</sup>"

    fig.update_layout(
        title=title,
        barmode="group",
        xaxis={"title": "Substation / Generator", "tickangle": 45},
        yaxis={"title": "Power (MW)"},
        **CHART_THEME,
    )

    # Toggle buttons — only shown when Q data is available
    if has_q:
        # P traces: (P_pre +) P_base, P_new, Pg_up, Pg_down  → 4 or 5 traces
        # Q traces: Q_new only                                → 1 trace
        n_p = 5 if dispatch_pre_disable else 4
        p_vis: list = (
            [True, True, True, "legendonly", "legendonly"]
            if dispatch_pre_disable
            else [True, True, "legendonly", "legendonly"]
        ) + [False]
        q_vis: list = [False] * n_p + [True]
        fig.update_layout(
            updatemenus=[dict(
                type="buttons",
                direction="right",
                active=0,
                x=0.0,
                xanchor="left",
                y=-0.22,
                yanchor="top",
                showactive=True,
                buttons=[
                    dict(
                        label="Active Power (P)",
                        method="update",
                        args=[{"visible": p_vis}, {"yaxis.title.text": "Power (MW)"}],
                    ),
                    dict(
                        label="Reactive Power (Q)",
                        method="update",
                        args=[{"visible": q_vis}, {"yaxis.title.text": "Power (MVAR)"}],
                    ),
                ],
            )],
            margin={"l": 40, "r": 20, "t": 50, "b": 120},
        )

    row1: list[go.Figure] = [fig]
    voltage_fig = _render_post_opf_voltages(result)
    if voltage_fig is not None:
        row1.append(voltage_fig)

    figs = row1  # kept for reference; actual return is row-structured below
    delta_row: list[go.Figure] = []

    # --- Delta plots ----------------------------------------------------------
    # ΔP per generator
    delta_p_elems = [e for e in all_elements if e in resource_map]
    delta_p = [
        round(float(resource_map[e].get("Pg_new", 0) or 0) - float(resource_map[e].get("Pg_base", 0) or 0), 6)
        for e in delta_p_elems
    ]
    if any(abs(v) > 1e-6 for v in delta_p):
        dp_colors = [_C.OK if v >= 0 else _C.WARN for v in delta_p]
        fig_dp = go.Figure(go.Bar(
            x=delta_p_elems, y=delta_p,
            marker_color=dp_colors,
            text=[f"{v:+.4f}" if abs(v) > 1e-5 else "" for v in delta_p],
            textposition="outside",
        ))
        fig_dp.add_hline(y=0, line_color=_C.INK, line_width=0.8)
        fig_dp.update_layout(
            title="ΔP — Active Power Change (MW)",
            xaxis={"title": "Generator", "tickangle": 45},
            yaxis={"title": "ΔP (MW)"},
            **CHART_THEME,
        )
        delta_row.append(fig_dp)

    # ΔQ per generator
    delta_q_elems = [
        e for e in all_elements
        if e in resource_map
        and resource_map[e].get("Qg_new") is not None
        and resource_map[e].get("Qg_base") is not None
    ]
    delta_q = [
        round(float(resource_map[e].get("Qg_new", 0) or 0) - float(resource_map[e].get("Qg_base", 0) or 0), 6)
        for e in delta_q_elems
    ]
    if any(abs(v) > 1e-6 for v in delta_q):
        dq_colors = [_C.OK if v >= 0 else _C.VIOLATION for v in delta_q]
        fig_dq = go.Figure(go.Bar(
            x=delta_q_elems, y=delta_q,
            marker_color=dq_colors,
            text=[f"{v:+.4f}" if abs(v) > 1e-5 else "" for v in delta_q],
            textposition="outside",
        ))
        fig_dq.add_hline(y=0, line_color=_C.INK, line_width=0.8)
        fig_dq.update_layout(
            title="ΔQ — Reactive Power Change (MVAr)",
            xaxis={"title": "Generator", "tickangle": 45},
            yaxis={"title": "ΔQ (MVAr)"},
            **CHART_THEME,
        )
        delta_row.append(fig_dq)

    # ΔV per bus (post-OPF voltage minus pre-OPF base voltage from result)
    bus_voltages = result.get("bus_voltages_post_opf", [])
    base_voltages = result.get("bus_voltages_base", [])   # present if backend adds it
    if not base_voltages and bus_voltages:
        # Fallback: approximate base from resources Qg_base context isn't available,
        # so only render ΔV when an explicit base is provided.
        base_voltages = []
    if bus_voltages and base_voltages:
        base_map = {bv.get("bus_name", str(bv.get("bus", ""))): float(bv["vm_pu"]) for bv in base_voltages}
        dv_names, dv_vals, dv_colors = [], [], []
        for bv in bus_voltages:
            bname = bv.get("bus_name", str(bv.get("bus", "")))
            if bname in base_map:
                dv = round(float(bv["vm_pu"]) - base_map[bname], 6)
                dv_names.append(bname)
                dv_vals.append(dv)
                dv_colors.append(_C.VIOLATION if dv > 0 else _C.PRIMARY)
        if dv_names and any(abs(v) > 1e-5 for v in dv_vals):
            fig_dv = go.Figure(go.Bar(
                x=dv_names, y=dv_vals,
                marker_color=dv_colors,
                text=[f"{v:+.5f}" if abs(v) > 1e-5 else "" for v in dv_vals],
                textposition="outside",
            ))
            fig_dv.add_hline(y=0, line_color=_C.INK, line_width=0.8)
            fig_dv.update_layout(
                title="ΔV — Bus Voltage Change (p.u.)",
                xaxis={"title": "Bus", "tickangle": 45},
                yaxis={"title": "ΔV (p.u.)"},
                **CHART_THEME,
            )
            delta_row.append(fig_dv)

    # Return two rows: [dispatch + voltages] and [ΔP, ΔQ, ΔV].
    # app.py detects list[list[Figure]] and renders each row separately.
    if delta_row:
        return [row1, delta_row]
    return row1


# ---------------------------------------------------------------------------
# 4.4 — Key performance indicators: the schedule against a corrective action
# ---------------------------------------------------------------------------

# How each indicator's number reads: (format, suffix).
_KPI_FORMATS = {"%": (".1f", " %"), "MW": (".1f", " MW"), "p.u.": ("+.3f", " p.u."), "pp": ("+.1f", " pp"),
                "€/h": (",.2f", " €/h"), "": ("d", "")}
# The tiles, in reading order: N-0 security, N-1 and what the action prevents,
# then flexibility (what there is, what is needed, what is used).
_KPI_TILES = ("violations", "vm_margin_pu", "loading_headroom_pct",
              "n1_outages_with_violations", "kpi_3_prevented_violation_ratio_pct", "cost_eur_per_h",
              "kpi_1_target_demand_flex_pct", "deliverable_up_mw", "deliverable_down_mw",
              "required_mw", "moved_mw", "kpi_2_flex_utilization_pct", "n1_security_eur_per_h")


# A tile is a third of a half-width chart: a short name, and what it counts.
_KPI_TILE_LABELS = {
    "violations": ("Violations", "N-0 · count"), "vm_margin_pu": ("Voltage margin", "p.u. to the nearest limit"),
    "loading_headroom_pct": ("Loading headroom", "pp to the limit"),
    "n1_outages_with_violations": ("N-1 outages", "with violations"),
    "kpi_3_prevented_violation_ratio_pct": ("KPI-3", "violations prevented"),
    "cost_eur_per_h": ("Action cost", "€/h, cost table"),
    "kpi_1_target_demand_flex_pct": ("KPI-1", "target demand flexibility"),
    "deliverable_up_mw": ("Deliverable up", "MW within limits"),
    "deliverable_down_mw": ("Deliverable down", "MW within limits"),
    "required_mw": ("Required", "fewest MW to clear"), "moved_mw": ("Activated", "MW the action moves"),
    "kpi_2_flex_utilization_pct": ("KPI-2", "flexibility utilisation"),
    "n1_security_eur_per_h": ("N-1 security", "€/h above the cheapest"),
}


def _kpi_value(value, unit: str) -> str:
    v = _float_or_none(value)
    if v is None:
        return "—"
    fmt, suffix = _KPI_FORMATS.get(unit, (".2f", f" {unit}"))
    return f"{(round(v) if fmt == 'd' else round(v, 3)) + 0:{fmt}}{suffix}"


def _kpi_compared(result: dict) -> str:
    """What the indicators compare the schedule with, in a few words."""
    after_is = result.get("after_is")
    if after_is == "schedule":
        return "no corrective action needed: the schedule's own indicators"
    if after_is == "none":
        return "no corrective action found"
    held = f", held from {_hhmm(result.get('held_since'))[-5:]}" if result.get("held") else ""
    return f"schedule → {result.get('after_label', 'the action')} ({result.get('after_ref', '')}){held}"


def _kpi_tiles(result: dict, rows: list[dict], when: str) -> go.Figure:
    """One tile per indicator: its value with the action, and the change from
    the schedule — ▲/▼ coloured by whether that way is better."""
    by_key = {r["key"]: r for r in rows}
    tiles = [by_key[k] for k in _KPI_TILES if k in by_key]
    cols = 3
    n_rows = max(1, math.ceil(len(tiles) / cols))
    fig = go.Figure()
    for i, r in enumerate(tiles):
        after, before = _float_or_none(r.get("after")), _float_or_none(r.get("before"))
        fmt, suffix = _KPI_FORMATS.get(r.get("unit", ""), (".2f", ""))
        good, bad = (_C.OK, _C.VIOLATION)
        up_good = r.get("better") == "higher"
        show_delta = (after is not None and before is not None and abs(after - before) > 1e-9
                      and r["key"] not in ("cost_eur_per_h", "moved_mw"))
        name, sub = _KPI_TILE_LABELS.get(r["key"], (r["name"], r.get("unit") or "count"))
        fig.add_trace(go.Indicator(
            mode="number+delta" if show_delta else "number",
            value=after if after is not None else float("nan"),
            number={"valueformat": fmt, "suffix": suffix, "font": {"size": 21, "color": _C.INK}},
            delta={"reference": before, "valueformat": fmt if fmt != "d" else "d", "relative": False,
                   "increasing": {"color": good if up_good else bad},
                   "decreasing": {"color": bad if up_good else good}, "font": {"size": 12}} if show_delta else None,
            title={"text": f"<b>{name}</b><br><span style='font-size:11px;color:#6B7280'>{sub}"
                           + ("" if after is not None else " · no result") + "</span>",
                   "font": {"size": 12}},
            domain={"row": i // cols, "column": i % cols}))
    fig.update_layout(**{**CHART_THEME, "margin": {"l": 10, "r": 10, "t": 118, "b": 10}},
                      grid={"rows": n_rows, "columns": cols, "pattern": "independent"},
                      height=138 + 125 * n_rows,
                      title=f"Key performance indicators at {when}<br><sup>{_kpi_compared(result)}"
                            + ("" if result.get("after_is") in ("schedule", "none") else
                               "<br>with the action · ▲▼ change from the schedule, green better, red worse")
                            + "</sup>")
    return fig


def _kpi_deliverable_chart(result: dict, when: str) -> go.Figure | None:
    """How far each unit can move within every limit (each alone, the others
    held), against the spare capacity it has: what the network lets through."""
    found = (result.get("deliverable") or {}).get("with_action")
    if not isinstance(found, dict) or not found.get("units"):
        return None
    units = list(found["units"])[::-1]                     # the first unit on top
    get = lambda u, k: _float_or_none((found["units"][u] or {}).get(k))  # noqa: E731
    fig = go.Figure()
    fig.add_trace(go.Bar(y=units, x=[get(u, "spare_mw") for u in units], orientation="h",
                         name="Spare capacity (KPI-1)", marker={"color": "rgba(154,163,178,0.28)",
                                                                "line": {"color": _C.NEUTRAL, "width": 1}},
                         hovertemplate="%{y}: %{x:.1f} MW spare<extra></extra>"))
    fig.add_trace(go.Bar(y=units, x=[get(u, "up_mw") for u in units], orientation="h", name="Up, within limits",
                         marker={"color": _C.TEAL, "cornerradius": 4}, width=0.45,
                         text=[_kpi_value(get(u, "up_mw"), "MW") for u in units], textposition="outside",
                         textfont={"color": _C.INK, "size": 11}, cliponaxis=False,
                         hovertemplate="%{y}: up %{x:.1f} MW<extra></extra>"))
    fig.add_trace(go.Bar(y=units, x=[-(get(u, "down_mw") or 0) if get(u, "down_mw") is not None else None
                                     for u in units], orientation="h", name="Down, within limits",
                         marker={"color": _C.PURPLE, "cornerradius": 4}, width=0.45,
                         text=[_kpi_value(get(u, "down_mw"), "MW") for u in units], textposition="outside",
                         textfont={"color": _C.INK, "size": 11}, cliponaxis=False,
                         customdata=[get(u, "down_mw") for u in units],
                         hovertemplate="%{y}: down %{customdata:.1f} MW<extra></extra>"))
    missing = [u for u in units if get(u, "up_mw") is None]
    for u in missing:
        fig.add_annotation(y=u, x=0, text="no range within the limits", showarrow=False, xanchor="left",
                           font={"size": 11, "color": _C.INK})
    total = (f"all together +{_kpi_value(found.get('up_mw'), 'MW')} / −{_kpi_value(found.get('down_mw'), 'MW')}"
             if found.get("up_mw") is not None else "no joint range")
    fig.add_vline(x=0, line={"color": _C.INK, "width": 1})
    # Room for the labels outside the bars, on both sides.
    reach_up = max([get(u, k) or 0 for u in units for k in ("up_mw", "spare_mw")] + [1.0])
    reach_down = max([get(u, "down_mw") or 0 for u in units] + [1.0])
    state = (f"with {result['after_label']}" if result.get("after_is") not in ("schedule", "none", None)
             else "the schedule")
    fig.update_layout(**{**CHART_THEME, "margin": {**CHART_THEME.get("margin", {}), "t": 95, "l": 90}},
                      xaxis={"range": [-reach_down * 1.4, reach_up * 1.4], "title": "MW"},
                      barmode="overlay", height=165 + 46 * len(units), yaxis_title="",
                      legend=_WIDE_LEGEND,
                      title=f"How far each unit can move<br><sup>{when} · {state} · within every limit<br>"
                            f"each alone, the others held · {total}</sup>")
    return fig


def _kpi_table(result: dict, rows: list[dict], when: str) -> go.Figure:
    """Every indicator as a copyable table: schedule, with the action, change, what it measures."""
    body = []
    for r in rows:
        b, a = _float_or_none(r.get("before")), _float_or_none(r.get("after"))
        change = "—" if a is None or b is None else _kpi_value(a - b, r["unit"]) if r["unit"] not in ("", "%") \
            else (f"{a - b:+.1f} pp" if r["unit"] == "%" else f"{a - b:+g}")
        body.append([r["name"], _kpi_value(r.get("before"), r["unit"]), _kpi_value(r.get("after"), r["unit"]),
                     change, r.get("what", "")])
    notes = [d.get("note") for d in ((result.get("kpi_details") or {}).get(k) or {} for k in ("kpi_2", "kpi_3"))
             if d.get("note")]
    return _plain_table(["Indicator", "Schedule", "With the action", "Change", "What it measures"], body,
                        [1.5, 0.8, 0.9, 0.7, 2.4],
                        f"Indicators at {when}<br><sup>{_kpi_compared(result)}"
                        + "".join(f"<br>{n[:1].upper()}{n[1:]}" for n in notes) + "</sup>")


def render_kpis(result: dict) -> list[go.Figure]:
    """The indicators of one moment: tiles (with the action, change from the
    schedule), each unit's deliverable range against its spare capacity, and
    the table."""
    rows = [r for r in result.get("indicators") or [] if isinstance(r, dict) and r.get("key")]
    if not rows:
        return [_empty_figure(str(result.get("message") or result.get("error") or
                                  "No indicators — run evaluate_kpis first"))]
    when = _hhmm(result.get("timestamp"))
    figures = [_kpi_tiles(result, rows, when)]
    deliverable = _kpi_deliverable_chart(result, when)
    if deliverable is not None:
        figures.append(deliverable)
    figures.append(_kpi_table(result, rows, when))
    return figures


def render_kpis_over_time(result: dict) -> list[go.Figure]:
    """The indicators over a window, each moment with its own corrective
    action: what the units can deliver, what is required and activated, the
    three indicators of the project notebook, N-1 security, and the cost."""
    rows = [r for r in result.get("moments") or [] if isinstance(r, dict) and r.get("timestamp")]
    if not any(r.get("values") for r in rows):
        return [_empty_figure(str(result.get("message") or "Nothing to show: no moment has indicators"))]
    x = _times(r["timestamp"] for r in rows)
    summary = result.get("summary") or {}
    totals = summary.get("totals") or {}
    span = f"{_hhmm(rows[0]['timestamp'])} – {_hhmm(rows[-1]['timestamp'])}"   # the first subtitle line

    def series(key, which=1):
        return [_float_or_none(((r.get("values") or {}).get(key) or [None, None])[which]) for r in rows]

    def layout(fig, title, sub, unit, height=340):
        top = 80 + 15 * sub.count("<br>")                    # a subtitle of two lines
        fig.update_layout(**{**CHART_THEME, "margin": {**CHART_THEME.get("margin", {}), "t": top}},
                          title=f"{title}<br><sup>{sub}</sup>", xaxis=_TIME_AXIS, yaxis_title=unit,
                          height=height, legend={**_WIDE_LEGEND, "y": -0.3})   # clear of the dates
        return fig

    def line(fig, y, name, colour, dash=None, unit="", fmt=".1f"):
        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines+markers", connectgaps=False,
                                 line={"color": colour, "width": 2, **({"dash": dash} if dash else {})},
                                 marker={"size": 7 if not dash else 5},
                                 hovertemplate="%{x|%d %b %H:%M}: %{y:" + fmt + "} " + unit
                                               + "<extra>" + name + "</extra>"))

    figures = []
    # The project notebook's three, with the action.
    kpis = go.Figure()
    # KPI-2 where flexibility was required or activated (elsewhere it is a trivial
    # 100 %); KPI-3 where the schedule breaks a limit (elsewhere it has no value).
    acted = [(rq or 0) > 0 or (mv or 0) > 0 for rq, mv in zip(series("required_mw"), series("moved_mw"))]
    line(kpis, series("kpi_1_target_demand_flex_pct"), "KPI-1 Target demand flexibility", _C.PRIMARY, unit="%")
    line(kpis, [v if a else None for v, a in zip(series("kpi_2_flex_utilization_pct"), acted)],
         "KPI-2 Flexibility utilisation", _C.MAGENTA, unit="%")
    line(kpis, series("kpi_3_prevented_violation_ratio_pct"), "KPI-3 Prevented violations", _C.OLIVE, unit="%")
    kpis.update_layout(yaxis={"range": [-5, 108]})
    figures.append(layout(kpis, "KPI-1 to KPI-3", f"{span} · with each moment's action<br>KPI-2 where MW move · "
                                                  "KPI-3 where limits break", "%", height=355))
    # What the units can deliver within every limit, against the spare capacity they have.
    deliver = go.Figure()
    # Spare capacity as a wide band under the deliverable line: where the network
    # carries all of it, the line runs inside the band; where not, the band shows above.
    deliver.add_trace(go.Scatter(x=x, y=series("spare_up_mw"), name="Spare upward capacity", mode="lines",
                                 line={"color": "rgba(154,163,178,0.45)", "width": 9},
                                 hovertemplate="%{x|%d %b %H:%M}: %{y:.1f} MW spare<extra></extra>"))
    line(deliver, series("deliverable_up_mw"), "Deliverable up", _C.TEAL, unit="MW")
    line(deliver, series("deliverable_down_mw"), "Deliverable down", _C.PURPLE, unit="MW")
    worst = (summary.get("indicators") or {}).get("deliverable_up_mw", {}).get("worst")
    if worst and worst.get("value") is not None:
        when = _times([worst["timestamp"]])[0]
        deliver.add_trace(go.Scatter(x=[when], y=[worst["value"]], mode="markers", showlegend=False,
                                     marker={"size": 14, "color": "rgba(0,0,0,0)",
                                             "line": {"color": _C.WARN, "width": 2.5}}, hoverinfo="skip"))
        deliver.add_annotation(x=when, y=worst["value"], text="least upward", showarrow=False, yshift=-18,
                               font={"size": 10, "color": _C.INK})
    figures.append(layout(deliver, "Flexibility the units can deliver",
                          f"{span} · within every limit<br>grey band: spare capacity, deliverable or not", "MW",
                          height=355))
    # What each moment requires, and what its action moves.
    need = go.Figure()
    for key, name, colour in (("required_mw", "Required (fewest MW)", _C.PRIMARY),
                              ("moved_mw", "Activated by the action", _C.MAGENTA)):
        need.add_trace(go.Bar(x=x, y=series(key), name=name, marker={"color": colour, "cornerradius": 4},
                              hovertemplate="%{x|%d %b %H:%M}: %{y:.1f} MW<extra>" + name + "</extra>"))
    need.update_layout(barmode="group", bargap=0.3)
    moved = (f"<br>{totals['mwh_moved']:.1f} MWh activated, {totals['mwh_required']:.1f} MWh required over the "
             f"{_window_hours(result)}" if "mwh_moved" in totals and "mwh_required" in totals else "")
    figures.append(layout(need, "Flexibility required and activated", span + moved, "MW", height=355))
    # N-1 security, and the schedule's N-0 violations.
    n1 = go.Figure()
    line(n1, series("n1_outages_with_violations", 0), "N-1, as scheduled", _C.NEUTRAL, dash="dot", fmt="d")
    line(n1, series("n1_outages_with_violations"), "N-1, with the action", _C.PRIMARY, fmt="d")
    n1.add_trace(go.Scatter(x=x, y=[v if v else None for v in series("violations", 0)],
                            name="N-0 violations, as scheduled", mode="markers",
                            marker={"symbol": "x", "size": 9, "color": _C.VIOLATION},
                            hovertemplate="%{x|%d %b %H:%M}: %{y} violations<extra>as scheduled</extra>"))
    tested = next(((r.get("schedule") or {}).get("n1_outages_tested") for r in rows
                   if isinstance(r.get("schedule"), dict)), None)
    figures.append(layout(n1, "Security", f"{span}<br>single outages with violations"
                                          f"{f', of {tested} tested' if tested else ''}", "count", height=355))
    # The cost of each moment's action.
    cost = go.Figure(go.Bar(x=x, y=series("cost_eur_per_h"), name="Cost of the action",
                            marker={"color": OPTION_COLOURS["cheapest"], "cornerradius": 4},
                            hovertemplate="%{x|%d %b %H:%M}: %{y:,.2f} €/h<extra></extra>"))
    cost.add_hline(y=0, line={"color": _C.INK, "width": 1})
    net = totals.get("cost_eur")
    figures.append(layout(cost, "Cost of the corrective action",
                          f"{span} · at the cost table's prices<br>" + (
                              "not priced" if net is None else
                              f"{net:,.0f} € over the {_window_hours(result)}" if net >= 0 else
                              f"{-net:,.0f} € saved over the {_window_hours(result)} (negative: cheaper)"),
                          "€/h", height=345))
    return figures



def _render_hold(result: dict) -> list[go.Figure]:
    """A corrective option held over the next hours, against the schedule
    untouched: the highest loading and the lowest voltage at each moment, the
    limits, and the first moment it no longer holds."""
    hours = result.get("hours") or []
    if not hours:
        return [_empty_figure("Nothing to show: no moments were studied")]
    option = result.get("option") or {}
    limits = result.get("thresholds_used") or {}
    x = _times(h["timestamp"] for h in hours)
    fail = result.get("first_failure")
    until = result.get("holds_until")
    colour = OPTION_COLOURS.get(str(option.get("ref", "")).split(":")[-1], _C.PRIMARY)
    # Short: the chart is half a row wide.
    verdict = f"out of limits from {_hhmm(fail)[-5:]}" if fail else "within limits throughout"
    figures = []
    for key, title, unit, limit, fmt in (
            ("max_line_loading_pct", "Highest line loading", "%", limits.get("max_line_loading_pct"), ".1f"),
            ("min_vm_pu", "Lowest voltage", "p.u.", limits.get("vm_lower_pu"), ".3f")):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x, y=[h["schedule"].get(key) for h in hours], name="Schedule, untouched",
                                 mode="lines", line={"color": _C.NEUTRAL, "width": 2, "dash": "dot"},
                                 hovertemplate="%{x|%H:%M}: %{y:" + fmt + "} " + unit + "<extra>schedule</extra>"))
        fig.add_trace(go.Scatter(x=x, y=[h["with_option"].get(key) for h in hours],
                                 name=f"{option.get('label', 'Option')} held", mode="lines+markers",
                                 line={"color": colour, "width": 2}, marker={"size": 7},
                                 hovertemplate="%{x|%H:%M}: %{y:" + fmt + "} " + unit + "<extra>held</extra>"))
        if isinstance(limit, (int, float)):
            fig.add_hline(y=limit, line={"color": _C.VIOLATION, "width": 1.5, "dash": "dash"},
                          annotation_text=f"limit {limit:g}", annotation_position="top left",
                          annotation_font={"color": _C.INK, "size": 11})
        if fail:
            when = _times([fail])[0]
            fig.add_shape(type="line", x0=when, x1=when, y0=0, y1=1, yref="paper",
                          line={"color": _C.WARN, "width": 1.5})
            fig.add_annotation(x=when, y=1, yref="paper", text="first out of limits", showarrow=False,
                               xanchor="left", yanchor="bottom", font={"size": 10, "color": _C.INK})
        fig.update_layout(**{**CHART_THEME, "margin": {**CHART_THEME.get("margin", {}), "t": 80}},
                          title=f"{title} ({unit})<br><sup>{option.get('label', 'Option')} ({option.get('ref', '')}) "
                                f"held from {_hhmm(option.get('timestamp'))[-5:]} · {verdict}</sup>",
                          xaxis=_TIME_AXIS, yaxis_title="", height=340, legend=_WIDE_LEGEND)
        figures.append(fig)
    if any("n1_outages_with_violations" in h["with_option"] for h in hours):
        fig = go.Figure(go.Bar(x=x, y=[h["with_option"].get("n1_outages_with_violations") for h in hours],
                               marker={"color": colour, "cornerradius": 4},
                               hovertemplate="%{x|%H:%M}: %{y} outages with violations<extra></extra>"))
        fig.update_layout(**CHART_THEME, title="N-1: outages with violations, option held", height=300,
                          xaxis=_TIME_AXIS, yaxis_title="")
        figures.append(fig)
    return figures


def _render_security_over_time(result: dict) -> list[go.Figure]:
    """What N-1 security costs at each moment of a window, above the cheapest
    corrective action, and the outages each leaves with violations."""
    rows = [r for r in result.get("moments") or [] if isinstance(r, dict)]
    if not rows:
        return [_empty_figure("Nothing to show: no moments were studied")]
    x = _times(r["timestamp"] for r in rows)
    modes = result.get("modes") or ["preventive"]
    series = [("cheapest", "Cheapest (N-0)")] + [(m, f"N-1 {m}") for m in modes]

    def get(r, key, field):
        part = r.get(key)
        return part.get(field) if isinstance(part, dict) else None
    cost = go.Figure()
    for key, name in series:
        cost.add_trace(go.Bar(x=x, y=[get(r, key, "cost_eur_per_h") for r in rows], name=name,
                              marker={"color": OPTION_COLOURS.get("cheapest" if key == "cheapest" else f"n1_{key}"),
                                      "cornerradius": 4},
                              hovertemplate="%{x|%d %b %H:%M}: %{y:.2f} €/h<extra>" + name + "</extra>"))
    totals = result.get("totals") or {}
    total = " · ".join(f"N-1 {m}: {t['security_cost_eur']:,.0f} € above the cheapest" for m, t in totals.items())
    cost.update_layout(**{**CHART_THEME, "margin": {**CHART_THEME.get("margin", {}), "t": 80}}, barmode="group",
                       bargap=0.3, height=360, xaxis=_TIME_AXIS, yaxis_title="€/h",
                       title=f"Cost of N-1 security, {_hhmm(rows[0]['timestamp'])} – {_hhmm(rows[-1]['timestamp'])}"
                             f"<br><sup>{total or 'not priced'} over the {_window_hours(result)}</sup>",
                       legend=_WIDE_LEGEND)
    cost.add_hline(y=0, line={"color": _C.INK, "width": 1})
    outages = go.Figure()
    short = sum(1 for r in rows if r.get("schedule_meets_limits") is False)
    outages.add_trace(go.Scatter(x=x, y=[r.get("schedule_n1_outages_with_violations") for r in rows],
                                 name="Schedule (reference)" if short else "Schedule", mode="lines",
                                 line={"color": _C.NEUTRAL, "dash": "dot", "width": 2}))
    for key, name in series:
        outages.add_trace(go.Scatter(
            x=x, y=[get(r, key, "n1_outages_with_violations") for r in rows], name=name, mode="lines+markers",
            marker={"size": 8}, line={"width": 2, "color": OPTION_COLOURS.get(
                "cheapest" if key == "cheapest" else f"n1_{key}")}))
    tested = next((r.get("outages_tested") for r in rows if r.get("outages_tested")), None)
    notes = " · ".join(([f"the schedule breaks normal limits at {short} of {len(rows)} moments:"
                         " compare with the cheapest"] if short else [])
                       + (["a corrective option before its action"] if "corrective" in modes else []))
    outages.update_layout(**{**CHART_THEME, "margin": {**CHART_THEME.get("margin", {}), "t": 80}}, height=360,
                          xaxis=_TIME_AXIS, yaxis_title="outages",
                          title=f"N-1: outages with violations{f' (of {tested})' if tested else ''}"
                                + (f"<br><sup>{notes}</sup>" if notes else ""),
                          legend=_WIDE_LEGEND)
    return [cost, outages]


def _render_plan(result: dict) -> list[go.Figure]:
    """One corrective plan across a window: each unit's change at each moment,
    as a step (an instruction holds until the next), and the comparison with
    solving each moment on its own."""
    plan = result.get("plan") or {}
    steps = plan.get("steps") or []
    units = result.get("units") or []
    if not steps or not units:
        return [_empty_figure("Nothing to show: no plan was found")]
    x = _times(s["timestamp"] for s in steps)
    fig = go.Figure()
    for n, unit in enumerate(units):
        fig.add_trace(go.Scatter(x=x, y=[s["dp_mw"].get(unit, 0.0) for s in steps], name=unit,
                                 mode="lines+markers", line={"shape": "hv", "width": 2,
                                                             "color": UNIT_COLOURS[n] if n < len(UNIT_COLOURS)
                                                             else _C.NEUTRAL},
                                 marker={"size": 7},
                                 hovertemplate="%{x|%H:%M}: %{y:+.2f} MW<extra>" + unit + "</extra>"))
    fig.add_hline(y=0, line={"color": _C.INK, "width": 1})
    alone = result.get("each_moment_alone") or {}
    versus = (f"{plan.get('instructions_issued')} instructions against {alone.get('instructions_issued')} solving "
              "each moment on its own" if alone else f"{plan.get('instructions_issued')} instructions")
    fig.update_layout(**{**CHART_THEME, "margin": {**CHART_THEME.get("margin", {}), "t": 80}}, height=380,
                      xaxis=_TIME_AXIS, yaxis_title="Change from schedule (MW)",
                      title=f"Corrective plan, {_hhmm(steps[0]['timestamp'])} – {_hhmm(steps[-1]['timestamp'])[-5:]}"
                            f"<br><sup>{versus} · {plan.get('mwh_moved', 0):.1f} MWh moved · "
                            f"{str(result.get('objective', '')).replace('_', ' ')}"
                            f"{f' · ramp {result['ramp_pct_per_h']:g} %/h' if result.get('ramp_pct_per_h') else ''}"
                            "</sup>", legend=_WIDE_LEGEND)
    rows = [[_hhmm(s["timestamp"])] + [f"{s['dp_mw'].get(u, 0.0):+.2f}" for u in units]
            + [", ".join(s.get("changed") or []) or "—", f"{s.get('cost_eur_per_h', 0):.2f}",
               "✓ confirmed" if s.get("power_flow_check") else "✗ not confirmed"] for s in steps]
    table = _plain_table(["Moment"] + units + ["Instructions changed", "Cost €/h", "Power flow"], rows,
                         [1.1] + [0.8] * len(units) + [1.8, 0.8, 1.0],
                         "The plan, moment by moment<br><sup>Change from the schedule, MW · an instruction holds "
                         "until it changes · each moment checked by a power flow</sup>")
    return [fig, table]


def render_over_time(result: dict) -> list[go.Figure]:
    """flexibility_over_time: a held option, a plan, or the cost of security."""
    mode = result.get("mode")
    if mode == "hold":
        return _render_hold(result)
    if mode == "plan":
        return _render_plan(result)
    if mode == "security_over_time":
        return _render_security_over_time(result)
    return [_empty_figure(str(result.get("message") or "Nothing to show"))]

