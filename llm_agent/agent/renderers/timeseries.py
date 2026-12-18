"""renderers/timeseries.py — Time-series scans, worst-case, scenarios, and historical risk."""

from __future__ import annotations

import plotly.graph_objects as go

from ..config import grid_limits
from .theme import (
    CHART_THEME,
    _C,
    _empty_figure,
    _float_or_none,
    _over,
    _voltage_range,
)

def render_time_series(result: dict) -> list[go.Figure]:
    """Voltage/violation chart plus a separate thermal-loading chart over time."""
    timestamps = result.get("timestamps", [])
    if not timestamps:
        return [_empty_figure("No time-series data — run scan_rsa_over_time first")]

    min_v = result.get("min_voltage", [])
    max_v = result.get("max_voltage", [])
    violations = result.get("violation_counts", [])
    max_line_loading = result.get("max_line_loading", [])
    max_trafo_loading = result.get("max_trafo_loading", [])

    thresholds = result.get("thresholds_used", {})
    vm_lower = thresholds.get("vm_lower_pu", grid_limits().vm_lower)
    vm_upper = thresholds.get("vm_upper_pu", grid_limits().vm_upper)
    max_loading = thresholds.get("max_line_loading_pct", grid_limits().max_loading)
    max_trafo_loading_pct = thresholds.get("max_trafo_loading_pct", grid_limits().max_loading)

    voltage_fig = go.Figure()

    # Violation count bars on secondary y-axis (drawn first so lines appear on top)
    voltage_fig.add_trace(
        go.Bar(
            x=timestamps,
            y=violations,
            name="Violation Count",
            marker_color="rgba(220, 80, 80, 0.25)",
            yaxis="y2",
        )
    )

    # Voltage envelope on primary y-axis
    if min_v:
        voltage_fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=min_v,
                mode="lines+markers",
                line={"color": _C.PRIMARY, "dash": "dot", "width": 2},
                marker={"size": 5},
                name="Min Voltage (p.u.)",
            )
        )
    if max_v:
        voltage_fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=max_v,
                mode="lines+markers",
                line={"color": _C.PURPLE, "dash": "dot", "width": 2},
                marker={"size": 5},
                name="Max Voltage (p.u.)",
            )
        )

    # Reference lines via shapes (reliable with overlaying dual-axis)
    known = [v for v in (_float_or_none(x) for x in violations) if v is not None]
    max_violations = max(known) if known else 1
    voltage_fig.update_layout(
        title="Grid Security Evolution Over Time",
        xaxis={"title": "Timestamp", "tickangle": 45},
        yaxis={
            "title": "Voltage (p.u.)",
            "range": _voltage_range([min_v, max_v], vm_lower, vm_upper),
        },
        yaxis2={
            "title": "Violation Count", "tickformat": "d",
            "overlaying": "y",
            "side": "right",
            "showgrid": False,
            "rangemode": "nonnegative",
            "range": [0, max(max_violations * 4, 4)],  # keep bars visually short
        },
        shapes=[
            {
                "type": "line", "xref": "paper", "x0": 0, "x1": 1,
                "yref": "y", "y0": vm_upper, "y1": vm_upper,
                "line": {"dash": "dash", "color": _C.VIOLATION, "width": 1},
            },
            {
                "type": "line", "xref": "paper", "x0": 0, "x1": 1,
                "yref": "y", "y0": vm_lower, "y1": vm_lower,
                "line": {"dash": "dash", "color": _C.VIOLATION, "width": 1},
            },
        ],
        annotations=[
            {
                "x": 1.01, "y": vm_upper, "xref": "paper", "yref": "y",
                "text": f"V_max {vm_upper:.2f}", "showarrow": False,
                "xanchor": "left", "font": {"color": _C.VIOLATION},
            },
            {
                "x": 1.01, "y": vm_lower, "xref": "paper", "yref": "y",
                "text": f"V_min {vm_lower:.2f}", "showarrow": False,
                "xanchor": "left", "font": {"color": _C.VIOLATION},
            },
        ],
        barmode="overlay",
        **CHART_THEME,
    )

    thermal_fig = go.Figure()
    if max_line_loading:
        thermal_fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=max_line_loading,
                mode="lines+markers",
                line={"color": _C.WARN, "width": 2},
                marker={"size": 5},
                name="Max Line Loading (%)",
            )
        )
    if max_trafo_loading:
        thermal_fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=max_trafo_loading,
                mode="lines+markers",
                line={"color": _C.TEAL, "dash": "dot", "width": 2},
                marker={"size": 5},
                name="Max Trafo Loading (%)",
            )
        )

    peak_loading = max(max_line_loading) if max_line_loading else 0.0
    peak_trafo = max(max_trafo_loading) if max_trafo_loading else 0.0
    thermal_upper = max(max(peak_loading, peak_trafo, max_loading, max_trafo_loading_pct) * 1.15, 110)
    thermal_fig.update_layout(
        title="Thermal Loading Evolution Over Time",
        xaxis={"title": "Timestamp", "tickangle": 45},
        yaxis={
            "title": "Loading (%)",
            "range": [0, thermal_upper],
        },
        shapes=[
            {
                "type": "line", "xref": "paper", "x0": 0, "x1": 1,
                "yref": "y", "y0": max_loading, "y1": max_loading,
                "line": {"dash": "dash", "color": _C.WARN, "width": 1},
            },
            {
                "type": "line", "xref": "paper", "x0": 0, "x1": 1,
                "yref": "y", "y0": max_trafo_loading_pct, "y1": max_trafo_loading_pct,
                "line": {"dash": "dash", "color": _C.TEAL, "width": 1},
            },
        ],
        annotations=[
            {
                "x": 1.01, "y": max_loading, "xref": "paper", "yref": "y",
                "text": f"Line limit {max_loading:.0f}%", "showarrow": False,
                "xanchor": "left", "font": {"color": _C.WARN},
            },
            {
                "x": 1.01, "y": max_trafo_loading_pct, "xref": "paper", "yref": "y",
                "text": f"Trafo limit {max_trafo_loading_pct:.0f}%", "showarrow": False,
                "xanchor": "left", "font": {"color": _C.TEAL},
            },
        ],
        **CHART_THEME,
    )

    return [voltage_fig, thermal_fig]


def render_worst_case(result: dict) -> list:
    """Time-series of grid stress metrics with the worst point highlighted."""
    series = result.get("series", {})
    timestamps = series.get("timestamps", [])
    if not timestamps:
        return [_empty_figure("No scan data — run find_worst_case_timestamp first")]

    worst_ts = result.get("worst_timestamp")
    metric = result.get("metric", "violations")
    n_scanned = result.get("n_scanned", len(timestamps))

    violations = series.get("violation_counts", [])
    min_v = series.get("min_voltage", [])
    max_v = series.get("max_voltage", [])
    slack = series.get("slack_import_mw", [])

    thresholds = result.get("thresholds_used", {})
    vm_lower = thresholds.get("vm_lower_pu", grid_limits().vm_lower)
    vm_upper = thresholds.get("vm_upper_pu", grid_limits().vm_upper)

    known = [v for v in (_float_or_none(x) for x in violations) if v is not None]
    max_violations = max(known) if known else 1

    fig = go.Figure()

    # Violation count bars on secondary axis
    fig.add_trace(go.Bar(
        x=timestamps, y=violations,
        name="Violation Count",
        marker_color="rgba(220, 80, 80, 0.25)",
        yaxis="y2",
    ))

    # Voltage envelope on primary axis
    if min_v:
        fig.add_trace(go.Scatter(
            x=timestamps, y=min_v,
            mode="lines+markers",
            line={"color": _C.PRIMARY, "dash": "dot", "width": 2},
            marker={"size": 4},
            name="Min Voltage (p.u.)",
        ))
    if max_v:
        fig.add_trace(go.Scatter(
            x=timestamps, y=max_v,
            mode="lines+markers",
            line={"color": _C.PURPLE, "dash": "dot", "width": 2},
            marker={"size": 4},
            name="Max Voltage (p.u.)",
        ))

    # External-grid import as secondary trace (not on voltage axis — skip unless second chart)
    # Highlight the worst point with a star marker on the corresponding series
    if worst_ts and worst_ts in timestamps:
        wi = timestamps.index(worst_ts)
        highlight_y: float | None = None
        highlight_name = ""
        if metric == "violations" and violations:
            highlight_y = violations[wi]
            highlight_name = f"Worst: {violations[wi]} violations"
        elif metric == "min_voltage" and min_v:
            highlight_y = min_v[wi]
            highlight_name = f"Worst: {min_v[wi]:.4f} p.u."
        elif metric == "max_voltage" and max_v:
            highlight_y = max_v[wi]
            highlight_name = f"Worst: {max_v[wi]:.4f} p.u."

        if highlight_y is not None:
            fig.add_trace(go.Scatter(
                x=[worst_ts], y=[highlight_y],
                mode="markers+text",
                marker={"symbol": "star", "size": 16, "color": _C.WARN,
                        "line": {"color": _C.WARN, "width": 1.5}},
                text=[highlight_name],
                textposition="top center",
                textfont={"color": _C.WARN, "size": 11},
                name="Worst point",
                yaxis="y2" if metric == "violations" else "y",
            ))

    # Build shapes and annotations lists (add_vline fails on string x-axis values)
    shapes = [
        {"type": "line", "xref": "paper", "x0": 0, "x1": 1,
         "yref": "y", "y0": vm_upper, "y1": vm_upper,
         "line": {"dash": "dash", "color": _C.VIOLATION, "width": 1}},
        {"type": "line", "xref": "paper", "x0": 0, "x1": 1,
         "yref": "y", "y0": vm_lower, "y1": vm_lower,
         "line": {"dash": "dash", "color": _C.VIOLATION, "width": 1}},
    ]
    annotations = [
        {"x": 1.01, "y": vm_upper, "xref": "paper", "yref": "y",
         "text": f"V_max {vm_upper:.2f}", "showarrow": False,
         "xanchor": "left", "font": {"color": _C.VIOLATION}},
        {"x": 1.01, "y": vm_lower, "xref": "paper", "yref": "y",
         "text": f"V_min {vm_lower:.2f}", "showarrow": False,
         "xanchor": "left", "font": {"color": _C.VIOLATION}},
    ]
    if worst_ts:
        shapes.append(
            {"type": "line", "xref": "x", "x0": worst_ts, "x1": worst_ts,
             "yref": "paper", "y0": 0, "y1": 1,
             "line": {"dash": "dash", "color": _C.WARN, "width": 1.5}}
        )
        annotations.append(
            {"x": worst_ts, "y": 1, "xref": "x", "yref": "paper",
             "text": f"Worst ({metric})", "showarrow": False,
             "xanchor": "left", "font": {"color": _C.WARN, "size": 10}}
        )

    fig.update_layout(
        title=f"Worst-case Scan — {n_scanned} timestamps ({metric})",
        xaxis={"title": "Timestamp", "tickangle": 45},
        yaxis={"title": "Voltage (p.u.)", "range": _voltage_range([min_v, max_v], vm_lower, vm_upper)},
        yaxis2={
            "title": "Violation Count", "tickformat": "d",
            "overlaying": "y", "side": "right",
            "showgrid": False, "rangemode": "nonnegative",
            "range": [0, max(max_violations * 4, 4)],
        },
        shapes=shapes,
        annotations=annotations,
        barmode="overlay",
        **CHART_THEME,
    )

    # Second figure: external-grid import over time
    figs = [fig]
    if slack:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=timestamps, y=slack,
            mode="lines+markers",
            line={"color": _C.PRIMARY, "width": 2},
            marker={"size": 4},
            name="External Grid import (MW)",
        ))
        if worst_ts and worst_ts in timestamps and metric == "slack_import":
            wi = timestamps.index(worst_ts)
            fig2.add_trace(go.Scatter(
                x=[worst_ts], y=[slack[wi]],
                mode="markers+text",
                marker={"symbol": "star", "size": 16, "color": _C.WARN,
                        "line": {"color": _C.WARN, "width": 1.5}},
                text=[f"Worst: {slack[wi]:.2f} MW"],
                textposition="top center",
                textfont={"color": _C.WARN, "size": 11},
                name="Worst point",
            ))
        fig2_shapes = []
        if worst_ts and worst_ts in timestamps and metric == "slack_import":
            fig2_shapes.append(
                {"type": "line", "xref": "x", "x0": worst_ts, "x1": worst_ts,
                 "yref": "paper", "y0": 0, "y1": 1,
                 "line": {"dash": "dash", "color": _C.WARN, "width": 1.5}}
            )
        fig2.update_layout(
            title="External Grid Import (MW) — Scan",
            xaxis={"title": "Timestamp", "tickangle": 45},
            yaxis={"title": "Import (MW)"},
            shapes=fig2_shapes,
            **CHART_THEME,
        )
        figs.append(fig2)

    # Third figure: max line loading over time, with the thermal limit line.
    max_line = series.get("max_line_loading", [])
    if max_line:
        max_load_pct = thresholds.get("max_line_loading_pct", 100.0)
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=timestamps, y=max_line,
            mode="lines+markers",
            line={"color": _C.TEAL, "width": 2},
            marker={"size": 4},
            name="Max line loading (%)",
        ))
        if worst_ts and worst_ts in timestamps and metric == "max_loading":
            wi = timestamps.index(worst_ts)
            fig3.add_trace(go.Scatter(
                x=[worst_ts], y=[max_line[wi]],
                mode="markers+text",
                marker={"symbol": "star", "size": 16, "color": _C.WARN,
                        "line": {"color": _C.WARN, "width": 1.5}},
                text=[f"Worst: {max_line[wi]:.0f}%"],
                textposition="top center",
                textfont={"color": _C.WARN, "size": 11},
                name="Worst point",
            ))
        fig3_shapes = [
            {"type": "line", "xref": "paper", "x0": 0, "x1": 1,
             "yref": "y", "y0": max_load_pct, "y1": max_load_pct,
             "line": {"dash": "dash", "color": _C.VIOLATION, "width": 1}},
        ]
        fig3_annotations = [
            {"x": 1.01, "y": max_load_pct, "xref": "paper", "yref": "y",
             "text": f"Limit {max_load_pct:.0f}%", "showarrow": False,
             "xanchor": "left", "font": {"color": _C.VIOLATION}},
        ]
        if worst_ts and worst_ts in timestamps and metric == "max_loading":
            fig3_shapes.append(
                {"type": "line", "xref": "x", "x0": worst_ts, "x1": worst_ts,
                 "yref": "paper", "y0": 0, "y1": 1,
                 "line": {"dash": "dash", "color": _C.WARN, "width": 1.5}}
            )
        fig3.update_layout(
            title="Max Line Loading (%) — Scan",
            xaxis={"title": "Timestamp", "tickangle": 45},
            yaxis={"title": "Loading (%)", "rangemode": "nonnegative"},
            shapes=fig3_shapes,
            annotations=fig3_annotations,
            **CHART_THEME,
        )
        figs.append(fig3)

    return figs


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

# Colour palette for scenario lines (up to 6 scenarios)
_SCENARIO_COLOURS = [_C.PRIMARY, _C.PURPLE, _C.TEAL, "darkorchid", _C.WARN, "teal"]


def render_scenarios(result: dict) -> list[go.Figure]:
    """Multi-scenario RSA comparison charts.

    Returns up to 3 figures:
      [0] Violation count over time — one line per scenario
    [1] External-grid import (MW) over time — one line per scenario
      [2] Summary bar chart: total violations per scenario
    """
    if "error" in result:
        return [_empty_figure(f"Error: {result['error']}", color=_C.VIOLATION)]

    scenarios = result.get("scenarios", [])
    if not scenarios:
        return [_empty_figure("No scenario data — run scan_scenarios first")]

    thresholds = result.get("thresholds", {})
    figs: list[go.Figure] = []

    # ---- Figure 1: violations over time ------------------------------------
    fig_viol = go.Figure()
    for i, sc in enumerate(scenarios):
        colour = _SCENARIO_COLOURS[i % len(_SCENARIO_COLOURS)]
        fig_viol.add_trace(go.Scatter(
            x=sc.get("timestamps", []),
            y=sc.get("series", {}).get("violations", []),
            mode="lines",
            line={"color": colour, "width": 2},
            name=sc.get("label", f"×{sc.get('sgen_scale', '?')}"),
        ))
    fig_viol.update_layout(
        title="Security Violations Over Time — Renewable Scenario Comparison",
        xaxis={"title": "Timestamp", "tickangle": 45},
        yaxis={"title": "Violation count"},
        **CHART_THEME,
    )
    figs.append(fig_viol)

    # ---- Figure 2: Sweden import over time ---------------------------------
    fig_slack = go.Figure()
    for i, sc in enumerate(scenarios):
        colour = _SCENARIO_COLOURS[i % len(_SCENARIO_COLOURS)]
        fig_slack.add_trace(go.Scatter(
            x=sc.get("timestamps", []),
            y=sc.get("series", {}).get("slack_import_mw", []),
            mode="lines",
            line={"color": colour, "width": 2},
            name=sc.get("label", f"×{sc.get('sgen_scale', '?')}"),
        ))
    fig_slack.update_layout(
        title="External Grid Import (MW) — Renewable Scenario Comparison",
        xaxis={"title": "Timestamp", "tickangle": 45},
        yaxis={"title": "Import (MW)"},
        **CHART_THEME,
    )
    figs.append(fig_slack)

    # ---- Figure 3: summary bar chart ---------------------------------------
    labels = [sc.get("label", f"×{sc.get('sgen_scale', '?')}") for sc in scenarios]
    totals = [sc.get("summary", {}).get("total_violations", 0) for sc in scenarios]
    colours = [_SCENARIO_COLOURS[i % len(_SCENARIO_COLOURS)] for i in range(len(scenarios))]

    fig_bar = go.Figure(go.Bar(
        x=labels,
        y=totals,
        marker_color=colours,
        text=[str(v) for v in totals],
        textposition="outside",
    ))
    fig_bar.update_layout(
        title="Total Violations per Scenario",
        xaxis={"title": "Scenario"},
        yaxis={"title": "Total violations"},
        **CHART_THEME,
    )
    figs.append(fig_bar)

    return figs


def render_element_timeseries(result: dict) -> list[go.Figure]:
    """
    Time-series line charts for a focused bus/line/trafo element.

    Returns 1–2 figures:
      [0] Primary metric over time (vm_pu for bus, loading_percent for line/trafo)
      [1] Active power flow over time (p_mw injection for bus, p_from_mw / p_hv_mw)
    Violation timestamps are highlighted with larger red markers.
    """
    if "error" in result:
        return [_empty_figure(f"Error: {result['error']}", color=_C.VIOLATION)]

    etype = result.get("element_type", "unknown")
    ename = result.get("element_name", "?")
    timestamps = result.get("timestamps", [])
    series = result.get("series", {})
    thresholds = result.get("thresholds", {})
    n_scanned = result.get("n_scanned", len(timestamps))

    if not timestamps or not series:
        return [_empty_figure(f"No data for {etype} '{ename}'")]

    title_base = f"'{ename}' — {n_scanned} timestamps"
    figs: list[go.Figure] = []

    if etype == "bus":
        vm = series.get("vm_pu", [])
        vm_upper = thresholds.get("vm_upper_pu", grid_limits().vm_upper)
        vm_lower = thresholds.get("vm_lower_pu", grid_limits().vm_lower)
        violation_mask = [_over(v, vm_upper) or _over(vm_lower, v) for v in vm]

        fig = go.Figure()
        fig.add_hrect(
            y0=vm_lower, y1=vm_upper,
            fillcolor="rgba(0,200,0,0.07)", line_width=0,
            annotation_text="Normal band", annotation_position="top left",
            annotation_font_size=10,
        )
        fig.add_trace(go.Scatter(
            x=timestamps, y=vm,
            mode="lines+markers",
            line={"color": _C.PRIMARY, "width": 2},
            marker={
                "color": [_C.VIOLATION if v else _C.PRIMARY for v in violation_mask],
                "size": [9 if v else 4 for v in violation_mask],
            },
            name="vm_pu",
        ))
        fig.add_hline(y=vm_upper, line_dash="dash", line_color=_C.VIOLATION,
                      annotation_text=f"V_max {vm_upper:.2f}",
                      annotation_position="top right")
        fig.add_hline(y=vm_lower, line_dash="dash", line_color=_C.VIOLATION,
                      annotation_text=f"V_min {vm_lower:.2f}",
                      annotation_position="bottom right")
        y_pad = 0.015
        y_lo = min(vm_lower - y_pad, min(vm) - y_pad) if vm else vm_lower - y_pad
        y_hi = max(vm_upper + y_pad, max(vm) + y_pad) if vm else vm_upper + y_pad
        n_viol = sum(violation_mask)
        title = f"Bus Voltage Over Time — {title_base}"
        if n_viol:
            title += f"<br><sup>⚠ {n_viol} violation tick(s)</sup>"
        fig.update_layout(
            title=title,
            xaxis={"title": "Timestamp", "tickangle": 45},
            yaxis={"title": "Voltage (p.u.)", "range": [y_lo, y_hi]},
            **CHART_THEME,
        )
        figs.append(fig)

        p_mw = series.get("p_mw", [])
        if p_mw:
            fig2 = go.Figure(go.Scatter(
                x=timestamps, y=p_mw, mode="lines",
                line={"color": _C.WARN, "width": 1.5},
                name="P injection (MW)",
            ))
            fig2.update_layout(
                title=f"Bus Active Power Injection (MW) — {title_base}",
                xaxis={"title": "Timestamp", "tickangle": 45},
                yaxis={"title": "P (MW)"},
                **CHART_THEME,
            )
            figs.append(fig2)

    else:  # line or trafo
        loading = series.get("loading_percent", [])
        threshold_pct = (
            thresholds.get("max_line_loading_pct", grid_limits().max_loading)
            if etype == "line"
            else thresholds.get("max_trafo_loading_pct", grid_limits().max_loading)
        )
        violation_mask = [_over(v, threshold_pct) for v in loading]
        n_viol = sum(violation_mask)
        elem_label = "Line" if etype == "line" else "Transformer"

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=timestamps, y=loading,
            mode="lines+markers",
            line={"color": _C.PRIMARY, "width": 2},
            marker={
                "color": [_C.VIOLATION if v else _C.PRIMARY for v in violation_mask],
                "size": [9 if v else 4 for v in violation_mask],
            },
            fill="tozeroy",
            fillcolor="rgba(70,130,180,0.12)",
            name="Loading (%)",
        ))
        fig.add_hline(
            y=threshold_pct, line_dash="dash", line_color=_C.VIOLATION,
            annotation_text=f"{threshold_pct:.0f}% limit",
            annotation_position="top right",
        )
        y_hi = max(threshold_pct * 1.15, max(loading) * 1.05) if loading else threshold_pct * 1.15
        title = f"{elem_label} Loading (%) Over Time — {title_base}"
        if n_viol:
            title += f"<br><sup>⚠ {n_viol} overload tick(s)</sup>"
        fig.update_layout(
            title=title,
            xaxis={"title": "Timestamp", "tickangle": 45},
            yaxis={"title": "Loading (%)", "range": [0, y_hi]},
            **CHART_THEME,
        )
        figs.append(fig)

        p_key = "p_from_mw" if etype == "line" else "p_hv_mw"
        p_label = "P_from (MW)" if etype == "line" else "P_hv (MW)"
        p_vals = series.get(p_key, [])
        if p_vals:
            fig2 = go.Figure(go.Scatter(
                x=timestamps, y=p_vals, mode="lines",
                line={"color": _C.WARN, "width": 1.5},
                name=p_label,
            ))
            fig2.update_layout(
                title=f"{elem_label} Active Power Flow (MW) — {title_base}",
                xaxis={"title": "Timestamp", "tickangle": 45},
                yaxis={"title": "MW"},
                **CHART_THEME,
            )
            figs.append(fig2)

    return figs


# ---------------------------------------------------------------------------

def render_historical_risk(result: dict) -> list[go.Figure]:
    """Render empirical historical risk results.

    First slice: duration curve plus a compact summary/episodes panel.
    """
    if result.get("error"):
        return [_empty_figure(str(result["error"]), color=_C.VIOLATION)]

    duration_curve = result.get("duration_curve", []) or []
    if not duration_curve:
        return [_empty_figure("No historical risk data available")]

    target_label = result.get("target_label", result.get("target", "Target"))
    window_start = result.get("window_start", "")
    window_end = result.get("window_end", "")
    title_suffix = f"<br><sup>{window_start} → {window_end}</sup>" if window_start and window_end else ""

    x_vals = [100.0 * float(row.get("rank_fraction", 0.0)) for row in duration_curve]
    y_vals = [float(row.get("severity", 0.0)) for row in duration_curve]
    hover_vals = [float(row.get("value", 0.0)) for row in duration_curve]
    hover_ts = [str(row.get("timestamp", "")) for row in duration_curve]

    metric_name = "Margin to limit" if result.get("used_margin_fallback") else "Violation severity"
    fig_curve = go.Figure()
    fig_curve.add_trace(go.Scatter(
        x=x_vals,
        y=y_vals,
        mode="lines",
        line=dict(color=_C.PRIMARY, width=2),
        customdata=list(zip(hover_vals, hover_ts)),
        hovertemplate=(
            "Window fraction: %{x:.1f}%<br>"
            "Severity: %{y:.4f}<br>"
            "Raw value: %{customdata[0]:.4f}<br>"
            "Timestamp: %{customdata[1]}<extra></extra>"
        ),
        name=metric_name,
    ))
    fig_curve.add_hline(
        y=float(result.get("duration_curve_limit", 0.0)),
        line_dash="dash",
        line_color=_C.VIOLATION,
        annotation_text="Limit boundary",
        annotation_position="top right",
    )
    fig_curve.update_layout(
        title=f"Historical Risk Duration Curve — {target_label}{title_suffix}",
        xaxis={"title": "Window fraction [%]"},
        yaxis={"title": metric_name},
        **CHART_THEME,
    )

    exceedance_pct = 100.0 * float(result.get("exceedance_frequency", 0.0) or 0.0)
    near_miss_pct = 100.0 * float(result.get("near_miss_frequency", 0.0) or 0.0)
    fig_summary = go.Figure()
    fig_summary.add_trace(go.Bar(
        x=["Exceedance", "Near miss"],
        y=[exceedance_pct, near_miss_pct],
        marker_color=[_C.VIOLATION, _C.WARN],
        text=[f"{exceedance_pct:.1f}%", f"{near_miss_pct:.1f}%"],
        textposition="outside",
        name="Frequency",
    ))

    worst_episodes = result.get("worst_episodes", []) or []
    if worst_episodes:
        episodes_for_plot = sorted(
            worst_episodes,
            key=lambda ep: str(ep.get("start", "")),
        )
        ep_labels = [str(ep.get("start", ""))[:16] for ep in episodes_for_plot]
        ep_vals = [int(ep.get("duration_steps", 0)) * 15 for ep in episodes_for_plot]
        fig_summary.add_trace(go.Scatter(
            x=ep_labels,
            y=ep_vals,
            mode="markers+lines",
            marker=dict(color=_C.PURPLE, size=9),
            line=dict(color=_C.PURPLE, dash="dot"),
            yaxis="y2",
            name="Worst episodes [min]",
            customdata=[float(ep.get("peak_severity", 0.0)) for ep in episodes_for_plot],
            hovertemplate="Episode %{x}<br>Duration: %{y} min<br>Peak severity: %{customdata:.4f}<extra></extra>",
        ))

    fig_summary.update_layout(
        title="Historical Risk Summary",
        xaxis={"title": "Metric / worst episode"},
        yaxis={"title": "Frequency [%]"},
        yaxis2={"title": "Episode duration [min]", "overlaying": "y", "side": "right"},
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        **CHART_THEME,
    )

    conditional_bins = result.get("conditional_bins") or []
    if conditional_bins:
        bin_labels = [str(row.get("label", "")) for row in conditional_bins]
        exc_vals = [100.0 * float(row.get("exceedance_frequency", 0.0) or 0.0) for row in conditional_bins]
        near_vals = [100.0 * float(row.get("near_miss_frequency", 0.0) or 0.0) for row in conditional_bins]
        n_steps = [int(row.get("n_timesteps", 0) or 0) for row in conditional_bins]
        max_samples = max(n_steps) if n_steps else 1
        sample_axis_max = max(1.0, float(max_samples) * 1.1)

        fig_cond = go.Figure()
        fig_cond.add_trace(go.Bar(
            x=bin_labels,
            y=exc_vals,
            marker_color=_C.VIOLATION,
            name="Exceedance [%]",
            text=[f"{v:.1f}%" for v in exc_vals],
            textposition="outside",
            offsetgroup="exceedance",
        ))
        fig_cond.add_trace(go.Bar(
            x=bin_labels,
            y=near_vals,
            marker_color=_C.WARN,
            name="Near miss [%]",
            text=[f"{v:.1f}%" for v in near_vals],
            textposition="outside",
            offsetgroup="near_miss",
        ))
        fig_cond.add_trace(go.Scatter(
            x=bin_labels,
            y=n_steps,
            mode="lines+markers",
            line=dict(color=_C.PRIMARY, dash="dot"),
            marker=dict(size=8),
            name="Samples",
            yaxis="y2",
            hovertemplate="Bin %{x}<br>Samples: %{y}<extra></extra>",
        ))
        fig_cond.update_layout(
            title=f"Conditional Risk — {result.get('condition_used', 'condition')}",
            xaxis={"title": "Condition bin"},
            yaxis={"title": "Risk frequency [%]"},
            yaxis2={
                "title": "Sample count",
                "overlaying": "y",
                "side": "right",
                "range": [0, sample_axis_max],
                "rangemode": "tozero",
            },
            barmode="group",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            **CHART_THEME,
        )
        return [fig_curve, fig_summary, fig_cond]

    return [fig_curve, fig_summary]


