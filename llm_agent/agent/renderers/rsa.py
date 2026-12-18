"""renderers/rsa.py — Security assessment, contingency, conditions, and diff charts."""

from __future__ import annotations

import plotly.graph_objects as go

from ..config import grid_limits
from .theme import (
    CHART_THEME,
    _C,
    _NO_DATA_COLOR,
    _coerce_float,
    _compact_branch_label,
    _empty_figure,
    _float_or_none,
    _over,
    _safe_labels,
    _unique_labels,
)

# ---------------------------------------------------------------------------
# 4.1 — RSA (3 figures)
# ---------------------------------------------------------------------------


def render_rsa(result: dict) -> list[go.Figure]:
    """
    Return three Plotly figures for an RSA result:
      [0] Bus voltage scatter
      [1] Line loading bar
      [2] Transformer loading bar
    """
    timestamp = result.get("timestamp", result.get("current_timestamp", ""))
    title_suffix = f" — {timestamp}" if timestamp else ""

    # Read actual thresholds used by the backend (fall back to constants if absent)
    thresholds = result.get("thresholds_used", {})
    vm_lower = _coerce_float(thresholds.get("vm_lower_pu", grid_limits().vm_lower), grid_limits().vm_lower)
    vm_upper = _coerce_float(thresholds.get("vm_upper_pu", grid_limits().vm_upper), grid_limits().vm_upper)
    max_loading = _coerce_float(thresholds.get("max_line_loading_pct", grid_limits().max_loading), grid_limits().max_loading)

    # ------------------------------------------------------------------
    # Figure 1: Bus voltages
    # ------------------------------------------------------------------
    all_voltages = result.get("all_voltages", [])
    if not all_voltages:
        fig_v = _empty_figure(f"No data — run the analysis first{title_suffix}")
    else:
        valid_points = []
        for row in all_voltages:
            vm = _float_or_none(row.get("vm_pu"))
            if vm is None:
                continue
            valid_points.append((row.get("bus_name", ""), vm))

        if not valid_points:
            fig_v = _empty_figure(f"No in-service bus voltages available{title_suffix}")
        else:
            bus_names = _safe_labels([name for name, _ in valid_points], "Bus")
            vm_values = [vm for _, vm in valid_points]
            colors = [
                _C.VIOLATION if (v < vm_lower or v > vm_upper) else _C.PRIMARY
                for v in vm_values
            ]
            fig_v = go.Figure()
            fig_v.add_trace(
                go.Scatter(
                    x=bus_names,
                    y=vm_values,
                    mode="markers",
                    marker={"color": colors, "size": 9},
                    name="Voltage (p.u.)",
                )
            )
            # Reference lines
            for limit, label in [(vm_upper, f"V_max {vm_upper:.2f}"), (vm_lower, f"V_min {vm_lower:.2f}")]:
                fig_v.add_hline(
                    y=limit,
                    line_dash="dash",
                    line_color=_C.VIOLATION,
                    annotation_text=label,
                    annotation_position="top right" if limit == vm_upper else "bottom right",
                    annotation_font_color=_C.VIOLATION,
                )
            _v_min = min(vm_values)
            _v_max = max(vm_values)
            _y_lo = min(_v_min - 0.02, vm_lower - 0.02)
            _y_hi = max(_v_max + 0.02, vm_upper + 0.02)
            fig_v.update_layout(
                title=f"Bus Voltage Profile (p.u.){title_suffix}",
                xaxis={"tickangle": 45, "title": "Bus"},
                yaxis={"title": "Voltage (p.u.)", "range": [round(_y_lo, 3), round(_y_hi, 3)]},
                **CHART_THEME,
            )

    # ------------------------------------------------------------------
    # Figure 2: Line loading
    # ------------------------------------------------------------------
    all_line_loading = result.get("all_line_loading", [])
    if not all_line_loading:
        fig_l = _empty_figure("No data — run the analysis first")
    else:
        line_names_raw = _safe_labels([l.get("line_name", "") for l in all_line_loading], "Line")
        line_names_axis = [_compact_branch_label(n) for n in line_names_raw]
        line_names = _unique_labels(line_names_axis)
        line_vals = [_float_or_none(l.get("loading_percent")) for l in all_line_loading]
        line_colors = [_NO_DATA_COLOR if v is None else (_C.VIOLATION if _over(v, max_loading) else _C.PRIMARY)
                       for v in line_vals]

        fig_l = go.Figure(
            go.Bar(
                x=line_names,
                y=line_vals,
                marker_color=line_colors,
                name="Loading (%)",
                customdata=line_names_raw,
                hovertemplate="%{customdata}<br>Loading: %{y:.2f}%<extra></extra>",
            )
        )
        fig_l.add_hline(
            y=max_loading,
            line_dash="dash",
            line_color=_C.VIOLATION,
            annotation_text=f"{max_loading:.0f}% limit",
            annotation_position="top right",
            annotation_font_color=_C.VIOLATION,
        )
        fig_l.update_layout(
            title="Line Loading (%)",
            xaxis={"tickangle": 45, "title": "Line"},
            yaxis={"title": "Loading (%)"},
            **CHART_THEME,
        )

    # ------------------------------------------------------------------
    # Figure 3: Transformer loading
    # ------------------------------------------------------------------
    all_trafo_loading = result.get("all_trafo_loading", [])
    if not all_trafo_loading and result.get("all_line_loading"):
        # A network without transformers (the IEEE 30 demo): nothing to draw, and
        # "run the analysis first" read as if the assessment had failed.
        return [fig_v, fig_l]
    if not all_trafo_loading:
        fig_t = _empty_figure("No data — run the analysis first")
    else:
        trafo_names_raw = _safe_labels([t.get("trafo_name", "") for t in all_trafo_loading], "Trafo")
        trafo_names_axis = [_compact_branch_label(n) for n in trafo_names_raw]
        trafo_names = _unique_labels(trafo_names_axis)
        trafo_vals = [_float_or_none(t.get("loading_percent")) for t in all_trafo_loading]
        trafo_colors = [
            _NO_DATA_COLOR if v is None else (_C.VIOLATION if _over(v, max_loading) else _C.PRIMARY)
            for v in trafo_vals
        ]

        fig_t = go.Figure(
            go.Bar(
                x=trafo_names,
                y=trafo_vals,
                marker_color=trafo_colors,
                name="Loading (%)",
                customdata=trafo_names_raw,
                hovertemplate="%{customdata}<br>Loading: %{y:.2f}%<extra></extra>",
            )
        )
        fig_t.add_hline(
            y=max_loading,
            line_dash="dash",
            line_color=_C.VIOLATION,
            annotation_text=f"{max_loading:.0f}% limit",
            annotation_position="top right",
            annotation_font_color=_C.VIOLATION,
        )
        fig_t.update_layout(
            title="Transformer Loading (%)",
            xaxis={"tickangle": 45, "title": "Transformer"},
            yaxis={"title": "Loading (%)"},
            **CHART_THEME,
        )

    return [fig_v, fig_l, fig_t]


# ---------------------------------------------------------------------------
# 4.2 — Contingency violations
# ---------------------------------------------------------------------------

_VIOLATION_COLORS = {
    "bus_vm_pu": _C.WARN,
    "line_loading": _C.VIOLATION,
    "trafo_loading": _C.VIOLATION,
}


_PROBLEM_LABELS = {"line_loading": "Line overload", "trafo_loading": "Transformer overload"}


def _screened(result: dict) -> str:
    """What an N-1 screen ran on: the schedule, or a corrective option applied."""
    option = result.get("option") or {}
    if not option:
        return "N-1 screen"
    applied = f"with option {option.get('ref')} ({option.get('label')}) applied"
    return (f"N-1-1 screen after the outage of {option['after_outage']}, {applied}" if option.get("after_outage")
            else f"N-1 screen {applied}")


def render_contingency_violations(result: dict):
    """N-1 results: which outage causes what, worst first.

    The previous chart drew one bar per violated element, every bar of length
    1, and left out the outage that caused each violation — the question an
    N-1 screen exists to answer. A sorted table answers it directly. Outages
    with no converged power flow are stated first: they are the most severe
    result an N-1 screen can return, not an absence of violations.
    """
    is_full_sweep = "total_outages_tested" in result
    thresholds = result.get("thresholds_used") or {}
    non_converged = result.get("non_converged_outages") or []

    if result.get("converged") is False:
        return _empty_figure(
            "The power flow did not converge after this outage — the system has no "
            "stable operating point without this element. Treat it as insecure.",
            color=_C.VIOLATION)

    figs = []
    if non_converged:
        listed = ", ".join(non_converged[:6]) + (" …" if len(non_converged) > 6 else "")
        figs.append(_empty_figure(
            f"{len(non_converged)} outage(s) with no converged power flow — no stable "
            f"operating point, treat as insecure: {listed}", color=_C.VIOLATION))

    violations = result.get("violations") or []
    if not violations:
        if result.get("system_secure") or result.get("system_n1_secure"):
            secure = "✅ No violations detected"
            return _empty_figure(f"{secure} — {_screened(result)}" if result.get("option") else secure, color=_C.OK)
        if result.get("message"):
            # Not a limit break, but said by the engine: load cut off by the outage, say — and the ties that could
            # restore it, each checked with a power flow.
            from ..semantics_view import tie_line
            ties = [tie_line(t).replace("**", "") for t in result.get("ties_that_could_restore") or []]
            text = "<br>".join([str(result["message"]), *ties])
            return figs or _empty_figure(text, color=_C.VIOLATION if result.get("system_secure") is False else _C.OK)
        return figs or _empty_figure("This result lists no violations.")

    vlo = _float_or_none(thresholds.get("vm_lower_pu"))
    vhi = _float_or_none(thresholds.get("vm_upper_pu"))
    rows = []
    for v in violations:
        kind = v.get("violation_type", "")
        value = _float_or_none(v.get("value"))
        if kind == "bus_vm_pu":
            # Which side of the band, judged by the midpoint: values arrive
            # rounded to 3 decimals, so a 0.9396 p.u. violation of a 0.94
            # floor reads as exactly 0.940 and a `< floor` test calls it an
            # overvoltage.
            mid = (vlo + vhi) / 2 if vlo is not None and vhi is not None else 1.0
            low = value is not None and value < mid
            problem = "Undervoltage" if low else "Overvoltage"
            limit = vlo if low else vhi
            # Distance past the limit, in % of nominal, so voltage and loading
            # violations sort on one scale.
            if value is not None and limit is not None:
                severity = max((limit - value) if low else (value - limit), 0.0) * 100
            else:
                severity = 0.0
            shown_value = f"{value:.3f} p.u." if value is not None else "—"
            shown_limit = f"{limit:.3f} p.u." if limit is not None else "—"
        else:
            problem = _PROBLEM_LABELS.get(kind, kind or "Violation")
            key = "max_trafo_loading_pct" if kind == "trafo_loading" else "max_line_loading_pct"
            limit = _float_or_none(thresholds.get(key))
            severity = value - limit if value is not None and limit is not None else 0.0
            shown_value = f"{value:.1f} %" if value is not None else "—"
            shown_limit = f"{limit:.0f} %" if limit is not None else "—"
        rows.append((severity, str(v.get("outage_cause") or "—"),
                     str(v.get("element_name") or f"Element_{v.get('element_index', '?')}"),
                     problem, shown_value, shown_limit))
    rows.sort(key=lambda r: r[0], reverse=True)
    # Every row: the app shows this figure as a scrollable, copyable table
    # (app.py `_table_of`), so there is no height to cap it for.
    shown = rows

    columns = list(zip(*[r[1:] for r in shown]))
    headers = ["Outage", "Violated element", "Problem", "Value", "Limit"]
    if not is_full_sweep:
        columns, headers = columns[1:], headers[1:]
    fig = go.Figure(go.Table(
        header={"values": [f"<b>{h}</b>" for h in headers], "fill_color": "#eef1f7",
                "align": "left", "font": {"size": 12}},
        cells={"values": columns, "align": "left", "height": 26, "font": {"size": 12},
               "fill_color": [["#fdecea" if r[3] != "—" else "white" for r in shown]]},
    ))
    if is_full_sweep:
        title = (f"{_screened(result)} — {result.get('total_outages_causing_violations', '?')} of "
                 f"{result.get('total_outages_tested', '?')} outages cause violations")
    else:
        title = "Violations after the outage"
    note = f" (worst {len(shown)} of {len(rows)} shown)" if len(rows) > len(shown) else ""
    fig.update_layout(
        title=f"{title}<br><sup>{len(rows)} violation(s), worst first{note}</sup>",
        height=min(700, 110 + 27 * len(shown)),
        **{**CHART_THEME, "margin": {"l": 10, "r": 10, "t": 70, "b": 10}},
    )
    figs.append(fig)
    return figs if len(figs) > 1 else fig


# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 4.x — Current conditions snapshot
# ---------------------------------------------------------------------------

def render_conditions(result: dict) -> list[go.Figure]:
    """
    Two side-by-side bar charts for a get_current_conditions snapshot:
      [0] Generator active power (Pg, MW) vs installed maximum (Pg_max)
      [1] Load consumption per bus (MW)
    """
    timestamp = result.get("timestamp", "")
    title_suffix = f" — {timestamp}" if timestamp else ""

    # --- Figure 1: Generator dispatch vs Pmax ---
    generators = result.get("generators", [])
    if not generators:
        fig_gen = _empty_figure("No generator data")
    else:
        names    = [g["name"]       for g in generators]
        pg_mw    = [_float_or_none(g.get("Pg_mw")) for g in generators]
        pg_max   = [g.get("Pg_max_mw") for g in generators]
        # Colour bars: green when producing, grey when idle (≈0) or unknown
        colors = [_C.OK if _over(p, 0.01) else _C.NEUTRAL for p in pg_mw]

        fig_gen = go.Figure()
        fig_gen.add_trace(go.Bar(
            name="Pg (MW)",
            x=names, y=pg_mw,
            marker_color=colors,
        ))
        # Pmax as markers if available
        if any(v is not None and not (isinstance(v, float) and v != v) for v in pg_max):
            fig_gen.add_trace(go.Scatter(
                name="Pg_max (MW)",
                x=names, y=pg_max,
                mode="markers",
                marker={"symbol": "line-ew", "size": 12, "color": _C.VIOLATION,
                        "line": {"width": 2, "color": _C.VIOLATION}},
            ))

        # Add ext grid as a separate bar at the end
        ext = result.get("ext_grid", {})
        if ext:
            ext_label = ext.get("name") or "Slack"
            fig_gen.add_trace(go.Bar(
                name=f"{ext_label} (MW)",
                x=[ext_label], y=[ext.get("P_import_mw", 0)],
                marker_color=_C.PRIMARY,
            ))

        totals = result.get("totals", {})
        subtitle = (
            f"Total gen: {totals.get('total_generation_mw', '?')} MW | "
            f"Import: {totals.get('net_import_mw', '?')} MW | "
            f"Load: {totals.get('total_load_mw', '?')} MW"
        )
        fig_gen.update_layout(
            title=f"Generation & Installed Capacity (MW){title_suffix}<br><sup>{subtitle}</sup>",
            barmode="overlay",
            xaxis={"title": "Substation / Generator", "tickangle": 45},
            yaxis={"title": "Power (MW)"},
            **CHART_THEME,
        )

    # --- Figure 2: Load per bus ---
    loads = result.get("loads", [])
    if not loads:
        fig_load = _empty_figure("No load data")
    else:
        bus_names = [l["bus"]   for l in loads]
        p_mw      = [l["P_mw"] for l in loads]
        fig_load = go.Figure(go.Bar(
            x=bus_names, y=p_mw,
            marker_color=_C.PRIMARY,
            name="Load (MW)",
        ))
        fig_load.update_layout(
            title=f"Load per Bus (MW){title_suffix}",
            xaxis={"title": "Bus", "tickangle": 45},
            yaxis={"title": "Load (MW)"},
            **CHART_THEME,
        )

    return [fig_gen, fig_load]


# ---------------------------------------------------------------------------
# 4.7 — Result diff
# ---------------------------------------------------------------------------


def render_diff(result: dict) -> list[go.Figure]:
    """
    Return 2–3 Plotly figures for a compare_results diff:
      [0] ΔPg bar chart (always)
      [1] ΔQg bar chart (always — reactive power is often the key corrective action)
      [2] ΔVm bar chart (when bus_voltages_post_opf was present in both results)
    """
    label_a = result.get("label_a", "A")
    label_b = result.get("label_b", "B")
    title_suffix = f"{label_b} − {label_a}"

    figs: list[go.Figure] = []

    # --- ΔPg bar chart ---
    dispatch_diff = result.get("dispatch_diff", [])
    if not dispatch_diff:
        figs.append(_empty_figure("No dispatch diff data"))
    else:
        names = _safe_labels([d["name"] for d in dispatch_diff], "Gen")
        deltas_pg = [d["delta_Pg"] for d in dispatch_diff]
        colors = [
            _C.PURPLE if d < -0.01 else (_C.TEAL if d > 0.01 else _C.NEUTRAL)
            for d in deltas_pg
        ]
        fig_pg = go.Figure(
            go.Bar(
                x=names,
                y=deltas_pg,
                marker_color=colors,
                name="ΔPg (MW)",
                text=[f"{d:+.2f}" for d in deltas_pg],
                textposition="outside",
            )
        )
        fig_pg.add_hline(y=0, line_color=_C.NEUTRAL, line_width=1)
        fig_pg.update_layout(
            title=f"Active Power Dispatch Diff (MW) — {title_suffix}",
            xaxis={"title": "Generator", "tickangle": 45},
            yaxis={"title": "ΔPg (MW)"},
            **CHART_THEME,
        )
        figs.append(fig_pg)

    # --- ΔQg bar chart ---
    if dispatch_diff:
        deltas_qg = [d["delta_Qg"] for d in dispatch_diff]
        qg_colors = [
            _C.PURPLE if d < -0.001 else (_C.TEAL if d > 0.001 else _C.NEUTRAL)
            for d in deltas_qg
        ]
        fig_qg = go.Figure(
            go.Bar(
                x=names,
                y=deltas_qg,
                marker_color=qg_colors,
                name="ΔQg (MVAr)",
                text=[f"{d:+.4f}" for d in deltas_qg],
                textposition="outside",
            )
        )
        fig_qg.add_hline(y=0, line_color=_C.NEUTRAL, line_width=1)
        fig_qg.update_layout(
            title=f"Reactive Power Dispatch Diff (MVAr) — {title_suffix}",
            xaxis={"title": "Generator", "tickangle": 45},
            yaxis={"title": "ΔQg (MVAr)"},
            **CHART_THEME,
        )
        figs.append(fig_qg)

    # --- ΔVm bar chart (optional) ---
    voltage_diff = result.get("voltage_diff", [])
    if voltage_diff:
        bus_names = _safe_labels([v["bus_name"] for v in voltage_diff], "Bus")
        deltas_vm = [v["delta_vm"] for v in voltage_diff]
        vm_colors = [
            _C.PURPLE if abs(d) > 0.005 else _C.PRIMARY for d in deltas_vm
        ]
        fig_vm = go.Figure(
            go.Bar(
                x=bus_names,
                y=deltas_vm,
                marker_color=vm_colors,
                name="ΔVm (p.u.)",
                text=[f"{d:+.4f}" for d in deltas_vm],
                textposition="outside",
            )
        )
        fig_vm.add_hline(y=0, line_color=_C.NEUTRAL, line_width=1)
        fig_vm.update_layout(
            title=f"Bus Voltage Diff (p.u.) — {title_suffix}",
            xaxis={"title": "Bus", "tickangle": 45},
            yaxis={"title": "ΔVm (p.u.)"},
            **CHART_THEME,
        )
        figs.append(fig_vm)

    return figs if figs else [_empty_figure("No diff data available")]


