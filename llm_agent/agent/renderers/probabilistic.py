"""renderers/probabilistic.py — Probabilistic RSA, robust OPF, PQ envelope, and hosting capacity."""

from __future__ import annotations

import plotly.graph_objects as go

from ..config import grid_limits
from .opf import render_dispatch
from .theme import (
    CHART_THEME,
    _C,
    _empty_figure,
    _safe_labels,
    _title_margin,
    _titled,
    _wrapped,
)

# 4.14 — Probabilistic RSA (3 figures)
# ---------------------------------------------------------------------------

def render_probabilistic_rsa(result: dict) -> list[go.Figure]:
    """Render Monte Carlo probabilistic RSA results.

    Returns up to 3 figures:
      [0] Bar chart — per-element violation probability (sorted descending)
      [1] P5/P50/P95 voltage range plot — top 15 buses by P95
      [2] Histogram — distribution of total violation count across samples
    """
    if "error" in result:
        return [_empty_figure(f"Error: {result['error']}", color=_C.VIOLATION)]

    ts = result.get("timestamp", "")
    n_samples = result.get("n_samples", "?")
    n_converged = result.get("n_converged", "?")
    p_any = result.get("p_any_violation", 0.0)
    exp_viol = result.get("expected_violations", 0.0)
    sgen_sigma = result.get("samples_summary", {}).get("sgen_sigma", 0.15)
    thresholds = result.get("thresholds", {})
    vm_upper = thresholds.get("vm_upper_pu", grid_limits().vm_upper)
    vm_lower = thresholds.get("vm_lower_pu", grid_limits().vm_lower)

    subtitle = (
        f"{n_converged}/{n_samples} samples | "
        f"sgen σ={sgen_sigma:.0%} | "
        f"P(any violation)={p_any:.1%} | "
        f"E[violations]={exp_viol:.2f}"
    )
    figs: list[go.Figure] = []

    # ---- Figure 1: per-element violation probability bar chart -------------
    bus_probs: dict = result.get("bus_violation_probability", {})
    line_probs: dict = result.get("line_violation_probability", {})
    trafo_probs: dict = result.get("trafo_violation_probability", {})

    all_elements = (
        [(name, prob, "Bus")   for name, prob in bus_probs.items()]
        + [(name, prob, "Line")  for name, prob in line_probs.items()]
        + [(name, prob, "Trafo") for name, prob in trafo_probs.items()]
    )
    all_elements.sort(key=lambda x: x[1], reverse=True)

    if all_elements:
        names   = _safe_labels([e[0] for e in all_elements], "Elem")
        probs   = [e[1] for e in all_elements]
        etypes  = [e[2] for e in all_elements]
        colour_map = {"Bus": _C.PRIMARY, "Line": _C.WARN, "Trafo": _C.TEAL}
        colours = [colour_map.get(t, _C.NEUTRAL) for t in etypes]
        fig_bar = go.Figure(go.Bar(
            x=names, y=probs,
            marker_color=colours,
            text=[f"{p:.1%}" for p in probs],
            textposition="outside",
        ))
        fig_bar.add_hline(y=0.05, line_dash="dot", line_color=_C.WARN,
                          annotation_text="5%", annotation_position="top right")
        fig_bar.add_hline(y=0.20, line_dash="dot", line_color=_C.VIOLATION,
                          annotation_text="20%", annotation_position="top right")
        fig_bar.update_layout(
            title=f"Violation Probability per Element — {ts}<br><sup>{subtitle}</sup>",
            xaxis={"title": "Element", "tickangle": 45},
            yaxis={
                "title": "Violation probability",
                "tickformat": ".0%",
                "range": [0, min(1.1, max(probs) * 1.35)],
            },
            **CHART_THEME,
        )
    else:
        fig_bar = _empty_figure(
            f"No violations in any sample — grid fully secure ({subtitle})",
            color=_C.OK,
        )
    figs.append(fig_bar)

    # ---- Figure 2: voltage P5/P50/P95 per bus ------------------------------
    voltage_pct: dict = result.get("voltage_percentiles", {})
    if voltage_pct:
        sorted_buses = sorted(voltage_pct.items(), key=lambda x: x[1]["p95"], reverse=True)[:15]
        bnames   = _safe_labels([b[0] for b in sorted_buses], "Bus")
        p5_vals  = [b[1]["p5"]  for b in sorted_buses]
        p50_vals = [b[1]["p50"] for b in sorted_buses]
        p95_vals = [b[1]["p95"] for b in sorted_buses]

        fig_box = go.Figure()
        fig_box.add_hrect(
            y0=vm_lower, y1=vm_upper,
            fillcolor="rgba(0,200,0,0.07)", line_width=0,
            annotation_text="Normal band", annotation_position="top left",
            annotation_font_size=10,
        )
        for i, bname in enumerate(bnames):
            fig_box.add_trace(go.Scatter(
                x=[bname, bname], y=[p5_vals[i], p95_vals[i]],
                mode="lines",
                line={"color": "lightsteelblue", "width": 6},
                showlegend=(i == 0),
                name="P5–P95 range",
            ))
        fig_box.add_trace(go.Scatter(
            x=bnames, y=p50_vals, mode="markers",
            marker={"color": _C.PRIMARY, "size": 8},
            name="P50 (median)",
        ))
        fig_box.add_trace(go.Scatter(
            x=bnames, y=p95_vals, mode="markers",
            marker={"color": _C.PURPLE, "size": 6, "symbol": "triangle-up"},
            name="P95",
        ))
        fig_box.add_hline(y=vm_upper, line_dash="dash", line_color=_C.VIOLATION,
                          annotation_text=f"{vm_upper} p.u. limit")
        fig_box.add_hline(y=vm_lower, line_dash="dash", line_color=_C.VIOLATION,
                          annotation_text=f"{vm_lower} p.u. limit")
        fig_box.update_layout(
            title=f"Voltage P5 / P50 / P95 Envelope — Top 15 Buses by P95 — {ts}",
            xaxis={"title": "Bus", "tickangle": 45},
            yaxis={"title": "Voltage (p.u.)"},
            **CHART_THEME,
        )
        figs.append(fig_box)

    # ---- Figure 3: total violation count histogram -------------------------
    hist_data: dict = result.get("violation_count_histogram", {})
    if hist_data:
        counts = sorted(int(k) for k in hist_data.keys())
        freqs  = [hist_data[str(k)] for k in counts]
        colours = [_C.PURPLE if c > 0 else _C.PRIMARY for c in counts]
        fig_hist = go.Figure(go.Bar(
            x=[str(c) for c in counts], y=freqs,
            marker_color=colours,
            text=[str(f) for f in freqs],
            textposition="outside",
        ))
        fig_hist.update_layout(
            title=(
                f"Total Violations per Sample — {ts}<br>"
                f"<sup>Blue = secure, Red = ≥1 violation</sup>"
            ),
            xaxis={"title": "Violations in sample"},
            yaxis={"title": "Samples"},
            **CHART_THEME,
        )
        figs.append(fig_hist)

    return figs if figs else [_empty_figure("No probabilistic RSA data")]


# ---------------------------------------------------------------------------
# 4.15 — Robust Flexibility (3 figures)
# ---------------------------------------------------------------------------

def render_robust_flexibility(result: dict) -> list:
    """
    Renders the result of optimize_robust_flexibility.

    Row 1  — Generator Dispatch + Post-OPF Bus Voltages (reused from render_dispatch).
    Row 2  — ΔP + ΔQ + ΔV delta plots (reused from render_dispatch).
    Row 3  — Robust-specific: Back-off per bus | Voltages vs tightened bounds | Risk reduction.
    """
    # Rows 1 & 2 — reuse render_dispatch (works because robust result is a superset)
    dispatch_output = render_dispatch(result)
    if dispatch_output and isinstance(dispatch_output[0], list):
        rows: list = list(dispatch_output)      # already multi-row
    else:
        rows = [dispatch_output]                # single row, wrap it

    # ── Robust row ─────────────────────────────────────────────────────────
    robust_row: list[go.Figure] = []

    # ── Figure 1: Back-off per bus (upper + lower) ────────────────────────
    back_off_up: dict = result.get("back_off_upper_per_bus", result.get("back_off_per_bus", {}))
    back_off_low: dict = result.get("back_off_lower_per_bus", {})
    tightened_up: dict = result.get("tightened_upper_bounds", result.get("tightened_bounds", {}))
    tightened_low: dict = result.get("tightened_lower_bounds", {})

    if back_off_up or back_off_low:
        buses = sorted(set(back_off_up.keys()) | set(back_off_low.keys()))
        buses_sorted = sorted(
            buses,
            key=lambda b: max(float(back_off_up.get(b, 0.0)), float(back_off_low.get(b, 0.0))),
            reverse=True,
        )
        deltas_up = [float(back_off_up.get(b, 0.0)) for b in buses_sorted]
        deltas_low = [float(back_off_low.get(b, 0.0)) for b in buses_sorted]
        tight_up_sorted = [tightened_up.get(b, None) for b in buses_sorted]
        tight_low_sorted = [tightened_low.get(b, None) for b in buses_sorted]

        fig1 = go.Figure()
        fig1.add_trace(go.Bar(
            x=buses_sorted,
            y=deltas_up,
            marker_color=_C.VIOLATION,
            name="Upper back-off Δu",
            customdata=list(zip(deltas_up, tight_up_sorted)),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Upper back-off Δu: %{customdata[0]:.5f} p.u.<br>"
                "Tightened upper: %{customdata[1]:.4f} p.u.<extra></extra>"
            ),
        ))
        fig1.add_trace(go.Bar(
            x=buses_sorted,
            y=deltas_low,
            marker_color=_C.PRIMARY,
            name="Lower back-off Δl",
            customdata=list(zip(deltas_low, tight_low_sorted)),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Lower back-off Δl: %{customdata[0]:.5f} p.u.<br>"
                "Tightened lower: %{customdata[1]:.4f} p.u.<extra></extra>"
            ),
        ))
        fig1.update_layout(
            title="Back-off Per Bus (Upper and Lower Tightening)",
            xaxis_title="Bus",
            yaxis_title="Back-off (p.u.)",
            xaxis_tickangle=-45,
            barmode="group",
            height=380,
        )
        robust_row.append(fig1)

    # ── Figure 2: Post-OPF voltages vs tightened bounds ────────────────────
    bus_voltages: list[dict] = result.get("bus_voltages_post_opf", [])
    if bus_voltages and (tightened_up or tightened_low):
        bus_names = [str(bv.get("bus_name", bv.get("bus", i))) for i, bv in enumerate(bus_voltages)]
        vm_vals = [float(bv.get("vm_pu", 0.0)) for bv in bus_voltages]
        tight_ubs = [float(tightened_up.get(b, result.get("opf_vm_upper_used", 1.05))) for b in bus_names]
        tight_lbs = [float(tightened_low.get(b, result.get("opf_vm_lower_used", 0.95))) for b in bus_names]
        vm_upper_global = float(result.get("opf_vm_upper_used", 1.05))
        vm_lower_global = float(result.get("opf_vm_lower_used", 0.95))

        # Colour: red if outside global bounds, amber if in tightening margin, green otherwise.
        point_colors = []
        for v, ub, lb in zip(vm_vals, tight_ubs, tight_lbs):
            if v > vm_upper_global or v < vm_lower_global:
                point_colors.append(_C.VIOLATION)   # red: constraint violated
            elif v > ub or v < lb:
                point_colors.append(_C.WARN)   # amber: in the back-off margin
            else:
                point_colors.append(_C.OK)   # green: within tightened bound

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=bus_names, y=vm_vals,
            mode="markers",
            marker=dict(color=point_colors, size=8, symbol="circle"),
            name="Post-OPF voltage (p.u.)",
            hovertemplate="<b>%{x}</b><br>vm_pu: %{y:.4f}<extra></extra>",
        ))
        # Tightened upper bounds as step line
        fig2.add_trace(go.Scatter(
            x=bus_names, y=tight_ubs,
            mode="lines",
            line=dict(color=_C.WARN, dash="dot", width=1.5),
            name="Tightened upper bound",
            hovertemplate="<b>%{x}</b><br>Tightened UB: %{y:.4f}<extra></extra>",
        ))
        fig2.add_trace(go.Scatter(
            x=bus_names, y=tight_lbs,
            mode="lines",
            line=dict(color=_C.PRIMARY, dash="dot", width=1.5),
            name="Tightened lower bound",
            hovertemplate="<b>%{x}</b><br>Tightened LB: %{y:.4f}<extra></extra>",
        ))
        # Global limits
        fig2.add_hline(y=vm_upper_global, line_dash="dash", line_color=_C.VIOLATION,
                       annotation_text=f"Original UB {vm_upper_global:.3f}", annotation_position="top right")
        fig2.add_hline(y=vm_lower_global, line_dash="dash", line_color=_C.PRIMARY,
                       annotation_text=f"LB {vm_lower_global:.3f}", annotation_position="bottom right")
        fig2.update_layout(
            title="Post-OPF Bus Voltages vs Tightened Bounds",
            xaxis_title="Bus",
            yaxis_title="Voltage (p.u.)",
            xaxis_tickangle=-45,
            height=380,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        robust_row.append(fig2)

    # ── Figure 3: Risk reduction summary ──────────────────────────────────
    p_before = result.get("p_any_violation_before")
    p_after = result.get("p_any_violation_after")
    p_after_validation = result.get("p_any_violation_after_validation")
    confidence = result.get("confidence", 0.95)
    sgen_sigma = result.get("sgen_sigma", 0.15)

    if p_before is not None:
        labels = ["Before Robust OPF"]
        values = [float(p_before) * 100]
        bar_cols = [_C.VIOLATION]
        text = [f"{values[0]:.1f}%"]
        if p_after_validation is not None:
            labels.append("After Robust OPF (Certified)")
            values.append(float(p_after_validation) * 100)
            bar_cols.append(_C.PRIMARY)
            text.append(f"{values[-1]:.1f}%")
        elif p_after is not None:
            labels.append("After Robust OPF")
            values.append(float(p_after) * 100)
            bar_cols.append(_C.OK)
            text.append(f"{values[-1]:.1f}%")
        else:
            labels.append("After Robust OPF")
            values.append(0.0)
            bar_cols.append(_C.NEUTRAL)
            text.append("N/A")

        fig3 = go.Figure(go.Bar(
            x=labels,
            y=values,
            marker_color=bar_cols,
            text=text,
            textposition="outside",
        ))
        fig3.add_hline(y=100 * (1 - confidence), line_dash="dash", line_color=_C.WARN,
                       annotation_text=f"Reference: {100*(1-confidence):.0f}% (not guaranteed system-wide)",
                       annotation_position="top right")
        fig3.update_layout(
            title=(
                f"Risk Reduction — P(any violation) at {confidence*100:.0f}% confidence "
                f"| σ_sgen={sgen_sigma*100:.0f}%"
            ),
            yaxis_title="P(any violation) [%]",
            yaxis=dict(range=[0, max(max(values) * 1.3, 5)]),
            height=340,
        )
        robust_row.append(fig3)

    if robust_row:
        rows.append(robust_row)

    # ── Robust diagnostics row: upper/lower split + curtailment ───────────
    diagnostics_row: list[go.Figure] = []

    p_over_before = result.get("p_any_bus_overvoltage_before")
    p_under_before = result.get("p_any_bus_undervoltage_before")
    p_over_after = result.get("p_any_bus_overvoltage_after")
    p_under_after = result.get("p_any_bus_undervoltage_after")

    if p_over_before is not None or p_under_before is not None:
        split_labels = ["Overvoltage", "Undervoltage"]
        split_before = [
            100.0 * float(p_over_before or 0.0),
            100.0 * float(p_under_before or 0.0),
        ]
        split_after = [
            100.0 * float(p_over_after or 0.0),
            100.0 * float(p_under_after or 0.0),
        ]

        fig_split = go.Figure()
        fig_split.add_trace(go.Bar(x=split_labels, y=split_before, name="Before", marker_color=_C.VIOLATION))
        fig_split.add_trace(go.Bar(x=split_labels, y=split_after, name="After", marker_color=_C.OK))
        fig_split.update_layout(
            title="Risk Split by Voltage Side",
            xaxis_title="Violation side",
            yaxis_title="P(any bus-side violation) [%]",
            barmode="group",
            height=330,
        )
        diagnostics_row.append(fig_split)

    loop_history = result.get("robust_loop_iterations", []) or []
    if loop_history:
        loop_iters = [int(step.get("iteration", i + 1)) for i, step in enumerate(loop_history)]
        loop_p_any = [100.0 * float(step.get("p_any_calibration", 0.0)) for step in loop_history]
        loop_curt = [float(step.get("expected_curtailment_mw_calibration", 0.0)) for step in loop_history]
        stop_reason = str(result.get("robust_loop_stop_reason", "unknown"))

        fig_loop = go.Figure()
        fig_loop.add_trace(go.Scatter(
            x=loop_iters,
            y=loop_p_any,
            mode="lines+markers",
            name="P(any) calibration [%]",
            marker=dict(color=_C.VIOLATION),
            line=dict(color=_C.VIOLATION),
            yaxis="y1",
        ))
        fig_loop.add_trace(go.Scatter(
            x=loop_iters,
            y=loop_curt,
            mode="lines+markers",
            name="Expected curtailment [MW]",
            marker=dict(color=_C.TEAL),
            line=dict(color=_C.TEAL, dash="dot"),
            yaxis="y2",
        ))
        fig_loop.update_layout(
            title=f"Robust Loop Convergence (stop: {stop_reason})",
            xaxis_title="Iteration",
            yaxis=dict(title="P(any) calibration [%]"),
            yaxis2=dict(
                title="Curtailment [MW]",
                overlaying="y",
                side="right",
            ),
            height=330,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        diagnostics_row.append(fig_loop)

    curtail_before = result.get("expected_curtailment_mw_before")
    curtail_after = result.get("expected_curtailment_mw_after")
    curtail_post_det = result.get("deterministic_setpoint_curtailment_mw_post_opf")
    if curtail_before is not None or curtail_after is not None or curtail_post_det is not None:
        labels = ["Before (MC avg)", "After (MC avg)", "Post-OPF deterministic"]
        vals = [
            float(curtail_before or 0.0),
            float(curtail_after or 0.0),
            float(curtail_post_det or 0.0),
        ]
        fig_curt = go.Figure(go.Bar(
            x=labels,
            y=vals,
            marker_color=[_C.PURPLE, _C.TEAL, _C.NEUTRAL],
            text=[f"{v:.3f}" for v in vals],
            textposition="outside",
        ))
        fig_curt.update_layout(
            title="Renewable Curtailment Visibility",
            xaxis_title="Stage",
            yaxis_title="Curtailment [MW]",
            height=330,
        )
        diagnostics_row.append(fig_curt)

    if diagnostics_row:
        rows.append(diagnostics_row)

    # ── Risk detail row: per-bus and per-line probabilities ───────────────
    risk_detail_row: list[go.Figure] = []
    bus_before: dict = result.get("bus_violation_probability_before", {}) or {}
    bus_after: dict = result.get("bus_violation_probability_after", {}) or {}
    line_before: dict = result.get("line_violation_probability_before", {}) or {}
    line_after: dict = result.get("line_violation_probability_after", {}) or {}
    trafo_before: dict = result.get("trafo_violation_probability_before", {}) or {}
    trafo_after: dict = result.get("trafo_violation_probability_after", {}) or {}

    if bus_before or bus_after:
        buses = sorted(set(bus_before.keys()) | set(bus_after.keys()))
        buses = sorted(
            buses,
            key=lambda b: max(float(bus_before.get(b, 0.0)), float(bus_after.get(b, 0.0))),
            reverse=True,
        )[:12]
        before_vals = [100.0 * float(bus_before.get(b, 0.0)) for b in buses]
        after_vals = [100.0 * float(bus_after.get(b, 0.0)) for b in buses]

        fig_bus = go.Figure()
        fig_bus.add_trace(go.Bar(x=buses, y=before_vals, name="Before", marker_color=_C.VIOLATION))
        fig_bus.add_trace(go.Bar(x=buses, y=after_vals, name="After", marker_color=_C.OK))
        fig_bus.update_layout(
            title="Bus Violation Risk (Top 12)",
            xaxis_title="Bus",
            yaxis_title="Violation probability [%]",
            xaxis_tickangle=-45,
            barmode="group",
            height=360,
        )
        risk_detail_row.append(fig_bus)

    if line_before or line_after:
        lines = sorted(set(line_before.keys()) | set(line_after.keys()))
        lines = sorted(
            lines,
            key=lambda l: max(float(line_before.get(l, 0.0)), float(line_after.get(l, 0.0))),
            reverse=True,
        )[:12]
        before_vals = [100.0 * float(line_before.get(l, 0.0)) for l in lines]
        after_vals = [100.0 * float(line_after.get(l, 0.0)) for l in lines]

        fig_line = go.Figure()
        fig_line.add_trace(go.Bar(x=lines, y=before_vals, name="Before", marker_color=_C.VIOLATION))
        fig_line.add_trace(go.Bar(x=lines, y=after_vals, name="After", marker_color=_C.OK))
        fig_line.update_layout(
            title="Line Violation Risk (Top 12)",
            xaxis_title="Line",
            yaxis_title="Violation probability [%]",
            xaxis_tickangle=-45,
            barmode="group",
            height=360,
        )
        risk_detail_row.append(fig_line)

    if trafo_before or trafo_after:
        trafos = sorted(set(trafo_before.keys()) | set(trafo_after.keys()))
        trafos = sorted(
            trafos,
            key=lambda t: max(float(trafo_before.get(t, 0.0)), float(trafo_after.get(t, 0.0))),
            reverse=True,
        )[:12]
        before_vals = [100.0 * float(trafo_before.get(t, 0.0)) for t in trafos]
        after_vals = [100.0 * float(trafo_after.get(t, 0.0)) for t in trafos]

        fig_trafo = go.Figure()
        fig_trafo.add_trace(go.Bar(x=trafos, y=before_vals, name="Before", marker_color=_C.VIOLATION))
        fig_trafo.add_trace(go.Bar(x=trafos, y=after_vals, name="After", marker_color=_C.OK))
        fig_trafo.update_layout(
            title="Transformer Violation Risk (Top 12)",
            xaxis_title="Transformer",
            yaxis_title="Violation probability [%]",
            xaxis_tickangle=-45,
            barmode="group",
            height=360,
        )
        risk_detail_row.append(fig_trafo)

    if risk_detail_row:
        rows.append(risk_detail_row)

    return rows if rows else [_empty_figure("No robust flexibility data")]


# ---------------------------------------------------------------------------
# 4.x — PQ Flexibility Envelope
# ---------------------------------------------------------------------------

def render_flexibility_envelope(result: dict) -> list:
    """Two-figure PQ feasibility map for compute_flexibility_envelope.

    Figure 1 — Feasibility heatmap (green = feasible, red = infeasible,
                grey = no convergence). Capability curve arc overlaid.
    Figure 2 — Max bus voltage heatmap (RdYlGn_r colour scale) so the
                operator can see how close each (P,Q) point is to the
                voltage ceiling.

    Both figures mark the current base operating point with a star.
    Returned as [[fig1, fig2]] so app.py renders them side by side.
    """
    import math

    envelope = result.get("envelope", [])
    if not envelope:
        return [_empty_figure("No envelope data — run compute_flexibility_envelope first")]

    gen_name        = result.get("gen_name", "")
    base_point      = result.get("base_point", {})
    vm_upper        = result.get("vm_upper_pu", 1.05)
    vm_lower        = result.get("vm_lower_pu", 0.95)
    ts              = result.get("timestamp", "")
    safe_q          = result.get("safe_q_range_at_base_p") or result.get("safe_q_range_apart_from_them")
    pf_cap          = result.get("capability_curve_pf", 0.9)
    q_cap_at_base_p = result.get(
        "q_cap_at_base_p",
        base_point.get("p_mw", 0.0) * math.tan(math.acos(pf_cap)) if base_point else None,
    )

    stuck = result.get("violated_everywhere") or []

    # Build sorted unique axes
    p_vals = sorted(set(round(r["p_mw"],   4) for r in envelope))
    q_vals = sorted(set(round(r["q_mvar"], 4) for r in envelope))
    p_idx  = {p: i for i, p in enumerate(p_vals)}
    q_idx  = {q: i for i, q in enumerate(q_vals)}

    # z matrices: feasibility (0/1/-1), max_vm_pu, and min_vm_pu
    n_p, n_q = len(p_vals), len(q_vals)
    z_feas   = [[None] * n_p for _ in range(n_q)]
    z_vm     = [[None] * n_p for _ in range(n_q)]
    z_min_vm = [[None] * n_p for _ in range(n_q)]

    for r in envelope:
        pi = p_idx[round(r["p_mw"],   4)]
        qi = q_idx[round(r["q_mvar"], 4)]
        if not r.get("converged", True) and not r.get("feasible", False):
            z_feas[qi][pi] = -1          # grey: non-converged
        else:
            # With elements outside their limits throughout, the map shows what
            # the unit changes: within limits apart from them.
            ok = r.get("feasible_apart") if stuck else r.get("feasible")
            z_feas[qi][pi] = 1 if ok else 0
        z_vm[qi][pi]     = r.get("max_vm_pu")
        z_min_vm[qi][pi] = r.get("min_vm_pu")

    # ── Overlay curves ────────────────────────────────────────────────────
    # 1. MVA capability arc  (hardware limit): Q = sqrt(S_rated² − P²)
    #    This is a true circular arc — the inverter cannot operate outside it.
    # 2. PF=0.9 lines (grid-code limit): Q = P × tan(acos(0.9))
    #    Straight lines from origin; stricter at low P than the arc.
    tan_phi  = math.tan(math.acos(pf_cap))
    pg_max   = result.get("p_range", [0.0, max(p_vals)])[1]
    s_rated  = pg_max / pf_cap                  # S_rated = Pmax / 0.9
    cap_p    = [p for p in p_vals]

    # Capability arc (circular)
    arc_q_pos = [math.sqrt(max(0.0, s_rated**2 - p**2)) for p in cap_p]
    arc_q_neg = [-q for q in arc_q_pos]

    # PF=0.9 lines (linear)
    pf_q_pos  = [p * tan_phi for p in cap_p]
    pf_q_neg  = [-q for q in pf_q_pos]

    # A synchronous unit's capability is its own reactive limits, not a PF arc.
    unit_q = result.get("unit_q_limits_mvar")

    # Mark grid points outside the capability as infeasible (red)
    for qi, q in enumerate(q_vals):
        for pi, p in enumerate(p_vals):
            outside = (not unit_q[0] - 1e-6 <= q <= unit_q[1] + 1e-6) if unit_q else abs(q) > p * tan_phi + 1e-6
            if z_feas[qi][pi] != -1 and outside:
                z_feas[qi][pi] = 0

    def _add_overlays(fig, star_color="white"):
        if unit_q:
            for k, q in enumerate(unit_q):
                fig.add_trace(go.Scatter(
                    x=[min(p_vals), max(p_vals)], y=[q, q], mode="lines",
                    line=dict(color="rgba(80,80,80,0.8)", dash="solid", width=2),
                    name="Unit's reactive limits", legendgroup="qlim", showlegend=k == 0, hoverinfo="skip",
                ))
            if base_point:
                fig.add_trace(go.Scatter(
                    x=[base_point.get("p_mw")], y=[base_point.get("q_mvar")], mode="markers",
                    marker=dict(symbol="star", size=14, color=star_color, line=dict(color=_C.INK, width=1.5)),
                    name="Base operating point",
                ))
            return
        # MVA arc — solid grey, labelled; both pos+neg share a legendgroup so
        # clicking the legend entry toggles both lines simultaneously
        fig.add_trace(go.Scatter(
            x=cap_p, y=arc_q_pos, mode="lines",
            line=dict(color="rgba(80,80,80,0.8)", dash="solid", width=2),
            name="MVA capability arc", legendgroup="arc",
            showlegend=True, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=cap_p, y=arc_q_neg, mode="lines",
            line=dict(color="rgba(80,80,80,0.8)", dash="solid", width=2),
            legendgroup="arc", showlegend=False, hoverinfo="skip",
        ))
        # PF=0.9 lines — dashed, thinner
        fig.add_trace(go.Scatter(
            x=cap_p, y=pf_q_pos, mode="lines",
            line=dict(color="rgba(80,80,80,0.6)", dash="dash", width=1.2),
            name=f"PF={pf_cap} grid-code limit", legendgroup="pf",
            showlegend=True, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=cap_p, y=pf_q_neg, mode="lines",
            line=dict(color="rgba(80,80,80,0.6)", dash="dash", width=1.2),
            legendgroup="pf", showlegend=False, hoverinfo="skip",
        ))
        # Base operating point star
        if base_point:
            fig.add_trace(go.Scatter(
                x=[base_point.get("p_mw")], y=[base_point.get("q_mvar")],
                mode="markers",
                marker=dict(symbol="star", size=14, color=star_color,
                            line=dict(color=_C.INK, width=1.5)),
                name="Base operating point",
            ))
    colorscale_feas = [
        [0.0,  "#aec7e8"],   # -1 → grey (no convergence)
        [0.49, "#aec7e8"],
        [0.50, _C.VIOLATION],   #  0 → red (infeasible)
        [0.74, _C.VIOLATION],
        [0.75, _C.OK],   #  1 → green (feasible)
        [1.0,  _C.OK],
    ]

    fig1 = go.Figure()
    fig1.add_trace(go.Heatmap(
        x=p_vals, y=q_vals, z=z_feas,
        colorscale=colorscale_feas,
        showscale=False,
        zmin=-1, zmax=1,
        hovertemplate=(
            "P=%{x:.4f} MW, Q=%{y:.4f} MVAr<br>"
            "Feasible: %{z}<extra></extra>"
        ),
        name="Feasibility",
    ))
    _add_overlays(fig1, star_color="white")
    # Safe Q range bar — clipped to PF=0.9 grid-code limit at base P
    if safe_q and base_point:
        bar_y0 = safe_q[0]
        bar_y1 = safe_q[1]
        if q_cap_at_base_p is not None and not result.get("unit_q_limits_mvar"):
            bar_y0 = max(bar_y0, -q_cap_at_base_p)
            bar_y1 = min(bar_y1,  q_cap_at_base_p)
        fig1.add_shape(
            type="line",
            x0=base_point["p_mw"], x1=base_point["p_mw"],
            y0=bar_y0, y1=bar_y1,
            line=dict(color="white", width=3, dash="solid"),
        )

    title1 = f"PQ Feasibility Map — {gen_name}"
    if ts:
        title1 += f"<br><sup>{ts}</sup>"
    if stuck:
        # Green here means: within limits apart from what no output of the unit clears.
        title1 += "".join(f"<br><sup>{line}</sup>" for line in _wrapped(
            f"Green: within limits apart from {', '.join(stuck)}, which is outside its limits at every point "
            "(this unit cannot clear it)", 80).split("<br>"))
    if safe_q:
        title1 += (f"<br><sup>Safe Q at P={base_point.get('p_mw', '?'):.2f} MW"
                   + (" (apart from it)" if stuck else "")
                   + (f": about {safe_q[0]:.2f} Mvar" if abs(safe_q[1] - safe_q[0]) < 1e-6 else
                      f": {safe_q[0]:.2f} to {safe_q[1]:.2f} Mvar") + "</sup>")
    fig1.update_layout(
        title=_titled(title1),
        xaxis={"title": "P (MW)"},
        yaxis={"title": "Q (MVAr)"},
        **{**CHART_THEME, "margin": _title_margin(title1)},
        legend={"orientation": "h", "y": -0.15, "x": 0, "entrywidth": 220, "entrywidthmode": "pixels"},
    )

    # ── Figure 2: Max voltage heatmap ──────────────────────────────────────
    fig2 = go.Figure()
    fig2.add_trace(go.Heatmap(
        x=p_vals, y=q_vals, z=z_vm,
        colorscale="RdYlGn_r",
        colorbar=dict(title="max Vm (p.u.)", thickness=12, x=1.0),
        zmin=1.0, zmax=vm_upper + 0.01,
        hovertemplate=(
            "P=%{x:.4f} MW, Q=%{y:.4f} MVAr<br>"
            "max Vm=%{z:.4f} p.u.<extra></extra>"
        ),
        name="Max bus voltage",
    ))
    _add_overlays(fig2, star_color=_C.INK)
    fig2.update_layout(
        title=f"System Max Bus Voltage — {gen_name} PQ Sweep" + (f"<br><sup>{ts}</sup>" if ts else ""),
        xaxis={"title": "P (MW)"},
        yaxis={"title": "Q (MVAr)"},
        legend=dict(x=0.01, y=0.99, xanchor="left", yanchor="top",
                    bgcolor="rgba(255,255,255,0.75)", bordercolor="rgba(0,0,0,0.2)",
                    borderwidth=1),
        **CHART_THEME,
    )

    # ── Figure 3: Min voltage heatmap ───────────────────────────────────────
    # RdYlGn (not reversed): green at 1.0 (nominal), red at vm_lower (undervoltage)
    fig3 = go.Figure()
    fig3.add_trace(go.Heatmap(
        x=p_vals, y=q_vals, z=z_min_vm,
        colorscale="RdYlGn",
        colorbar=dict(title="min Vm (p.u.)", thickness=12, x=1.0),
        zmin=vm_lower - 0.01, zmax=1.0,
        hovertemplate=(
            "P=%{x:.4f} MW, Q=%{y:.4f} MVAr<br>"
            "min Vm=%{z:.4f} p.u.<extra></extra>"
        ),
        name="Min bus voltage",
    ))
    _add_overlays(fig3, star_color=_C.INK)
    fig3.update_layout(
        title=f"System Min Bus Voltage — {gen_name} PQ Sweep" + (f"<br><sup>{ts}</sup>" if ts else ""),
        xaxis={"title": "P (MW)"},
        yaxis={"title": "Q (MVAr)"},
        legend=dict(x=0.01, y=0.99, xanchor="left", yanchor="top",
                    bgcolor="rgba(255,255,255,0.75)", bordercolor="rgba(0,0,0,0.2)",
                    borderwidth=1),
        **CHART_THEME,
    )

    return [[fig1, fig2, fig3]]



def render_hosting_capacity(result: dict) -> list[go.Figure]:
    """Render hosting capacity with deterministic/probabilistic-specific views."""
    if result.get("error"):
        return [_empty_figure(str(result["error"]), color=_C.VIOLATION)]

    mode_name = str(result.get("mode", "deterministic")).strip().lower()
    scan_scope = str(result.get("scan_scope") or "single_bus").strip().lower()
    if mode_name == "deterministic" and scan_scope == "all_buses":
        bus_results = result.get("bus_results") or []
        if not bus_results:
            return [_empty_figure("No all-bus hosting data available")]

        rows_flat: list[dict] = []
        for bus_entry in bus_results:
            bus_name = str(bus_entry.get("bus", ""))
            bus_idx = bus_entry.get("bus_index", None)
            for mode_row in bus_entry.get("results") or []:
                rows_flat.append(
                    {
                        "bus": bus_name,
                        "bus_index": bus_idx,
                        "q_mode": str(mode_row.get("q_mode", "")),
                        "hosting_capacity_mw": float(mode_row.get("hosting_capacity_mw", 0.0) or 0.0),
                        "binding": str((mode_row.get("binding_constraint") or {}).get("type", "none")),
                    }
                )

        if not rows_flat:
            return [_empty_figure("No all-bus hosting data available")]

        mode_order = ["unity", "fixed_pf", "reactive_proxy"]
        available_modes = [m for m in mode_order if any(r["q_mode"] == m for r in rows_flat)]
        if not available_modes:
            available_modes = sorted({str(r["q_mode"]) for r in rows_flat})

        rows_by_mode = {
            m: {r["bus"]: r for r in rows_flat if r["q_mode"] == m}
            for m in available_modes
        }

        default_sort_mode = "fixed_pf" if "fixed_pf" in available_modes else available_modes[0]
        ordered_buses = sorted(
            rows_by_mode[default_sort_mode].keys(),
            key=lambda b: rows_by_mode[default_sort_mode][b]["hosting_capacity_mw"],
            reverse=True,
        )
        top_buses = ordered_buses[: min(20, len(ordered_buses))]

        fig_rank = go.Figure()
        mode_colors = {
            "unity": _C.TEAL,
            "fixed_pf": _C.OK,
            "reactive_proxy": _C.VIOLATION,
        }
        for m in available_modes:
            mode_map = rows_by_mode[m]
            x_vals = [float(mode_map[b]["hosting_capacity_mw"]) if b in mode_map else 0.0 for b in top_buses]
            bindings = [str(mode_map[b]["binding"]) if b in mode_map else "none" for b in top_buses]
            fig_rank.add_trace(go.Bar(
                x=x_vals,
                y=top_buses,
                orientation="h",
                marker_color=mode_colors.get(m, _C.OK),
                customdata=bindings,
                hovertemplate=(
                    "Mode: " + m + "<br>Bus: %{y}<br>Hosting capacity: %{x:.3f} MW"
                    "<br>Binding: %{customdata}<extra></extra>"
                ),
                name=m,
            ))

        ts = str(result.get("timestamp", ""))
        subtitle = f"<br><sup>{ts} | legend toggles q-handling modes</sup>" if ts else "<br><sup>legend toggles q-handling modes</sup>"
        fig_rank.update_layout(
            title=f"Deterministic Hosting Capacity Ranking — All Buses{subtitle}",
            xaxis={"title": "Hosting capacity [MW]"},
            yaxis={"title": "Bus", "autorange": "reversed"},
            barmode="group",
            legend={"title": {"text": "Q-handling mode"}},
            **CHART_THEME,
        )

        per_mode_avg = []
        for m in mode_order:
            vals = [r["hosting_capacity_mw"] for r in rows_flat if r["q_mode"] == m]
            if vals:
                per_mode_avg.append({"q_mode": m, "avg": float(sum(vals) / len(vals))})

        fig_mode = go.Figure()
        if per_mode_avg:
            fig_mode.add_trace(go.Bar(
                x=[r["q_mode"] for r in per_mode_avg],
                y=[r["avg"] for r in per_mode_avg],
                marker_color=[_C.TEAL, _C.OK, _C.VIOLATION][: len(per_mode_avg)],
                text=[f"{r['avg']:.2f} MW" for r in per_mode_avg],
                textposition="outside",
                name="Average hosting",
            ))
        fig_mode.update_layout(
            title="Average Hosting Capacity by Reactive Strategy (All Buses)",
            xaxis={"title": "Reactive strategy"},
            yaxis={"title": "Average hosting capacity [MW]"},
            **CHART_THEME,
        )

        return [fig_rank, fig_mode]

    rows = result.get("results") or []
    if not rows:
        return [_empty_figure("No hosting capacity data available")]

    modes = [str(r.get("q_mode", "")) for r in rows]
    capacities = [float(r.get("hosting_capacity_mw", 0.0) or 0.0) for r in rows]
    bindings = [
        str((r.get("binding_constraint") or {}).get("type", "none"))
        for r in rows
    ]
    risk_vals = [float(r.get("p_any_violation_at_best", 0.0) or 0.0) for r in rows]
    boundary_risk_vals = [
        (r.get("binding_constraint") or {}).get("sample_probability", None)
        for r in rows
    ]
    n_conv = [int(r.get("n_converged", 0) or 0) for r in rows]
    n_samples = [int(r.get("n_samples", 0) or 0) for r in rows]
    uncertainty_scope = str(result.get("uncertainty_scope") or "")
    risk_threshold = result.get("risk_threshold")
    mode_color_map = {
        "unity": _C.TEAL,
        "fixed_pf": _C.OK,
        "reactive_proxy": _C.VIOLATION,
        "voltage_control": _C.VIOLATION,
    }

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=modes,
        y=capacities,
        marker_color=[mode_color_map.get(str(m).strip().lower(), _C.OK) for m in modes],
        text=[f"{v:.2f} MW" for v in capacities],
        textposition="outside",
        customdata=bindings,
        hovertemplate=(
            "Mode: %{x}<br>Hosting capacity: %{y:.3f} MW"
            "<br>Binding: %{customdata}<extra></extra>"
        ),
        name="Hosting capacity",
    ))

    bus_label = str(result.get("bus", "bus"))
    ts = str(result.get("timestamp", ""))
    subtitle_bits = [ts] if ts else []
    if mode_name == "probabilistic":
        if risk_threshold is not None:
            subtitle_bits.append(f"risk ≤ {float(risk_threshold):.1%}")
        if uncertainty_scope:
            subtitle_bits.append(uncertainty_scope.replace("_", " "))
        if result.get("synthetic_uncertainty"):
            subtitle_bits.append("synthetic uncertainty")
    subtitle = f"<br><sup>{' | '.join(subtitle_bits)}</sup>" if subtitle_bits else ""
    fig.update_layout(
        title=f"{'Probabilistic' if mode_name == 'probabilistic' else 'Deterministic'} Hosting Capacity — {bus_label}{subtitle}",
        xaxis={"title": "Reactive strategy"},
        yaxis={"title": "Hosting capacity [MW]"},
        **CHART_THEME,
    )

    for i, mode in enumerate(modes):
        binding_text = str(bindings[i]).strip().lower()
        if binding_text in {"", "none"}:
            continue
        fig.add_annotation(
            x=mode,
            y=capacities[i],
            text=f"{bindings[i]}",
            yshift=18,
            showarrow=False,
            font={"size": 11, "color": "#555"},
        )

    if mode_name != "probabilistic":
        return [fig]

    mode_color_map = {
        "unity": _C.TEAL,
        "fixed_pf": _C.OK,
        "reactive_proxy": _C.VIOLATION,
    }
    risk_mode_colors = [mode_color_map.get(str(m).strip().lower(), "#495057") for m in modes]

    fig_risk = go.Figure()
    fig_risk.add_trace(go.Bar(
        x=modes,
        y=risk_vals,
        marker={
            "color": risk_mode_colors,
            "pattern": {"shape": "/", "fgcolor": _C.INK, "size": 7, "solidity": 0.22},
            "line": {"color": _C.INK, "width": 1.0},
        },
        opacity=0.55,
        text=[f"{v:.1%}" for v in risk_vals],
        textposition="outside",
        customdata=list(zip(bindings, n_conv, n_samples)),
        hovertemplate=(
            "Mode: %{x}<br>P(any violation) at accepted best: %{y:.2%}"
            "<br>Binding: %{customdata[0]}"
            "<br>Converged samples: %{customdata[1]}/%{customdata[2]}<extra></extra>"
        ),
        name="Accepted best risk",
    ))
    fig_risk.add_trace(go.Bar(
        x=modes,
        y=boundary_risk_vals,
        marker={
            "color": risk_mode_colors,
            "pattern": {"shape": "x", "fgcolor": _C.INK, "size": 7, "solidity": 0.38},
            "line": {"color": _C.INK, "width": 1.0},
        },
        opacity=0.95,
        text=[
            (f"{float(v):.1%}" if v is not None else "n/a")
            for v in boundary_risk_vals
        ],
        textposition="outside",
        customdata=bindings,
        hovertemplate=(
            "Mode: %{x}<br>P(any violation) at first infeasible boundary: %{y:.2%}"
            "<br>Binding: %{customdata}<extra></extra>"
        ),
        name="First infeasible risk",
    ))
    if risk_threshold is not None:
        fig_risk.add_hline(
            y=float(risk_threshold),
            line_dash="dot",
            line_color=_C.VIOLATION,
            annotation_text=f"risk threshold {float(risk_threshold):.1%}",
            annotation_position="top left",
        )
    fig_risk.update_layout(
        title=f"Boundary Risk Check — {bus_label}{subtitle}",
        xaxis={"title": "Reactive strategy"},
        yaxis={"title": "Violation probability"},
        barmode="group",
        **CHART_THEME,
    )

    return [fig, fig_risk]


# ---------------------------------------------------------------------------
