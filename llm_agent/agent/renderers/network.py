"""renderers/network.py — Network map, proposal diffs, and proposal comparison charts."""

from __future__ import annotations

import math

import plotly.graph_objects as go

from ..network_map import MARKER_PX, NetworkMap
from .theme import (
    CHART_THEME,
    _C,
    _empty_figure,
    _float_or_none,
    _safe_labels,
)

def render_network_comparison(result: dict) -> list[go.Figure]:
    """compare_networks: what a proposal changes against the base.

    Security assessment — the largest voltage changes and the largest loading
    changes (proposal − base), one chart each. N-1 screen — outages that cause
    violations on one network and not the other. Increases are teal, decreases
    purple; the title names the proposal and the timestamp, so a chart can
    never be read as the base on its own.
    """
    if result.get("several"):
        return _render_several_comparisons(result)
    net = result.get("network") or {}
    ref = net.get("compared_with") or "base"
    where = f"{net.get('id', 'proposal')} − {ref} at {str(result.get('timestamp', '?'))[:16]}"
    figures: list[go.Figure] = []

    def bars(rows, title, unit, fmt):
        rows = [r for r in rows or [] if _float_or_none(r.get("change")) is not None]
        if not rows:
            return
        rows = sorted(rows, key=lambda r: abs(r["change"]))
        fig = go.Figure(go.Bar(
            x=[r["change"] for r in rows], y=_safe_labels([r["element"] for r in rows], "Element"),
            orientation="h",
            marker_color=[_C.TEAL if r["change"] > 0 else _C.PURPLE for r in rows],
            customdata=[[r.get("base"), r.get("proposal")] for r in rows],
            hovertemplate="%{y}: %{customdata[0]:" + fmt + "} → %{customdata[1]:" + fmt
                          + "} " + unit + "<extra></extra>",
        ))
        fig.update_layout(**CHART_THEME, title=f"{title} ({where})",
                          xaxis_title=f"Change ({unit})", yaxis_title="",
                          height=max(220, 40 * len(rows) + 120))
        figures.append(fig)

    if result.get("study") == "scan":
        series = result.get("series") or {}
        stamps = series.get("timestamps") or []
        if not stamps:
            return [_empty_figure(f"No ticks scanned ({where})")]
        limits = result.get("thresholds_used") or {}
        window = result.get("window") or {}
        span = f"{net.get('id', 'proposal')} vs {ref} · {window.get('start', '?')[:16]} → {window.get('end', '?')[:16]}"
        for key, title, unit, limit_key in (
                ("min_vm", "Lowest bus voltage", "p.u.", "vm_lower_pu"),
                ("max_line_loading", "Highest line loading", "%", "max_line_loading_pct")):
            fig = go.Figure([
                go.Scatter(x=stamps, y=series.get(f"base_{key}"), name=ref, mode="lines",
                           line=dict(color=_C.NEUTRAL, width=1.5)),
                go.Scatter(x=stamps, y=series.get(f"proposal_{key}"), name=net.get("id", "proposal"),
                           mode="lines", line=dict(color=_C.PRIMARY, width=2)),
            ])
            limit = _float_or_none(limits.get(limit_key))
            if limit is not None:
                fig.add_hline(y=limit, line=dict(color=_C.VIOLATION, dash="dash", width=1),
                              annotation_text="limit", annotation_position="top left")
            fig.update_layout(**CHART_THEME, title=f"{title} over time ({span})",
                              yaxis_title=unit, xaxis_title="", hovermode="x unified")
            figures.append(fig)
        return figures

    if result.get("study") == "opf":
        units = result.get("units") or []
        if not units:
            b, p = result.get("base") or {}, result.get("proposal") or {}
            text = (f"No unit is moved on either network ({where})" if b.get("feasible") and p.get("feasible")
                    else f"Corrective dispatch — base: {b.get('status')}, proposal: {p.get('status')} ({where})")
            return [_empty_figure(text)]
        names = _safe_labels([u["element"] for u in units], "Unit")
        fig = go.Figure([
            go.Bar(name=ref, y=names, x=[u["base_dP_mw"] for u in units], orientation="h",
                   marker_color=_C.NEUTRAL),
            go.Bar(name=net.get("id", "proposal"), y=names, x=[u["proposal_dP_mw"] for u in units],
                   orientation="h", marker_color=_C.PRIMARY),
        ])
        fig.update_layout(**CHART_THEME, barmode="group",
                          title=f"Corrective redispatch by unit ({where})",
                          xaxis_title="Change in active power (MW)", yaxis_title="",
                          height=max(240, 46 * len(units) + 140))
        return [fig]

    if result.get("study") == "n1":
        def per_outage(rows):
            counts: dict[str, int] = {}
            for r in rows or []:
                counts[str(r.get("outage"))] = counts.get(str(r.get("outage")), 0) + 1
            return counts
        new, gone = per_outage(result.get("new_violations")), per_outage(result.get("resolved_violations"))
        outages = sorted(set(new) | set(gone), key=lambda o: new.get(o, 0) - gone.get(o, 0))
        if not outages:
            return [_empty_figure(f"Same N-1 violations on both networks ({where})", _C.OK)]
        fig = go.Figure([
            go.Bar(name="New on the proposal", y=outages, x=[new.get(o, 0) for o in outages],
                   orientation="h", marker_color=_C.VIOLATION),
            go.Bar(name="Resolved by the proposal", y=outages, x=[-gone.get(o, 0) for o in outages],
                   orientation="h", marker_color=_C.OK),
        ])
        fig.update_layout(**CHART_THEME, barmode="relative",
                          title=f"N-1 violations by outage ({where})",
                          xaxis_title="Violations (new → right, resolved ← left)", yaxis_title="",
                          height=max(240, 40 * len(outages) + 140))
        return [fig]

    bars(result.get("largest_voltage_changes"), "Largest voltage changes", "p.u.", ".4f")
    bars((result.get("largest_line_loading_changes") or []) + (result.get("largest_trafo_loading_changes") or []),
         "Largest loading changes", "%", ".1f")
    return figures or [_empty_figure(f"No measurable change ({where})")]


def _render_several_comparisons(result: dict) -> list[go.Figure]:
    """compare_networks with several proposals: the ranking table as bars
    (one chart per figure, every network side by side, the reference grey),
    or — for a scan — every network's curve over the window on one chart."""
    ref = result.get("compared_with") or "base"
    comparisons = [c for c in result.get("comparisons") or [] if isinstance(c, dict)]
    study = result.get("study")
    when = str(result.get("timestamp") or "")[:16]
    if study == "opf":
        return [fig for c in comparisons for fig in render_network_comparison(c)]
    if study == "scan":
        if not comparisons:
            return [_empty_figure("No proposals compared")]
        first = comparisons[0].get("series") or {}
        limits = comparisons[0].get("thresholds_used") or {}
        figures = []
        for key, title, unit, limit_key in (
                ("min_vm", "Lowest bus voltage", "p.u.", "vm_lower_pu"),
                ("max_line_loading", "Highest line loading", "%", "max_line_loading_pct")):
            traces = [go.Scatter(x=first.get("timestamps"), y=first.get(f"base_{key}"), name=ref, mode="lines",
                                 line=dict(color=_C.NEUTRAL, width=1.5))]
            for c in comparisons:
                series = c.get("series") or {}
                traces.append(go.Scatter(x=series.get("timestamps"), y=series.get(f"proposal_{key}"),
                                         name=(c.get("network") or {}).get("id", "proposal"), mode="lines"))
            fig = go.Figure(traces)
            limit = _float_or_none(limits.get(limit_key))
            if limit is not None:
                fig.add_hline(y=limit, line=dict(color=_C.VIOLATION, dash="dash", width=1),
                              annotation_text="limit", annotation_position="top left")
            fig.update_layout(**CHART_THEME, title=f"{title} over time (proposals vs {ref})",
                              yaxis_title=unit, xaxis_title="", hovermode="x unified")
            figures.append(fig)
        return figures
    rows = [r for r in result.get("table") or [] if isinstance(r, dict)]
    if not rows:
        return [_empty_figure("No proposals compared")]
    names = _safe_labels([str(r.get("network")) for r in rows], "Network")
    colours = [_C.NEUTRAL if r.get("role") == "reference" else _C.PRIMARY for r in rows]
    metrics = (("total_outages_causing_violations", "Outages causing violations", ""),
               ("total_violations", "Violations under single outages", "")) if study == "n1" else (
               ("total_violations", "Violations", ""),
               ("min_vm_pu", "Lowest bus voltage", "p.u."),
               ("max_line_loading_pct", "Highest line loading", "%"))
    figures = []
    for key, title, unit in metrics:
        values = [_float_or_none(r.get(key)) for r in rows]
        if all(v is None for v in values):
            continue
        fig = go.Figure(go.Bar(x=names, y=values, marker_color=colours,
                               hovertemplate="%{x}: %{y}" + (f" {unit}" if unit else "") + "<extra></extra>"))
        fig.update_layout(**CHART_THEME, title=f"{title} by network ({study.upper()} at {when})",
                          yaxis_title=unit or "count", xaxis_title="")
        if key == "min_vm_pu":
            fig.update_yaxes(range=[min(v for v in values if v is not None) - 0.02,
                                    max(v for v in values if v is not None) + 0.01])
        figures.append(fig)
    return figures or [_empty_figure("No figures to compare")]



# ---------------------------------------------------------------------------
# Network map
#
# The system as a picture. Positions come from `network_map`, which has to
# know how large things are drawn — so marker sizes live there and are only
# read here.
#
# Design positions, all deliberate:
#   * Voltage is the bus fill; loading is the branch width and colour. The two
#     quantities read first, and they do not compete for one channel.
#   * A bus with no measured voltage is hollow, never a shade. A near-nominal
#     voltage sits at the pale middle of a diverging scale, so colouring the
#     unmeasured ones made "healthy" and "no data" identical.
#   * Violations get a ring rather than a colour, so how far out a bus is
#     stays readable.
#   * Generation and demand are separate marks, sized by the square root of
#     magnitude so one large unit does not erase the small ones.
# ---------------------------------------------------------------------------

_VOLTAGE_SCALE = [
    [0.00, "#2166ac"], [0.35, "#92c5de"], [0.50, "#eef0f2"],
    [0.65, "#f4a582"], [1.00, _C.VIOLATION],
]
_LOADING_BANDS = ((60.0, "#4d9221", "≤ 60 % loaded"),
                  (90.0, _C.WARN, "60–90 %"),
                  (float("inf"), _C.VIOLATION, "> 90 %"))
_UNMEASURED_EDGE = "#b8b8b8"
# Above the network's own loading limit — a violation, not just "heavily
# loaded". 91 % and 160 % used to share the "> 90 %" band.
_OVER_LIMIT_EDGE = "#67001f"
_OUT_OF_SERVICE = "#d4d4d4"
_EXTERNAL = "#3f3f46"
_GENERATION = "#1b7837"
_DEMAND = "#762a83"

_MAX_LABELS = 28
_FONT_PX = 10
_PLOT_PX = 660

# Where a label sits relative to its marker, in units of
# (half-marker, half-width, half-height).
_PLACEMENTS = {
    "middle right": (1.0, 1.0, 0.0, 0.0), "middle left": (-1.0, -1.0, 0.0, 0.0),
    "top center": (0.0, 0.0, 1.0, 1.0), "bottom center": (0.0, 0.0, -1.0, -1.0),
    "top right": (0.7, 1.0, 0.7, 1.0), "top left": (-0.7, -1.0, 0.7, 1.0),
    "bottom right": (0.7, 1.0, -0.7, -1.0), "bottom left": (-0.7, -1.0, -0.7, -1.0),
}
_BY_ANGLE = ("middle right", "top right", "top center", "top left",
             "middle left", "bottom left", "bottom center", "bottom right")


def _band_label(edge) -> str:
    """Which legend group a branch belongs to."""
    kind = "transformer" if edge.kind == "trafo" else "line"
    if not edge.in_service:
        return f"{kind}, out of service"
    if edge.loading_pct is None:
        return f"{kind}, not measured"
    for threshold, _, label in _LOADING_BANDS:
        if edge.loading_pct < threshold:
            return f"{kind} {label}"
    return f"{kind} {_LOADING_BANDS[-1][2]}"


def _loading_colour(loading):
    if loading is None:
        return _UNMEASURED_EDGE
    for threshold, colour, _ in _LOADING_BANDS:
        if loading < threshold:
            return colour
    return _LOADING_BANDS[-1][1]


def _blend(a: str, b: str, t: float) -> str:
    ar, ag, ab = (int(a[i:i + 2], 16) for i in (1, 3, 5))
    br, bg, bb = (int(b[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % (round(ar + (br - ar) * t), round(ag + (bg - ag) * t),
                              round(ab + (bb - ab) * t))


def _voltage_colour(vm_pu: float, lower: float, upper: float) -> str:
    span = max(upper - 1.0, 1.0 - lower, 1e-6)
    fraction = min(1.0, max(0.0, 0.5 + (vm_pu - 1.0) / (2 * span)))
    for (p0, c0), (p1, c1) in zip(_VOLTAGE_SCALE, _VOLTAGE_SCALE[1:]):
        if fraction <= p1:
            return _blend(c0, c1, 0.0 if p1 == p0 else (fraction - p0) / (p1 - p0))
    return _VOLTAGE_SCALE[-1][1]


def _label_box(x, y, placement, half, width, height):
    fx, wx, fy, hy = _PLACEMENTS[placement]
    cx = x + fx * half + wx * width / 2
    cy = y + fy * half + hy * height / 2
    return (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)


def _hits(box, others) -> bool:
    return any(box[0] < o[2] and o[0] < box[2] and box[1] < o[3] and o[1] < box[3]
               for o in others)


def _place_labels(xs, ys, names, sizes, ranked, obstacles, per_px):
    """Keep the names that fit, trying every position around each marker.

    A budget alone was not enough: a distribution bus sits close to the
    substation it hangs off, so both names landed in the same few pixels.
    Markers count as obstacles too — otherwise a label covers the very bus it
    is naming, or the triangle showing what that bus injects.
    """
    if not xs:
        return names, "top center", 0
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    taken, kept = list(obstacles), {}

    for _, _, slot in sorted(ranked)[:_MAX_LABELS]:
        text = names[slot]
        if not text:
            continue
        width = len(text) * 0.55 * _FONT_PX * per_px
        height = 1.25 * _FONT_PX * per_px
        half = (sizes[slot] / 2 + 3) * per_px
        angle = math.degrees(math.atan2(ys[slot] - cy, xs[slot] - cx))
        start = int(round(angle / 45.0)) % 8
        for step in (0, 1, -1, 2, -2, 3, -3, 4):
            placement = _BY_ANGLE[(start + step) % 8]
            box = _label_box(xs[slot], ys[slot], placement, half, width, height)
            if not _hits(box, taken):
                taken.append(box)
                kept[slot] = placement
                break

    return ([name if slot in kept else "" for slot, name in enumerate(names)],
            [kept.get(slot, "top center") for slot in range(len(names))],
            sum(1 for _, _, slot in ranked if names[slot] and slot not in kept))


def render_network_map(network: NetworkMap, positions: dict, *,
                       vm_lower: float = 0.95, vm_upper: float = 1.05,
                       highlight: set | None = None,
                       subtitle: str = "",
                       max_loading: float | None = None) -> go.Figure:
    """The loaded network, coloured by whatever state has been joined onto it."""
    highlight = highlight or set()
    measured = any(n.vm_pu is not None for n in network.nodes.values())
    drawn = [n for n in network.nodes.values() if n.index in positions]
    if not drawn:
        return _empty_figure("No network to draw")

    xs = [positions[n.index][0] for n in drawn]
    ys = [positions[n.index][1] for n in drawn]
    span = max(max(ys) - min(ys), max(xs) - min(xs)) or 1.0
    per_px = span / _PLOT_PX
    power_offset = 0.022 * span

    traces: list[go.Scatter] = []
    hover_x, hover_y, hover_text = [], [], []
    # Batch edges sharing (group, colour, quantised width, dash) into one
    # Scatter trace with None separators: cuts hundreds of traces down to ~6–12
    # while preserving interactive legend toggling per group.
    edge_batches: dict[tuple[str, str, float, str], tuple[list, list]] = {}

    for edge in network.edges:
        if edge.from_bus not in positions or edge.to_bus not in positions:
            continue
        x0, y0 = positions[edge.from_bus]
        x1, y1 = positions[edge.to_bus]
        over = False
        if edge.kind == "ext_grid":
            colour, width, detail = _EXTERNAL, 3.0, "external connection"
        else:
            colour = _OUT_OF_SERVICE if not edge.in_service else _loading_colour(edge.loading_pct)
            width = 1.6 if edge.loading_pct is None else 1.6 + 3.4 * min(edge.loading_pct, 120.0) / 120.0
            detail = ("not measured" if edge.loading_pct is None
                      else f"{edge.loading_pct:.1f}% loaded")
            # Over the limit, or named among the violations: drawn as one. The
            # highlight used to reach buses only, so an overloaded line looked
            # like any other heavily loaded one.
            over = (edge.in_service and (
                edge.name in highlight
                or (max_loading is not None and edge.loading_pct is not None
                    and edge.loading_pct > max_loading)))
            if over:
                colour, width = _OVER_LIMIT_EDGE, max(width, 5.5)
                detail += f" — over the {max_loading:g} % limit" if max_loading else " — violation"

        # Every legend entry is a real trace in a group, so clicking one hides
        # the branches it describes. They used to be empty placeholder traces:
        # the key looked interactive, and clicking it did nothing at all.
        if edge.kind == "ext_grid":
            group = "external"
        elif over:
            group = f"{'transformer' if edge.kind == 'trafo' else 'line'} over its limit"
        else:
            group = _band_label(edge)
        dash = "dot" if edge.kind == "trafo" else "solid"
        q_width = round(width * 2.0) / 2.0
        bkey = (group, colour, q_width, dash)
        bx, by = edge_batches.setdefault(bkey, ([], []))
        bx.extend((x0, x1, None))
        by.extend((y0, y1, None))
        # A two-point line answers the cursor only at its endpoints, so
        # hovering the middle of a branch did nothing at all.
        label = (f"<b>{edge.name}</b><br>{edge.kind} · {detail}"
                 + ("" if edge.in_service else "<br>out of service"))
        for fraction in (0.2, 0.35, 0.5, 0.65, 0.8):
            hover_x.append(x0 + (x1 - x0) * fraction)
            hover_y.append(y0 + (y1 - y0) * fraction)
            hover_text.append(label)

    shown_groups: set[str] = set()
    for (group, colour, q_width, dash), (bx, by) in edge_batches.items():
        first = group not in shown_groups
        shown_groups.add(group)
        traces.append(go.Scatter(
            x=bx, y=by, mode="lines", hoverinfo="skip",
            legendgroup=group, showlegend=first, name=group,
            line=dict(color=colour, width=q_width, dash=dash),
        ))

    if hover_x:
        traces.append(go.Scatter(
            x=hover_x, y=hover_y, mode="markers", showlegend=False,
            marker=dict(size=14, color="rgba(0,0,0,0)"),
            hoverinfo="text", hovertext=hover_text,
        ))

    fills, outlines, widths, sizes, hovers, names, symbols, ranked, obstacles = (
        [], [], [], [], [], [], [], [], [])
    states: list[str] = []
    for slot, node in enumerate(drawn):
        flagged = node.name in highlight
        if node.kind == "external":
            symbols.append("square")
            fills.append(_EXTERNAL)
            states.append("external grid (slack)")
        elif not node.in_service:
            symbols.append("circle")
            fills.append(_OUT_OF_SERVICE)
            states.append("out of service")
        elif node.vm_pu is None:
            # Hollow, not pale: a near-nominal voltage sits at the white middle
            # of the scale, so colouring the unmeasured made "healthy" and "no
            # data" look the same.
            symbols.append("circle-open")
            fills.append(_UNMEASURED_EDGE)
            states.append("no measurement")
        else:
            symbols.append("circle")
            fills.append(_voltage_colour(node.vm_pu, vm_lower, vm_upper))
            states.append("violating" if flagged else "measured")

        outlines.append("#111111" if flagged else "#5b5b5b")
        widths.append(3.0 if flagged else 1.0)
        size = MARKER_PX.get(node.kind, 10) * network.marker_scale
        sizes.append(size + 3 if flagged else size)

        if node.kind == "external":
            flow = ("" if not node.gen_mw else
                    f"<br>{'exporting' if node.gen_mw < 0 else 'importing'} "
                    f"{abs(node.gen_mw):.2f} MW")
            hovers.append(f"<b>{node.name}</b><br>external grid (slack)"
                          f"<br>{node.vn_kv:g} kV{flow}")
        else:
            voltage = "not measured" if node.vm_pu is None else f"{node.vm_pu:.4f} pu"
            hovers.append(
                f"<b>{node.name}</b><br>{node.kind} · {node.vn_kv:g} kV · bus {node.index}"
                f"<br>V = {voltage}"
                + (f"<br>load {node.load_mw:.2f} MW" if node.load_mw else "")
                + (f"<br>gen {node.gen_mw:.2f} MW" if node.gen_mw else "")
                + ("<br><b>violating</b>" if flagged else "")
                + ("" if node.in_service else "<br>out of service"))

        names.append(node.name)
        ranked.append((
            0 if node.kind in ("slack", "external") else
            1 if flagged else 2 if node.kind == "substation" else
            3 if node.kind == "distribution" else 4,
            -(abs(node.load_mw) + abs(node.gen_mw)), slot,
        ))
        half = (sizes[slot] / 2 + 3) * per_px
        up = power_offset + 9 * per_px if node.gen_mw else 0.0
        down = power_offset + 9 * per_px if node.load_mw else 0.0
        obstacles.append((xs[slot] - half, ys[slot] - half - down,
                          xs[slot] + half, ys[slot] + half + up))

    labels, placements, dropped = _place_labels(
        xs, ys, names, sizes, ranked, obstacles, per_px)

    # Buses are split by state rather than drawn as one trace with per-point
    # styling. Plotly's legend toggles whole traces, so a single trace would
    # give a key that cannot filter anything — and a legend that mixes items
    # which respond with items which do not is worse than one that does
    # neither.
    for state in ("violating", "measured", "no measurement",
                  "out of service", "external grid (slack)"):
        members = [slot for slot, node in enumerate(drawn) if states[slot] == state]
        if not members:
            continue
        traces.append(go.Scatter(
            x=[xs[i] for i in members], y=[ys[i] for i in members],
            mode="markers+text", legendgroup=state, showlegend=True, name=state,
            marker=dict(size=[sizes[i] for i in members],
                        color=[fills[i] for i in members],
                        symbol=[symbols[i] for i in members],
                        line=dict(color=[outlines[i] for i in members],
                                  width=[widths[i] for i in members])),
            text=[labels[i] for i in members],
            textposition=[placements[i] for i in members],
            textfont=dict(size=_FONT_PX, color="#333"),
            hoverinfo="text", hovertext=[hovers[i] for i in members],
        ))

    traces.extend(_power_traces(drawn, positions, power_offset))
    if measured:
        traces.append(go.Scatter(
            x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
            marker=dict(size=0.1, color=[vm_lower, vm_upper], colorscale=_VOLTAGE_SCALE,
                        cmin=vm_lower, cmax=vm_upper, showscale=True,
                        # Anchored to the bottom: the legend grows downward
                        # from the top and a centred bar ran straight into it.
                        colorbar=dict(title=dict(text="V (pu)", side="right"),
                                      thickness=12, len=0.38, x=1.02,
                                      y=0.0, yanchor="bottom",
                                      tickvals=[vm_lower, 1.0, vm_upper]))))

    title = f"<b>{network.name}</b>"
    if subtitle:
        title += f"<br><span style='font-size:12px;color:#666'>{subtitle}</span>"

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left"),
        hovermode="closest", plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=28, r=190, t=72, b=44), height=680,
        legend=dict(orientation="v", x=1.02, y=1.0, xanchor="left", yanchor="top",
                    bgcolor="rgba(255,255,255,0)", borderwidth=0,
                    font=dict(family="Helvetica Neue, Arial, sans-serif", size=11, color="#4B5563"),
                    itemsizing="constant"),
        xaxis=dict(visible=False, showgrid=False, zeroline=False),
        # Equal aspect: stretching one axis would misrepresent the shape.
        yaxis=dict(visible=False, showgrid=False, zeroline=False,
                   scaleanchor="x", scaleratio=1),
        annotations=[dict(
            # Said on the figure: a force-directed layout looks like a map and
            # is not one.
            text=getattr(network, "what_is_drawn", "schematic connectivity, not geography")
                 + (f" · {dropped} name(s) hidden, hover for them" if dropped else ""),
            xref="paper", yref="paper", x=0.01, y=-0.045, showarrow=False,
            font=dict(size=10.5, color="#7A8294"), xanchor="left")],
    )
    return fig


# A change, not a level: purple for a decrease, teal for an increase, white
# for none — the palette's own meanings, so a drop never reads as a violation.
_DIFF_SCALE = [[0.0, _C.PURPLE], [0.5, "#f4f5f7"], [1.0, _C.TEAL]]


def _diff_colour(delta: float, span: float) -> str:
    from plotly.colors import sample_colorscale
    t = 0.5 + 0.5 * max(-1.0, min(1.0, delta / span))
    return sample_colorscale(_DIFF_SCALE, [t])[0]


def render_network_diff(base: NetworkMap, proposal: NetworkMap, positions: dict, *,
                        new_violations: set | None = None, subtitle: str = "") -> go.Figure:
    """What a proposal changes, drawn on the network: proposal − base.

    Buses are filled by the change in voltage and branches coloured and sized
    by the change in loading, on one symmetric scale each so the largest
    change sets the range. Branches the proposal opens are dashed grey;
    elements violating on the proposal and not on the base are ringed; added
    demand and generation sit beside the bus they were added to. Hover gives
    both values.
    """
    new_violations = new_violations or set()
    drawn = [n for n in proposal.nodes.values() if n.index in positions]
    if not drawn:
        return _empty_figure("No network to draw")
    xs = [positions[n.index][0] for n in drawn]
    ys = [positions[n.index][1] for n in drawn]
    span = max(max(ys) - min(ys), max(xs) - min(xs)) or 1.0
    per_px = span / _PLOT_PX
    offset = 0.022 * span

    def dv(node):
        b = base.nodes.get(node.index)
        return (None if b is None or b.vm_pu is None or node.vm_pu is None
                else node.vm_pu - b.vm_pu)

    base_edges = {(e.kind, e.index): e for e in base.edges}

    def dl(edge):
        b = base_edges.get((edge.kind, edge.index))
        if b is None or b.loading_pct is None or edge.loading_pct is None:
            return None
        return edge.loading_pct - b.loading_pct

    v_span = max([abs(d) for d in map(dv, drawn) if d is not None] + [0.005])
    l_span = max([abs(d) for d in map(dl, proposal.edges) if d is not None] + [1.0])

    traces: list[go.Scatter] = []
    hx, hy, ht = [], [], []
    for edge in proposal.edges:
        if edge.from_bus not in positions or edge.to_bus not in positions:
            continue
        (x0, y0), (x1, y1) = positions[edge.from_bus], positions[edge.to_bus]
        b = base_edges.get((edge.kind, edge.index))
        opened = b is not None and b.in_service and not edge.in_service
        d = dl(edge)
        if edge.kind == "ext_grid":
            colour, width, dash, detail = _EXTERNAL, 3.0, "solid", "external connection"
        elif b is None:
            # Built by the proposal: there is nothing to subtract.
            load = "" if edge.loading_pct is None else f" · {edge.loading_pct:.1f}% loaded"
            colour, width, detail = _C.PRIMARY, 3.0, "added by the proposal" + load
            dash = "dot" if edge.kind == "trafo" else "solid"
        elif opened:
            colour, width, dash, detail = _OUT_OF_SERVICE, 2.0, "dash", "opened by the proposal"
        elif d is None:
            colour, width, dash, detail = _UNMEASURED_EDGE, 1.4, "solid", "not measured"
        else:
            colour = _diff_colour(d, l_span)
            width = 1.4 + 4.6 * min(abs(d) / l_span, 1.0)
            dash = "dot" if edge.kind == "trafo" else "solid"
            detail = f"{b.loading_pct:.1f}% → {edge.loading_pct:.1f}% ({d:+.1f} pts)"
        if edge.name in new_violations:
            colour, width = _OVER_LIMIT_EDGE, max(width, 5.5)
            detail += " — newly over its limit"
        traces.append(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="skip",
                                 showlegend=False, line=dict(color=colour, width=width, dash=dash)))
        for f in (0.2, 0.35, 0.5, 0.65, 0.8):
            hx.append(x0 + (x1 - x0) * f)
            hy.append(y0 + (y1 - y0) * f)
            ht.append(f"<b>{edge.name}</b><br>{edge.kind} · {detail}")
    if hx:
        traces.append(go.Scatter(x=hx, y=hy, mode="markers", showlegend=False,
                                 marker=dict(size=14, color="rgba(0,0,0,0)"),
                                 hoverinfo="text", hovertext=ht))

    fills, outlines, widths, sizes, hovers, symbols = [], [], [], [], [], []
    for node in drawn:
        d = dv(node)
        flagged = node.name in new_violations
        b = base.nodes.get(node.index)
        new_bus = b is None and node.kind != "external"
        if node.kind == "external":
            symbols.append("square")
            fills.append(_EXTERNAL)
        elif new_bus:
            symbols.append("diamond")
            fills.append("white")
        elif d is None:
            symbols.append("circle-open")
            fills.append(_UNMEASURED_EDGE)
        else:
            symbols.append("circle")
            fills.append(_diff_colour(d, v_span))
        outlines.append("#111111" if flagged else _C.PRIMARY if new_bus else "#5b5b5b")
        widths.append(3.0 if flagged or new_bus else 1.0)
        sizes.append(MARKER_PX.get(node.kind, 10) * proposal.marker_scale + (3 if flagged else 0))
        if new_bus:
            voltage = "added by the proposal · " + (
                "not measured" if node.vm_pu is None else f"{node.vm_pu:.4f} pu")
        else:
            voltage = ("not measured" if d is None
                       else f"{b.vm_pu:.4f} → {node.vm_pu:.4f} pu ({d:+.4f})")
        hovers.append(f"<b>{node.name}</b><br>bus {node.index} · {node.vn_kv:g} kV<br>V {voltage}"
                      + ("<br><b>newly violating</b>" if flagged else ""))
    names = [n.name for n in drawn]
    ranked = [(0 if n.name in new_violations else 1 if n.kind == "substation" else 2,
               -abs(dv(n) or 0.0), i) for i, n in enumerate(drawn)]
    obstacles = [(xs[i] - (sizes[i] / 2 + 3) * per_px, ys[i] - (sizes[i] / 2 + 3) * per_px,
                  xs[i] + (sizes[i] / 2 + 3) * per_px, ys[i] + (sizes[i] / 2 + 3) * per_px)
                 for i in range(len(drawn))]
    labels, placements, dropped = _place_labels(xs, ys, names, sizes, ranked, obstacles, per_px)
    traces.append(go.Scatter(
        x=xs, y=ys, mode="markers+text", showlegend=False,
        marker=dict(size=sizes, color=fills, symbol=symbols,
                    line=dict(color=outlines, width=widths)),
        text=labels, textposition=placements, textfont=dict(size=_FONT_PX, color="#333"),
        hoverinfo="text", hovertext=hovers))

    # Added demand and generation, beside the bus they were added to; sized by
    # the square root of the change, as the power marks on the map are.
    def change_of(node, attr):
        b = base.nodes.get(node.index)
        return getattr(node, attr) - (getattr(b, attr) if b else 0.0)

    peak = max([abs(change_of(n, a)) for n in drawn for a in ("gen_mw", "load_mw")] + [1e-9])
    for attr, symbol, colour, label, sign in (("gen_mw", "triangle-up", _GENERATION, "added generation", 1),
                                              ("load_mw", "triangle-down", _DEMAND, "added demand", -1)):
        px, py, ps, ph = [], [], [], []
        for node in drawn:
            change = change_of(node, attr)
            if abs(change) < 0.01 or node.kind == "external":
                continue
            x, y = positions[node.index]
            px.append(x)
            py.append(y + sign * offset)
            ps.append(7 + 13 * (abs(change) / peak) ** 0.5)
            ph.append(f"<b>{node.name}</b><br>{label}: {change:+.2f} MW")
        if px:
            traces.append(go.Scatter(x=px, y=py, mode="markers", name=label, showlegend=True,
                                     marker=dict(size=ps, color=colour, symbol=symbol),
                                     hoverinfo="text", hovertext=ph))

    traces.append(go.Scatter(
        x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
        marker=dict(size=0.1, color=[-v_span, v_span], colorscale=_DIFF_SCALE,
                    cmin=-v_span, cmax=v_span, showscale=True,
                    colorbar=dict(title=dict(text="ΔV (pu)", side="right"), thickness=12,
                                  len=0.38, x=1.02, y=0.0, yanchor="bottom",
                                  tickformat="+.3f"))))

    title = f"<b>{proposal.name}</b> — difference from the base"
    if subtitle:
        title += f"<br><span style='font-size:12px;color:#666'>{subtitle}</span>"
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left"),
        hovermode="closest", plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=28, r=190, t=72, b=44), height=680,
        legend=dict(orientation="v", x=1.02, y=1.0, xanchor="left", yanchor="top",
                    bgcolor="rgba(255,255,255,0)", borderwidth=0,
                    font=dict(family="Helvetica Neue, Arial, sans-serif", size=11, color="#4B5563"),
                    itemsizing="constant"),
        xaxis=dict(visible=False, showgrid=False, zeroline=False),
        yaxis=dict(visible=False, showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1),
        annotations=[dict(
            text=(f"buses: voltage change (±{v_span:.3f} pu) · branches: loading change "
                  f"(±{l_span:.1f} pts, width = size) · purple decrease, teal increase · "
                  "dashed = opened · blue = added · dark ring/line = newly violating"
                  + (f" · {dropped} name(s) hidden" if dropped else "")),
            xref="paper", yref="paper", x=0.01, y=-0.045, showarrow=False,
            font=dict(size=10.5, color="#7A8294"), xanchor="left")],
    )
    return fig


def _power_traces(drawn, positions, offset):
    peak = max((max(abs(n.load_mw), abs(n.gen_mw)) for n in drawn), default=0.0)
    if peak <= 0:
        return []
    traces = []
    for attr, symbol, colour, label in (("gen_mw", "triangle-up", _GENERATION, "generation"),
                                        ("load_mw", "triangle-down", _DEMAND, "demand")):
        xs, ys, sizes, hovers = [], [], [], []
        for node in drawn:
            value = getattr(node, attr)
            if not value or node.kind == "external":
                continue
            x, y = positions[node.index]
            xs.append(x)
            ys.append(y + (offset if attr == "gen_mw" else -offset))
            sizes.append(6 + 12 * (abs(value) / peak) ** 0.5)
            hovers.append(f"<b>{node.name}</b><br>{label} {abs(value):.3f} MW")
        if xs:
            traces.append(go.Scatter(
                x=xs, y=ys, mode="markers", legendgroup=label,
                showlegend=True, name=label,
                marker=dict(size=sizes, color=colour, symbol=symbol, line=dict(width=0)),
                hoverinfo="text", hovertext=hovers))
    return traces
