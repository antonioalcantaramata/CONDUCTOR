"""renderers/theme.py — Shared Plotly palette, template, layout, and label helpers."""

from __future__ import annotations

import math
import re

import plotly.graph_objects as go
import plotly.io as pio

class _C:
    """One meaning per colour, for every chart.

    Before this, ~35 literal colours carried overlapping meanings — red marked
    violations but also "max voltage", "before" bars and decreases; orange was a
    violation in one chart and a decrease in the next. Hues follow a
    colour-blind-aware scheme; violations also get a dashed line or an `x`
    marker where it matters, so meaning never rests on hue alone.
    """
    VIOLATION = "#D64545"   # a violation, a limit line — and nothing else
    OK = "#2E9E6B"          # secure, feasible, within limits
    WARN = "#E8A317"        # near a limit, the worst moment, attention
    PRIMARY = "#1D6FE8"     # the main data series (the brand blue)
    TEAL = "#0E9F9A"        # a second data series; an increase
    PURPLE = "#8E5CD9"      # a third data series; a decrease
    NEUTRAL = "#9AA3B2"     # no data, uncontrollable, reference
    INK = "#2E3140"         # text, zero lines
    GRID = "#ECEFF5"
    # Two more categorical hues, for series that need five (the flexibility
    # options). With PRIMARY, TEAL and PURPLE they pass the palette validator
    # (lightness band, chroma, colour-blind separation, contrast on white).
    MAGENTA = "#D9578F"
    OLIVE = "#7B8A12"
    # A sixth, for the sixth strategy: passes against every one of the five
    # (normal vision; against OLIVE in the 6–8 colour-blind band, so the
    # legend and the labels carry the name too).
    SIENNA = "#A0522D"


# One colour per flexibility strategy, whatever else an answer shows: the
# colour follows the option, never its rank.
OPTION_COLOURS = {"least_disturbance": _C.PRIMARY, "cheapest": _C.TEAL, "fewest_units": _C.PURPLE,
                  "without_main_unit": _C.MAGENTA, "least_import": _C.OLIVE, "most_headroom": _C.SIENNA,
                  # A near-optimal set holds the cheapest and its alternatives only,
                  # an N-1 set the least-disturbance, the cheapest and the secure
                  # ones: the validated hues are reused, each once per chart.
                  "near_optimal_1": _C.PURPLE, "near_optimal_2": _C.MAGENTA, "near_optimal_3": _C.OLIVE,
                  "near_optimal_4": _C.SIENNA, "near_optimal_5": _C.PRIMARY,
                  "n1_preventive": _C.PURPLE, "n1_corrective": _C.MAGENTA,
                  # A seventh strategy: no seventh hue passes against the six, so
                  # it shares most headroom's and carries a hatch (composite encoding).
                  "demand_response": _C.SIENNA,
                  # The last resort is its own set: least load reduction, cheapest with it.
                  "last_resort_least": _C.PRIMARY, "last_resort_cheapest": _C.TEAL}
OPTION_PATTERNS = {"demand_response": "/"}
# A horizontal legend whose entries keep their whole label.
_WIDE_LEGEND = {"orientation": "h", "y": -0.22, "x": 0, "entrywidth": 190, "entrywidthmode": "pixels"}
# Units in a chart of their own (a plan): the categorical order, then folded to neutral.
UNIT_COLOURS = (_C.PRIMARY, _C.TEAL, _C.PURPLE, _C.MAGENTA, _C.OLIVE, _C.SIENNA)
_PRICE_SOURCES = {"case": "the case file", "synthetic": "the synthetic rule", "operator": "your changes"}


pio.templates["conductor"] = go.layout.Template(
    layout={
        # Synchronous local sans-serif stack so Plotly measures SVG legend widths accurately
        # on first paint (async webfonts like Source Sans 3 cause horizontal legend overlaps).
        "font": {"family": "Helvetica Neue, Arial, sans-serif",
                 "size": 12, "color": _C.INK},
        "title": {"font": {"size": 15, "color": _C.INK}, "x": 0.0, "xanchor": "left",
                  "xref": "paper"},
        "colorway": [_C.PRIMARY, _C.TEAL, _C.PURPLE, _C.WARN, _C.NEUTRAL, _C.OK],
        "paper_bgcolor": "white",
        "plot_bgcolor": "white",
        # `automargin`: long category labels ("Bus_3 -> Bus_8 [T1]") widen the
        # margin instead of being cut off in a narrow column.
        "xaxis": {"gridcolor": _C.GRID, "linecolor": "#D5DAE3", "zerolinecolor": "#C9CFDA",
                  "ticks": "outside", "tickcolor": "#D5DAE3", "title": {"font": {"size": 12}},
                  "automargin": True},
        "yaxis": {"gridcolor": _C.GRID, "linecolor": "#D5DAE3", "zerolinecolor": "#C9CFDA",
                  "ticks": "outside", "tickcolor": "#D5DAE3", "title": {"font": {"size": 12}},
                  "automargin": True},
        "legend": {"font": {"size": 11}, "bgcolor": "rgba(255,255,255,0.8)"},
        "hoverlabel": {"bgcolor": "white", "bordercolor": "#D5DAE3",
                       "font": {"size": 12, "color": _C.INK}},
        "bargap": 0.25,
    }
)
pio.templates.default = "conductor"


CHART_THEME: dict = {
    "template": "conductor",
    "margin": {"l": 40, "r": 20, "t": 50, "b": 60},
}

def _coerce_float(value, fallback: float) -> float:
    """Return value as float when possible, else fallback.

    Some backend payload fields may be None (e.g., non-finite vm_pu sanitized
    to null). Renderers must remain resilient to those values.
    """
    try:
        if value is None:
            return fallback
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _float_or_none(value) -> float | None:
    """Return a finite float or None when the value is missing/invalid."""
    try:
        if value is None:
            return None
        out = float(value)
        return out if out == out and out not in (float("inf"), float("-inf")) else None
    except (TypeError, ValueError):
        return None


# Colour for an element with no value — out of service, or not solved. Never
# the "healthy" colour: an element with no reading has not been shown to be fine.
_NO_DATA_COLOR = "#bbbbbb"


def _over(value, limit) -> bool:
    """`value > limit`, False when either is missing.

    The backend reports NaN results (an out-of-service transformer's loading,
    for one) as None, and a bare comparison raised TypeError — which, before
    the chart guard in app.py, took the whole conversation view down.
    """
    v, lim = _float_or_none(value), _float_or_none(limit)
    return v is not None and lim is not None and v > lim


def _voltage_range(series: list, lower, upper, pad: float = 0.02) -> list[float]:
    """A voltage axis that shows every value and both limits.

    The fixed [0.88, 1.12] it replaces dropped a 0.85 p.u. bus off the chart
    without notice — hiding exactly the severe undervoltage the operator is
    looking for.
    """
    values = [v for v in (_float_or_none(x) for seq in series for x in (seq or [])) if v is not None]
    limits = [v for v in (_float_or_none(lower), _float_or_none(upper)) if v is not None]
    pool = values + limits or [0.9, 1.1]
    return [min(min(pool) - pad, 0.88), max(max(pool) + pad, 1.12)]


def _empty_figure(title: str, color: str = "#333") -> go.Figure:
    """Return a blank figure with a descriptive centred title.

    Tagged in `layout.meta` as a status rather than a chart, so the app can
    show it as a one-line message instead of a 450 px empty canvas.
    """
    tone = {_C.VIOLATION: "error", _C.OK: "ok"}.get(color, "info")
    fig = go.Figure()
    fig.update_layout(
        # The app shows the status as Markdown, where Plotly's <br> would print as text: a Markdown line break.
        meta={"conductor_status": re.sub(r"<br\s*/?>", "  \n", title), "tone": tone},
        title={"text": title, "font": {"color": color}},
        **CHART_THEME,
        xaxis={"visible": False},
        yaxis={"visible": False},
        annotations=[
            {
                "text": title,
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"size": 14, "color": color},
            }
        ],
    )
    return fig


def _safe_labels(names: list, prefix: str = "Item") -> list[str]:
    """Replace empty/None labels with index-based fallbacks to prevent Plotly
    from stacking multiple items at the same x-position."""
    return [
        str(n).strip() if (n is not None and str(n).strip()) else f"{prefix}_{i}"
        for i, n in enumerate(names)
    ]


def _unique_labels(labels: list[str]) -> list[str]:
    """Ensure labels are unique for categorical bar axes.

    Plotly aggregates bars that share the same category label. When element
    names collide (for example after renaming), append a stable index suffix
    so each row keeps its own bar.
    """
    seen: dict[str, int] = {}
    out: list[str] = []
    for label in labels:
        count = seen.get(label, 0) + 1
        seen[label] = count
        out.append(label if count == 1 else f"{label} [{count}]")
    return out


def _compact_branch_label(label: str, max_len: int = 28) -> str:
    """Build a compact axis label for a branch while keeping stable identity.

    Expected long format: "CODE | From -> To [L12]" — the shape every backend
    endpoint now uses for both lines ([L…]) and transformers ([T…]).
    Compact format: "CODE [L12]", or "From -> To [L12]" where the branch
    carries no name of its own, since the endpoints are then all that
    distinguishes it. Falls back to truncation when the pattern is absent.
    """
    raw = str(label).strip()
    if not raw:
        return raw

    # Keep the stable element index when present.
    idx_match = re.search(r"\[[LT]\d+\]$", raw)
    idx_suffix = f" {idx_match.group(0)}" if idx_match else ""

    head, sep, _ = raw.partition("|")
    # An unnamed branch has no code before the "|", only endpoints. Dropping
    # them would leave every bar labelled with nothing but its index.
    code = re.sub(r"\s*\[[LT]\d+\]$", "", (head if sep else raw)).strip()
    compact = f"{code}{idx_suffix}".strip()
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1] + "…"



_TABLE_CHARS = 175           # characters across a full-width table at 12 px (about 1250 px)


def _table_height(headers: list, rows: list, widths: list) -> int:
    """A table's height from its text: each row as tall as its longest cell
    wraps (an exported page shows the figure, which clips; the app shows a
    data frame, which does not)."""
    total = sum(widths) or 1.0

    def lines(cells) -> int:
        return max((math.ceil(len(str(c)) / max(_TABLE_CHARS * w / total - 2, 4)) for c, w in zip(cells, widths)),
                   default=1)
    head = 14 + 18 * max(lines(headers), 1)
    return 110 + head + sum(max(30, 12 + 18 * lines(r)) for r in rows)


def _plain_table(headers: list, rows: list, widths: list, title: str, row_height: int | None = None) -> go.Figure:
    """A copyable table (the app shows it as a data frame), titled."""
    fig = go.Figure(go.Table(
        columnwidth=widths,
        header={"values": [f"<b>{h}</b>" for h in headers], "fill_color": "#eef1f7", "align": "left",
                "font": {"size": 12}},
        cells={"values": [list(col) for col in zip(*rows)], "align": "left", "height": 26, "font": {"size": 12}}))
    extra = 15 * max(title.count("<br>") - 1, 0)            # a subtitle of several lines
    fig.update_layout(title=title, height=_table_height(headers, rows, widths) + extra,
                      **{**CHART_THEME, "margin": {"l": 10, "r": 10, "t": 70 + extra, "b": 10}})
    return fig


def _tag(name) -> str:
    """"Bus_21 -> Bus_23 [L30]" -> "L30"; a name without a tag as it is."""
    found = re.search(r"\[([^\]]+)\]\s*$", str(name))
    return found.group(1) if found else str(name)


def _wrapped(text: str, width: int) -> str:
    """A label broken into lines of about `width` characters (plotly's <br>),
    so a long name stays horizontal and whole in a half-width chart."""
    import textwrap
    return "<br>".join(textwrap.wrap(str(text), width, break_on_hyphens=False)) or str(text)


def _title_margin(title: str) -> dict:
    """The theme's margins with room above the plot for a title of several
    lines (subtitle lines included), so it never sits on the first bar, and
    on the left for a y-axis title beside small-number ticks."""
    return {**CHART_THEME["margin"], "l": 70, "t": 48 + 21 * (title.count("<br>") + 1)}


def _titled(title: str) -> dict:
    """A title anchored to the chart's left edge rather than the plot's, so a
    long one is not pushed out of a half-width chart by the y labels."""
    return {"text": title, "x": 0.03, "xanchor": "left", "xref": "container"}



def _hhmm(ts) -> str:
    """"2000-01-06 20:15:00" -> "06 Jan 20:15" (a window inside one week reads so)."""
    try:
        import pandas as pd
        return pd.Timestamp(ts).strftime("%d %b %H:%M")
    except Exception:  # noqa: BLE001
        return str(ts)[:16]


def _window_hours(result: dict) -> str:
    """ "8 h window" from a window study's `hours_each` (they sum to the window)."""
    try:
        return f"{sum(float(h) for h in result.get('hours_each') or []):g} h window"
    except (TypeError, ValueError):
        return "window"


def _times(values) -> list:
    """Timestamps as datetimes, for a real time axis (sparse, readable ticks —
    17 quarter-hours as categories crowded a half-width chart)."""
    import pandas as pd
    try:
        return [pd.Timestamp(v).to_pydatetime() for v in values]
    except Exception:  # noqa: BLE001
        return list(values)


# A time axis within a day or two: hours, the date beneath.
_TIME_AXIS = {"tickformat": "%H:%M\n%d %b", "nticks": 7, "title": ""}


