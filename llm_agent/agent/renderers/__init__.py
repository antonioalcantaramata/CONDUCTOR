"""
renderers — Modular Plotly chart builders for each digital twin tool result type.

Public API preserved from the monolithic `renderers.py`:
  - `RENDERER_MAP: dict[str, Callable]` — maps tool name → renderer function
  - All `render_*` functions, `CHART_THEME`, `OPTION_COLOURS`, `OPTION_PATTERNS`,
    `UNIT_COLOURS`, and shared helpers (`_C`, `_over`, `_table_height`, etc.).
"""

from __future__ import annotations

from typing import Callable

from .investigation import (
    render_investigation,
    render_look_ahead,
    render_prevention,
    render_violation_attribution,
)
from .network import (
    _FONT_PX,
    _PLOT_PX,
    _place_labels,
    render_network_comparison,
    render_network_diff,
    render_network_map,
)
from .opf import (
    render_dispatch,
    render_kpis,
    render_kpis_over_time,
    render_over_time,
)
from .probabilistic import (
    render_flexibility_envelope,
    render_hosting_capacity,
    render_probabilistic_rsa,
    render_robust_flexibility,
)
from .rsa import (
    render_conditions,
    render_contingency_violations,
    render_diff,
    render_rsa,
)
from .theme import (
    CHART_THEME,
    OPTION_COLOURS,
    OPTION_PATTERNS,
    UNIT_COLOURS,
    _C,
    _coerce_float,
    _compact_branch_label,
    _empty_figure,
    _float_or_none,
    _hhmm,
    _over,
    _plain_table,
    _safe_labels,
    _table_height,
    _tag,
    _times,
    _title_margin,
    _titled,
    _unique_labels,
    _voltage_range,
    _window_hours,
    _wrapped,
)
from .timeseries import (
    render_element_timeseries,
    render_historical_risk,
    render_scenarios,
    render_time_series,
    render_worst_case,
)

RENDERER_MAP: dict[str, Callable] = {
    "run_rsa": render_rsa,
    "simulate_contingency": render_contingency_violations,
    "simulate_all_contingencies": render_contingency_violations,
    "optimize_flexibility": render_dispatch,
    "optimize_contingency": render_dispatch,
    "evaluate_kpis": render_kpis,
    "kpis_over_time": render_kpis_over_time,
    "scan_rsa_over_time": render_time_series,
    "get_current_conditions": render_conditions,
    "compare_results": render_diff,
    "compute_violation_attribution": render_violation_attribution,
    "investigate": render_investigation,
    "test_prevention": render_prevention,
    "look_ahead": render_look_ahead,
    "find_worst_case_timestamp": render_worst_case,
    "scan_scenarios": render_scenarios,
    "get_element_timeseries": render_element_timeseries,
    "run_probabilistic_rsa": render_probabilistic_rsa,
    "optimize_robust_flexibility": render_robust_flexibility,
    "compute_flexibility_envelope": render_flexibility_envelope,
    "compute_hosting_capacity": render_hosting_capacity,
    "compute_historical_risk": render_historical_risk,
    "compare_networks": render_network_comparison,
    "flexibility_over_time": render_over_time,
}

__all__ = [
    "CHART_THEME",
    "OPTION_COLOURS",
    "OPTION_PATTERNS",
    "RENDERER_MAP",
    "UNIT_COLOURS",
    "_C",
    "_FONT_PX",
    "_PLOT_PX",
    "_coerce_float",
    "_compact_branch_label",
    "_empty_figure",
    "_float_or_none",
    "_hhmm",
    "_over",
    "_place_labels",
    "_plain_table",
    "_safe_labels",
    "_table_height",
    "_tag",
    "_times",
    "_title_margin",
    "_titled",
    "_unique_labels",
    "_voltage_range",
    "_window_hours",
    "_wrapped",
    "render_conditions",
    "render_contingency_violations",
    "render_diff",
    "render_dispatch",
    "render_element_timeseries",
    "render_flexibility_envelope",
    "render_historical_risk",
    "render_hosting_capacity",
    "render_investigation",
    "render_kpis",
    "render_kpis_over_time",
    "render_look_ahead",
    "render_network_comparison",
    "render_network_diff",
    "render_network_map",
    "render_over_time",
    "render_prevention",
    "render_probabilistic_rsa",
    "render_robust_flexibility",
    "render_rsa",
    "render_scenarios",
    "render_time_series",
    "render_violation_attribution",
    "render_worst_case",
]
