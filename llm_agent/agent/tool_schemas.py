"""
tool_schemas.py — Neutral JSON Schema tool declarations derived from
`backend/schemas.py` Pydantic models and `tool_registry.py` metadata.

Every schema here is sent on every request, so description length is a running
cost. Descriptions are compacted and grid-specific facts (substation names,
slack-bus names) live only in the dynamic system prompt rebuilt from live
backend constants on every turn.

No `google.genai` dependency exists in this module: tools are stored as neutral
`ToolBundle` / `ToolDeclaration` / `ToolSchema` objects. OpenAI, Anthropic,
Ollama, and OpenAI-compatible providers consume `to_json_schema_tools(TOOLS)`
directly; only `GeminiProvider` converts them lazily via `to_gemini_tools`.

Exports:
  TOOLS: list[ToolBundle]          — neutral tool declarations (filtered by `tools_for_model()`)
  JSON_SCHEMA_TOOLS: list[dict]    — OpenAI/JSON Schema view of `TOOLS`
  TOOL_DISPATCH: dict[str, Callable] — maps tool name → implementation in `tools.py`
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any, Callable

from . import tools
from .providers.schema import (
    ToolBundle,
    ToolDeclaration,
    ToolSchema,
    properties_from_pydantic,
    to_json_schema_tools,
)
from .tool_registry import POINT, REGISTERED_HANDLERS, REGISTRY

# Ensure the repository root is importable so `backend.schemas` is available
# regardless of whether the process started from repo root or `llm_agent/`.
_REPO_ROOT = str(pathlib.Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from backend import schemas as _bs  # noqa: E402

# ---------------------------------------------------------------------------
# Compact shared descriptions & property builders
# ---------------------------------------------------------------------------

_NAMES_FROM_PROMPT = "Exact substation name from system prompt."
_SLACK_FROM_PROMPT = "the external-grid slack"

_LOAD_SCALING_DESC = "Load multiplier (1.0 = as measured)."
_SLACK_MAX_MW_DESC = "External-grid P cap, MW (±); 0 = islanded."
_SLACK_Q_MAX_MVAR_DESC = "External-grid Q cap, Mvar (default: slack_max_mw)."
_ELEMENT_TYPE_DESC = "'line' or 'trafo'."
_DISABLED_GEN_DESC = "Unit names forced offline."
_OPF_VM_UPPER_DESC = "OPF upper V bound, p.u."
_OPF_VM_LOWER_DESC = "OPF lower V bound, p.u."
_OPF_LAMBDA_P_DESC = "OPF P deviation weight (default 0.01)."
_OPF_LAMBDA_Q_DESC = "OPF Q deviation weight (default 0.001)."
_FIXED_SETPOINTS_DESC = "Pin units/slack to exact MW: {name: MW}."
_PG_MAX_OVERRIDES_DESC = "Per-unit max P, MW: {unit: MW}."
_PG_MIN_OVERRIDES_DESC = "Per-unit min P, MW: {unit: MW}."
_BRANCH_LIMITS_DESC = "Per-branch rating cap, %: {name/tag: %} (10–100)."
_OPTION_DESC = (
    "Optional corrective option ref from a prior optimize_flexibility(options=true) call "
    "(e.g. 'S2:cheapest'). Omit for normal schedule studies (never pass 'base' or 'none')."
)
_MIN_PF_DESC = "Min generator pf in OPF (default 0.95)."
_CURRENT_SAFETY_MARGIN_DESC = "OPF branch rating fraction (0–1, default 0.9)."
_VM_UPPER_DESC = "Upper V limit, p.u."
_VM_LOWER_DESC = "Lower V limit, p.u."
_MAX_LINE_LOADING_DESC = "Line limit, %."
_MAX_TRAFO_LOADING_DESC = "Trafo limit, %."

# Shared operating-point arguments injected from `tool_registry.REGISTRY`.
_DATA_SOURCE_SCHEMA_DESC = "'measurements'|'forecasts'. Omitted: kept from earlier in this question."
_POINT_DATA_SOURCE_SCHEMA_DESC = "'measurements'|'forecasts'|'nominal'. Omitted: kept from earlier in this question."
_LOAD_PF_SCHEMA_DESC = "Load pf (0.5–1). Omitted: kept from earlier in this question."
_TIMESTAMP_SCHEMA_DESC = "ISO prefix. Omitted: kept from earlier in this question."
_NETWORK_SCHEMA_DESC = "'base' or proposal id. Omitted: kept from earlier in this question."


def _str_prop(description: str = "", *, enum: list[str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "string"}
    if description:
        out["description"] = description
    if enum is not None:
        out["enum"] = enum
    return out


def _num_prop(description: str = "") -> dict[str, Any]:
    return {"type": "number", "description": description} if description else {"type": "number"}


def _int_prop(description: str = "") -> dict[str, Any]:
    return {"type": "integer", "description": description} if description else {"type": "integer"}


def _bool_prop(description: str = "") -> dict[str, Any]:
    return {"type": "boolean", "description": description} if description else {"type": "boolean"}


def _obj_prop(description: str = "", *, properties: dict[str, Any] | None = None,
              required: list[str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "object"}
    if description:
        out["description"] = description
    if properties is not None:
        out["properties"] = properties
    if required:
        out["required"] = required
    return out


def _arr_str_prop(description: str = "", *, enum: list[str] | None = None) -> dict[str, Any]:
    items: dict[str, Any] = {"type": "string"}
    if enum is not None:
        items["enum"] = enum
    out: dict[str, Any] = {"type": "array", "items": items}
    if description:
        out["description"] = description
    return out


def _arr_obj_prop(properties: dict[str, Any], *, required: list[str] | None = None,
                  description: str = "") -> dict[str, Any]:
    item = _obj_prop(properties=properties, required=required)
    out: dict[str, Any] = {"type": "array", "items": item}
    if description:
        out["description"] = description
    return out


# Reusable description bundles (paired with `backend/schemas.py` field types)
_LIMIT_DESCS = {
    "vm_upper_pu": _VM_UPPER_DESC,
    "vm_lower_pu": _VM_LOWER_DESC,
    "max_line_loading_pct": _MAX_LINE_LOADING_DESC,
    "max_trafo_loading_pct": _MAX_TRAFO_LOADING_DESC,
}

_GRID_DESCS = {
    "load_scaling_factor": _LOAD_SCALING_DESC,
    **_LIMIT_DESCS,
}

_OPF_COMMON_DESCS = {
    "load_scaling_factor": _LOAD_SCALING_DESC,
    "opf_lambda_p": _OPF_LAMBDA_P_DESC,
    "opf_lambda_q": _OPF_LAMBDA_Q_DESC,
    "pg_max_overrides": _PG_MAX_OVERRIDES_DESC,
    "pg_min_overrides": _PG_MIN_OVERRIDES_DESC,
    "fixed_setpoints": _FIXED_SETPOINTS_DESC,
    "opf_min_power_factor": _MIN_PF_DESC,
    "opf_current_safety_margin": _CURRENT_SAFETY_MARGIN_DESC,
    "branch_limits": _BRANCH_LIMITS_DESC,
}

_OPF_V_OVERRIDES = {
    "vm_upper_pu": _num_prop(_OPF_VM_UPPER_DESC),
    "vm_lower_pu": _num_prop(_OPF_VM_LOWER_DESC),
}


def _declare(
    name: str,
    description: str,
    *,
    model: type | None = None,
    descs: dict[str, str] | None = None,
    props: dict[str, dict[str, Any]] | None = None,
    overrides: dict[str, dict[str, Any]] | None = None,
    required: list[str] | None = None,
    exclude: set[str] | None = None,
) -> ToolDeclaration:
    """Build one neutral `ToolDeclaration` (optionally derived from a Pydantic model)."""
    raw_props: dict[str, dict[str, Any]] = {}
    if model is not None:
        raw_props.update(
            properties_from_pydantic(
                model,
                descs or {},
                exclude=exclude,
                overrides=overrides,
            )
        )
    if props:
        raw_props.update(props)

    # Inject shared operating-point arguments declared in `tool_registry.REGISTRY`.
    row = REGISTRY[name]
    if row.network and "network" not in raw_props:
        raw_props["network"] = _str_prop(_NETWORK_SCHEMA_DESC)
    if row.load_pf and "load_power_factor" not in raw_props:
        raw_props["load_power_factor"] = _num_prop(_LOAD_PF_SCHEMA_DESC)
    if row.data_source and "data_source" not in raw_props:
        raw_props["data_source"] = _str_prop(
            _POINT_DATA_SOURCE_SCHEMA_DESC if row.data_source == POINT else _DATA_SOURCE_SCHEMA_DESC
        )
    if row.timestamp and "timestamp" not in raw_props:
        raw_props["timestamp"] = _str_prop(_TIMESTAMP_SCHEMA_DESC)

    schema = ToolSchema.from_dict({
        "type": "object",
        "properties": raw_props,
        **({"required": list(required)} if required else {}),
    })
    return ToolDeclaration(name=name, description=description, parameters=schema)


# ---------------------------------------------------------------------------
# Complex nested item schemas (used by edit_proposal, investigation, settings)
# ---------------------------------------------------------------------------

_EDIT_ITEM_PROPS: dict[str, dict[str, Any]] = {
    "op": _str_prop(enum=[
        "add_load", "add_generator", "add_shunt", "reinforce_line", "upgrade_trafo",
        "add_bus_with_connection", "add_bus_with_transformer", "set_in_service",
        "set_parameter", "add_line", "add_trafo", "move_element", "scale",
        "set_switch", "include_proposal",
    ]),
    "name": _str_prop("Unique element/bus name (optional on add_line/add_trafo)."),
    "bus": _str_prop("add_load/generator/shunt: bus name or index."),
    "p_mw": _num_prop("add_load peak MW; add_generator (dispatchable) output MW."),
    "pf": _num_prop("Power factor (add_load default 0.95; add_generator default 1.0)."),
    "leading": _bool_prop("add_load: true = leading pf."),
    "profile": _str_prop("add_load profile.", enum=["flat", "follow_bus", "shift"]),
    "follow": _str_prop("follow_bus: reference bus."),
    "start_hour": _int_prop("shift: start hour (0–23)."),
    "end_hour": _int_prop("shift: end hour (1–24)."),
    "p_max_mw": _num_prop("add_generator: capacity MW."),
    "p_min_mw": _num_prop("add_generator: min MW (default 0)."),
    "kind": _str_prop("add_generator or add_shunt kind.",
                      enum=["dispatchable", "pv", "wind", "capacitor", "reactor"]),
    "control": _str_prop("add_generator reactive control.", enum=["voltage", "power_factor", "fixed_q"]),
    "vm_pu": _num_prop("add_generator (voltage): setpoint p.u."),
    "q_min_mvar": _num_prop("add_generator (voltage): min Q Mvar."),
    "q_max_mvar": _num_prop("add_generator (voltage): max Q Mvar."),
    "absorbing": _bool_prop("add_generator (power_factor): absorbs Q."),
    "dispatchable": _bool_prop("add_generator: OPF may move P (default true)."),
    "q_mvar": _num_prop("add_shunt / add_generator (fixed_q): Mvar."),
    "line": _str_prop("reinforce_line: line name/index."),
    "factor": _num_prop("reinforce_line or scale multiplier (0–10)."),
    "trafo": _str_prop("upgrade_trafo: trafo name/index."),
    "new_sn_mva": _num_prop("upgrade_trafo: new MVA rating."),
    "connect_to": _str_prop("add_bus_with_connection/transformer: existing bus."),
    "vn_kv": _num_prop("add_bus_with_transformer: new bus kV."),
    "length_km": _num_prop("Line length km (optional on add_bus_with_transformer)."),
    "line_like": _str_prop("Existing line to copy conductor from."),
    "std_type": _str_prop("add_line/bus_with_connection: pandapower line std_type."),
    "line_std_type": _str_prop("add_bus_with_transformer: line std_type."),
    "trafo_like": _str_prop("New trafo: existing trafo to copy."),
    "trafo_std_type": _str_prop("New trafo: pandapower std_type."),
    "sn_mva": _num_prop("New trafo: MVA/unit."),
    "vk_percent": _num_prop("New trafo: vk %."),
    "vkr_percent": _num_prop("New trafo: vkr %."),
    "pfe_kw": _num_prop("New trafo: iron loss kW."),
    "i0_percent": _num_prop("New trafo: i0 %."),
    "shift_degree": _num_prop("New trafo: phase shift °."),
    "vn_hv_kv": _num_prop("New trafo: rated HV kV."),
    "vn_lv_kv": _num_prop("New trafo: rated LV kV."),
    "tap_side": _str_prop("New trafo: tap side.", enum=["hv", "lv"]),
    "tap_step_percent": _num_prop("New trafo: %/tap."),
    "tap_min": _int_prop("New trafo: min tap."),
    "tap_max": _int_prop("New trafo: max tap."),
    "tap_pos": _int_prop("New trafo: tap pos."),
    "parallel": _int_prop("New trafo/add_line: parallel units (1–4)."),
    "max_loading_percent": _num_prop("New trafo: loading limit %."),
    "min_vm_pu": _num_prop("New bus: min V p.u."),
    "max_vm_pu": _num_prop("New bus: max V p.u."),
    "element_type": _str_prop(
        "set_in_service/set_parameter/move_element/scale: element type.",
        enum=["ext_grid", "bus", "line", "trafo", "trafo3w", "load", "sgen", "gen",
              "shunt", "storage", "impedance"],
    ),
    "element": _str_prop("Target element name/label/index."),
    "elements": _arr_str_prop("scale: multiple elements."),
    "all": _bool_prop("scale: true = all of element_type."),
    "from_bus": _str_prop("add_line: start bus."),
    "to_bus": _str_prop("add_line/move_element: destination bus."),
    "hv_bus": _str_prop("add_trafo: one existing bus."),
    "lv_bus": _str_prop("add_trafo: other existing bus."),
    "end": _str_prop("move_element (line): end to move.", enum=["from", "to"]),
    "proposal": _str_prop("include_proposal: source proposal id."),
    "in_service": _bool_prop("set_in_service: true/false."),
    "switch": _str_prop("set_switch: switch name/index/mRID."),
    "closed": _bool_prop("set_switch: true=close, false=open."),
    "field": _str_prop("set_parameter: column (e.g. vm_pu, tap_pos, max_i_ka)."),
    "value": _num_prop("set_parameter: numeric value."),
    "enabled": _bool_prop("set_parameter: boolean value."),
}


# ---------------------------------------------------------------------------
# All 37 tool declarations (ordered canonically)
# ---------------------------------------------------------------------------

_DECLARATIONS: list[ToolDeclaration] = [
    _declare(
        "locate_network_element",
        "Look up one bus, line, or transformer by name: type, connections, and element_index. "
        "Call BEFORE tools taking element_type/element_index (never guess indices). Topology only.",
        props={"element": _str_prop("Bus, line, or trafo name.")},
        required=["element"],
    ),
    _declare(
        "get_current_timestamp",
        "Get the current simulation timestamp. Call before time-dependent analyses.",
    ),
    _declare(
        "advance_timestamp",
        "Advance simulation clock by N 15-min ticks or jump to target_timestamp.",
        model=_bs.AdvanceTimeRequest,
        descs={"target_timestamp": "ISO timestamp or prefix to jump to (e.g. '2022-03-15 08')."},
        overrides={"steps": _int_prop("15-min ticks to advance (default 1; ignored if target_timestamp set).")},
    ),
    _declare(
        "get_current_conditions",
        "Fast power-flow snapshot: per-unit Pg/Pg_max/Qg, per-load P/Q, external-grid import, "
        "and network totals (generation, load, losses).",
    ),
    _declare(
        "get_element_timeseries",
        "Scan a time range for one bus (vm_pu), line (loading %), or trafo (loading %) plus active flow. "
        "Does not advance the clock.",
        model=_bs.ElementTimeseriesRequest,
        descs={
            "element_type": "'bus', 'line', or 'trafo'.",
            "element_name": f"Element name or partial match. {_NAMES_FROM_PROMPT}",
            "start_timestamp": "Window start ISO prefix (default: current clock).",
            "end_timestamp": "Window end ISO prefix, inclusive (default: dataset end).",
            "n_steps": "Max 15-min ticks (96=1d, 672=1w).",
            "step_size": "Sample every Nth tick (1=15m, 4=1h, 96=1d).",
            **_GRID_DESCS,
        },
        required=["element_type", "element_name"],
    ),
    _declare(
        "run_rsa",
        "Run N-0 Real-time Security Assessment (AC power flow): voltages, branch loadings, and violations.",
        model=_bs.GridRequest,
        descs={**_GRID_DESCS, "option": _OPTION_DESC},
    ),
    _declare(
        "simulate_contingency",
        "Simulate a single N-1 contingency (one line or trafo outage). Returns security status, violations, "
        "unsupplied_buses, and (if CIM temporary limits exist) temporary_limit / time_to_act_s.",
        model=_bs.ContingencyRequest,
        descs={
            "element_type": _ELEMENT_TYPE_DESC,
            "element_index": "0-based index from locate_network_element (never guess).",
            **_GRID_DESCS,
            "option": _OPTION_DESC,
        },
        required=["element_type", "element_index"],
    ),
    _declare(
        "simulate_all_contingencies",
        "Full N-1 security sweep across all lines/trafos (or one CIM `scope`). With `option`, screens that "
        "corrective dispatch (N-1-1 if it had an outage). Reports temporary_limit / time_to_act_s when CIM "
        "defines temporary limits.",
        model=_bs.ContingencySweepRequest,
        descs={
            **_GRID_DESCS,
            "option": _OPTION_DESC,
            "scope": "CIM scope: voltage level ('20 kV'), feeder, or substation name (default: all).",
        },
    ),
    _declare(
        "optimize_contingency",
        "Compute corrective AC OPF dispatch after one N-1 outage. Supports options, hold_units, "
        "near_optimal(_pct), branch_limits as in optimize_flexibility.",
        model=_bs.ContingencyOptimizeRequest,
        descs={
            "element_type": _ELEMENT_TYPE_DESC,
            "element_index": "0-based outage index from locate_network_element.",
            **_OPF_COMMON_DESCS,
            "hold_units": "In-service units kept at schedule.",
            "options": "Return multiple corrective options.",
            "near_optimal": "Return near-optimal alternatives.",
            "near_optimal_pct": "Max % above cheapest (default 10).",
        },
        overrides=_OPF_V_OVERRIDES,
        required=["element_type", "element_index"],
    ),
    _declare(
        "optimize_flexibility",
        "Solve N-0 AC OPF (SMFAE) to clear violations via generator redispatch. options=true returns multiple "
        "power-flow-checked options (named strategies or near_optimal alternatives); `n1` computes N-1 "
        "security-constrained options.",
        model=_bs.FlexibilityRequest,
        descs={
            **_OPF_COMMON_DESCS,
            "disabled_generators": _DISABLED_GEN_DESC,
            "slack_max_mw": _SLACK_MAX_MW_DESC,
            "slack_q_max_mvar": _SLACK_Q_MAX_MVAR_DESC,
            "hold_units": "In-service units kept at schedule (no instruction).",
            "options": "Return multiple corrective options instead of single dispatch.",
            "from_option": "Start from corrective option ref instead of schedule.",
            "near_optimal": "With options=true: cheapest + diverse near-optimal alternatives.",
            "near_optimal_pct": "Max % above cheapest (default 10).",
            "near_optimal_methods": "Alternative search methods (default all).",
            "near_optimal_count": "Alternatives shown, 1–5 (default 5).",
            "n1": "N-1 secure options: preventive, corrective (returns plan), or both.",
            "n1_outages": "Outage names/tags to secure (default: critical outages).",
            "n1_emergency_loading_pct": "Post-outage loading limit, % (default: network limit).",
            "n1_reach_pct": "Corrective post-outage MW reach, % of capacity (default 20).",
            "n1_load_reduction": "Corrective: allow post-outage load reduction (default true).",
        },
        overrides=_OPF_V_OVERRIDES,
    ),
    _declare(
        "evaluate_kpis",
        "Compute KPI-1/2/3, N-0/N-1 margins, deliverable/required flexibility, and action cost comparing "
        "schedule vs cheapest corrective action (or `option`) at one moment.",
        model=_bs.KPIRequest,
        descs={
            "load_scaling_factor": _LOAD_SCALING_DESC,
            "slack_max_mw": _SLACK_MAX_MW_DESC,
            "slack_q_max_mvar": _SLACK_Q_MAX_MVAR_DESC,
            "pg_max_overrides": _PG_MAX_OVERRIDES_DESC,
            "pg_min_overrides": _PG_MIN_OVERRIDES_DESC,
            "fixed_setpoints": _FIXED_SETPOINTS_DESC,
            "opf_current_safety_margin": _CURRENT_SAFETY_MARGIN_DESC,
            "hold_units": "In-service units kept at schedule.",
            "branch_limits": _BRANCH_LIMITS_DESC,
            "option": "Corrective option ref (e.g. 'S3:cheapest') to compare (default: cheapest).",
            "n1": "Also compute N-1 security cost above cheapest (SCOPF; slower).",
        },
        overrides=_OPF_V_OVERRIDES,
    ),
    _declare(
        "kpis_over_time",
        "Evaluate KPIs across a time window (measurements or forecasts); runs moments in parallel.",
        model=_bs.KPIOverTimeRequest,
        descs={
            "start": "First moment (default: clock or forecast start).",
            "end": "Last moment.",
            "hours": "Window hours without end (default 6, max 48).",
            "moments": "Evenly spaced moments, 2–12 (default 6; endpoints kept).",
            "load_scaling_factor": _LOAD_SCALING_DESC,
            "slack_max_mw": _SLACK_MAX_MW_DESC,
            "hold_units": "In-service units kept at schedule.",
            "branch_limits": _BRANCH_LIMITS_DESC,
            "option": "Corrective option ref (e.g. 'S3:cheapest') to compare (default: cheapest).",
            "n1": "Also compute N-1 security cost above cheapest (SCOPF; slower).",
        },
        overrides=_OPF_V_OVERRIDES,
    ),
    _declare(
        "scan_rsa_over_time",
        "Advance clock n_steps × 15 min, running RSA at each tick (voltage envelope, max loadings, violations).",
        props={
            "n_steps": _int_prop("15-min steps (default 4; 96=1d, 672=1w)."),
            "load_scaling_factor": _num_prop(_LOAD_SCALING_DESC),
            "vm_upper_pu": _num_prop(_VM_UPPER_DESC),
            "vm_lower_pu": _num_prop(_VM_LOWER_DESC),
            "max_line_loading_pct": _num_prop(_MAX_LINE_LOADING_DESC),
            "max_trafo_loading_pct": _num_prop(_MAX_TRAFO_LOADING_DESC),
        },
    ),
    _declare(
        "find_worst_case_timestamp",
        "Scan forward without advancing the clock to find the worst timestamp for a stress metric "
        "(returns worst_per_metric for all five). For proposals over a window, use compare_networks study='scan'.",
        model=_bs.WorstCaseRequest,
        descs={
            "metric": "'violations' (default), 'slack_import', 'max_voltage', 'min_voltage', or 'max_loading'.",
            "n_steps": "Ticks to scan from current position (omit for all remaining; 96=1d).",
            "step_size": "Sample every Nth tick (default 1; 3–6 for fast preview).",
            **_LIMIT_DESCS,
        },
    ),
    _declare(
        "scan_scenarios",
        "Parallel RSA over a time window for multiple renewable scaling factors (e.g. [0.7, 1.0, 1.3]). "
        "Does not advance the clock.",
        model=_bs.ScanScenariosRequest,
        descs={
            "sgen_scales": "Renewable output multipliers including 1.0 baseline (2–4 values, e.g. [0.7, 1.0, 1.3]).",
            "start_timestamp": "Window start ISO prefix (default: current clock).",
            "end_timestamp": "Window end ISO prefix, inclusive.",
            "n_steps": "Max ticks per scenario (96=1d, 672=1w).",
            "step_size": "Sample every Nth tick (1=15m, 4=1h, 96=1d).",
            **_GRID_DESCS,
        },
    ),
    _declare(
        "compare_results",
        "Client-side diff of the last two comparable results (two OPFs, or run_rsa then optimize_flexibility): "
        "ΔPg, ΔQg, ΔVm, ΔKPI. Supply only label_a and label_b.",
        props={
            "label_a": _str_prop("Baseline label (default 'Baseline')."),
            "label_b": _str_prop("Scenario label (default 'Scenario')."),
        },
    ),
    _declare(
        "run_probabilistic_rsa",
        "Monte Carlo LHS probabilistic RSA at one moment: violation probabilities and P5/P50/P95 envelopes "
        "under renewable availability and multiplicative load uncertainty. Does not advance the clock.",
        model=_bs.ProbabilisticRSARequest,
        descs={
            "n_samples": "LHS samples (default 200, max 1000).",
            "sgen_sigma": "Relative std dev for renewable availability (default 0.0; set only if requested).",
            "load_sigma": "Relative std dev for load multiplier (default 0.05).",
            **_LIMIT_DESCS,
        },
    ),
    _declare(
        "optimize_robust_flexibility",
        "Robust AC OPF under uncertainty: iterative back-off tightening ('heuristic', default) or scenario "
        "chance-constrained ('scenario'), validated by independent Monte Carlo.",
        model=_bs.RobustFlexibilityRequest,
        descs={
            "robust_method": "'heuristic' (default) or 'scenario'.",
            "sgen_sigma": "Renewable availability std dev (default 0.0; set only if requested).",
            "load_sigma": "Load multiplier std dev (default 0.05).",
            "n_samples": "Pre-OPF Monte Carlo samples (default 200).",
            "risk_target": "Target violation probability (default 0.05 = 95% confidence).",
            "confidence": "Deprecated alias for 1 - risk_target.",
            **_GRID_DESCS,
            "slack_max_mw": _SLACK_MAX_MW_DESC,
            "opf_min_power_factor": _MIN_PF_DESC,
            "target_p_any": "Heuristic stop target override.",
            "max_iter": "Max tighten-and-solve iterations (default 3).",
            "min_improvement": "Min p_any improvement to continue (default 0.005).",
            "validation_samples": "Post-OPF validation samples (default: n_samples).",
            "alpha": "Deprecated alias for risk_target (scenario).",
            "beta": "Scenario K confidence parameter (default 1e-3).",
            "n_scenarios": "Explicit scenario count K.",
            "scenario_k_cap": "Max K cap (default 120).",
            "allowed_violation_fraction": "Scenario discard budget fraction (default 0.0).",
        },
    ),
    _declare(
        "compute_flexibility_envelope",
        "Sweep one generator across a (P, Q) grid (all others held) to map its secure operating region "
        "and safe Q range.",
        model=_bs.FlexibilityEnvelopeRequest,
        descs={
            "gen_name": f"Generator/substation name. {_NAMES_FROM_PROMPT}",
            "p_min_mw": "Min P, MW (default 0.0).",
            "p_max_mw": "Max P, MW (default Pg_max).",
            "q_min_mvar": "Min Q, Mvar (default PF 0.9 absorbing).",
            "q_max_mvar": "Max Q, Mvar (default PF 0.9 injecting).",
            "resolution": "Grid size N×N (default 20, max 25).",
            **_GRID_DESCS,
            "reference_state": "'scada' (default), 'post_opf', or 'custom'.",
            "dispatch_overrides": "For 'custom': {name: p_mw} or {name: {p_mw, q_mvar}}.",
        },
        required=["gen_name"],
    ),
    _declare(
        "compute_hosting_capacity",
        "Compute deterministic or probabilistic hosting capacity (MW) at a bus (or 'all' deterministic) "
        "across reactive strategies (unity, fixed_pf, reactive_proxy) and binding constraints.",
        model=_bs.HostingCapacityRequest,
        descs={
            "bus": "Bus index/label, or 'all' (deterministic only).",
            "q_mode": "'all' (default), 'unity', 'fixed_pf', or 'reactive_proxy' (PF=0.9 envelope).",
            "power_factor": "fixed_pf power factor (default 0.95).",
            "pf_sign": "fixed_pf sign: 'absorbing' (default) or 'injecting'.",
            "mode": "'deterministic' (default) or 'probabilistic'.",
            "risk_threshold": "Probabilistic max violation prob (default 0.05).",
            "n_samples": "Probabilistic samples (default 200, max 1000).",
            "added_gen_sigma": "Probabilistic added-gen sigma (default 0.10).",
            "load_sigma": "Probabilistic load sigma (default 0.0).",
            "uncertainty_scope": "'added_generation_only' (default) or 'added_generation_plus_load'.",
            "p_max_search_mw": "Upper search bound MW (0/omit = auto).",
            "tolerance_mw": "Bisection tolerance MW (default 0.1).",
            **_LIMIT_DESCS,
        },
        required=["bus"],
    ),
    _declare(
        "compute_historical_risk",
        "Empirical violation and near-miss frequencies, worst episodes, and optional conditional risk bins "
        "(hour/load/slack_import) over a time window.",
        model=_bs.HistoricalRiskRequest,
        descs={
            "target": "'all', 'bus:<name>', 'line:<name>', or 'trafo:<name>'.",
            "window_start": "Start timestamp/prefix (date-only expands to 00:00:00).",
            "window_end": "End timestamp/prefix.",
            "condition": "Risk bin variable: 'hour', 'load', or 'slack_import'.",
            "n_bins": "Bins for continuous conditions (default 4).",
            "near_miss_band": "Bus near-miss band p.u. (default 0.005).",
            "worst_n": "Worst episodes returned (default 5).",
            **_GRID_DESCS,
            "parallel": "Parallel snapshot evaluation (default false).",
            "max_workers": "Worker cap when parallel=true.",
        },
    ),
    _declare(
        "compute_violation_attribution",
        "Rank local sensitivities (d_per_mw, d_per_mvar) and relief needed per violated element to identify "
        "which units move it now (use `investigate` for WHY it occurred). Does not advance the clock.",
        model=_bs.AttributionRequest,
        descs={
            "top_n_sources": "Injections tested, largest first (default 20).",
            "top_n_drivers": "Ranked drivers per violated element (default 5).",
            **_GRID_DESCS,
        },
    ),
    _declare(
        "investigate",
        "Causal attribution via Shapley values over AC power flows: WHY an element (or 'all') is outside "
        "limits or changed relative to a reference state. Returns factor shares/verdicts, interactions, "
        "counterfactuals, drill-down, and levers. Grid problems only.",
        model=_bs.InvestigateRequest,
        descs={
            "element": "Bus name, branch label, 'all', or omit if only one element violates.",
            "element_type": "'bus', 'line', or 'trafo' if ambiguous.",
            "reference_timestamp": "Reference moment prefix (default: nearest earlier moment within limits).",
            "reference_data_source": "Compare against other dataset ('forecasts'|'measurements'), same moment.",
            "reference_network": "Compare against another network ('base' or proposal id), same moment.",
            "check_references": "Check robustness across alternative references (default: on if auto-picked).",
            "recurring": "Investigate every episode in window to test if cause recurs.",
            "outage": "Line/trafo out in both states (N-1).",
            "reference_outage": "Different reference outage, or 'none' for intact network.",
            "start_timestamp": "Multi-moment window start prefix.",
            "end_timestamp": "Multi-moment window end prefix (inclusive).",
            "reference_start_timestamp": "Compared window start (default: preceding equal-length window).",
            "reference_end_timestamp": "Compared window end.",
            **_GRID_DESCS,
        },
        overrides={
            "reference_mode": _str_prop(
                "Auto-reference strategy (default 'within_limits').",
                enum=["within_limits", "comfortable", "previous_day"],
            ),
            "classical": _arr_str_prop(
                "Optional classical views beside exact Shapley shares: 'linear', 'tracing'.",
                enum=["linear", "tracing"],
            ),
            "hypotheses": _arr_obj_prop(
                {
                    "name": _str_prop("Short hypothesis label."),
                    "elements": _arr_str_prop(),
                },
                required=["name", "elements"],
                description="Up to 5 custom hypotheses [{name, elements}] "
                            "(bus/unit/branch/tag/'external grid'/'demand'/'units').",
            ),
        },
    ),
    _declare(
        "test_prevention",
        "Test whether a violation episode could have been avoided from its warning margin using candidate "
        "unit actions (or attribution levers if omitted) via AC power flows across the episode.",
        model=_bs.PreventionRequest,
        descs={
            "element": "Target bus/line/trafo (omit if only one violates).",
            "element_type": "'bus', 'line', or 'trafo'.",
            "warning_margin": "Warning margin (default 0.01 p.u. or 10 pp).",
            "outage": "Line/trafo out throughout.",
            "combine": "Also test all actions combined.",
        },
        overrides={
            "actions": _arr_obj_prop(
                {
                    "unit": _str_prop(),
                    "p_change_mw": _num_prop("Delta active output (MW)."),
                    "setpoint_pu": _num_prop("New V setpoint (p.u.)."),
                    "setpoint_change": _num_prop("Delta V setpoint (p.u.)."),
                },
                required=["unit"],
                description="Up to 4 actions, each with unit and one change.",
            ),
        },
    ),
    _declare(
        "look_ahead",
        "Forecast horizon scan (default 24h): upcoming violation episodes, decision lead times, main causes, "
        "smallest sufficient preventive actions, and forecast-error robustness.",
        model=_bs.LookAheadRequest,
        descs={
            "start_timestamp": "Horizon start prefix (default: clock or forecast start).",
            "hours": "Horizon hours (default 24, max 72).",
            "elements": "Subset of buses/lines/trafos (default: all).",
            "uncertainty_pct": "Forecast error stress % (+demand, -renewables; default 5).",
            "max_episodes": "Severe episodes analyzed in full (default 5).",
        },
        props={"data_source": _str_prop("'forecasts' (default) or 'measurements'.")},
    ),
    _declare(
        "record_investigation",
        "Record all investigation hypotheses (supported/refuted/untested) once done, before answering. "
        "Supported/refuted require evidence tool names (and matching investigate `factor`). Untested requires "
        "missing_tool and missing_kind ('analysis'|'data').",
        props={
            "symptom": _str_prop("Investigated symptom."),
            "hypotheses": _arr_obj_prop(
                {
                    "hypothesis": _str_prop("One-line cause hypothesis."),
                    "verdict": _str_prop(enum=["supported", "refuted", "untested"]),
                    "evidence": _arr_str_prop("Deciding tool names (supported/refuted)."),
                    "factor": _str_prop("Matching investigate factor name, if any."),
                    "finding": _str_prop("One-sentence finding with figures."),
                    "missing_tool": _str_prop("Untested: tool needed (inputs/outputs)."),
                    "missing_kind": _str_prop(
                        "Untested: 'analysis' (missing computation) or 'data' (missing external input).",
                        enum=["analysis", "data"],
                    ),
                },
                required=["hypothesis", "verdict"],
            ),
        },
        required=["symptom", "hypotheses"],
    ),
    _declare(
        "edit_proposal",
        "Create or append edits to a what-if network proposal (base is never modified). "
        "Study via `network='<id>'` or `compare_networks`. Pass only fields needed by each `op`. "
        "If `needs_operator` is returned, ask the operator verbatim; report any `assumed` defaults.",
        model=_bs.ProposalEditRequest,
        descs={
            "proposal": "Proposal id (letters/digits/'_'/'-'), e.g. 'dc_bus9'.",
            "replace": "Replace edits instead of appending (default false).",
        },
        overrides={
            "edits": _arr_obj_prop(_EDIT_ITEM_PROPS, required=["op"], description="Ordered edits to apply."),
        },
        required=["proposal", "edits"],
    ),
    _declare(
        "get_data_quality",
        "Quality report of loaded measurements/forecasts: coverage, gaps, measured reactive columns, "
        "implausible values, and voltage-controlled units not following measured Q. Runs no study.",
    ),
    _declare(
        "set_load_power_factor",
        "Change or reset the session's default load power factor (for later studies). For one-off studies "
        "pass `load_power_factor` on that tool instead.",
        props={
            "value": _num_prop("Lagging pf, 0.5–1.0."),
            "reset": _bool_prop("Reset to default."),
        },
    ),
    _declare(
        "set_generator_model",
        "List (no args) or update per-unit reactive control ('voltage'|'power_factor'|'fixed_q'), limits, "
        "or dispatchability on the base network (only when operator asks).",
        model=_bs.GeneratorModelRequest,
        descs={"reset": "Reset all units as loaded."},
        overrides={
            "changes": _arr_obj_prop(
                {
                    "unit": _str_prop("Unit name."),
                    "setting": _str_prop(
                        "control→`control`; vm_pu/pf/q_mvar/q_min_mvar/q_max_mvar→`value`; "
                        "absorbing/dispatchable→`on`.",
                        enum=["control", "vm_pu", "pf", "q_mvar", "q_min_mvar", "q_max_mvar",
                              "absorbing", "dispatchable"],
                    ),
                    "control": _str_prop("For setting='control'.", enum=["voltage", "power_factor", "fixed_q"]),
                    "value": _num_prop("For numeric settings."),
                    "on": _bool_prop("For absorbing/dispatchable."),
                },
                required=["unit", "setting"],
                description="Items of {unit, setting, control|value|on}.",
            ),
        },
    ),
    _declare(
        "describe_network",
        "Query the CIM/semantic layer for element identity and topology (each fact carries its basis: "
        "stated/named/inferred/unknown). Supports units, loads, switches, feeders, data provenance, "
        "voltage_levels, substations, external_grid, summary, around (with PF-checked tie restoration), "
        "select (semantic query), issues, changes (proposal CIM diff), and model (CIM coverage).",
        props={
            "about": _str_prop(
                "Aspect to describe (default 'summary').",
                enum=["summary", "units", "loads", "voltage_levels", "substations", "external_grid",
                      "switches", "feeders", "data", "around", "select", "issues", "changes", "model"],
            ),
            "element": _str_prop(
                "For 'around': element/substation/mRID. For 'select': phrase (e.g. 'solar units on feeder X')."
            ),
        },
    ),
    _declare(
        "read_network_tables",
        "Read raw pandapower element tables (bus, line, trafo, switch, load, sgen, gen, storage, ext_grid).",
        props={
            "tables": _arr_str_prop(
                "Tables to read (default all).",
                enum=["bus", "line", "trafo", "switch", "load", "sgen", "gen", "storage", "ext_grid"],
            ),
        },
    ),
    _declare(
        "declare_network_facts",
        "Record operator-stated unit energy sources or load categories (never guess; 'unknown' withdraws). "
        "Wind/solar declarations are used by renewable scaling.",
        model=_bs.DeclarationRequest,
        descs={"reset": "Withdraw all declarations."},
        overrides={
            "units": _arr_obj_prop(
                {
                    "unit": _str_prop("Unit name or bus."),
                    "source": _str_prop(enum=[
                        "wind", "solar", "hydro", "bioenergy", "thermal", "nuclear",
                        "storage", "conventional", "other", "unknown",
                    ]),
                },
                required=["unit", "source"],
            ),
            "loads": _arr_obj_prop(
                {
                    "load": _str_prop("Load name."),
                    "category": _str_prop(enum=[
                        "residential", "commercial", "industrial", "commercial_industrial",
                        "rural", "agricultural", "ev_charging", "data_centre", "heat_pump",
                        "network", "other", "unknown",
                    ]),
                },
                required=["load", "category"],
            ),
        },
    ),
    _declare(
        "set_unit_costs",
        "List (no args) or update unit/external-grid/load costs (c0/c1/c2, up/down redispatch, Q price/band, "
        "DR/relief) used to price flexibility options.",
        model=_bs.CostsRequest,
        descs={"reset": "Reset all costs to defaults."},
        overrides={
            "changes": _arr_obj_prop(
                {
                    "unit": _str_prop("Unit/load name or 'External grid'."),
                    "field": _str_prop(
                        "Cost field to set.",
                        enum=[
                            "cost_eur_per_mwh", "cost_eur_per_mw2h", "cost_eur_per_h",
                            "up_eur_per_mwh", "down_eur_per_mwh", "q_eur_per_mvarh",
                            "q_band_tan_phi", "q_penalty_eur_per_mvarh", "dr_share_pct",
                            "dr_eur_per_mwh", "relief_eur_per_mwh",
                        ],
                    ),
                    "value": _num_prop("New value."),
                    "to_default": _bool_prop("Reset field to default."),
                },
                required=["unit", "field"],
                description="Items of {unit, field, value|to_default}.",
            ),
        },
    ),
    _declare(
        "rename_elements",
        "List (no args) or rename buses, lines, trafos, loads, or units when the operator asks.",
        model=_bs.NamesRequest,
        descs={"reset": "Restore all original names."},
        overrides={
            "changes": _arr_obj_prop(
                {
                    "element_type": _str_prop(enum=["bus", "line", "trafo", "load", "gen", "sgen"]),
                    "element": _str_prop("Current name, label, or index."),
                    "name": _str_prop("New unique name (empty restores original)."),
                },
                required=["element_type", "element", "name"],
            ),
        },
    ),
    _declare(
        "compare_networks",
        "Compare base (or `against`) vs proposal (or up to 6 `proposals`) at the same operating point "
        "(study='rsa'|'n1'|'opf') or over a window (study='scan'). Returns diffs and ranking table.",
        model=_bs.CompareNetworksRequest,
        descs={
            "proposal": "Proposal id to compare.",
            "proposals": "Up to 6 proposal ids to rank.",
            "against": "Reference proposal id instead of base.",
            "start_timestamp": "scan: start prefix.",
            "end_timestamp": "scan: end prefix.",
            "step_size": "scan: every Nth tick.",
            **_GRID_DESCS,
        },
        overrides={
            "study": _str_prop("'rsa' (default), 'n1', 'opf', or 'scan' (window).",
                               enum=["rsa", "n1", "opf", "scan"]),
        },
    ),
    _declare(
        "flexibility_over_time",
        "Multi-moment flexibility: study='hold' (how long an option holds), 'plan' (steady multi-period "
        "dispatch plan), or 'security' (hour-by-hour N-1 security cost above cheapest).",
        model=_bs.PlanRequest,
        descs={
            "start": "plan/security: start moment (default: clock).",
            "end": "plan/security: end moment.",
            "hours": "Window hours without end (default 6).",
            "moments": "plan/security: evenly spaced moments, 2–12 (default 6).",
            "objective": "plan objective.",
            "steadiness": "plan: steadiness weight 0–10 (default 1).",
            "ramp_pct_per_h": "plan: ramp limit, % capacity/h.",
            "load_scaling_factor": _LOAD_SCALING_DESC,
            "hold_units": "plan/security: units held at schedule.",
            "branch_limits": _BRANCH_LIMITS_DESC,
        },
        overrides={
            "study": _str_prop(enum=["hold", "plan", "security"]),
            "option": _str_prop("hold: option ref (e.g. 'S3:cheapest')."),
            "n1": _str_prop("security: N-1 mode (default preventive).",
                            enum=["preventive", "corrective", "both"]),
            "screen_n1": _bool_prop("hold: run N-1 screen at each moment."),
        },
        required=["study"],
    ),
]


def hidden_tool_names() -> frozenset[str]:
    """Tools withheld from the model this turn: the semantic layer's when it is
    switched off (`config.ontology_enabled`), those an ablation hides
    (`config.hidden_tools`), and the evaluation-only ones unless their arm is on
    (`tool_registry.EVALUATION_ONLY`). Only the last in normal use."""
    from .config import hidden_tools, ontology_enabled, raw_tables_enabled
    from .tool_registry import EVALUATION_ONLY, expand_hidden
    hidden = set(expand_hidden(hidden_tools()))
    if not ontology_enabled():
        hidden |= {"describe_network", "declare_network_facts"}
    if not raw_tables_enabled():
        hidden |= EVALUATION_ONLY
    return frozenset(hidden)


TOOLS: list[ToolBundle] = [ToolBundle(function_declarations=list(_DECLARATIONS))]
JSON_SCHEMA_TOOLS: list[dict[str, Any]] = to_json_schema_tools(TOOLS)


def tools_for_model() -> list[ToolBundle]:
    """The declarations the model is given: all of TOOLS, less the hidden ones."""
    hidden = hidden_tool_names()
    if not hidden:
        return TOOLS
    return [ToolBundle(function_declarations=[
        fd for t in TOOLS for fd in t.function_declarations if fd.name not in hidden
    ])]


# Automatically wired from `REGISTRY` + `REGISTERED_HANDLERS` / `tools.<name>`
# so no separate 37-line dispatch table has to be maintained by hand.
TOOL_DISPATCH: dict[str, Callable] = {
    fd.name: REGISTERED_HANDLERS.get(fd.name) or getattr(tools, fd.name)
    for fd in _DECLARATIONS
}
