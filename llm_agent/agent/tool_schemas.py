"""
tool_schemas.py — Gemini FunctionDeclaration schemas for the digital twin tools.

Every schema here is sent on every request, so description length is a running
cost: measured when there were twenty-two tools, they were ~11.9k tokens of
each prompt (~13.8k before the October 2026 trim of repeated OPF parameter
advice, "Returns:" field lists and example-question lists); there are more
tools now, and that figure has not been re-measured. This is the compacted
form, kept after a trial
against a longer version — descriptions were tightened and grid-specific facts
(substation names included) removed, deferring to the system prompt,
which is rebuilt from live backend constants and therefore describes the
network actually loaded. Schemas are built once at import and cannot follow an
upload.

Exports:
  TOOLS: list           — passable directly to genai.GenerativeModel(tools=TOOLS)
  TOOL_DISPATCH: dict   — maps schema name → implementation in tools.py
"""

from __future__ import annotations

from typing import Callable

from google import genai

from . import tools
from .tool_registry import POINT, REGISTRY

# Tool schemas are built once at import, so anything grid-specific baked in here
# is frozen to whatever network happened to be the default — it does NOT follow
# the network the user actually loads. Substation names and the slack-bus name
# therefore live only in the system prompt, which is rebuilt from live backend
# constants on every turn (see system_prompt.build_system_prompt). Descriptions
# below point at it rather than repeating values that would go stale and
# contradict it.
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

_BRANCH_LIMITS_DESC = "Per-branch rating cap, %: {name/tag: %} (10–100)."
_OPTION_DESC = (
    "Optional corrective option ref from a prior optimize_flexibility(options=true) call "
    "(e.g. 'S2:cheapest'). Omit for normal schedule studies (never pass 'base' or 'none')."
)

_PG_MIN_OVERRIDES_DESC = "Per-unit min P, MW: {unit: MW}."

_MIN_PF_DESC = "Min generator pf in OPF (default 0.95)."

_CURRENT_SAFETY_MARGIN_DESC = "OPF branch rating fraction (0–1, default 0.9)."

# Shared by most tools: full semantics declared once in system prompt.
_VM_UPPER_DESC = "Upper V limit, p.u."
_VM_LOWER_DESC = "Lower V limit, p.u."
_MAX_LINE_LOADING_DESC = "Line limit, %."
_MAX_TRAFO_LOADING_DESC = "Trafo limit, %."



def _str_prop(description: str) -> dict:
    return {"type": "string", "description": description}


def _num_prop(description: str) -> dict:
    return {"type": "number", "description": description}


def _int_prop(description: str) -> dict:
    return {"type": "integer", "description": description}


def _bool_prop(description: str) -> dict:
    return {"type": "boolean", "description": description}


def _arr_str_prop(description: str) -> dict:
    return {"type": "array", "items": {"type": "string"}, "description": description}


# ---------------------------------------------------------------------------
# FunctionDeclaration builders
# ---------------------------------------------------------------------------

_locate_network_element = genai.types.FunctionDeclaration(
    name="locate_network_element",
    description=(
        "Look up one bus, line, or transformer by name: type, connections, and element_index. "
        "Call BEFORE tools taking element_type/element_index (never guess indices). Topology only."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "element": _str_prop("Bus, line, or trafo name."),
        },
        required=["element"],
    ),
)

_get_current_timestamp = genai.types.FunctionDeclaration(
    name="get_current_timestamp",
    description="Get the current simulation timestamp. Call before time-dependent analyses.",
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
        },
    ),
)

_advance_timestamp = genai.types.FunctionDeclaration(
    name="advance_timestamp",
    description="Advance simulation clock by N 15-min ticks or jump to target_timestamp.",
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "steps": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="15-min ticks to advance (default 1; ignored if target_timestamp set).",
            ),
            "target_timestamp": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="ISO timestamp or prefix to jump to (e.g. '2022-03-15 08').",
            ),
        },
    ),
)

_run_rsa = genai.types.FunctionDeclaration(
    name="run_rsa",
    description="Run N-0 Real-time Security Assessment (AC power flow): voltages, branch loadings, and violations.",
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "load_scaling_factor": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_LOAD_SCALING_DESC,
            ),
            "vm_upper_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_UPPER_DESC,
            ),
            "vm_lower_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_LOWER_DESC,
            ),
            "max_line_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_LINE_LOADING_DESC,
            ),
            "max_trafo_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_TRAFO_LOADING_DESC,
            ),
            "option": genai.types.Schema(type=genai.types.Type.STRING, description=_OPTION_DESC),
        },
    ),
)

_simulate_contingency = genai.types.FunctionDeclaration(
    name="simulate_contingency",
    description=(
        "Simulate a single N-1 contingency (one line or trafo outage). Returns security status, violations, "
        "unsupplied_buses, and (if CIM temporary limits exist) temporary_limit / time_to_act_s."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "element_type": genai.types.Schema(
                type=genai.types.Type.STRING,
                description=_ELEMENT_TYPE_DESC,
            ),
            "element_index": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="0-based index from locate_network_element (never guess).",
            ),
            "load_scaling_factor": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_LOAD_SCALING_DESC,
            ),
            "vm_upper_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_UPPER_DESC,
            ),
            "vm_lower_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_LOWER_DESC,
            ),
            "max_line_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_LINE_LOADING_DESC,
            ),
            "max_trafo_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_TRAFO_LOADING_DESC,
            ),
            "option": genai.types.Schema(type=genai.types.Type.STRING, description=_OPTION_DESC),
        },
        required=["element_type", "element_index"],
    ),
)

_simulate_all_contingencies = genai.types.FunctionDeclaration(
    name="simulate_all_contingencies",
    description=(
        "Full N-1 security sweep across all lines/trafos (or one CIM `scope`). "
        "With `option`, screens that corrective dispatch (N-1-1 if it had an outage). "
        "Reports temporary_limit / time_to_act_s when CIM defines temporary limits."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "scope": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="CIM scope: voltage level ('20 kV'), feeder, or substation name (default: all).",
            ),
            "option": genai.types.Schema(
                type=genai.types.Type.STRING,
                description=_OPTION_DESC,
            ),
            "load_scaling_factor": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_LOAD_SCALING_DESC,
            ),
            "vm_upper_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_UPPER_DESC,
            ),
            "vm_lower_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_LOWER_DESC,
            ),
            "max_line_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_LINE_LOADING_DESC,
            ),
            "max_trafo_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_TRAFO_LOADING_DESC,
            ),
        },
    ),
)

_optimize_contingency = genai.types.FunctionDeclaration(
    name="optimize_contingency",
    description=(
        "Compute corrective AC OPF dispatch after one N-1 outage. "
        "Supports options, hold_units, near_optimal(_pct), branch_limits as in optimize_flexibility."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "element_type": genai.types.Schema(
                type=genai.types.Type.STRING,
                description=_ELEMENT_TYPE_DESC,
            ),
            "element_index": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="0-based outage index from locate_network_element.",
            ),
            "options": genai.types.Schema(
                type=genai.types.Type.BOOLEAN,
                description="Return multiple corrective options.",
            ),
            "hold_units": genai.types.Schema(
                type=genai.types.Type.ARRAY,
                items=genai.types.Schema(type=genai.types.Type.STRING),
                description="In-service units kept at schedule.",
            ),
            "near_optimal": genai.types.Schema(
                type=genai.types.Type.BOOLEAN,
                description="Return near-optimal alternatives.",
            ),
            "near_optimal_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Max % above cheapest (default 10).",
            ),
            "branch_limits": genai.types.Schema(
                type=genai.types.Type.OBJECT,
                description=_BRANCH_LIMITS_DESC,
            ),
            "load_scaling_factor": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_LOAD_SCALING_DESC,
            ),
            "vm_upper_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_OPF_VM_UPPER_DESC,
            ),
            "vm_lower_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_OPF_VM_LOWER_DESC,
            ),
            "opf_lambda_p": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_OPF_LAMBDA_P_DESC,
            ),
            "opf_lambda_q": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_OPF_LAMBDA_Q_DESC,
            ),
            "pg_max_overrides": genai.types.Schema(
                type=genai.types.Type.OBJECT,
                description=_PG_MAX_OVERRIDES_DESC,
            ),
            "pg_min_overrides": genai.types.Schema(
                type=genai.types.Type.OBJECT,
                description=_PG_MIN_OVERRIDES_DESC,
            ),
            "fixed_setpoints": genai.types.Schema(
                type=genai.types.Type.OBJECT,
                description=_FIXED_SETPOINTS_DESC,
            ),
            "opf_min_power_factor": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MIN_PF_DESC,
            ),
            "opf_current_safety_margin": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_CURRENT_SAFETY_MARGIN_DESC,
            ),
        },
        required=["element_type", "element_index"],
    ),
)

_optimize_flexibility = genai.types.FunctionDeclaration(
    name="optimize_flexibility",
    description=(
        "Solve N-0 AC OPF (SMFAE) to clear violations via generator redispatch. "
        "options=true returns multiple power-flow-checked options (named strategies or near_optimal alternatives); "
        "`n1` computes N-1 security-constrained options."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "options": genai.types.Schema(
                type=genai.types.Type.BOOLEAN,
                description="Return multiple corrective options instead of single dispatch.",
            ),
            "hold_units": genai.types.Schema(
                type=genai.types.Type.ARRAY,
                items=genai.types.Schema(type=genai.types.Type.STRING),
                description="In-service units kept at schedule (no instruction).",
            ),
            "near_optimal": genai.types.Schema(
                type=genai.types.Type.BOOLEAN,
                description="With options=true: cheapest + diverse near-optimal alternatives.",
            ),
            "near_optimal_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Max % above cheapest (default 10).",
            ),
            "branch_limits": genai.types.Schema(
                type=genai.types.Type.OBJECT,
                description=_BRANCH_LIMITS_DESC,
            ),
            "n1": genai.types.Schema(
                type=genai.types.Type.STRING,
                enum=["preventive", "corrective", "both"],
                description="N-1 secure options: preventive, corrective (returns plan), or both.",
            ),
            "n1_outages": genai.types.Schema(
                type=genai.types.Type.ARRAY,
                items=genai.types.Schema(type=genai.types.Type.STRING),
                description="Outage names/tags to secure (default: critical outages).",
            ),
            "n1_emergency_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Post-outage loading limit, % (default: network limit).",
            ),
            "n1_reach_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Corrective post-outage MW reach, % of capacity (default 20).",
            ),
            "n1_load_reduction": genai.types.Schema(
                type=genai.types.Type.BOOLEAN,
                description="Corrective: allow post-outage load reduction (default true).",
            ),
            "near_optimal_methods": genai.types.Schema(
                type=genai.types.Type.ARRAY,
                items=genai.types.Schema(type=genai.types.Type.STRING,
                                         enum=["hsj", "unit_ranges", "objectives", "random"]),
                description="Alternative search methods (default all).",
            ),
            "near_optimal_count": genai.types.Schema(
                type=genai.types.Type.INTEGER, description="Alternatives shown, 1–5 (default 5).",
            ),
            "from_option": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Start from corrective option ref instead of schedule.",
            ),
            "load_scaling_factor": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_LOAD_SCALING_DESC,
            ),
            "disabled_generators": genai.types.Schema(
                type=genai.types.Type.ARRAY,
                items=genai.types.Schema(type=genai.types.Type.STRING),
                description=_DISABLED_GEN_DESC,
            ),
            "slack_max_mw": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_SLACK_MAX_MW_DESC,
            ),
            "slack_q_max_mvar": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_SLACK_Q_MAX_MVAR_DESC,
            ),
            "vm_upper_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_OPF_VM_UPPER_DESC,
            ),
            "vm_lower_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_OPF_VM_LOWER_DESC,
            ),
            "opf_lambda_p": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_OPF_LAMBDA_P_DESC,
            ),
            "opf_lambda_q": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_OPF_LAMBDA_Q_DESC,
            ),
            "pg_max_overrides": genai.types.Schema(
                type=genai.types.Type.OBJECT,
                description=_PG_MAX_OVERRIDES_DESC,
            ),
            "pg_min_overrides": genai.types.Schema(
                type=genai.types.Type.OBJECT,
                description=_PG_MIN_OVERRIDES_DESC,
            ),
            "fixed_setpoints": genai.types.Schema(
                type=genai.types.Type.OBJECT,
                description=_FIXED_SETPOINTS_DESC,
            ),
            "opf_min_power_factor": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MIN_PF_DESC,
            ),
            "opf_current_safety_margin": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_CURRENT_SAFETY_MARGIN_DESC,
            ),
        },
    ),
)

_KPI_OPTION_DESC = "Corrective option ref (e.g. 'S3:cheapest') to compare (default: cheapest)."
_KPI_N1_DESC = "Also compute N-1 security cost above cheapest (SCOPF; slower)."


def _kpi_conditions() -> dict:
    """The arguments both KPI tools take: what to compare, and the options' conditions."""
    return {
        "option": genai.types.Schema(type=genai.types.Type.STRING, description=_KPI_OPTION_DESC),
        "n1": genai.types.Schema(type=genai.types.Type.STRING, enum=["preventive", "corrective", "both"],
                                 description=_KPI_N1_DESC),
        "hold_units": genai.types.Schema(type=genai.types.Type.ARRAY,
                                         items=genai.types.Schema(type=genai.types.Type.STRING),
                                         description="In-service units kept at schedule."),
        "branch_limits": genai.types.Schema(type=genai.types.Type.OBJECT, description=_BRANCH_LIMITS_DESC),
        "load_scaling_factor": genai.types.Schema(type=genai.types.Type.NUMBER, description=_LOAD_SCALING_DESC),
        "slack_max_mw": genai.types.Schema(type=genai.types.Type.NUMBER, description=_SLACK_MAX_MW_DESC),
        "slack_q_max_mvar": genai.types.Schema(type=genai.types.Type.NUMBER, description=_SLACK_Q_MAX_MVAR_DESC),
        "vm_upper_pu": genai.types.Schema(type=genai.types.Type.NUMBER, description=_OPF_VM_UPPER_DESC),
        "vm_lower_pu": genai.types.Schema(type=genai.types.Type.NUMBER, description=_OPF_VM_LOWER_DESC),
        "pg_max_overrides": genai.types.Schema(type=genai.types.Type.OBJECT, description=_PG_MAX_OVERRIDES_DESC),
        "pg_min_overrides": genai.types.Schema(type=genai.types.Type.OBJECT, description=_PG_MIN_OVERRIDES_DESC),
        "fixed_setpoints": genai.types.Schema(type=genai.types.Type.OBJECT, description=_FIXED_SETPOINTS_DESC),
        "opf_current_safety_margin": genai.types.Schema(type=genai.types.Type.NUMBER,
                                                        description=_CURRENT_SAFETY_MARGIN_DESC),
    }


_evaluate_kpis = genai.types.FunctionDeclaration(
    name="evaluate_kpis",
    description=(
        "Compute KPI-1/2/3, N-0/N-1 margins, deliverable/required flexibility, and action cost "
        "comparing schedule vs cheapest corrective action (or `option`) at one moment."
    ),
    parameters=genai.types.Schema(type=genai.types.Type.OBJECT, properties=_kpi_conditions()),
)

_kpis_over_time = genai.types.FunctionDeclaration(
    name="kpis_over_time",
    description="Evaluate KPIs across a time window (measurements or forecasts); runs moments in parallel.",
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "start": genai.types.Schema(type=genai.types.Type.STRING,
                                        description="First moment (default: clock or forecast start)."),
            "end": genai.types.Schema(type=genai.types.Type.STRING, description="Last moment."),
            "hours": genai.types.Schema(type=genai.types.Type.NUMBER,
                                        description="Window hours without end (default 6, max 48)."),
            "moments": genai.types.Schema(type=genai.types.Type.INTEGER,
                                          description="Evenly spaced moments, 2–12 (default 6; endpoints kept)."),
            **{k: v for k, v in _kpi_conditions().items()
               if k in ("option", "n1", "hold_units", "branch_limits", "load_scaling_factor", "slack_max_mw",
                        "vm_upper_pu", "vm_lower_pu")},
        },
    ),
)

_get_element_timeseries = genai.types.FunctionDeclaration(
    name="get_element_timeseries",
    description=(
        "Scan a time range for one bus (vm_pu), line (loading %), or trafo (loading %) plus active flow. "
        "Does not advance the clock."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "element_type": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="'bus', 'line', or 'trafo'.",
            ),
            "element_name": genai.types.Schema(
                type=genai.types.Type.STRING,
                description=f"Element name or partial match. {_NAMES_FROM_PROMPT}",
            ),
            "start_timestamp": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Window start ISO prefix (default: current clock).",
            ),
            "end_timestamp": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Window end ISO prefix, inclusive (default: dataset end).",
            ),
            "n_steps": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Max 15-min ticks (96=1d, 672=1w).",
            ),
            "step_size": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Sample every Nth tick (1=15m, 4=1h, 96=1d).",
            ),
            "load_scaling_factor": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_LOAD_SCALING_DESC,
            ),
            "vm_upper_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_UPPER_DESC,
            ),
            "vm_lower_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_LOWER_DESC,
            ),
            "max_line_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_LINE_LOADING_DESC,
            ),
            "max_trafo_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_TRAFO_LOADING_DESC,
            ),
        },
        required=["element_type", "element_name"],
    ),
)

_get_current_conditions = genai.types.FunctionDeclaration(
    name="get_current_conditions",
    description=(
        "Fast power-flow snapshot: per-unit Pg/Pg_max/Qg, per-load P/Q, external-grid import, "
        "and network totals (generation, load, losses)."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={},
    ),
)

_compare_results = genai.types.FunctionDeclaration(
    name="compare_results",
    description=(
        "Client-side diff of the last two comparable results (two OPFs, or run_rsa then optimize_flexibility): "
        "ΔPg, ΔQg, ΔVm, ΔKPI. Supply only label_a and label_b."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "label_a": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Baseline label (default 'Baseline').",
            ),
            "label_b": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Scenario label (default 'Scenario').",
            ),
        },
    ),
)

_scan_rsa_over_time = genai.types.FunctionDeclaration(
    name="scan_rsa_over_time",
    description="Advance clock n_steps × 15 min, running RSA at each tick (voltage envelope, max loadings, violations).",
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "n_steps": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="15-min steps (default 4; 96=1d, 672=1w).",
            ),
            "load_scaling_factor": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_LOAD_SCALING_DESC,
            ),
            # Declared so a limit the operator set reaches the scan too — the
            # wrapper always accepted them, but without a schema entry the
            # model could not send them and the turn could not inherit them.
            "vm_upper_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_UPPER_DESC,
            ),
            "vm_lower_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_LOWER_DESC,
            ),
            "max_line_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_LINE_LOADING_DESC,
            ),
            "max_trafo_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_TRAFO_LOADING_DESC,
            ),
        },
    ),
)

_scan_scenarios = genai.types.FunctionDeclaration(
    name="scan_scenarios",
    description=(
        "Parallel RSA over a time window for multiple renewable scaling factors (e.g. [0.7, 1.0, 1.3]). "
        "Does not advance the clock."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "sgen_scales": genai.types.Schema(
                type=genai.types.Type.ARRAY,
                items=genai.types.Schema(type=genai.types.Type.NUMBER),
                description="Renewable output multipliers including 1.0 baseline (2–4 values, e.g. [0.7, 1.0, 1.3]).",
            ),
            "start_timestamp": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Window start ISO prefix (default: current clock).",
            ),
            "end_timestamp": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Window end ISO prefix, inclusive.",
            ),
            "n_steps": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Max ticks per scenario (96=1d, 672=1w).",
            ),
            "step_size": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Sample every Nth tick (1=15m, 4=1h, 96=1d).",
            ),
            "load_scaling_factor": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_LOAD_SCALING_DESC,
            ),
            "vm_upper_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_UPPER_DESC,
            ),
            "vm_lower_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_LOWER_DESC,
            ),
            "max_line_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_LINE_LOADING_DESC,
            ),
            "max_trafo_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_TRAFO_LOADING_DESC,
            ),
        },
    ),
)

_find_worst_case_timestamp = genai.types.FunctionDeclaration(
    name="find_worst_case_timestamp",
    description=(
        "Scan forward without advancing the clock to find the worst timestamp for a stress metric "
        "(returns worst_per_metric for all five). For proposals over a window, use compare_networks study='scan'."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "metric": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="'violations' (default), 'slack_import', 'max_voltage', 'min_voltage', or 'max_loading'.",
            ),
            "n_steps": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Ticks to scan from current position (omit for all remaining; 96=1d).",
            ),
            "step_size": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Sample every Nth tick (default 1; 3–6 for fast preview).",
            ),
            "data_source": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="'measurements'|'forecasts'. Omitted: kept from earlier in this question.",
            ),
            "vm_upper_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_UPPER_DESC,
            ),
            "vm_lower_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_LOWER_DESC,
            ),
            "max_line_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_LINE_LOADING_DESC,
            ),
            "max_trafo_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_TRAFO_LOADING_DESC,
            ),
        },
    ),
)

# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

_run_probabilistic_rsa = genai.types.FunctionDeclaration(
    name="run_probabilistic_rsa",
    description=(
        "Monte Carlo LHS probabilistic RSA at one moment: violation probabilities and P5/P50/P95 envelopes "
        "under renewable availability and multiplicative load uncertainty. Does not advance the clock."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "n_samples": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="LHS samples (default 200, max 1000).",
            ),
            "sgen_sigma": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Relative std dev for renewable availability (default 0.0; set only if requested).",
            ),
            "load_sigma": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Relative std dev for load multiplier (default 0.05).",
            ),
            "vm_upper_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_UPPER_DESC,
            ),
            "vm_lower_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_LOWER_DESC,
            ),
            "max_line_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_LINE_LOADING_DESC,
            ),
            "max_trafo_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_TRAFO_LOADING_DESC,
            ),
        },
    ),
)

_optimize_robust_flexibility = genai.types.FunctionDeclaration(
    name="optimize_robust_flexibility",
    description=(
        "Robust AC OPF under uncertainty: iterative back-off tightening ('heuristic', default) or "
        "scenario chance-constrained ('scenario'), validated by independent Monte Carlo."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "opf_min_power_factor": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MIN_PF_DESC,
            ),
            "risk_target": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Target violation probability (default 0.05 = 95% confidence).",
            ),
            "robust_method": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="'heuristic' (default) or 'scenario'.",
            ),
            "sgen_sigma": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Renewable availability std dev (default 0.0; set only if requested).",
            ),
            "load_sigma": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Load multiplier std dev (default 0.05).",
            ),
            "confidence": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Deprecated alias for 1 - risk_target.",
            ),
            "n_samples": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Pre-OPF Monte Carlo samples (default 200).",
            ),
            "validation_samples": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Post-OPF validation samples (default: n_samples).",
            ),
            "vm_upper_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_UPPER_DESC,
            ),
            "vm_lower_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_LOWER_DESC,
            ),
            "slack_max_mw": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_SLACK_MAX_MW_DESC,
            ),
            "load_scaling_factor": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_LOAD_SCALING_DESC,
            ),
            "target_p_any": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Heuristic stop target override.",
            ),
            "max_iter": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Max tighten-and-solve iterations (default 3).",
            ),
            "min_improvement": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Min p_any improvement to continue (default 0.005).",
            ),
            "alpha": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Deprecated alias for risk_target (scenario).",
            ),
            "beta": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Scenario K confidence parameter (default 1e-3).",
            ),
            "n_scenarios": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Explicit scenario count K.",
            ),
            "scenario_k_cap": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Max K cap (default 120).",
            ),
            "allowed_violation_fraction": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Scenario discard budget fraction (default 0.0).",
            ),
            "max_line_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_LINE_LOADING_DESC,
            ),
            "max_trafo_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_TRAFO_LOADING_DESC,
            ),
        },
    ),
)


_compute_flexibility_envelope = genai.types.FunctionDeclaration(
    name="compute_flexibility_envelope",
    description=(
        "Sweep one generator across a (P, Q) grid (all others held) to map its secure operating region "
        "and safe Q range."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "gen_name": genai.types.Schema(
                type=genai.types.Type.STRING,
                description=f"Generator/substation name. {_NAMES_FROM_PROMPT}",
            ),
            "p_min_mw": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Min P, MW (default 0.0).",
            ),
            "p_max_mw": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Max P, MW (default Pg_max).",
            ),
            "q_min_mvar": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Min Q, Mvar (default PF 0.9 absorbing).",
            ),
            "q_max_mvar": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Max Q, Mvar (default PF 0.9 injecting).",
            ),
            "resolution": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Grid size N×N (default 20, max 25).",
            ),
            "vm_upper_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_UPPER_DESC,
            ),
            "vm_lower_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_VM_LOWER_DESC,
            ),
            "max_line_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_LINE_LOADING_DESC,
            ),
            "max_trafo_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_MAX_TRAFO_LOADING_DESC,
            ),
            "load_scaling_factor": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_LOAD_SCALING_DESC,
            ),
            "reference_state": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="'scada' (default), 'post_opf', or 'custom'.",
            ),
            "dispatch_overrides": genai.types.Schema(
                type=genai.types.Type.OBJECT,
                description="For 'custom': {name: p_mw} or {name: {p_mw, q_mvar}}.",
            ),
        },
        required=["gen_name"],
    ),
)


_compute_hosting_capacity = genai.types.FunctionDeclaration(
    name="compute_hosting_capacity",
    description=(
        "Compute deterministic or probabilistic hosting capacity (MW) at a bus (or 'all' deterministic) "
        "across reactive strategies (unity, fixed_pf, reactive_proxy) and binding constraints."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "bus": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Bus index/label, or 'all' (deterministic only).",
            ),
            "q_mode": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="'all' (default), 'unity', 'fixed_pf', or 'reactive_proxy' (PF=0.9 envelope).",
            ),
            "power_factor": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="fixed_pf power factor (default 0.95).",
            ),
            "pf_sign": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="fixed_pf sign: 'absorbing' (default) or 'injecting'.",
            ),
            "mode": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="'deterministic' (default) or 'probabilistic'.",
            ),
            "risk_threshold": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Probabilistic max violation prob (default 0.05).",
            ),
            "n_samples": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Probabilistic samples (default 200, max 1000).",
            ),
            "added_gen_sigma": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Probabilistic added-gen sigma (default 0.10).",
            ),
            "load_sigma": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Probabilistic load sigma (default 0.0).",
            ),
            "uncertainty_scope": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="'added_generation_only' (default) or 'added_generation_plus_load'.",
            ),
            "timestamp": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="ISO prefix. Omitted: kept from earlier in this question.",
            ),
            "p_max_search_mw": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Upper search bound MW (0/omit = auto).",
            ),
            "tolerance_mw": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Bisection tolerance MW (default 0.1).",
            ),
            "vm_upper_pu": genai.types.Schema(type=genai.types.Type.NUMBER, description=_VM_UPPER_DESC),
            "vm_lower_pu": genai.types.Schema(type=genai.types.Type.NUMBER, description=_VM_LOWER_DESC),
            "max_line_loading_pct": genai.types.Schema(type=genai.types.Type.NUMBER, description=_MAX_LINE_LOADING_DESC),
            "max_trafo_loading_pct": genai.types.Schema(type=genai.types.Type.NUMBER, description=_MAX_TRAFO_LOADING_DESC),
        },
        required=["bus"],
    ),
)


_compute_historical_risk = genai.types.FunctionDeclaration(
    name="compute_historical_risk",
    description=(
        "Empirical violation and near-miss frequencies, worst episodes, and optional conditional risk bins "
        "(hour/load/slack_import) over a time window."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "target": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="'all', 'bus:<name>', 'line:<name>', or 'trafo:<name>'.",
            ),
            "window_start": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Start timestamp/prefix (date-only expands to 00:00:00).",
            ),
            "window_end": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="End timestamp/prefix.",
            ),
            "condition": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Risk bin variable: 'hour', 'load', or 'slack_import'.",
            ),
            "n_bins": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Bins for continuous conditions (default 4).",
            ),
            "near_miss_band": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Bus near-miss band p.u. (default 0.005).",
            ),
            "worst_n": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Worst episodes returned (default 5).",
            ),
            "load_scaling_factor": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description=_LOAD_SCALING_DESC,
            ),
            "vm_upper_pu": genai.types.Schema(type=genai.types.Type.NUMBER, description=_VM_UPPER_DESC),
            "vm_lower_pu": genai.types.Schema(type=genai.types.Type.NUMBER, description=_VM_LOWER_DESC),
            "max_line_loading_pct": genai.types.Schema(type=genai.types.Type.NUMBER, description=_MAX_LINE_LOADING_DESC),
            "max_trafo_loading_pct": genai.types.Schema(type=genai.types.Type.NUMBER, description=_MAX_TRAFO_LOADING_DESC),
            "parallel": genai.types.Schema(
                type=genai.types.Type.BOOLEAN,
                description="Parallel snapshot evaluation (default false).",
            ),
            "max_workers": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Worker cap when parallel=true.",
            ),
        },
    ),
)
_compute_violation_attribution = genai.types.FunctionDeclaration(
    name="compute_violation_attribution",
    description=(
        "Rank local sensitivities (d_per_mw, d_per_mvar) and relief needed per violated element to identify "
        "which units move it now (use `investigate` for WHY it occurred). Does not advance the clock."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "vm_lower_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER, description=_VM_LOWER_DESC),
            "vm_upper_pu": genai.types.Schema(
                type=genai.types.Type.NUMBER, description=_VM_UPPER_DESC),
            "max_line_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER, description=_MAX_LINE_LOADING_DESC),
            "max_trafo_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER, description=_MAX_TRAFO_LOADING_DESC),
            "load_scaling_factor": genai.types.Schema(
                type=genai.types.Type.NUMBER, description=_LOAD_SCALING_DESC),
            "top_n_sources": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Injections tested, largest first (default 20)."),
            "top_n_drivers": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Ranked drivers per violated element (default 5)."),
        },
    ),
)


_investigate = genai.types.FunctionDeclaration(
    name="investigate",
    description=(
        "Causal attribution via Shapley values over AC power flows: WHY an element (or 'all') is outside "
        "limits or changed relative to a reference state. Returns factor shares/verdicts, interactions, "
        "counterfactuals, drill-down, and levers. Grid problems only."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "element": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Bus name, branch label, 'all', or omit if only one element violates."),
            "element_type": genai.types.Schema(
                type=genai.types.Type.STRING, description="'bus', 'line', or 'trafo' if ambiguous."),
            "reference_timestamp": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Reference moment prefix (default: nearest earlier moment within limits)."),
            "reference_data_source": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Compare against other dataset ('forecasts'|'measurements'), same moment."),
            "reference_network": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Compare against another network ('base' or proposal id), same moment."),
            "recurring": genai.types.Schema(
                type=genai.types.Type.BOOLEAN,
                description="Investigate every episode in window to test if cause recurs."),
            "check_references": genai.types.Schema(
                type=genai.types.Type.BOOLEAN,
                description="Check robustness across alternative references (default: on if auto-picked)."),
            "classical": genai.types.Schema(
                type=genai.types.Type.ARRAY,
                items=genai.types.Schema(type=genai.types.Type.STRING, enum=["linear", "tracing"]),
                description="Optional classical views beside exact Shapley shares: 'linear', 'tracing'."),
            "reference_mode": genai.types.Schema(
                type=genai.types.Type.STRING, enum=["within_limits", "comfortable", "previous_day"],
                description="Auto-reference strategy (default 'within_limits')."),
            "outage": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Line/trafo out in both states (N-1)."),
            "reference_outage": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Different reference outage, or 'none' for intact network."),
            "start_timestamp": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Multi-moment window start prefix."),
            "end_timestamp": genai.types.Schema(
                type=genai.types.Type.STRING, description="Multi-moment window end prefix (inclusive)."),
            "reference_start_timestamp": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Compared window start (default: preceding equal-length window)."),
            "reference_end_timestamp": genai.types.Schema(
                type=genai.types.Type.STRING, description="Compared window end."),
            "hypotheses": genai.types.Schema(
                type=genai.types.Type.ARRAY,
                description="Up to 5 custom hypotheses [{name, elements}] (bus/unit/branch/tag/'external grid'/'demand'/'units').",
                items=genai.types.Schema(
                    type=genai.types.Type.OBJECT,
                    properties={
                        "name": genai.types.Schema(type=genai.types.Type.STRING,
                                                   description="Short hypothesis label."),
                        "elements": genai.types.Schema(type=genai.types.Type.ARRAY,
                                                       items=genai.types.Schema(type=genai.types.Type.STRING)),
                    },
                    required=["name", "elements"],
                )),
            "vm_lower_pu": genai.types.Schema(type=genai.types.Type.NUMBER, description=_VM_LOWER_DESC),
            "vm_upper_pu": genai.types.Schema(type=genai.types.Type.NUMBER, description=_VM_UPPER_DESC),
            "max_line_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER, description=_MAX_LINE_LOADING_DESC),
            "max_trafo_loading_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER, description=_MAX_TRAFO_LOADING_DESC),
            "load_scaling_factor": genai.types.Schema(
                type=genai.types.Type.NUMBER, description=_LOAD_SCALING_DESC),
        },
    ),
)



_test_prevention = genai.types.FunctionDeclaration(
    name="test_prevention",
    description=(
        "Test whether a violation episode could have been avoided from its warning margin using candidate "
        "unit actions (or attribution levers if omitted) via AC power flows across the episode."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "element": genai.types.Schema(type=genai.types.Type.STRING,
                                          description="Target bus/line/trafo (omit if only one violates)."),
            "element_type": genai.types.Schema(type=genai.types.Type.STRING, description="'bus', 'line', or 'trafo'."),
            "actions": genai.types.Schema(
                type=genai.types.Type.ARRAY,
                description="Up to 4 actions, each with unit and one change.",
                items=genai.types.Schema(
                    type=genai.types.Type.OBJECT,
                    properties={
                        "unit": genai.types.Schema(type=genai.types.Type.STRING),
                        "setpoint_pu": genai.types.Schema(type=genai.types.Type.NUMBER,
                                                          description="New V setpoint (p.u.)."),
                        "setpoint_change": genai.types.Schema(type=genai.types.Type.NUMBER,
                                                              description="Delta V setpoint (p.u.)."),
                        "p_change_mw": genai.types.Schema(type=genai.types.Type.NUMBER,
                                                          description="Delta active output (MW)."),
                    },
                    required=["unit"],
                )),
            "combine": genai.types.Schema(type=genai.types.Type.BOOLEAN,
                                          description="Also test all actions combined."),
            "warning_margin": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Warning margin (default 0.01 p.u. or 10 pp)."),
            "outage": genai.types.Schema(type=genai.types.Type.STRING,
                                         description="Line/trafo out throughout."),
        },
    ),
)

_look_ahead = genai.types.FunctionDeclaration(
    name="look_ahead",
    description=(
        "Forecast horizon scan (default 24h): upcoming violation episodes, decision lead times, main causes, "
        "smallest sufficient preventive actions, and forecast-error robustness."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "start_timestamp": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Horizon start prefix (default: clock or forecast start)."),
            "hours": genai.types.Schema(type=genai.types.Type.NUMBER,
                                        description="Horizon hours (default 24, max 72)."),
            "elements": genai.types.Schema(
                type=genai.types.Type.ARRAY, items=genai.types.Schema(type=genai.types.Type.STRING),
                description="Subset of buses/lines/trafos (default: all)."),
            "uncertainty_pct": genai.types.Schema(
                type=genai.types.Type.NUMBER,
                description="Forecast error stress % (+demand, -renewables; default 5)."),
            "max_episodes": genai.types.Schema(
                type=genai.types.Type.INTEGER,
                description="Severe episodes analyzed in full (default 5)."),
            "data_source": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="'forecasts' (default) or 'measurements'."),
        },
    ),
)

_record_investigation = genai.types.FunctionDeclaration(
    name="record_investigation",
    description=(
        "Record all investigation hypotheses (supported/refuted/untested) once done, before answering. "
        "Supported/refuted require evidence tool names (and matching investigate `factor`). "
        "Untested requires missing_tool and missing_kind ('analysis'|'data')."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "symptom": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Investigated symptom."),
            "hypotheses": genai.types.Schema(
                type=genai.types.Type.ARRAY,
                items=genai.types.Schema(
                    type=genai.types.Type.OBJECT,
                    properties={
                        "hypothesis": genai.types.Schema(type=genai.types.Type.STRING,
                                                         description="One-line cause hypothesis."),
                        "verdict": genai.types.Schema(type=genai.types.Type.STRING,
                                                      enum=["supported", "refuted", "untested"]),
                        "evidence": genai.types.Schema(
                            type=genai.types.Type.ARRAY, items=genai.types.Schema(type=genai.types.Type.STRING),
                            description="Deciding tool names (supported/refuted)."),
                        "finding": genai.types.Schema(
                            type=genai.types.Type.STRING,
                            description="One-sentence finding with figures."),
                        "missing_tool": genai.types.Schema(
                            type=genai.types.Type.STRING,
                            description="Untested: tool needed (inputs/outputs)."),
                        "missing_kind": genai.types.Schema(
                            type=genai.types.Type.STRING, enum=["analysis", "data"],
                            description="Untested: 'analysis' (missing computation) or 'data' (missing external input)."),
                        "factor": genai.types.Schema(
                            type=genai.types.Type.STRING,
                            description="Matching investigate factor name, if any."),
                    },
                    required=["hypothesis", "verdict"],
                )),
        },
        required=["symptom", "hypotheses"],
    ),
)


_S = genai.types.Schema
_T = genai.types.Type

_get_data_quality = genai.types.FunctionDeclaration(
    name="get_data_quality",
    description=(
        "Quality report of loaded measurements/forecasts: coverage, gaps, measured reactive columns, "
        "implausible values, and voltage-controlled units not following measured Q. Runs no study."
    ),
    parameters=_S(type=_T.OBJECT, properties={}),
)

_set_load_power_factor = genai.types.FunctionDeclaration(
    name="set_load_power_factor",
    description=(
        "Change or reset the session's default load power factor (for later studies). "
        "For one-off studies pass `load_power_factor` on that tool instead."
    ),
    parameters=_S(
        type=_T.OBJECT,
        properties={
            "value": _S(type=_T.NUMBER, description="Lagging pf, 0.5–1.0."),
            "reset": _S(type=_T.BOOLEAN, description="Reset to default."),
        },
    ),
)

_describe_network = genai.types.FunctionDeclaration(
    name="describe_network",
    description=(
        "Query the CIM/semantic layer for element identity and topology (each fact carries its basis: "
        "stated/named/inferred/unknown). Supports units, loads, switches, feeders, data provenance, "
        "voltage_levels, substations, external_grid, summary, around (with PF-checked tie restoration), "
        "select (semantic query), issues, changes (proposal CIM diff), and model (CIM coverage)."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "about": genai.types.Schema(
                type=genai.types.Type.STRING,
                enum=["summary", "units", "loads", "voltage_levels", "substations", "external_grid", "switches",
                      "feeders", "data", "around", "select", "issues", "changes", "model"],
                description="Aspect to describe (default 'summary')."),
            "element": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="For 'around': element/substation/mRID. For 'select': phrase (e.g. 'solar units on feeder X')."),
        },
    ),
)

_read_network_tables = genai.types.FunctionDeclaration(
    name="read_network_tables",
    description="Read raw pandapower element tables (bus, line, trafo, switch, load, sgen, gen, storage, ext_grid).",
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "tables": genai.types.Schema(
                type=genai.types.Type.ARRAY,
                items=genai.types.Schema(
                    type=genai.types.Type.STRING,
                    enum=["bus", "line", "trafo", "switch", "load", "sgen", "gen", "storage", "ext_grid"]),
                description="Tables to read (default all)."),
        },
    ),
)

_declare_network_facts = genai.types.FunctionDeclaration(
    name="declare_network_facts",
    description=(
        "Record operator-stated unit energy sources or load categories (never guess; 'unknown' withdraws). "
        "Wind/solar declarations are used by renewable scaling."
    ),
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "units": genai.types.Schema(
                type=genai.types.Type.ARRAY,
                items=genai.types.Schema(
                    type=genai.types.Type.OBJECT,
                    properties={
                        "unit": genai.types.Schema(type=genai.types.Type.STRING,
                                                   description="Unit name or bus."),
                        "source": genai.types.Schema(
                            type=genai.types.Type.STRING,
                            enum=["wind", "solar", "hydro", "bioenergy", "thermal", "nuclear", "storage",
                                  "conventional", "other", "unknown"]),
                    },
                    required=["unit", "source"],
                )),
            "loads": genai.types.Schema(
                type=genai.types.Type.ARRAY,
                items=genai.types.Schema(
                    type=genai.types.Type.OBJECT,
                    properties={
                        "load": genai.types.Schema(type=genai.types.Type.STRING, description="Load name."),
                        "category": genai.types.Schema(
                            type=genai.types.Type.STRING,
                            enum=["residential", "commercial", "industrial", "commercial_industrial", "rural",
                                  "agricultural", "ev_charging", "data_centre", "heat_pump", "network", "other",
                                  "unknown"]),
                    },
                    required=["load", "category"],
                )),
            "reset": genai.types.Schema(type=genai.types.Type.BOOLEAN,
                                        description="Withdraw all declarations."),
        },
    ),
)

_set_generator_model = genai.types.FunctionDeclaration(
    name="set_generator_model",
    description=(
        "List (no args) or update per-unit reactive control ('voltage'|'power_factor'|'fixed_q'), limits, "
        "or dispatchability on the base network (only when operator asks)."
    ),
    parameters=_S(
        type=_T.OBJECT,
        properties={
            "changes": _S(
                type=_T.ARRAY,
                description="Items of {unit, setting, control|value|on}.",
                items=_S(
                    type=_T.OBJECT,
                    properties={
                        "unit": _S(type=_T.STRING, description="Unit name."),
                        "setting": _S(type=_T.STRING, enum=list(tools.GENERATOR_SETTINGS),
                                      description="control→`control`; vm_pu/pf/q_mvar/q_min_mvar/q_max_mvar→`value`; absorbing/dispatchable→`on`."),
                        "control": _S(type=_T.STRING, enum=list(tools.GENERATOR_CONTROLS),
                                      description="For setting='control'."),
                        "value": _S(type=_T.NUMBER, description="For numeric settings."),
                        "on": _S(type=_T.BOOLEAN, description="For absorbing/dispatchable."),
                    },
                    required=["unit", "setting"],
                ),
            ),
            "reset": _S(type=_T.BOOLEAN, description="Reset all units as loaded."),
        },
    ),
)

_set_unit_costs = genai.types.FunctionDeclaration(
    name="set_unit_costs",
    description=(
        "List (no args) or update unit/external-grid/load costs (c0/c1/c2, up/down redispatch, Q price/band, "
        "DR/relief) used to price flexibility options."
    ),
    parameters=_S(
        type=_T.OBJECT,
        properties={
            "changes": _S(
                type=_T.ARRAY,
                description="Items of {unit, field, value|to_default}.",
                items=_S(
                    type=_T.OBJECT,
                    properties={
                        "unit": _S(type=_T.STRING, description="Unit/load name or 'External grid'."),
                        "field": _S(type=_T.STRING, enum=list(tools.COST_FIELDS),
                                    description="Cost field to set."),
                        "value": _S(type=_T.NUMBER, description="New value."),
                        "to_default": _S(type=_T.BOOLEAN, description="Reset field to default."),
                    },
                    required=["unit", "field"],
                ),
            ),
            "reset": _S(type=_T.BOOLEAN, description="Reset all costs to defaults."),
        },
    ),
)

_rename_elements = genai.types.FunctionDeclaration(
    name="rename_elements",
    description="List (no args) or rename buses, lines, trafos, loads, or units when the operator asks.",
    parameters=_S(
        type=_T.OBJECT,
        properties={
            "changes": _S(
                type=_T.ARRAY,
                items=_S(
                    type=_T.OBJECT,
                    properties={
                        "element_type": _S(type=_T.STRING, enum=["bus", "line", "trafo", "load", "gen", "sgen"]),
                        "element": _S(type=_T.STRING, description="Current name, label, or index."),
                        "name": _S(type=_T.STRING, description="New unique name (empty restores original)."),
                    },
                    required=["element_type", "element", "name"],
                ),
            ),
            "reset": _S(type=_T.BOOLEAN, description="Restore all original names."),
        },
    ),
)

_edit_proposal = genai.types.FunctionDeclaration(
    name="edit_proposal",
    description=(
        "Create or append edits to a what-if network proposal (base is never modified). "
        "Study via `network='<id>'` or `compare_networks`. Pass only fields needed by each `op`. "
        "If `needs_operator` is returned, ask the operator verbatim; report any `assumed` defaults."
    ),
    parameters=_S(
        type=_T.OBJECT,
        properties={
            "proposal": _S(type=_T.STRING, description="Proposal id (letters/digits/'_'/'-'), e.g. 'dc_bus9'."),
            "edits": _S(
                type=_T.ARRAY,
                description="Ordered edits to apply.",
                items=_S(
                    type=_T.OBJECT,
                    properties={
                        "op": _S(type=_T.STRING, enum=[
                            "add_load", "add_generator", "add_shunt", "reinforce_line", "upgrade_trafo",
                            "add_bus_with_connection", "add_bus_with_transformer", "set_in_service",
                            "set_parameter", "add_line", "add_trafo", "move_element", "scale",
                            "set_switch", "include_proposal"]),
                        "name": _S(type=_T.STRING, description="Unique element/bus name (optional on add_line/add_trafo)."),
                        "bus": _S(type=_T.STRING, description="add_load/generator/shunt: bus name or index."),
                        "p_mw": _S(type=_T.NUMBER, description="add_load peak MW; add_generator (dispatchable) output MW."),
                        "pf": _S(type=_T.NUMBER, description="Power factor (add_load default 0.95; add_generator default 1.0)."),
                        "leading": _S(type=_T.BOOLEAN, description="add_load: true = leading pf."),
                        "profile": _S(type=_T.STRING, enum=["flat", "follow_bus", "shift"], description="add_load profile."),
                        "follow": _S(type=_T.STRING, description="follow_bus: reference bus."),
                        "start_hour": _S(type=_T.INTEGER, description="shift: start hour (0–23)."),
                        "end_hour": _S(type=_T.INTEGER, description="shift: end hour (1–24)."),
                        "p_max_mw": _S(type=_T.NUMBER, description="add_generator: capacity MW."),
                        "p_min_mw": _S(type=_T.NUMBER, description="add_generator: min MW (default 0)."),
                        "kind": _S(type=_T.STRING, enum=["dispatchable", "pv", "wind", "capacitor", "reactor"],
                                   description="add_generator or add_shunt kind."),
                        "control": _S(type=_T.STRING, enum=["voltage", "power_factor", "fixed_q"],
                                      description="add_generator reactive control."),
                        "vm_pu": _S(type=_T.NUMBER, description="add_generator (voltage): setpoint p.u."),
                        "q_min_mvar": _S(type=_T.NUMBER, description="add_generator (voltage): min Q Mvar."),
                        "q_max_mvar": _S(type=_T.NUMBER, description="add_generator (voltage): max Q Mvar."),
                        "absorbing": _S(type=_T.BOOLEAN, description="add_generator (power_factor): absorbs Q."),
                        "dispatchable": _S(type=_T.BOOLEAN, description="add_generator: OPF may move P (default true)."),
                        "q_mvar": _S(type=_T.NUMBER, description="add_shunt / add_generator (fixed_q): Mvar."),
                        "line": _S(type=_T.STRING, description="reinforce_line: line name/index."),
                        "factor": _S(type=_T.NUMBER, description="reinforce_line or scale multiplier (0–10)."),
                        "trafo": _S(type=_T.STRING, description="upgrade_trafo: trafo name/index."),
                        "new_sn_mva": _S(type=_T.NUMBER, description="upgrade_trafo: new MVA rating."),
                        "connect_to": _S(type=_T.STRING, description="add_bus_with_connection/transformer: existing bus."),
                        "vn_kv": _S(type=_T.NUMBER, description="add_bus_with_transformer: new bus kV."),
                        "length_km": _S(type=_T.NUMBER, description="Line length km (optional on add_bus_with_transformer)."),
                        "line_like": _S(type=_T.STRING, description="Existing line to copy conductor from."),
                        "std_type": _S(type=_T.STRING, description="add_line/bus_with_connection: pandapower line std_type."),
                        "line_std_type": _S(type=_T.STRING, description="add_bus_with_transformer: line std_type."),
                        "trafo_like": _S(type=_T.STRING, description="New trafo: existing trafo to copy."),
                        "trafo_std_type": _S(type=_T.STRING, description="New trafo: pandapower std_type."),
                        "sn_mva": _S(type=_T.NUMBER, description="New trafo: MVA/unit."),
                        "vk_percent": _S(type=_T.NUMBER, description="New trafo: vk %."),
                        "vkr_percent": _S(type=_T.NUMBER, description="New trafo: vkr %."),
                        "pfe_kw": _S(type=_T.NUMBER, description="New trafo: iron loss kW."),
                        "i0_percent": _S(type=_T.NUMBER, description="New trafo: i0 %."),
                        "shift_degree": _S(type=_T.NUMBER, description="New trafo: phase shift °."),
                        "vn_hv_kv": _S(type=_T.NUMBER, description="New trafo: rated HV kV."),
                        "vn_lv_kv": _S(type=_T.NUMBER, description="New trafo: rated LV kV."),
                        "tap_side": _S(type=_T.STRING, enum=["hv", "lv"], description="New trafo: tap side."),
                        "tap_step_percent": _S(type=_T.NUMBER, description="New trafo: %/tap."),
                        "tap_min": _S(type=_T.INTEGER, description="New trafo: min tap."),
                        "tap_max": _S(type=_T.INTEGER, description="New trafo: max tap."),
                        "tap_pos": _S(type=_T.INTEGER, description="New trafo: tap pos."),
                        "parallel": _S(type=_T.INTEGER, description="New trafo/add_line: parallel units (1–4)."),
                        "max_loading_percent": _S(type=_T.NUMBER, description="New trafo: loading limit %."),
                        "min_vm_pu": _S(type=_T.NUMBER, description="New bus: min V p.u."),
                        "max_vm_pu": _S(type=_T.NUMBER, description="New bus: max V p.u."),
                        "element_type": _S(type=_T.STRING, enum=[
                            "ext_grid", "bus", "line", "trafo", "trafo3w", "load", "sgen", "gen", "shunt",
                            "storage", "impedance"],
                            description="set_in_service/set_parameter/move_element/scale: element type."),
                        "element": _S(type=_T.STRING, description="Target element name/label/index."),
                        "elements": _S(type=_T.ARRAY, items=_S(type=_T.STRING), description="scale: multiple elements."),
                        "all": _S(type=_T.BOOLEAN, description="scale: true = all of element_type."),
                        "from_bus": _S(type=_T.STRING, description="add_line: start bus."),
                        "to_bus": _S(type=_T.STRING, description="add_line/move_element: destination bus."),
                        "hv_bus": _S(type=_T.STRING, description="add_trafo: one existing bus."),
                        "lv_bus": _S(type=_T.STRING, description="add_trafo: other existing bus."),
                        "end": _S(type=_T.STRING, enum=["from", "to"], description="move_element (line): end to move."),
                        "proposal": _S(type=_T.STRING, description="include_proposal: source proposal id."),
                        "in_service": _S(type=_T.BOOLEAN, description="set_in_service: true/false."),
                        "switch": _S(type=_T.STRING, description="set_switch: switch name/index/mRID."),
                        "closed": _S(type=_T.BOOLEAN, description="set_switch: true=close, false=open."),
                        "field": _S(type=_T.STRING, description="set_parameter: column (e.g. vm_pu, tap_pos, max_i_ka)."),
                        "value": _S(type=_T.NUMBER, description="set_parameter: numeric value."),
                        "enabled": _S(type=_T.BOOLEAN, description="set_parameter: boolean value."),
                    },
                    required=["op"],
                ),
            ),
            "replace": _S(type=_T.BOOLEAN, description="Replace edits instead of appending (default false)."),
        },
        required=["proposal", "edits"],
    ),
)

_compare_networks = genai.types.FunctionDeclaration(
    name="compare_networks",
    description=(
        "Compare base (or `against`) vs proposal (or up to 6 `proposals`) at the same operating point "
        "(study='rsa'|'n1'|'opf') or over a window (study='scan'). Returns diffs and ranking table."
    ),
    parameters=_S(
        type=_T.OBJECT,
        properties={
            "proposal": _S(type=_T.STRING, description="Proposal id to compare."),
            "proposals": _S(type=_T.ARRAY, items=_S(type=_T.STRING), description="Up to 6 proposal ids to rank."),
            "against": _S(type=_T.STRING, description="Reference proposal id instead of base."),
            "study": _S(type=_T.STRING, enum=["rsa", "n1", "opf", "scan"],
                        description="'rsa' (default), 'n1', 'opf', or 'scan' (window)."),
            "start_timestamp": _S(type=_T.STRING, description="scan: start prefix."),
            "end_timestamp": _S(type=_T.STRING, description="scan: end prefix."),
            "step_size": _S(type=_T.INTEGER, description="scan: every Nth tick."),
            "load_scaling_factor": _S(type=_T.NUMBER, description=_LOAD_SCALING_DESC),
            "vm_lower_pu": _S(type=_T.NUMBER, description=_VM_LOWER_DESC),
            "vm_upper_pu": _S(type=_T.NUMBER, description=_VM_UPPER_DESC),
            "max_line_loading_pct": _S(type=_T.NUMBER, description=_MAX_LINE_LOADING_DESC),
            "max_trafo_loading_pct": _S(type=_T.NUMBER, description=_MAX_TRAFO_LOADING_DESC),
        },
    ),
)


_flexibility_over_time = genai.types.FunctionDeclaration(
    name="flexibility_over_time",
    description=(
        "Multi-moment flexibility: study='hold' (how long an option holds), 'plan' (steady multi-period "
        "dispatch plan), or 'security' (hour-by-hour N-1 security cost above cheapest)."
    ),
    parameters=_S(
        type=_T.OBJECT,
        properties={
            "study": _S(type=_T.STRING, enum=["hold", "plan", "security"]),
            "option": _S(type=_T.STRING, description="hold: option ref (e.g. 'S3:cheapest')."),
            "start": _S(type=_T.STRING, description="plan/security: start moment (default: clock)."),
            "end": _S(type=_T.STRING, description="plan/security: end moment."),
            "hours": _S(type=_T.NUMBER, description="Window hours without end (default 6)."),
            "moments": _S(type=_T.INTEGER, description="plan/security: evenly spaced moments, 2–12 (default 6)."),
            "n1": _S(type=_T.STRING, enum=["preventive", "corrective", "both"],
                     description="security: N-1 mode (default preventive)."),
            "screen_n1": _S(type=_T.BOOLEAN, description="hold: run N-1 screen at each moment."),
            "objective": _S(type=_T.STRING, enum=["least_disturbance", "cheapest"], description="plan objective."),
            "steadiness": _S(type=_T.NUMBER, description="plan: steadiness weight 0–10 (default 1)."),
            "ramp_pct_per_h": _S(type=_T.NUMBER, description="plan: ramp limit, % capacity/h."),
            "load_scaling_factor": _S(type=_T.NUMBER, description=_LOAD_SCALING_DESC),
            "hold_units": _S(type=_T.ARRAY, items=_S(type=_T.STRING),
                             description="plan/security: units held at schedule."),
            "branch_limits": _S(type=_T.OBJECT, description=_BRANCH_LIMITS_DESC),
        },
        required=["study"],
    ),
)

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


def tools_for_model() -> list:
    """The declarations the model is given: all of TOOLS, less the hidden ones."""
    hidden = hidden_tool_names()
    if not hidden:
        return TOOLS
    return [genai.types.Tool(function_declarations=[fd for t in TOOLS for fd in t.function_declarations
                                                    if fd.name not in hidden])]


TOOLS: list = [
    genai.types.Tool(
        function_declarations=[
            _locate_network_element,
            _get_current_timestamp,
            _advance_timestamp,
            _get_current_conditions,
            _get_element_timeseries,
            _run_rsa,
            _simulate_contingency,
            _simulate_all_contingencies,
            _optimize_contingency,
            _optimize_flexibility,
            _evaluate_kpis,
            _kpis_over_time,
            _scan_rsa_over_time,
            _find_worst_case_timestamp,
            _scan_scenarios,
            _compare_results,
            _run_probabilistic_rsa,
            _optimize_robust_flexibility,
            _compute_flexibility_envelope,
            _compute_hosting_capacity,
            _compute_historical_risk,
            _compute_violation_attribution,
            _investigate,
            _test_prevention,
            _look_ahead,
            _record_investigation,
            _edit_proposal,
            _get_data_quality,
            _set_load_power_factor,
            _set_generator_model,
            _describe_network,
            _read_network_tables,
            _declare_network_facts,
            _set_unit_costs,
            _rename_elements,
            _compare_networks,
            _flexibility_over_time,
        ]
    )
]

# ---------------------------------------------------------------------------
# Uniformly expose data_source / timestamp on every timeseries-reading tool.
# The LLM decides which dataset a query needs; tools default to measurements.
# Injected programmatically so the set stays consistent as tools are added.
#
# An omitted argument is not always the default: within one question the loop
# carries the value an earlier call used (validators.TurnOperatingPoint),
# except for the field a question compares (a proposal with the base, the
# forecast with the measurements, two power factors). The descriptions say so.
# ---------------------------------------------------------------------------
_DATA_SOURCE_SCHEMA_DESC = "'measurements'|'forecasts'. Omitted: kept from earlier in this question."
_LOAD_PF_SCHEMA_DESC = "Load pf (0.5–1). Omitted: kept from earlier in this question."
# Point-in-time tools also study the network's own operating point as loaded.
_POINT_DATA_SOURCE_SCHEMA_DESC = "'measurements'|'forecasts'|'nominal'. Omitted: kept from earlier in this question."
_TIMESTAMP_SCHEMA_DESC = "ISO prefix. Omitted: kept from earlier in this question."
_NETWORK_SCHEMA_DESC = "'base' or proposal id. Omitted: kept from earlier in this question."

# Which shared arguments each tool takes is part of its row in `tool_registry`.
for _tool in TOOLS:
    for _fd in _tool.function_declarations or []:
        _row = REGISTRY[_fd.name]
        if not (_row.network or _row.load_pf or _row.data_source or _row.timestamp):
            continue
        if _fd.parameters is None:
            _fd.parameters = genai.types.Schema(type=genai.types.Type.OBJECT, properties={})
        if _fd.parameters.properties is None:
            _fd.parameters.properties = {}
        props = _fd.parameters.properties
        if _row.network and "network" not in props:
            props["network"] = genai.types.Schema(
                type=genai.types.Type.STRING, description=_NETWORK_SCHEMA_DESC
            )
        if _row.load_pf:
            # Every study that assigns a tick: its load power factor.
            props.setdefault("load_power_factor", genai.types.Schema(
                type=genai.types.Type.NUMBER, description=_LOAD_PF_SCHEMA_DESC))
        if _row.data_source and "data_source" not in props:
            props["data_source"] = genai.types.Schema(
                type=genai.types.Type.STRING,
                description=(_POINT_DATA_SOURCE_SCHEMA_DESC if _row.data_source == POINT
                             else _DATA_SOURCE_SCHEMA_DESC),
            )
        if _row.timestamp and "timestamp" not in props:
            props["timestamp"] = genai.types.Schema(
                type=genai.types.Type.STRING, description=_TIMESTAMP_SCHEMA_DESC
            )


TOOL_DISPATCH: dict[str, Callable] = {
    "locate_network_element": tools.locate_network_element,
    "get_current_timestamp": tools.get_current_timestamp,
    "advance_timestamp": tools.advance_timestamp,
    "get_current_conditions": tools.get_current_conditions,
    "get_element_timeseries": tools.get_element_timeseries,
    "run_rsa": tools.run_rsa,
    "simulate_contingency": tools.simulate_contingency,
    "simulate_all_contingencies": tools.simulate_all_contingencies,
    "optimize_contingency": tools.optimize_contingency,
    "optimize_flexibility": tools.optimize_flexibility,
    "evaluate_kpis": tools.evaluate_kpis,
    "kpis_over_time": tools.kpis_over_time,
    "scan_rsa_over_time": tools.scan_rsa_over_time,
    "find_worst_case_timestamp": tools.find_worst_case_timestamp,
    "scan_scenarios": tools.scan_scenarios,
    "compare_results": tools.compare_results,
    "run_probabilistic_rsa": tools.run_probabilistic_rsa,
    "optimize_robust_flexibility": tools.optimize_robust_flexibility,
    "compute_flexibility_envelope": tools.compute_flexibility_envelope,
    "compute_hosting_capacity": tools.compute_hosting_capacity,
    "compute_historical_risk": tools.compute_historical_risk,
    "compute_violation_attribution": tools.compute_violation_attribution,
    "investigate": tools.investigate,
    "test_prevention": tools.test_prevention,
    "look_ahead": tools.look_ahead,
    "record_investigation": tools.record_investigation,
    "edit_proposal": tools.edit_proposal,
    "get_data_quality": tools.get_data_quality,
    "set_load_power_factor": tools.set_load_power_factor,
    "set_generator_model": tools.set_generator_model,
    "describe_network": tools.describe_network,
    "read_network_tables": tools.read_network_tables,
    "declare_network_facts": tools.declare_network_facts,
    "set_unit_costs": tools.set_unit_costs,
    "rename_elements": tools.rename_elements,
    "compare_networks": tools.compare_networks,
    "flexibility_over_time": tools.flexibility_over_time,
}
