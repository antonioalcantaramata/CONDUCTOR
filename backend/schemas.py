"""schemas.py — All Pydantic request models for the CONDUCTOR FastAPI backend.

Extracted from `main_backend.py` so routers, tests, and future JSON Schema tool
generators share a single typed schema layer without importing the full backend.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

try:
    from backend import investigation as inv
    from backend.state import state as _state
except ImportError:
    import investigation as inv
    from state import state as _state


DEFAULT_GRID_PROFILE = "pglib_case30"

# Generic limits, used only when no network is loaded to supply its own.
_STATIC_VM_LOWER = 0.95
_STATIC_VM_UPPER = 1.05
LOAD_PF_MIN = 0.5

_REFERENCE_MODES = ("within_limits", "comfortable", "previous_day")
_LOOK_AHEAD_MAX_HOURS = 72
_LOOK_AHEAD_EPISODES = 5


def _network_limits() -> dict[str, float]:
    """The loaded network's own security limits (also the OPF's default voltage band)."""
    data = _state.data
    gp = data.get("grid_profile") or {}
    loading = float(gp.get("max_loading_pct", 100.0) or 100.0)
    vlo = float(data.get("default_vm_lower", _STATIC_VM_LOWER))
    vhi = float(data.get("default_vm_upper", _STATIC_VM_UPPER))
    return {
        "vm_lower_pu": vlo,
        "vm_upper_pu": vhi,
        "max_line_loading_pct": loading,
        "max_trafo_loading_pct": loading,
        "opf_vm_lower": vlo,
        "opf_vm_upper": vhi,
    }


def _fill_network_limits(request) -> None:
    """Give every limit field the caller did not send the network's own value."""
    sent = request.model_fields_set
    for field, limit in _network_limits().items():
        if field in type(request).model_fields and field not in sent:
            setattr(request, field, limit)


def _non_negative_capacities(value: dict | None) -> dict | None:
    """A unit's output range is in [0, capacity]: refuse negative minima/maxima."""
    bad = {k: v for k, v in (value or {}).items() if v is not None and float(v) < 0}
    if bad:
        raise ValueError(
            f"unit output limits cannot be negative: {bad}. Use 0 to let a unit be turned down fully."
        )
    return value


# ---------------------------------------------------------------------------
# Base mixins
# ---------------------------------------------------------------------------

class _NetworkLimitsMixin(BaseModel):
    """Fills every security limit the caller did not send with the network's own."""

    load_power_factor: float | None = None

    @field_validator("load_power_factor")
    @classmethod
    def _valid_power_factor(cls, value):
        if value is not None and not (LOAD_PF_MIN <= value <= 1.0):
            raise ValueError(f"load_power_factor must be between {LOAD_PF_MIN} and 1.0 (lagging).")
        return value

    @model_validator(mode="after")
    def _fill_unset_limits(self):
        _fill_network_limits(self)
        return self

    @field_validator("pg_max_overrides", "pg_min_overrides", check_fields=False)
    @classmethod
    def _capacities_not_negative(cls, value):
        return _non_negative_capacities(value)


class _TimeseriesRequest(_NetworkLimitsMixin):
    """Mixin for every tool that reads the timeseries."""

    data_source: str = "measurements"
    timestamp: str | None = None
    network: str | None = None
    assume_unit_sources: dict[str, str] | None = None


class _KPIStudy(BaseModel):
    """What a KPI study takes at one moment and over a window (`kpis.py`)."""

    slack_max_mw: float | None = None
    slack_q_max_mvar: float | None = None
    opf_lambda_p: float = 0.01
    opf_lambda_q: float = 0.001
    pg_max_overrides: dict[str, float] = {}
    pg_min_overrides: dict[str, float] = {}
    fixed_setpoints: dict[str, float] = {}
    opf_min_power_factor: float = 0.95
    opf_current_safety_margin: float = 0.9
    hold_units: list[str] = []
    branch_limits: dict[str, float] = {}
    option: str | None = None
    n1: Literal["preventive", "corrective", "both"] | None = None

    @field_validator("pg_max_overrides", "pg_min_overrides")
    @classmethod
    def _capacities_not_negative(cls, value):
        return _non_negative_capacities(value)


class _WindowRequest(_TimeseriesRequest):
    """A window of moments: from `start` to `end` (or `hours` after), at most `moments` ticks."""

    start: str | None = None
    end: str | None = None
    hours: float = Field(default=6, gt=0, le=48)
    moments: int = Field(default=6, ge=2, le=12)
    load_scaling_factor: float = 1.0
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0
    opf_vm_lower: float | None = None
    opf_vm_upper: float | None = None
    hold_units: list[str] = []
    branch_limits: dict[str, float] = {}
    progress_id: str | None = Field(default=None, max_length=64)


class _NoOption(BaseModel):
    """For a study that does not apply a corrective option: refused, not ignored."""

    @field_validator("option", check_fields=False)
    @classmethod
    def _no_option(cls, value):
        if value:
            raise ValueError(
                "option is not applied by this study; run it on the schedule, or use the N-1 "
                "screen, the assessment or a single outage with the option."
            )
        return value


# ---------------------------------------------------------------------------
# Time, Settings, Data, Network & CIM requests
# ---------------------------------------------------------------------------

class AdvanceTimeRequest(BaseModel):
    target_timestamp: str | None = None


class FetchDataRequest(BaseModel):
    start_date: str = "2022-08-01"
    end_date: str = "2022-08-02"


class PushDataRequest(BaseModel):
    pass


class ResetActiveNetworkRequest(BaseModel):
    profile_name: str | None = DEFAULT_GRID_PROFILE


class CimLinksRequest(BaseModel):
    names: list[list] = []
    network: str | None = None
    moment: dict | None = None
    studied: list[list] = []
    refs: list[dict] = []


class DeclarationRequest(BaseModel):
    units: list[dict] = []
    loads: list[dict] = []
    reset: bool = False


class FollowMeasuredRequest(BaseModel):
    substations: list[str] = []


class ScenarioRequest(BaseModel):
    name: str


class ForgetRequest(BaseModel):
    name: str


class AssumptionsRequest(BaseModel):
    load_power_factor: float | None = None

    @field_validator("load_power_factor")
    @classmethod
    def _valid(cls, value):
        if value is not None and not (LOAD_PF_MIN <= value <= 1.0):
            raise ValueError(f"load_power_factor must be between {LOAD_PF_MIN} and 1.0 (lagging).")
        return value


class GeneratorModelRequest(BaseModel):
    changes: list[dict] = []
    reset: bool = False


class CostsRequest(BaseModel):
    changes: list[dict] = []
    reset: bool = False


class NamesRequest(BaseModel):
    changes: list[dict] = []
    reset: bool = False


class SettingsRevertRequest(BaseModel):
    before: dict
    after: dict


class DataSeriesRequest(BaseModel):
    data_source: str = "measurements"
    substations: list[str] = []
    max_points: int = 2000


class SyntheticPreviewRequest(BaseModel):
    settings: dict = {}
    max_points: int = 700


class SyntheticRequest(SyntheticPreviewRequest):
    reset: bool = False
    replace: bool = False


# ---------------------------------------------------------------------------
# RSA, Contingency, Flexibility, Robust, KPI, Investigation, Proposals
# ---------------------------------------------------------------------------

class GridRequest(_TimeseriesRequest):
    load_scaling_factor: float = 1.0
    sgen_scaling_factor: float = 1.0
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0
    option: str | None = None


class WorstCaseRequest(_NetworkLimitsMixin):
    metric: str = "violations"
    n_steps: int | None = None
    step_size: int = 1
    data_source: str = "measurements"
    network: str | None = None
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0


class ContingencyRequest(_TimeseriesRequest):
    element_type: str
    element_index: int
    load_scaling_factor: float = 1.0
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0
    option: str | None = None


class ContingencySweepRequest(GridRequest):
    scope: str | None = None


class ContingencyOptimizeRequest(_TimeseriesRequest):
    remember: bool = True
    element_type: str
    element_index: int
    load_scaling_factor: float = 1.0
    opf_vm_upper: float = 1.05
    opf_vm_lower: float = 0.95
    opf_lambda_p: float = 0.01
    opf_lambda_q: float = 0.001
    pg_max_overrides: dict[str, float] = {}
    pg_min_overrides: dict[str, float] = {}
    fixed_setpoints: dict[str, float] = {}
    opf_min_power_factor: float = 0.95
    opf_current_safety_margin: float = 0.9
    hold_units: list[str] = []
    options: bool = False
    near_optimal: bool = False
    near_optimal_pct: float = Field(default=10.0, gt=0, le=100)
    near_optimal_methods: list[Literal["hsj", "unit_ranges", "objectives", "random"]] = []
    near_optimal_count: int = Field(default=5, ge=1, le=5)
    branch_limits: dict[str, float] = {}


class FlexibilityRequest(_TimeseriesRequest):
    remember: bool = True
    load_scaling_factor: float = 1.0
    disabled_generators: list[str] = []
    slack_max_mw: float | None = None
    opf_vm_upper: float = 1.05
    opf_vm_lower: float = 0.95
    opf_lambda_p: float = 0.01
    opf_lambda_q: float = 0.001
    pg_max_overrides: dict[str, float] = {}
    pg_min_overrides: dict[str, float] = {}
    fixed_setpoints: dict[str, float] = {}
    opf_min_power_factor: float = 0.95
    slack_q_max_mvar: float | None = None
    opf_current_safety_margin: float = 0.9
    vm_upper_per_bus: dict[str, float] = {}
    vm_lower_per_bus: dict[str, float] = {}
    hold_units: list[str] = []
    branch_limits: dict[str, float] = {}
    near_optimal: bool = False
    near_optimal_pct: float = Field(default=10.0, gt=0, le=100)
    n1: Literal["preventive", "corrective", "both"] | None = None
    n1_outages: list[str] = []
    n1_emergency_loading_pct: float | None = Field(default=None, ge=50, le=150)
    n1_reach_pct: float = Field(default=20.0, gt=0, le=100)
    n1_load_reduction: bool = True
    near_optimal_methods: list[Literal["hsj", "unit_ranges", "objectives", "random"]] = []
    near_optimal_count: int = Field(default=5, ge=1, le=5)
    options: bool = False
    from_option: str | None = None


class KPIRequest(_KPIStudy, _TimeseriesRequest):
    load_scaling_factor: float = 1.0
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0
    opf_vm_upper: float | None = None
    opf_vm_lower: float | None = None


class ElementTimeseriesRequest(_TimeseriesRequest):
    element_type: str
    element_name: str
    start_timestamp: str | None = None
    end_timestamp: str | None = None
    n_steps: int | None = None
    step_size: int = 1
    load_scaling_factor: float = 1.0
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0


class ScanScenariosRequest(_TimeseriesRequest):
    sgen_scales: list[float] = [0.7, 1.0, 1.3]
    start_timestamp: str | None = None
    end_timestamp: str | None = None
    n_steps: int | None = None
    step_size: int = 1
    load_scaling_factor: float = 1.0
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0


class ProbabilisticRSARequest(_TimeseriesRequest):
    n_samples: int = 200
    sgen_sigma: float = 0.0
    load_sigma: float = 0.05
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0


class HistoricalRiskRequest(_TimeseriesRequest):
    target: str = "all"
    window_start: str | None = None
    window_end: str | None = None
    condition: str | None = None
    n_bins: int = 4
    near_miss_band: float = 0.005
    near_miss_band_pct: float = Field(default=5.0, ge=0, le=100)
    worst_n: int = 5
    load_scaling_factor: float = 1.0
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0
    parallel: bool = False
    max_workers: int | None = None


class FlexibilityEnvelopeRequest(_TimeseriesRequest):
    gen_name: str
    p_min_mw: float | None = None
    p_max_mw: float | None = None
    q_min_mvar: float | None = None
    q_max_mvar: float | None = None
    resolution: int = 20
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 100.0
    max_trafo_loading_pct: float = 100.0
    load_scaling_factor: float = 1.0
    reference_state: str = "scada"
    dispatch_overrides: dict | None = None


class HostingCapacityRequest(_TimeseriesRequest):
    bus: int | str
    q_mode: str = "all"
    power_factor: float = 0.95
    pf_sign: str = "absorbing"
    mode: str = "deterministic"
    risk_threshold: float = 0.05
    n_samples: int = 200
    added_gen_sigma: float = 0.1
    load_sigma: float = 0.0
    uncertainty_scope: str = "added_generation_only"
    timestamp: str | None = None
    p_max_search_mw: float | None = None
    tolerance_mw: float = 0.1
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0


class RobustFlexibilityRequest(_TimeseriesRequest):
    robust_method: str = "heuristic"
    sgen_sigma: float = 0.0
    load_sigma: float = 0.05
    n_samples: int = 200
    risk_target: float = 0.05
    confidence: float | None = None
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0
    slack_max_mw: float | None = None
    opf_lambda_p: float = 0.01
    opf_lambda_q: float = 0.001
    opf_min_power_factor: float = 0.95
    load_scaling_factor: float = 1.0
    target_p_any: float | None = None
    max_iter: int = 3
    min_improvement: float = 0.005
    validation_samples: int | None = None
    alpha: float | None = None
    beta: float = 1e-3
    n_scenarios: int | None = None
    scenario_k_cap: int = 120
    allowed_violation_fraction: float = 0.0


class HoldOptionRequest(GridRequest):
    hours: float = Field(default=6, gt=0, le=48)
    n1: bool = False


class KPIOverTimeRequest(_KPIStudy, _WindowRequest):
    pass


class SecurityOverTimeRequest(_WindowRequest):
    n1: Literal["preventive", "corrective", "both"] = "preventive"


class PlanRequest(_WindowRequest):
    objective: Literal["least_disturbance", "cheapest"] = "least_disturbance"
    steadiness: float = Field(default=1.0, ge=0, le=10)
    ramp_pct_per_h: float | None = Field(default=None, gt=0, le=1000)


class AttributionRequest(_NoOption, GridRequest):
    top_n_sources: int = 20
    top_n_drivers: int = 5
    delta_mw: float = 0.1
    delta_mvar: float = 0.1


class InvestigateRequest(_NoOption, GridRequest):
    element: str | None = None
    element_type: str | None = None
    reference_timestamp: str | None = None
    reference_data_source: str | None = None
    reference_network: str | None = None
    reference_mode: str | None = None
    classical: list[str] | None = None
    check_references: bool | None = None
    recurring: bool = False
    outage: str | None = None
    reference_outage: str | None = None
    start_timestamp: str | None = None
    end_timestamp: str | None = None
    reference_start_timestamp: str | None = None
    reference_end_timestamp: str | None = None
    levers: bool = True
    hypotheses: list[dict] | None = None

    @field_validator("hypotheses")
    @classmethod
    def _valid_hypotheses(cls, value):
        given = [h for h in value or [] if isinstance(h, dict) and (h.get("elements") or h.get("name"))]
        if not given:
            return None
        if len(given) > inv.MAX_HYPOTHESES:
            raise ValueError(
                f"at most {inv.MAX_HYPOTHESES} hypotheses (each is one factor; the rest of the "
                "changes form one more)."
            )
        out = []
        for h in given:
            elements = h.get("elements") or []
            if isinstance(elements, str):
                elements = [elements]
            elements = [str(e).strip() for e in elements if str(e).strip()]
            if not elements:
                raise ValueError(f"hypothesis {h.get('name')!r} names no element.")
            out.append({"name": str(h.get("name") or ", ".join(elements)).strip(), "elements": elements})
        return out

    @field_validator(
        "element", "element_type", "reference_timestamp", "reference_data_source",
        "reference_network", "reference_mode", "outage", "reference_outage", "start_timestamp",
        "end_timestamp", "reference_start_timestamp", "reference_end_timestamp",
    )
    @classmethod
    def _blank_is_not_given(cls, value):
        return value.strip() if isinstance(value, str) and value.strip() else None

    @field_validator("classical", mode="before")
    @classmethod
    def _known_views(cls, value):
        if isinstance(value, str):
            value = [value]
        views = [str(v).strip().lower() for v in value or [] if str(v).strip()]
        unknown = [v for v in views if v not in inv.CLASSICAL]
        if unknown:
            raise ValueError(f"classical views are {list(inv.CLASSICAL)}, not {unknown}.")
        return views or None

    @field_validator("reference_mode")
    @classmethod
    def _known_mode(cls, value):
        if value is not None and value not in _REFERENCE_MODES:
            raise ValueError(f"reference_mode must be one of {list(_REFERENCE_MODES)}.")
        return value


class PreventionRequest(_NoOption, GridRequest):
    element: str | None = None
    element_type: str | None = None
    actions: list[dict] | None = None
    warning_margin: float | None = None
    outage: str | None = None
    combine: bool = False

    @field_validator("element", "element_type", "outage")
    @classmethod
    def _blank_is_not_given(cls, value):
        return value.strip() if isinstance(value, str) and value.strip() else None


class LookAheadRequest(_NoOption, GridRequest):
    data_source: str = "forecasts"
    start_timestamp: str | None = None
    hours: float = 24.0
    elements: list[str] | None = None
    uncertainty_pct: float = 5.0
    max_episodes: int = _LOOK_AHEAD_EPISODES

    @field_validator("hours")
    @classmethod
    def _horizon(cls, value):
        if not 0 < value <= _LOOK_AHEAD_MAX_HOURS:
            raise ValueError(f"hours must be between 0 and {_LOOK_AHEAD_MAX_HOURS}.")
        return value

    @field_validator("start_timestamp")
    @classmethod
    def _blank_start(cls, value):
        return value.strip() if isinstance(value, str) and value.strip() else None


class ProposalEditRequest(BaseModel):
    proposal: str
    edits: list[dict] = []
    replace: bool = False


class CompareNetworksRequest(_NoOption, GridRequest):
    proposal: str = ""
    study: str = "rsa"
    against: str | None = None
    proposals: list[str] | None = None
    start_timestamp: str | None = None
    end_timestamp: str | None = None
    step_size: int | None = None
