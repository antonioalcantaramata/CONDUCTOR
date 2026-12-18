"""ui/system_tab.py — Network diagram, proposal diff map, CIM layer, semantics, costs, and unit models."""

from __future__ import annotations

import copy
import hashlib
import html
import json

import httpx
import pandas as pd
import streamlit as st

from agent import config as _cfg
from agent import generator_table as _gen_table
from agent import layer_map as _layer_map
from agent import network_map as _network_map
from agent import semantics_view as _sem_view
from agent import system_tables as _sys_table
from agent import timeline as _tl
from agent.config import HTTP_TIMEOUT, grid_limits, last_grid_constants_status
from agent.renderers import render_network_diff, render_network_map
from .sidebar import _render_load_pf
from .state import (
    _api_request,
    _fetch_assumptions,
    _fetch_timeline,
    _list_proposals,
    _live_fingerprint,
    _state_fingerprint,
)

@st.cache_data(show_spinner=False, ttl=900)
def _fetch_topology(fingerprint: str, network: str = "base", edits_hash: str = "") -> dict | None:
    """The network's shape — the base, or a proposal with what its edits added.

    Keyed on the fingerprint (and the proposal's edits), so an upload or an
    edit refetches. The parameter used to be `_fingerprint`, which Streamlit
    leaves out of the cache key: the old topology was served after an upload.
    """
    try:
        params = {} if network == "base" else {"network": network}
        response = httpx.get(f"{_cfg.BASE_URL}/api/network/topology", params=params, timeout=HTTP_TIMEOUT)
        response.raise_for_status()
        return response.json()
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(show_spinner=False, ttl=900)
def _layout_for(_fingerprint: str, payload: dict):
    """Positions and the classified map. The expensive half, cached per network."""
    network = _network_map.from_payload(payload)
    positions = _network_map.compute_layout(network)
    return network, positions


def _assumptions_note(assumptions: dict) -> str:
    """For the map's subtitle: the assumptions it was computed under, when they
    are not the defaults."""
    notes = []
    pf = assumptions.get("load_power_factor") or {}
    if pf.get("source") not in (None, "default"):
        notes.append(f"loads pf {pf['value']:.2f}")
    n = len(assumptions.get("generator_model") or {})
    if n:
        notes.append(f"{n} unit{'s' if n != 1 else ''} changed")
    return "".join(f" · {x}" for x in notes)



@st.cache_data(ttl=300, show_spinner=False)
def _fetch_layer(fingerprint: str, network: str, assumptions_key: str) -> dict | None:
    """The CIM layer of the network drawn (the base or a proposal). The key changes with the network, its
    names and what the operator declared."""
    try:
        params = {} if network in (None, "", "base") else {"network": network}
        r = httpx.get(f"{_cfg.BASE_URL}/api/network/semantics", params=params, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        return r.json()
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl=120, show_spinner=False)
def _fetch_state(timestamp: str, vm_lower: float, vm_upper: float,
                 fingerprint: str = "", network: str = "base",
                 edits_hash: str = "") -> tuple[dict, dict]:
    """RSA and snapshot at one moment, cached per (moment, limits, network).

    Uncached, every rerun — any click anywhere in the app, every suggestion,
    every finished turn — ran a full assessment because Streamlit tabs are not
    lazy. `fingerprint` is part of the key only so a network swap is never
    answered from the previous network's cache; `edits_hash` likewise for a
    proposal whose edits changed.
    """
    body = {"data_source": "measurements", "timestamp": timestamp,
            "vm_lower_pu": vm_lower, "vm_upper_pu": vm_upper, "network": network}
    with httpx.Client(timeout=HTTP_TIMEOUT) as client:
        rsa = client.post(f"{_cfg.BASE_URL}/api/grid/rsa", json=body)
        rsa.raise_for_status()
        snapshot = client.post(f"{_cfg.BASE_URL}/api/network/snapshot",
                               json={"data_source": "measurements", "timestamp": timestamp,
                                     "network": network})
        snapshot.raise_for_status()
    return rsa.json(), snapshot.json()


def _system_operating_point() -> str:
    """The moment the system view describes.

    The simulation clock by default, and whatever the conversation last
    settled on when a turn ran at an explicit timestamp — so the picture
    follows the answer on screen instead of drifting away from it.
    """
    return st.session_state.get("system_ts") or st.session_state.current_ts


def _diff_figure(fingerprint, payload, positions, proposal_map, proposal_rsa, timestamp,
                 limits, chosen, problems):
    """The proposal against the base at the same moment and limits, drawn as
    a difference; None (with the reason in `problems`) if the base cannot be
    read, so the caller falls back to the proposal's own map."""
    # The base as the base: its own topology, drawn at the proposal's
    # positions (indices are shared), so what the proposal added shows as added.
    base_payload = _fetch_topology(fingerprint)
    if not base_payload:
        problems.append("The base topology could not be read for the difference view.")
        return None
    base_map = _network_map.from_payload(base_payload)
    try:
        base_rsa, base_snapshot = _fetch_state(timestamp, limits.vm_lower, limits.vm_upper,
                                               _state_fingerprint())
    except Exception as exc:  # noqa: BLE001
        problems.append(f"The base could not be assessed for the difference view: {exc}")
        return None
    problems += _network_map.apply_assessment(base_map, base_rsa)
    problems += _network_map.apply_conditions(base_map, base_snapshot)
    new = _network_map.violated_elements(proposal_rsa) - _network_map.violated_elements(base_rsa)
    gone = _network_map.violated_elements(base_rsa) - _network_map.violated_elements(proposal_rsa)
    subtitle = (f"Proposal {chosen} − base · {proposal_rsa.get('timestamp', timestamp)} · "
                f"{len(new)} new violation(s), {len(gone)} resolved")
    return render_network_diff(base_map, proposal_map, positions, new_violations=new,
                               subtitle=subtitle)


def _render_system_view() -> None:
    status = last_grid_constants_status()
    if status is not None and not status.live:
        # A drawing of the bundled example while the backend is down would be
        # the most confidently wrong thing in the app.
        st.error(
            "**The loaded network cannot be identified**, so it is not drawn. "
            f"The backend at `{_cfg.BASE_URL}` is not responding."
        )
        return

    assumptions = _fetch_assumptions() or {}
    st.session_state._assumptions_key = assumptions.get("key", "")
    # The topology carries the elements' names: a rename must not serve the
    # cached drawing (the network's identity does not change with it).
    names_key = hashlib.sha1(json.dumps(assumptions.get("element_names") or [], sort_keys=True,
                                        default=str).encode()).hexdigest()[:8]
    fingerprint = f"{_live_fingerprint()}|{names_key}"

    # Which grid the picture is of: the base, or one of the proposals.
    proposals = {p["id"]: p for p in (_list_proposals() or [])}
    if st.session_state.get("system_network") not in proposals:
        st.session_state.system_network = "base"
    chosen = st.session_state.get("system_network") or "base"
    proposal = proposals.get(chosen)
    edits_hash = (proposal or {}).get("edits_hash", "")

    payload = _fetch_topology(fingerprint, chosen, edits_hash)
    if not payload:
        st.error(f"Could not read the network topology from `{_cfg.BASE_URL}`.")
        return

    _render_system_header(payload, assumptions)
    st.session_state.setdefault("system_pane", "map")
    pane = st.segmented_control(
        "System view", ["map", "semantics", "assumptions", "names"], key="system_pane", label_visibility="collapsed",
        format_func={"map": "Network map", "semantics": "CIM layer", "assumptions": "Model assumptions",
                     "names": "Names"}.get,
        selection_mode="single") or "map"
    if pane == "semantics":
        _render_semantics()
        return
    if pane == "assumptions":
        _render_model_assumptions(assumptions)
        return
    if pane == "names":
        _render_names()
        return

    st.markdown(
        "<div class='conductor-pane-desc'>Interactive schematic of bus voltages, branch loadings, "
        "and violations at the active operating point — or coloured by the CIM layer.</div>",
        unsafe_allow_html=True,
    )

    if proposals:
        st.segmented_control(
            "Network", ["base", *proposals], key="system_network",
            format_func=lambda n: "Base (loaded)" if n == "base" else f"Proposal · {n}",
            selection_mode="single")
    diff = False
    if proposal:
        diff = st.segmented_control(
            "View", ["proposal", "diff"], key="system_view", default="proposal",
            format_func={"proposal": "Proposal", "diff": "Difference from the base"}.get,
            selection_mode="single") == "diff"
        st.info("**Proposal " + chosen + "** — the loaded network plus: "
                + "; ".join((proposal.get("summary") or {}).get("edits") or []) + ".",
                icon=":material/edit_note:")

    # What the colours show: the operating point, or what the CIM layer says each bus has.
    colour_by = "state"
    if not diff:
        st.session_state.setdefault("map_colour", "state")
        colour_by = st.segmented_control(
            "Colour by", ["state", *_layer_map.MODES], key="map_colour",
            format_func={"state": "Operating point", **_layer_map.MODES}.get, selection_mode="single",
            help="Operating point: voltages and loadings at a moment. The others come from the CIM layer: each "
                 "bus by its units' energy source, by its feeder, or by how well the layer knows what is there."
        ) or "state"

    network, positions = _layout_for(f"{fingerprint}|{chosen}|{edits_hash}", payload)
    # The cached objects are shared between reruns, so state is joined onto a
    # copy: mutating the cache would leave last hour's voltages on the map.
    network = copy.deepcopy(network)
    if colour_by != "state":
        layer = _fetch_layer(fingerprint, chosen, st.session_state.get("_assumptions_key") or "")
        if not layer:
            st.warning("Could not read the CIM layer from the backend.")
            return
        st.plotly_chart(_layer_map.render_layer_map(
            network, positions, layer, colour_by,
            subtitle=(f"Proposal {chosen} · " if proposal else "") + "what each bus has, as the CIM layer says"),
            width="stretch", theme=None, key="layer_map")
        st.caption("Hover over a bus for what is there and how it is known. Set what the network does not say in "
                   "the **CIM layer** view.")
        return

    timestamp = _system_operating_point()
    following = st.session_state.get("system_ts") is None
    limits = grid_limits()
    problems: list[str] = []
    violations: set[str] = set()
    rsa = None

    try:
        rsa, snapshot = _fetch_state(timestamp, limits.vm_lower, limits.vm_upper,
                                     _state_fingerprint(),
                                     chosen, (proposal or {}).get("edits_hash", ""))
        problems += _network_map.apply_assessment(network, rsa)
        problems += _network_map.apply_conditions(network, snapshot)
        violations = _network_map.violated_elements(rsa)
        subtitle = ((f"Proposal {chosen} · " if proposal else "")
                    + f"{rsa.get('timestamp', timestamp)} · "
                    f"{rsa.get('total_violations', 0)} violation(s) · "
                    f"band {limits.vm_lower}–{limits.vm_upper} pu"
                    + _assumptions_note(assumptions))
    except Exception as exc:  # noqa: BLE001
        subtitle = "topology only — the operating point could not be read"
        problems.append(str(exc))

    figure = None
    if diff and rsa is not None:
        figure = _diff_figure(fingerprint, payload, positions, network, rsa, timestamp, limits,
                              chosen, problems)
    st.plotly_chart(
        figure or render_network_map(network, positions, vm_lower=limits.vm_lower,
                                     vm_upper=limits.vm_upper, highlight=violations,
                                     subtitle=subtitle, max_loading=limits.max_loading),
        width="stretch", theme=None,
    )

    st.caption(
        f"Showing **{timestamp}** — "
        + ("following the simulation clock." if following
           else "the operating point the conversation last used.")
    )
    if not following and st.button("Follow the simulation clock", key="sys_follow"):
        st.session_state.system_ts = None
        st.rerun()

    for note in network.notes:
        st.caption(f"· {note}")
    for problem in problems:
        # Reported rather than swallowed: an element whose result did not join
        # renders grey, and grey must not be mistaken for healthy.
        st.warning(problem)


def _generators_request(method: str, body: dict | None = None) -> dict | None:
    """GET or POST /api/generators; an error is kept for the panel to show."""
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            r = (client.get(f"{_cfg.BASE_URL}/api/generators") if method == "get"
                 else client.post(f"{_cfg.BASE_URL}/api/generators", json=body or {}))
        if r.status_code >= 400:
            st.session_state._gen_error = r.json().get("detail", r.text)
            return None
        return r.json()
    except Exception as exc:  # noqa: BLE001
        st.session_state._gen_error = str(exc)
        return None


_GENERATORS_INTRO = (
    "Every unit that can produce power, grouped by how it is modelled. **Edit** a unit to change it; "
    "*What the columns mean* explains each value.")
_GENERATORS_WHEN = (
    "Applies to the base network and every study from the next one on — nothing is regenerated "
    "(the data carry active power only). Proposals are re-checked; one that no longer fits is "
    "dropped and named. Earlier results are not recomputed; every new result lists the units that "
    "differ from the network as loaded. Kept for this network across restarts; CONDUCTOR can read "
    "and change it too, when you ask.")
_GENERATORS_GUIDE_ITEMS: list[tuple[str, str, str]] = [
    (
        "Control table",
        "Voltage control holds bus V via Q; Fixed power factor keeps a fixed Q/P ratio; Fixed Q injects/absorbs set Mvar.",
        "Affects nearby voltages, reactive flows, losses, and grid import.",
    ),
    (
        "V set-point",
        "Voltage held by voltage-controlled units and condensers (p.u.).",
        "Higher V raises nearby voltages and reactive output.",
    ),
    (
        "Reactive output",
        "Fixed-Q set-point: positive injects (raises voltage), negative absorbs.",
        "Applies regardless of active power output.",
    ),
    (
        "Power factor",
        "Fixed ratio Q = P · tan(acos pf); 1.00 means zero reactive power.",
        "Absorbing lowers nearby voltage; injecting raises it.",
    ),
    (
        "Reactive range",
        "Unit's reactive capability (Qmin to Qmax).",
        "Enforced in OPF; reported against limits in power flows.",
    ),
    (
        "Dispatchable",
        "Whether OPF / flexibility studies may adjust active power.",
        "Off = fixed at measured output (fewer corrective options).",
    ),
    (
        "Pmax · Bus · changed",
        "Capacity and location from the case file (read-only); changed flags edits.",
        "Condensers always control voltage and are never dispatched.",
    ),
]


def _render_unit_table(group: str, group_rows: list[dict], editable: bool) -> None:
    """One kind of unit as a compact plain-text table, each row with a subtle hover Edit action."""
    spec = _gen_table.GROUPS[group]
    st.markdown(f"**{spec['title']}** · {len(group_rows)}")
    st.caption(spec["caption"])
    widths = [1.0] * len(spec["columns"]) + [0.28]
    table_kwargs: dict = {"border": True, "key": f"gentable_{group}", "gap": "small"}
    if len(group_rows) > 10:
        table_kwargs["height"] = 360
    with st.container(**table_kwargs):
        head = st.columns(widths, vertical_alignment="center")
        for col, name in zip(head, spec["columns"]):
            col.markdown(f"<span class='gen-head'>{html.escape(name)}</span>", unsafe_allow_html=True)
        for n, row in enumerate(group_rows):
            with st.container(key=f"genrow_{group}_{n}"):
                cols = st.columns(widths, vertical_alignment="center")
                for k, (col, text) in enumerate(zip(cols, row["cells"])):
                    mark = " <span class='gen-changed'>changed</span>" if k == 0 and row["changed"] else ""
                    col.markdown(f"<span class='gen-cell'>{html.escape(text)}</span>{mark}",
                                 unsafe_allow_html=True)
                cols[-1].button("", key=f"gen_edit_{row['unit']}", type="tertiary", disabled=not editable,
                                icon=":material/edit:", help="Edit unit",
                                on_click=lambda name=row["unit"]: st.session_state.update(_gen_editing=name))


@st.dialog("Edit unit", width="medium")
def _edit_unit_dialog(unit: dict) -> None:
    """One unit's model, with only the fields that apply to it."""
    st.markdown(f"**{unit['unit']}** · {unit.get('bus_name') or unit['bus']} · "
                f"Pmax {unit['p_max_mw']:g} MW")
    values: dict = {}
    if unit.get("condenser"):
        st.caption("A synchronous condenser: no active power, so it always controls voltage and is never "
                   "dispatched. Its set-point and reactive range can change.")
        control = "voltage"
    else:
        control = st.radio("Control", list(_gen_table.CONTROL_LABELS), horizontal=True,
                           index=list(_gen_table.CONTROL_LABELS).index(unit["control"]),
                           format_func=_gen_table.CONTROL_LABELS.get, key=f"dlg_control_{unit['unit']}")
        values["control"] = control
        st.caption({"voltage": "Holds its bus voltage at a set-point; its reactive power is whatever that takes.",
                    "power_factor": "Injects its active power with reactive power in a fixed ratio; its bus "
                                    "voltage is free.",
                    "fixed_q": "Injects or absorbs a set reactive power, whatever its active power; its bus "
                               "voltage is free."}[control])
    fields = _gen_table.form_fields(unit, control)
    if "vm_pu" in fields:
        values["vm_pu"] = st.number_input("Voltage set-point (p.u.)", min_value=0.8, max_value=1.2,
                                          value=float(unit["vm_pu"] or 1.0), step=0.005, format="%.3f")
    if "q_min_mvar" in fields:
        c_lo, c_hi = st.columns(2)
        values["q_min_mvar"] = c_lo.number_input("Lowest reactive output (Mvar)", value=unit["q_min_mvar"],
                                                 step=1.0, placeholder="none on record")
        values["q_max_mvar"] = c_hi.number_input("Highest reactive output (Mvar)", value=unit["q_max_mvar"],
                                                 step=1.0, placeholder="none on record")
    if "q_mvar" in fields:
        values["q_mvar"] = st.number_input("Reactive output (Mvar; positive injects, negative absorbs)",
                                           value=float(unit.get("q_mvar") or 0.0), step=1.0, format="%.2f")
    if "pf" in fields:
        values["pf"] = st.number_input("Power factor (1.00 = no reactive power)", min_value=0.5, max_value=1.0,
                                       value=float(unit["pf"] or 1.0), step=0.01, format="%.2f")
    if "absorbing" in fields:
        values["absorbing"] = st.toggle("Absorbs reactive power (lowers nearby voltage) instead of injecting it",
                                        value=bool(unit["absorbing"]))
    if "dispatchable" in fields:
        values["dispatchable"] = st.toggle("Dispatchable — the OPF may change its active power",
                                           value=bool(unit["dispatchable"]))
    change = _gen_table.form_changes(unit, values)
    error = st.session_state.pop("_gen_error", None)
    if error:
        st.warning(error)
    c_apply, c_cancel = st.columns(2)
    if c_apply.button("Apply", type="primary", disabled=change is None, width="stretch", key="gen_apply"):
        result = _generators_request("post", {"changes": [change]})
        if result is not None:
            if result.get("proposals_dropped"):
                st.session_state._gen_error = ("Applied. These proposals no longer apply and were dropped: "
                                               + "; ".join(result["proposals_dropped"]))
            st.rerun()
        st.rerun(scope="fragment")              # keep the dialog open to show why
    if c_cancel.button("Cancel", width="stretch", key="gen_cancel"):
        st.rerun()


def _render_plain_table(key: str, title: str, caption: str, columns: list[str], rows: list[dict],
                        on_edit, *, mark: str = "changed", flag: str = "changed", ident: str = "unit",
                        widths: list[float] | None = None) -> None:
    """A compact plain-text table with optional search filter and scroll cap for long lists."""
    if title:
        st.markdown(f"**{title}** · {len(rows)}")
    if caption:
        st.caption(caption)
    shown_rows = rows
    if len(rows) > 10:
        with st.container(key=f"tbl_filter_{key}"):
            q = st.text_input(
                "Filter",
                value="",
                label_visibility="collapsed",
                placeholder=f"Filter {len(rows)} items…",
                key=f"tbl_q_{key}",
            ).strip().lower()
        if q:
            shown_rows = [r for r in rows if any(q in str(c).lower() for c in r["cells"])]
    narrow = len(columns) <= 2
    if widths:
        col_widths = list(widths) + [0.32 if len(columns) <= 5 else 0.45]
    elif narrow:
        col_widths = [2.4, 0.8, 0.35][: len(columns)] + [0.35]
    else:
        col_widths = [1.0] * len(columns) + [0.35]
    table_key = f"gentable_narrow_{key}" if narrow else f"gentable_{key}"
    table_kwargs: dict = {"border": True, "key": table_key, "gap": "small"}
    if len(shown_rows) > 10:
        table_kwargs["height"] = 360
    with st.container(**table_kwargs):
        head = st.columns(col_widths, vertical_alignment="center")
        for col, name in zip(head, columns):
            col.markdown(f"<span class='gen-head'>{html.escape(name)}</span>", unsafe_allow_html=True)
        if not shown_rows:
            st.caption("No matching items.")
            return
        for n, row in enumerate(shown_rows):
            with st.container(key=f"genrow_{key}_{n}"):
                cols = st.columns(col_widths, vertical_alignment="center")
                for k, (col, text) in enumerate(zip(cols, row["cells"])):
                    tag = f" <span class='gen-changed'>{mark}</span>" if k == 0 and row.get(flag) else ""
                    col.markdown(f"<span class='gen-cell'>{html.escape(str(text))}</span>{tag}",
                                 unsafe_allow_html=True)
                if row.get("editable", True):
                    cols[-1].button("", key=f"edit_{key}_{n}", type="tertiary", icon=":material/edit:",
                                    help="Edit", on_click=on_edit, args=(row[ident],))


def _render_unit_costs() -> None:
    """Each unit's production, redispatch and reactive costs — the case's, the
    synthetic rule's, or the operator's (CONDUCTOR can change them too)."""
    data = _api_request("get", "/api/costs", error_key="_cost_error")
    error = st.session_state.pop("_cost_error", None)
    n_changed = len((data or {}).get("changed") or {})
    st.markdown("##### Costs — production, redispatch, reactive" + (f" · {n_changed} changed" if n_changed else ""))
    with st.container(key="sys_costs"):
        if error:
            st.warning(error)
        if data is None:
            st.caption("Could not read the costs from the backend.")
            return
        units = {u["unit"]: u for u in data.get("units") or []}
        loads = {u["unit"]: u for u in data.get("loads") or []}
        if not units:
            st.caption("This network has no units to cost.")
            return
        st.caption("Each figure comes from the network file, a synthetic rule (below) or a change you made. "
                   + str(data.get("used_by") or ""))
        groups = _sys_table.cost_rows(list(units.values()) + list(loads.values()))
        for group, rows in groups.items():
            spec = _sys_table.GROUPS[group]
            if group == "loads":
                # One row per load: folded away until wanted.
                changed = sum(1 for r in rows if r["changed"])
                with st.expander(f"{spec['title']} · {len(rows)} loads" + (f" · {changed} changed" if changed else ""),
                                 icon=":material/electric_meter:"):
                    _render_plain_table(f"cost_{group}", "", spec["caption"], spec["columns"], rows,
                                        lambda name: st.session_state.update(_cost_editing=name),
                                        widths=spec["widths"])
                    st.caption(str(data.get("loads_rule") or ""))
                continue
            _render_plain_table(f"cost_{group}", spec["title"], spec["caption"], spec["columns"], rows,
                                lambda name: st.session_state.update(_cost_editing=name),
                                widths=spec["widths"])
        if st.button("Reset all to defaults", key="cost_reset", disabled=not n_changed):
            _api_request("post", "/api/costs", {"reset": True}, error_key="_cost_error")
            st.rerun()
        st.caption(f"{data.get('synthetic_rule', '')} Kept for this network across restarts.")
        editing = st.session_state.pop("_cost_editing", None)
        if editing in units or editing in loads:
            _edit_cost_dialog({**loads, **units}[editing])


@st.dialog("Edit costs", width="medium")
def _edit_cost_dialog(unit: dict) -> None:
    """One unit's costs, by section; an emptied field goes back to its default."""
    where = unit.get("bus_name") or unit.get("bus")
    cap = f" · Pmax {unit['p_max_mw']:g} MW" if unit.get("p_max_mw") is not None else ""
    st.markdown(f"**{unit['unit']}** · {where}{cap}")
    values: dict = {}
    sources = unit.get("source") or {}
    for section, fields in _sys_table.fields_of(unit).items():
        st.markdown(f"<span class='gen-head'>{html.escape(section)}</span>", unsafe_allow_html=True)
        cols = st.columns(min(len(fields), 3))
        for n, (key, (label, _, _fmt)) in enumerate(fields.items()):
            src = _sys_table.SOURCE_LABELS.get(sources.get(key), "")
            fine = "mw2h" in key or "tan" in key
            values[key] = cols[n % len(cols)].number_input(
                label, value=unit.get(key), min_value=None,
                step=0.001 if "mw2h" in key else 0.05 if "tan" in key else 1.0,
                format="%.4f" if fine else "%.2f",
                placeholder="not priced", help=f"Now from: {src}." if src else None,
                key=f"dlg_cost_{key}_{unit['unit']}")
    change = _sys_table.cost_changes(unit, values)
    back = _sys_table.defaults_change(unit)
    error = st.session_state.pop("_cost_error", None)
    if error:
        st.warning(error)
    c_apply, c_default, c_cancel = st.columns(3)
    if c_apply.button("Apply", type="primary", disabled=change is None, width="stretch", key="cost_apply"):
        if _api_request("post", "/api/costs", {"changes": [change]}, error_key="_cost_error") is not None:
            st.rerun()
        st.rerun(scope="fragment")              # keep the dialog open to show why
    if c_default.button("Back to defaults", disabled=back is None, width="stretch", key="cost_default",
                        help="Every figure you changed for this unit goes back to the case file's or the rule's."):
        if _api_request("post", "/api/costs", {"changes": [back]}, error_key="_cost_error") is not None:
            st.rerun()
        st.rerun(scope="fragment")
    if c_cancel.button("Cancel", width="stretch", key="cost_cancel"):
        st.rerun()


def _render_proposal_difference() -> None:
    """A proposal as a CIM difference against the base: what it changes in the layer, and the file."""
    proposals = [p["id"] for p in (_list_proposals() or [])]
    if not proposals:
        return
    with st.expander("A proposal as a CIM difference", icon=":material/difference:", key="sem_diff"):
        chosen = st.selectbox("Proposal", proposals, key="sem_diff_pick")
        summary = _api_request("get", f"/api/network/cim/difference?network={chosen}&format=summary",
                               error_key="_sem_diff_error")
        error = st.session_state.pop("_sem_diff_error", None)
        if error or not summary:
            st.warning(error or "The difference could not be read.")
            return
        counts = summary.get("counts") or {}
        st.caption(f"Against the base: {counts.get('added', 0)} element(s) added, {counts.get('removed', 0)} "
                   f"removed, {counts.get('changed', 0)} changed — as CIM exchanges changes (a difference model: "
                   "forward and reverse differences).")
        rows = ([{"Element": a["element"], "Class": a["class"], "Change": "added", "What": ""}
                 for a in summary.get("added") or []]
                + [{"Element": r["element"], "Class": r["class"], "Change": "removed", "What": ""}
                   for r in summary.get("removed") or []]
                + [{"Element": c["element"], "Class": c["class"], "Change": "changed",
                    "What": "; ".join(c.get("changes") or [])} for c in summary.get("changed") or []])
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=min(320, 38 + 35 * len(rows)))
        try:
            with httpx.Client(timeout=HTTP_TIMEOUT) as client:
                r = client.get(f"{_cfg.BASE_URL}/api/network/cim/difference", params={"network": chosen})
                r.raise_for_status()
            st.download_button("CIM difference (RDF/XML)", r.content, file_name=f"conductor-{chosen}-difference.xml",
                               mime="application/rdf+xml", key="sem_diff_xml", icon=":material/download:")
        except Exception as exc:  # noqa: BLE001
            st.warning(f"The difference file could not be prepared: {exc}")


def _render_data_issues() -> None:
    """What in the network's own data looks inconsistent (`semantics.data_issues`), folded unless something
    looks wrong."""
    out = _api_request("get", "/api/network/semantics?about=issues", error_key="_sem_issues_error")
    st.session_state.pop("_sem_issues_error", None)
    issues = (out or {}).get("issues") or []
    if not issues:
        return
    checks = [i for i in issues if i.get("level") == "check"]
    title = (f"Possible data issues · {len(checks)} to check" if checks else f"Notes on the data · {len(issues)}")
    with st.expander(title, icon=":material/rule:", expanded=bool(checks), key="sem_issues"):
        st.caption("Found in the network's own data, from the facts above — no study run. The agent is told the "
                   "same when it asks.")
        for i in issues:
            mark = "⚠️" if i.get("level") == "check" else "ℹ️"
            st.markdown(f"{mark} **{html.escape(str(i.get('element')))}** — {html.escape(str(i.get('note')))}"
                        .replace("$", "\\$"))


def _render_written_model() -> None:
    """For a network that did not come as CIM: CONDUCTOR writes it as CGMES; whether that reads back the same power
    flow is checked on demand (it solves the network twice)."""
    with st.expander("As CGMES", icon=":material/account_tree:", key="sem_written"):
        st.caption("This network did not come as CIM, so CONDUCTOR writes it as CGMES (EQ, SSH, TP) from its data, "
                   "each element under the CIM layer's identifier: the format system operators exchange, and what "
                   "other tools read. The layer's facts stay the network's own; the written model states nothing "
                   "new.")
        if st.button("Check that it reads back the same", key="sem_round_trip", icon=":material/sync_alt:"):
            out = _api_request("get", "/api/network/semantics?about=model", error_key="_sem_model_error") or {}
            st.session_state.pop("_sem_model_error", None)
            st.session_state["_sem_round_trip"] = out
        out = st.session_state.get("_sem_round_trip") or {}
        trip = out.get("round_trip") or {}
        if trip.get("matches") is True:
            d = trip.get("max_diff") or {}
            st.success(f"Read back from CGMES, the network gives the same power flow: {trip['compared']} elements "
                       f"within {d.get('vm_pu', 0):.0e} pu and {d.get('mw', 0):.0e} MW.", icon=":material/verified:")
        elif trip.get("matches") is False:
            st.warning(f"Read back from CGMES, the power flow differs (up to {(trip.get('max_diff') or {}).get('mw', 0):.3g}"
                       " MW): see what CGMES cannot carry below.", icon=":material/report:")
        elif trip.get("note"):
            st.caption(trip["note"])
        for loss in out.get("losses") or []:
            st.markdown(f"- {html.escape(str(loss))}".replace("$", "\\$"))


def _render_cim_model(rows: list[dict]) -> None:
    """The CIM model the network came from: whether CONDUCTOR's power flow reproduces the model's own solution,
    what the studies do not use, and the loss report class by class."""
    out = _api_request("get", "/api/network/semantics?about=model", error_key="_sem_model_error") or {}
    st.session_state.pop("_sem_model_error", None)
    solved = out.get("solved_state") or {}
    if solved.get("matches") is True:
        st.success(f"CONDUCTOR's power flow reproduces the model's own solution: {solved['buses_compared']} nodes "
                   f"within {solved['max_vm_diff_pu']} pu and {solved['max_angle_diff_deg']}°, "
                   f"{solved['injections_compared']} injections within {solved['max_injection_diff_mw_mvar']} MW/Mvar.",
                   icon=":material/verified:")
    elif solved.get("matches") is False:
        worst = ", ".join(d["element"] for d in solved.get("largest_injection_differences") or [])
        st.warning(f"CONDUCTOR's power flow differs from the model's own solution: up to "
                   f"{solved.get('max_vm_diff_pu')} pu and {solved.get('max_injection_diff_mw_mvar')} MW/Mvar "
                   f"(largest at {worst or '—'})" + (f"; {solved['buses_not_solved']} node(s) the model solves are "
                                                     "cut off here" if solved.get("buses_not_solved") else "")
                   + ". Something the studies use differs from the model.", icon=":material/report:")
    elif solved.get("note"):
        st.caption(solved["note"])
    ignored = out.get("studies_ignore") or []
    if ignored:
        st.markdown("**What the model states that the studies do not use**")
        for c in ignored:
            st.markdown(f"- **{html.escape(str(c['element']))}** — {html.escape(str(c['note']))}".replace("$", "\\$"))
    st.caption("Every object of the model is kept. *In the studies*: kept by pandapower's tables; *in the layer*: "
               "described or cited by the CIM layer. Any object can be looked up by its mRID (the agent: "
               "describe_network, about='around').")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=min(420, 38 + 35 * len(rows)))


def _render_cim_export_controls(data: dict) -> None:
    """Export CIM/CGMES files, round-trip check, and proposal difference inside a compact popover."""
    key = (_live_fingerprint(), st.session_state.get("_assumptions_key"), st.session_state.get("current_ts"))
    ready = st.session_state.get("_sem_export")
    with st.container(key="sem_export_pop"):
        if not ready or ready.get("key") != key:
            st.caption("CIM (RDF/XML, JSON-LD) & CGMES package.")
            if st.button("Prepare CIM export…", key="sem_export", icon=":material/download:",
                         width="stretch", type="primary",
                         help="What CONDUCTOR knows about this network, as CIM (CIM100), with the basis of each fact "
                              "in a namespace of its own — readable by CIM tools and SPARQL."):
                files = {}
                try:
                    with httpx.Client(timeout=HTTP_TIMEOUT) as client:
                        for fmt in ("xml", "jsonld"):
                            r = client.get(f"{_cfg.BASE_URL}/api/network/cim", params={"format": fmt})
                            r.raise_for_status()
                            files[fmt] = r.content
                        r = client.get(f"{_cfg.BASE_URL}/api/network/cim/package")
                        if r.status_code == 200:
                            files["package"] = r.content
                            files["package_kind"] = r.headers.get("x-conductor-model", "original")
                            files["package_name"] = (r.headers.get("content-disposition", "").split('filename="')[-1]
                                                     .rstrip('"') or "model-with-conductor.zip")
                    st.session_state._sem_export = {"key": key, **files}
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.warning(f"The export could not be prepared: {exc}")
        else:
            st.download_button("CIM RDF/XML", ready["xml"], file_name="conductor-network.xml",
                               mime="application/rdf+xml", key="sem_export_xml", icon=":material/download:",
                               width="stretch")
            st.download_button("JSON-LD", ready["jsonld"], file_name="conductor-network.jsonld",
                               mime="application/ld+json", key="sem_export_jsonld", icon=":material/download:",
                               width="stretch")
            if ready.get("package"):
                written = ready.get("package_kind") == "written"
                st.download_button(
                    "The network as CGMES" if written else "Your model + CONDUCTOR's additions", ready["package"],
                    file_name=ready.get("package_name") or "model-with-conductor.zip", mime="application/zip",
                    key="sem_export_package", icon=":material/download:", width="stretch",
                    help=("This network did not come as CIM: CONDUCTOR writes it as CGMES 2.4.15 (EQ, SSH, TP) from its "
                          "data, readable by other CIM tools, with what CGMES has no place for kept beside it."
                          if written else
                          "The CIM model as you uploaded it, untouched, and one more profile with what CONDUCTOR adds "
                          "(sources, categories, feeders, roles, and how each is known), by the model's own identifiers: "
                          "nothing of your model is regenerated."))
        if not data.get("cim_model"):
            _render_written_model()
        _render_proposal_difference()


def _render_semantics() -> None:
    """What each element is — a unit's energy source, a load's category, a
    bus's voltage level and substation, a branch's ends and rating, where the
    external grid comes in — and how we know: stated by the network, read from
    a name, inferred by a rule, or unknown. The operator sets what the network
    does not say; the agent reads and sets the same."""
    data = _api_request("get", "/api/network/semantics", error_key="_sem_error")
    error = st.session_state.pop("_sem_error", None)
    if error:
        st.warning(error)
    if data is None:
        st.caption("Could not read the network description from the backend.")
        return
    c_intro, c_actions = st.columns([0.74, 0.26], vertical_alignment="center")
    c_intro.markdown(
        "<div class='conductor-pane-desc'>What each element is and how CONDUCTOR knows it — "
        "<b>stated</b>, <b>named</b>, <b>inferred</b>, or <b>unknown</b> (never guessed).</div>",
        unsafe_allow_html=True,
    )
    with c_actions, st.container(horizontal=True, horizontal_alignment="right", gap="small", key="sem_top_actions"):
        with st.popover("Export", icon=":material/download:", width="content"):
            _render_cim_export_controls(data)
        with st.popover("How it works", icon=":material/help_outline:", width="content"):
            with st.container(key="guide_pop_cim"):
                st.markdown(
                    "<div class='guide-item'><div class='guide-term'>Four evidence levels</div>"
                    "<div class='guide-def'>Every element is tagged <b>stated</b> (from the file), <b>named</b>, "
                    "<b>inferred</b> by rule, or <b>unknown</b> — never guessed.</div></div>"
                    "<div class='guide-item'><div class='guide-term'>Used by studies & agent</div>"
                    "<div class='guide-def'>Only wind/solar units are scaled or curtailed; synthetic profiles follow "
                    "source and load category; outage studies check feeder ties.</div></div>"
                    "<div class='guide-item'><div class='guide-term'>Editable & persistent</div>"
                    "<div class='guide-def'>Set unknowns via the pencil icon (or in chat). Changes persist for this "
                    "network across restarts.</div></div>",
                    unsafe_allow_html=True,
                )
    _render_data_issues()
    with st.container(key="sem_headline"):
        items = _sem_view.headline(data) + [h for h in [_sem_view.model_headline(data)] if h]
        for col, (label, value, how) in zip(st.columns(len(items)), items):
            col.markdown(f"<div class='sem-label'>{html.escape(label)}</div>"
                         f"<div class='sem-value'>{html.escape(value)}</div>"
                         f"<div class='sem-how'>{html.escape(how)}</div>", unsafe_allow_html=True)

    units, loads = _sem_view.unit_rows(data), _sem_view.load_rows(data)
    lines, trafos, buses = _sem_view.line_table(data), _sem_view.trafo_table(data), _sem_view.bus_table(data)
    switches, feeders, shunts = _sem_view.switch_table(data), _sem_view.feeder_table(data), _sem_view.shunt_table(data)
    values = _sem_view.data_table(data)
    model_rows, other_rows = _sem_view.model_table(data), _sem_view.other_table(data)
    kinds = [k for k in ("units", "loads") if data.get(k)] + (["model"] if data.get("cim_model") else [])
    has_declared = any(r["declared"] for r in units + loads)

    tabs: list[tuple[str, str]] = []
    if kinds:
        tabs.append(("Overview", "overview"))
    tabs.append(("Look around", "around"))
    tabs += [
        (f"Units · {len(units)}", "units"),
        (f"Loads · {len(loads)}", "loads"),
        (f"Lines · {len(lines)}", "lines"),
        (f"Transformers · {len(trafos)}", "trafos"),
        (f"Buses · {len(buses)}", "buses"),
        (f"Switches · {len(switches)}", "switches"),
        (f"Feeders · {len(feeders)}", "feeders"),
        (f"Shunts · {len(shunts)}", "shunts"),
        (f"Data · {len(values)}", "data"),
        (f"Other equipment · {len(other_rows)}", "other"),
        (f"CIM model · {len(model_rows)} classes", "model"),
    ]
    tabs = [t for t in tabs if not t[0].endswith(" 0") and not t[0].endswith(" 0 classes")]

    for (_title, kind), tab in zip(tabs, st.tabs([t[0] for t in tabs])):
        with tab:
            if kind == "overview":
                st.session_state.setdefault("sem_picture", kinds[0])
                if st.session_state.sem_picture not in kinds:
                    st.session_state.sem_picture = kinds[0]
                shown = st.segmented_control(
                    "Picture", kinds, key="sem_picture", label_visibility="collapsed",
                    format_func={"units": "Units by energy source",
                                 "loads": "Loads by category",
                                 "model": "The CIM model"}.get,
                ) or kinds[0]
                c_fig, c_key = st.columns([0.68, 0.32], gap="large", vertical_alignment="top")
                c_fig.plotly_chart(_sem_view.figure(data, shown), width="stretch", theme=None,
                                   config={"displayModeBar": False})
                with c_key, st.container(border=True, key="sem_legend_card"):
                    st.markdown(
                        f"<div class='dq-head'><span class='dq-title'>{html.escape(_sem_view.KINDS[shown]['legend'])}</span></div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        "<br>".join(
                            f"<span class='sem-swatch' style='background:{c}'></span>{html.escape(v)}"
                            for v, c in _sem_view.legend(data, shown)
                        ),
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        "What the layer does with each class of the model the network came from: described, "
                        "read into other entries, the source tool's solution (checked against CONDUCTOR's), or kept "
                        "in the model only. Everything is kept. Click a ring to zoom in."
                        if shown == "model"
                        else "Voltage level › substation › element. Lighter shade: named or inferred, not stated. "
                             "Grey: unknown. Click a ring to zoom in."
                    )
                    ext = data.get("external_grids") or []
                    if ext:
                        st.divider()
                        st.markdown("<div class='sem-label'>External grid</div>", unsafe_allow_html=True)
                        for e in ext:
                            over = (
                                "over " + ", ".join(_sem_view.short_label(b) for b in e["branches"])
                                if e["branches"]
                                else "no outgoing branch"
                            )
                            st.caption(f"**{e['bus']}** ({e['substation']}) · {over}")
            elif kind in ("units", "loads"):
                rows = units if kind == "units" else loads
                n_unknown = sum(r["value"] == "unknown" for r in rows)
                what = "source" if kind == "units" else "category"
                _render_plain_table(
                    f"semantics_{kind}", "",
                    (f"{n_unknown} with no stated {what} (the network does not say) — set one where you know "
                     "it. " if n_unknown else "") + "Your setting overrides what the network or a name says.",
                    _sem_view.UNIT_COLUMNS if kind == "units" else _sem_view.LOAD_COLUMNS, rows,
                    lambda name, kind=kind: st.session_state.update(_sem_editing=(kind, name)),
                    mark="declared", flag="declared",
                    widths=[1.1, 1.0, 0.8, 0.8, 1.9] if kind == "units" else [1.1, 1.0, 0.9, 0.8, 1.6, 0.7])
                if has_declared and st.button(
                    "Forget declared facts", key=f"sem_reset_{kind}", icon=":material/restart_alt:"
                ):
                    _api_request("post", "/api/network/declare", {"reset": True}, error_key="_sem_error")
                    st.rerun()
            elif kind == "model":
                _render_cim_model(model_rows)
            elif kind == "around":
                _render_around(data)
            else:
                table = {"lines": lines, "trafos": trafos, "buses": buses, "switches": switches,
                         "feeders": feeders, "shunts": shunts, "data": values, "other": other_rows}[kind]
                st.caption({"lines": "Each line's ends, voltage and rating, as the network states them (a "
                                     "rating in MVA needs a voltage: unknown in a per-unit case).",
                            "trafos": "Each transformer's high- and low-voltage ends and rated power.",
                            "buses": "Each bus's nominal voltage, substation and feeder, with how each is known.",
                            "switches": "Each switch's class as the network types it, its normal state (as "
                                        "loaded) and its state now, and its role: a tie joins two feeders — "
                                        "closing it restores supply across them (not checked against flows).",
                            "feeders": "Each feeder, named after its first line, with what it supplies and the "
                                       "switches that tie it to others — inferred from the topology as switched "
                                       "now, only where the voltage level is radial.",
                            "shunts": "Each shunt compensator (LinearShuntCompensator): a capacitor injects "
                                      "reactive power, a reactor absorbs it; the size is at 1 p.u. voltage.",
                            "data": _sem_view.data_caption(data),
                            "other": "Equipment the layer has no kind of its own for — three-winding "
                                     "transformers, equivalents of networks outside the model, DC lines, motors — "
                                     "and the model's equipment pandapower's converter has no place for, which "
                                     "the studies do not see."}[kind])
                st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch",
                             height=min(420, 38 + 35 * len(table)))
    editing = st.session_state.pop("_sem_editing", None)
    if editing:
        kind, name = editing
        row = next((r for r in (units if kind == "units" else loads) if r["unit"] == name), None)
        if row is not None:
            _set_fact_dialog(kind, row)


def _render_around(data: dict) -> None:
    """One element and everything it is connected to — where it sits, how it is
    supplied, what would lose supply without it: what the agent reads with
    describe_network(about="around")."""
    from urllib.parse import urlencode
    choices = _sem_view.around_choices(data)
    with st.container(key="sem_around_picker"):
        picked = st.selectbox("Inspect element", [c[0] for c in choices], index=None, key="sem_around",
                              placeholder="Choose a substation, bus, line, transformer, unit or load…",
                              label_visibility="collapsed")
    if not picked:
        st.caption("See what an element is connected to, how it is supplied, and what would lose supply without it.")
        return
    name = dict(choices)[picked]
    result = _api_request("get", "/api/network/semantics?" + urlencode({"about": "around", "element": name}),
                          error_key="_sem_error")
    if result is None:
        st.warning(st.session_state.pop("_sem_error", "Could not look around it."))
        return
    cards = _sem_view.around_cards(result)
    with st.container(key="sem_around_cards"):
        for col, (title, lines) in zip(st.columns(len(cards)), cards):
            col.markdown(f"<div class='sem-label'>{html.escape(title)}</div>", unsafe_allow_html=True)
            col.markdown("\n\n".join(lines))


@st.dialog("Set what it is", width="small")
def _set_fact_dialog(kind: str, row: dict) -> None:
    """A unit's source or a load's category, as the operator knows it; Forget
    goes back to what the network (or the element's name) says."""
    is_unit = kind == "units"
    what = "Energy source" if is_unit else "Demand category"
    st.markdown(f"**{html.escape(row['unit'])}** · {html.escape(row['cells'][1])}")
    now = ("not stated by the network" if row["value"] == "unknown" else
           f"{row['cells'][2]} — {row['cells'][3].lower()}" + (f" ({row['cells'][4]})" if row["cells"][4] else ""))
    st.caption(f"Now: {now}.")
    options = list(_sem_view.SETTABLE if is_unit else _sem_view.SETTABLE_CATEGORIES)
    choice = st.selectbox(what, options, index=options.index(row["value"]) if row["value"] in options else None,
                          format_func=_sem_view.label, placeholder="Choose one", key=f"dlg_fact_{kind}_{row['unit']}")
    error = st.session_state.pop("_sem_error", None)
    if error:
        st.warning(error)

    def send(value: str) -> None:
        body = ({"units": [{"unit": row["unit"], "source": value}]} if is_unit else
                {"loads": [{"load": row["unit"], "category": value}]})
        if _api_request("post", "/api/network/declare", body, error_key="_sem_error") is not None:
            st.rerun()
        st.rerun(scope="fragment")

    c_apply, c_forget, c_cancel = st.columns(3)
    if c_apply.button("Apply", type="primary", disabled=choice is None or (choice == row["value"] and row["declared"]),
                      width="stretch", key="sem_apply"):
        send(choice)
    if c_forget.button("Forget", disabled=not row["declared"], width="stretch", key="sem_forget",
                       help="Back to what the network (or the element's name) says."):
        send("unknown")
    if c_cancel.button("Cancel", width="stretch", key="sem_cancel"):
        st.rerun()


def _render_names() -> None:
    """Rename buses, lines, transformers, loads and units — every result uses
    the new names from the next study on; measurements stay matched."""
    data = _api_request("get", "/api/names", error_key="_names_error")
    error = st.session_state.pop("_names_error", None)
    if error:
        st.warning(error)
    if data is None:
        st.caption("Could not read the element names from the backend.")
        return
    renamed = data.get("renamed") or []
    st.markdown(
        "<div class='conductor-pane-desc'>Rename elements to match your team's labels. "
        "Applied from the next study on and kept across restarts.</div>",
        unsafe_allow_html=True,
    )
    elements = data.get("elements") or {}
    kinds = [k for k in _sys_table.NAME_KINDS if elements.get(k)]
    if not kinds:
        st.caption("Nothing to name.")
        return
    rows_by_kind = {k: _sys_table.name_rows(k, elements[k]) for k in kinds}
    tabs = st.tabs([f"{_sys_table.NAME_KINDS[k]} · {len(rows_by_kind[k])}"
                    + (f" · {sum(r['renamed'] for r in rows_by_kind[k])} renamed"
                       if any(r["renamed"] for r in rows_by_kind[k]) else "") for k in kinds])
    for kind, tab in zip(kinds, tabs):
        with tab:
            _render_plain_table(f"names_{kind}", "", "", _sys_table.NAME_COLUMNS[kind], rows_by_kind[kind],
                                lambda idx, kind=kind: st.session_state.update(_name_editing=(kind, idx)),
                                mark="renamed", flag="renamed", ident="index")
    if st.button("Restore every name", key="names_reset", disabled=not renamed):
        _api_request("post", "/api/names", {"reset": True}, error_key="_names_error")
        st.rerun()
    editing = st.session_state.pop("_name_editing", None)
    if editing:
        kind, idx = editing
        row = next((r for r in rows_by_kind.get(kind, []) if r["index"] == idx), None)
        if row is not None:
            _edit_name_dialog(kind, row)


@st.dialog("Rename", width="small")
def _edit_name_dialog(kind: str, row: dict) -> None:
    """One element's name; empty (or Restore) gives back the name it was loaded with."""
    st.markdown(f"**{html.escape(row['shown'])}**")
    st.caption(f"{_sys_table.NAME_SINGULAR[kind]} {row['index']}" + (" · renamed" if row["renamed"] else ""))
    new = st.text_input("Name", value=row["name"], max_chars=64, key=f"dlg_name_{kind}_{row['index']}",
                        placeholder="the name it was loaded with").strip()
    error = st.session_state.pop("_names_error", None)
    if error:
        st.warning(error)
    c_apply, c_restore, c_cancel = st.columns(3)
    if c_apply.button("Apply", type="primary", disabled=new == row["name"], width="stretch", key="name_apply"):
        body = {"changes": [{"element_type": kind, "element": row["index"], "name": new}]}
        if _api_request("post", "/api/names", body, error_key="_names_error") is not None:
            st.rerun()
        st.rerun(scope="fragment")
    if c_restore.button("Restore", disabled=not row["renamed"], width="stretch", key="name_restore",
                        help="Back to the name it was loaded with."):
        body = {"changes": [{"element_type": kind, "element": row["index"], "name": ""}]}
        if _api_request("post", "/api/names", body, error_key="_names_error") is not None:
            st.rerun()
        st.rerun(scope="fragment")
    if c_cancel.button("Cancel", width="stretch", key="name_cancel"):
        st.rerun()


def _render_model_assumptions(assumptions: dict) -> None:
    """The assumptions every study is built on: unit models, costs, and load reactive power."""
    st.markdown(
        "<div class='conductor-pane-desc'>Assumptions applied to every study beyond the loaded data. "
        "Changes take effect on the next study — nothing needs to be regenerated.</div>",
        unsafe_allow_html=True,
    )
    t_gen, t_costs, t_pf = st.tabs(
        ["Generators", "Costs", "Load power factor"],
        key="assumptions_tabs",
    )
    with t_gen:
        _render_generator_models()
    with t_costs:
        _render_unit_costs()
    with t_pf:
        _render_load_pf(assumptions)


def _open_assumptions(tab: str = "Generators") -> None:
    st.session_state.system_pane = "assumptions"
    st.session_state.assumptions_tabs = tab


def _open_cim_layer() -> None:
    st.session_state.system_pane = "semantics"


def _toggle_nominal() -> None:
    st.session_state.op_nominal = not st.session_state.get("op_nominal", False)


def _render_system_header(payload: dict, assumptions: dict) -> None:
    """Compact one-row header: network summary on the left, Assumptions popover on the right."""
    counts = payload.get("counts") or {}
    parts = [f"{counts.get(k, '—')} {label}" for k, label in (
        ("buses", "buses"), ("lines", "lines"), ("trafos", "transformers"),
        ("loads", "loads"), ("generators", "units"))]
    if counts.get("storage"):
        parts.append(f"{counts['storage']} storage unit{'s' if counts['storage'] != 1 else ''}")
    levels = payload.get("voltage_levels") or []
    if len(levels) == 1 and (counts.get("buses") or 0) > 1:
        volts = ("per-unit case (every bus at 1 kV)" if abs(levels[0] - 1.0) < 1e-9
                 else f"every bus at {levels[0]:g} kV")
    else:
        volts = ", ".join(f"{v:g} kV" for v in levels) or "unknown voltage levels"

    pf = assumptions.get("load_power_factor") or {}
    pf_changed = pf.get("source") not in (None, "default")
    n_changed = len(assumptions.get("generator_model") or {})
    n_costs = len(assumptions.get("unit_costs") or {})
    layer = assumptions.get("cim_layer") or {}
    timeline = _tl.Timeline.from_payload(_fetch_timeline())
    nominal_on = bool(st.session_state.get("op_nominal")) and timeline.nominal_available
    n_active = (
        int(pf_changed)
        + int(bool(n_changed))
        + int(bool(n_costs))
        + int(bool(layer.get("declared")))
        + int(nominal_on)
    )

    with st.container(key="sys_header_row"):
        c_title, c_pop = st.columns([0.80, 0.20], vertical_alignment="center")
        with c_title, st.container(horizontal=True, vertical_alignment="center", gap="small", key="sys_title_line"):
            st.markdown(f"**{html.escape(str(payload.get('name', 'Network')))}** · " + " · ".join(parts), width="content")
            st.caption(volts, width="content")
        with c_pop:
            pop_key = "sys_assump_pop_active" if n_active else "sys_assump_pop"
            pop_label = f"Assumptions · {n_active} active" if n_active else "Assumptions"
            with st.container(horizontal=True, horizontal_alignment="right", key=pop_key):
                with st.popover(pop_label, icon=":material/tune:", width="content"):
                    with st.container(key="sys_chips"):
                        q_measured = (
                            (assumptions.get("reactive_measured") or {}).get("measurements") or {}
                        ).get("consumption")
                        if pf and q_measured:
                            st.button(
                                f"Loads Q measured · pf {pf['value']:.2f} for gaps",
                                key="chip_pf",
                                icon=":material/electric_bolt:",
                                type="primary" if pf_changed else "secondary",
                                width="stretch",
                                help="The data carry reactive demand; the power factor fills only missing values — "
                                     "open Load power factor",
                                on_click=_open_assumptions,
                                args=("Load power factor",),
                            )
                        elif pf:
                            st.button(
                                f"Loads pf {pf['value']:.2f}" + (" · changed" if pf_changed else ""),
                                key="chip_pf",
                                icon=":material/electric_bolt:",
                                type="primary" if pf_changed else "secondary",
                                width="stretch",
                                help="The power factor every study gives measured loads — open Load power factor",
                                on_click=_open_assumptions,
                                args=("Load power factor",),
                            )
                        st.button(
                            "Generators · " + (f"{n_changed} changed" if n_changed else "as loaded"),
                            key="chip_gen",
                            icon=":material/precision_manufacturing:",
                            type="primary" if n_changed else "secondary",
                            width="stretch",
                            help="How each unit is modelled — open Generators",
                            on_click=_open_assumptions,
                            args=("Generators",),
                        )
                        st.button(
                            "Costs · " + (f"{n_costs} changed" if n_costs else "defaults"),
                            key="chip_costs",
                            icon=":material/payments:",
                            type="primary" if n_costs else "secondary",
                            width="stretch",
                            help="What each unit costs to produce and to redispatch — open Costs",
                            on_click=_open_assumptions,
                            args=("Costs",),
                        )
                        cim_parts = [f"{layer['declared']} declared"] if layer.get("declared") else []
                        if layer.get("units_unknown"):
                            cim_parts.append(
                                f"{layer['units_unknown']} unit{'s' if layer['units_unknown'] != 1 else ''} unknown"
                            )
                        st.button(
                            "CIM layer · " + (" · ".join(cim_parts) or "as loaded"),
                            key="chip_cim",
                            icon=":material/schema:",
                            type="primary" if layer.get("declared") else "secondary",
                            width="stretch",
                            help=(
                                "The facts you declared, and the units whose energy source the network does not state "
                                "(not treated as wind or solar until you declare them). Click to open the CIM layer."
                            ),
                            on_click=_open_cim_layer,
                        )
                        st.button(
                            "Nominal point · " + ("on" if nominal_on else "off"),
                            key="chip_nominal",
                            icon=":material/push_pin:",
                            type="primary" if nominal_on else "secondary",
                            width="stretch",
                            disabled=not timeline.nominal_available,
                            help=(
                                "Studies use the network's own operating point instead of a moment of the data — "
                                "click to switch (also in the sidebar)."
                                if timeline.nominal_available
                                else f"Not available for this network. {timeline.nominal_reason}"
                            ),
                            on_click=_toggle_nominal,
                        )


def _render_generator_models() -> None:
    """How each unit of the loaded network is modelled — the operator's to
    change at any time (CONDUCTOR can too, when asked)."""
    data = _generators_request("get")
    error = st.session_state.pop("_gen_error", None)
    n_changed = len((data or {}).get("changed") or {})
    c_gen_h, c_gen_help = st.columns([0.82, 0.18], vertical_alignment="center")
    c_gen_h.markdown(
        "##### Generators — how each unit is modelled"
        + (f" · {n_changed} changed" if n_changed else "")
    )
    with c_gen_help, st.container(horizontal=True, horizontal_alignment="right", key="sem_top_actions_gen"):
        with st.popover("Column guide", icon=":material/help_outline:", width="content"):
            with st.container(key="guide_pop_gen"):
                blocks = "".join(
                    f"<div class='guide-item'>"
                    f"<div class='guide-term'>{html.escape(term)}</div>"
                    f"<div class='guide-def'>{html.escape(defn)}</div>"
                    f"<div class='guide-effect'>{html.escape(eff)}</div>"
                    f"</div>"
                    for term, defn, eff in _GENERATORS_GUIDE_ITEMS
                )
                st.markdown(blocks, unsafe_allow_html=True)
    with st.container(key="sys_generators"):
        if error:
            st.warning(error)
        if data is None:
            st.caption("Could not read the generators from the backend.")
            return
        if not data.get("editable"):
            st.caption(data.get("reason") or "Unit models cannot be changed for this network.")
        changed = data.get("changed") or {}
        units = {u["unit"]: u for u in data.get("units") or []}
        groups = _gen_table.rows(list(units.values()), changed)
        if not groups:
            st.caption("This network has no generating units besides the external grid.")
            return
        editable = bool(data.get("editable"))
        for group, group_rows in groups.items():
            _render_unit_table(group, group_rows, editable)
        c_rst, c_note = st.columns([0.24, 0.76], vertical_alignment="center")
        if c_rst.button("Reset all to as loaded", key="gen_reset", disabled=not changed):
            _generators_request("post", {"reset": True})
            st.rerun()
        c_note.caption("Applies from the next study on and kept across restarts; proposals are re-checked automatically.")
        editing = st.session_state.pop("_gen_editing", None)
        if editing in units:
            _edit_unit_dialog(units[editing])



@st.fragment
def _system_tab_fragment() -> None:
    _render_system_view()


