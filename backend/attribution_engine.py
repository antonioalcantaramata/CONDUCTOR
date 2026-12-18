#!/usr/bin/env python
# coding: utf-8
"""
attribution_engine.py — why a violation is happening, not just that it is.

The security engines report *which* elements violate their limits. An operator's
next question is always *what is driving it*, and answering that from a violation
table alone requires the reader to supply the causal story themselves. Where an
LLM narrates such a story it is plausible but ungrounded; this engine measures it.

Method
------
Numerical sensitivity on the validated power flow: perturb one injection, re-run
the power flow, and measure how far each violated quantity moved. That ratio is
the definition of the sensitivity, so the result is checkable against the same
solver that produced the violation — no separate analytical model to validate.
It reuses the deterministic kernel exactly as the probabilistic and scenario
tools do.

    S = d(quantity) / d(injection)      from a finite difference

What is reported
----------------
Sensitivities and the movement each source would need to clear the violation.
Both are unambiguous. Percentage "contribution shares" are deliberately NOT
reported: decomposing a bus voltage into per-source contributions requires
choosing a baseline (zero injection? a typical operating point?), different
baselines give different shares, and the number would be quoted far more
confidently than it deserves.

Limits
------
The linearisation is local. It explains the operating point in front of it and
supports small corrective movements; it does not extrapolate to large
counterfactuals. The external grid is the slack and absorbs whatever imbalance
the others create, so it is reported as context rather than perturbed.
"""

from __future__ import annotations

import math

import numpy as np
import pandapower as pp
from pandapower.powerflow import LoadflowNotConverged
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from element_names import bus_display_name, line_display_name, trafo_display_name

# Perturbation sizes. Small enough that the linearisation holds, large enough to
# stay well clear of the power flow's own convergence tolerance.
DEFAULT_DELTA_MW = 0.1
DEFAULT_DELTA_MVAR = 0.1

# Sources smaller than this cannot meaningfully move anything; skipping them
# keeps the power-flow count down on networks with many tiny injections.
_MIN_SOURCE_MW = 0.01

# Voltage set-points (see `_setpoint_levers`): the step that measures each
# unit's sensitivity, how far inside the limit a new set-point aims (so a
# rounded set-point does not leave the bus on its edge), how many corrective
# re-solves the check may take, and how many units are checked per violation.
DEFAULT_DELTA_VM = 0.005
_SETPOINT_MARGIN = 0.001
_SETPOINT_TRIES = 3
_SETPOINT_CANDIDATES = 3
# Set-point moves are searched for the worst voltage violations only: the
# search costs up to 9 power flows each, and a network with dozens of buses
# over a too-tight band would otherwise spend hundreds.
_SETPOINT_VIOLATIONS = 5


def _safe_runpp(net) -> bool:
    try:
        pp.runpp(net, numba=False)
        return True
    except (LoadflowNotConverged, Exception):  # noqa: BLE001
        return False


def _element_name(net, table: str, idx: int, prefix: str) -> str:
    frame = getattr(net, table)
    if "name" in frame.columns:
        raw = frame.at[idx, "name"]
        if raw is not None and str(raw).strip():
            return str(raw).strip()
    return f"{prefix}_{idx}"


def _voltage_controlled_buses(net) -> dict[int, str]:
    """
    Buses whose voltage is held at a setpoint (PV generators and the slack).

    No injection elsewhere can move them, so a violation here has a sensitivity
    of zero for every source. That is correct physics but useless advice unless
    stated: the remedy is the controlling element's setpoint, not redispatch.
    """
    controlled: dict[int, str] = {}
    for table, prefix in (("gen", "Gen"), ("ext_grid", "ExtGrid")):
        frame = getattr(net, table, None)
        if frame is None or frame.empty or "bus" not in frame.columns:
            continue
        for idx in frame.index:
            if "in_service" in frame.columns and not bool(frame.at[idx, "in_service"]):
                continue
            controlled[int(frame.at[idx, "bus"])] = _element_name(net, table, idx, prefix)
    return controlled


def _collect_violations(net, vm_lower, vm_upper, max_line_loading_pct,
                        max_trafo_loading_pct) -> list[dict]:
    """Violated quantities in the base case, with their limits.

    Every record carries `violated: True` explicitly. It is redundant — this
    list contains nothing else — but a guard reading the payload cannot know
    that, and an engine that leaves its own verdict implicit forces every
    reader to re-derive it. Stating it is what lets a check catch a
    secure-sounding sentence written over a violating element.
    """
    found: list[dict] = []

    for idx, vm in net.res_bus["vm_pu"].items():
        if vm is None or vm != vm:  # NaN
            continue
        if vm > vm_upper:
            found.append({"element": bus_display_name(net, idx),
                          "kind": "bus", "index": int(idx), "quantity": "vm_pu",
                          "type": "overvoltage", "value": float(vm),
                          "limit": float(vm_upper), "violated": True})
        elif vm < vm_lower:
            found.append({"element": bus_display_name(net, idx),
                          "kind": "bus", "index": int(idx), "quantity": "vm_pu",
                          "type": "undervoltage", "value": float(vm),
                          "limit": float(vm_lower), "violated": True})

    for table, prefix, limit in (("line", "Line", max_line_loading_pct),
                                 ("trafo", "Trafo", max_trafo_loading_pct)):
        res = getattr(net, f"res_{table}", None)
        if res is None or res.empty or "loading_percent" not in res.columns:
            continue
        for idx, loading in res["loading_percent"].items():
            if loading is None or loading != loading:
                continue
            if loading > limit:
                # Named as the assessment names them, so one answer never calls
                # a line "Line_0" in one sentence and "Bus_0 -> Bus_1 [L0]" in the next.
                found.append({"element": (line_display_name if table == "line" else trafo_display_name)(net, idx),
                              "kind": table, "index": int(idx),
                              "quantity": "loading_percent", "type": "overload",
                              "value": float(loading), "limit": float(limit),
                              "violated": True})

    return found


def _collect_sources(net, top_n: int | None) -> list[dict]:
    """
    Injections whose movement could plausibly relieve a violation.

    Loads are included as diagnostic sources even though they are rarely
    controllable: knowing that a violation is driven by low demand rather than
    by a generator is the explanation an operator actually wants.
    """
    sources: list[dict] = []
    for table, prefix, controllable in (("sgen", "Sgen", True),
                                        ("gen", "Gen", True),
                                        ("load", "Load", False)):
        frame = getattr(net, table, None)
        if frame is None or frame.empty:
            continue
        for idx in frame.index:
            if "in_service" in frame.columns and not bool(frame.at[idx, "in_service"]):
                continue
            p = float(frame.at[idx, "p_mw"]) if "p_mw" in frame.columns else 0.0
            q = float(frame.at[idx, "q_mvar"]) if "q_mvar" in frame.columns else 0.0
            if abs(p) < _MIN_SOURCE_MW and abs(q) < _MIN_SOURCE_MW:
                continue
            sources.append({
                "source": _element_name(net, table, idx, prefix),
                "kind": table, "table": table, "index": int(idx),
                "controllable": controllable,
                "current_p_mw": round(p, 4), "current_q_mvar": round(q, 4),
                "bus": int(frame.at[idx, "bus"]) if "bus" in frame.columns else None,
            })

    sources.sort(key=lambda s: abs(s["current_p_mw"]), reverse=True)
    return sources[:top_n] if top_n else sources


def _measure(net, violations: list[dict]) -> list[float]:
    """Current value of each violated quantity, in violation order."""
    out = []
    for v in violations:
        if v["kind"] == "bus":
            out.append(float(net.res_bus.at[v["index"], "vm_pu"]))
        else:
            out.append(float(getattr(net, f"res_{v['kind']}").at[v["index"], "loading_percent"]))
    return out


def _relief_feasible(relief: float | None, current: float) -> bool | None:
    """
    Whether the source can actually make this movement.

    A finite-difference sensitivity extrapolates linearly and will happily
    report that a 3.5 MW generator should reduce by 6 MW. That is arithmetically
    consistent and operationally meaningless, so movements that would drive a
    source below zero are marked infeasible rather than left for the reader to
    catch.

    Returns False when provably impossible, True for a reduction the source can
    certainly make, and None for an increase whose headroom is not known here.
    """
    if relief is None:
        return None
    resulting = current + relief
    if resulting < 0:
        return False
    return True if relief <= 0 else None


def _relief_feasible_q(relief: float | None, current: float) -> bool | None:
    """
    Whether a source can make this *reactive* movement.

    The "cannot go below zero" rule of `_relief_feasible` is about active
    power. Reactive power is signed by nature — absorbing is as ordinary as
    injecting — so applying that rule to Q marked a −5 Mvar absorption against
    an overvoltage as impossible, withdrew it, and recommended a 13 MW
    curtailment instead.

    A movement that keeps |Q| within the magnitude the unit is already
    producing is within capability it has demonstrated: True. Anything larger
    depends on a capability not known here: None. Never provably impossible.
    """
    if relief is None:
        return None
    return True if abs(current + relief) <= abs(current) + 1e-9 else None


def _relief(value: float, limit: float, sensitivity: float) -> float | None:
    """
    Signed movement of this source that would bring the quantity to its limit,
    assuming linearity and that it acts alone. None when the source has no
    meaningful influence.
    """
    if sensitivity is None or abs(sensitivity) < 1e-9:
        return None
    return round((limit - value) / sensitivity, 4)



def _fmt(value: float, unit: str) -> str:
    return f"{abs(value):.2f} {unit}"


def _withdraw_infeasible(
    driver: dict, relief_key: str, flag_key: str, current_key: str, deliverable_key: str
) -> None:
    """Remove a movement the source provably cannot make, and say what it can.

    Observed live, and the reason this exists. The engine had already decided:
    `relief_mw_feasible` was ``False``, and `recommended_action` said no single
    source could clear the bus. The model read that sentence, took the raw
    ``relief_mw`` of -6.2415 from the driver beside it, and wrote "Reduce
    05 ALP Sgen by 6.24 MW" — about a 3.54 MW unit. Moving the decision into
    the engine was not enough while the ingredients stayed on the table.

    So the impossible figure is withdrawn rather than flagged, and replaced by
    the largest movement the source could actually contribute. Reporting only
    what cannot be done is what made an earlier version of the prompt rule go
    silent, so there is always a correct number left to quote.

    Only provably impossible movements are withdrawn. An unknown headroom
    (``None``) is left in place — the same severity split the parameter guards
    use: refuse the impossible, allow the merely unusual.

    The rule this implements is now stated once in `backend/withdrawal.py` and
    applied by other engines through it. This version stays local because its
    replacement carries a sign — a driver's deliverable contribution is a
    *reduction*, and dropping the sign here would produce the same class of
    error the withdrawal exists to prevent.
    """
    if driver.get(flag_key) is not False:
        return
    current = driver.get(current_key) or 0.0
    driver[relief_key] = None
    driver[deliverable_key] = round(-current, 4) if current > 0 else 0.0


def _reframe_uncontrollable(driver: dict) -> None:
    """A movement nobody can command is a sensitivity, not an action.

    Observed live. Every driver of an undervoltage was a load, each carrying
    `relief_mw: -12.411` and `relief_mw_feasible: True` — feasible in the
    arithmetic sense, since the demand is there to remove, and nothing in the
    payload distinguishing it from a generator redispatch. Read back as a
    recommendation it says "shed 12.4 MW of customer demand".

    The engine already knows: loads are collected as *diagnostic* sources,
    because a violation driven by low demand is the explanation an operator
    wants. That intent was in `_collect_sources` and in `_recommended_action`,
    which filters on `controllable` — but not in the driver rows themselves,
    which is where the model reads.

    So the figure moves rather than disappearing. `relief_mw` becomes
    `would_require_mw`: the same number, named as the counterfactual it is.
    Nothing is lost — the diagnosis needs that magnitude — and the field an
    answer would quote as an action no longer exists on this row.

    The feasibility flag goes too. Leaving `relief_mw_feasible: True` beside a
    withdrawn movement would tell a guard the action is available, which is
    the reverse of what this is for.
    """
    if driver.get("controllable") is not False:
        return
    for value_key, flag_key, target, deliverable_key in (
        ("relief_mw", "relief_mw_feasible", "would_require_mw", "max_deliverable_mw"),
        ("relief_mvar", "relief_mvar_feasible", "would_require_mvar", "max_deliverable_mvar"),
    ):
        if driver.get(value_key) is not None:
            driver[target] = driver[value_key]
        driver[value_key] = None
        driver[flag_key] = False
        # A deliverable capacity is a statement about a lever. If withdrawal
        # already wrote one — it runs first, and cannot see controllability —
        # it does not belong on a row nobody can act on.
        driver.pop(deliverable_key, None)
    driver["actionable"] = False


def _setpoint_units(net) -> list[dict]:
    """Units holding a voltage set-point the operator can move: the in-service
    `gen` rows. The external grid holds one too, but its voltage is set by the
    grid it connects to, not by this operator, so it is not offered as a lever."""
    units = []
    frame = getattr(net, "gen", None)
    if frame is None or frame.empty or "vm_pu" not in frame.columns:
        return units
    for idx in frame.index:
        if "in_service" in frame.columns and not bool(frame.at[idx, "in_service"]):
            continue
        units.append({"unit": _element_name(net, "gen", idx, "Gen"), "index": int(idx),
                      "setpoint": float(frame.at[idx, "vm_pu"]), "bus": int(frame.at[idx, "bus"])})
    return units


def _q_range(net, idx: int) -> tuple[float | None, float | None]:
    out = []
    for col in ("min_q_mvar", "max_q_mvar"):
        raw = net.gen.at[idx, col] if col in net.gen.columns else None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = float("nan")
        out.append(value if value == value else None)
    return out[0], out[1]


def _setpoint_levers(net, violation: dict, sensitivities: dict[int, float], units: list[dict],
                     before: set[str], vm_lower: float, vm_upper: float, limits: tuple) -> tuple[list[dict], int]:
    """Voltage set-point moves that clear one voltage violation, each checked
    by a full AC power flow rather than read off a sensitivity.

    A unit on voltage control has no reactive set-point to perturb, so the
    injection sensitivities never see its real lever: on the IEEE 30-bus demo
    every unit holds its voltage, and the only remedy offered for an
    undervoltage was a 193 MW increase of one unit. The set-point is what an
    operator moves.

    For the most sensitive units: the set-point that brings the bus just
    inside its limit (linear, then corrected by re-solving up to
    `_SETPOINT_TRIES` times), rounded to 0.001 p.u. away from the limit, then
    applied in a power flow that must show the violation cleared, the unit's
    own bus within the voltage band, its reactive output within its range, and
    no element outside its limits that was not before. Returns (levers, power
    flows used); the network is left as it was.
    """
    levers, flows = [], 0
    value, limit = violation["value"], violation["limit"]
    target = limit + (_SETPOINT_MARGIN if violation["type"] == "undervoltage" else -_SETPOINT_MARGIN)
    ranked = sorted((u for u in units if abs(sensitivities.get(u["index"], 0.0)) > 1e-6),
                    key=lambda u: -abs(sensitivities[u["index"]]))[:_SETPOINT_CANDIDATES]
    for unit in ranked:
        idx, now = unit["index"], unit["setpoint"]
        slope = sensitivities[idx]
        new, reached = now, value
        lever = {"unit": unit["unit"], "setpoint_now": round(now, 4),
                 "d_per_pu_setpoint": round(slope, 6)}
        try:
            for _ in range(_SETPOINT_TRIES):
                step = (target - reached) / slope
                raw = new + step
                new = (math.ceil(raw * 1000) if step > 0 else math.floor(raw * 1000)) / 1000
                net.gen.at[idx, "vm_pu"] = new
                flows += 1
                if not _safe_runpp(net):
                    reached = None
                    break
                reached = float(net.res_bus.at[violation["index"], "vm_pu"])
                if vm_lower <= reached <= vm_upper:
                    break
                moved = new - now
                if abs(moved) > 1e-9 and abs(reached - value) > 1e-9:
                    slope = (reached - value) / moved     # the secant: a better slope for the next try
            lever["setpoint_new"] = round(new, 4)
            if reached is None:
                lever.update(verified=False, reason="the power flow does not converge with this set-point")
            else:
                q = float(net.res_gen.at[idx, "q_mvar"])
                q_min, q_max = _q_range(net, idx)
                own = float(net.res_bus.at[unit["bus"], "vm_pu"])
                after = {v["element"] for v in _collect_violations(net, vm_lower, vm_upper, *limits)}
                new_violations = sorted(after - before)
                q_ok = None if q_min is None or q_max is None else q_min - 1e-6 <= q <= q_max + 1e-6
                lever["check"] = {"value_after": round(reached, 5), "q_mvar_after": round(q, 3),
                                  "q_range_mvar": [q_min, q_max], "new_violations": new_violations}
                cleared = vm_lower <= reached <= vm_upper
                in_band = vm_lower <= new <= vm_upper and vm_lower <= own <= vm_upper
                problems = ([] if cleared else [f"{violation['element']} stays at {reached:.3f} p.u."]) + \
                    ([] if in_band else [f"the set-point {new:.3f} p.u. is outside the voltage band"]) + \
                    ([] if q_ok is not False else [f"{unit['unit']} would need {q:.1f} Mvar, outside "
                                                     f"{q_min:g} to {q_max:g} Mvar"]) + \
                    ([f"it puts {', '.join(new_violations)} outside its limits"] if new_violations else [])
                lever["verified"] = not problems
                if problems:
                    lever["reason"] = "; ".join(problems)
                elif q_ok is None:
                    lever["note"] = f"{unit['unit']}'s reactive range is not known here."
        finally:
            net.gen.at[idx, "vm_pu"] = now
        levers.append(lever)
    levers.sort(key=lambda lv: (not lv.get("verified"), "note" in lv,
                                abs(lv.get("setpoint_new", lv["setpoint_now"]) - lv["setpoint_now"])))
    return levers, flows


def _setpoint_text(violation: dict, lever: dict) -> str:
    check = lever["check"]
    verb = "Raise" if lever["setpoint_new"] > lever["setpoint_now"] else "Lower"
    q_min, q_max = check["q_range_mvar"]
    q = (f"{lever['unit']} at {check['q_mvar_after']:.1f} Mvar (range {q_min:g} to {q_max:g})"
         if q_min is not None and q_max is not None else
         f"{lever['unit']} at {check['q_mvar_after']:.1f} Mvar (its reactive range is not known here)")
    # The element first: an answer quotes this verbatim, and a figure is read
    # as being about the element named before it.
    return (f"To clear {violation['element']}, {verb.lower()} the voltage set-point of {lever['unit']} from "
            f"{lever['setpoint_now']:.3f} to {lever['setpoint_new']:.3f} p.u. Checked by a power flow: "
            f"{violation['element']} at {check['value_after']:.3f} p.u., {q}, no new violation.")


def _recommended_action(violation: dict, drivers: list[dict], setpoint_levers: list[dict] | None = None) -> dict:
    """
    Resolve the corrective recommendation here, not in the language model.

    Deciding whether a movement is deliverable means reading a feasibility flag
    across every driver and branching correctly on all of them. A model asked to
    do that gets it mostly right, and "mostly" is the wrong reliability for a
    claim an operator may act on — in testing one infeasible movement was
    reported as feasible. The rule is deterministic, so it belongs in code, and
    the model's job reduces to quoting the sentence produced here.
    """
    if violation.get("voltage_controlled_by"):
        return {
            "kind": "setpoint",
            "text": (
                f"{violation['element']} is voltage-controlled by "
                f"{violation['voltage_controlled_by']}, which holds it at a "
                "setpoint. No redispatch elsewhere can move it — adjust that "
                "setpoint instead."
            ),
        }

    # A set-point move checked by a full power flow is preferred to any
    # movement read off a sensitivity: it costs no energy, and it is not an
    # extrapolation.
    checked = [lv for lv in setpoint_levers or [] if lv.get("verified")]
    if checked:
        lever = checked[0]
        return {"kind": "setpoint_change", "source": lever["unit"],
                "setpoint_now": lever["setpoint_now"], "setpoint_new": lever["setpoint_new"],
                "unit": "p.u.", "text": _setpoint_text(violation, lever)}

    controllable = [d for d in drivers if d["controllable"]]
    if not controllable:
        return {
            "kind": "no_controllable_source",
            "text": (
                f"No controllable source influences {violation['element']} "
                "measurably at this operating point."
            ),
        }

    # Candidate movements that the source can actually deliver, smallest first.
    options = []
    for d in controllable:
        for relief, feasible, unit, current in (
            (d["relief_mw"], d["relief_mw_feasible"], "MW", d["current_p_mw"]),
            (d["relief_mvar"], d["relief_mvar_feasible"], "MVAr", d["current_q_mvar"]),
        ):
            if relief is None or feasible is not True:
                continue
            options.append((abs(relief), d["source"], relief, unit, current))
    options.sort()

    if options:
        _, source, relief, unit, _ = options[0]
        verb = "Reduce" if relief < 0 else "Increase"
        return {
            "kind": "single_source",
            "source": source,
            "movement": round(relief, 4),
            "unit": unit,
            "text": (
                f"{verb} {source} by {_fmt(relief, unit)} to bring "
                f"{violation['element']} back to {violation['limit']}."
            ),
        }

    # Nothing is *certainly* deliverable. Two different situations, which used
    # to share one sentence: a movement whose headroom is simply not known here
    # (an increase), and one the source provably cannot make. The shared text
    # said the movement "exceeds its available 0.00 MVAr" in the first case
    # too — a claim about capacity nobody had measured.
    unknown, impossible = [], []
    for d in controllable:
        for relief, feasible, unit, current in (
            (d["relief_mw"], d["relief_mw_feasible"], "MW", d["current_p_mw"]),
            (d["relief_mvar"], d["relief_mvar_feasible"], "MVAr", d["current_q_mvar"]),
        ):
            if relief is None:
                continue
            bucket = unknown if feasible is None else impossible
            bucket.append((abs(relief), d["source"], relief, unit, current))
    if unknown:
        unknown.sort()
        _, source, relief, unit, _ = unknown[0]
        verb = "reduction" if relief < 0 else "increase"
        return {
            "kind": "headroom_unknown",
            "source": source,
            "movement": round(relief, 4),
            "unit": unit,
            "text": (
                f"No movement is certain to clear {violation['element']}. The "
                f"smallest single-source option is a {_fmt(relief, unit)} {verb} "
                f"of {source}, which works only if {source} has that headroom — "
                "not known here. Check its capability, or use several sources."
            ),
        }
    impossible.sort()
    _, source, relief, unit, current = impossible[0]
    return {
        "kind": "none_sufficient",
        "text": (
            f"No single source can clear {violation['element']}: the smallest "
            f"sufficient movement ({source}, {_fmt(relief, unit)}) exceeds its "
            f"available {_fmt(current, unit)}. This needs several sources acting "
            "together, or a different remedy."
        ),
    }


def _jacobian_sensitivities(
    net,
    violations: list[dict],
    sources: list[dict],
) -> dict[int, dict[int, dict]] | None:
    """Analytical AC sensitivity calculation via adjoint sparse solve on `net._ppc`.

    Computes d(vm_pu)/d(P,Q) and d(loading_percent)/d(P,Q) for every violated
    element and every source with a single sparse LU factorization of J^T and
    one triangular solve per violation — 0 extra AC power flows.

    Returns None (triggering finite-difference fallback) if `net._ppc` is
    unavailable, ZIP loads / distributed slack are active, or the Jacobian is
    singular.
    """
    from pandapower.pypower.bustypes import bustypes
    from pandapower.pypower.dSbus_dV import dSbus_dV

    ppc_root = getattr(net, "_ppc", None)
    lookups = getattr(net, "_pd2ppc_lookups", None)
    if not ppc_root or not lookups or "internal" not in ppc_root:
        return None
    opts = getattr(net, "_options", None) or {}
    if opts.get("distributed_slack") or opts.get("enforce_q_lims"):
        return None
    # Constant-current/impedance loads alter dS/dV relative to pure Ybus Jacobian; fall back to FD.
    if len(net.load):
        for col in ("const_z_percent", "const_i_percent"):
            if col in net.load.columns and (net.load[col].fillna(0.0).abs() > 1e-9).any():
                return None

    ppc = ppc_root["internal"]
    Ybus, Yf, Yt, V = ppc.get("Ybus"), ppc.get("Yf"), ppc.get("Yt"), ppc.get("V")
    if Ybus is None or Yf is None or Yt is None or V is None:
        return None

    try:
        base_mva = float(ppc["baseMVA"])
        ref, pv, pq = bustypes(ppc["bus"], ppc["gen"])
        pvpq = np.r_[pv, pq]
        npvpq, npq = len(pvpq), len(pq)
        if npvpq + npq == 0:
            return {i: {} for i in range(len(violations))}

        dS_dVm, dS_dVa = dSbus_dV(Ybus, V)
        J11 = dS_dVa[pvpq, :][:, pvpq].real
        J12 = dS_dVm[pvpq, :][:, pq].real
        J21 = dS_dVa[pq, :][:, pvpq].imag
        J22 = dS_dVm[pq, :][:, pq].imag
        J_T = sp.bmat([[J11, J12], [J21, J22]], format="csc").T.tocsc()
        lu_T = spla.splu(J_T)
    except Exception:  # noqa: BLE001
        return None

    pvpq_pos = {int(b): k for k, b in enumerate(pvpq)}
    pq_pos = {int(b): k for k, b in enumerate(pq)}

    bus_lookup = lookups.get("bus")
    if bus_lookup is None:
        return None
    ppc_bus_ids = ppc["bus"][:, 0].astype(int)
    ppc2int = {int(b): i for i, b in enumerate(ppc_bus_ids)}

    def pp_bus_to_int(pp_b: int) -> int | None:
        if pp_b < 0 or pp_b >= len(bus_lookup):
            return None
        return ppc2int.get(int(bus_lookup[pp_b]))

    # Branch mapping: pandapower table + idx -> internal ppc branch row index.
    branch_lookups = lookups.get("branch") or {}
    br_status = ppc_root["branch"][:, 10].astype(bool)
    br_cumsum = np.cumsum(br_status) - 1

    def pp_branch_to_int(kind: str, pp_idx: int) -> int | None:
        span = branch_lookups.get(kind)
        if span is None:
            return None
        f_br, _t_br = span
        df = getattr(net, kind)
        try:
            pos = int(df.index.get_loc(pp_idx))
        except (KeyError, TypeError, ValueError):
            return None
        br_ppc = f_br + pos
        if br_ppc < 0 or br_ppc >= len(br_status) or not br_status[br_ppc]:
            return None
        return int(br_cumsum[br_ppc])

    # Precompute source bus mapping, sign (+1 for gen/sgen, -1 for load), scaling, and whether Q applies.
    src_meta: list[tuple[int, int | None, float, bool, bool]] = []
    for s_i, source in enumerate(sources):
        frame = getattr(net, source["table"])
        idx = source["index"]
        b_pp = source.get("bus")
        b_int = pp_bus_to_int(int(b_pp)) if b_pp is not None else None
        sign = -1.0 if source["table"] == "load" else 1.0
        scale = 1.0
        if "scaling" in frame.columns:
            raw_sc = frame.at[idx, "scaling"]
            if raw_sc is not None and raw_sc == raw_sc:
                scale = float(raw_sc)
        has_p = "p_mw" in frame.columns
        has_q = "q_mvar" in frame.columns
        src_meta.append((s_i, b_int, sign * scale, has_p, has_q))

    If = Yf.dot(V)
    It = Yt.dot(V)
    V_abs = np.abs(V)
    V_unit = np.where(V_abs > 1e-12, V / np.where(V_abs > 1e-12, V_abs, 1.0), 0.0 + 0.0j)
    trafo_loading_mode = opts.get("trafo_loading", "current")

    sensitivities: dict[int, dict[int, dict]] = {i: {} for i in range(len(violations))}

    for v_i, v in enumerate(violations):
        grad = np.zeros(npvpq + npq, dtype=np.float64)
        kind = v["kind"]
        if kind == "bus":
            b_int = pp_bus_to_int(int(v["index"]))
            if b_int is None:
                return None
            if b_int in pq_pos:
                grad[npvpq + pq_pos[b_int]] = 1.0
            else:
                # PV or slack bus: zero sensitivity to all injections.
                for s_i, _b, _sc, has_p, has_q in src_meta:
                    entry = {}
                    if has_p:
                        entry["d_per_mw"] = 0.0
                    if has_q:
                        entry["d_per_mvar"] = 0.0
                    if entry:
                        sensitivities[v_i][s_i] = entry
                continue
        elif kind in ("line", "trafo"):
            int_br = pp_branch_to_int(kind, int(v["index"]))
            if int_br is None:
                return None
            load_pct = float(v["value"])
            if kind == "trafo" and trafo_loading_mode == "power":
                # |S_f| = |V_f * conj(I_f)|, |S_t| = |V_t * conj(I_t)|
                f_b = int(ppc["branch"][int_br, 0])
                t_b = int(ppc["branch"][int_br, 1])
                sf = V[f_b] * np.conj(If[int_br])
                st = V[t_b] * np.conj(It[int_br])
                if abs(sf) >= abs(st):
                    end_bus, row, I_val, S_val = f_b, Yf.getrow(int_br), If[int_br], sf
                else:
                    end_bus, row, I_val, S_val = t_b, Yt.getrow(int_br), It[int_br], st
                s_mag = abs(S_val)
                if s_mag < 1e-12:
                    return None
                c = load_pct / s_mag
                # dS/dx = dV_e/dx * conj(I) + V_e * conj(dI/dx)
                dI_dVa = 1j * row.data * V[row.indices]
                dI_dVm = row.data * V_unit[row.indices]
                dS_dVa = V[end_bus] * np.conj(dI_dVa)
                dS_dVm = V[end_bus] * np.conj(dI_dVm)
                for col, dsa, dsm in zip(row.indices, dS_dVa, dS_dVm):
                    col_i = int(col)
                    if col_i in pvpq_pos:
                        grad[pvpq_pos[col_i]] += c * float(np.real(np.conj(S_val) * dsa)) / s_mag
                    if col_i in pq_pos:
                        grad[npvpq + pq_pos[col_i]] += c * float(np.real(np.conj(S_val) * dsm)) / s_mag
                # Plus direct derivative of V[end_bus] * conj(I_val)
                dSe_dVa = 1j * V[end_bus] * np.conj(I_val)
                dSe_dVm = V_unit[end_bus] * np.conj(I_val)
                if end_bus in pvpq_pos:
                    grad[pvpq_pos[end_bus]] += c * float(np.real(np.conj(S_val) * dSe_dVa)) / s_mag
                if end_bus in pq_pos:
                    grad[npvpq + pq_pos[end_bus]] += c * float(np.real(np.conj(S_val) * dSe_dVm)) / s_mag
            else:
                i_f, i_t = If[int_br], It[int_br]
                if abs(i_f) >= abs(i_t):
                    row, I_val = Yf.getrow(int_br), i_f
                else:
                    row, I_val = Yt.getrow(int_br), i_t
                i_mag = abs(I_val)
                if i_mag < 1e-12:
                    return None
                c = load_pct / i_mag
                dI_dVa = 1j * row.data * V[row.indices]
                dI_dVm = row.data * V_unit[row.indices]
                dmag_dVa = c * np.real(np.conj(I_val) * dI_dVa) / i_mag
                dmag_dVm = c * np.real(np.conj(I_val) * dI_dVm) / i_mag
                for col, dv_a, dv_m in zip(row.indices, dmag_dVa, dmag_dVm):
                    col_i = int(col)
                    if col_i in pvpq_pos:
                        grad[pvpq_pos[col_i]] += float(dv_a)
                    if col_i in pq_pos:
                        grad[npvpq + pq_pos[col_i]] += float(dv_m)
        else:
            return None

        try:
            adj = lu_T.solve(grad) / base_mva
        except Exception:  # noqa: BLE001
            return None

        if not np.all(np.isfinite(adj)):
            return None

        for s_i, b_int, factor, has_p, has_q in src_meta:
            entry = {}
            if has_p:
                dp = float(adj[pvpq_pos[b_int]]) * factor if (b_int is not None and b_int in pvpq_pos) else 0.0
                entry["d_per_mw"] = dp
            if has_q:
                dq = float(adj[npvpq + pq_pos[b_int]]) * factor if (b_int is not None and b_int in pq_pos) else 0.0
                entry["d_per_mvar"] = dq
            if entry:
                sensitivities[v_i][s_i] = entry

    return sensitivities


def attribute_violations(
    net,
    timestamp: str,
    vm_lower: float = 0.95,
    vm_upper: float = 1.05,
    max_line_loading_pct: float = 90.0,
    max_trafo_loading_pct: float = 90.0,
    delta_mw: float = DEFAULT_DELTA_MW,
    delta_mvar: float = DEFAULT_DELTA_MVAR,
    top_n_sources: int | None = 20,
    top_n_drivers: int = 5,
    min_controllable: int = 2,
    use_jacobian: bool = True,
) -> dict:
    """
    Rank the injections driving each violated element at one operating point.

    Uses analytical AC Jacobian adjoint sensitivities from the converged base
    power flow (`net._ppc`) when available (0 extra AC power flows for injection
    sensitivities), falling back automatically to finite-difference perturbation
    when needed. Setpoint levers are always verified by full AC power flows.

    Returns a structured result; never raises on non-convergence, which is
    reported in the payload instead so the agent can explain it.
    """
    if not _safe_runpp(net):
        return {"timestamp": timestamp, "converged": False, "violations": [],
                "error": "Base power flow did not converge; attribution is undefined."}

    violations = _collect_violations(net, vm_lower, vm_upper,
                                     max_line_loading_pct, max_trafo_loading_pct)
    if not violations:
        return {"timestamp": timestamp, "converged": True, "violations": [],
                "n_sources_tested": 0, "n_power_flows": 1,
                "message": "No violations at this operating point; nothing to attribute."}

    base_values = _measure(net, violations)
    sources = _collect_sources(net, top_n_sources)
    controlled = _voltage_controlled_buses(net)

    # sensitivities[violation_index][source_index] = (d_per_mw, d_per_mvar)
    non_converged: list[str] = []
    power_flows = 1
    used_jacobian = False

    sensitivities = _jacobian_sensitivities(net, violations, sources) if use_jacobian else None
    if sensitivities is not None:
        used_jacobian = True
    else:
        sensitivities = {i: {} for i in range(len(violations))}
        for s_i, source in enumerate(sources):
            frame = getattr(net, source["table"])
            idx = source["index"]

            for column, delta, key in (("p_mw", delta_mw, "d_per_mw"),
                                       ("q_mvar", delta_mvar, "d_per_mvar")):
                if column not in frame.columns:
                    continue
                original = frame.at[idx, column]
                frame.at[idx, column] = original + delta
                ok = _safe_runpp(net)
                power_flows += 1

                if ok:
                    moved = _measure(net, violations)
                    for v_i, (before, after) in enumerate(zip(base_values, moved)):
                        sensitivities[v_i].setdefault(s_i, {})[key] = (after - before) / delta
                elif source["source"] not in non_converged:
                    non_converged.append(source["source"])

                frame.at[idx, column] = original

        # Restore the base solution after finite-difference perturbations.
        _safe_runpp(net)
        power_flows += 1

    # Each voltage-controlling unit's set-point, for the voltage violations:
    # setpoint_sens[violation_index][gen index] = d(vm) / d(set-point).
    units = _setpoint_units(net)
    setpoint_flows = 0
    voltage_violations = sorted((i for i, v in enumerate(violations) if v["kind"] == "bus"),
                                key=lambda i: -abs(violations[i]["value"] - violations[i]["limit"]))
    voltage_violations = voltage_violations[:_SETPOINT_VIOLATIONS]
    setpoint_sens: dict[int, dict[int, float]] = {i: {} for i in voltage_violations}
    if voltage_violations:
        for unit in units:
            idx = unit["index"]
            net.gen.at[idx, "vm_pu"] = unit["setpoint"] + DEFAULT_DELTA_VM
            ok = _safe_runpp(net)
            setpoint_flows += 1
            if ok:
                moved = _measure(net, violations)
                for v_i in voltage_violations:
                    setpoint_sens[v_i][idx] = (moved[v_i] - base_values[v_i]) / DEFAULT_DELTA_VM
            net.gen.at[idx, "vm_pu"] = unit["setpoint"]
        if units:
            _safe_runpp(net)
            setpoint_flows += 1

    before = {v["element"] for v in violations}

    reported = []
    for v_i, violation in enumerate(violations):
        drivers = []
        for s_i, source in enumerate(sources):
            sens = sensitivities[v_i].get(s_i)
            if not sens:
                continue
            d_mw = sens.get("d_per_mw")
            d_mvar = sens.get("d_per_mvar")
            influence = max(abs(d_mw or 0.0), abs(d_mvar or 0.0))
            if influence < 1e-9:
                continue
            drivers.append({
                "source": source["source"],
                "kind": source["kind"],
                "controllable": source["controllable"],
                "current_p_mw": source["current_p_mw"],
                "current_q_mvar": source["current_q_mvar"],
                "d_per_mw": round(d_mw, 6) if d_mw is not None else None,
                "d_per_mvar": round(d_mvar, 6) if d_mvar is not None else None,
                "relief_mw": _relief(violation["value"], violation["limit"], d_mw),
                "relief_mvar": _relief(violation["value"], violation["limit"], d_mvar),
                "_influence": influence,
            })
            drivers[-1]["relief_mw_feasible"] = _relief_feasible(
                drivers[-1]["relief_mw"], source["current_p_mw"])
            drivers[-1]["relief_mvar_feasible"] = _relief_feasible_q(
                drivers[-1]["relief_mvar"], source["current_q_mvar"])

        drivers.sort(key=lambda d: d["_influence"], reverse=True)

        # Rank by influence, but never return a list an operator cannot act on.
        # The largest driver is often a load, which explains the regime without
        # offering a lever; the controllable sources that do offer one can sit
        # well down the ranking. Both belong in the answer.
        selected = drivers[:top_n_drivers]
        if not any(d["controllable"] for d in selected):
            extra = [d for d in drivers[top_n_drivers:] if d["controllable"]]
            selected = selected + extra[:min_controllable]

        for d in drivers:
            d.pop("_influence", None)
        drivers = selected

        entry = {
            **violation,
            "margin": round(violation["value"] - violation["limit"], 6),
            "drivers": drivers,
        }
        controller = controlled.get(violation["index"]) if violation["kind"] == "bus" else None
        if controller:
            entry["voltage_controlled_by"] = controller
            entry["explanation"] = (
                f"This bus is voltage-controlled by {controller}, which holds it "
                "at a setpoint. No injection elsewhere can move it, so the "
                "sensitivities are zero by construction — the remedy is the "
                f"setpoint of {controller}, not redispatch of other units."
            )
        levers = []
        if v_i in setpoint_sens and not controller:
            levers, used = _setpoint_levers(net, violation, setpoint_sens[v_i], units, before, vm_lower,
                                            vm_upper, (max_line_loading_pct, max_trafo_loading_pct))
            setpoint_flows += used
            entry["setpoint_levers"] = levers
        # Resolved first: the recommendation needs the raw reliefs to report
        # how far short the best single source falls.
        entry["recommended_action"] = _recommended_action(entry, drivers, levers)

        for d in drivers:
            # Order matters. Withdrawal reports the most a source *could*
            # deliver, which is a statement about a lever; for a driver nobody
            # can command there is no lever, and running it after reframing
            # would attach a deliverable capacity to a load. Reframing runs
            # second and takes over the rows it applies to.
            _withdraw_infeasible(d, "relief_mw", "relief_mw_feasible",
                                 "current_p_mw", "max_deliverable_mw")
            _withdraw_infeasible(d, "relief_mvar", "relief_mvar_feasible",
                                 "current_q_mvar", "max_deliverable_mvar")
            _reframe_uncontrollable(d)

        reported.append(entry)

    if any("setpoint_levers" in e for e in reported):
        # The checks re-solved the network with trial set-points: solve it
        # again as it is, so the caller sees the unperturbed state.
        _safe_runpp(net)
        setpoint_flows += 1

    notes = [
        "Sensitivities are local finite differences; they support small "
        "corrective movements, not large counterfactuals.",
        "relief_mw / relief_mvar is the movement that would bring the element "
        "to its limit assuming the source acts alone. A movement the source "
        "provably cannot make is withdrawn (null) rather than reported; "
        "max_deliverable_mw / max_deliverable_mvar then gives the most it "
        "could contribute.",
        "A driver with `actionable: false` is uncontrollable — typically a "
        "load, included because it explains the regime. Its movement is "
        "reported as `would_require_mw` / `would_require_mvar`: a "
        "counterfactual that quantifies the driver, not an action anyone can "
        "take. Never present it as a recommendation; shedding demand is not "
        "corrective redispatch.",
        "Each violation carries a `recommended_action` resolved here from the "
        "feasibility of every candidate movement. Report that rather than "
        "assembling an action from the driver fields.",
        "The external grid is the slack and absorbs the resulting imbalance, so "
        "it is not perturbed.",
        "For a voltage violation, `setpoint_levers` gives the voltage set-point of each of the most "
        "sensitive units that would clear it, checked by a full power flow (the violation cleared, the "
        "unit's bus within the band, its reactive output within its range, no new violation): "
        "`verified` says whether every check passed. A verified set-point change is the recommended "
        "action when one exists.",
    ]
    if non_converged:
        notes.append(
            "Power flow did not converge while perturbing: "
            + ", ".join(non_converged) + ". The sensitivity that failed (to active or reactive power) "
            "is missing for those sources; one that converged is kept."
        )

    return {
        "timestamp": timestamp,
        "converged": True,
        "method": (
            "analytical AC Jacobian adjoint sensitivities of the validated power flow"
            if used_jacobian else "numerical perturbation of the validated power flow"
        ),
        "delta_mw": delta_mw,
        "delta_mvar": delta_mvar,
        "n_sources_tested": len(sources),
        "n_power_flows": power_flows + setpoint_flows,
        # Of those, the ones spent on voltage set-points (measuring each unit's
        # sensitivity and checking each move).
        "n_setpoint_power_flows": setpoint_flows,
        "violations": reported,
        "notes": notes,
    }
