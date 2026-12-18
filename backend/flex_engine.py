#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ---------------------------------------------------------------------------------------
# Main Script 
# ---------------------------------------------------------------------------------------

# ===========================
# Import Required Libraries
# ===========================
#import re
import pandas as pd
import numpy as np
import math
from pyomo.environ import value, sin, cos
from pyomo.environ import ConcreteModel, Set, Var, Param, Constraint,Reals
from pyomo.environ import Objective, minimize, SolverFactory, NonNegativeReals
from pyomo.opt import TerminationCondition
import logging
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper: extract Pg_max from the network object (T1)
# ---------------------------------------------------------------------------
def _neutral_tap(net, trafo_idx) -> int:
    """A transformer's neutral tap as an integer key; 0 when unset.

    `pn.case14()` (pandapower's own IEEE 14) leaves `tap_neutral` NaN on two
    transformers, and `int(nan)` failed every OPF on it. 0 is the
    rule `network_loader._build_ybus_entry` already applies when it builds the
    admittance database these keys index.
    """
    if "tap_neutral" not in net.trafo.columns:
        return 0
    value = net.trafo.at[trafo_idx, "tap_neutral"]
    return 0 if pd.isna(value) else int(value)


def _fix_slack_voltage(var, vm: float) -> None:
    """Fix the slack bus voltage at its measured value, inside its own bounds.

    The slack voltage carries the OPF's voltage band like every bus. A slack
    measured outside that band (1.06 p.u. against a 1.05 ceiling, common on
    IEEE cases) made Pyomo refuse the fixed variable as trivially infeasible
    in both folds, which reached the operator as a bare HTTP 500. The slack is
    not a decision variable, so its bounds are widened to admit the setpoint.
    """
    if var.lb is not None and vm < var.lb:
        var.setlb(vm)
    if var.ub is not None and vm > var.ub:
        var.setub(vm)
    var.fix(vm)


def _best_sentence(overload: dict) -> str:
    """'At best, ...': the least the worst branch can be brought to."""
    best = overload.get("best_achievable_pct_of_rating")
    if best is None:
        return ""
    return (f" At best, local flexibility brings {overload['branch']} to {best:.0f} % of its "
            f"rating (allowed {overload['allowed_pct_of_rating']:.0f} %).")


def diagnose_infeasible(model, branch_label=None) -> dict | None:
    """Why a flexibility OPF has no solution, in an operator's terms.

    The grid-connection (slack) voltage is fixed at its measured value on
    purpose — local flexibility cannot set the transmission voltage — and a
    failed solve used to say only "Infeasible.". One re-solve with that voltage
    free inside its bounds (the OPF band) tells the two cases apart:

      - solvable: local resources fall short at the measured voltage; the
        voltage the connection would need is reported, with the reactive
        sources that are at their limits there. Raising it is a transmission
        operator's or a substation tap changer's action, not local flexibility;
      - still infeasible: a second re-solve, voltage fixed again, lifts the
        branch-current limits. If that solves, line loading is the binding
        limit — losing the main import line pushes the import onto what is
        left, which no voltage can fix — and the branches that would be
        overloaded are named (`branch_label(i, j)` gives their names);
      - neither: a last re-solve lifts the external-grid exchange limits. If
        that solves, the moment needs more import (or export) than the
        connection allows, and the exchange it needs is reported.

    Reported, never applied: the caller's result stays infeasible. The model
    is restored afterwards. Returns None when the model has no single fixed
    slack voltage or the re-solve itself fails.
    """
    from pyomo.environ import SolverFactory

    fixed = [b for b in model.V if model.V[b].fixed]
    if len(fixed) != 1:
        return None
    var = model.V[fixed[0]]
    measured, lb, ub = float(var.value), var.lb, var.ub
    band = [round(float(lb), 4) if lb is not None else None,
            round(float(ub), 4) if ub is not None else None]
    var.unfix()
    # The smallest move of the connection voltage that works, not wherever the
    # solver happens to land: the dispatch objective does not price it.
    original = next(iter(model.component_objects(Objective, active=True)))
    original.deactivate()
    model._diagnosis_obj = Objective(expr=1e3 * (var - measured) ** 2 + original.expr, sense=minimize)
    _restart(model)
    try:
        res = SolverFactory("ipopt").solve(model, tee=False, load_solutions=False)
        solvable = res.solver.termination_condition == TerminationCondition.optimal
        at_limit = []
        needed = None
        if solvable:
            model.solutions.load_from(res)
            needed = round(float(value(var)), 4)
            cond = set(getattr(model, "CondSet", []) or [])
            for g in model.G:
                q = float(value(model.Qg_new[g]))
                if g in cond and q >= float(value(model.Qg_cond_max[g])) - 1e-3:
                    at_limit.append({"name": g, "q_mvar": round(q, 2),
                                     "limit": f"max {float(value(model.Qg_cond_max[g])):.1f} Mvar"})
                elif g in cond and q <= float(value(model.Qg_cond_min[g])) + 1e-3:
                    at_limit.append({"name": g, "q_mvar": round(q, 2),
                                     "limit": f"min {float(value(model.Qg_cond_min[g])):.1f} Mvar"})
                elif g in set(model.PF_set):
                    p = float(value(model.Pg_new[g]))
                    if q * q >= float(value(model.tan_phi_sq)) * p * p - 1e-3 and abs(q) > 1e-3:
                        at_limit.append({"name": g, "q_mvar": round(q, 2),
                                         "limit": "power-factor limit"})
    except Exception:  # noqa: BLE001 — a diagnosis must never break the reply
        return None
    finally:
        var.fix(measured)
        model.del_component("_diagnosis_obj")
        original.activate()

    overloads = []
    thermal_solvable = combined_solvable = False
    exchange = []
    if not solvable:
        try:
            overloads, thermal_solvable = _thermal_check(model, branch_label)
            if not thermal_solvable:
                # Each lever alone failed; both together tells "needs both"
                # from "beyond either".
                overloads, combined_solvable = _thermal_check(model, branch_label, slack=var)
        except Exception:  # noqa: BLE001
            overloads, thermal_solvable, combined_solvable = [], False, False
    if not (solvable or thermal_solvable or combined_solvable):
        # Neither lever is the connection's own limit: the import (or export)
        # the moment needs may be more than it allows.
        try:
            exchange = _exchange_check(model)
        except Exception:  # noqa: BLE001
            exchange = []

    band_text = f"{band[0]:.2f}–{band[1]:.2f} p.u" if None not in band else "its bounds"
    if solvable:
        sources = ", ".join(f"{s['name']} ({s['q_mvar']:.1f} Mvar, {s['limit']})" for s in at_limit)
        explanation = (
            f"local flexibility cannot clear the violations with the grid-connection voltage "
            f"held at its measured {measured:.3f} p.u. A solution exists if that voltage is "
            f"raised to {needed:.3f} p.u. (within {band_text}.) — a transmission-operator or "
            f"substation tap-changer action, not local flexibility."
            + (f" Reactive sources at their limits there: {sources}." if sources else "")
        )
    elif thermal_solvable and overloads:
        listed = ", ".join(f"{o['branch']} ({o['loading_pct_of_rating']:.0f} % of its rating; "
                           f"allowed {o['allowed_pct_of_rating']:.0f} %)" for o in overloads[:4])
        explanation = (
            f"local flexibility cannot clear the violations, even with the grid-connection "
            f"voltage free within {band_text}. The binding limit is line loading: a dispatch "
            f"exists only if branch limits are lifted, and then {listed} "
            f"{'carries' if len(overloads) == 1 else 'carry'} more than allowed — redispatch of "
            f"local units cannot move enough power off {'it' if len(overloads) == 1 else 'them'}."
            + _best_sentence(overloads[0])
        )
    elif combined_solvable and overloads:
        listed = ", ".join(f"{o['branch']} ({o['loading_pct_of_rating']:.0f} % of its rating; "
                           f"allowed {o['allowed_pct_of_rating']:.0f} %)" for o in overloads[:4])
        explanation = (
            f"local flexibility cannot clear the violations by raising the grid-connection "
            f"voltage within {band_text} or by lifting branch limits alone; only both together "
            f"give a dispatch, with {listed} overloaded."
            + _best_sentence(overloads[0])
        )
    elif exchange:
        explanation = (
            "local flexibility cannot clear the violations within the external-grid exchange "
            "limits: a dispatch exists only if "
            + "; ".join(_exchange_sentence(x) for x in exchange)
            + ". Raising that limit is the transmission operator's decision, not local flexibility."
        )
    else:
        explanation = (
            f"local flexibility cannot clear the violations: neither raising the grid-connection "
            f"voltage within {band_text} nor lifting branch limits gives a dispatch, even both "
            f"together. The violations exceed what redispatch can reach within the voltage band."
        )
    return {
        "grid_voltage_fixed_pu": round(measured, 4),
        "voltage_band_pu": band,
        "solvable_with_grid_voltage_free": solvable,
        "grid_voltage_needed_pu": needed,
        "reactive_sources_at_limit": at_limit,
        "binding_limit": ("voltage_support" if solvable
                          else "branch_loading" if thermal_solvable and overloads
                          else "voltage_support_and_branch_loading" if combined_solvable and overloads
                          else "exchange_limit" if exchange
                          else "beyond_voltage_and_branch_levers"),
        "branch_overloads": overloads,
        **({"exchange_needed": exchange} if exchange else {}),
        "explanation": explanation,
    }


def _restart(model) -> None:
    """Put the variables back at the power-flow operating point.

    IPOPT is local: started from the point a failed solve stopped at, a
    re-solve can report "locally infeasible" for a problem that is not —
    lifting every branch limit at a 20 % current margin came back infeasible
    while the same hour solves outright at 30 %.
    """
    start = getattr(model, "_diagnosis_start", None)
    if not start:
        return
    for b in model.V:
        if not model.V[b].fixed and b in start["V"]:
            lb, ub = model.V[b].lb, model.V[b].ub
            v = start["V"][b]
            model.V[b].value = min(max(v, lb if lb is not None else v), ub if ub is not None else v)
    for b in model.theta:
        if not model.theta[b].fixed and b in start["theta"]:
            model.theta[b].value = start["theta"][b]
    for g in model.G:
        if not model.Pg_new[g].fixed and g in start["Pg"]:
            lb, ub = model.Pg_new[g].lb, model.Pg_new[g].ub
            p = start["Pg"][g]
            model.Pg_new[g].value = min(max(p, lb if lb is not None else p), ub if ub is not None else p)
        if not model.Qg_new[g].fixed and g in start["Qg"]:
            model.Qg_new[g].value = start["Qg"][g]


def _lowest_current(model, constraint, rating_sq) -> float | None:
    """The lowest current one branch can be brought to (% of rating), with the
    model as it stands — the dispatch objective swapped for that current, then
    restored. None if that solve fails."""
    from pyomo.environ import SolverFactory

    original = next(iter(model.component_objects(Objective, active=True)))
    original.deactivate()
    model._lowest_current_obj = Objective(expr=constraint.body, sense=minimize)
    _restart(model)
    try:
        res = SolverFactory("ipopt").solve(model, tee=False, load_solutions=False)
        if res.solver.termination_condition != TerminationCondition.optimal:
            return None
        model.solutions.load_from(res)
        return 100.0 * math.sqrt(max(float(value(constraint.body)), 0.0) / rating_sq)
    except Exception:  # noqa: BLE001
        return None
    finally:
        model.del_component("_lowest_current_obj")
        original.activate()


def _thermal_check(model, branch_label=None, slack=None) -> tuple[list[dict], bool]:
    """Re-solve with the branch-current limits lifted.

    The slack voltage stays fixed unless `slack` (its variable) is given, in
    which case it is freed inside its bounds for this solve. Returns the
    branches whose current would exceed their rating at that solution, worst
    first, and whether the re-solve found one at all. Limits and the slack
    voltage are restored afterwards.
    """
    from pyomo.environ import SolverFactory

    limits = [getattr(model, name) for name in ("branch_current_from_limit", "branch_current_to_limit")
              if hasattr(model, name)]
    if not limits:
        return [], False
    for c in limits:
        c.deactivate()
    fixed_at = float(slack.value) if slack is not None else None
    if slack is not None:
        slack.unfix()
    _restart(model)
    try:
        res = SolverFactory("ipopt").solve(model, tee=False, load_solutions=False)
        if res.solver.termination_condition != TerminationCondition.optimal:
            return [], False
        model.solutions.load_from(res)
        worst: dict = {}
        for c in limits:
            for (i, j) in c:
                rating_sq = None
                for a, b in ((i, j), (j, i)):
                    if (a, b) in model.I_from_max and float(value(model.Ibase_from_kA[a, b])):
                        rating_sq = (float(value(model.I_from_max[a, b])) / float(value(model.Ibase_from_kA[a, b]))) ** 2
                        break
                if not rating_sq:
                    continue
                current_sq = max(float(value(c[i, j].body)), 0.0)
                # The OPF's own bound (the rating shrunk by the current safety
                # margin), not the rating: that is what the solve had to meet.
                allowed_sq = float(value(c[i, j].upper)) if c[i, j].upper is not None else rating_sq
                if current_sq <= allowed_sq * (1 + 1e-4):
                    continue
                key = tuple(sorted((int(i), int(j))))
                pct = 100.0 * math.sqrt(current_sq / rating_sq)
                if pct > worst.get(key, (0.0,))[0]:
                    worst[key] = (pct, 100.0 * math.sqrt(allowed_sq / rating_sq), c[i, j], rating_sq)
        ranked = sorted(worst.items(), key=lambda kv: -kv[1][0])
        overloads = [
            {"branch": (branch_label(*key) if branch_label else f"Bus_{key[0]}–Bus_{key[1]}"),
             "loading_pct_of_rating": round(pct, 1),
             "allowed_pct_of_rating": round(allowed, 1)}
            for key, (pct, allowed, _c, _r) in ranked
        ]
        if ranked:
            # The loading above is where the least-redispatch solution lands,
            # not the least local flexibility can reach: minimise the worst
            # branch's current, the other limits still lifted.
            _, (_, _, worst_con, worst_rating_sq) = ranked[0]
            best = _lowest_current(model, worst_con, worst_rating_sq)
            if best is not None:
                overloads[0]["best_achievable_pct_of_rating"] = round(best, 1)
        return overloads, True
    finally:
        for c in limits:
            c.activate()
        if slack is not None:
            slack.fix(fixed_at)


def _exchange_check(model) -> list[dict]:
    """Re-solve with the external-grid exchange limits lifted.

    Returns, for each connection whose exchange at that solution is outside
    the limits the model had, what it needs (MW, Mvar) and those limits; an
    empty list when the re-solve fails too, or lands within the limits. A
    pinned exchange stays pinned. Bounds are restored afterwards.
    """
    from pyomo.environ import SolverFactory

    if not hasattr(model, "Pext"):
        return []
    saved = {}                                          # (connection, "P" | "Q") -> bounds
    for e in model.Ext:
        for kind, var in (("P", model.Pext[e]), ("Q", model.Qext[e])):
            if not var.fixed:
                saved[e, kind] = (var.lb, var.ub)
                var.setlb(-1e4)
                var.setub(1e4)
    if not saved:
        return []
    _restart(model)
    try:
        res = SolverFactory("ipopt").solve(model, tee=False, load_solutions=False)
        if res.solver.termination_condition != TerminationCondition.optimal:
            return []
        model.solutions.load_from(res)
        needed = []
        for e in model.Ext:
            p, q = float(value(model.Pext[e])), float(value(model.Qext[e]))
            p_lim = saved.get((e, "P"), (None, None))
            q_lim = saved.get((e, "Q"), (None, None))
            outside = [lim for v, (lo, hi), lim in ((p, p_lim, "active"), (q, q_lim, "reactive"))
                       if (lo is not None and v < lo - 1e-3) or (hi is not None and v > hi + 1e-3)]
            if outside:
                needed.append({"name": str(e), "p_mw": round(p, 2), "q_mvar": round(q, 2),
                               "p_limits_mw": [round(float(x), 2) if x is not None else None for x in p_lim],
                               "q_limits_mvar": [round(float(x), 2) if x is not None else None for x in q_lim],
                               "outside": outside})
        return needed
    finally:
        for (e, kind), (lo, hi) in saved.items():
            var = model.Pext[e] if kind == "P" else model.Qext[e]
            var.setlb(lo)
            var.setub(hi)


def _exchange_sentence(x: dict) -> str:
    """One `_exchange_check` entry in words: "Grid_1 imports 82.4 MW (allowed −70 to 70 MW)"."""
    def span(lims, unit):
        lo, hi = ("−∞" if lims[0] is None else f"{lims[0]:.0f}"), ("∞" if lims[1] is None else f"{lims[1]:.0f}")
        return f"allowed {lo} to {hi} {unit}"

    parts = []
    if "active" in x["outside"]:
        parts.append(f"{'imports' if x['p_mw'] >= 0 else 'exports'} {abs(x['p_mw']):.1f} MW "
                     f"({span(x['p_limits_mw'], 'MW')})")
    if "reactive" in x["outside"]:
        parts.append(f"supplies {x['q_mvar']:.1f} Mvar ({span(x['q_limits_mvar'], 'Mvar')})")
    return f"{x['name']} " + " and ".join(parts)


def _in_service(row) -> bool:
    v = row.get("in_service", True)
    return True if v is None or v != v else bool(v)


class PinnedOutsideBounds(ValueError):
    """A set-point the request pins outside the range the model gives that
    unit or connection: the request contradicts itself (a unit held at a
    schedule above the maximum it was also given, for example)."""


def _checked_pins(model, fixed: dict | None) -> dict | None:
    """The pinned set-points, each within its variable's bounds.

    Within 1 kW of a bound (the schedule rounded to 4 decimals) the value is
    put on the bound; farther out, `PinnedOutsideBounds` names every one.
    """
    if not fixed:
        return fixed
    checked, outside = {}, []
    for name, mw in fixed.items():
        var = model.Pg_new[name] if name in model.G else model.Pext[name] if name in model.Ext else None
        if var is None:
            checked[name] = mw
            continue
        lo, hi, v = var.lb, var.ub, float(mw)
        if (lo is not None and v < lo - 1e-3) or (hi is not None and v > hi + 1e-3):
            outside.append(f"{name} at {v:.2f} MW (its range: "
                           f"{'−∞' if lo is None else f'{lo:.2f}'} to {'∞' if hi is None else f'{hi:.2f}'} MW)")
        checked[name] = min(max(v, lo if lo is not None else v), hi if hi is not None else v)
    if outside:
        raise PinnedOutsideBounds(
            "These set-points are outside the range the optimisation gives them: " + "; ".join(outside)
            + ". Release the unit, or give it a range that includes the set-point.")
    return checked


def _exchange_bounds(net, names: list) -> tuple[dict, dict]:
    """Active-power bounds of each external grid, as a symmetric capacity.

    The case's limits (a MATPOWER slack generator's Pmin/Pmax) describe the
    generator that stood for the grid, not the connection: a Pmin of 50 MW
    (the 30-bus case) is not a minimum import, and the power flows never
    enforce it. The larger of their magnitudes is taken as the capacity in
    both directions (±200 MW when absent, NaN or zero); the exchange cap the
    studies apply then bounds it. Reactive limits from MATPOWER likewise
    describe that generator, not the connection: Qext keeps ±200 Mvar.
    """
    lo_map, hi_map = {}, {}
    for name, (_, row) in zip(names, net.ext_grid.iterrows()):
        values = [abs(float(row[c])) for c in ("min_p_mw", "max_p_mw")
                  if c in net.ext_grid.columns and pd.notna(row.get(c)) and math.isfinite(float(row[c]))]
        cap = max(values) if values and max(values) > 0 else 200.0
        lo_map[name], hi_map[name] = -cap, cap
    return lo_map, hi_map


def _branch_current_data(net) -> dict:
    """Current base and limit, kA, per directed branch (from bus, to bus).

    Keyed by bus pair, so parallel branches between two buses are one entry
    whose limits add — identical circuits share current by rating — matching
    the admittance builder, which sums their admittances. Before, the last
    branch read overwrote the others: two parallel circuits were modelled as
    one, at half the capacity. A line's limit is ``max_i_ka × df × parallel``
    and a transformer's rating is ``sn_mva × parallel``; out-of-service
    branches, and branches touching an out-of-service bus, are left out.
    (Code review 2.9 and sandbox hazard A.3 (2).)
    """
    sbase = float(net.sn_mva)
    root3 = np.sqrt(3)
    bus_on = {int(b): _in_service(r) for b, r in net.bus.iterrows()}
    out: dict = {}

    def add(i: int, j: int, ibase: float, imax: float) -> None:
        entry = out.setdefault((i, j), {"Ibase_from_kA": ibase, "I_from_max": 0.0})
        entry["I_from_max"] += imax

    def factor(row, column: str) -> float:
        v = row.get(column, 1.0)
        return 1.0 if v is None or v != v else float(v)

    for _, t in net.trafo.iterrows():
        i, j = int(t["hv_bus"]), int(t["lv_bus"])
        if not (_in_service(t) and bus_on.get(i, True) and bus_on.get(j, True)):
            continue
        sn = float(t["sn_mva"]) * factor(t, "parallel")
        v_hv, v_lv = float(net.bus.at[i, "vn_kv"]), float(net.bus.at[j, "vn_kv"])
        add(i, j, sbase / (root3 * v_hv), sn / (root3 * v_hv))
        add(j, i, sbase / (root3 * v_lv), sn / (root3 * v_lv))

    # A line with a switch open at either end carries no current between its
    # buses: the admittance database leaves it out (its open end is no bus of
    # the network), and so must the branches — an open tie raised a KeyError in
    # every optimisation on CIGRE MV. Its charging is a shunt (`half_open_lines`).
    switched_open = _lines_switched_open(net)
    for idx, line in net.line.iterrows():
        i, j = int(line["from_bus"]), int(line["to_bus"])
        if not (_in_service(line) and bus_on.get(i, True) and bus_on.get(j, True)) or int(idx) in switched_open:
            continue
        imax = float(line["max_i_ka"]) * factor(line, "df") * factor(line, "parallel")
        add(i, j, sbase / (root3 * float(net.bus.at[i, "vn_kv"])), imax)
        add(j, i, sbase / (root3 * float(net.bus.at[j, "vn_kv"])), imax)
    return out


def _is_condenser(row) -> bool:
    """A `net.gen` unit with no active-power capacity: its declared
    `max_p_mw` — or, with none declared, its output — under 1 MW."""
    cap = row.get("max_p_mw", None)
    if cap is None or cap != cap:
        cap = row.get("p_mw", 0.0)
    try:
        return float(cap or 0.0) < 1.0
    except (TypeError, ValueError):
        return False


def _bus_label(net, bus_idx: int) -> str:
    """A bus's name, or `Bus_<index>` when it has none.

    `str()` of a missing name is the text "None", which then passed as a real
    name: every bus of an unnamed network (PGLib) was labelled "None" in the
    post-OPF voltage lists, and the voltage chart drew all of them at one x.
    """
    raw = net.bus.at[bus_idx, "name"] if "name" in net.bus.columns else None
    if raw is None or raw != raw:
        return f"Bus_{bus_idx}"
    text = str(raw).strip()
    return text if text and text.lower() not in ("none", "nan") else f"Bus_{bus_idx}"


def _unit_in_service(net, row) -> bool:
    """A generating unit the OPF may dispatch: in service, on a bus in service.

    Out-of-service units — and units left on a bus an outage islanded — used
    to enter the model with their power-flow results, NaN on an islanded bus.
    """
    if not _in_service(row):
        return False
    bus = int(row["bus"])
    return bus not in net.bus.index or _in_service(net.bus.loc[bus])


def _lines_switched_open(net) -> set[int]:
    """Lines with a line switch open at either end."""
    sw = getattr(net, "switch", None)
    if sw is None or not len(sw):
        return set()
    return {int(e) for e in sw.loc[(sw.et == "l") & ~sw.closed.astype(bool), "element"]}


def half_open_lines(net) -> dict:
    """{key: (bus, P MW, Q Mvar at 1 p.u.)} for every line open at one end.

    A normally open tie (CIGRE MV has three) is a line whose switch is open at
    one end: pandapower keeps it energised from the other, so its charging
    reaches that bus — the line's π-model with the far end open, seen as a
    shunt, Y = y/2 + 1/(z + 2/y). The admittance database leaves such a line out
    (its far end is no bus of the network), so the optimisation adds it here, as
    a shunt (~0.008 Mvar on CIGRE MV's ties).
    """
    import cmath
    out = {}
    sw = getattr(net, "switch", None)
    if sw is None or not len(sw) or not len(net.line):
        return out
    line_sw = sw[sw.et == "l"]
    f = float(getattr(net, "f_hz", 50.0) or 50.0)
    bus_on = {int(b): _in_service(r) for b, r in net.bus.iterrows()}
    for idx, row in net.line.iterrows():
        if not _in_service(row):
            continue
        mine = line_sw[line_sw.element == idx]
        open_at = {int(b) for b in mine.loc[~mine.closed.astype(bool), "bus"]}
        ends = (int(row["from_bus"]), int(row["to_bus"]))
        if len(open_at) != 1 or not set(ends) - open_at:
            continue
        live = next(b for b in ends if b not in open_at)
        if not bus_on.get(live, True):
            continue
        length, parallel = float(row["length_km"]), float(row.get("parallel", 1) or 1)
        z = complex(float(row["r_ohm_per_km"]), float(row["x_ohm_per_km"])) * length / parallel
        g = float(row.get("g_us_per_km", 0.0) or 0.0) * 1e-6
        b = 2 * cmath.pi * f * float(row.get("c_nf_per_km", 0.0) or 0.0) * 1e-9
        y = complex(g, b) * length * parallel
        if abs(y) == 0:
            continue
        y_eq = y / 2 + 1 / (z + 2 / y)                                 # siemens
        vn = float(net.bus.at[live, "vn_kv"])
        out[f"half_open_line_{int(idx)}"] = (live, vn ** 2 * y_eq.real, -vn ** 2 * y_eq.imag)
    return out


def _shunt_data(net) -> tuple[list, dict, dict, dict]:
    """(keys, bus, P MW, Q Mvar at 1 p.u.) for every in-service shunt, and
    for every line open at one end (`half_open_lines`).

    Keyed by index: keyed by `name` — empty on most networks — several shunts
    collapsed into one entry. `step` multiplies the nominal values, as in
    pandapower; out-of-service shunts are left out (code review 2.9).
    """
    bus_on = {int(b): _in_service(r) for b, r in net.bus.iterrows()}
    keys, bus, p, q = [], {}, {}, {}
    for idx, row in net.shunt.iterrows():
        b = int(row["bus"])
        if not (_in_service(row) and bus_on.get(b, True)):
            continue
        step = row.get("step", 1)
        step = 1.0 if step is None or step != step else float(step)
        k = int(idx)
        keys.append(k)
        bus[k] = b
        p[k] = (0.0 if row.get("p_mw") != row.get("p_mw") else float(row.get("p_mw") or 0.0)) * step
        q[k] = (0.0 if row.get("q_mvar") != row.get("q_mvar") else float(row.get("q_mvar") or 0.0)) * step
    for k, (b, pk, qk) in half_open_lines(net).items():
        keys.append(k)
        bus[k], p[k], q[k] = b, pk, qk
    return keys, bus, p, q


def _fixed_demand(net) -> dict[int, tuple[float, float]]:
    """{bus: (P MW, Q Mvar)} of the storage units, as the power flow has them
    (positive = charging; `scaling` applies). Not dispatched: held at their
    set-point. Left out before, the optimisation balanced a network without
    them — on CIGRE MV 0.8 MW of charging, enough to call an evening peak
    "restored" that the power flow still finds below 0.95 p.u."""
    out: dict[int, tuple[float, float]] = {}
    if "storage" not in net or not len(net.storage):
        return out
    bus_on = {int(b): _in_service(r) for b, r in net.bus.iterrows()}
    for _, row in net.storage.iterrows():
        b = int(row["bus"])
        if not (_in_service(row) and bus_on.get(b, True)):
            continue
        k = 1.0 if row.get("scaling") is None or row.get("scaling") != row.get("scaling") else float(row["scaling"])
        p, q = out.get(b, (0.0, 0.0))
        out[b] = (p + float(row.get("p_mw") or 0.0) * k, q + float(row.get("q_mvar") or 0.0) * k)
    return out


def _load_data(net) -> tuple[list, dict, dict, dict]:
    """(keys, P MW, Q Mvar, bus) for every load the OPF must supply.

    Keyed by the load's pandapower index. Keyed by substation name, two loads
    on one substation — which a measurement split across them produces —
    became one entry holding only the last load's demand (sandbox hazard
    A.3 (3)). Out-of-service loads, and loads on out-of-service buses, are
    left out; `scaling` applies, as in the power flow (code review 2.9).
    """
    bus_on = {int(b): _in_service(r) for b, r in net.bus.iterrows()}
    keys, p, q, bus = [], {}, {}, {}
    for idx, row in net.load.iterrows():
        b = int(row["bus"])
        if not (_in_service(row) and bus_on.get(b, True)):
            continue
        scale = row.get("scaling", 1.0)
        scale = 1.0 if scale is None or scale != scale else float(scale)
        k = int(idx)
        keys.append(k)
        p[k] = float(row["p_mw"]) * scale
        q[k] = float(row["q_mvar"]) * scale
        bus[k] = b
    return keys, p, q, bus


def _fixed_output_units(net) -> set:
    """Units the operator marked not dispatchable (`controllable` False, set by
    generators.py): the optimisers keep their active power. Unset (NaN) is
    dispatchable, as every unit was before the setting existed."""
    out = set()
    for table, name_of in (("sgen", lambda row, idx: _clean_name(
            row.get("substation_name" if "substation_name" in net.sgen.columns else "name"), f"sgen_{idx}")),
                           ("gen", lambda row, idx: _clean_name(row.get("name"), f"Gen_bus{int(row.get('bus', idx))}"))):
        tbl = net[table]
        if tbl.empty or "controllable" not in tbl.columns:
            continue
        for idx, row in tbl.iterrows():
            flag = row.get("controllable")
            if flag is not None and not pd.isna(flag) and not bool(flag):
                out.add(name_of(row, idx))
    return out


def _clean_name(raw, fallback: str) -> str:
    s = str(raw).strip() if raw is not None and not (isinstance(raw, float) and math.isnan(raw)) else ""
    return s if s else fallback


def _extract_pg_max(net) -> dict:
    """Build {name -> Pg_max_mw} from net.sgen and net.gen.

    Naming convention (must match _gen_name_* helpers below):
    - sgen: use 'substation_name' col if present, else 'name', else 'sgen_{idx}'
    - gen:  use 'name' col if non-empty, else 'Gen_bus{bus_id}'
    max_p_mw = 0 is treated as missing (reactive-only machine) → fallback 1.5×p_mw.
    """
    def _clean(raw, fallback: str) -> str:
        s = str(raw).strip() if raw is not None else ""
        return s if s else fallback

    result = {}
    if not net.sgen.empty:
        key_col = "substation_name" if "substation_name" in net.sgen.columns else "name"
        for idx, row in net.sgen.iterrows():
            name = _clean(row.get(key_col, None), f"sgen_{idx}")
            max_p = row.get("max_p_mw", None) if "max_p_mw" in net.sgen.columns else None
            if max_p is not None and pd.notna(max_p) and float(max_p) > 0:
                result[name] = float(max_p)
            else:
                result[name] = max(float(row.get("p_mw", 0.0)) * 1.5, 0.001)
    if not net.gen.empty:
        for idx, row in net.gen.iterrows():
            bus_id = int(row.get("bus", idx))
            name = _clean(row.get("name", None), f"Gen_bus{bus_id}")
            max_p = row.get("max_p_mw", None) if "max_p_mw" in net.gen.columns else None
            if max_p is not None and pd.notna(max_p) and float(max_p) > 0:
                result[name] = float(max_p)
            else:
                result[name] = max(float(row.get("p_mw", 0.0)) * 1.5, 0.001)
    return result


def _served(m, l):
    """The share of a load still supplied: 1 unless the model may reduce loads
    (`load_flex`) — then less what demand response and load relief take."""
    if not hasattr(m, "Pdr") or l not in m.LFlex:
        return 1.0
    return 1.0 - (m.Pdr[l] + m.Pshed[l]) / m.Pl[l]


def _attach_bus_adjacency(model) -> None:
    """Precompute O(|B|+|E|) bus adjacency maps on `model` so balance constraints
    build in linear time instead of scanning every element/branch per bus."""
    gens_at: dict[int, list] = {}
    for g in model.G:
        gens_at.setdefault(int(value(model.gen_bus[g])), []).append(g)
    ext_at: dict[int, list] = {}
    for e in model.Ext:
        ext_at.setdefault(int(value(model.ext_bus[e])), []).append(e)
    loads_at: dict[int, list] = {}
    for l in model.L:
        loads_at.setdefault(int(value(model.load_bus[l])), []).append(l)
    shunts_at: dict[int, list] = {}
    for s in model.S:
        shunts_at.setdefault(int(value(model.shunt_bus[s])), []).append(s)
    branches_from: dict[int, list[tuple[int, int]]] = {}
    for i, j in model.Branches:
        branches_from.setdefault(int(i), []).append((i, j))
    model._gens_at = gens_at
    model._ext_at = ext_at
    model._loads_at = loads_at
    model._shunts_at = shunts_at
    model._branches_from = branches_from


def active_power_balance_rule(m, bus_idx):
    # --- Contributions from generators, external grids, and shunts ---
    gens = m._gens_at.get(bus_idx, ()) if hasattr(m, "_gens_at") else [g for g in m.G if m.gen_bus[g] == bus_idx]
    exts = m._ext_at.get(bus_idx, ()) if hasattr(m, "_ext_at") else [e for e in m.Ext if m.ext_bus[e] == bus_idx]
    loads = m._loads_at.get(bus_idx, ()) if hasattr(m, "_loads_at") else [l for l in m.L if m.load_bus[l] == bus_idx]
    shunts = m._shunts_at.get(bus_idx, ()) if hasattr(m, "_shunts_at") else [s for s in m.S if m.shunt_bus[s] == bus_idx]
    branches = (m._branches_from.get(bus_idx, ()) if hasattr(m, "_branches_from")
                else [(i, j) for (i, j) in m.Branches if i == bus_idx])

    P_inj = sum(m.Pg_new[g] for g in gens) \
          + sum(m.Pext[e] for e in exts) \
          - sum(m.Pl[l] * _served(m, l) for l in loads) \
          - sum(m.Ps_nom[s] * m.V[bus_idx] ** 2 for s in shunts) \
          - getattr(m, "fixed_demand", {}).get(bus_idx, (0.0, 0.0))[0]

    # --- Branch outflows ---
    P_flow = sum(
        m.V[i]**2 * m.Yff_real_used[i, j] +
        m.V[i]*m.V[j]*(
            m.Yft_real_used[i, j]*cos(m.theta[i]-m.theta[j]) +
            m.Yft_imag_used[i, j]*sin(m.theta[i]-m.theta[j])
        )
        for (i, j) in branches
    )

    # Convert per-unit flows to MW (× base power). For buses with no connected model terms,
    # Pyomo can simplify to a plain bool (e.g. 0 == 0), which is invalid.
    expr = P_inj == P_flow * m.Sbase
    if isinstance(expr, (bool, np.bool_)):
        return Constraint.Feasible if expr else Constraint.Infeasible
    return expr


def reactive_power_balance_rule(m, bus_idx):
    # --- Contributions from generators, external grids, loads, and shunts ---
    gens = m._gens_at.get(bus_idx, ()) if hasattr(m, "_gens_at") else [g for g in m.G if m.gen_bus[g] == bus_idx]
    exts = m._ext_at.get(bus_idx, ()) if hasattr(m, "_ext_at") else [e for e in m.Ext if m.ext_bus[e] == bus_idx]
    loads = m._loads_at.get(bus_idx, ()) if hasattr(m, "_loads_at") else [l for l in m.L if m.load_bus[l] == bus_idx]
    shunts = m._shunts_at.get(bus_idx, ()) if hasattr(m, "_shunts_at") else [s for s in m.S if m.shunt_bus[s] == bus_idx]
    branches = (m._branches_from.get(bus_idx, ()) if hasattr(m, "_branches_from")
                else [(i, j) for (i, j) in m.Branches if i == bus_idx])

    Q_inj = sum(m.Qg_new[g] for g in gens) \
          + sum(m.Qext[e] for e in exts) \
          - sum(m.Ql[l] * _served(m, l) for l in loads)

    # --- Add shunt reactive injection (voltage-dependent) ---
    # Qs_nom is Mvar at V=1.0; actual Q = Qs_nom * V^2
    Q_shunts_at_bus = sum(m.Qs_nom[s] * (m.V[bus_idx]**2) for s in shunts)
    # In your original code you subtracted model.Qs; keep same sign convention:
    Q_inj = Q_inj - Q_shunts_at_bus - getattr(m, "fixed_demand", {}).get(bus_idx, (0.0, 0.0))[1]

    # --- Branch outflows ---
    Q_flow = sum(
        - m.V[i]**2 * m.Yff_imag_used[i, j]
        - m.V[i]*m.V[j]*(
            m.Yft_imag_used[i, j]*cos(m.theta[i]-m.theta[j])
            - m.Yft_real_used[i, j]*sin(m.theta[i]-m.theta[j])
        )
        for (i, j) in branches
    )

    # Convert per-unit flows to MVAr (× base power). Guard against trivial bool expressions.
    expr = Q_inj == Q_flow * m.Sbase
    if isinstance(expr, (bool, np.bool_)):
        return Constraint.Feasible if expr else Constraint.Infeasible
    return expr


def build_opf_model(net, net_base, Yff_r, Yff_i, Yft_r, Yft_i, TAPS, trafo_ranges, trafo_defaults, branch_to_trafo,
                    missing_substation=None, opf_vm_lower: float = 0.95, opf_vm_upper: float = 1.05,
                    lambda_p: float = 0.01, lambda_q: float = 0.001,
                    pg_max_overrides: dict = None, pg_min_overrides: dict = None,
                    min_power_factor: float = 0.95,
                    current_safety_margin: float = 0.9,
                    fixed_setpoints: dict = None,
                    vm_upper_per_bus: dict = None,
                    vm_lower_per_bus: dict = None,
                    branch_limits: dict = None,
                    load_flex: dict = None) -> ConcreteModel:
    """Build the AC-OPF Pyomo model initialized from the power-flow state without solving it.

    Callers that assemble composite problems (SCOPF, multi-period planning) can build
    sub-blocks directly without paying 1–2 throwaway IPOPT solves per contingency/tick."""

    
    # -------------------------
    # Step 1: Create Pyomo model
    # -------------------------
    model = ConcreteModel()
    # The admittances are per-unit on the network's own base, so flows convert
    # to MW / Mvar by it — not by a hard-coded 100 MVA (code review 2.10).
    model.Sbase = Param(initialize=float(net.sn_mva))
    
    # -------------------------
    # Step 2: Define bus set
    # -------------------------
    # Model only electrically active buses. Uploaded/custom networks can carry
    # auxiliary offline buses (in_service=False) that have no branch equations
    # and would otherwise yield uninitialized variables.
    if "in_service" in net.bus.columns:
        bus_indices = [int(i) for i in net.bus.index if bool(net.bus.at[i, "in_service"])]
    else:
        bus_indices = [int(i) for i in net.bus.index]
    # Always keep slack bus in the model set.
    for _sb in net.ext_grid["bus"].tolist() if "bus" in net.ext_grid.columns else []:
        _sb_i = int(_sb)
        if _sb_i not in bus_indices:
            bus_indices.append(_sb_i)
    # Create a Pyomo set of buses
    model.B = Set(initialize=bus_indices)
    
    # -------------------------
    # Step 3: Store base-case results from power flow (falling back cleanly to
    # net_base or flat start when the post-contingency power flow did not
    # converge, so NaN values never poison Pyomo Params/Vars or crash IPOPT).
    # -------------------------
    def _finite_float(val, default: float) -> float:
        try:
            f = float(val)
            return f if math.isfinite(f) else default
        except (TypeError, ValueError):
            return default

    slack_bus_vm_default = {}
    slack_bus_va_default = {}
    if not net.ext_grid.empty:
        for _, erow in net.ext_grid.iterrows():
            sb = int(erow["bus"])
            slack_bus_vm_default[sb] = _finite_float(erow.get("vm_pu"), 1.0)
            slack_bus_va_default[sb] = _finite_float(erow.get("va_degree"), 0.0)

    vm_pu_map = {}   # voltage magnitudes (p.u.)
    va_rad_map = {}  # voltage angles (radians)
    has_res_bus = hasattr(net, "res_bus") and not net.res_bus.empty
    has_base_res_bus = hasattr(net_base, "res_bus") and not net_base.res_bus.empty

    for idx in net.bus.index:
        b = int(idx)
        vm_raw = net.res_bus.at[idx, 'vm_pu'] if (has_res_bus and idx in net.res_bus.index) else float("nan")
        va_raw = net.res_bus.at[idx, 'va_degree'] if (has_res_bus and idx in net.res_bus.index) else float("nan")
        vm = _finite_float(vm_raw, float("nan"))
        va_deg = _finite_float(va_raw, float("nan"))
        if not math.isfinite(vm) and has_base_res_bus and idx in net_base.res_bus.index:
            vm = _finite_float(net_base.res_bus.at[idx, 'vm_pu'], float("nan"))
        if not math.isfinite(va_deg) and has_base_res_bus and idx in net_base.res_bus.index:
            va_deg = _finite_float(net_base.res_bus.at[idx, 'va_degree'], float("nan"))
        vm_pu_map[b] = vm if math.isfinite(vm) else slack_bus_vm_default.get(b, 1.0)
        va_rad_map[b] = math.radians(va_deg if math.isfinite(va_deg) else slack_bus_va_default.get(b, 0.0))
    
    # -------------------------
    # Step 4: Voltage magnitude and angle variables
    # -------------------------
    # Bounds for voltage magnitudes (if too tight, problem may become infeasible)
    V_min = opf_vm_lower
    V_max = opf_vm_upper

    # Decision variables:
    # V[b]   = voltage magnitude at bus b
    # theta[b] = voltage angle at bus b
    model.V = Var(model.B, bounds=(V_min, V_max))
    model.theta = Var(model.B, bounds=(-math.pi, math.pi))
    # The band as asked, for the result: a bus's own bounds may differ (the
    # slack's are widened to hold its measured voltage; per-bus overrides).
    model._opf_band = (float(V_min), float(V_max))

    # Per-bus bound overrides (back-off / robust OPF support).
    # Keys are bus names from API payloads; handle blank names via fallback labels.
    bus_name_to_idx = {}
    for idx, row in net.bus.iterrows():
        b_idx = int(idx)
        raw_name = row.get('name', None)
        if pd.notna(raw_name) and str(raw_name).strip():
            bus_name_to_idx[str(raw_name).strip()] = b_idx
        bus_name_to_idx[f"Bus_{b_idx}"] = b_idx

    # Collect target bounds first, then apply once to avoid ordering issues.
    per_bus_lb = {}
    per_bus_ub = {}
    if vm_upper_per_bus:
        for key, ub in vm_upper_per_bus.items():
            b_idx = bus_name_to_idx.get(str(key).strip(), None)
            if b_idx is not None and b_idx in model.B:
                per_bus_ub[b_idx] = max(V_min, min(V_max, float(ub)))
    if vm_lower_per_bus:
        for key, lb in vm_lower_per_bus.items():
            b_idx = bus_name_to_idx.get(str(key).strip(), None)
            if b_idx is not None and b_idx in model.B:
                per_bus_lb[b_idx] = min(V_max, max(V_min, float(lb)))

    for b_idx in model.B:
        lb = per_bus_lb.get(b_idx, V_min)
        ub = per_bus_ub.get(b_idx, V_max)
        if lb > ub:
            lb = ub
        model.V[b_idx].setlb(lb)
        model.V[b_idx].setub(ub)
    
    # -------------------------
    # Step 5: Slack bus (reference angle)
    # -------------------------
    # External grid is used as slack bus.
    # Both angle AND voltage magnitude are fixed at the measured base-case values:
    #   - theta is fixed to 0 (reference angle)
    #   - V is fixed to the measured p.u. so the OPF cannot treat the
    #     external grid voltage as a free lever to absorb local overvoltages.
    slack_bus = int(net.ext_grid['bus'].iloc[0])
    model.theta[slack_bus].fix(va_rad_map[slack_bus])
    _fix_slack_voltage(model.V[slack_bus], vm_pu_map[slack_bus])
    # The solver starts from the power flow of the moment (inside the bounds),
    # not from zero: the voltages were left uninitialised, so every solve began
    # near flat, which the docstrings said it did not.
    for b_idx in model.B:
        vm, va = vm_pu_map.get(b_idx), va_rad_map.get(b_idx)
        if not model.V[b_idx].fixed and vm is not None and math.isfinite(vm):
            model.V[b_idx].value = min(max(vm, model.V[b_idx].lb), model.V[b_idx].ub)
        if not model.theta[b_idx].fixed and va is not None and math.isfinite(va):
            model.theta[b_idx].value = va

        
    # -------------------------
    # Step 6: Prepare load data
    # -------------------------
    
    # One entry per load, keyed by its index (see _load_data)
    load_name_list, load_data_p, load_data_q, load_bus_map = _load_data(net)
    
    # -------------------------
    # Step 7: Define load set and parameters in Pyomo
    # -------------------------
    
    # Set of loads (indexed by pandapower load index)
    model.L = Set(initialize=load_name_list)
    
    # Parameters for load data
    model.Pl = Param(model.L, initialize=load_data_p)       # Active power demand (MW)
    model.Ql = Param(model.L, initialize=load_data_q)       # Reactive power demand (Mvar)
    model.load_bus = Param(model.L, initialize=load_bus_map) # Bus index for each load

    # Loads the model may reduce (`load_flex`: {load index: MW of demand
    # response available}): demand response up to that, load relief up to the
    # rest. Both fixed at zero here — this dispatch never touches a load; a
    # caller frees them (flex_options.last_resort, the demand-response option,
    # scopf). A load reduced keeps its power factor.
    if load_flex is not None:
        flex = [l for l in load_name_list if load_data_p[l] > 1e-6]
        model.LFlex = Set(initialize=flex)
        model.Pdr = Var(model.LFlex, bounds=lambda m, l: (0.0, min(max(float(load_flex.get(l, 0.0)), 0.0),
                                                                    load_data_p[l])), initialize=0.0)
        model.Pshed = Var(model.LFlex, bounds=lambda m, l: (0.0, load_data_p[l]), initialize=0.0)
        model.load_flex_total = Constraint(model.LFlex, rule=lambda m, l: m.Pdr[l] + m.Pshed[l] <= m.Pl[l])
        for l in flex:
            model.Pdr[l].fix(0.0)
            model.Pshed[l].fix(0.0)

    
    # -------------------------
    # Step 8: Prepare generator data  (T1+T2: merged net.sgen + net.gen)
    # -------------------------

    def _sgen_name(row, idx) -> str:
        key_col = "substation_name" if "substation_name" in net.sgen.columns else "name"
        raw = row.get(key_col, None)
        s = str(raw).strip() if raw is not None else ""
        return s if s else f"sgen_{idx}"

    def _gen_name(row, idx) -> str:
        raw = row.get("name", None)
        s = str(raw).strip() if raw is not None else ""
        return s if s else f"Gen_bus{int(row.get('bus', idx))}"

    gen_name_list: list = []
    P_base_data:   dict = {}
    Q_base_data:   dict = {}
    gen_bus_map:   dict = {}

    # --- Static generators (measured renewables / IEEE sgen) ---
    if not net.sgen.empty:
        for idx, row in net.sgen.iterrows():
            if not _unit_in_service(net, row):
                continue  # out of service, or on an out-of-service bus (review 2.9)
            name = _sgen_name(row, idx)
            gen_name_list.append(name)
            scale = _finite_float(row.get("scaling"), 1.0)
            row_p = _finite_float(row.get("p_mw"), 0.0) * scale
            row_q = _finite_float(row.get("q_mvar"), 0.0) * scale
            res_p = _finite_float(net.res_sgen.at[idx, "p_mw"], row_p) if (not net.res_sgen.empty and idx in net.res_sgen.index) else row_p
            res_q = _finite_float(net.res_sgen.at[idx, "q_mvar"], row_q) if (not net.res_sgen.empty and idx in net.res_sgen.index) else row_q
            P_base_data[name] = res_p
            Q_base_data[name] = res_q
            gen_bus_map[name]  = int(row["bus"])

    # --- Controllable generators (IEEE net.gen; absent in measured substation profiles) ---
    condenser_q_max: dict = {}
    true_condensers: set = set()
    condenser_q_min: dict = {}
    if not net.gen.empty:
        for idx, row in net.gen.iterrows():
            if not _unit_in_service(net, row):
                continue  # out of service, or on an out-of-service bus (review 2.9)
            name = _gen_name(row, idx)
            if name in gen_name_list:
                continue  # avoid double-counting
            gen_name_list.append(name)
            scale = _finite_float(row.get("scaling"), 1.0)
            row_p = _finite_float(row.get("p_mw"), 0.0) * scale
            row_q = _finite_float(row.get("q_mvar"), 0.0) * scale
            res_p = _finite_float(net.res_gen.at[idx, "p_mw"], row_p) if (not net.res_gen.empty and idx in net.res_gen.index) else row_p
            res_q = _finite_float(net.res_gen.at[idx, "q_mvar"], row_q) if (not net.res_gen.empty and idx in net.res_gen.index) else row_q
            # Collect Q limits before storing the base Q so we can clip it.
            # pandapower runpp does NOT enforce Q limits for PV buses, so the raw
            # power-flow Q can exceed Qmax for synchronous condensers.  Clipping
            # here gives a physically meaningful baseline in the dispatch charts.
            try:
                mxq = float(row.get("max_q_mvar", 50.0))
                mxq = mxq if not math.isnan(mxq) else 50.0
            except (TypeError, ValueError):
                mxq = 50.0
            try:
                mnq = float(row.get("min_q_mvar", -50.0))
                mnq = mnq if not math.isnan(mnq) else -50.0
            except (TypeError, ValueError):
                mnq = -50.0
            condenser_q_max[name] = mxq
            condenser_q_min[name] = mnq
            if _is_condenser(row):
                true_condensers.add(name)
            # Clip base Q to declared limits.
            res_q = max(mnq, min(mxq, float(res_q)))
            P_base_data[name] = float(res_p)
            Q_base_data[name] = float(res_q)
            gen_bus_map[name]  = int(row["bus"])

    # Build Pg_max from the network object (replaces hardcoded profile-specific limits)
    _pg_max_all = _extract_pg_max(net)
    Pg_max_data = {g: _pg_max_all.get(g, 0.001) for g in gen_name_list}
    Pg_min_data = {g: 0.0 for g in gen_name_list}

    # Synchronous condensers produce zero active power — fix Pg at 0. Only
    # units without active-power capacity: every `net.gen` row used to be
    # pinned to 0 MW, so a real generator kept as `gen` (an upload with
    # convert_gen_to_sgen off) could never move (code review 2.7).
    for g in true_condensers:
        Pg_max_data[g] = 0.0
    # Units the operator marked not dispatchable keep their output (a study's
    # own overrides below still win).
    for g in _fixed_output_units(net) & set(gen_name_list):
        Pg_min_data[g] = Pg_max_data[g] = P_base_data[g]

    if missing_substation:
        _to_remove = [missing_substation] if isinstance(missing_substation, str) else list(missing_substation)
        for _sub in _to_remove:
            Pg_max_data.pop(_sub, None)
            Pg_min_data.pop(_sub, None)

    # Apply per-substation overrides from the API request (if provided)
    if pg_max_overrides:
        Pg_max_data.update(pg_max_overrides)
    if pg_min_overrides:
        Pg_min_data.update(pg_min_overrides)
    
    # -------------------------
    # Step 9: Define generator set and parameters in Pyomo
    # -------------------------
    
    # Set of generators
    model.G = Set(initialize=gen_name_list)
    
    # Parameters: base values and limits
    model.Pg_base = Param(model.G, initialize=P_base_data)   # Base active power
    model.Pg_min = Param(model.G, initialize=Pg_min_data)    # Minimum active power
    model.Pg_max = Param(model.G, initialize=Pg_max_data)    # Maximum active power
    model.Qg_base = Param(model.G, initialize=Q_base_data)   # Base reactive power
    model.gen_bus = Param(model.G, initialize=gen_bus_map)   # Generator → bus mapping
    
    # -------------------------
    # Step 10: Define decision variables
    # -------------------------
    
    # Active power bounds depend on generator-specific min/max
    def pg_bounds_rule(m, g):
        return (m.Pg_min[g], m.Pg_max[g])
    
    # Decision variables: optimized generator outputs (initialized from base power flow
    # so callers that assemble composite models via build_opf_model without running Fold 1
    # have valid starting values for every variable).
    model.Pg_new = Var(
        model.G,
        bounds=pg_bounds_rule,
        initialize=lambda m, g: min(max(P_base_data[g], Pg_min_data[g]), Pg_max_data[g]),
    )  # Active power (MW)

    ### New code fro Qg_new
    ###################################################
    # Reactive power variable (no bounds here)
    model.Qg_new = Var(model.G, initialize=Q_base_data)
    # The power-flow operating point, kept for `diagnose_infeasible`: its
    # re-solves start here, not from wherever a failed solve stopped.
    model._diagnosis_start = {
        "V": dict(vm_pu_map), "theta": dict(va_rad_map),
        "Pg": dict(P_base_data), "Qg": dict(Q_base_data),
    }

    # -------------------------
    # PF coupling parameters
    # -------------------------
    PF_min = min_power_factor
    tan_phi = math.tan(math.acos(PF_min))
    tan_phi_sq = tan_phi ** 2
    model.tan_phi_sq = Param(initialize=tan_phi_sq)

    # -------------------------
    # PF constraint: Q^2 <= tan^2(phi) * P^2  — applied only to real generators.
    # Synchronous condensers (Pg_max < 1 MW) are excluded: the cone would force Q=0
    # because their P is fixed at 0, removing all reactive voltage support.
    # Instead they get explicit Q-limit constraints from their net.gen data.
    # -------------------------
    # Every unit gets a reactive limit: condensers their own Q range, every
    # other unit the power-factor cone. A unit under 1 MW that is not a
    # condenser used to get neither, and could supply unlimited Q (review 2.8).
    # A voltage-controlled unit (`net.gen`: a condenser, or a generator the
    # operator keeps on voltage control) has its own reactive range; it used
    # to get the cone whenever it had active power, unlike the real machine.
    cond_gens = [g for g in gen_name_list if g in condenser_q_max]
    pf_gens   = [g for g in gen_name_list if g not in set(cond_gens)]

    model.PF_set = Set(initialize=pf_gens)
    def pf_cone(m, g):
        return m.Qg_new[g] ** 2 <= m.tan_phi_sq * m.Pg_new[g] ** 2
    model.PF_cone = Constraint(model.PF_set, rule=pf_cone)

    # Q-limit constraints for synchronous condensers
    if cond_gens:
        model.CondSet = Set(initialize=cond_gens)
        model.Qg_cond_max = Param(model.CondSet, initialize={g: condenser_q_max[g] for g in cond_gens})
        model.Qg_cond_min = Param(model.CondSet, initialize={g: condenser_q_min[g] for g in cond_gens})
        model.QgCondUpper = Constraint(model.CondSet, rule=lambda m, g: m.Qg_new[g] <= m.Qg_cond_max[g])
        model.QgCondLower = Constraint(model.CondSet, rule=lambda m, g: m.Qg_new[g] >= m.Qg_cond_min[g])
    

    
    # Nominal shunt P and Q at 1 p.u. (the solved values scale with V², as in
    # pandapower); one entry per shunt index (see _shunt_data).
    shunt_name_list, shunt_bus_map, shunt_P_nom, shunt_Q_nom = _shunt_data(net)
    model.fixed_demand = _fixed_demand(net)    # storage, held at its set-point
    
    model.S = Set(initialize=shunt_name_list)
    model.shunt_bus = Param(model.S, initialize=shunt_bus_map)
    model.Qs_nom = Param(model.S, initialize=shunt_Q_nom)   # nominal Q (Mvar at V=1.0)
    model.Ps_nom = Param(model.S, initialize=shunt_P_nom)   # nominal P (MW at V=1.0), if any

    
    # ---------------------------------------------------
    # Step 3: Extract external grid data from pandapower
    # ---------------------------------------------------

    # List of external grid names — sanitise NaN (MATPOWER has no names) to "ExtGrid_0" etc.
    _raw_names = net.ext_grid['name'].tolist()
    ext_grid_name_list = [
        (n if (isinstance(n, str) and n.strip()) else f"ExtGrid_{i}")
        for i, n in enumerate(_raw_names)
    ]
    # Keep the sanitised names in the DataFrame so all downstream dicts stay consistent.
    net.ext_grid = net.ext_grid.copy()
    net.ext_grid['name'] = ext_grid_name_list
    net_base.ext_grid = net_base.ext_grid.copy()
    net_base.ext_grid['name'] = ext_grid_name_list

    # Dictionaries: name -> active/reactive power from the moment's power flow
    _ext_res = net.res_ext_grid if _has_results(net.res_ext_grid) else net_base.res_ext_grid
    ext_grid_data_p = {
        e: _finite_float(v, 0.0) for e, v in zip(ext_grid_name_list, _ext_res['p_mw'])
    } if len(_ext_res) else {e: 0.0 for e in ext_grid_name_list}
    ext_grid_data_q = {
        e: _finite_float(v, 0.0) for e, v in zip(ext_grid_name_list, _ext_res['q_mvar'])
    } if len(_ext_res) else {e: 0.0 for e in ext_grid_name_list}

    # Mapping: external grid name -> bus index
    ext_grid_bus_map = dict(zip(ext_grid_name_list, net_base.ext_grid['bus']))

    _pext_lo_map, _pext_hi_map = _exchange_bounds(net, ext_grid_name_list)

    def Pext_bounds_rule(m, e):
        return (_pext_lo_map.get(e, -200.0), _pext_hi_map.get(e, 200.0))

    def Qext_bounds_rule(m, e):
        return (-200.0, 200.0)
        
    # Set of all external grids
    model.Ext = Set(initialize=ext_grid_name_list)
    
    # Param: map ext_grid name -> bus
    model.ext_bus = Param(model.Ext, initialize=ext_grid_bus_map)
    
    model.Pext = Var(model.Ext, bounds=Pext_bounds_rule, initialize=ext_grid_data_p)
    model.Qext = Var(model.Ext, bounds=Qext_bounds_rule, initialize=ext_grid_data_q)
    # The connection's own capacity: an exchange cap applied later may tighten
    # it, never loosen it (main_backend._cap_exchange).
    model._ext_capacity = {e: ((_pext_lo_map.get(e, -200.0), _pext_hi_map.get(e, 200.0)), (-200.0, 200.0))
                           for e in ext_grid_name_list}
    # Fixed active and reactive injections (MW / Mvar)
    #model.Pext = Param(model.Ext, initialize=ext_grid_data_p)
    #model.Qext = Param(model.Ext, initialize=ext_grid_data_q)

        
    # Branch current base and limits (lines + transformers)
    branch_data = _branch_current_data(net)
        
    
    # ============================================================
    # --- Fixed transformer taps: set admittances from defaults ---
    # ============================================================
    # Use the same branches_list you created earlier (branch_data.keys()).
    branches_list = list(branch_data.keys())
    model.Branches = Set(initialize=branches_list, dimen=2)

    # Immutable admittance parameters (replaces 4*|Branches| fixed Var objects)
    yff_r_init: dict = {}
    yff_i_init: dict = {}
    yft_r_init: dict = {}
    yft_i_init: dict = {}
    for (i, j) in branches_list:
        if (i, j) in branch_to_trafo:
            trafo_idx = branch_to_trafo[(i, j)]
            t_key = _neutral_tap(net, trafo_idx)
        else:
            t_key = 1
        yff_r_init[(i, j)] = float(Yff_r[(i, j), t_key])
        yff_i_init[(i, j)] = float(Yff_i[(i, j), t_key])
        yft_r_init[(i, j)] = float(Yft_r[(i, j), t_key])
        yft_i_init[(i, j)] = float(Yft_i[(i, j), t_key])

    model.Yff_real_used = Param(model.Branches, initialize=yff_r_init)
    model.Yff_imag_used = Param(model.Branches, initialize=yff_i_init)
    model.Yft_real_used = Param(model.Branches, initialize=yft_r_init)
    model.Yft_imag_used = Param(model.Branches, initialize=yft_i_init)

    # ============================================================
    # --- 8. Branch current parameters (lines + trafos) ---
    # ============================================================
    model.Ibase_from_kA = Param(
        model.Branches,
        initialize={(i, j): branch_data[(i, j)]['Ibase_from_kA'] for (i, j) in branches_list},
        within=Reals
    )

    model.I_from_max = Param(
        model.Branches,
        initialize={(i, j): branch_data[(i, j)]['I_from_max'] for (i, j) in branches_list},
        within=Reals
    )

    _attach_bus_adjacency(model)
    model.active_balance = Constraint(model.B, rule=active_power_balance_rule)
    model.reactive_balance = Constraint(model.B, rule=reactive_power_balance_rule)

    _csm = float(current_safety_margin)
    # A cap the operator puts on a branch (a fraction of its rating), keyed by
    # bus pair like the branches themselves; it replaces the margin there.
    _caps = {tuple(sorted(k)): float(v) for k, v in (branch_limits or {}).items()}

    def _limit(i, j) -> float:
        return _caps.get(tuple(sorted((i, j))), _csm)

    def branch_current_from_rule(m, i, j):
        I_real = m.Yff_real_used[i,j]*m.V[i]*cos(m.theta[i]) - m.Yff_imag_used[i,j]*m.V[i]*sin(m.theta[i]) \
                 + m.Yft_real_used[i,j]*m.V[j]*cos(m.theta[j]) - m.Yft_imag_used[i,j]*m.V[j]*sin(m.theta[j])
        I_imag = m.Yff_real_used[i,j]*m.V[i]*sin(m.theta[i]) + m.Yff_imag_used[i,j]*m.V[i]*cos(m.theta[i]) \
                 + m.Yft_real_used[i,j]*m.V[j]*sin(m.theta[j]) + m.Yft_imag_used[i,j]*m.V[j]*cos(m.theta[j])
        current_pu_sq = I_real**2 + I_imag**2
        max_current_pu_sq = (m.I_from_max[i, j] / m.Ibase_from_kA[i, j])**2
        return current_pu_sq <= _limit(i, j) ** 2 * max_current_pu_sq

    # Each end of a branch once: `Branches` holds both orientations of every
    # branch, so the "from" end of (j, i) is the "to" end of (i, j). A "to"
    # family used to state every limit a second time — redundant for the
    # solver, and every excess paid twice once softened after an outage
    # (scopf). It stays, empty, for the code that reads both families.
    model.branch_current_from_limit = Constraint(model.Branches, rule=branch_current_from_rule)

    model.branch_current_to_limit = Constraint(model.Branches, rule=lambda m, i, j: Constraint.Skip)

    # --- Objective function (captures lambda_p / lambda_q from outer scope) ---
    def objective_rule(m):
        p_dev_sq = sum((m.Pg_new[g] - m.Pg_base[g])**2 for g in m.G)
        q_dev_sq = sum((m.Qg_new[g] - m.Qg_base[g])**2 for g in m.G)
        return lambda_p * p_dev_sq + lambda_q * q_dev_sq

    model.obj = Objective(rule=objective_rule, sense=minimize)

    # A set-point outside its unit's range used to make IPOPT raise in Fold 2
    # ("trivially infeasible variable"), answered as a bare HTTP 500.
    checked = _checked_pins(model, fixed_setpoints)
    model._checked_fixed_setpoints = checked
    if checked:
        for _name, _mw in checked.items():
            if _name in model.G:
                model.Pg_new[_name].fix(float(_mw))
            elif _name in model.Ext:
                model.Pext[_name].fix(float(_mw))
    return model


def solve_opf_model(model: ConcreteModel, fixed_setpoints: dict | None = None):
    """Solve a built AC-OPF model with Fold 1 (base dispatch fixed) → Fold 2 (flexibility enabled)."""
    opt = SolverFactory('ipopt')
    checked = (getattr(model, "_checked_fixed_setpoints", None)
               if fixed_setpoints is None else _checked_pins(model, fixed_setpoints))

    # =====================================================
    # FOLD 1 — FIX GENERATION
    # =====================================================
    logger.debug("Fold 1: Checking feasibility with base generation fixed")

    try:
        for g in model.G:
            p_pin = float(checked[g]) if (checked and g in checked) else value(model.Pg_base[g])
            model.Pg_new[g].fix(p_pin)
            model.Qg_new[g].fix(value(model.Qg_base[g]))
        if checked:
            for _name, _mw in checked.items():
                if _name in model.Ext:
                    model.Pext[_name].fix(float(_mw))

        res1 = opt.solve(model, tee=False)
        tc1 = res1.solver.termination_condition

        if tc1 == TerminationCondition.optimal:
            logger.debug("Base dispatch is feasible — no flexibility applied.")
            return res1, model

    except Exception as e:
        logger.debug("Fold 1 failed with exception: %s", e)

    # =====================================================
    # FOLD 2 — UNFIX GENERATION
    # =====================================================
    logger.debug("Fold 2: Dispatch infeasible — enabling flexibility")

    for g in model.G:
        model.Pg_new[g].unfix()
        model.Qg_new[g].unfix()

    # Re-apply user-specified fixed setpoints — these elements remain pinned
    # throughout Fold 2 so only the other generators are free to redispatch.
    if checked:
        for _name, _mw in checked.items():
            if _name in model.G:
                model.Pg_new[_name].fix(float(_mw))
            elif _name in model.Ext:
                model.Pext[_name].fix(float(_mw))

    try:
        res2 = opt.solve(model, tee=False)
        tc2 = res2.solver.termination_condition

        if tc2 == TerminationCondition.optimal:
            logger.debug("Flex optimization converged optimally.")
        else:
            logger.debug("Flex optimization failed (termination = %s)", tc2)

    except Exception as e:
        logger.debug("Fold 2 solver raised an exception: %s", e)
        res2 = None

    return res2, model


def optimization_model_base(net, net_base, Yff_r, Yff_i, Yft_r, Yft_i, TAPS, trafo_ranges, trafo_defaults, branch_to_trafo,
                            missing_substation=None, opf_vm_lower: float = 0.95, opf_vm_upper: float = 1.05,
                            lambda_p: float = 0.01, lambda_q: float = 0.001,
                            pg_max_overrides: dict = None, pg_min_overrides: dict = None,
                            min_power_factor: float = 0.95,
                            current_safety_margin: float = 0.9,
                            fixed_setpoints: dict = None,
                            vm_upper_per_bus: dict = None,
                            vm_lower_per_bus: dict = None,
                            branch_limits: dict = None,
                            load_flex: dict = None):
    model = build_opf_model(
        net, net_base, Yff_r, Yff_i, Yft_r, Yft_i, TAPS, trafo_ranges, trafo_defaults, branch_to_trafo,
        missing_substation=missing_substation, opf_vm_lower=opf_vm_lower, opf_vm_upper=opf_vm_upper,
        lambda_p=lambda_p, lambda_q=lambda_q, pg_max_overrides=pg_max_overrides,
        pg_min_overrides=pg_min_overrides, min_power_factor=min_power_factor,
        current_safety_margin=current_safety_margin, fixed_setpoints=fixed_setpoints,
        vm_upper_per_bus=vm_upper_per_bus, vm_lower_per_bus=vm_lower_per_bus,
        branch_limits=branch_limits, load_flex=load_flex,
    )
    return solve_opf_model(model, fixed_setpoints=model._checked_fixed_setpoints)



def _has_results(res) -> bool:
    return res is not None and not res.empty and bool(pd.notna(res["p_mw"]).all())


def _ext_grid_before(net, net_base, default=None) -> tuple:
    """The external grid's exchange before redispatch (MW, Mvar): the power
    flow of `net`, the moment as studied (loads scaled), else of `net_base`.

    `net_base` is the moment before load scaling: with a scaling other than
    1 its exchange is not the state the dispatch moved from.
    """
    for candidate in (net, net_base):
        res = getattr(candidate, "res_ext_grid", None)
        if _has_results(res):
            return float(res["p_mw"].values[0]), float(res["q_mvar"].values[0])
    return default, default


def prepare_regulation_df_rsa(model, net, net_base, ts):
    """
    Prepare a DataFrame with generator and external grid regulation results.

    Parameters
    ----------
    model : Pyomo model
        Optimized model containing Pg_new, Pg_base, Qg_new, Qg_base, Pext, Qext
    net : pandapower network
        The moment as studied (loads scaled), with its power flow: the
        external grid's exchange before redispatch
    net_base : pandapower network
        The same moment before load scaling; its power flow is used only
        when `net` has none
    ts : str or pd.Timestamp
        Current timestamp for the results

    Returns
    -------
    pd.DataFrame
        DataFrame containing regulation results
    """
    records = []

    # --- Generators regulation ---
    for g in model.G:
        Pg_new_val = value(model.Pg_new[g])
        Pg_base_val = value(model.Pg_base[g])
        Qg_new_val = value(model.Qg_new[g])
        Qg_base_val = value(model.Qg_base[g])

        records.append({
            "timestamp": str(ts),
            "element": g,
            "type": "Generator",
            "Pg_base": Pg_base_val,
            "Pg_new": Pg_new_val,
            "Pg_up": max(Pg_new_val - Pg_base_val, 0),
            "Pg_down": max(Pg_base_val - Pg_new_val, 0),
            "Qg_base": Qg_base_val,
            "Qg_new": Qg_new_val,
            "Qg_up": max(Qg_new_val - Qg_base_val, 0),
            "Qg_down": max(Qg_base_val - Qg_new_val, 0),
        })

    # --- External grid regulation (use actual ext_grid name from network) ---
    _ext_name = next(iter(model.Ext))  # use Pyomo's own key to avoid None/NaN mismatch
    Pext_new_val = value(model.Pext[_ext_name])
    Qext_new_val = value(model.Qext[_ext_name])
    Pext_base_val, Qext_base_val = _ext_grid_before(net, net_base)
    if Pext_base_val is None:              # no converged power flow: no "before", no change claimed
        Pext_base_val, Qext_base_val = Pext_new_val, Qext_new_val

    records.append({
        "timestamp": str(ts),
        "element": str(_ext_name) if _ext_name is not None else "Ext_Grid",
        "type": "External Grid",
        "Pg_base": Pext_base_val,
        "Pg_new": Pext_new_val,
        "Pg_up": max(Pext_new_val - Pext_base_val, 0),
        "Pg_down": max(Pext_base_val - Pext_new_val, 0),
        "Qg_base": Qext_base_val,
        "Qg_new": Qext_new_val,
        "Qg_up": max(Qext_new_val - Qext_base_val, 0),
        "Qg_down": max(Qext_base_val - Qext_new_val, 0),
    })

    # Convert to DataFrame
    df = pd.DataFrame(records)
    return df


def prepare_regulation_df_ca(model, net, ts, outage_type, outage_element_index):
    """
    Prepare a DataFrame with generator and external grid regulation results.

    Parameters
    ----------
    model : Pyomo model
        Optimized model containing Pg_new, Pg_base, Qg_new, Qg_base, Pext, Qext
    net : pandapower network
        Network with base values for external grids
    timestamp : str or pd.Timestamp
        Current timestamp for the results

    Returns
    -------
    pd.DataFrame
        DataFrame containing regulation results
    """
    records = []

    # --- Generators regulation ---
    for g in model.G:
        Pg_new_val = value(model.Pg_new[g])
        Pg_base_val = value(model.Pg_base[g])
        Qg_new_val = value(model.Qg_new[g])
        Qg_base_val = value(model.Qg_base[g])

        records.append({
            "timestamp": str(ts),
            "element": g,
            "type": "Generator",
            "Pg_base": Pg_base_val,
            "Pg_new": Pg_new_val,
            "Pg_up": max(Pg_new_val - Pg_base_val, 0),
            "Pg_down": max(Pg_base_val - Pg_new_val, 0),
            "Qg_base": Qg_base_val,
            "Qg_new": Qg_new_val,
            "Qg_up": max(Qg_new_val - Qg_base_val, 0),
            "Qg_down": max(Qg_base_val - Qg_new_val, 0),
            "outage_type": outage_type,
            "outage_element_index": outage_element_index,

        })

    # --- External grid regulation (use actual ext_grid name from network) ---
    _ext_name = next(iter(model.Ext))  # use Pyomo's own key to avoid None/NaN mismatch
    Pext_new_val = value(model.Pext[_ext_name])
    Qext_new_val = value(model.Qext[_ext_name])
    Pext_base_val = net.res_ext_grid['p_mw'].values[0]
    Qext_base_val = net.res_ext_grid['q_mvar'].values[0]

    records.append({
        "timestamp": str(ts),
        "element": str(_ext_name) if _ext_name is not None else "Ext_Grid",
        "type": "External Grid",
        "Pg_base": Pext_base_val,
        "Pg_new": Pext_new_val,
        "Pg_up": max(Pext_new_val - Pext_base_val, 0),
        "Pg_down": max(Pext_base_val - Pext_new_val, 0),
        "Qg_base": Qext_base_val,
        "Qg_new": Qext_new_val,
        "Qg_up": max(Qext_new_val - Qext_base_val, 0),
        "Qg_down": max(Qext_base_val - Qext_new_val, 0),
        "outage_type": outage_type,
        "outage_element_index": outage_element_index,
    })

    # Convert to DataFrame
    df = pd.DataFrame(records)
    return df


def get_admittance_parameters(database_admittance, ele_index):
    
    # Extract variables
    Yff_r           = database_admittance[ele_index]["Yff_r"]
    Yff_i           = database_admittance[ele_index]["Yff_i"]
    Yft_r           = database_admittance[ele_index]["Yft_r"]
    Yft_i           = database_admittance[ele_index]["Yft_i"]
    TAPS            = database_admittance[ele_index]["TAPS"]
    trafo_ranges    = database_admittance[ele_index]["trafo_ranges"]
    trafo_defaults  = database_admittance[ele_index]["trafo_defaults"]
    branch_to_trafo = database_admittance[ele_index]["branch_to_trafo"]

    return  Yff_r, Yff_i, Yft_r, Yft_i, TAPS, trafo_ranges, trafo_defaults, branch_to_trafo


def extract_post_opf_voltages(model, net) -> dict:
    """Extract post-OPF bus voltage magnitudes from a solved Pyomo model.

    Parameters
    ----------
    model : pyomo.ConcreteModel
        Solved model whose ``V`` variables hold the optimized voltage magnitudes.
    net : pandapowerNet
        Network used to resolve bus indices to human-readable names via
        ``net.bus['name']``.

    Returns
    -------
    dict
        Keys:
        - ``bus_voltages_post_opf``: list of ``{bus, bus_name, vm_pu}`` records.
        - ``excluded_buses_post_opf``: list of ``{bus, bus_name, reason}`` records.
        - ``excluded_bus_count_post_opf``: integer count of excluded bus records.
        - ``opf_vm_lower_used``: lower voltage bound applied inside the OPF (p.u.).
        - ``opf_vm_upper_used``: upper voltage bound applied inside the OPF (p.u.).
    """
    def _bus_name(bus_idx: int) -> str:
        return _bus_label(net, bus_idx)

    bus_voltages = []
    excluded_buses = []
    model_buses = {int(b) for b in model.B}

    # Buses omitted from model.B are still reported so callers/LLMs can explain why.
    for idx in net.bus.index:
        b = int(idx)
        if b in model_buses:
            continue
        if "in_service" in net.bus.columns and not bool(net.bus.at[idx, "in_service"]):
            reason = "out_of_service"
        else:
            reason = "not_in_model_bus_set"
        excluded_buses.append({"bus": b, "bus_name": _bus_name(b), "reason": reason})

    for b in sorted(model.B):
        # Some buses can remain structurally disconnected in uploaded/custom
        # admittance cases, leaving V[b] uninitialized after solve.
        v = value(model.V[b], exception=False)
        if v is None:
            excluded_buses.append({"bus": int(b), "bus_name": _bus_name(int(b)), "reason": "uninitialized_voltage"})
            continue
        if not np.isfinite(v):
            excluded_buses.append({"bus": int(b), "bus_name": _bus_name(int(b)), "reason": "non_finite_voltage"})
            continue
        bus_voltages.append({"bus": int(b), "bus_name": _bus_name(int(b)), "vm_pu": round(float(v), 6)})

    vm_lower, vm_upper = getattr(model, "_opf_band", (None, None))

    return {
        "bus_voltages_post_opf": bus_voltages,
        "excluded_buses_post_opf": excluded_buses,
        "excluded_bus_count_post_opf": len(excluded_buses),
        "opf_vm_lower_used": float(vm_lower) if vm_lower is not None else 0.95,
        "opf_vm_upper_used": float(vm_upper) if vm_upper is not None else 1.05,
    }


def extract_post_opf_voltages_scenario(
    model,
    net,
    scenario_idx: int = 0,
    display_vm_lower: float | None = None,
    display_vm_upper: float | None = None,
) -> dict:
    """Extract post-OPF bus voltages from a scenario-indexed model.

    Uses one representative scenario (default k=0) for UI-compatible output.

    When scenario relaxations are enabled, the model variable bounds can be wider
    than the requested OPF security limits. The optional display_vm_* arguments let
    the caller expose the enforced security limits in the UI instead of the relaxed
    internal box.
    """
    def _bus_name(bus_idx: int) -> str:
        return _bus_label(net, bus_idx)

    bus_voltages = []
    excluded_buses = []
    model_buses = {int(b) for b in model.B}

    for idx in net.bus.index:
        b = int(idx)
        if b in model_buses:
            continue
        if "in_service" in net.bus.columns and not bool(net.bus.at[idx, "in_service"]):
            reason = "out_of_service"
        else:
            reason = "not_in_model_bus_set"
        excluded_buses.append({"bus": b, "bus_name": _bus_name(b), "reason": reason})

    for b in sorted(model.B):
        v = value(model.V[b, scenario_idx], exception=False)
        if v is None:
            excluded_buses.append({"bus": int(b), "bus_name": _bus_name(int(b)), "reason": "uninitialized_voltage"})
            continue
        if not np.isfinite(v):
            excluded_buses.append({"bus": int(b), "bus_name": _bus_name(int(b)), "reason": "non_finite_voltage"})
            continue
        bus_voltages.append({"bus": int(b), "bus_name": _bus_name(int(b)), "vm_pu": round(float(v), 6)})

    first_b = next(iter(model.B))
    vm_lower = display_vm_lower if display_vm_lower is not None else model.V[first_b, scenario_idx].lb
    vm_upper = display_vm_upper if display_vm_upper is not None else model.V[first_b, scenario_idx].ub

    return {
        "bus_voltages_post_opf": bus_voltages,
        "excluded_buses_post_opf": excluded_buses,
        "excluded_bus_count_post_opf": len(excluded_buses),
        "opf_vm_lower_used": float(vm_lower) if vm_lower is not None else 0.95,
        "opf_vm_upper_used": float(vm_upper) if vm_upper is not None else 1.05,
    }


def scenario_curtailment(model, tol: float = 0.01) -> dict:
    """Renewable output the scenario plan curtails, per unit and scenario.

    In scenario k a unit injects ``Pinj[g, k] ≤ min(Pg_new[g], xi[g, k])``;
    unaided it would inject that minimum. The difference is curtailment the
    plan relies on — free in the objective and absent from the dispatch, which
    reports setpoints (code review 2.5). Reported, not priced: what curtailment
    costs differs by operator and system.

    ``tol`` (10 kW) sits above solver noise: injection is rewarded only at
    1e-6 per MW, so the interior-point solution stops ~1 kW below the limit in
    most scenarios, which is not curtailment anyone decided.
    """
    scenarios = list(model.K)
    per_unit: dict = {}
    worst_total = 0.0
    with_curtailment = 0
    for k in scenarios:
        total = 0.0
        for g in model.G:
            available = min(float(value(model.Pg_new[g])), float(value(model.xi[g, k])))
            cut = max(available - float(value(model.Pinj[g, k])), 0.0)
            if cut > tol:
                per_unit.setdefault(str(g), []).append(cut)
                total += cut
        if total > tol:
            with_curtailment += 1
        worst_total = max(worst_total, total)
    return {
        "n_scenarios": len(scenarios),
        "scenarios_with_curtailment": with_curtailment,
        "share_of_scenarios": round(with_curtailment / len(scenarios), 4) if scenarios else 0.0,
        "max_total_mw": round(worst_total, 4),
        "by_unit": [
            {"unit": g, "scenarios": len(v), "max_mw": round(max(v), 4), "mean_mw": round(sum(v) / len(v), 4)}
            for g, v in sorted(per_unit.items(), key=lambda kv: -max(kv[1]))
        ],
    }


def scenario_optimization_model_base(
    net,
    net_base,
    Yff_r,
    Yff_i,
    Yft_r,
    Yft_i,
    TAPS,
    trafo_ranges,
    trafo_defaults,
    branch_to_trafo,
    xi_by_gen: dict,
    load_multipliers: list,
    opf_vm_lower: float = 0.95,
    opf_vm_upper: float = 1.05,
    lambda_p: float = 0.01,
    lambda_q: float = 0.001,
    pg_max_overrides: dict = None,
    pg_min_overrides: dict = None,
    min_power_factor: float = 0.95,
    current_safety_margin: float = 0.9,
    fixed_setpoints: dict = None,
    allowed_violation_fraction: float = 0.0,
    warm_start: dict | None = None,
    max_slack_mw: float | None = None,
):
    """Scenario-based AC-OPF with shared dispatch and scenario-indexed PF states.

    Formulation notes:
    - Shared first-stage decisions: Pg_new[g], Qg_new[g].
    - Scenario variables: V[b,k], theta[b,k], Pinj[g,k], Pext[e,k], Qext[e,k].
    - Units without a resource series inject Pg_new[g] in every scenario.
    - Renewable min(P_new, xi) is represented with Pinj[g,k] <= Pg_new[g]
      and Pinj[g,k] <= xi[g,k]. A tiny objective reward on Pinj encourages
      the optimizer to hit the active bound, reproducing min() behavior.
    - Optional discard mode uses a continuous indicator relaxation z[k] with
      a scenario budget (sum z <= frac*K) to stay compatible with IPOPT.
    """
    model = ConcreteModel()
    # The admittances are per-unit on the network's own base, so flows convert
    # to MW / Mvar by it — not by a hard-coded 100 MVA (code review 2.10).
    model.Sbase = Param(initialize=float(net.sn_mva))

    # Core index sets.
    if "in_service" in net.bus.columns:
        bus_indices = [int(i) for i in net.bus.index if bool(net.bus.at[i, "in_service"])]
    else:
        bus_indices = [int(i) for i in net.bus.index]
    for _sb in net.ext_grid["bus"].tolist() if "bus" in net.ext_grid.columns else []:
        _sb_i = int(_sb)
        if _sb_i not in bus_indices:
            bus_indices.append(_sb_i)
    model.B = Set(initialize=bus_indices)
    K = max(1, len(load_multipliers))
    model.K = Set(initialize=list(range(K)))

    # Base solved state for initialization.
    vm_pu_map = {}
    va_rad_map = {}
    for idx in net.bus.index:
        b = int(idx)
        vm_pu_map[b] = float(net.res_bus.at[idx, 'vm_pu'])
        va_rad_map[b] = math.radians(float(net.res_bus.at[idx, 'va_degree']))

    # Loads, one entry per load index (see _load_data).
    load_name_list, load_data_p, load_data_q, load_bus_map = _load_data(net)
    model.L = Set(initialize=load_name_list)
    model.Pl0 = Param(model.L, initialize=load_data_p)
    model.Ql0 = Param(model.L, initialize=load_data_q)
    model.load_bus = Param(model.L, initialize=load_bus_map)

    # Generator naming conventions (must match optimization_model_base).
    def _sgen_name(row, idx) -> str:
        key_col = "substation_name" if "substation_name" in net.sgen.columns else "name"
        raw = row.get(key_col, None)
        s = str(raw).strip() if raw is not None else ""
        return s if s else f"sgen_{idx}"

    def _gen_name(row, idx) -> str:
        raw = row.get("name", None)
        s = str(raw).strip() if raw is not None else ""
        return s if s else f"Gen_bus{int(row.get('bus', idx))}"

    gen_name_list = []
    P_base_data = {}
    Q_base_data = {}
    gen_bus_map = {}
    condenser_q_max = {}
    true_condensers: set = set()
    condenser_q_min = {}

    if not net.sgen.empty:
        for idx, row in net.sgen.iterrows():
            if not _unit_in_service(net, row):
                continue  # out of service, or on an out-of-service bus (review 2.9)
            name = _sgen_name(row, idx)
            gen_name_list.append(name)
            res_p = net.res_sgen.at[idx, "p_mw"] if (not net.res_sgen.empty and idx in net.res_sgen.index) else float(row.get("p_mw", 0.0))
            res_q = net.res_sgen.at[idx, "q_mvar"] if (not net.res_sgen.empty and idx in net.res_sgen.index) else float(row.get("q_mvar", 0.0))
            P_base_data[name] = float(res_p)
            Q_base_data[name] = float(res_q)
            gen_bus_map[name] = int(row["bus"])

    if not net.gen.empty:
        for idx, row in net.gen.iterrows():
            if not _unit_in_service(net, row):
                continue  # out of service, or on an out-of-service bus (review 2.9)
            name = _gen_name(row, idx)
            if name in gen_name_list:
                continue
            gen_name_list.append(name)
            res_p = net.res_gen.at[idx, "p_mw"] if (not net.res_gen.empty and idx in net.res_gen.index) else float(row.get("p_mw", 0.0))
            res_q = net.res_gen.at[idx, "q_mvar"] if (not net.res_gen.empty and idx in net.res_gen.index) else float(row.get("q_mvar", 0.0))
            try:
                mxq = float(row.get("max_q_mvar", 50.0))
                mxq = mxq if not math.isnan(mxq) else 50.0
            except (TypeError, ValueError):
                mxq = 50.0
            try:
                mnq = float(row.get("min_q_mvar", -50.0))
                mnq = mnq if not math.isnan(mnq) else -50.0
            except (TypeError, ValueError):
                mnq = -50.0
            condenser_q_max[name] = mxq
            condenser_q_min[name] = mnq
            if _is_condenser(row):
                true_condensers.add(name)
            res_q = max(mnq, min(mxq, float(res_q)))
            P_base_data[name] = float(res_p)
            Q_base_data[name] = float(res_q)
            gen_bus_map[name] = int(row["bus"])

    _pg_max_all = _extract_pg_max(net)
    Pg_max_data = {g: _pg_max_all.get(g, 0.001) for g in gen_name_list}
    Pg_min_data = {g: 0.0 for g in gen_name_list}

    for g in true_condensers:
        Pg_max_data[g] = 0.0
    for g in _fixed_output_units(net) & set(gen_name_list):
        Pg_min_data[g] = Pg_max_data[g] = P_base_data[g]

    if pg_max_overrides:
        Pg_max_data.update(pg_max_overrides)
    if pg_min_overrides:
        Pg_min_data.update(pg_min_overrides)

    model.G = Set(initialize=gen_name_list)
    model.Pg_base = Param(model.G, initialize=P_base_data)
    model.Pg_min = Param(model.G, initialize=Pg_min_data)
    model.Pg_max = Param(model.G, initialize=Pg_max_data)
    model.Qg_base = Param(model.G, initialize=Q_base_data)
    model.gen_bus = Param(model.G, initialize=gen_bus_map)

    # Shared first-stage decisions.
    def pg_bounds_rule(m, g):
        return (m.Pg_min[g], m.Pg_max[g])
    model.Pg_new = Var(model.G, bounds=pg_bounds_rule)
    model.Qg_new = Var(model.G)

    PF_min = min_power_factor
    tan_phi = math.tan(math.acos(PF_min))
    model.tan_phi_sq = Param(initialize=tan_phi ** 2)
    cond_gens = [g for g in gen_name_list if g in condenser_q_max]   # own range (see the base model)
    pf_gens = [g for g in gen_name_list if g not in set(cond_gens)]  # review 2.8
    model.PF_set = Set(initialize=pf_gens)
    model.PF_cone = Constraint(model.PF_set, rule=lambda m, g: m.Qg_new[g] ** 2 <= m.tan_phi_sq * m.Pg_new[g] ** 2)
    if cond_gens:
        model.CondSet = Set(initialize=cond_gens)
        model.Qg_cond_max = Param(model.CondSet, initialize={g: condenser_q_max[g] for g in cond_gens})
        model.Qg_cond_min = Param(model.CondSet, initialize={g: condenser_q_min[g] for g in cond_gens})
        model.QgCondUpper = Constraint(model.CondSet, rule=lambda m, g: m.Qg_new[g] <= m.Qg_cond_max[g])
        model.QgCondLower = Constraint(model.CondSet, rule=lambda m, g: m.Qg_new[g] >= m.Qg_cond_min[g])

    # Shunts.
    shunt_name_list, shunt_bus_map, shunt_P_nom, shunt_Q_nom = _shunt_data(net)
    model.fixed_demand = _fixed_demand(net)    # storage, held at its set-point
    model.S = Set(initialize=shunt_name_list)
    model.shunt_bus = Param(model.S, initialize=shunt_bus_map)
    model.Qs_nom = Param(model.S, initialize=shunt_Q_nom)
    model.Ps_nom = Param(model.S, initialize=shunt_P_nom)

    # External grid.
    _raw_names = net.ext_grid['name'].tolist()
    ext_grid_name_list = [
        (n if (isinstance(n, str) and n.strip()) else f"ExtGrid_{i}")
        for i, n in enumerate(_raw_names)
    ]
    net.ext_grid = net.ext_grid.copy()
    net.ext_grid['name'] = ext_grid_name_list
    net_base.ext_grid = net_base.ext_grid.copy()
    net_base.ext_grid['name'] = ext_grid_name_list

    ext_grid_bus_map = dict(zip(ext_grid_name_list, net_base.ext_grid['bus']))
    _pext_lo_map, _pext_hi_map = _exchange_bounds(net, ext_grid_name_list)

    model.Ext = Set(initialize=ext_grid_name_list)
    model.ext_bus = Param(model.Ext, initialize=ext_grid_bus_map)
    if max_slack_mw is not None:
        # The study's exchange cap, within the connection's own capacity.
        cap = abs(float(max_slack_mw))
        _pext_lo_map = {e: max(_pext_lo_map.get(e, -200.0), -cap) for e in ext_grid_name_list}
        _pext_hi_map = {e: min(_pext_hi_map.get(e, 200.0), cap) for e in ext_grid_name_list}
    model.Pext = Var(model.Ext, model.K, bounds=lambda m, e, k: (_pext_lo_map.get(e, -200.0), _pext_hi_map.get(e, 200.0)))
    model.Qext = Var(model.Ext, model.K, bounds=lambda m, e, k: (-200.0, 200.0))

    # Branch and admittance data.
    branch_data = _branch_current_data(net)
    branches_list = list(branch_data.keys())
    model.Branches = Set(initialize=branches_list, dimen=2)

    # Fixed admittance values by branch.
    Yff_real_used = {}
    Yff_imag_used = {}
    Yft_real_used = {}
    Yft_imag_used = {}
    for (i, j) in branches_list:
        if (i, j) in branch_to_trafo:
            trafo_idx = branch_to_trafo[(i, j)]
            t_default = _neutral_tap(net, trafo_idx)
        else:
            t_default = 1
        Yff_real_used[(i, j)] = float(Yff_r[(i, j), t_default])
        Yff_imag_used[(i, j)] = float(Yff_i[(i, j), t_default])
        Yft_real_used[(i, j)] = float(Yft_r[(i, j), t_default])
        Yft_imag_used[(i, j)] = float(Yft_i[(i, j), t_default])

    model.Yff_real_used = Param(model.Branches, initialize=Yff_real_used)
    model.Yff_imag_used = Param(model.Branches, initialize=Yff_imag_used)
    model.Yft_real_used = Param(model.Branches, initialize=Yft_real_used)
    model.Yft_imag_used = Param(model.Branches, initialize=Yft_imag_used)
    model.Ibase_from_kA = Param(model.Branches, initialize={(i, j): branch_data[(i, j)]['Ibase_from_kA'] for (i, j) in branches_list}, within=Reals)
    model.I_from_max = Param(model.Branches, initialize={(i, j): branch_data[(i, j)]['I_from_max'] for (i, j) in branches_list}, within=Reals)

    # Scenario uncertainty parameters.
    model.load_mult = Param(model.K, initialize={k: float(load_multipliers[k]) for k in range(K)})
    xi_init = {}
    for g in gen_name_list:
        vals = xi_by_gen.get(g, None)
        if vals is None:
            vals = [float(Pg_max_data.get(g, 0.0))] * K
        for k in range(K):
            xi_init[(g, k)] = float(vals[k])
    model.xi = Param(model.G, model.K, initialize=xi_init)

    # Voltage/angle and injection variables.
    V_min = opf_vm_lower
    V_max = opf_vm_upper
    allow_frac = max(0.0, float(allowed_violation_fraction))
    if allow_frac > 0.0:
        big_m_v = 0.20
        model.V = Var(model.B, model.K, bounds=(V_min - big_m_v, V_max + big_m_v))
        model.z = Var(model.K, bounds=(0.0, 1.0))
        model.v_up_relaxed = Constraint(model.B, model.K, rule=lambda m, b, k: m.V[b, k] <= V_max + big_m_v * m.z[k])
        model.v_lo_relaxed = Constraint(model.B, model.K, rule=lambda m, b, k: m.V[b, k] >= V_min - big_m_v * m.z[k])
        model.violation_budget = Constraint(expr=sum(model.z[k] for k in model.K) <= allow_frac * K)
    else:
        model.V = Var(model.B, model.K, bounds=(V_min, V_max))
    model.theta = Var(model.B, model.K, bounds=(-math.pi, math.pi))
    model.Pinj = Var(model.G, model.K, within=NonNegativeReals)

    # Renewable min(P_new, xi) envelope.
    model.pinj_le_dispatch = Constraint(model.G, model.K, rule=lambda m, g, k: m.Pinj[g, k] <= m.Pg_new[g])
    model.pinj_le_resource = Constraint(model.G, model.K, rule=lambda m, g, k: m.Pinj[g, k] <= m.xi[g, k])
    # A unit without an uncertain resource (no series in `xi_by_gen`: every
    # voltage-controlled unit) injects its dispatch in every scenario. Its
    # recourse used to be free — Pinj ≤ min(Pg, Pmax) let it cut output in any
    # scenario at no cost — so the shared dispatch was only an upper bound.
    model.G_firm = Set(initialize=[g for g in gen_name_list if g not in xi_by_gen])
    model.pinj_firm = Constraint(model.G_firm, model.K, rule=lambda m, g, k: m.Pinj[g, k] == m.Pg_new[g])

    # Slack reference per scenario.
    slack_bus = int(net.ext_grid['bus'].iloc[0])
    for k in model.K:
        model.theta[slack_bus, k].fix(va_rad_map[slack_bus])
        _fix_slack_voltage(model.V[slack_bus, k], vm_pu_map[slack_bus])

    # Scenario AC balance constraints (O(|B|+|E|) via precomputed adjacency maps).
    _attach_bus_adjacency(model)

    def active_balance_rule(m, b, k):
        p_gen = sum(m.Pinj[g, k] for g in m._gens_at.get(b, ()))
        p_ext = sum(m.Pext[e, k] for e in m._ext_at.get(b, ()))
        p_load = sum(m.Pl0[l] * m.load_mult[k] for l in m._loads_at.get(b, ()))
        p_sh = sum(m.Ps_nom[s] * (m.V[b, k] ** 2) for s in m._shunts_at.get(b, ()))
        p_inj = p_gen + p_ext - p_load - p_sh
        p_flow = sum(
            m.V[i, k] ** 2 * m.Yff_real_used[i, j]
            + m.V[i, k] * m.V[j, k] * (
                m.Yft_real_used[i, j] * cos(m.theta[i, k] - m.theta[j, k])
                + m.Yft_imag_used[i, j] * sin(m.theta[i, k] - m.theta[j, k])
            )
            for (i, j) in m._branches_from.get(b, ())
        )
        expr = p_inj == p_flow * m.Sbase
        if isinstance(expr, (bool, np.bool_)):
            return Constraint.Feasible if expr else Constraint.Infeasible
        return expr

    def reactive_balance_rule(m, b, k):
        q_gen = sum(m.Qg_new[g] for g in m._gens_at.get(b, ()))
        q_ext = sum(m.Qext[e, k] for e in m._ext_at.get(b, ()))
        q_load = sum(m.Ql0[l] * m.load_mult[k] for l in m._loads_at.get(b, ()))
        q_sh = sum(m.Qs_nom[s] * (m.V[b, k] ** 2) for s in m._shunts_at.get(b, ()))
        q_inj = q_gen + q_ext - q_load - q_sh
        q_flow = sum(
            - m.V[i, k] ** 2 * m.Yff_imag_used[i, j]
            - m.V[i, k] * m.V[j, k] * (
                m.Yft_imag_used[i, j] * cos(m.theta[i, k] - m.theta[j, k])
                - m.Yft_real_used[i, j] * sin(m.theta[i, k] - m.theta[j, k])
            )
            for (i, j) in m._branches_from.get(b, ())
        )
        expr = q_inj == q_flow * m.Sbase
        if isinstance(expr, (bool, np.bool_)):
            return Constraint.Feasible if expr else Constraint.Infeasible
        return expr

    model.active_balance = Constraint(model.B, model.K, rule=active_balance_rule)
    model.reactive_balance = Constraint(model.B, model.K, rule=reactive_balance_rule)

    _csm = float(current_safety_margin)

    def branch_current_from_rule(m, i, j, k):
        I_real = (
            m.Yff_real_used[i, j] * m.V[i, k] * cos(m.theta[i, k])
            - m.Yff_imag_used[i, j] * m.V[i, k] * sin(m.theta[i, k])
            + m.Yft_real_used[i, j] * m.V[j, k] * cos(m.theta[j, k])
            - m.Yft_imag_used[i, j] * m.V[j, k] * sin(m.theta[j, k])
        )
        I_imag = (
            m.Yff_real_used[i, j] * m.V[i, k] * sin(m.theta[i, k])
            + m.Yff_imag_used[i, j] * m.V[i, k] * cos(m.theta[i, k])
            + m.Yft_real_used[i, j] * m.V[j, k] * sin(m.theta[j, k])
            + m.Yft_imag_used[i, j] * m.V[j, k] * cos(m.theta[j, k])
        )
        current_pu_sq = I_real ** 2 + I_imag ** 2
        max_current_pu_sq = (m.I_from_max[i, j] / m.Ibase_from_kA[i, j]) ** 2
        return current_pu_sq <= _csm ** 2 * max_current_pu_sq

    model.branch_current_from_limit = Constraint(model.Branches, model.K, rule=branch_current_from_rule)
    # Each end once (both orientations are in Branches); kept empty for code that reads both families.
    model.branch_current_to_limit = Constraint(model.Branches, model.K, rule=lambda m, i, j, k: Constraint.Skip)

    # Optional fixed setpoints.
    if fixed_setpoints:
        for _name, _mw in fixed_setpoints.items():
            if _name in model.G:
                model.Pg_new[_name].fix(float(_mw))

    # Warm-start.
    if warm_start:
        ws_pg = warm_start.get("Pg_new", {})
        ws_qg = warm_start.get("Qg_new", {})
        ws_v = warm_start.get("V", {})
        ws_th = warm_start.get("theta", {})
        for g in model.G:
            if g in ws_pg:
                model.Pg_new[g].value = float(ws_pg[g])
            else:
                model.Pg_new[g].value = float(value(model.Pg_base[g]))
            if g in ws_qg:
                model.Qg_new[g].value = float(ws_qg[g])
            else:
                model.Qg_new[g].value = float(value(model.Qg_base[g]))
            for k in model.K:
                model.Pinj[g, k].value = min(float(model.Pg_new[g].value), float(value(model.xi[g, k])))
        for b in model.B:
            v0 = float(ws_v.get(b, vm_pu_map[b]))
            t0 = float(ws_th.get(b, va_rad_map[b]))
            for k in model.K:
                model.V[b, k].value = v0
                model.theta[b, k].value = t0
        for e in model.Ext:
            base_p, base_q = _ext_grid_before(net, net_base, default=0.0)
            for k in model.K:
                model.Pext[e, k].value = base_p
                model.Qext[e, k].value = base_q

    # Objective: same redispatch effort as deterministic OPF + tiny Pinj reward.
    pinj_reward = 1e-6
    z_pen = 1e-4

    def objective_rule(m):
        p_dev_sq = sum((m.Pg_new[g] - m.Pg_base[g]) ** 2 for g in m.G)
        q_dev_sq = sum((m.Qg_new[g] - m.Qg_base[g]) ** 2 for g in m.G)
        inj_term = sum(m.Pinj[g, k] for g in m.G for k in m.K)
        z_term = sum(m.z[k] for k in m.K) if hasattr(m, 'z') else 0.0
        return lambda_p * p_dev_sq + lambda_q * q_dev_sq - pinj_reward * inj_term + z_pen * z_term

    model.obj = Objective(rule=objective_rule, sense=minimize)

    opt = SolverFactory('ipopt')
    opt.options['warm_start_init_point'] = 'yes'
    opt.options['warm_start_bound_push'] = 1e-7
    opt.options['warm_start_mult_bound_push'] = 1e-7
    opt.options['mu_init'] = 1e-4
    opt.options['max_iter'] = 1500

    try:
        results = opt.solve(model, tee=False)
    except Exception:
        results = None

    meta = {
        "n_scenarios": K,
        "allowed_violation_fraction": allow_frac,
        "discard_mode": bool(allow_frac > 0.0),
        "discard_indicator_relaxation": bool(allow_frac > 0.0),
    }
    return results, model, meta
