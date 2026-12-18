"""
Power-System Digital Twin Backend (FastAPI).

RSA, CA, flexibility, and supporting engines run through this FastAPI
backend so the user interfaces and external clients can drive
simulations against the active network profile.

Overview
---------------------------
1. **Startup (``lifespan``)**: load the network profile, its measurement
   and forecast series, and build the admittance-matrix (``Ybus``) database
   into the global app_data array. These loads
   are time consuming (10-20s) so they happen once at boot to keep per-request
   latency in the ~0.03s range.
2. **Time control** (``/api/time/*``): advances the simulation clock through
   the pickled timestamp list.
3. **Grid assessment** (``/api/grid/rsa``): runs a Real-Time Security
   Assessment against the currently selected timestamp.
4. **Contingency** (``/api/contingency/*``): simulates N-1 outages and can
   optionally dispatch the Pyomo optimizer to cure the resulting violations.
5. **Flexibility** (``/api/flexibility/optimize``): runs the Pyomo AI to
   find the cheapest generator dispatch that keeps the grid secure.
6. **KPIs** (``/api/kpi/evaluate``): computes the three official KPIs
   defined in the notebook (``main_KPIs_Included.ipynb``).
7. **EDDK integration** (``/api/eddk/*``): pulls 24-hour load profiles
   from the Energy Data Denmark data space and (placeholder) pushes
   results back(remains to be completed).
"""

import os

# One thread per solve, unless the operator set otherwise: IPOPT runs as a
# subprocess and inherits these. On distribution-sized networks its
# multithreaded linear algebra only adds overhead — measured on the IEEE 30
# demo, a 9-moment N-1 study took 78 s with it and 52 s without, and four
# parallel workers each using every core were barely faster than one.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import asyncio
import contextvars
import functools
import hashlib
import json
import math
import threading
import logging
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from fastapi import FastAPI, Form, HTTPException, UploadFile, File
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
import io
import pandapower as pp
from contextlib import asynccontextmanager
import copy
import pandas as pd
import numpy as np
import requests
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator
import anyio
from pyomo.environ import value
from pyomo.opt import TerminationCondition
import time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import load_gen_assignment as lg
import rsa_engine as rs
import relaxation as rx
import investigation as inv
# Never ship a number that would be wrong to state. See backend/withdrawal.py.
import withdrawal
# Element naming lives in its own module so rsa_engine spells a name the same
# way this file does. They disagreed about transformers, and the system map —
# which joins topology to results by name — could not match any of them.
from element_names import (
    clean_label as _clean_label,
    bus_display_name as _bus_display_name,
    line_display_name as _line_display_name,
    trafo_display_name as _trafo_display_name,
    measurement_name,
)
import ca_engine as ca

import flex_engine as fe
import flex_options as fo
import kpis as kp
import scopf
import network_loader as nl
import data_quality as dq
import scenarios as scn
import costs as uc
import generators as gm
import naming
import nominal as nom
import resolve as rv
import sandbox as sb
import semantics as sem
import synthetic_timeseries as synth

from dotenv import load_dotenv

load_dotenv()  # This safely loads your EDDK_API_TOKEN from the .env file
EDDK_API_TOKEN = os.getenv("EDDK_API_TOKEN")

import pipeline_functions as eddk_pipe


BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BACKEND_DIR, ".."))
DATA_FILES_DIR = os.path.join(REPO_ROOT, "data_files")
SYSTEMS_DIR = os.path.join(REPO_ROOT, "systems")
DEFAULT_GRID_PROFILE = "pglib_case30"
_LAST_UPLOAD_SENTINEL      = os.path.join(SYSTEMS_DIR,    "last_uploaded.json")
_LAST_TIMESERIES_SENTINEL  = os.path.join(DATA_FILES_DIR, "last_uploaded_timeseries.json")
_LAST_FORECAST_SENTINEL    = os.path.join(DATA_FILES_DIR, "last_uploaded_forecast.json")
# Network proposals, kept across restarts for the network they were built on.
_PROPOSALS_FILE            = os.path.join(SYSTEMS_DIR,    "proposals.json")
_ASSUMPTIONS_FILE          = os.path.join(SYSTEMS_DIR,    "assumptions.json")
_SCENARIO_FILE             = os.path.join(SYSTEMS_DIR,    "scenario.json")


def _ensure_storage_dirs() -> None:
    os.makedirs(DATA_FILES_DIR, exist_ok=True)
    os.makedirs(SYSTEMS_DIR, exist_ok=True)


def _sanitize_upload_name(filename: str | None, fallback_stem: str, suffix: str) -> str:
    raw_name = os.path.basename((filename or "").strip())
    stem, ext = os.path.splitext(raw_name)
    clean_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem or fallback_stem).strip("._") or fallback_stem
    clean_ext = ext.lower() if ext else suffix
    if clean_ext != suffix:
        clean_ext = suffix
    return f"{clean_stem}{clean_ext}"


def _persist_uploaded_bytes(
    target_dir: str,
    filename: str | None,
    content: bytes,
    fallback_stem: str,
    suffix: str,
) -> str:
    _ensure_storage_dirs()
    stored_name = _sanitize_upload_name(filename, fallback_stem, suffix)
    if filename:
        # Prefixed with its kind: a measurement file and a forecast file that
        # share a name (`data.csv`) used to land on the same path, so the
        # measurements on disk were silently replaced by the forecast.
        stored_name = f"{fallback_stem}__{stored_name}"
    stored_path = os.path.join(target_dir, stored_name)
    with open(stored_path, "wb") as fh:
        fh.write(content)
    return stored_path


_MAX_UPLOAD_BYTES = int(float(os.environ.get("CONDUCTOR_MAX_UPLOAD_MB", "200")) * 1024 * 1024)


def _check_upload_size(content: bytes, label: str) -> None:
    """Refuse an upload larger than the configured cap (HTTP 413).

    Uploads were read whole with no limit; a mistaken multi-gigabyte file
    would exhaust memory in the one process every tool runs in.
    """
    if len(content) > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"{label} is {len(content) / 1e6:.0f} MB; the limit is "
                   f"{_MAX_UPLOAD_BYTES / 1e6:.0f} MB (set CONDUCTOR_MAX_UPLOAD_MB to change it).",
        )


def _safe_float(v, ndigits: int = 4):
    """Return a JSON-safe rounded float, or None for NaN/inf values."""
    try:
        f = float(v)
        return None if not math.isfinite(f) else round(f, ndigits)
    except (TypeError, ValueError):
        return None


# -------------------------------------------------------------------
# from mqtt_publisher import publish_rsa_results, publish_ca_results, publish_flex_rsa_results, publish_flex_ca_results

# Generator maximum active-power capacities (MW), keyed by substation.

# Used by:
#   1. /api/grid/rsa  -> "total_available_capacity_mw" flexibility metric
#   2. /api/kpi/evaluate -> KPI-1 (Target Demand Flexibility)


# ---------------------------------------------------------------------------
# Network-derived lookups — populated at startup from the loaded network.
# All call-sites reference these module-level objects directly; the lifespan()
# function (and upload_network) mutates them in-place so no call-site changes
# are needed.  T4 will drive these from YAML network profiles instead.
# ---------------------------------------------------------------------------

# {substation_name -> Pg_max_mw} — built from net.sgen/net.gen["max_p_mw"].
PG_MAX_DATA: dict = {}

# Canonical substation/generator name list for lg.assign_* fuzzy matching.
substations: list = []


def get_substation_names(net) -> list:
    """The substations: the buses with at least one load, plus the bus of any
    named generator (every bus when there is no load) — the measurement points
    the data and most tools are keyed by.

    Each is named as the data and every result name buses: its name, or
    `Bus_<index>` when it has none (synthetic_timeseries._bus_name,
    flex_engine._bus_label). Unnamed buses used to be listed as "Bus 1" while
    the data said "Bus_1", and a network whose units were named but whose
    buses were not listed its unit names instead of buses.
    """
    if net.load.empty:
        buses = list(net.bus.index)
    else:
        with_load = set(int(b) for b in net.load["bus"])
        if not net.gen.empty and "name" in net.gen.columns:
            named = net.gen["name"].map(lambda v: isinstance(v, str) and bool(v.strip()))
            with_load |= set(int(b) for b in net.gen.loc[named, "bus"])
        buses = [b for b in net.bus.index if int(b) in with_load]
    return list(dict.fromkeys(fe._bus_label(net, int(b)) for b in buses))


def get_pg_max_data(net) -> dict:
    """Build a {name -> Pg_max_mw} dict from net.sgen and net.gen.

    Reads the ``max_p_mw`` column when present and > 0; falls back to
    1.5 × ``p_mw`` so the OPF always has a finite upper bound even for
    networks without explicit capacity limits.
    MATPOWER networks have no generator names — uses 'Gen_bus{bus_id}'.
    """
    def _gen_name(raw_name, fallback: str) -> str:
        s = str(raw_name).strip() if raw_name is not None else ""
        return s if s else fallback

    result = {}
    if not net.sgen.empty:
        key_col = "substation_name" if "substation_name" in net.sgen.columns else "name"
        for idx, row in net.sgen.iterrows():
            raw = row.get(key_col, None)
            name = _gen_name(raw, f"sgen_{idx}")
            max_p = row.get("max_p_mw", None) if "max_p_mw" in net.sgen.columns else None
            if max_p is not None and pd.notna(max_p) and float(max_p) > 0:
                result[name] = float(max_p)
            else:
                result[name] = max(float(row.get("p_mw", 0.0)) * 1.5, 0.001)
    if not net.gen.empty:
        for idx, row in net.gen.iterrows():
            bus_id = int(row.get("bus", idx))
            name = _gen_name(row.get("name", None), f"Gen_bus{bus_id}")
            max_p = row.get("max_p_mw", None) if "max_p_mw" in net.gen.columns else None
            if max_p is not None and pd.notna(max_p) and float(max_p) > 0:
                result[name] = float(max_p)
            else:
                result[name] = max(float(row.get("p_mw", 0.0)) * 1.5, 0.001)
    return result


def prepare_measurement_df(df):
    """Normalize a raw measurement row-set so the assignment engines accept it.

    This helper papers
    over naming differences so ``load_gen_assignment.py`` always sees
    the schema it expects.

    Transformations applied:
      * ``element`` column -> renamed to ``substation_name`` (required
        by ``lg.assign_*_from_measurements``).
      * ``Pg_new`` column -> duplicated into ``production`` and a
        zero-filled ``consumption`` column is added. This lets the
        same frame drive both load and generator assignment passes.

    Parameters
    df : pandas.DataFrame
        A single timestamp slice from ``app_data["measurements"]``.

    Returns
    pandas.DataFrame
        A shallow copy with schema suitable for the assignment engines.
        The original frame is not mutated.
    """
    df_copy = df.copy(deep=True)
    if 'element' in df_copy.columns:
        df_copy = df_copy.rename(columns={'element': 'substation_name'})
    if 'Pg_new' in df_copy.columns:
        df_copy['production'] = df_copy['Pg_new']
        df_copy['consumption'] = 0.0
    return df_copy


def extract_flexibility_results(model, net_base, ts):
    """Extract only *active* regulation rows from a solved Pyomo model.

    Walks the optimized model's generator set (``model.G``) and external
    grid set (``model.Ext``) and returns a list of dispatch records for
    elements whose active or reactive output moved (by more than 1 kW / 1 kvar).
    Reactive output is reported too: without it a unit that only changed Q
    was missing, and a dispatch could not be checked against a power flow.

    This is the lean view consumed by the Flexibility / Contingency
    activation tables in the UI. It is deliberately different from the
    *full* regulation DataFrame produced by
    ``flex_engine.prepare_regulation_df_rsa``: the KPI endpoint needs
    all generators (including unchanged ones) to compute sums correctly
    and therefore uses the engine helper directly — not this function.

    Parameters
    ----------
    model : pyomo.ConcreteModel
        Solved optimization model from ``flex_engine.optimization_model_base``.
    net_base : pandapowerNet
        Base (pre-optimization) network, used to read the external grid's
        baseline active-power injection.
    ts : str
        Current simulation timestamp (unused here but kept in signature
        for parity with the engine helpers).

    Returns
    -------
    list[dict]
        One record per generator / external-grid element whose setpoint
        changed. Each record has keys: ``element``, ``type``, ``Pg_base``,
        ``Pg_new``, ``Pg_up``, ``Pg_down`` and the same four for ``Qg``.
    """
    records = []
    # Local generators
    def q_fields(q_base: float, q_new: float) -> dict:
        return {"Qg_base": round(q_base, 4), "Qg_new": round(q_new, 4),
                "Qg_up": round(max(q_new - q_base, 0), 4),
                "Qg_down": round(max(q_base - q_new, 0), 4)}

    for g in model.G:
        Pg_new_val = value(model.Pg_new[g])
        Pg_base_val = value(model.Pg_base[g])
        Qg_new_val = value(model.Qg_new[g])
        Qg_base_val = value(model.Qg_base[g])

        if abs(Pg_new_val - Pg_base_val) > 0.001 or abs(Qg_new_val - Qg_base_val) > 0.001:
            records.append({
                "element": str(g),
                "type": "Generator",
                # The bus, stated: unit names ("Gen_bus7") and substation names
                # ("Bus 8") use different numberings, and an answer guessed one
                # from the other.
                "bus": _bus_display_name(net_base, int(value(model.gen_bus[g]))),
                "Pg_base": round(Pg_base_val, 4),
                "Pg_new": round(Pg_new_val, 4),
                "Pg_up": round(max(Pg_new_val - Pg_base_val, 0), 4),
                "Pg_down": round(max(Pg_base_val - Pg_new_val, 0), 4),
                **q_fields(Qg_base_val, Qg_new_val),
            })

    # Check for external grid in the model Pymo does not store its baseline: Slack bus check necessary
    for e in model.Ext:
        try:
            Pext_new_val = value(model.Pext[e])
            Qext_new_val = value(model.Qext[e])
            Pext_base_val, Qext_base_val = Pext_new_val, Qext_new_val
            if hasattr(net_base, 'res_ext_grid') and not net_base.res_ext_grid.empty:
                ext_idx = net_base.ext_grid[net_base.ext_grid['name'] == e].index
                if not ext_idx.empty:
                    Pext_base_val = net_base.res_ext_grid.at[ext_idx[0], 'p_mw']
                    Qext_base_val = net_base.res_ext_grid.at[ext_idx[0], 'q_mvar']
                    # No converged base power flow: no "before", so no change claimed.
                    if Pext_base_val != Pext_base_val:
                        Pext_base_val = Pext_new_val
                    if Qext_base_val != Qext_base_val:
                        Qext_base_val = Qext_new_val

            if abs(Pext_new_val - Pext_base_val) > 0.001 or abs(Qext_new_val - Qext_base_val) > 0.001:
                records.append({
                    "element": str(e),
                    "type": "External Grid",
                    "bus": _bus_display_name(net_base, int(value(model.ext_bus[e]))),
                    "Pg_base": round(Pext_base_val, 4),
                    "Pg_new": round(Pext_new_val, 4),
                    "Pg_up": round(max(Pext_new_val - Pext_base_val, 0), 4),
                    "Pg_down": round(max(Pext_base_val - Pext_new_val, 0), 4),
                    **q_fields(float(Qext_base_val), Qext_new_val),
                })
        except Exception:
            pass
    return records


# KPI calculations — ported verbatim from main_KPIs_Included.ipynb
# The function below is the source of truth for the /api/kpi/evaluate endpoint.

# ===================================================================
# Constrained-slack scenario re-solve helper
# ===================================================================
# Takes the model built (and already solved) by
# ``flex_engine.optimization_model_base`` and re-runs Ipopt with the
# external-grid interface constrained to a user-chosen bidirectional
# capacity in MW. Replaces the older binary islanded helper: the slider
# gives a richer "what-if" — at the physical import/export limit it
# matches the engine default, at 0 MW it's a fully-islanded scenario,
# and any intermediate value models a degraded / partially-available
# interconnection.
# ===================================================================
def _dispatch_context(request, outage: str | None = None) -> dict:
    """What a dispatch was computed for, beside its timestamp: the network,
    the data, the load scaling and any outage."""
    return {"network": _network_name(request), "data_source": _dataset_label(request),
            "load_scaling_factor": float(getattr(request, "load_scaling_factor", 1.0) or 1.0),
            "outage": outage}


def _remember_dispatch(rows, ts: str, request, outage: str | None = None) -> None:
    """Keep a dispatch as "the last one" (the envelope's `post_opf` reference)
    with what it was computed for. Not for a request with `remember=False`
    (a check re-running the study under another reading)."""
    if getattr(request, "remember", True) is False:
        return
    app_data["last_dispatch_result"] = rows
    app_data["last_dispatch_timestamp"] = ts
    app_data["last_dispatch_context"] = _dispatch_context(request, outage)


def _current_margin_within_limits(request) -> float:
    """The OPF current margin of a study that also states loading limits (the
    robust dispatch, the window plan): the OPF's usual 0.9, or the request's
    own limit when that is stricter. A fixed 0.9 let the dispatch plan lines
    up to 90 % when the request asked for 80 %."""
    return min(0.9, min(float(request.max_line_loading_pct), float(request.max_trafo_loading_pct)) / 100.0)


def _physical_exchange_cap() -> float:
    """The network's limit on its exchange with the external grid (MW): the
    profile's `slack_max_mw`, or an upload's external-grid maximum; 999 MW
    (no practical limit) when neither is known."""
    return float(app_data.get("slack_max_mw") or 999.0)


def solve_constrained_slack_scenario(model_opt, max_slack_mw: float, slack_q_max_mvar: float | None = None, fixed_setpoints: dict = None):
    """Re-solve an existing Pyomo model with the slack capped to ±max_slack_mw.

    Call AFTER ``flex_engine.optimization_model_base`` has returned.
    Mutates the passed-in model:

      * Unfixes every generator P/Q variable. Fold 1 in the engine may
        have left them fixed at base values; if the slack now has less
        headroom, local generators may need to pick up the slack
        (literally), so they must be free to move.
      * Bounds every external grid variable to
        ``(-max_slack_mw, +max_slack_mw)`` for both active and reactive
        injection, within the connection's own capacity (the case's
        external-grid limits as a symmetric capacity, ±200 MW / Mvar when it
        has none; see ``flex_engine._exchange_bounds``): the cap tightens
        that capacity, never loosens it. ``max_slack_mw`` is also clamped to
        the active profile's physical import/export limit.
        ``max_slack_mw == 0`` is the fully-islanded case (the external
        interface carries no power but the bus still provides the angular
        reference for the local grid).

    Physical interpretation
    A real interconnection has a finite rating. This helper lets the
    operator probe *"what if external support could only export 50 MW today?"*
    or *"what if the interface were de-rated to 20 MW for maintenance?"*.

    Parameters
    model_opt : pyomo.ConcreteModel
        Solved model returned by
        ``flex_engine.optimization_model_base``.
    max_slack_mw : float
        Bidirectional active power limit on the external-grid interface,
        in MW. Must be >= 0. Values are clamped to the active profile's
        physical limit.
    slack_q_max_mvar : float or None
        Separate reactive power limit on the external-grid interface in Mvar. If None
        (default) the reactive bound equals ``max_slack_mw``, preserving
        the original symmetric behaviour. Clamped to the same physical limit.

    Returns
    tuple
        ``(results, model)`` — same shape as
        ``optimization_model_base``. ``results`` is ``None`` if Ipopt
        itself raised an exception. Check
        ``results.solver.termination_condition`` for optimality.
    """
    from pyomo.environ import SolverFactory, value as _pv

    # Record whether generators were fixed (Fold 1) before _cap_exchange unfixes them.
    _was_fold1 = any(model_opt.Pg_new[g].fixed for g in model_opt.G
                     if not (fixed_setpoints and g in fixed_setpoints))

    _cap_exchange(model_opt, max_slack_mw, slack_q_max_mvar, fixed_setpoints)
    # Skip redundant 3rd IPOPT solve when the already-optimal unconstrained dispatch
    # satisfies every tightened exchange bound, generator bound, PF cone, and pinned setpoint.
    _tol = 1e-5
    _already_feasible = True
    try:
        for e in model_opt.Ext:
            for var in (model_opt.Pext[e], model_opt.Qext[e]):
                v = _pv(var)
                if v is None or not math.isfinite(float(v)):
                    _already_feasible = False
                    break
                if var.lb is not None and float(v) < float(var.lb) - _tol:
                    _already_feasible = False
                    break
                if var.ub is not None and float(v) > float(var.ub) + _tol:
                    _already_feasible = False
                    break
            if not _already_feasible:
                break
        if _already_feasible and _was_fold1:
            # Fold 1 solved with generators fixed; verify they also satisfy their unfixed
            # bounds, condenser Q limits (strictly interior so barrier behavior matches),
            # and PF cone before skipping the unfixed re-solve.
            for g in model_opt.G:
                for var in (model_opt.Pg_new[g], model_opt.Qg_new[g]):
                    v = _pv(var)
                    if v is None or not math.isfinite(float(v)):
                        _already_feasible = False
                        break
                    if var.lb is not None and float(v) < float(var.lb) - _tol:
                        _already_feasible = False
                        break
                    if var.ub is not None and float(v) > float(var.ub) + _tol:
                        _already_feasible = False
                        break
                if not _already_feasible:
                    break
            if _already_feasible and hasattr(model_opt, "CondSet"):
                for g in model_opt.CondSet:
                    qv = float(_pv(model_opt.Qg_new[g]))
                    qlo = float(_pv(model_opt.Qg_cond_min[g]))
                    qhi = float(_pv(model_opt.Qg_cond_max[g]))
                    if qv <= qlo + 1e-3 or qv >= qhi - 1e-3:
                        _already_feasible = False
                        break
            if _already_feasible and hasattr(model_opt, "PF_cone"):
                for g in model_opt.PF_set:
                    con = model_opt.PF_cone[g]
                    if con.active and con.upper is not None:
                        if float(_pv(con.body)) > float(_pv(con.upper)) + _tol:
                            _already_feasible = False
                            break
        if _already_feasible and fixed_setpoints:
            for _name, _mw in fixed_setpoints.items():
                if _name in model_opt.G:
                    if abs(float(_pv(model_opt.Pg_new[_name])) - float(_mw)) > _tol:
                        _already_feasible = False
                        break
                elif _name in model_opt.Ext:
                    if abs(float(_pv(model_opt.Pext[_name])) - float(_mw)) > _tol:
                        _already_feasible = False
                        break
    except Exception:  # noqa: BLE001
        _already_feasible = False

    if _already_feasible:
        import types as _types
        return _types.SimpleNamespace(
            solver=_types.SimpleNamespace(termination_condition=TerminationCondition.optimal)
        ), model_opt

    try:
        results = SolverFactory('ipopt').solve(model_opt, tee=False)
    except Exception:
        return None, model_opt
    return results, model_opt


def _cap_exchange(model_opt, max_slack_mw: float, slack_q_max_mvar: float | None = None,
                  fixed_setpoints: dict | None = None) -> None:
    """The external-grid cap on a model (in place): units free, the exchange
    within ±cap and within the connection's own capacity (the model's
    `_ext_capacity`; a cap above it used to loosen it, ±999 MW over the
    30-bus case's 200), pinned set-points kept. The capped re-solve's setup,
    also used by the last resort. Idempotent: a later, larger cap is applied
    against the capacity, not against an earlier cap."""
    _phys_cap = float(_physical_exchange_cap())
    bound = max(0.0, min(float(max_slack_mw), _phys_cap))
    q_bound = max(0.0, min(float(slack_q_max_mvar), _phys_cap)) if slack_q_max_mvar is not None else bound

    for g in model_opt.G:
        model_opt.Pg_new[g].unfix()
        model_opt.Qg_new[g].unfix()

    capacity = getattr(model_opt, "_ext_capacity", {})
    for e in model_opt.Ext:
        # `setlb`/`setub` mutate the bounds on the existing Var; safer
        # than `.fix()` because it lets the optimizer find any value
        # within the new envelope rather than nailing it to a single
        # number.
        (p_lo, p_hi), (q_lo, q_hi) = capacity.get(e, ((-bound, bound), (-q_bound, q_bound)))
        model_opt.Pext[e].unfix()
        model_opt.Qext[e].unfix()
        model_opt.Pext[e].setlb(max(-bound, p_lo))
        model_opt.Pext[e].setub(min(bound, p_hi))
        model_opt.Qext[e].setlb(max(-q_bound, q_lo))
        model_opt.Qext[e].setub(min(q_bound, q_hi))

    # Re-apply any fixed setpoints so pinned generators/slack stay at
    # their user-specified values during the constrained re-solve.
    if fixed_setpoints:
        for _name, _mw in fixed_setpoints.items():
            if _name in model_opt.G:
                model_opt.Pg_new[_name].fix(float(_mw))
            elif _name in model_opt.Ext:
                model_opt.Pext[_name].fix(float(_mw))


def _exchange_of(model) -> dict:
    """{connection: (MW, Mvar)} at the model's current solution."""
    return {str(e): (float(value(model.Pext[e])), float(value(model.Qext[e]))) for e in model.Ext}


def _exchange_cap_diagnosis(uncapped: dict, capped_model, when: str = "") -> dict:
    """Why a dispatch that exists without the exchange cap fails with it.

    `uncapped`: the exchange the solve without the cap found (`_exchange_of`);
    `capped_model`: the model with the cap applied, whose bounds are the
    limits it failed against. A failed capped solve whose uncapped dispatch
    already fits is a numerical failure, and is called one.
    """
    over, needed = [], []
    for e, (p, q) in uncapped.items():
        var_p, var_q = capped_model.Pext[e], capped_model.Qext[e]
        p_lim, q_lim = (var_p.lb, var_p.ub), (var_q.lb, var_q.ub)
        p_out = (p_lim[0] is not None and p < p_lim[0] - 1e-3) or (p_lim[1] is not None and p > p_lim[1] + 1e-3)
        q_out = (q_lim[0] is not None and q < q_lim[0] - 1e-3) or (q_lim[1] is not None and q > q_lim[1] + 1e-3)
        needed.append({"name": e, "p_mw": round(p, 2), "q_mvar": round(q, 2),
                       "p_limits_mw": [None if x is None else round(float(x), 2) for x in p_lim],
                       "q_limits_mvar": [None if x is None else round(float(x), 2) for x in q_lim]})
        if p_out or q_out:
            parts = ([f"{'import' if p >= 0 else 'export'} {abs(p):.1f} MW (limit {max(abs(p_lim[0] or 0), abs(p_lim[1] or 0)):.0f} MW)"]
                     if p_out else []) + ([f"{q:.1f} Mvar (limit {max(abs(q_lim[0] or 0), abs(q_lim[1] or 0)):.0f} Mvar)"]
                                         if q_out else [])
            over.append(f"{e} would " + " and ".join(parts))
    if over:
        explanation = (f"No dispatch{when} keeps the external-grid exchange within its limit: without that "
                       f"limit, {'; '.join(over)}.")
    else:
        explanation = (f"The solve{when} under the external-grid exchange limit failed, although the dispatch "
                       "without it stays within that limit: a numerical failure of the solver, not a physical limit.")
    return {"binding_limit": "exchange_limit" if over else "solver_failure",
            "explanation": explanation, "exchange_needed": needed}


# ``/api/time/advance`` which bumps ``current_index``. is the only write API point

#   timestamps     : sorted list[str] is every available simulation tick from pkl file
#   measurements   : dict[timestamp_str -> DataFrame] of smart-meter rows
#   current_index  : int — points to ``timestamps`` shows how many 15min steps have been made
#   net            : pandapowerNet — base grid
#   db_full        : dict — pre-computed Ybus for the network as loaded; an
#                    outage is this database without the outaged branch
app_data = {
    "timestamps": [],
    "measurements": {},
    "current_index": 0,
    # Forecast dataset — a parallel, read-only look-ahead series used by planning
    # and rescheduling tools. Has no simulation clock of its own (window scans
    # start at index 0). Empty until a forecast is generated or uploaded.
    "forecast_timestamps": [],
    "forecasts": {},
    # Provenance of each dataset: "synthetic" (auto-generated on network upload)
    # or "uploaded" (user-supplied CSV). Drives the overwrite-confirmation on
    # data upload — replacing user data asks first; replacing synthetic does not.
    "measurements_source": "synthetic",
    "forecasts_source": "synthetic",
    "net": None,
    "db_full": None,
    "admittance_source": "generated",  # generated | uploaded_csv
    "ipopt_available": None,  # probed once at startup; None = not yet checked
    "grid_profile": {},   # metadata exposed via GET /api/grid_constants
    "last_dispatch_result": [],
    "last_dispatch_timestamp": None,
    "last_dispatch_context": None,
    "default_vm_lower": 0.95,  # network-specific defaults, overwritten at load time
    "default_vm_upper": 1.05,
    # Network proposals (sandbox): {id -> {"id", "edits", "hash", ...}} and
    # their materialisations; emptied whenever the base network is replaced.
    "proposals": {},
    "_proposal_cache": {},
    "_peaks_cache": {},
}


# ---------------------------------------------------------------------------
# Network access
#
# Every analysis endpoint reads the network it studies, and that network's
# admittance database, through `_net_for` / `_db_for`. The network is the base
# the operator loaded, or a proposal — the base plus a list of edits
# (`sandbox.py`) — named by the request's `network` field. Startup, uploads,
# resets and the topology view act on the base directly; they are not studies
# of a network but the loading of one.
#
# Proposals are kept in memory, shared by every browser tab like the
# simulation clock, until they are discarded or the base network is replaced.
# A proposal is materialised (deep copy of the base, edits applied) the first
# time a study asks for it and cached with its own admittance database.
# ---------------------------------------------------------------------------
BASE_NETWORK = "base"
_DB_KEYS = {"full": "db_full"}
_PROPOSAL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,47}$")


def _proposals() -> dict:
    return app_data.setdefault("proposals", {})


def _discard_proposals() -> None:
    """The base changed: every proposal was built on the old one."""
    app_data["proposals"] = {}
    app_data["_proposal_cache"] = {}
    app_data["_peaks_cache"] = {}


def _read_store(path: str) -> dict:
    """A saved file as {network fingerprint: entry}. Each network keeps its
    own entry, so moving between scenarios or networks loses nothing; a file in
    the older one-network format is read as a single entry."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        print(f"[store] Could not read {path}: {exc}")
        return {}
    if isinstance(data.get("by_fingerprint"), dict):
        return dict(data["by_fingerprint"])
    if data.get("base_fingerprint"):
        fp = data.pop("base_fingerprint")
        data.pop("version", None)
        return {fp: data}
    return {}


def _write_store(path: str, store: dict) -> None:
    """Write {fingerprint: entry}; no entries left removes the file."""
    try:
        if not store:
            if os.path.exists(path):
                os.remove(path)
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"version": 2, "by_fingerprint": store}, fh, indent=1, default=str)
        os.replace(tmp, path)
    except OSError as exc:
        print(f"[store] Could not write {path}: {exc}")


def _save_proposals() -> None:
    """Write this network's proposals to disk under its fingerprint (other
    networks' entries are kept). Called after every change to them. A failure to
    write is reported, not raised: the proposal itself was stored and works
    until the next restart.
    """
    base = app_data.get("net")
    if base is None:
        return
    store = _read_store(_PROPOSALS_FILE)
    fp, proposals = sb.network_fingerprint(base), app_data.get("proposals") or {}
    if proposals:
        store[fp] = {"proposals": proposals}
    else:
        store.pop(fp, None)
    _write_store(_PROPOSALS_FILE, store)
    _note_where_changes_are_kept()


def _option_sets_path() -> str:
    """Kept beside the proposals (per network, like them)."""
    return os.path.join(os.path.dirname(_PROPOSALS_FILE), "option_sets.json")


def _option_to_json(option) -> dict:
    out = option._asdict()
    out["max_loading_branch"] = list(option.max_loading_branch) if option.max_loading_branch else None
    return out


def _option_from_json(raw: dict):
    """An option as saved, its bus and load keys back to numbers."""
    def by_int(d):
        return {int(k): v for k, v in d.items()} if isinstance(d, dict) else d
    fields = {k: raw.get(k) for k in fo.Option._fields}
    for key in ("v", "v0", "dr", "relief"):
        fields[key] = by_int(fields[key])
    if fields.get("vc_bus"):
        fields["vc_bus"] = {g: int(b) for g, b in fields["vc_bus"].items()}
    if fields.get("max_loading_branch"):
        fields["max_loading_branch"] = tuple(int(b) for b in fields["max_loading_branch"])
    return fo.Option(**fields)


def _save_option_sets() -> None:
    """This network's option sets to disk, so a reference ("S3:cheapest")
    still applies after a restart. A failure to write is reported, not raised.
    A study worker saves nothing: its parent keeps what it returns."""
    fp = app_data.get("loaded_fingerprint")
    if not fp or _IN_WORKER:
        return
    store = _read_store(_option_sets_path())
    sets = app_data.get("option_sets") or {}
    if sets:
        store[fp] = {"counter": app_data.get("option_set_counter", 0),
                     "sets": {sid: {**{k: v for k, v in s.items() if k != "options"},
                                    "options": {oid: _option_to_json(o) for oid, o in s["options"].items()}}
                              for sid, s in sets.items()}}
    else:
        store.pop(fp, None)
    _write_store(_option_sets_path(), store)


def _restore_option_sets() -> None:
    """This network's saved option sets, if any. One computed under other unit
    models, names or load power factor is restored too — `_resolve_option`
    refuses it with the reason, rather than it silently vanishing."""
    entry = _read_store(_option_sets_path()).get(app_data.get("loaded_fingerprint")) or {}
    try:
        sets = {sid: {**s, "options": {oid: _option_from_json(o) for oid, o in s["options"].items()}}
                for sid, s in (entry.get("sets") or {}).items()}
    except Exception as exc:  # noqa: BLE001 — a file from another version is ignored, not fatal
        print(f"[options] Saved option sets not restored ({exc}).")
        return
    app_data["option_sets"] = sets
    app_data["option_set_counter"] = max(int(entry.get("counter") or 0), app_data.get("option_set_counter", 0))


class _LazyDerivedCim(dict):
    """Derived CGMES entry whose zip package and CimModel are materialized lazily
    only when `model` or `package` is first accessed (export, diff, or model view)."""

    def __init__(self, fingerprint: str, net_ref):
        super().__init__(fingerprint=fingerprint, derived=True, round_trip=None)
        self._net_ref = net_ref
        self._materialized = False

    def _materialize(self) -> None:
        if self._materialized:
            return
        self._materialized = True
        try:
            import io as _io
            from datetime import datetime, timezone

            import cgmes_writer
            import cim_model
            net = self._net_ref
            created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            pkg = cgmes_writer.package(net, str(super().__getitem__("fingerprint")),
                                       name=str(getattr(net, "name", "") or "network"), created=created)
            model = cim_model.CimModel.read(_io.BytesIO(pkg))
            super().__setitem__("package", pkg)
            super().__setitem__("model", model)
        except Exception as exc:  # noqa: BLE001
            print(f"[cim] The network could not be written as CGMES ({exc}).")
            super().__setitem__("package", None)
            super().__setitem__("model", None)

    def __getitem__(self, key):
        if key in ("model", "package") and not self._materialized:
            self._materialize()
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in ("model", "package") and not self._materialized:
            self._materialize()
        return super().get(key, default)


def _remember_loaded(net, cim_source: str | None = None) -> None:
    """The network as loaded: the reference every generator model is applied
    to (generators.py), and the identity the saved assumptions are keyed to.
    `cim_source`: the CGMES zip it came from — its whole model is kept
    (cim_model.CimModel), tied to this network, for the CIM layer to read what
    pandapower's converter did not keep."""
    app_data["net_loaded"] = copy.deepcopy(net)
    app_data["loaded_fingerprint"] = sb.network_fingerprint(net)
    import resolve as _resolve
    _resolve.NETWORK_ID = str(app_data["loaded_fingerprint"])      # elements can be named by their mRID too
    app_data["cim_model"] = None
    if cim_source:
        try:
            import cim_model
            model = cim_model.CimModel.read_cached(cim_source)
            app_data["cim_model"] = {"fingerprint": app_data["loaded_fingerprint"], "model": model,
                                     "source": cim_source, "solved": _solved_state_check(net, model)}
            # Its differences name the model's own parts (cim_changes.own_ids).
            import cim_changes as cc
            cc.use_model(str(app_data["loaded_fingerprint"]), model)
            print(f"[cim] Model kept: {model.summary()}")
        except Exception as exc:  # noqa: BLE001 — the layer then reads pandapower's copy, as before
            print(f"[cim] The CGMES model could not be kept ({exc}); the layer reads pandapower's copy.")
    else:
        # Any other network gets a derived CGMES model lazily on first export or model inspection,
        # avoiding eager XML serialization + re-parse on every startup/network load.
        app_data["cim_model"] = _LazyDerivedCim(app_data["loaded_fingerprint"], app_data["net_loaded"])
    app_data["generator_model"] = {}
    app_data["_saved_operator"] = None
    app_data["unit_costs"] = {}
    app_data["element_names"] = {}
    app_data["unit_sources"] = {}
    app_data["load_categories"] = {}
    app_data["option_sets"] = {}        # options of another network mean nothing on this one
    _restore_option_sets()              # ... but this network's, saved earlier, still do


def _apply_generator_model(model: dict, names: dict | None = None) -> list[str]:
    """Make the base the network as loaded with `model` applied, then the
    operator's names (`names`, default the current ones); refresh what is
    derived from it; re-check the proposals. Returns the proposals that no
    longer apply (dropped, with the reason). Raises gm.ModelError."""
    loaded = app_data.get("net_loaded")
    if loaded is None:
        raise gm.ModelError("No network is loaded.")
    names = (app_data.get("element_names") or {}) if names is None else names
    new = _operated_network(loaded, model, names)
    app_data["net"] = new
    app_data["generator_model"] = model
    app_data["element_names"] = names
    PG_MAX_DATA.clear()
    PG_MAX_DATA.update(get_pg_max_data(new))
    # The admittances do not depend on which units control voltage; rebuilt
    # anyway when they were generated here (an uploaded set is the operator's).
    if app_data.get("admittance_source") != "uploaded_csv":
        _build_and_store_ybus(new)
    app_data["_proposal_cache"] = {}
    dropped = []
    for pid, prop in list(_proposals().items()):
        try:
            net, canonical = sb.materialise(new, sb.upgrade_stored(prop["edits"]))
        except sb.EditError as exc:
            dropped.append(f"{pid}: {exc}")
            _proposals().pop(pid)
            continue
        _proposals()[pid] = {**{k: v for k, v in prop.items() if not k.startswith("cim_")}, "edits": canonical,
                             "hash": sb.edits_hash(canonical), "summary": sb.summary(net, canonical),
                             **_cim_record(pid, new, net, canonical)}
    if _proposals() or dropped:
        _save_proposals()
    return dropped


def _default_load_pf() -> tuple[float, str]:
    """The load power factor when the operator has set none: the network
    profile's (`load_power_factor`, the loads' own — CIGRE MV's are ~0.97),
    else CONDUCTOR's default."""
    stated = (app_data.get("grid_profile") or {}).get("load_power_factor")
    if isinstance(stated, (int, float)) and LOAD_PF_MIN <= float(stated) <= 1.0:
        return float(stated), "the network's profile"
    return lg.DEFAULT_LOAD_POWER_FACTOR, "default"


def _load_pf_setting() -> tuple[float, str]:
    """(the session's load power factor, its source: the default, the
    network's profile, or the session setting)."""
    value = app_data.get("load_power_factor")
    if value is None:
        return _default_load_pf()
    return float(value), "session setting"


def _save_assumptions() -> None:
    """Keep the session's assumptions for this network across a restart; the
    default is not stored (no file means the default)."""
    value = app_data.get("load_power_factor")
    model = app_data.get("generator_model") or {}
    unit_costs = app_data.get("unit_costs") or {}
    names = app_data.get("element_names") or {}
    sources = app_data.get("unit_sources") or {}
    load_categories = app_data.get("load_categories") or {}
    synthetic = _synthetic_chosen()
    # Keyed to the network as loaded: the generator model changes the base's own
    # fingerprint, the network it applies to does not change.
    store = _read_store(_ASSUMPTIONS_FILE)
    fp = app_data.get("loaded_fingerprint")
    if (value is None and not model and not unit_costs and not names and not sources and not load_categories
            and not synthetic):
        store.pop(fp, None)
    else:
        kept = app_data.get("_operator_difference")
        diff = kept[1] if kept and kept[0] == _operator_key(model, names) else None
        store[fp] = {"load_power_factor": None if value is None else float(value), "generator_model": model,
                     **({"cim_operator": {"basis": _cim_basis(model, names), "difference": diff}}
                        if diff and (diff["added"] or diff["changed"] or diff["removed"]) else {}),
                     "unit_costs": unit_costs, "element_names": names, "unit_sources": sources,
                     "load_categories": load_categories,
                     **({"synthetic_data": synthetic} if synthetic else {})}
    _write_store(_ASSUMPTIONS_FILE, store)
    _note_where_changes_are_kept()


def _forget_saved_assumptions() -> None:
    try:
        os.remove(_ASSUMPTIONS_FILE)
    except FileNotFoundError:
        pass
    except OSError as exc:
        print(f"[assumptions] Could not remove {_ASSUMPTIONS_FILE}: {exc}")


def _restore_assumptions() -> None:
    """At startup, the setting saved for this same network, if any."""
    if app_data.get("net") is None:
        return
    saved = _read_store(_ASSUMPTIONS_FILE).get(app_data.get("loaded_fingerprint"))
    if saved is None:
        return
    app_data["_saved_operator"] = saved.get("cim_operator")      # the operator's difference as saved, if any
    value = saved.get("load_power_factor")
    if isinstance(value, (int, float)) and LOAD_PF_MIN <= value <= 1.0:
        app_data["load_power_factor"] = float(value)
        print(f"[assumptions] Load power factor {value:g} restored.")
    model = saved.get("generator_model") or {}
    if model:
        try:
            # Validated again against the network as loaded, as a proposal is.
            changes = [{"unit": name, **diff} for name, diff in model.items()]
            _apply_generator_model(gm.merge({}, gm.normalise(app_data["net_loaded"], changes)))
            print(f"[assumptions] Generator model restored for {len(model)} unit(s).")
        except gm.ModelError as exc:
            print(f"[assumptions] Generator model no longer applies ({exc}) — not restored.")
    saved_names = saved.get("element_names") or {}
    if saved_names:
        try:
            changes = [{"element_type": t, "element": int(k), "name": v}
                       for t, entries in saved_names.items() for k, v in entries.items()]
            names = naming.normalise(_net_for(None), changes, {})
            _apply_generator_model(app_data.get("generator_model") or {}, names)
            print(f"[assumptions] Names restored for {len(changes)} element(s).")
        except (naming.RenameError, gm.ModelError) as exc:
            print(f"[assumptions] Saved names no longer apply ({exc}) — not restored.")
    # Declarations are re-checked one by one against the network as loaded: one it no longer has (or can no
    # longer tell apart) is dropped alone, and the others are kept.
    app_data["unit_sources"] = _restore_declarations(
        saved.get("unit_sources") or {}, "unit", "source", sem.normalise_declarations, "Unit source")
    app_data["load_categories"] = _restore_declarations(
        saved.get("load_categories") or {}, "load", "category", sem.normalise_load_declarations, "Load category")
    saved_costs = saved.get("unit_costs") or {}
    if saved_costs:
        try:
            changes = [{"unit": name, **diff} for name, diff in saved_costs.items()]
            app_data["unit_costs"] = uc.merge({}, uc.normalise(app_data["net_loaded"], changes,
                                                                variable=_variable_units(app_data["net_loaded"])))
            print(f"[assumptions] Costs restored for {len(saved_costs)} unit(s).")
        except uc.CostError as exc:
            print(f"[assumptions] Saved costs no longer apply ({exc}) — not restored.")
    # The synthetic data as the operator last generated them: again from the saved settings, with the
    # units' shapes as the declarations above give them. Only over synthetic data: uploaded ones stay.
    synthetic = saved.get("synthetic_data")
    if synthetic and app_data.get("synthetic") and app_data.get("measurements_source") == "synthetic":
        try:
            _apply_synthetic(synth.normalise_settings(synthetic, app_data["synthetic"]["base"]), persist=False)
            print(f"[assumptions] Synthetic data generated again: {synth.describe(app_data['synthetic']['settings'])}.")
        except synth.SettingsError as exc:
            print(f"[assumptions] Saved synthetic-data settings no longer apply ({exc}) — not restored.")


def _restore_declarations(saved: dict, who: str, what: str, normalise, label: str) -> dict:
    """Saved declarations ({key: value}) that still apply to the network as loaded, each checked alone."""
    out: dict = {}
    for key, declared in saved.items():
        try:
            out = normalise(app_data["net_loaded"], [{who: key, what: declared}], out)
        except sem.DeclarationError as exc:
            print(f"[assumptions] {label} for {key!r} no longer applies ({exc}) — dropped.")
    if out:
        print(f"[assumptions] {label}s restored for {len(out)} of {len(saved)}.")
    return out


def _forget_saved_proposals() -> None:
    """The operator replaced the base network: its proposals are not kept."""
    try:
        os.remove(_PROPOSALS_FILE)
    except FileNotFoundError:
        pass
    except OSError as exc:
        print(f"[proposals] Could not remove {_PROPOSALS_FILE}: {exc}")


def _restore_proposals() -> list[str]:
    """At startup, bring back the proposals saved for this network.

    Only when the loaded network is structurally the one they were built on
    (same fingerprint), and only those whose edits still apply. Returns the
    ids restored.
    """
    base = app_data.get("net")
    if base is None:
        return []
    store = _read_store(_PROPOSALS_FILE)
    saved = store.get(sb.network_fingerprint(base))
    if saved is None:
        if store:
            print("[proposals] None saved for this network.")
        return []
    restored = []
    for pid, prop in (saved.get("proposals") or {}).items():
        try:
            net, canonical = sb.materialise(base, sb.upgrade_stored(prop["edits"]))
        except (sb.EditError, KeyError, TypeError) as exc:
            print(f"[proposals] {pid!r} no longer applies ({exc}) — dropped.")
            continue
        same = (prop.get("cim_difference") and prop.get("cim_basis") == _cim_basis()
                and sb.edits_hash(canonical) == prop.get("hash"))
        # The proposal as saved: its difference, when it was made against this same model; else made again.
        cim = ({k: v for k, v in prop.items() if k.startswith("cim_")} if same
               else _cim_record(pid, base, net, canonical))
        _proposals()[pid] = {**{k: v for k, v in prop.items() if not k.startswith("cim_")}, "edits": canonical,
                             "hash": sb.edits_hash(canonical), "summary": sb.summary(net, canonical), **cim}
        restored.append(pid)
    if restored:
        print(f"[proposals] Restored {len(restored)}: {', '.join(restored)}")
    return restored


def _network_name(request=None) -> str:
    """The network a request names: the base, or an existing proposal."""
    raw = getattr(request, "network", None) if request is not None else None
    name = (str(raw).strip() if raw else "") or BASE_NETWORK
    if name != BASE_NETWORK and name not in _proposals():
        known = sorted(_proposals())
        raise HTTPException(
            status_code=400,
            detail=f"Unknown network {name!r}. Use 'base'"
                   + (f" or one of the proposals {known}." if known else
                      " — there are no proposals; create one with edit_proposal."),
        )
    return name


def _materialised(name: str) -> dict:
    """The cached materialisation of proposal `name`, built on first use."""
    base = app_data.get("net")
    if base is None:
        raise HTTPException(status_code=503, detail="No network loaded yet.")
    proposal = _proposals().get(name)
    if proposal is None:
        # Discarding is not serialised with the studies (the sidebar must not
        # wait behind a long optimisation), so a proposal can go mid-study.
        raise HTTPException(status_code=409, detail=f"Proposal {name!r} was discarded during the study.")
    cache = app_data.setdefault("_proposal_cache", {})
    key = (id(base), proposal["hash"])
    entry = cache.get(name)
    if entry is None or entry["key"] != key:
        net, via = _proposal_network(name, base, proposal), "edits"
        if isinstance(net, tuple):
            net, via = net
        entry = {"key": key, "net": net, "db_full": None, "db_error": None, "via": via}
        cache[name] = entry
    return entry


def _proposal_network(name: str, base, proposal: dict):
    """The proposal's network: the base network with the proposal's CIM difference applied element by element, by
    mRID (cim_changes.project_onto: the base's layout, every other row unchanged). Built by its edits only when no
    difference could be made or the projection fails, said in the log. Returns (network, "cim"), or the network."""
    import cim_changes as cc
    if proposal.get("cim_difference"):
        try:
            nid = str(app_data.get("loaded_fingerprint") or "local")
            projected, _notes = cc.project_onto(base, _cim_base_statements(base), proposal["cim_difference"], nid,
                                                name)
            return projected, "cim"
        except Exception as exc:  # noqa: BLE001 — the edits still build it
            print(f"[cim] Proposal {name!r}: the model's projection failed ({exc}); built by its edits.")
    try:
        net, _ = sb.materialise(base, sb.upgrade_stored(proposal["edits"]))
    except sb.EditError as exc:
        raise HTTPException(status_code=409, detail=f"Proposal {name!r} no longer applies: {exc}")
    return net


def _loaded_statements() -> dict:
    """The model as loaded, as statements (cim_changes.statements of the network as loaded), kept per network."""
    import cim_changes as cc
    loaded = app_data.get("net_loaded")
    key = (app_data.get("loaded_fingerprint"), id(loaded))
    kept = app_data.get("_loaded_statements")
    if not kept or kept[0] != key:
        kept = (key, cc.statements(loaded, str(app_data.get("loaded_fingerprint") or "local")))
        app_data["_loaded_statements"] = kept
    return kept[1]


def _cim_basis(model: dict | None = None, names: dict | None = None) -> str:
    """What a saved CIM difference was made against: the network as loaded, the operator's changes on it, the
    writer's version and the CGMES version. A saved difference with another basis is made again from its source."""
    import json as _json

    import cgmes_writer as cw
    model = (app_data.get("generator_model") or {}) if model is None else model
    names = (app_data.get("element_names") or {}) if names is None else names
    return hashlib.sha1(_json.dumps([app_data.get("loaded_fingerprint"), model, names, cw.WRITER_VERSION,
                                     cw.DEFAULT_VERSION], sort_keys=True, default=str).encode()).hexdigest()[:16]


def _operator_key(model: dict, names: dict) -> tuple:
    import json as _json
    return (app_data.get("loaded_fingerprint"), _json.dumps(model, sort_keys=True, default=str),
            _json.dumps(names, sort_keys=True, default=str))


def _operated_network(loaded, model: dict, names: dict):
    """The base network: the model as loaded with the operator's standing changes — generator models and names —
    applied as a CIM difference (cim_changes.difference_of: the rows they change, written again), projected onto the
    network as loaded by mRID (cim_changes.project_onto). The changes are read as before (generators.apply,
    naming.apply: a change that does not apply is refused there); what the base network is, is the model and its
    difference. If the projection fails, the network they build directly (said in the log)."""
    import cim_changes as cc
    saved = app_data.get("_saved_operator") or {}
    if (model or names) and saved.get("basis") == _cim_basis(model, names) and saved.get("difference"):
        # The state as saved: the model as loaded and the operator's difference — projected, not made again.
        try:
            nid = str(app_data.get("loaded_fingerprint") or "local")
            projected, _notes = cc.project_onto(loaded, _loaded_statements(), saved["difference"], nid, "operator")
            app_data["_operator_difference"] = (_operator_key(model, names), saved["difference"])
            print("[cim] The operator's changes: projected from the saved difference.")
            return projected
        except Exception as exc:  # noqa: BLE001 — made again below; said
            print(f"[cim] The saved operator difference does not apply ({exc}); made again from the changes.")
    operated = naming.apply(gm.apply(loaded, model), names)
    if not model and not names:
        app_data["_operator_difference"] = (_operator_key(model, names), {
            "added": [], "removed": [], "changed": [], "general": {}, "in_service": {}, "version": None})
        return operated if operated is not loaded else copy.deepcopy(loaded)
    nid = str(app_data.get("loaded_fingerprint") or "local")
    try:
        base = _loaded_statements()
        diff = cc.difference_of(loaded, base, operated, nid)
        projected, _notes = cc.project_onto(loaded, base, diff, nid, "operator")
        app_data["_operator_difference"] = (_operator_key(model, names), diff)
        return projected
    except Exception as exc:  # noqa: BLE001 — the changes still apply; said
        print(f"[cim] The operator's changes could not be projected from the model ({type(exc).__name__}: {exc}); "
              "applied directly.")
        app_data["_operator_difference"] = None
        return operated


def _operator_difference() -> dict | None:
    """The operator's standing changes to the model as loaded — the generator models (a unit's control, its
    set-points and limits) and the names given — as a CIM difference: what the base network is projected from.
    None with no network."""
    import cim_changes as cc
    loaded = app_data.get("net_loaded")
    if loaded is None:
        return None
    model, names = app_data.get("generator_model") or {}, app_data.get("element_names") or {}
    kept = app_data.get("_operator_difference")
    if kept and kept[0] == _operator_key(model, names):
        return kept[1]
    nid = str(app_data.get("loaded_fingerprint") or "local")
    if not model and not names:
        diff = {"added": [], "removed": [], "changed": [], "general": {}, "in_service": {}, "version": None}
    else:
        diff = cc.difference_of(loaded, _loaded_statements(), naming.apply(gm.apply(loaded, model), names), nid)
    app_data["_operator_difference"] = (_operator_key(model, names), diff)
    return diff


def _cim_base_statements(base) -> dict:
    """The base network's CIM model as statements (cim_changes.statements), kept per network: a new base (another
    network, the operator's changes) is a new object. A difference touches only the elements it changes, so the
    clock's moment at which the statements were written does not enter it."""
    import cim_changes as cc
    key = (app_data.get("loaded_fingerprint"), id(base))
    kept = app_data.get("_cim_base_statements")
    if not kept or kept[0] != key:
        kept = (key, cc.statements(base, str(app_data.get("loaded_fingerprint") or "local")))
        app_data["_cim_base_statements"] = kept
    return kept[1]


def _cim_record(name: str, base, net, edits: list | None = None) -> dict:
    """The proposal as a CIM difference against the base's model (cim_changes.translate), stored with it: what the
    proposal is, and what its network is projected from. If none can be made, the proposal is studied by its edits
    (`cim_error`, said in the log)."""
    import cim_changes as cc
    nid = str(app_data.get("loaded_fingerprint") or "local")
    try:
        diff = cc.translate(base, _cim_base_statements(base), edits or [], nid)
        return {"cim_difference": diff, "cim_summary": cc.summary(diff), "cim_translation": diff.get("translation"),
                "cim_basis": _cim_basis()}
    except Exception as exc:  # noqa: BLE001 — the proposal is studied by its edits; said
        print(f"[cim] Proposal {name!r}: no CIM difference ({type(exc).__name__}: {exc}); studied by its edits.")
        return {"cim_error": f"{type(exc).__name__}: {exc}"}


def _net_for(request=None):
    """The network a request studies.

    The shared object: deep-copy it before changing anything.
    """
    name = _network_name(request)
    if name != BASE_NETWORK:
        return _materialised(name)["net"]
    net = app_data.get("net")
    if net is None:
        raise HTTPException(status_code=503, detail="No network loaded yet.")
    return net


def _db_for(kind: str = "full", request=None):
    """That network's admittance database ("full"), or None while it has not
    been built. Outages need no database of their own (see build_ybus_full)."""
    key = _DB_KEYS[kind]
    name = _network_name(request)
    if name == BASE_NETWORK:
        return app_data.get(key)
    if app_data.get("admittance_source") == "uploaded_csv":
        # The base's admittances came from the operator's files; a proposal's
        # would come from pandapower — the comparison would mix two models.
        raise HTTPException(
            status_code=409,
            detail="The base network's admittances were uploaded as CSV files, so a "
                   "proposal cannot be optimised on a consistent model. Assessments "
                   "(power flows) of proposals still work.",
        )
    entry = _materialised(name)
    if entry["db_full"] is None and entry["db_error"] is None:
        try:
            entry["db_full"] = nl.build_ybus_full(entry["net"])
        except Exception as exc:
            entry["db_error"] = str(exc)
    if entry["db_error"]:
        raise HTTPException(status_code=422, detail=f"Proposal {name!r}: {entry['db_error']}")
    return entry["db_full"]


def _pg_max_for(request=None, net=None) -> dict:
    """{generator name -> Pmax} of the request's network.

    PG_MAX_DATA on the base. A proposal adds its own units, read from `net`
    (the network at the tick, where a pv or wind unit's maximum is what the
    resource gives) or, without one, from the proposal as built.
    """
    if _network_name(request) == BASE_NETWORK:
        return PG_MAX_DATA
    out = dict(PG_MAX_DATA)
    src = _net_for(request) if net is None else net
    named = "substation_name" if "substation_name" in src.sgen.columns else "name"
    for idx in src.sgen.index[lg._proposed_mask(src.sgen)]:
        name = src.sgen.at[idx, named]
        if not isinstance(name, str):
            name = src.sgen.at[idx, "name"]
        out[str(name)] = float(src.sgen.at[idx, "max_p_mw"])
    # A unit a proposal added on voltage control is a `gen` row.
    for idx in src.gen.index[lg._proposed_mask(src.gen)]:
        out[str(src.gen.at[idx, "name"])] = float(src.gen.at[idx, "max_p_mw"])
    return out


def _dataset_peaks(dataset: dict) -> dict:
    """`sandbox.dataset_peaks` of a dataset, computed once per dataset."""
    cache = app_data.setdefault("_peaks_cache", {})
    ts = list(dataset)
    key = (id(dataset), len(ts), ts[0] if ts else None, ts[-1] if ts else None)
    if key not in cache:
        cache.clear()  # one dataset at a time is enough; uploads replace it
        cache[key] = sb.dataset_peaks(dataset)
    return cache[key]


def _dataset_of(request) -> dict:
    """The dataset a request reads (measurements or forecasts)."""
    return _resolve_dataset(getattr(request, "data_source", None) or "measurements")[1]


def _scale_loads(net, factor) -> None:
    """Multiply demand by `factor`: a load-stress scenario, or one draw of
    demand uncertainty (probabilistic RSA, robust OPF, hosting capacity).

    A flat load a network proposal added (a data centre at a fixed size) is
    left as it is: it is a stated quantity, not a measured demand that could
    be higher or uncertain. An added load that follows its bus's demand
    (`follow_bus`) scales with it, as the demand it follows does.
    """
    f = float(factor)
    if f == 1.0 or not len(net.load):
        return
    rows = net.load.index[~sb.fixed_load_mask(net.load)]
    net.load.loc[rows, "p_mw"] *= f
    net.load.loc[rows, "q_mvar"] *= f


# The installed capacity of a unit capped at its resource, kept beside the cap (`_cap_to_resource`).
CAPACITY_COLUMN = "capacity_mw"


def _assumed_sources() -> dict:
    """This study's assumed unit sources (`assume_unit_sources`), keyed as declarations are (each unit's name
    as loaded); a unit the network does not have is left out."""
    raw = getattr(_study, "assumed_sources", None)
    loaded = app_data.get("net_loaded")
    if not raw or loaded is None:
        return {}
    out: dict = {}
    for unit, source in raw.items():
        try:
            out = sem.normalise_declarations(loaded, [{"unit": unit, "source": source}], out)
        except sem.DeclarationError:
            continue
    return out


def _declared_sources() -> dict:
    """The unit sources the studies read: the operator's declarations, then this study's assumptions."""
    return {**(app_data.get("unit_sources") or {}), **_assumed_sources()}


def _variable_units(net) -> dict:
    """{(table, index): "wind" | "solar"} — the units of the network as loaded that the CIM layer says are wind
    or solar (stated, named or declared; a proposal's own are its business). Empty with the layer switched off
    in the studies (the ablation's third arm), as before the layer."""
    if net is None or not studies_use_semantic_layer():
        return {}
    declared = _declared_sources()
    profile = (app_data.get("grid_profile") or {}).get("unit_sources") or {}
    key = (app_data.get("loaded_fingerprint"), json.dumps(declared, sort_keys=True), len(net.sgen), len(net.gen))
    cached = app_data.get("_variable_units")
    if cached and cached[0] == key:
        return cached[1]
    out = {}
    for table in ("gen", "sgen"):
        for i in net[table].index:
            if gm._proposed(net[table], i):
                continue
            f = sem.unit_source(net, table, i, declared, profile, cim=_cim_model())
            if f["value"] in sem.VARIABLE and f["basis"] in (sem.STATED, sem.NAMED):
                out[(table, int(i))] = f["value"]
    app_data["_variable_units"] = (key, out)
    return out


def _cap_to_resource(net) -> None:
    """Each wind and solar unit of the network (`_variable_units`) at most at its output this tick: the
    optimisations may curtail it, never raise it beyond what the wind or the sun gives — as a proposal's own
    pv and wind units already were. Its installed capacity is kept in `CAPACITY_COLUMN`, so the next tick on
    the same copy caps from it again."""
    for table, i in _variable_units(net):
        tbl = net[table]
        if i not in tbl.index:
            continue
        if CAPACITY_COLUMN not in tbl.columns:
            tbl[CAPACITY_COLUMN] = np.nan
        if "max_p_mw" not in tbl.columns:
            tbl["max_p_mw"] = np.nan                  # the other units keep no limit of their own, as before
        capacity = tbl.at[i, CAPACITY_COLUMN]
        if pd.isna(capacity):
            raw = tbl.at[i, "max_p_mw"] if "max_p_mw" in tbl.columns else np.nan
            # No capacity in the case: unlimited (the resource alone caps it); empty means "not capped yet".
            capacity = float(raw) if pd.notna(raw) and float(raw) > 0 else np.inf
            tbl.at[i, CAPACITY_COLUMN] = capacity
        p = max(float(tbl.at[i, "p_mw"]), 0.0)
        tbl.at[i, "max_p_mw"] = min(p, capacity)
        if "min_p_mw" in tbl.columns:
            tbl.at[i, "min_p_mw"] = 0.0


_MOMENTS_KEPT = 4096
_MOMENTS_LOCK = threading.Lock()


def _hash_meas_df(meas: pd.DataFrame) -> str:
    """Fast content hash for a tick measurement DataFrame."""
    try:
        return hashlib.sha1(pd.util.hash_pandas_object(meas, index=True).values.tobytes()).hexdigest()
    except TypeError:
        return hashlib.sha1(pd.util.hash_pandas_object(meas.astype(str), index=True).values.tobytes()).hexdigest()


def _moment_onto(net, meas, ts: str, subs: list, pf: float):
    """The tick's measurements on `net` (in place): the moment of the networks that share its measured elements
    (operating_point.py: computed once — the base and its proposals take the same — and applied by mRID); a network
    the allocation rebuilds is allocated on its own, as before."""
    import collections

    import operating_point as op
    sig = op.signature(net)
    if sig is None:
        return op.allocate(net, meas, subs, pf)[0]
    content = _hash_meas_df(meas)
    key = (sig, content, ts, round(float(pf), 6), hashlib.sha1(repr(list(subs)).encode()).hexdigest())
    nid = str(app_data.get("loaded_fingerprint") or "local")
    with _MOMENTS_LOCK:
        cache = app_data.get("_moments")
        if not isinstance(cache, collections.OrderedDict):
            cache = app_data["_moments"] = collections.OrderedDict()
        moment = cache.get(key)
        if moment is not None:
            cache.move_to_end(key)
    if moment is None:
        moment = op.compute(net, meas, subs, pf, nid)
        with _MOMENTS_LOCK:
            cache = app_data.get("_moments")
            if not isinstance(cache, collections.OrderedDict):
                cache = app_data["_moments"] = collections.OrderedDict()
            cache[key] = moment
            cache.move_to_end(key)
            while len(cache) > _MOMENTS_KEPT:
                cache.popitem(last=False)
    op.apply(net, moment, meas, subs, nid)
    return net


def _assign_tick(net, meas, ts: str, dataset: dict | None = None, subs: list | None = None,
                 resource_caps: bool = True):
    """Give `net` the values of one tick: measured loads and generation, then
    every element a proposal added at its own profile.

    `dataset` is the series the tick comes from (its peaks scale the
    `follow_bus`, `pv` and `wind` profiles); only needed when `net` has added
    elements. Returns (net, report) — the report lists each added element and
    what it injects at this tick, empty on the base.
    """
    subs = substations if subs is None else subs
    # Moved loads and units back on their measured bus, scaled ones unscaled:
    # the assignment below then gives them their own values.
    sb.before_tick(net)
    if ts == nom.NOMINAL:
        # The case's own values, per element and exactly — not spread per
        # substation at a 0.95 power factor as a tick is.
        try:
            net = nom.apply(net, _nominal_snapshot())
        except nom.NominalError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
    else:
        own = getattr(_study, "load_pf", None)
        pf = own if own is not None else _load_pf_setting()[0]
        net = _moment_onto(net, meas, ts, subs, pf)
        _study.pf_used = True
        share = net.get("_q_measured_share", 0.0) if hasattr(net, "get") else 0.0
        if share:
            seen = getattr(_study, "q_share", None) or (share, share)
            _study.q_share = (min(seen[0], share), max(seen[1], share))
    # What a proposal changed on existing loads and units (set_parameter,
    # scale, move_element) wins over the measurements, at every tick.
    sb.apply_overrides(net)
    # Units the operator set to a fixed power factor: Q for this tick's P.
    gm.set_reactive(net)
    # Wind and solar can be curtailed, not raised: an optimisation may not ask for more than the resource gives.
    if resource_caps and ts != nom.NOMINAL:
        _cap_to_resource(net)
    if not (lg._proposed_mask(net.load).any() or lg._proposed_mask(net.sgen).any()
            or lg._proposed_mask(net.gen).any()):
        return net, []
    if dataset is None:
        raise HTTPException(status_code=500, detail="Internal: a proposal tick needs its dataset.")
    try:
        report = sb.apply_profiles(net, ts, meas, _dataset_peaks(dataset))
    except sb.EditError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    wrong = sb.check_profiles(net, report)
    if wrong:
        raise HTTPException(status_code=500, detail="Added elements were overwritten: " + "; ".join(wrong))
    if getattr(_tick_report, "first", "unset") is None:
        _tick_report.first = {"timestamp": ts, "elements": report}
    return net, report


def _proposal_card(name: str) -> dict:
    """What a result on proposal `name` carries about it."""
    proposal = _proposals().get(name)
    if proposal is None:
        raise HTTPException(status_code=409, detail=f"Proposal {name!r} was discarded during the study.")
    return {"id": name, "edits_hash": proposal["hash"],
            "base": "the loaded network, unchanged",
            "edits": list(proposal["summary"]["edits"])}


def _resolve_dataset(data_source: str = "measurements"):
    """Resolve a tool's requested data source to a (timestamps, table, label) tuple.

    ``data_source`` is the LLM-facing selector:
      - ``"measurements"`` (default) → historical actuals driving the sim clock.
      - ``"forecasts"`` → the look-ahead planning series.

    Returns ``(timestamps_list, measurements_dict, label)``.

    Raises ``HTTPException(400)`` if forecasts are requested but none are loaded,
    so the LLM gets a clear, actionable error rather than a silent fallback.
    """
    src = (data_source or "measurements").strip().lower()
    if src == nom.NOMINAL:
        return [nom.NOMINAL], {nom.NOMINAL: _nominal_measurements()}, nom.NOMINAL
    if src in ("forecast", "forecasts"):
        ts = app_data.get("forecast_timestamps") or []
        if not ts:
            raise HTTPException(
                status_code=400,
                detail="No forecast data is loaded. Upload a forecast dataset, or "
                       "call this tool with data_source='measurements'.",
            )
        return ts, app_data["forecasts"], "forecasts"
    if src not in ("measurement", "measurements"):
        raise HTTPException(
            status_code=400,
            detail=f"Unknown data_source {data_source!r}. Use 'measurements', 'forecasts' or 'nominal'.",
        )
    return app_data["timestamps"], app_data["measurements"], "measurements"


def _nominal_snapshot() -> dict:
    """The loaded network's nominal point, or a 422 saying why it cannot be used."""
    snap = app_data.get("nominal")
    ok, why = nom.usable(snap)
    if not ok:
        raise HTTPException(status_code=422, detail=f"The nominal operating point is not available. {why}")
    return snap


def _nominal_measurements() -> pd.DataFrame:
    """The nominal point in the measurement schema (per substation), so code
    reading a tick's table works on it. The study itself uses the exact
    per-element values (`_assign_tick`)."""
    snap = _nominal_snapshot()
    net = _net_for(None)          # the base: rows a proposal adds are not in the snapshot
    names = list(substations)

    def key(bus: int) -> str:
        return sb.measurement_key_for_bus(net, bus, names) or measurement_name(net, bus)

    return nom.as_measurements(net, snap, key)


def _window_dataset(data_source: str = "measurements"):
    """`_resolve_dataset` for studies over a time window: the nominal point is
    one moment with no time, so they refuse it with the reason."""
    if (data_source or "").strip().lower() == nom.NOMINAL:
        raise HTTPException(
            status_code=400,
            detail="The nominal operating point is a single moment with no time, so a study over a "
                   "time window cannot use it. Use data_source='measurements' or 'forecasts' here, "
                   "or a point study (security assessment, N-1, OPF, snapshot…) with "
                   "data_source='nominal'.")
    return _resolve_dataset(data_source)


def _dispatch_rows_from_overrides(dispatch_overrides):
    """Normalize custom dispatch overrides into activated_resources-like rows.

    Supported input forms:
    - {"GenName": 3.2}                              # P only
    - {"GenName": {"p_mw": 3.2, "q_mvar": 0.4}} # P/Q explicit
    - {"GenName": {"Pg_new": 3.2, "Qg_new": 0.4}}
    """
    rows = []
    if not isinstance(dispatch_overrides, dict):
        return rows

    for elem, spec in dispatch_overrides.items():
        row = {"element": str(elem)}
        p_new = None
        q_new = None
        if isinstance(spec, dict):
            p_new = spec.get("p_mw", spec.get("Pg_new", spec.get("p")))
            q_new = spec.get("q_mvar", spec.get("Qg_new", spec.get("q")))
        else:
            p_new = spec

        if p_new is not None:
            try:
                row["Pg_new"] = float(p_new)
            except Exception:
                pass
        if q_new is not None:
            try:
                row["Qg_new"] = float(q_new)
            except Exception:
                pass

        if "Pg_new" in row or "Qg_new" in row:
            rows.append(row)

    return rows


def _voltage_unit_as_injection(net, requested: str) -> tuple[str, tuple[float, float] | None] | None:
    """If `requested` names a voltage-controlled unit (net.gen) and no static
    generator, replace it in `net` (solved) by a static generator injecting
    what it injects now. Returns (a note saying so, the unit's own reactive
    limits (min, max) Mvar when it has them), else None.

    By any name the unit answers to (`resolve.find_unit`) — observed live:
    'Bus_7' matched nothing, and the envelope of the demo's units failed for
    want of static generators."""
    if net.gen.empty or not str(requested or "").strip():
        return None
    try:
        rv.find_unit(net, requested, ("sgen",))
        return None                                   # a static generator: swept as it is
    except rv.ResolveError:
        pass
    try:
        found = rv.find_unit(net, requested, ("gen",))
    except rv.ResolveError:
        return None
    idx, row = found.idx, net.gen.loc[found.idx]
    name = found.label
    p, q = float(net.res_gen.at[idx, "p_mw"]), float(net.res_gen.at[idx, "q_mvar"])
    q_lo, q_hi = (pd.to_numeric(row.get(k), errors="coerce") for k in ("min_q_mvar", "max_q_mvar"))
    limits = (float(q_lo), float(q_hi)) if pd.notna(q_lo) and pd.notna(q_hi) and q_lo < q_hi else None
    pp.create_sgen(net, bus=int(row["bus"]), p_mw=p, q_mvar=q, name=name,
                   max_p_mw=row.get("max_p_mw"), min_p_mw=row.get("min_p_mw"), controllable=True)
    net.gen.drop(index=idx, inplace=True)
    pp.runpp(net, algorithm="nr", numba=False)
    note = (f"{name} holds a voltage set-point in operation; for this envelope it is an injection of "
            f"active and reactive power, from where it runs now ({p:.2f} MW, {q:.2f} Mvar)"
            + (f", within its own reactive limits ({limits[0]:g} to {limits[1]:g} Mvar)." if limits else "."))
    return note, limits


def _apply_dispatch_to_net(net, dispatch_rows):
    """Apply dispatch rows (element, Pg_new, Qg_new) to sgen/gen/ext_grid
    setpoints. A voltage-controlled unit (net.gen) takes the active power; its
    reactive power follows its set-point.

    Returns a summary dict with applied/skipped element names.
    """
    if not dispatch_rows:
        return {"applied": 0, "total": 0, "applied_elements": [], "skipped_elements": []}

    def _norm_name(v):
        return str(v).strip().casefold()

    sgen_lookup = {}
    if hasattr(net, "sgen") and not net.sgen.empty:
        for idx, row in net.sgen.iterrows():
            labels = []
            for col in ("substation_name", "name"):
                if col in net.sgen.columns:
                    raw = row.get(col, None)
                    if pd.notna(raw) and str(raw).strip():
                        labels.append(str(raw).strip())
            bus_val = row.get("bus", None)
            try:
                b = int(bus_val)
                labels.extend([f"Bus {b}", f"Gen_bus{b}"])
            except Exception:
                pass
            for label in labels:
                sgen_lookup[_norm_name(label)] = int(idx)

    gen_lookup = {}
    if hasattr(net, "gen") and not net.gen.empty:
        for idx, row in net.gen.iterrows():
            raw = row.get("name", None)
            labels = [str(raw).strip()] if pd.notna(raw) and str(raw).strip() else []
            labels.append(f"Gen_bus{int(row['bus'])}")
            for label in labels:
                gen_lookup.setdefault(_norm_name(label), int(idx))

    ext_lookup = {}
    if hasattr(net, "ext_grid") and not net.ext_grid.empty:
        for idx, row in net.ext_grid.iterrows():
            labels = ["ExtGrid_0", "Slack", "External Grid"]
            raw_name = row.get("name", None)
            if pd.notna(raw_name) and str(raw_name).strip():
                labels.append(str(raw_name).strip())
            for label in labels:
                ext_lookup[_norm_name(label)] = int(idx)

    applied = []
    skipped = []
    for row in dispatch_rows:
        elem = str(row.get("element", "")).strip()
        if not elem:
            continue
        key = _norm_name(elem)
        p_new = row.get("Pg_new", None)
        q_new = row.get("Qg_new", None)

        if key in sgen_lookup:
            sidx = sgen_lookup[key]
            try:
                if p_new is not None:
                    net.sgen.at[sidx, "p_mw"] = float(p_new)
                if q_new is not None and "q_mvar" in net.sgen.columns:
                    net.sgen.at[sidx, "q_mvar"] = float(q_new)
                applied.append(elem)
                continue
            except Exception:
                skipped.append(elem)
                continue

        if key in gen_lookup and p_new is not None:
            net.gen.at[gen_lookup[key], "p_mw"] = float(p_new)
            applied.append(elem)
            continue

        if key in ext_lookup:
            eidx = ext_lookup[key]
            try:
                if p_new is not None:
                    net.ext_grid.at[eidx, "p_mw"] = float(p_new)
                if q_new is not None and "q_mvar" in net.ext_grid.columns:
                    net.ext_grid.at[eidx, "q_mvar"] = float(q_new)
                applied.append(elem)
                continue
            except Exception:
                skipped.append(elem)
                continue

        skipped.append(elem)

    return {
        "applied": len(applied),
        "total": len(dispatch_rows),
        "applied_elements": applied,
        "skipped_elements": skipped,
    }


class AdvanceTimeRequest(BaseModel):
    """Request body for ``POST /api/time/advance``.

    Attributes
    target_timestamp : str | None
        If provided, jump the simulation clock directly to this timestamp
        instead of stepping forward by one tick. Accepts full timestamp
        strings (e.g. ``"2022-03-15 08:00"`` or ``"2022-03-15 08:00:00"``).
        Prefix matching is supported so partial strings resolve to the
        first matching tick. If ``None`` (default), advances by one tick.
    """
    target_timestamp: str | None = None


# Generic limits, used only when no network is loaded to supply its own.
_STATIC_VM_LOWER = 0.95
_STATIC_VM_UPPER = 1.05


def _network_limits() -> dict[str, float]:
    """The loaded network's own security limits.

    Also the default voltage band inside the OPF (`opf_vm_*`): a corrective
    dispatch is judged against the same limits the assessment flagged it by,
    unless the caller asks for different ones. The OPF used to default to a
    generic 0.95–1.05 whatever the network's band.
    """
    gp = app_data.get("grid_profile") or {}
    loading = float(gp.get("max_loading_pct", 100.0) or 100.0)
    vlo = float(app_data.get("default_vm_lower", _STATIC_VM_LOWER))
    vhi = float(app_data.get("default_vm_upper", _STATIC_VM_UPPER))
    return {
        "vm_lower_pu": vlo,
        "vm_upper_pu": vhi,
        "max_line_loading_pct": loading,
        "max_trafo_loading_pct": loading,
        "opf_vm_lower": vlo,
        "opf_vm_upper": vhi,
    }


def _fill_network_limits(request) -> None:
    """Give every limit field the caller did not send the network's own value.

    Called from `_NetworkLimitsMixin` on every request model. An explicit
    value always wins — including one equal to a generic default.
    """
    sent = request.model_fields_set
    for field, limit in _network_limits().items():
        # (`opf_vm_*` exist only on the OPF requests; the check below skips
        # every field a request does not declare.)
        if field in type(request).model_fields and field not in sent:
            setattr(request, field, limit)


LOAD_PF_MIN = 0.5


class _NetworkLimitsMixin(BaseModel):
    """Fills every security limit the caller did not send with the network's own.

    Request models declare `vm_upper_pu`, `vm_lower_pu`, `max_line_loading_pct`
    and `max_trafo_loading_pct` with generic defaults. Those defaults used to
    double as "not specified": `_effective_thresholds` replaced any value equal
    to 0.95 / 1.05 / 90 with the network's limits, so an operator who *asked*
    for exactly 0.95–1.05 p.u. or 90 % was silently given 0.94–1.06 / 100 on
    the bundled networks. And endpoints that never called it (N-1, envelope,
    hosting capacity, robust OPF) judged the same state against different
    limits from the RSA.

    Whether a field was sent is now what decides, read from pydantic's own
    record of the fields set — one rule, applied to every request that carries
    limits, wherever it is built.
    """

    # Power factor (lagging) giving each measured load its reactive power, for
    # this study only; None = the session setting (`/api/assumptions`).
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


def _non_negative_capacities(value: dict | None) -> dict | None:
    """A unit's output range is in [0, capacity]: a negative minimum is not
    curtailment (a minimum of 0 already allows that) but a unit drawing power,
    and the power-factor cone then admits the mirrored reactive range. The
    agent's validator refuses it too."""
    bad = {k: v for k, v in (value or {}).items() if v is not None and float(v) < 0}
    if bad:
        raise ValueError(f"unit output limits cannot be negative: {bad}. Use 0 to let a unit be turned down fully.")
    return value


class _TimeseriesRequest(_NetworkLimitsMixin):
    """Mixin for every tool that reads the timeseries.

    ``data_source`` lets the LLM choose which dataset the tool operates on:
      - ``"measurements"`` (default): historical actuals; point tools default to
        the live simulation clock.
      - ``"forecasts"``: read-only look-ahead series; point tools default to the
        first forecast tick.
    ``timestamp`` optionally targets one tick within the chosen source (ISO
    prefix matching, e.g. ``'2000-01-09 18'``). When omitted the default above
    applies. The two series may share timestamps (a forecast of measured days).
    ``network`` names the grid studied: ``"base"`` (default) or a proposal id.
    ``assume_unit_sources``: {unit: source} taken as declared for this study
    only, nothing kept — how the reading check asks whether a conclusion
    depends on a fact the CIM layer does not know (an unknown unit counted as
    wind, a unit known only by its name counted as conventional).
    """
    data_source: str = "measurements"
    timestamp: str | None = None
    network: str | None = None
    assume_unit_sources: dict[str, str] | None = None


class GridRequest(_TimeseriesRequest):
    """Request body for ``POST /api/grid/rsa``.

    Attributes
    load_scaling_factor : float
        Multiplicative stress factor applied to every load's P and Q
        before the power flow runs. 1.0 = nominal, 2.0 = doubled
        demand. Driven by the Global Load Stress slider in the UI.
    vm_upper_pu : float
        Upper voltage limit in p.u. Default 1.05.
    vm_lower_pu : float
        Lower voltage limit in p.u. Default 0.95.
    max_line_loading_pct : float
        Thermal overload threshold for lines in %. Default 90.
    max_trafo_loading_pct : float
        Thermal overload threshold for transformers in %. Default 90.
    """
    load_scaling_factor: float = 1.0
    sgen_scaling_factor: float = 1.0
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0
    # A corrective option's reference ("S3:cheapest"): the study runs with its
    # dispatch applied, at its moment or a later one (its set-points held).
    option: str | None = None
    # island_mode: bool = False was meant to be added for testing without the swedish slack bus as a contingency event


class WorstCaseRequest(_NetworkLimitsMixin):
    """Request body for ``POST /api/rsa/worst_case``.

    Attributes
    ----------
    metric : str
        The stress metric to find the worst timestamp for.
        One of: 'violations', 'slack_import', 'max_voltage', 'min_voltage', 'max_loading'.
    n_steps : int | None
        Number of ticks to scan from the current index. None = scan all remaining.
    step_size : int
        Scan every Nth tick for speed. Default 1 (every tick).
    vm_upper_pu / vm_lower_pu : float
        Voltage violation thresholds in p.u.
    max_line_loading_pct / max_trafo_loading_pct : float
        Thermal overload thresholds.
    """
    metric: str = "violations"
    n_steps: int | None = None
    step_size: int = 1
    data_source: str = "measurements"  # "measurements" (live actuals) or "forecasts"
    network: str | None = None         # "base" or a proposal id
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0


class ContingencyRequest(_TimeseriesRequest):
    """Request body for ``POST /api/contingency/simulate`` (no optimizer).

    Attributes
    element_type : str
        Either ``"line"`` or ``"trafo"``. Anything else will return HTTP 400.
    element_index : int
        Row index in ``net.line`` or ``net.trafo`` to take out of service.
    load_scaling_factor : float
        Same semantics as :class:`GridRequest`.
    vm_upper_pu : float
        Upper voltage limit in p.u. Default 1.05.
    vm_lower_pu : float
        Lower voltage limit in p.u. Default 0.95.
    max_line_loading_pct : float
        Thermal overload threshold for lines in %. Default 90.
    max_trafo_loading_pct : float
        Thermal overload threshold for transformers in %. Default 90.
    """
    element_type: str
    element_index: int
    load_scaling_factor: float = 1.0
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0
    # A corrective option's reference: the outage studied with its dispatch applied.
    option: str | None = None
    # island_mode: bool = False was meant to be added without the swedish slack bus as a contingency event


class ContingencySweepRequest(GridRequest):
    """Request body for ``POST /api/contingency/simulate_all``. ``option``: a
    corrective option's reference from an options result ("S3:cheapest") —
    the sweep then runs at that option's network and load level, with its
    dispatch applied (and, for an option after an outage, that outage), at
    its moment or a later one (its set-points held). ``scope``: only the
    outages of a feeder, a substation or a voltage level ("20 kV"), as the
    CIM layer gives them (`semantics.scope_branches`); omitted, every line and
    transformer."""
    scope: str | None = None


class ContingencyOptimizeRequest(_TimeseriesRequest):
    """Request body for ``POST /api/contingency/optimize``.

    Same fields as :class:`ContingencyRequest` but this endpoint additionally
    runs topological surgery + Pyomo to fix the resulting violations.
    """
    # False: a check re-running this study under another reading (the agent's
    # reading check) — nothing is kept: no option set, no "last dispatch".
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
    # As for the flexibility OPF: the operator's conditions, and several
    # corrective options (or near-optimal alternatives) after the outage.
    hold_units: list[str] = []
    options: bool = False
    near_optimal: bool = False
    near_optimal_pct: float = Field(default=10.0, gt=0, le=100)
    near_optimal_methods: list[Literal["hsj", "unit_ranges", "objectives", "random"]] = []
    near_optimal_count: int = Field(default=5, ge=1, le=5)
    branch_limits: dict[str, float] = {}


class FlexibilityRequest(_TimeseriesRequest):
    """Request body for ``POST /api/flexibility/optimize``.

    Attributes
    ----------
    load_scaling_factor : float
        Load multiplier. Defaults to 1.0 (actual current load).
    disabled_generators : list[str]
        Units taken offline before solving (static generators and
        voltage-controlled units, by the names results use); an unknown
        name is refused. The UI currently forwards at most one entry.
    slack_max_mw : float
        Maximum bidirectional capacity (MW) of the external-grid
        interface. Same semantics and clamp as :class:`KPIRequest`.
        Drives the same global slider as the KPI tab so the dispatch
        reported here is consistent with the KPI numbers.
    opf_vm_upper : float
        Voltage upper bound enforced inside the OPF (p.u.). Default 1.05.
    opf_vm_lower : float
        Voltage lower bound enforced inside the OPF (p.u.). Default 0.95.
    opf_lambda_p : float
        Weight on active power deviation squared in the OPF objective. Default 0.01.
    opf_lambda_q : float
        Weight on reactive power deviation squared in the OPF objective. Default 0.001.
    pg_max_overrides : dict[str, float]
        Per-substation active power upper bound overrides (MW). Keys are substation names.
        Merged on top of the hardcoded Pg_max_data defaults inside the OPF engine.
    pg_min_overrides : dict[str, float]
        Per-unit active power lower bound overrides (MW), for must-run
        constraints. Not negative (refused): every unit's minimum is 0 MW
        already, so it can be turned down fully.
    """
    # False: a check re-running this study under another reading (the agent's
    # reading check) — nothing is kept: no option set, no "last dispatch".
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
    # Units that keep their active power at the schedule (the operator's
    # conditions: "without Gen 2", "don't call the battery"); pinned at their
    # MW at this moment, in the one dispatch and in every option.
    hold_units: list[str] = []
    # Lines or transformers held below a share of their rating, % ("L30": 80):
    # to avoid violations on chosen branches, or to keep headroom on one that
    # overloads after outages. Replaces the safety margin on those branches.
    branch_limits: dict[str, float] = {}
    # With options: instead of the named strategies, the cheapest option and up
    # to `near_optimal_count` near-optimal alternatives, each within
    # `near_optimal_pct` of its cost, found by `near_optimal_methods`
    # (Hop-Skip-Jump, unit ranges, other objectives, random directions) and
    # picked farthest-first (flex_options.generate_near_optimal).
    near_optimal: bool = False
    near_optimal_pct: float = Field(default=10.0, gt=0, le=100)
    # An N-1 security study (scopf.py): the dispatch that stays within limits
    # after each critical outage — "preventive" (no action needed), "corrective"
    # (an action within each unit's reach exists), or "both" — compared with the
    # least-disturbance and cheapest options by their N-1 screens.
    n1: Literal["preventive", "corrective", "both"] | None = None
    n1_outages: list[str] = []                       # outages to study; default: the critical ones
    # Loading allowed after an outage; None = the network's own limit, the one
    # every N-1 screen uses (100 % on the bundled networks), so they agree.
    n1_emergency_loading_pct: float | None = Field(default=None, ge=50, le=150)
    n1_reach_pct: float = Field(default=20.0, gt=0, le=100)
    # After an outage, corrective actions may also reduce load — demand
    # response, then load relief — when redispatch alone cannot secure it.
    n1_load_reduction: bool = True
    # Near-optimal: which MGA methods fill the pool (default: all), and how
    # many alternatives to show.
    near_optimal_methods: list[Literal["hsj", "unit_ranges", "objectives", "random"]] = []
    near_optimal_count: int = Field(default=5, ge=1, le=5)
    # True: several corrective dispatches (flex_options.py), each the solution
    # of a strategy, scored the same way — instead of the one least-disturbance
    # dispatch. The default dispatch is unchanged either way.
    options: bool = False
    # Start from a corrective option ("S3:cheapest") instead of the schedule:
    # its set-points held to this moment (its own or a later one) are what the
    # corrective action changes — "we took the cheapest at 20:00; what now at 21:00?"
    from_option: str | None = None


class _KPIStudy(BaseModel):
    """What a KPI study takes at one moment and over a window (`kpis.py`):
    the corrective options' conditions, and what to compare the schedule with."""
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
    # A corrective option to compare with the schedule, by its ref ("S3:cheapest"),
    # held from its own moment at a later one; default: the cheapest at each moment.
    option: str | None = None
    # Also the cost of N-1 security: a security-constrained OPF at each moment (slower).
    n1: Literal["preventive", "corrective", "both"] | None = None

    @field_validator("pg_max_overrides", "pg_min_overrides")
    @classmethod
    def _capacities_not_negative(cls, value):
        return _non_negative_capacities(value)


class KPIRequest(_KPIStudy, _TimeseriesRequest):
    """Request body for ``POST /api/kpi/evaluate``: the indicators at one
    moment, the schedule against a corrective action. The `vm_*_pu` and
    `max_*_loading_pct` limits judge each state's power flow (the network's own
    unless sent); `opf_vm_*` bound the corrective options' OPF."""
    load_scaling_factor: float = 1.0
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0
    opf_vm_upper: float | None = None
    opf_vm_lower: float | None = None


class ElementTimeseriesRequest(_TimeseriesRequest):
    """Request body for ``POST /api/grid/element_timeseries``.

    Attributes
    ----------
    element_type : str
        One of ``'bus'``, ``'line'``, or ``'trafo'``.
    element_name : str
        Partial or exact element name. Case-insensitive substring match
        against the ``name`` column of the corresponding pandapower table.
        For buses use substation name fragments (e.g. ``'Alpha'``).
        Integer string accepted as fallback index.
    start_timestamp : str | None
        Prefix of the first timestamp to include (e.g. ``'2022-01-03'``).
        If ``None``, starts at the current simulation index.
    end_timestamp : str | None
        Prefix of the last timestamp to include (inclusive).
        If ``None``, extends to the end of the dataset.
    n_steps : int | None
        Cap on the number of ticks to scan. Applied after resolving the
        start index.
    step_size : int
        Scan every Nth tick. Default 1 (every tick). Use 4 for hourly.
    load_scaling_factor : float
        Multiplicative load multiplier. Default 1.0.
    vm_upper_pu / vm_lower_pu : float
        Voltage violation thresholds stored in the response for the renderer.
    max_line_loading_pct / max_trafo_loading_pct : float
        Thermal thresholds stored in the response for the renderer.
    """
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
    """Request body for ``POST /api/rsa/scan_scenarios``.

    Attributes
    ----------
    sgen_scales : list[float]
        Renewable output scaling factors to compare. Default is
        ``[0.7, 1.0, 1.3]``: low, as measured, high — fixed multipliers, not
        percentiles of any distribution. Each value multiplies all sgen
        ``p_mw`` and ``q_mvar`` columns (each unit keeps its power factor)
        before ``pp.runpp`` is called. 1.0 = measured output.
    start_timestamp / end_timestamp : str | None
        ISO prefix for time window endpoints. Prefix matching supported.
    n_steps : int | None
        Cap on the number of ticks to scan per scenario.
    step_size : int
        Sample every Nth tick. Default 1.
    load_scaling_factor : float
        Multiplicative load multiplier applied in every scenario.
    vm_upper_pu / vm_lower_pu : float
        Voltage violation thresholds. Default 1.05 / 0.95.
    max_line_loading_pct / max_trafo_loading_pct : float
        Thermal overload thresholds. Default 90.0.
    """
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
    """Request body for ``POST /api/rsa/probabilistic``.

    Attributes
    ----------
    n_samples : int
        Number of Latin Hypercube samples to draw. Default 200.
    sgen_sigma : float
        Relative std deviation for renewable forecast error around the current
        sgen estimate. Default 0.00 (disabled unless explicitly requested).
        Uncertainty is applied to available
        renewable resource (with capacity clipping and setpoint ceiling), not
        directly to commanded setpoints.
    load_sigma : float
        Relative std deviation for the load multiplier distribution. Default 0.05 (±5%).
    vm_upper_pu / vm_lower_pu : float
        Voltage violation thresholds. Default 1.05 / 0.95.
    max_line_loading_pct / max_trafo_loading_pct : float
        Thermal overload thresholds. Default 90.0.
    """
    n_samples: int = 200
    sgen_sigma: float = 0.0
    load_sigma: float = 0.05
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0


class HistoricalRiskRequest(_TimeseriesRequest):
    """Request body for ``POST /api/rsa/historical_risk``.

    Empirical exceedance / near-miss statistics over a historical window,
    with optional conditional bins (`condition`, `n_bins`). A near miss is
    within `near_miss_band` (p.u.) of a voltage limit or `near_miss_band_pct`
    (percentage points) of a loading limit.
    """
    target: str = "all"
    window_start: str | None = None
    window_end: str | None = None
    condition: str | None = None
    n_bins: int = 4
    near_miss_band: float = 0.005          # p.u., buses
    near_miss_band_pct: float = Field(default=5.0, ge=0, le=100)   # percentage points, lines and trafos
    worst_n: int = 5
    load_scaling_factor: float = 1.0
    vm_upper_pu: float = 1.05
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0
    parallel: bool = False
    max_workers: int | None = None


class FlexibilityEnvelopeRequest(_TimeseriesRequest):
    """Request body for ``POST /api/flexibility/envelope``.

    Sweeps a target generator over a rectangular (P, Q) grid while holding
    all other generators at their current setpoints. Returns a feasibility
    map: for each (P, Q) point, whether voltages and thermal loading stay
    within limits.

    Attributes
    ----------
    gen_name : str
        Substation name of the generator to sweep (e.g. ``"Echo"``).
    p_min_mw / p_max_mw : float | None
        Active power sweep range. Defaults to ``[0.0, PG_MAX_DATA[gen_name]]``.
    q_min_mvar / q_max_mvar : float | None
        Reactive power sweep range. Defaults to ``±max(P_base × tan(acos(0.9)), 0.3)``
        (the PF 0.9 capability at the unit's present output).
    resolution : int
        Grid resolution: ``resolution × resolution`` power-flow runs. Default 20.
        Capped at 25 to keep response time under ~10 s with parallel execution.
    vm_upper_pu / vm_lower_pu : float
        Voltage violation thresholds. Unset: the network's own limits.
    max_line_loading_pct / max_trafo_loading_pct : float
        Thermal overload thresholds. Unset: the network's own limits.
    load_scaling_factor : float
        Load stress multiplier applied before the sweep. Default 1.0.
    """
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
    reference_state: str = "scada"  # "scada" | "post_opf" | "custom"
    dispatch_overrides: dict | None = None


class HostingCapacityRequest(_TimeseriesRequest):
    """Request body for ``POST /api/flexibility/hosting_capacity``.

    First implementation slice is deterministic and single-bus only. The
    default behavior evaluates all three ``q_mode`` variants in one call so
    the spread is visible to the user.
    """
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


class FetchDataRequest(BaseModel):
    """Request body for ``POST /api/eddk/fetch``.

    Date strings are YYYY-MM-DD. They are parsed by
    ``pipeline_functions.define_timespan``.
    """
    start_date: str = "2022-08-01"
    end_date: str = "2022-08-02"


class PushDataRequest(BaseModel):
    """Placeholder for the Phase-4 EDDK push payload. Intentionally empty."""
    pass


class ResetActiveNetworkRequest(BaseModel):
    """Request body for ``POST /api/network/reset_active``; no profile: the default."""
    profile_name: str | None = DEFAULT_GRID_PROFILE


def _build_and_store_ybus(net) -> None:
    """Build Ybus databases on-the-fly from *net* and populate app_data."""
    print("[lifespan] Building Ybus databases on-the-fly...")
    t0 = time.time()
    try:
        app_data["db_full"] = nl.build_ybus_full(net)
        app_data["admittance_source"] = "generated"
        print(f"[lifespan] Ybus ready in {round(time.time() - t0, 2)}s.")
    except Exception as exc:
        print(f"[lifespan] Ybus build failed (flex/OPF will be unavailable): {exc}")


def _extract_vm_limits(net) -> tuple[float, float]:
    """Return (vm_lower, vm_upper) in p.u. from the bus table, falling back to 0.95/1.05."""
    vm_lower = 0.95
    vm_upper = 1.05
    if "min_vm_pu" in net.bus.columns:
        vals = net.bus["min_vm_pu"].dropna()
        if not vals.empty:
            vm_lower = round(float(vals.min()), 4)
    if "max_vm_pu" in net.bus.columns:
        vals = net.bus["max_vm_pu"].dropna()
        if not vals.empty:
            vm_upper = round(float(vals.max()), 4)
    return vm_lower, vm_upper


def _normalize_tap_policy(raw_policy: str | None) -> str:
    """Normalize user-provided transformer tap policy.

    Supported values:
      - ``current``: preserve current tap positions from the uploaded file
        and redefine ``tap_neutral`` to match them.
      - ``neutral``: force ``tap_pos = tap_neutral``.
    """
    val = str(raw_policy or "current").strip().lower()
    aliases_current = {"current", "preserve", "as_is", "as-is", "uploaded"}
    aliases_neutral = {"neutral", "tap_neutral", "tap-neutral"}
    if val in aliases_current:
        return "current"
    if val in aliases_neutral:
        return "neutral"
    raise ValueError(f"Unknown tap_policy {raw_policy!r}. Use 'current' or 'neutral'.")


def _apply_tap_policy(net, tap_policy: str, context: str = "upload") -> None:
    """Apply transformer tap policy in-place for any supported network format."""
    if net.trafo.empty:
        return
    if "tap_pos" not in net.trafo.columns or "tap_neutral" not in net.trafo.columns:
        return

    policy = _normalize_tap_policy(tap_policy)
    diff_mask = (net.trafo["tap_pos"] != net.trafo["tap_neutral"]).fillna(False)
    changed = int(diff_mask.sum())

    if policy == "neutral":
        net.trafo["tap_pos"] = net.trafo["tap_neutral"]
        if changed:
            print(f"[{context}] Tap policy=neutral applied to {changed} trafo(s): tap_pos <- tap_neutral")
        return

    # policy == "current": the taps as imported, untouched. It used to set
    # tap_neutral = tap_pos, which made every imported off-nominal ratio 1.0 —
    # the opposite of keeping the current taps (review 2.3).
    if changed:
        print(f"[{context}] Tap policy=current: {changed} trafo(s) keep their imported tap positions")


def _write_upload_sentinel(
    network_path: str,
    grid_profile: dict,
    convert_gen_to_sgen: bool,
    tap_policy: str,
) -> None:
    """Write a JSON sentinel so the backend can restore the uploaded network on restart."""
    record = {
        "network_path": network_path,
        "grid_profile": grid_profile,
        "convert_gen_to_sgen": convert_gen_to_sgen,
        "tap_policy": tap_policy,
        "uploaded_at": time.time(),
    }
    try:
        with open(_LAST_UPLOAD_SENTINEL, "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2)
        print(f"[upload] Sentinel written → {_LAST_UPLOAD_SENTINEL}")
    except Exception as exc:
        print(f"[upload] WARNING: Could not write upload sentinel: {exc}")


def _parse_timeseries_csv(content: bytes, kind: str | None = None) -> tuple[dict, list]:
    """Parse a long-format timeseries CSV into (measurements_dict, timestamps_list).

    Shared by the measurement and forecast upload/restore paths. Optional
    reactive columns (`consumption_mvar`, `production_mvar`) are kept
    (data_quality.py). With `kind`, the parse notes are kept for that dataset's
    quality report. Raises ``ValueError`` with a human-readable message on any
    problem so callers can surface it as a 400 or log it on restart.
    """
    measurements, timestamps, notes = dq.parse(content)
    if kind:
        app_data.setdefault("_parse_notes", {})[kind] = notes
    return measurements, timestamps


def _voltage_substations() -> set:
    """Substations whose units control voltage (they decide their own Q)."""
    net = _net_for(None)
    names = list(substations)
    out = set()
    for idx in net.gen.index[~lg._proposed_mask(net.gen)] if len(net.gen) else []:
        bus = int(net.gen.at[idx, "bus"])
        out.add(sb.measurement_key_for_bus(net, bus, names) or measurement_name(net, bus))
    return out


def _data_quality(kind: str) -> dict | None:
    """The quality report of a loaded dataset ("measurements" / "forecasts"),
    cached until the data or the generator model change."""
    dataset = app_data.get("measurements" if kind == "measurements" else "forecasts") or {}
    if not dataset:
        return None
    key = (id(dataset), len(dataset), _assumptions_key())
    cache = app_data.setdefault("_quality_cache", {})
    if cache.get(kind, (None,))[0] != key:
        report = dq.quality(dataset, (app_data.get("_parse_notes") or {}).get(kind), _voltage_substations())
        report["source"] = app_data.get(f"{kind}_source")
        cache[kind] = (key, report)
    return cache[kind][1]


def _empty_admittance_entry() -> dict:
    return {
        "Yff_r": {},
        "Yff_i": {},
        "Yft_r": {},
        "Yft_i": {},
        "TAPS": [],
        "trafo_ranges": {},
        "trafo_defaults": {},
        "branch_to_trafo": {},
    }


def _parse_upload_admittance_csvs(core_content: bytes, meta_content: bytes, net) -> tuple[dict, dict, dict, dict]:
    """Parse two generic CSV files into (db_full, db_n1_line, db_n1_trafo).

    core CSV columns:
      outage_scope, outage_index, section, from_bus, to_bus, tap, value
      where outage_scope in {full,line,trafo} and section in {Yff_r,Yff_i,Yft_r,Yft_i}

    meta CSV columns:
      outage_scope, outage_index, meta_type, from_bus, to_bus, trafo_index, tap, value
      where meta_type in {TAPS,trafo_defaults,trafo_ranges,branch_to_trafo}
    """
    def _as_int(v, allow_empty: bool = False):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return None if allow_empty else (_ for _ in ()).throw(ValueError("missing integer value"))
        s = str(v).strip()
        if not s:
            return None if allow_empty else (_ for _ in ()).throw(ValueError("empty integer value"))
        return int(float(s))

    def _scope_and_idx(raw_scope, raw_idx):
        scope = str(raw_scope or "").strip().lower()
        if scope not in {"full", "line", "trafo"}:
            raise ValueError(f"Unsupported outage_scope {raw_scope!r}. Use full|line|trafo.")
        idx = _as_int(raw_idx, allow_empty=True)
        if scope == "full":
            idx = None
        elif idx is None:
            raise ValueError(f"outage_index is required for outage_scope={scope!r}")
        return scope, idx

    def _entry_key(scope, idx):
        return (scope, idx)

    text_core = core_content.decode("utf-8-sig")
    text_meta = meta_content.decode("utf-8-sig")
    df_core = pd.read_csv(io.StringIO(text_core))
    df_meta = pd.read_csv(io.StringIO(text_meta))

    core_required = {"outage_scope", "outage_index", "section", "from_bus", "to_bus", "tap", "value"}
    meta_required = {"outage_scope", "outage_index", "meta_type", "from_bus", "to_bus", "trafo_index", "tap", "value"}
    miss_core = core_required - set(df_core.columns)
    miss_meta = meta_required - set(df_meta.columns)
    if miss_core:
        raise ValueError(f"Core CSV missing columns: {sorted(miss_core)}")
    if miss_meta:
        raise ValueError(f"Meta CSV missing columns: {sorted(miss_meta)}")

    bus_set = set(int(i) for i in net.bus.index)
    line_set = set(int(i) for i in net.line.index)
    trafo_set = set(int(i) for i in net.trafo.index)

    entries: dict[tuple[str, int | None], dict] = {}

    def _get_entry(scope, idx):
        k = _entry_key(scope, idx)
        if k not in entries:
            entries[k] = _empty_admittance_entry()
        return entries[k]

    allowed_sections = {"Yff_r", "Yff_i", "Yft_r", "Yft_i"}
    for _, row in df_core.iterrows():
        scope, idx = _scope_and_idx(row.get("outage_scope"), row.get("outage_index"))
        if scope == "line" and idx not in line_set:
            raise ValueError(f"Core CSV references unknown line outage_index={idx}")
        if scope == "trafo" and idx not in trafo_set:
            raise ValueError(f"Core CSV references unknown trafo outage_index={idx}")

        section = str(row.get("section") or "").strip()
        if section not in allowed_sections:
            raise ValueError(f"Unsupported section {section!r}. Use {sorted(allowed_sections)}")

        fb = _as_int(row.get("from_bus"))
        tb = _as_int(row.get("to_bus"))
        tap = _as_int(row.get("tap"))
        val = float(row.get("value"))
        if fb not in bus_set or tb not in bus_set:
            raise ValueError(f"Core CSV branch ({fb},{tb}) is not valid for current network buses.")

        e = _get_entry(scope, idx)
        e[section][((fb, tb), tap)] = val

    for _, row in df_meta.iterrows():
        scope, idx = _scope_and_idx(row.get("outage_scope"), row.get("outage_index"))
        if scope == "line" and idx not in line_set:
            raise ValueError(f"Meta CSV references unknown line outage_index={idx}")
        if scope == "trafo" and idx not in trafo_set:
            raise ValueError(f"Meta CSV references unknown trafo outage_index={idx}")

        mtype = str(row.get("meta_type") or "").strip()
        e = _get_entry(scope, idx)

        if mtype == "TAPS":
            t = _as_int(row.get("tap"), allow_empty=True)
            if t is None:
                t = _as_int(row.get("value"))
            e["TAPS"].append(int(t))
            continue

        if mtype == "trafo_defaults":
            tidx = _as_int(row.get("trafo_index"))
            if tidx not in trafo_set:
                raise ValueError(f"Meta CSV trafo_defaults references unknown trafo_index={tidx}")
            t = _as_int(row.get("tap"), allow_empty=True)
            if t is None:
                t = _as_int(row.get("value"))
            e["trafo_defaults"][tidx] = int(t)
            continue

        if mtype == "trafo_ranges":
            tidx = _as_int(row.get("trafo_index"))
            if tidx not in trafo_set:
                raise ValueError(f"Meta CSV trafo_ranges references unknown trafo_index={tidx}")
            t = _as_int(row.get("tap"), allow_empty=True)
            if t is None:
                t = _as_int(row.get("value"))
            e["trafo_ranges"].setdefault(tidx, []).append(int(t))
            continue

        if mtype == "branch_to_trafo":
            fb = _as_int(row.get("from_bus"))
            tb = _as_int(row.get("to_bus"))
            tidx = _as_int(row.get("trafo_index"), allow_empty=True)
            if tidx is None:
                tidx = _as_int(row.get("value"))
            if fb not in bus_set or tb not in bus_set:
                raise ValueError(f"Meta CSV branch_to_trafo references invalid branch ({fb},{tb})")
            if tidx not in trafo_set:
                raise ValueError(f"Meta CSV branch_to_trafo references unknown trafo_index={tidx}")
            e["branch_to_trafo"][(fb, tb)] = tidx
            continue

        raise ValueError(
            f"Unsupported meta_type {mtype!r}. Use TAPS|trafo_defaults|trafo_ranges|branch_to_trafo"
        )

    # Finalize dedupe/sort for list-like fields and provide defaults where absent.
    for e in entries.values():
        e["TAPS"] = sorted(set(int(t) for t in e.get("TAPS", []))) or [1]
        for tidx, taps in list(e.get("trafo_ranges", {}).items()):
            e["trafo_ranges"][tidx] = sorted(set(int(t) for t in taps))

    db_full = entries.get(("full", None))
    if not db_full:
        raise ValueError("Advanced admittance upload requires at least one full-scope entry (outage_scope=full).")

    db_n1_line = {idx: e for (scope, idx), e in entries.items() if scope == "line"}
    db_n1_trafo = {idx: e for (scope, idx), e in entries.items() if scope == "trafo"}

    summary = {
        "n_full_scalars": sum(len(db_full[k]) for k in ("Yff_r", "Yff_i", "Yft_r", "Yft_i")),
        "n_line_outages": len(db_n1_line),
        "n_trafo_outages": len(db_n1_trafo),
    }
    return db_full, db_n1_line, db_n1_trafo, summary


def _validate_uploaded_admittance(db_full: dict, net) -> None:
    """Reject admittance data whose topology does not match the active network.

    Two independent checks, both fatal (HTTP 400):
    - the CSV must not reference bus indices absent from ``net.bus`` (data was
      built for a different/larger network);
    - every in-service branch of the active network (lines + trafos) must have
      an admittance entry, otherwise the OPF crashes later with an opaque
      ``KeyError`` on the first request that touches the uncovered branch —
      in both directions and in all four tables, at the tap the OPF reads.
    """
    yff_keys = db_full.get("Yff_r", {}).keys()
    covered_pairs = {pair for (pair, _tap) in yff_keys}

    net_bus_ids = {int(b) for b in net.bus.index}
    csv_bus_ids = {int(b) for pair in covered_pairs for b in pair}
    unknown_buses = sorted(csv_bus_ids - net_bus_ids)

    required_pairs = set()
    for _, row in net.line[net.line["in_service"] == True].iterrows():  # noqa: E712
        required_pairs.add((int(row["from_bus"]), int(row["to_bus"])))
    for _, row in net.trafo[net.trafo["in_service"] == True].iterrows():  # noqa: E712
        required_pairs.add((int(row["hv_bus"]), int(row["lv_bus"])))
    missing_pairs = sorted(
        p for p in required_pairs
        if p not in covered_pairs and (p[1], p[0]) not in covered_pairs
    )

    # The entries the optimisation reads, exactly: both directions of every
    # in-service branch, at tap 1 for a line and the neutral tap for a
    # transformer, in each of the four tables. A file with one direction (or
    # one table short) passed the pair check and failed later with a KeyError.
    unread = []
    if not missing_pairs:
        try:
            to_trafo = db_full.get("branch_to_trafo") or {}
            for (i, j) in fe._branch_current_data(net):
                key = ((i, j), fe._neutral_tap(net, to_trafo[(i, j)]) if (i, j) in to_trafo else 1)
                if any(key not in db_full.get(table, {}) for table in ("Yff_r", "Yff_i", "Yft_r", "Yft_i")):
                    unread.append(key)
        except Exception:  # noqa: BLE001 — the pair check above still stands
            unread = []

    problems = []
    if unread:
        shown = ", ".join(f"{i}→{j} (tap {t})" for (i, j), t in unread[:10])
        problems.append(
            f"CSV lacks {len(unread)} admittance entr{'y' if len(unread) == 1 else 'ies'} the optimisation reads "
            f"(each branch in both directions, in all four tables Yff/Yft real/imaginary): {shown}"
            + (" …" if len(unread) > 10 else "")
        )
    if unknown_buses:
        shown = ", ".join(map(str, unknown_buses[:10]))
        problems.append(
            f"CSV references bus indices that do not exist in the active network: {shown}"
            + (" …" if len(unknown_buses) > 10 else "")
        )
    if missing_pairs:
        shown = ", ".join(f"{i}-{j}" for i, j in missing_pairs[:10])
        problems.append(
            f"CSV has no admittance entry for {len(missing_pairs)} in-service branch(es) "
            f"of the active network (from_bus-to_bus): {shown}"
            + (" …" if len(missing_pairs) > 10 else "")
        )
    if problems:
        raise HTTPException(
            status_code=400,
            detail=(
                "Advanced admittance data does not match the currently loaded network — "
                "it was likely generated from a different network version. "
                + " | ".join(problems)
                + " Re-export the CSVs from the active network, or re-upload the network first."
            ),
        )


def _measurements_to_csv_bytes(measurements: dict, timestamps: list) -> bytes:
    """Serialize a {timestamp: DataFrame[substation_name, production, consumption]}
    series to the canonical long-format CSV (the same shape uploads use), so a
    generated series can be persisted and later re-parsed by _parse_timeseries_csv.
    """
    frames = []
    for ts in timestamps:
        df = measurements[ts].copy()
        df.insert(0, "timestamp", ts)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["timestamp", "substation_name", "production", "consumption"]
    )
    out = out.rename(columns={"production": "production_mw", "consumption": "consumption_mw"})
    out = out[["timestamp", "substation_name", "production_mw", "consumption_mw"]]
    return out.to_csv(index=False).encode("utf-8")


def _persist_generated_series(measurements: dict, timestamps: list, kind: str) -> str:
    """Write a generated (synthetic) series to data_files as a CSV and return its
    path. ``kind`` is 'measurements' or 'forecast'. Uses a fixed filename per kind
    so each network upload overwrites the previous synthetic series rather than
    accumulating files.
    """
    content = _measurements_to_csv_bytes(measurements, timestamps)
    return _persist_uploaded_bytes(
        DATA_FILES_DIR, None, content, f"{kind}_synthetic", ".csv"
    )


def _write_timeseries_sentinel(csv_path: str, source: str = "uploaded") -> None:
    """Write a JSON sentinel so the backend can restore the measurement CSV on
    restart. ``source`` records whether the CSV is user-'uploaded' or 'synthetic'."""
    record = {"csv_path": csv_path, "source": source, "uploaded_at": time.time()}
    try:
        with open(_LAST_TIMESERIES_SENTINEL, "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2)
        print(f"[upload] Timeseries sentinel written ({source}) → {_LAST_TIMESERIES_SENTINEL}")
    except Exception as exc:
        print(f"[upload] WARNING: Could not write timeseries sentinel: {exc}")


def _restore_timeseries_from_sentinel() -> bool:
    """After network startup, check for a saved CSV and overlay it on top of
    the synthetic timeseries that was just generated.

    Returns True if the CSV was successfully restored (app_data measurements
    are replaced), False if anything goes wrong (synthetic data stays active).
    """
    if not os.path.isfile(_LAST_TIMESERIES_SENTINEL):
        return False
    try:
        with open(_LAST_TIMESERIES_SENTINEL, encoding="utf-8") as fh:
            sentinel = json.load(fh)
    except Exception as exc:
        print(f"[lifespan] Could not read timeseries sentinel: {exc}")
        return False

    csv_path = sentinel.get("csv_path", "")
    source = sentinel.get("source", "uploaded")
    if not os.path.isfile(csv_path):
        print(f"[lifespan] Timeseries sentinel points to missing file {csv_path!r} — using synthetic.")
        return False

    print(f"[lifespan] Restoring {source} timeseries: {csv_path!r}")
    try:
        with open(csv_path, "rb") as fh:
            content = fh.read()
        new_measurements, new_timestamps = _parse_timeseries_csv(content, "measurements")
    except Exception as exc:
        print(f"[lifespan] Could not parse timeseries CSV: {exc} — using synthetic.")
        return False

    app_data["measurements"]  = new_measurements
    app_data["timestamps"]    = new_timestamps
    app_data["current_index"] = 0
    app_data["measurements_source"] = source

    try:
        net = app_data["net"]
        subs = substations
        initial_meas = prepare_measurement_df(new_measurements[new_timestamps[0]])
        net, _ = lg.assign_load_values_from_measurements(net, initial_meas, subs)
        net, _ = lg.assign_generators_values_from_measurements(net, initial_meas, subs)
        app_data["net"] = net
    except Exception as exc:
        print(f"[lifespan] Timeseries restore: network assignment failed (non-fatal): {exc}")

    print(f"[lifespan] Timeseries restored: {len(new_timestamps)} timestamps "
          f"({new_timestamps[0]} → {new_timestamps[-1]}).")
    return True


def _write_forecast_sentinel(csv_path: str, source: str = "uploaded") -> None:
    """Write a JSON sentinel so the backend can restore the forecast CSV on restart.
    ``source`` records whether the CSV is user-'uploaded' or 'synthetic'."""
    record = {"csv_path": csv_path, "source": source, "uploaded_at": time.time()}
    try:
        with open(_LAST_FORECAST_SENTINEL, "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2)
        print(f"[upload] Forecast sentinel written ({source}) → {_LAST_FORECAST_SENTINEL}")
    except Exception as exc:
        print(f"[upload] WARNING: Could not write forecast sentinel: {exc}")


def _restore_forecast_from_sentinel() -> bool:
    """After startup, restore a previously uploaded forecast CSV (if any).

    Forecasts are read-only look-ahead data: this never touches the live network
    or the simulation clock — it only replaces ``app_data["forecasts"]`` and
    ``app_data["forecast_timestamps"]``. Returns True on success.
    """
    if not os.path.isfile(_LAST_FORECAST_SENTINEL):
        return False
    try:
        with open(_LAST_FORECAST_SENTINEL, encoding="utf-8") as fh:
            sentinel = json.load(fh)
    except Exception as exc:
        print(f"[lifespan] Could not read forecast sentinel: {exc}")
        return False

    csv_path = sentinel.get("csv_path", "")
    source = sentinel.get("source", "uploaded")

    # If measurements come from a user upload, do not auto-attach a synthetic
    # forecast from an older network upload. This keeps the timeline truthful:
    # forecast appears only when explicitly uploaded by the user.
    if source == "synthetic" and app_data.get("measurements_source") == "uploaded":
        app_data["forecasts"] = {}
        app_data["forecast_timestamps"] = []
        app_data["forecasts_source"] = "none"
        print("[lifespan] Skipping synthetic forecast restore because uploaded measurements are active.")
        return False

    if not os.path.isfile(csv_path):
        print(f"[lifespan] Forecast sentinel points to missing file {csv_path!r} — using synthetic forecast.")
        return False

    print(f"[lifespan] Restoring {source} forecast: {csv_path!r}")
    try:
        with open(csv_path, "rb") as fh:
            content = fh.read()
        measurements, timestamps = _parse_timeseries_csv(content, "forecasts")
    except Exception as exc:
        print(f"[lifespan] Could not parse forecast CSV: {exc} — using synthetic forecast.")
        return False

    app_data["forecasts"] = measurements
    app_data["forecast_timestamps"] = timestamps
    app_data["forecasts_source"] = source
    print(f"[lifespan] Forecast restored: {len(timestamps)} timestamps "
          f"({timestamps[0]} → {timestamps[-1]}).")
    return True


def _prepare_runtime_reload() -> None:
    """Reset mutable runtime containers before loading a profile/network again."""
    substations.clear()
    PG_MAX_DATA.clear()
    app_data["forecasts"] = {}
    app_data["forecast_timestamps"] = []
    app_data["forecasts_source"] = "none"
    app_data["measurements_source"] = "synthetic"
    app_data["last_dispatch_result"] = []
    app_data["last_dispatch_timestamp"] = None
    app_data["last_dispatch_context"] = None
    app_data["nominal"] = None
    app_data["load_power_factor"] = None
    app_data["generator_model"] = {}
    app_data["unit_costs"] = {}
    app_data["element_names"] = {}
    app_data["unit_sources"] = {}
    app_data["load_categories"] = {}
    app_data["option_sets"] = {}
    app_data["_parse_notes"] = {}
    app_data["_quality_cache"] = {}
    _discard_proposals()


def _lifespan_from_uploaded(sentinel: dict) -> bool:
    """Startup path that restores a previously uploaded network.

    Supports .m (MATPOWER), .json (pandapower JSON), .xlsx (pandapower Excel),
    and .uct (UCTE) formats, detected from the stored file extension.

    Returns True when the network is loaded and global state is fully
    populated, False on any error so the caller can fall back to the
    default YAML profile.
    """

    _prepare_runtime_reload()

    network_path = sentinel.get("network_path", "")
    if not os.path.isfile(network_path):
        print(f"[lifespan] Sentinel points to missing file {network_path!r} — falling back.")
        return False

    ext = os.path.splitext(network_path)[1].lower()
    print(f"[lifespan] Restoring previously uploaded network: {network_path!r} (format: {ext})")
    try:
        if ext == ".m":
            net = nl.read_matpower(network_path)
        elif ext == ".json":
            net = pp.from_json(network_path)
        elif ext == ".xlsx":
            net = pp.from_excel(network_path)
        elif ext == ".uct":
            from pandapower.converter.ucte.from_ucte import from_ucte
            net = from_ucte(network_path)
        elif ext == ".zip":
            net = nl.read_cgmes(network_path)
        else:
            print(f"[lifespan] Unknown extension {ext!r} in sentinel — falling back.")
            return False
    except Exception as exc:
        print(f"[lifespan] Could not parse uploaded network: {exc} — falling back.")
        return False

    # Restore the same tap policy selected at upload time.
    tap_policy = sentinel.get("tap_policy", "current")
    try:
        tap_policy = _normalize_tap_policy(tap_policy)
    except ValueError:
        print(f"[lifespan] Invalid tap_policy in sentinel ({tap_policy!r}) — using 'current'.")
        tap_policy = "current"
    _apply_tap_policy(net, tap_policy, context="lifespan")

    # gen→sgen conversion.
    if sentinel.get("convert_gen_to_sgen", True) and len(net.gen) > 0:
        net, created_names, kept_condensers = nl.gen_to_sgen(net)
        if created_names or kept_condensers:
            print(f"[lifespan] gen→sgen: created={created_names}, kept={kept_condensers}")
    nl.keep_own_units(net)

    try:
        pp.runpp(net, algorithm="nr", calculate_voltage_angles=True)
        print("[lifespan] Uploaded network power flow converged.")
    except Exception as exc:
        print(f"[lifespan] Power flow failed (non-fatal): {exc}")

    print("[lifespan] Generating synthetic timeseries for uploaded network...")
    # The measurements only: the forecast comes from its saved file (`_restore_forecast_from_sentinel`).
    timestamps, measurements, _, _ = _start_synthetic(net, _synthetic_defaults(), _unit_shapes(net, {}),
                                                      forecast=False, load_shapes=_load_shapes(net, {}))
    print(f"[lifespan] Timeseries ready: {len(timestamps)} timestamps.")

    # The case's own operating point, before the first tick is written over it.
    app_data["nominal"] = nom.snapshot(net)
    # The network as loaded is recorded now, before the tick: as an upload records it (it is what every generator
    # model is applied to, and what the model's own solution is checked against).
    _remember_loaded(net, network_path if ext == ".zip" else None)
    initial_meas = measurements[timestamps[0]]
    subs = get_substation_names(net)
    substations.extend(subs)
    net, _ = lg.assign_load_values_from_measurements(net, initial_meas, subs)
    net, _ = lg.assign_generators_values_from_measurements(net, initial_meas, subs)

    grid_profile = sentinel.get("grid_profile", {})
    grid_profile["tap_policy"] = tap_policy
    # Re-extract vm limits from the live net in case the sentinel was written
    # before the vm-limit extraction fix was in place.
    _vm_lower, _vm_upper = _extract_vm_limits(net)
    grid_profile["vm_lower"] = _vm_lower
    grid_profile["vm_upper"] = _vm_upper

    app_data["net"]            = net
    app_data["measurements"]   = measurements
    app_data["timestamps"]     = timestamps
    app_data["current_index"]  = 0
    app_data["slack_max_mw"]   = float(grid_profile.get("slack_max_mw", 999.0))
    app_data["grid_profile"]   = grid_profile
    app_data["default_vm_lower"] = _vm_lower
    app_data["default_vm_upper"] = _vm_upper
    app_data["db_full"]        = None

    PG_MAX_DATA.update(get_pg_max_data(net))
    print(f"[lifespan] PG_MAX_DATA: {len(PG_MAX_DATA)} generators.")

    _build_and_store_ybus(net)
    _restore_timeseries_from_sentinel()
    _restore_forecast_from_sentinel()
    print("\n !API IS READY TO RECEIVE REQUESTS! \n")
    return True


def _lifespan_generic(profile_name: str, backend_dir: str, restore_uploads: bool = True) -> None:
    """Startup path for any YAML profile.

    Loads the network via network_loader, generates a synthetic timeseries,
    builds Ybus databases on-the-fly, and populates all global app_data fields.
    """

    _prepare_runtime_reload()
    print(f"[lifespan] Loading profile '{profile_name}'...")
    try:
        profile = nl.load_profile(profile_name, backend_dir=backend_dir)
    except FileNotFoundError as exc:
        print(f"[lifespan] Profile not found: {exc}")
        return

    print(f"[lifespan] Loading network (source='{profile.get('source')}')...")
    try:
        net = nl.load_network(profile, backend_dir=backend_dir)
    except Exception as exc:
        print(f"[lifespan] Failed to load network: {exc}")
        return

    if len(net.gen) > 0:
        net, created_names, kept_condensers = nl.gen_to_sgen(net)
        if created_names or kept_condensers:
            print(
                "[lifespan] gen->sgen conversion: "
                f"created={created_names}, kept_condensers={kept_condensers}"
            )
    # A profile whose network brings static generators only (a distribution
    # benchmark) keeps them at every tick, as an upload does — otherwise each
    # tick rebuilt its units from the loads, injecting minus the bus's production.
    nl.keep_own_units(net)

    # A profile can load its units under another control than power factor
    # 1.0 — synchronous machines holding a voltage, as the case describes
    # them. Applied by the generator model itself, before the network is
    # recorded as loaded, so it is how these units were loaded: "reset to as
    # loaded" comes back to it.
    if profile.get("unit_model"):
        changes = [{"unit": unit, **settings} for unit, settings in profile["unit_model"].items()]
        net = gm.apply(net, gm.normalise(net, changes))
        print(f"[lifespan] Unit model from the profile: {sorted(profile['unit_model'])}")

    applied = nl.apply_voltage_setpoints(net, profile)
    if applied:
        print(f"[lifespan] Voltage setpoints from the profile: {applied}")

    # Initial power flow to establish an operating point.
    try:
        pp.runpp(net, algorithm="nr", calculate_voltage_angles=True)
        print("[lifespan] Initial power flow converged.")
    except Exception as exc:
        print(f"[lifespan] Initial power flow failed (non-fatal): {exc}")

    # Synthetic timeseries, with a synthetic forecast, as a network upload gets — so the default
    # network shows the forecast path too. The forecast covers the last days of the measurements
    # (measured values with a day-ahead-sized error, so forecast and measured can be compared) and
    # the days after (an independent realisation). The settings are the profile's.
    settings = _synthetic_defaults(profile)
    print(f"[lifespan] Generating synthetic timeseries ({synth.describe(settings)})...")
    shapes = _unit_shapes(net, profile)
    timestamps, measurements, forecast_timestamps, forecasts = _start_synthetic(
        net, settings, shapes, load_shapes=_load_shapes(net, profile))
    print(f"[lifespan] Timeseries ready: {len(timestamps)} timestamps.")

    # The case's own operating point, before the first tick is written over it.
    app_data["nominal"] = nom.snapshot(net)
    # The network as loaded, recorded before the tick (as an upload and a restart record it).
    # A profile that loads a CIM model keeps it whole, as an upload does.
    _remember_loaded(net, os.path.join(os.path.dirname(os.path.abspath(backend_dir)), profile["cgmes_path"])
                     if str(profile.get("source", "")).lower() == "cgmes" else None)
    # Assign first-tick measurements to initialise operating point.
    initial_meas = measurements[timestamps[0]]
    subs = get_substation_names(net)
    substations.extend(subs)
    net, _ = lg.assign_load_values_from_measurements(
        net, initial_meas, subs, power_factor=float(profile.get("load_power_factor") or lg.DEFAULT_LOAD_POWER_FACTOR))
    net, _ = lg.assign_generators_values_from_measurements(net, initial_meas, subs)

    # Populate global state.
    app_data["net"] = net
    app_data["measurements"] = measurements
    app_data["timestamps"] = timestamps
    app_data["current_index"] = 0
    app_data["slack_max_mw"] = float(profile.get("slack_max_mw", 999.0))
    app_data["grid_profile"] = {
        "name": profile.get("name", profile_name),
        "profile_name": profile_name,
        "source": profile.get("source", ""),
        "measurement_source": profile.get("measurement_source", "synthetic"),
        "vm_lower": float(profile.get("vm_lower", 0.9)),
        "vm_upper": float(profile.get("vm_upper", 1.1)),
        "max_loading_pct": float(profile.get("max_loading_pct", 100.0)),
        "slack_max_mw": float(profile.get("slack_max_mw", 999.0)),
        "slack_name": profile.get("slack_name", "External Grid"),
        "grid_type": profile.get("grid_type", "unknown"),
        "description": profile.get("description", ""),
        "voltage_level_kv": float(profile.get("voltage_level_kv", 0.0)),
        "load_scaling_max": 4.0,
        # What the profile states about the network (semantics.py) and its
        # loads' own power factor (`_default_load_pf`).
        "unit_sources": dict(profile.get("unit_sources") or {}),
        "load_categories": dict(profile.get("load_categories") or {}),
        **({"load_power_factor": float(profile["load_power_factor"])} if profile.get("load_power_factor") else {}),
    }
    app_data["default_vm_lower"] = float(profile.get("vm_lower", 0.95))
    app_data["default_vm_upper"] = float(profile.get("vm_upper", 1.05))
    app_data["forecasts"] = forecasts
    app_data["forecast_timestamps"] = forecast_timestamps
    app_data["forecasts_source"] = "synthetic"

    PG_MAX_DATA.update(get_pg_max_data(net))
    print(f"[lifespan] PG_MAX_DATA: {len(PG_MAX_DATA)} generators.")

    # Build Ybus on-the-fly (generic profiles never use pre-computed pickles).
    _build_and_store_ybus(net)
    if restore_uploads:
        # Not for a demo: it must load the same data every time, and leave the
        # operator's uploaded data for Resume.
        _restore_timeseries_from_sentinel()
        _restore_forecast_from_sentinel()
    # Uploaded measurements never come with an invented forecast (the same rule
    # as uploading them at runtime): a forecast appears only when uploaded.
    if app_data.get("measurements_source") == "uploaded" and app_data.get("forecasts_source") == "synthetic":
        app_data["forecasts"] = {}
        app_data["forecast_timestamps"] = []
        app_data["forecasts_source"] = "none"

    print("\n !API IS READY TO RECEIVE REQUESTS! \n")


def _restore_proposals_after_upload() -> list[str]:
    _restore_assumptions()
    return _restore_proposals()


def _read_json(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _saved_scenario() -> str | None:
    name = (_read_json(_SCENARIO_FILE) or {}).get("scenario")
    return name if name in scn.SCENARIOS else None


def _save_scenario(name: str, record: dict | None = None) -> None:
    """The scenario chosen, and (`record`) where each scenario's network keeps
    its saved changes — kept from earlier writes."""
    data = _read_json(_SCENARIO_FILE) if os.path.isfile(_SCENARIO_FILE) else None
    data = data if isinstance(data, dict) else {}
    networks = dict(data.get("networks") or {})
    networks.update(record or {})
    try:
        os.makedirs(os.path.dirname(_SCENARIO_FILE), exist_ok=True)
        with open(_SCENARIO_FILE, "w", encoding="utf-8") as fh:
            json.dump({"scenario": name, "networks": networks}, fh)
    except OSError as exc:
        print(f"[scenario] Could not save the choice: {exc}")


def _note_where_changes_are_kept() -> None:
    """Remember, for the scenario loaded now, the keys its saved assumptions
    and proposals are filed under — so the launcher can say what is kept for a
    scenario that is not loaded, and Start fresh can clear it."""
    name, base = app_data.get("scenario"), app_data.get("net")
    if not name or base is None or not app_data.get("loaded_fingerprint"):
        return
    keys = {"fingerprint": app_data["loaded_fingerprint"], "proposals_fingerprint": sb.network_fingerprint(base)}
    # Demos on one network share what is kept: say so for each of them.
    profile = scn.SCENARIOS.get(name, {}).get("profile")
    same = [k for k, spec in scn.SCENARIOS.items() if profile and spec.get("profile") == profile] or [name]
    _save_scenario(_saved_scenario() or name, {k: keys for k in same})


def _kept_changes(keys: dict | None) -> dict:
    """What is saved for a network: renames, cost changes, units modelled
    differently, a load power factor, what units and loads were declared to be,
    proposals (only the non-zero ones)."""
    if not keys:
        return {}
    saved = _read_store(_ASSUMPTIONS_FILE).get(keys.get("fingerprint")) or {}
    proposals = (_read_store(_PROPOSALS_FILE).get(keys.get("proposals_fingerprint")) or {}).get("proposals") or {}
    counts = {
        "renames": sum(len(v or {}) for v in (saved.get("element_names") or {}).values()),
        "costs": len(saved.get("unit_costs") or {}),
        "generators": len(saved.get("generator_model") or {}),
        "load_power_factor": int(saved.get("load_power_factor") is not None),
        "declarations": len(saved.get("unit_sources") or {}) + len(saved.get("load_categories") or {}),
        "synthetic_data": int(bool(saved.get("synthetic_data"))),
        "proposals": len(proposals),
    }
    return {k: v for k, v in counts.items() if v}


def _has_uploads() -> bool:
    return os.path.isfile(_LAST_UPLOAD_SENTINEL) or os.path.isfile(_LAST_TIMESERIES_SENTINEL)


def _load_demo(name: str) -> None:
    """A demo scenario: the bundled network and its synthetic week (with
    measured reactive power for the reactive demo). The "last uploaded" records
    are not read or touched, so Resume stays as it was."""
    spec = scn.SCENARIOS[name]
    _lifespan_generic(spec["profile"], BACKEND_DIR, restore_uploads=False)
    if spec.get("reactive"):
        content = scn.demo_reactive_csv(app_data["measurements"])
        measurements, timestamps = _parse_timeseries_csv(content, "measurements")
        app_data["measurements"], app_data["timestamps"] = measurements, timestamps
        app_data["current_index"] = 0
        app_data["measurements_source"] = "demo"
        _assign_tick(_net_for(None), prepare_measurement_df(measurements[timestamps[0]]), timestamps[0],
                     resource_caps=False)
    app_data["scenario"] = name


def _load_resume() -> bool:
    """The operator's last uploaded network and data. False when the uploaded
    network cannot be restored (the default profile with any uploaded data is
    loaded instead)."""
    sentinel = _read_json(_LAST_UPLOAD_SENTINEL) if os.path.isfile(_LAST_UPLOAD_SENTINEL) else None
    ok = bool(sentinel) and _lifespan_from_uploaded(sentinel)
    profile_name = os.environ.get("GRID_PROFILE", DEFAULT_GRID_PROFILE).lower().strip()
    if not ok:
        _lifespan_generic(profile_name, BACKEND_DIR)
    app_data["scenario"] = "resume" if _has_uploads() else scn.demo_for_profile(profile_name)
    return ok


def _scenario_payload() -> dict:
    resume = scn.resume_detail(_read_json(_LAST_UPLOAD_SENTINEL), _read_json(_LAST_TIMESERIES_SENTINEL))
    current = app_data.get("scenario") or ("resume" if _has_uploads() else scn.DEFAULT_DEMO)
    options = []
    networks = ((_read_json(_SCENARIO_FILE) if os.path.isfile(_SCENARIO_FILE) else None) or {}).get("networks") or {}
    for key, spec in scn.SCENARIOS.items():
        option = {"name": key, "label": spec["label"], "description": spec["description"], "available": True}
        kept = _kept_changes(networks.get(key))
        if kept:
            option["kept"] = kept
        if key == "resume":
            option["available"] = resume["available"]
            parts = [p for p in (resume["network"] and f"network {resume['network']}",
                                 resume["data"] and f"data {resume['data']}") if p]
            option["description"] = ("Your last upload: " + ", ".join(parts) + "." if parts else
                                     "Nothing uploaded yet — upload a network or data to have something to resume.")
        options.append(option)
    return {"current": current, "label": scn.SCENARIOS[current]["label"], "options": options}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown function for FastAPI.

    Runs once when uvicorn boots. The active network is selected by
    ``GRID_PROFILE`` and initialized through the generic profile loader.
    """
    print("0) Starting Backend initialization...")

    _ensure_storage_dirs()
    print(f"1) Upload storage ready: data_files={DATA_FILES_DIR}, systems={SYSTEMS_DIR}")

    # Probe the IPOPT solver once so a missing/broken binary is an obvious
    # startup message instead of a mysterious 500 on the first OPF request.
    try:
        from pyomo.environ import SolverFactory
        app_data["ipopt_available"] = bool(SolverFactory("ipopt").available(exception_flag=False))
    except Exception:
        app_data["ipopt_available"] = False
    if app_data["ipopt_available"]:
        print("[lifespan] IPOPT solver available ✓")
    else:
        print(
            "[lifespan] WARNING: IPOPT solver NOT available — optimization endpoints "
            "(flexibility, contingency optimize, KPIs) will fail. "
            "Install it with: conda install -c conda-forge ipopt"
        )

    # The scenario chosen last time: a demo loads as itself; otherwise the
    # operator's uploads (Resume), as before.
    _chosen = _saved_scenario()
    if _chosen in scn.DEMOS:
        print(f"[lifespan] Scenario: {_chosen}")
        _load_demo(_chosen)
        _restore_assumptions()
        _restore_proposals()
        yield
        print("Shutting down backend")
        return

    # Prefer a previously uploaded network over the default YAML profile.
    if os.path.isfile(_LAST_UPLOAD_SENTINEL):
        print(f"[lifespan] Found upload sentinel: {_LAST_UPLOAD_SENTINEL}")
        try:
            with open(_LAST_UPLOAD_SENTINEL, encoding="utf-8") as fh:
                sentinel = json.load(fh)
            if _lifespan_from_uploaded(sentinel):
                app_data["scenario"] = "resume"
                _restore_assumptions()
                _restore_proposals()
                yield
                print("Shutting down backend")
                return
            print("[lifespan] Sentinel restore failed — falling back to YAML profile.")
        except Exception as exc:
            print(f"[lifespan] Could not read sentinel: {exc} — falling back to YAML profile.")

    profile_name = os.environ.get("GRID_PROFILE", DEFAULT_GRID_PROFILE).lower().strip()
    print(f"[lifespan] GRID_PROFILE={profile_name!r}")

    _lifespan_generic(profile_name, BACKEND_DIR)
    app_data["scenario"] = "resume" if _has_uploads() else scn.demo_for_profile(profile_name)
    _restore_assumptions()
    _restore_proposals()

    yield
    print("Shutting down backend")


app = FastAPI(lifespan=lifespan)


# Endpoints are `async def` but do blocking pandapower / IPOPT work, so on the
# event loop one long scan stalled every request, `/health` and the clock
# included. Each endpoint that reads or changes `app_data` now runs in a worker
# thread instead. They share the network, the clock and the admittance
# database, so one lock still runs them one at a time — as before — while the
# cheap reads below stay answerable.
_STATE_LOCK = threading.Lock()
_holds_state = threading.local()
# What the elements a proposal added inject at the first tick a request
# studied (set by `_assign_tick`, read by `_echo_network`).
_tick_report = threading.local()
# The load power factor of the study running in this thread, and whether a
# tick used it (studies run one at a time, under _STATE_LOCK).
_study = threading.local()
_STUDY_MERGE = threading.Lock()


def _in_this_study(fn):
    """`fn` for a worker thread of the study running in this thread.

    `_study` and `_tick_report` are per thread: a worker of a thread pool
    started without them, so its ticks took the session's load power factor
    instead of the study's own, and the result said neither which one nor what
    a proposal's elements injected. The worker now starts with the study's
    setting and hands back what its ticks used.
    """
    study, report = _study.__dict__, _tick_report.__dict__    # this thread's own

    def run(*args, **kwargs):
        _study.load_pf, _study.pf_used, _study.q_share = study.get("load_pf"), False, None
        # The facts this study assumes (`assume_unit_sources`) hold in its workers too.
        _study.assumed_sources = study.get("assumed_sources")
        _tick_report.first = None
        try:
            return fn(*args, **kwargs)
        finally:
            with _STUDY_MERGE:
                if getattr(_study, "pf_used", False):
                    study["pf_used"] = True
                    share = getattr(_study, "q_share", None)
                    if share:
                        seen = study.get("q_share") or share
                        study["q_share"] = (min(seen[0], share[0]), max(seen[1], share[1]))
                first = getattr(_tick_report, "first", None)
                if first and report.get("first", "unset") is None:
                    report["first"] = first
            _study.load_pf = None

    return run


def _echo_power_factor(result):
    """A result that assigned a tick says which load power factor gave the
    loads their reactive power — and whether it was the default, the
    session's setting or this study's own."""
    if not isinstance(result, dict) or not getattr(_study, "pf_used", False) or "load_power_factor" in result:
        return result
    own = getattr(_study, "load_pf", None)
    value, source = (own, "this study") if own is not None else _load_pf_setting()
    result["load_power_factor"] = {"value": value, "source": source, "lagging": True,
                                   "applies_to": "measured loads (Q = P·tan(acos pf)); the nominal "
                                                 "point keeps the case's own Q"}
    q_share = getattr(_study, "q_share", None)
    if q_share:
        lo, hi = q_share
        result["load_power_factor"]["measured_reactive_power"] = {
            "share_of_load": round(hi, 4) if abs(hi - lo) < 1e-4 else [round(lo, 4), round(hi, 4)],
            # Judged on the least-covered tick: a window where any tick had a
            # gap used the power factor there.
            "note": ("The data carry measured reactive demand: loads with a measurement use it; the power "
                     "factor applies only to the rest." if lo < 0.9999 else
                     "The data carry measured reactive demand for every load: the power factor is not used."),
        }
    model = app_data.get("generator_model") or {}
    if model and "generator_model" not in result:
        # Units modelled differently from the network as loaded: said in every
        # result, so a figure under a changed model is never read as the default.
        result["generator_model"] = {"changed_units": _by_name_now(model),
                                     # Keyed as the settings are (names as loaded): a later
                                     # rename must not read as a change of model.
                                     "changed_units_as_loaded": model,
                                     "note": "These units are modelled differently from the network "
                                             "as loaded (System tab / set_generator_model)."}
    return result


def _echo_network(result, args, kwargs):
    """A result computed on a proposal says so, with the proposal's edits and
    what its added elements inject at the tick — so no figure from a proposal
    can be read as the base's. Results on the base are returned unchanged."""
    request = next((a for a in (*args, *kwargs.values()) if hasattr(a, "network")), None)
    if request is None or not isinstance(result, dict):
        return result
    name = _network_name(request)
    if name == BASE_NETWORK or "network" in result:
        return result
    result["network"] = _proposal_card(name)
    first = getattr(_tick_report, "first", None)
    if first:
        result["network"]["added_elements_at_tick"] = first
    return result


def _off_event_loop(endpoint):
    @functools.wraps(endpoint)
    async def run_in_worker(*args, **kwargs):
        if getattr(_holds_state, "active", False):
            # One locked endpoint calling another (robust → optimise): this
            # thread already holds the lock.
            return await endpoint(*args, **kwargs)

        def locked():
            with _STATE_LOCK:
                _holds_state.active = True
                _tick_report.first = None
                request = next((a for a in (*args, *kwargs.values()) if hasattr(a, "load_power_factor")), None)
                _study.load_pf = getattr(request, "load_power_factor", None)
                _study.pf_used = False
                _study.q_share = None
                _study.tick_resolved = []
                _study.renewables = None
                assuming = next((a for a in (*args, *kwargs.values()) if hasattr(a, "assume_unit_sources")), None)
                _study.assumed_sources = getattr(assuming, "assume_unit_sources", None) or None
                try:
                    result = asyncio.run(endpoint(*args, **kwargs))
                    if _study.assumed_sources and isinstance(result, dict):
                        # Said in the result: this study ran on facts assumed, not on the layer as it stands.
                        result.setdefault("assumed_unit_sources", _assumed_sources())
                    if _study.tick_resolved and isinstance(result, dict):
                        # A day or an hour asked for as one moment: which moment was used.
                        result.setdefault("timestamp_resolved", _study.tick_resolved)
                    if _study.renewables and isinstance(result, dict):
                        # Which units a renewable scaling applied to — or that none is known.
                        result.setdefault("renewables_scaled", _study.renewables)
                    return _echo_power_factor(_echo_network(result, args, kwargs))
                finally:
                    _holds_state.active = False
                    _study.load_pf = None
                    _study.tick_resolved = None
                    _study.renewables = "off"
                    _study.assumed_sources = None

        return await anyio.to_thread.run_sync(locked)

    return run_in_worker

app.add_middleware(
    CORSMiddleware,
    # Only pages served from this machine (the Streamlit app, on whatever port)
    # may call the backend from a browser. `*` let any website the operator
    # happened to open post uploads or resets to the local backend. A LAN
    # deployment adds its origins in CONDUCTOR_CORS_ORIGINS (comma-separated).
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$",
    allow_origins=[o.strip() for o in os.environ.get("CONDUCTOR_CORS_ORIGINS", "").split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Tests if API is running. Returns a static hello so the frontend can confirm the backend is up."""
    return {"message": "Power-system digital twin backend is online"}


@app.get("/health")
async def health():
    """Lightweight liveness/readiness probe for launchers and Docker healthchecks."""
    return {
        "status": "ok",
        "network_loaded": app_data.get("net") is not None,
        "ipopt_available": app_data.get("ipopt_available"),
    }


def _semantics(network: str | None = None) -> dict:
    """What every element of the network studied is (`semantics.build`), with
    the operator's declarations and the profile's, the switches' state as
    loaded (their normal state), and where each value of the operating point
    at the clock's moment comes from."""
    import types
    net = _net_for(types.SimpleNamespace(network=network))
    profile = app_data.get("grid_profile") or {}
    loaded = app_data.get("net_loaded")
    normal_open = ({int(i): not bool(c) for i, c in loaded.switch["closed"].items()}
                   if loaded is not None and len(getattr(loaded, "switch", [])) else None)
    return sem.build(net, app_data.get("unit_sources") or {}, profile.get("unit_sources") or {},
                     app_data.get("load_categories") or {}, profile.get("load_categories") or {},
                     normal_open=normal_open, provenance=_value_provenance(net),
                     network_id=str(app_data.get("loaded_fingerprint") or "local"), cim=_cim_model())


def _solved_state_check(net, model) -> dict | None:
    """CONDUCTOR's power flow on the network as loaded against the model's own solution (its SV profile):
    `semantics.solved_state_check`, once per load."""
    try:
        solved = copy.deepcopy(net)
        # The model's own operating point (its SSH profile), as snapshotted before the first tick: on a restart
        # the network is recorded after the first synthetic tick was written over it.
        snap = app_data.get("nominal")
        if snap:
            try:
                solved = nom.apply(solved, snap)
            except nom.NominalError:
                pass
        pp.runpp(solved)
        result = sem.solved_state_check(solved, model)
    except Exception as exc:  # noqa: BLE001 — a model that does not solve says so, the load goes on
        return {"matches": None, "note": f"The network as loaded did not solve, so it was not compared with the "
                                         f"model's own solution ({exc})."}
    if result:
        print(f"[cim] Solved state: {'matches' if result['matches'] else 'differs'} "
              f"(max {result['max_vm_diff_pu']} pu, {result['max_injection_diff_mw_mvar']} MW/Mvar)")
    return result


def _cim_kept() -> dict | None:
    """The loaded network's CIM model entry — the model it came from, or one written from its data (`derived`) —
    while that network is the one loaded (its fingerprint as loaded)."""
    kept = app_data.get("cim_model")
    if kept and kept.get("fingerprint") == app_data.get("loaded_fingerprint"):
        return kept
    return None


def _cim_solved() -> dict | None:
    kept = _cim_kept()
    return kept.get("solved") if kept and not kept.get("derived") else None


def _cim_round_trip() -> dict | None:
    """For a network written as CGMES from its data: pandapower → CGMES → pandapower, the same power flow? Run once
    per network, on demand (it solves the network twice), and kept."""
    kept = _cim_kept()
    if not kept or not kept.get("derived"):
        return None
    if kept.get("round_trip") is None:
        import cim_adapter
        loaded = app_data.get("net_loaded")
        try:
            kept["round_trip"] = cim_adapter.round_trip(copy.deepcopy(loaded), str(app_data["loaded_fingerprint"]))
        except Exception as exc:  # noqa: BLE001 — said, not raised
            kept["round_trip"] = {"matches": None, "note": f"The round trip could not be run ({exc})."}
    return kept["round_trip"]


def _node_breaker_drawing(net) -> dict:
    """What the map needs to draw a node-breaker CIM model: its bus–bus switches (`couplers`, so the nodes they
    join can be drawn as one electrical node), each node's name in the model (`labels`: its busbar or bus name),
    and each bus's position in the model's own diagram (`positions`, from its DL profile, when the model is kept).
    Empty for any other network, whose map is unchanged."""
    if "origin_class" not in net.bus.columns or not (net.bus["origin_class"] == "ConnectivityNode").any():
        out = {}
    else:
        couplers = []
        if len(getattr(net, "switch", [])):
            bb = net.switch[net.switch.et == "b"]
            couplers = [{"from_bus": int(r.bus), "to_bus": int(r.element), "closed": bool(r.closed)}
                        for r in bb.itertuples() if pd.notna(r.bus) and pd.notna(r.element)]
        cim = _cim_model()
        labels = {}
        for source in (sem._busbars(net, cim), sem._bus_name_markers(net, cim)):
            labels.update({str(b): v["name"] for b, v in source.items()})
        out = {"node_breaker": True, "couplers": couplers, **({"labels": labels} if labels else {})}
    cim = _cim_model()
    if cim is not None and "origin_id" in net.bus.columns:
        node_of = {int(i): sem.cm_norm(v) for i, v in net.bus["origin_id"].items() if isinstance(v, str)}
        placed = cim.diagram_positions(node_of.values())
        positions = {str(b): [round(placed[n][0], 3), round(placed[n][1], 3)] for b, n in node_of.items()
                     if n in placed}
        if positions:
            out["positions"] = positions
    return out


def _cim_model():
    """The CIM model the loaded network came from (cim_model.CimModel), or None: only while that network is the
    one loaded, and never one CONDUCTOR wrote from the network's data (that states nothing a model said)."""
    kept = _cim_kept()
    return kept["model"] if kept and not kept.get("derived") else None


_MRID_RE = re.compile(r"_?[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


def _by_mrid(layer: dict, text) -> tuple[str, object] | None:
    """(element type, index — or the name, for a substation or feeder) of the
    element whose mRID is `text`; None when `text` is not an mRID or matches none."""
    t = str(text or "").strip()
    if not _MRID_RE.fullmatch(t):
        return None
    t = t.lstrip("_").lower()
    for b in layer["buses"]:
        if b.get("mrid", "").lower() == t:
            return "bus", b["index"]
    for key in ("branches", "units"):
        for e in layer[key]:
            if e.get("mrid", "").lower() == t:
                return e["element_type"], e["index"]
    for d in layer.get("loads") or []:
        if d.get("mrid", "").lower() == t:
            return "load", d["index"]
    for x in (layer.get("containers") or {}).get("substations") or []:
        if x.get("mrid", "").lower() == t:
            return "substation", x["name"]
    # Elements that are not looked around on their own: a switch, a shunt, the external grid.
    for kind, key in (("switch", "switches"), ("shunt", "shunts")):
        for x in layer.get(key) or []:
            if x.get("mrid", "").lower() == t:
                return kind, x["index"]
    for k, x in enumerate(layer.get("external_grids") or []):
        if x.get("mrid", "").lower() == t:
            return "ext_grid", k
    return None


def _tie_checker(base, at_tick: bool = False, limits: dict | None = None):
    """What closing a restoring tie does, by a power flow: the element out, the
    tie closed. For `semantics.around` (at the clock's operating point, the
    network prepared once, on the first tie) and the outage studies (`at_tick`:
    `base` is already the study's network at its moment). `limits`: the
    study's (vm_lower_pu, vm_upper_pu, max_line_loading_pct,
    max_trafo_loading_pct); the network's own by default."""
    prepared: dict = {"net": base} if at_tick else {}

    def network():
        if "net" not in prepared:
            net = copy.deepcopy(base)
            moment = _clock_moment()
            data = app_data.get("measurements") or {}
            if moment in data:
                net, _ = _assign_tick(net, prepare_measurement_df(data[moment]), moment, data)
            prepared["net"] = net
        return prepared["net"]

    def check(outage: dict, switch: int, label: str, lost: set) -> dict:
        nonlocal limits
        limits = limits or _network_limits()
        net = copy.deepcopy(network())
        if outage["etype"] in ("line", "trafo"):
            net[outage["etype"]].at[outage["index"], "in_service"] = False
            out_buses: set = set()
        else:
            out_buses = set(outage["buses"])
            net.bus.loc[sorted(out_buses), "in_service"] = False
        net.switch.at[switch, "closed"] = True
        tie = label.split(" | ")[0] + (" (" + label.split("(")[-1] if "(" in label else "")
        try:
            pp.runpp(net, algorithm="nr", calculate_voltage_angles=True)
        except Exception:  # noqa: BLE001 — a power flow that fails is the answer
            return {"tie": tie, "converged": False,
                    "note": "The power flow does not converge with this tie closed: it may not restore supply."}
        vm = net.res_bus.vm_pu[net.bus.in_service.astype(bool)].dropna()
        back = [b for b in lost - out_buses if b in vm.index]
        result = {"tie": tie, "converged": True, "buses_restored": len(back),
                  "buses_cut_off": len(lost - out_buses), "violations": []}
        if len(vm):
            low, high = vm.idxmin(), vm.idxmax()
            result["lowest_voltage"] = {"pu": round(float(vm[low]), 4), "at": sem.bus_display_name(net, int(low))}
            for b, v in vm.items():
                if v < limits["vm_lower_pu"] - 1e-9 or v > limits["vm_upper_pu"] + 1e-9:
                    result["violations"].append(f"{sem.bus_display_name(net, int(b))} at {float(v):.3f} p.u.")
            result["highest_voltage_pu"] = round(float(vm[high]), 4)
        worst = None
        for table, limit in (("line", limits["max_line_loading_pct"]), ("trafo", limits["max_trafo_loading_pct"])):
            res = getattr(net, f"res_{table}", None)
            if res is None or not len(res):
                continue
            loading = res.loading_percent[net[table].in_service.astype(bool)].dropna()
            for i, v in loading.items():
                name = sem.clean_label(net[table].at[i, "name"]) if "name" in net[table].columns else ""
                name = name or f"{table} {i}"
                if worst is None or v > worst[0]:
                    worst = (float(v), name)
                if v > limit + 1e-9:
                    result["violations"].append(f"{name} at {float(v):.1f} %")
        if worst:
            result["highest_loading"] = {"pct": round(worst[0], 1), "on": worst[1]}
        result["within_limits"] = not result["violations"]
        result["violations"] = result["violations"][:5]
        result["limits"] = {"vm_pu": [limits["vm_lower_pu"], limits["vm_upper_pu"]],
                            "loading_pct": limits["max_line_loading_pct"]}
        return result

    return check


def _names_as_loaded() -> list[str]:
    """The elements' names as the network was loaded, when the operator has renamed any: the data stay
    filed under them ("North (data: Bus 3)"), so an answer quoting them names a real element."""
    loaded = app_data.get("net_loaded")
    if loaded is None or not app_data.get("element_names"):
        return []
    out = set()
    for table in ("bus", "line", "trafo", "load", "gen", "sgen", "storage"):
        if table in loaded and len(loaded[table]) and "name" in loaded[table].columns:
            out |= {str(v).strip() for v in loaded[table]["name"] if isinstance(v, str) and v.strip()}
    return sorted(out)


def _around_target(layer: dict, hit: tuple[str, object]) -> tuple[str, object]:
    """What to look around for an element found by its mRID: a switch's line (or its bus, for a bus
    coupler), a shunt's or the external grid's bus; anything else is itself."""
    kind, idx = hit
    buses = {b["name"]: b["index"] for b in layer["buses"]}
    if kind == "switch":
        sw = next(x for x in layer.get("switches") or [] if x["index"] == idx)
        where = sw.get("where") or {}
        branch = next((b for b in layer["branches"] if b["name"] == where.get("element")), None)
        if branch is not None:
            return branch["element_type"], branch["index"]
        return "bus", buses.get(where.get("at"), idx)
    if kind == "shunt":
        return "bus", next(x for x in layer.get("shunts") or [] if x["index"] == idx)["bus_index"]
    if kind == "ext_grid":
        return "bus", (layer.get("external_grids") or [])[idx]["bus_index"]
    return hit


def _value_provenance(net) -> dict | None:
    """Where each value of the operating point at the clock's moment comes
    from (`semantics.value_provenance`); None when it cannot be said."""
    moment = _clock_moment()
    rows = (app_data.get("measurements") or {}).get(moment) if moment else None
    try:
        pf, pf_source = _load_pf_setting()
        return sem.value_provenance(
            net, prepare_measurement_df(rows) if rows is not None else None, dataset="measurements",
            moment=moment, synthetic=app_data.get("measurements_source", "synthetic") != "uploaded",
            load_pf=pf, load_pf_source=pf_source,
            generated=(synth.describe(app_data["synthetic"]["settings"])
                       if app_data.get("synthetic") and app_data.get("measurements_source") == "synthetic"
                       else None))
    except Exception as exc:  # noqa: BLE001 — a description must not fail for want of provenance
        print(f"[semantics] Value provenance unavailable: {exc}")
        return None


def _unit_shapes(net, profile: dict, declared: dict | None = None) -> dict:
    """{(table, index): shape} for the synthetic week: a unit the network (or
    its profile, or the operator: `declared`) states or names as solar follows
    the sun, wind the wind, a fuel-burning or other dispatchable unit a flat
    output. A unit it says nothing about follows the profile's shape, as every
    unit did before."""
    shapes = {}
    for table in ("gen", "sgen"):
        for i in net[table].index:
            f = sem.unit_source(net, table, i, declared, profile.get("unit_sources") or {}, cim=_cim_model())
            if f["basis"] not in (sem.STATED, sem.NAMED):
                continue
            shape = {"solar": "solar", "wind": "wind"}.get(f["value"], "flat")
            shapes[(table, int(i))] = shape
    return shapes


# ---------------------------------------------------------------------------
# Synthetic data: generated when a network loads; the operator can change how
# (the Data tab's panel, /api/data/synthetic). What the generator reads from
# the network (`synth.Basis`) is kept from load time, before a tick overwrites
# the loads, so the data can be generated again from the network's own values.
# app_data["synthetic"] = {"basis", "base": the settings it loaded with,
#   "settings": the ones in use, "shapes": each unit's shape in use,
#   "load_shapes": the shapes it loaded with}.
# ---------------------------------------------------------------------------

_SYNTHETIC_PROFILE_KEYS = {"n_days": "synthetic_n_days", "resolution_min": "synthetic_resolution_min",
                           "load_profile": "synthetic_load_profile",
                           "generation_profile": "synthetic_generation_profile",
                           "peak_load_factor": "synthetic_peak_load_factor",
                           "forecast_overlap_days": "synthetic_forecast_overlap_days"}


def _synthetic_defaults(profile: dict | None = None) -> dict:
    """The generator settings a network loads with: its profile's, else the defaults."""
    profile = profile or {}
    return synth.normalise_settings({key: profile[name] for key, name in _SYNTHETIC_PROFILE_KEYS.items()
                                     if profile.get(name) is not None})


def _generate_synthetic(basis, s: dict, shapes: dict, forecast: bool = True, load_shapes: dict | None = None) -> tuple:
    """(timestamps, measurements, forecast timestamps, forecasts) for settings `s`."""
    ts, meas = synth.generate(basis, n_days=s["n_days"], resolution_min=s["resolution_min"],
                              load_profile=s["load_profile"], generation_profile=s["generation_profile"],
                              seed=s["seed"], stress_events=s["stress_events"],
                              peak_load_factor=s["peak_load_factor"], unit_shapes=shapes, load_shapes=load_shapes)
    if not forecast:
        return ts, meas, [], {}
    fts, fc = synth.forecast(basis, ts, meas, overlap_days=s["forecast_overlap_days"], n_days=s["n_days"],
                             resolution_min=s["resolution_min"], load_profile=s["load_profile"],
                             generation_profile=s["generation_profile"],
                             seed=s["seed"] + synth.FORECAST_SEED_OFFSET, peak_load_factor=s["peak_load_factor"],
                             load_error=s["load_error"], generation_error=s["generation_error"],
                             unit_shapes=shapes, stress_events=s["stress_events"], load_shapes=load_shapes)
    return ts, meas, fts, fc


def _start_synthetic(net, settings: dict, shapes: dict, forecast: bool = True,
                     load_shapes: dict | None = None) -> tuple:
    """A network's data as it loads (`_generate_synthetic`), keeping what is
    needed to generate them again."""
    basis = synth.basis(net)
    load_shapes = load_shapes or {}
    app_data["synthetic"] = {"basis": basis, "base": settings, "settings": settings, "shapes": shapes,
                             "loaded_shapes": shapes, "load_shapes": load_shapes, "loaded_load_shapes": load_shapes}
    return _generate_synthetic(basis, settings, shapes, forecast, load_shapes)


def _current_load_shapes() -> dict:
    """Each load's shape as the network, its profile and the operator's declarations say now."""
    loaded = app_data.get("net_loaded")
    if loaded is None:
        return dict((app_data.get("synthetic") or {}).get("load_shapes") or {})
    return _load_shapes(loaded, app_data.get("grid_profile") or {}, app_data.get("load_categories") or {})


def _current_unit_shapes() -> dict:
    """Each unit's shape as the network, its profile and the operator's declarations say now."""
    loaded = app_data.get("net_loaded")
    if loaded is None:
        return dict((app_data.get("synthetic") or {}).get("shapes") or {})
    return _unit_shapes(loaded, app_data.get("grid_profile") or {}, app_data.get("unit_sources") or {})


def _synthetic_chosen() -> dict | None:
    """The settings to keep for this network: None when the data are as it loads with."""
    syn = app_data.get("synthetic")
    if not syn or (syn["settings"] == syn["base"] and syn["shapes"] == syn["loaded_shapes"]
                   and syn["load_shapes"] == syn["loaded_load_shapes"]):
        return None
    return dict(syn["settings"])


def _apply_synthetic(settings: dict, *, persist: bool) -> None:
    """Generate the measurements and the forecast again with `settings` and the
    units' shapes as they are now, and make them the session's data. The clock
    keeps its moment when the new data have it. `persist`: on the operator's
    own network (Resume), the files the next restart loads are rewritten too;
    a demo's are never touched."""
    syn = app_data["synthetic"]
    shapes, load_shapes = _current_unit_shapes(), _current_load_shapes()
    ts, meas, fts, fc = _generate_synthetic(syn["basis"], settings, shapes, load_shapes=load_shapes)
    moment = _clock_moment()
    app_data["measurements"], app_data["timestamps"] = meas, ts
    app_data["current_index"] = ts.index(moment) if moment in meas else 0
    app_data["forecasts"], app_data["forecast_timestamps"] = fc, fts
    app_data["measurements_source"] = "synthetic"
    app_data["forecasts_source"] = "synthetic"
    app_data["_peaks_cache"] = {}
    syn.update(settings=settings, shapes=shapes, load_shapes=load_shapes)
    now = ts[app_data["current_index"]]
    _assign_tick(_net_for(None), prepare_measurement_df(meas[now]), now, resource_caps=False)
    if persist and app_data.get("scenario") == "resume":
        try:
            _write_timeseries_sentinel(_persist_generated_series(meas, ts, "measurements"), source="synthetic")
            _write_forecast_sentinel(_persist_generated_series(fc, fts, "forecast"), source="synthetic")
        except Exception as exc:  # noqa: BLE001 — the data are in use; only the restart copy failed
            print(f"[synthetic] WARNING: Could not save the generated series: {exc}")


def _synthetic_stale() -> list[dict]:
    """Units whose shape in the data is not the one the network and the
    operator's declarations give them now (declared after the data were made)."""
    syn = app_data.get("synthetic")
    if not syn or app_data.get("measurements_source") != "synthetic" or app_data.get("net") is None:
        return []
    default = syn["settings"]["generation_profile"]
    used, now = syn["shapes"], _current_unit_shapes()
    base = _net_for(None)
    out = []
    for table, idx, _bus, _cap in syn["basis"].units:
        drawn, wanted = used.get((table, idx), default), now.get((table, idx), default)
        if drawn != wanted and idx in base[table].index:
            out.append({"unit": gm.unit_name(base, table, idx), "drawn_as": drawn, "now": wanted})
    load_default = syn["settings"]["load_profile"]
    used_loads, now_loads = syn.get("load_shapes") or {}, _current_load_shapes()
    for _bus, _p, idx in syn["basis"].loads:
        drawn, wanted = used_loads.get(idx, load_default), now_loads.get(idx, load_default)
        if drawn != wanted and idx in base.load.index:
            out.append({"unit": sem.load_key(base, idx), "drawn_as": drawn, "now": wanted, "kind": "load"})
    return out


def _synthetic_payload() -> dict:
    """What the Data tab's panel shows: the settings in use and those the
    network loads with, the choices, how each unit is drawn, what is stale."""
    syn = app_data.get("synthetic")
    source = app_data.get("measurements_source", "synthetic")
    options = {"load_profile": synth.LOAD_PROFILES, "generation_profile": synth.GENERATION_PROFILES,
               "resolution_min": list(synth.RESOLUTIONS),
               "limits": {"n_days": [1, synth.MAX_DAYS], "max_ticks": synth.MAX_TICKS,
                          "peak_load_factor": list(synth.PEAK_RANGE), "load_error": [0.0, synth.LOAD_ERROR_MAX],
                          "generation_error": [0.0, synth.GENERATION_ERROR_MAX]}}
    if not syn or app_data.get("net") is None:
        return {"available": False, "options": options, "measurements_source": source}
    settings = syn["settings"]
    # The shapes the next generation would use: the operator's declarations count.
    shapes = _current_unit_shapes()
    units = {"stated": {}, "default": 0}
    for table, idx, _bus, _cap in syn["basis"].units:
        if (table, idx) in shapes:
            units["stated"][shapes[(table, idx)]] = units["stated"].get(shapes[(table, idx)], 0) + 1
        else:
            units["default"] += 1
    load_shapes = _current_load_shapes()
    loads = {"stated": {}, "default": 0}
    for _bus, _p, idx in syn["basis"].loads:
        if idx in load_shapes:
            loads["stated"][load_shapes[idx]] = loads["stated"].get(load_shapes[idx], 0) + 1
        else:
            loads["default"] += 1
    saved = _read_store(_ASSUMPTIONS_FILE).get(app_data.get("loaded_fingerprint")) or {}
    return {"available": True, "options": options, "loads": loads,
            "measurements_source": source, "forecasts_source": app_data.get("forecasts_source", "none"),
            "in_use": source == "synthetic",
            "settings": settings, "base": syn["base"], "custom": settings != syn["base"],
            "summary": synth.describe(settings), "base_summary": synth.describe(syn["base"]),
            "units": units, "n_loads": len(syn["basis"].loads), "stale": _synthetic_stale(),
            "kept": bool(saved.get("synthetic_data")), "scenario": app_data.get("scenario"),
            "demo": app_data.get("scenario") in scn.DEMOS}


def _load_shapes(net, profile: dict, declared: dict | None = None) -> dict:
    """{load index: shape} for the synthetic week: a load the network (or its
    profile, or the operator) says is residential, commercial, industrial, a
    data centre… follows that kind of demand (`synth.CATEGORY_SHAPES`). A load
    it says nothing about follows the shape chosen for the rest."""
    shapes = {}
    for i in net.load.index:
        f = sem.load_category(net, i, declared, profile.get("load_categories") or {})
        shape = synth.CATEGORY_SHAPES.get(f["value"]) if f["basis"] in (sem.STATED, sem.NAMED) else None
        if shape:
            shapes[int(i)] = shape
    return shapes


def _clock_moment() -> str | None:
    """The simulation clock's moment: what a load's demand in the semantic layer is the value at."""
    ts = app_data.get("timestamps") or []
    i = app_data.get("current_index", 0)
    return ts[i] if ts and 0 <= i < len(ts) else None


def studies_use_semantic_layer() -> bool:
    """Whether the studies rest on what the network says its units are. Off
    only for the ablation's third arm (`CONDUCTOR_ONTOLOGY=none`, read at each
    study): the studies then behave as before the layer — every static
    generator is a renewable unit, declarations change nothing."""
    return os.environ.get("CONDUCTOR_ONTOLOGY", "on").strip().lower() != "none"


def _renewable_rows(net) -> tuple[list[tuple[str, int]], dict]:
    """The units a renewable scaling applies to — (table, index) of those stated
    (or named) to be wind or solar, static or on voltage control — and a note
    for the result. Every static generator was scaled before: in a converted
    MATPOWER case the conventional units are static generators too, and
    "renewables 30 % lower" lowered them."""
    if not studies_use_semantic_layer():
        # The behaviour before the layer (ablation only): every static generator.
        rows = [("sgen", int(i)) for i in net.sgen.index]
        return rows, {"units": [gm.unit_name(net, "sgen", i) for i in net.sgen.index],
                      "basis": "every static generator (the semantic layer is switched off in the studies)"}
    declared = _declared_sources()
    profile = (app_data.get("grid_profile") or {}).get("unit_sources") or {}
    rows, names = [], []
    for table in ("gen", "sgen"):
        for i in net[table].index:
            f = sem.unit_source(net, table, i, declared, profile, cim=_cim_model())
            if f["value"] in sem.VARIABLE and f["basis"] in (sem.STATED, sem.NAMED):
                rows.append((table, int(i)))
                names.append(gm.unit_name(net, table, i))
    note = ({"units": names, "basis": "the units stated or named to be wind or solar"} if rows else
            {"units": [], "note": "No unit of this network is stated to be wind or solar, so a renewable scaling "
                                  "changes nothing. Declare which units are (declare_network_facts) to scale them."})
    return rows, note


def _renewable_mask(net) -> tuple[np.ndarray, dict]:
    """Per static generator (in `net.sgen` order): whether a renewable
    uncertainty applies to it — stated, named or declared wind or solar — and
    the note for the result. The probabilistic and robust studies drew every
    static generator's output as renewable: a conventional unit converted to a
    static generator was curtailed "as renewable output"."""
    rows, note = _renewable_rows(net)
    wanted = {i for table, i in rows if table == "sgen"}
    return np.array([int(i) in wanted for i in net.sgen.index], dtype=bool), note


def _scale_renewables(net, factor: float, rows: list[tuple[str, int]] | None = None) -> None:
    """Scale the wind and solar units' output by `factor` (`_renewable_rows`),
    and say in the result which units that was — also when there are none."""
    if factor == 1.0:
        return
    if rows is None:
        rows, note = _renewable_rows(net)
        if getattr(_study, "renewables", "off") is None:
            _study.renewables = {"factor": factor, **note}
    for table, i in rows:
        net[table].at[i, "p_mw"] *= factor
        if table == "sgen":                 # a voltage-controlled unit's Q follows its set-point
            net.sgen.at[i, "q_mvar"] *= factor
        # A unit capped at its resource (`_cap_to_resource`): the resource is what was scaled, down or up.
        if CAPACITY_COLUMN in net[table].columns and pd.notna(net[table].at[i, CAPACITY_COLUMN]):
            net[table].at[i, "max_p_mw"] = max(float(net[table].at[i, "p_mw"]), 0.0)


@app.get("/api/network/semantics")
@_off_event_loop
async def network_semantics(network: str | None = None, about: str | None = None, element: str | None = None):
    """What every element of the network is — buses (nominal voltage,
    substation), branches (ends, voltage, rating), units (energy source,
    control), the external grid and what carries its power — each fact with
    its basis: stated, named, inferred or unknown (`backend/semantics.py`).

    `about`: one compact view for the agent (summary, units, loads,
    voltage_levels, substations, external_grid), "around" with `element` (a
    bus, line, transformer, unit, load or substation and everything it is
    connected to: `semantics.around`), or "facts" (what an answer is checked
    against); omitted, everything."""
    facts = _semantics(network)
    if about is None:
        return facts
    if about == "facts":
        out = sem.compact(facts)
        renamed = _names_as_loaded()
        if renamed:
            out["names_as_loaded"] = renamed
        return out
    if about == "changes":
        import cim_changes as cc
        import cim_export as ce
        base, proposal, network_id, name = _proposal_difference(network)
        prop = _proposals().get(name) or {}
        model = None
        if prop.get("cim_difference"):
            # The model's own account first: what the proposal's CIM difference adds, removes and changes.
            names = {}
            for layer in (base, proposal):
                for key in ("buses", "branches", "units", "loads"):
                    for e in layer.get(key) or []:
                        if e.get("mrid"):
                            names[e["mrid"]] = e.get("name")
            model = cc.by_element(_cim_base_statements(_net_for(None)), prop["cim_difference"])
            for e in model:
                e.setdefault("name", names.get(e["mrid"]))
        return {"about": "changes", "proposal": name,
                **({"model": model, "model_summary": prop.get("cim_summary")} if model is not None else {}),
                **ce.difference_summary(ce.difference(base, proposal, network_id)),
                "note": "What the proposal changes: in the CIM model (`model`: each element its difference touches, "
                        "with the statements that change — exported as an IEC 61970-552 difference by GET "
                        "/api/network/cim/proposal), and in the CIM layer's facts (a feeder's members, a unit's "
                        "source, a bus's level — GET /api/network/cim/difference)."}
    if about == "issues":
        import types
        issues = sem.data_issues(_net_for(types.SimpleNamespace(network=network)), facts)
        solved = _cim_solved()
        if solved and solved.get("matches") is False:
            worst = (solved.get("largest_injection_differences") or [{}])[0]
            issues.append({"kind": "solved_state_differs", "level": "check",
                           "element": worst.get("element") or "the network",
                           "note": f"CONDUCTOR's power flow on the network as loaded differs from the model's own "
                                   f"solution: up to {solved['max_vm_diff_pu']} pu in voltage and "
                                   f"{solved['max_injection_diff_mw_mvar']} MW/Mvar at an injection (largest at "
                                   f"{', '.join(d['element'] for d in solved.get('largest_injection_differences') or [])})"
                                   ": something the studies use differs from the model"})
        return {"about": "issues", "issues": issues,
                "note": ("What in the network's own data looks inconsistent, found from the facts (no study run). "
                         "'check': likely an error in the data — say so before relying on it; 'note': worth "
                         "knowing.") if issues else "Nothing in the network's data looks inconsistent."}
    if about == "select":
        if not element or not str(element).strip():
            raise HTTPException(status_code=400, detail="about=select needs element: what to select, e.g. 'solar "
                                                        "units on feeder Line 1-2' or 'industrial loads at 20 kV'.")
        try:
            return {"about": "select", **sem.select(facts, element),
                    "note": "Chosen by what the CIM layer says each element is (its basis beside it), not by "
                            "names. Pass these names to the study, or the phrase itself where a study takes "
                            "units (disabled_generators, costs, generator models, declarations)."}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    if about == "around":
        if not element or not str(element).strip():
            raise HTTPException(status_code=400, detail="about=around needs an element: a bus, line, transformer, "
                                                        "unit, load or substation, by name.")
        import types
        net = _net_for(types.SimpleNamespace(network=network))
        hit = _by_mrid(facts, element)
        if hit:
            kind, idx = _around_target(facts, hit)
            return {**sem.around(net, facts, kind, idx, check_tie=_tie_checker(net)),
                    "operating_point": _clock_moment()}
        said = str(element).strip().casefold()
        stations = {b["substation"]["value"] for b in facts["buses"] if b["substation"]["value"]}
        station = next((n for n in stations if n.casefold() in (said, f"substation {said}")), None)
        # A bus is named before its own one-bus substation (they share the name).
        if station and not any(b["name"].casefold() == said for b in facts["buses"]):
            return {**sem.around(net, facts, "substation", station, check_tie=_tie_checker(net)),
                    "operating_point": _clock_moment()}
        # A name the CIM model gives: a busbar section or a bus name marker (its node), a voltage level (its
        # substation).
        if not any(b["name"].casefold() == said for b in facts["buses"]):
            node = next((b["index"] for b in facts["buses"] for key in ("busbar", "name_in_model")
                         if ((b.get(key) or {}).get("value") or {}).get("name", "").casefold() == said), None)
            if node is not None:
                return {**sem.around(net, facts, "bus", node, check_tie=_tie_checker(net)),
                        "operating_point": _clock_moment()}
            level_of = next((s["name"] for s in (facts.get("containers") or {}).get("substations") or []
                             for vl in s["voltage_levels"] if str(vl.get("name") or "").casefold() == said), None)
            if level_of:
                return {**sem.around(net, facts, "substation", level_of, check_tie=_tie_checker(net)),
                        "operating_point": _clock_moment()}
        # Any object of the CIM model by its mRID, even one the layer does not describe (a limit set, a fuse
        # pandapower did not keep, a diagram object): as the model states it.
        cim = _cim_model()
        described = cim.describe(str(element).strip()) if cim is not None else None
        if described:
            listed = next((o for o in facts.get("other_equipment") or []
                           if o["mrid"] == described["mrid"]), None)
            return {"about": "around", "in_model": described,
                    **({"in_layer": listed} if listed else {}),
                    "note": "An object of the CIM model the network came from, as the model states it. "
                            + ("It is not in the computation: the studies do not see it." if listed
                               and not listed["in_computation"] else
                               "Not an element the layer looks around (no bus, branch, unit, load or substation).")}
        found = _find_element(net, element, ("bus", "line", "trafo", "gen", "sgen", "storage", "load"))
        return {**sem.around(net, facts, found.etype, found.idx, check_tie=_tie_checker(net)),
                "operating_point": _clock_moment()}
    if about not in sem.ABOUT:
        raise HTTPException(status_code=400, detail=f"about must be one of {list(sem.ABOUT) + ['facts']}.")
    out = sem.view(facts, about)
    if about == "model" and facts.get("cim_model"):
        out["solved_state"] = _cim_solved() or {"note": "The model has no solved state (SV profile) to compare."}
    elif about == "model" and (_cim_kept() or {}).get("derived"):
        kept = _cim_kept()
        if kept and kept.get("model") is not None:
            trip = _cim_round_trip() or {}
            out = {"about": "model", "derived": True, "version": kept["model"].version,
                   "objects": kept["model"].summary()["objects"],
                   "round_trip": {k: trip.get(k) for k in ("matches", "compared", "max_diff", "worst", "n_missing",
                                                           "tolerance", "note") if k in trip},
                   "losses": trip.get("losses") or [],
                   "note": "The network did not come as CIM: CONDUCTOR wrote it as CGMES (EQ, SSH, TP) from its data, "
                           "each element by the CIM layer's mRID. round_trip: read back by pandapower's CIM converter "
                           "(with what CGMES has no place for put back by mRID), the same power flow element by element? "
                           "losses: what the CGMES cannot carry. The layer's facts stay the network's own (stated, named, "
                           "inferred), not the written model's. Export: GET /api/network/cim/package."}
    if about == "summary":
        out["studies_use_semantic_layer"] = studies_use_semantic_layer()
    # Demands are the current moment's: say which moment.
    return {**out, "operating_point": _clock_moment()} if about == "loads" else out


@app.get("/api/network/cim")
@_off_event_loop
async def network_cim(format: str = "xml", network: str | None = None):
    """The semantic layer as CIM (CIM100 namespace): RDF/XML (`xml`) or JSON-LD
    (`jsonld`), with the basis of each fact and where each value comes from
    in a namespace of CONDUCTOR's own (`cim_export.py`)."""
    import cim_export as ce
    from fastapi.responses import Response
    facts = _semantics(network)
    network_id = str(app_data.get("loaded_fingerprint") or "local")
    stem = f"conductor-{(app_data.get('grid_profile') or {}).get('profile_name') or 'network'}"
    if format == "xml":
        return Response(ce.to_rdf_xml(facts, network_id), media_type="application/rdf+xml",
                        headers={"Content-Disposition": f'attachment; filename="{stem}.xml"'})
    if format == "jsonld":
        return Response(ce.to_json_ld(facts, network_id), media_type="application/ld+json",
                        headers={"Content-Disposition": f'attachment; filename="{stem}.jsonld"'})
    raise HTTPException(status_code=400, detail="format must be 'xml' (RDF/XML) or 'jsonld'.")


def _proposal_difference(network: str | None):
    """(base layer, proposal layer, network id, proposal name); 400 for the base or an unknown proposal."""
    import types
    name = _network_name(types.SimpleNamespace(network=network))
    if name == BASE_NETWORK:
        raise HTTPException(status_code=400, detail="Name a proposal (network=<proposal id>): the difference is a "
                                                    "proposal's against the base.")
    return _semantics(None), _semantics(name), str(app_data.get("loaded_fingerprint") or "local"), name


@app.get("/api/network/cim/package")
@_off_event_loop
async def network_cim_package():
    """The CIM model the network came from, losslessly: its profiles exactly as uploaded (the zip, untouched),
    and CONDUCTOR's additions as one more profile (`cim_export.additions_rdf_xml`: the facts the layer adds about
    the model's objects, by their own identifiers, with how each is known, and the feeders it infers). 404 for a
    network not loaded as CIM."""
    import io
    import zipfile
    from datetime import datetime, timezone

    import cim_export as ce
    kept = _cim_kept() or {}
    cim = kept.get("model")
    source = kept.get("source")
    derived = bool(kept.get("derived"))
    if cim is None or (not derived and (not source or not os.path.isfile(source))):
        raise HTTPException(status_code=404, detail="No CIM model is kept for this network: export the layer as CIM "
                                                    "instead (/api/network/cim).")
    layer = _semantics(None)
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if derived:
        # Written from the network's data: the CGMES profiles, what the adapter puts back, and the additions.
        stem = "".join(ch if ch.isalnum() or ch in "-_" else "_"
                       for ch in str(getattr(app_data.get("net_loaded"), "name", "") or "network"))[:40] or "network"
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            with zipfile.ZipFile(io.BytesIO(kept["package"])) as written:
                for n in written.namelist():
                    z.writestr(f"model/{n}", written.read(n))
            z.writestr("conductor_additions.xml", ce.additions_rdf_xml(layer, cim, created=created))
            _write_operator_changes(z)
            _write_state_files(z)
            z.writestr("README.txt", (
                "This network did not come as CIM: CONDUCTOR wrote it as CGMES 2.4.15 from its data.\n"
                "model/ holds its EQ (equipment), SSH (operating point as loaded) and TP (topology) profiles, and "
                "conductor_extras.json: what CGMES has no place for but CONDUCTOR's computation needs (costs, OPF "
                "limits, voltage-dependent loads, scaling, storage, frequency), by mRID, with any losses listed.\n"
                "conductor_additions.xml: the facts CONDUCTOR's CIM layer adds about the model's objects, with how "
                "each is known. Namespace: urn:conductor:semantics#.\n"))
        return Response(content=buf.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{stem}-cgmes.zip"',
                                 "X-Conductor-Model": "written"})
    original = os.path.basename(source)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(source, f"model/{original}")
        z.writestr("conductor_additions.xml", ce.additions_rdf_xml(layer, cim, created=created))
        _write_operator_changes(z)
        _write_state_files(z)
        z.writestr("README.txt", (
            "model/ holds the CIM model exactly as it was uploaded to CONDUCTOR (untouched).\n"
            "conductor_additions.xml is one more profile beside it: the facts CONDUCTOR's CIM layer adds about the "
            "model's objects (a unit's energy source, a load's category, a node's feeder, a switch's role), each "
            "with how it is known (stated, named, inferred, declared by the operator), referring to the objects by "
            "the model's own identifiers, and the feeders the layer infers. Namespace: urn:conductor:semantics#.\n"))
    name = os.path.splitext(original)[0].removeprefix("uploaded_system__") or "model"
    return Response(content=buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{name}-with-conductor.zip"',
                             "X-Conductor-Model": "original"})


def _write_state_files(z) -> None:
    """Into a package: each proposal's difference (IEC 61970-552, `proposals/<id>.xml`) and a manifest of the state —
    the model, the operator's changes, the proposals — and what each was made against."""
    import json as _json

    import cgmes_writer as cw
    import cim_changes as cc
    written = []
    for pid, prop in _proposals().items():
        diff = prop.get("cim_difference")
        if diff:
            z.writestr(f"proposals/{pid}.xml", cc.to_xml(diff, description=f"Proposal {pid}",
                                                         created=prop.get("updated", "")))
            written.append({"id": pid, "file": f"proposals/{pid}.xml", "edits": len(prop.get("edits") or []),
                            "summary": prop.get("cim_summary")})
    op = _operator_difference()
    z.writestr("manifest.json", _json.dumps({
        "network": app_data.get("loaded_fingerprint"), "basis": _cim_basis(), "writer": cw.WRITER_VERSION,
        "cgmes": cw.DEFAULT_VERSION,
        "operator_changes": "operator_changes.xml" if op and (op["added"] or op["changed"] or op["removed"])
        else None,
        "proposals": written,
        "note": "The network's state: its model (model/), the operator's standing changes to it and each proposal, "
                "as IEC 61970-552 differences against it. CONDUCTOR studies the model with these applied."},
        indent=1, default=str))


def _write_operator_changes(z) -> None:
    """Into a package: the operator's standing changes (generator models, names) as a difference model, if any."""
    import cim_changes as cc
    diff = _operator_difference()
    if diff and (diff["added"] or diff["removed"] or diff["changed"]):
        z.writestr("operator_changes.xml", cc.to_xml(diff, description="The operator's changes to the model as "
                                                                       "loaded"))


@app.get("/api/network/cim/operator")
@_off_event_loop
async def network_cim_operator(format: str = "xml"):
    """The operator's standing changes to the model as loaded (generator models, names) as a CIM difference: an IEC
    61970-552 difference model (`xml`), or its summary (`json`). Empty when nothing has been changed."""
    import cim_changes as cc
    diff = _operator_difference()
    if diff is None:
        raise HTTPException(status_code=503, detail="No network loaded yet.")
    if format == "json":
        return {"summary": cc.summary(diff), "empty": not (diff["added"] or diff["removed"] or diff["changed"]),
                "note": "What the operator has changed in the model as loaded: each unit's control (its generator "
                        "model) and the names given. Declarations of what the data do not say are in the "
                        "additions profile (GET /api/network/cim/package)."}
    return Response(cc.to_xml(diff, description="The operator's changes to the model as loaded"),
                    media_type="application/rdf+xml",
                    headers={"Content-Disposition": 'attachment; filename="operator-changes.xml"'})


@app.get("/api/network/cim/moment")
@_off_event_loop
async def network_cim_moment(network: str | None = None, timestamp: str | None = None, source: str = "measurements",
                             format: str = "xml"):
    """A moment of the clock as the CIM model states it: the network's operating point at that tick (the
    measurements allocated as every study does) as a CGMES SSH profile against its model (`xml`, the same mRIDs as
    GET /api/network/cim/package), or each element's values by mRID (`json`). Default: the base, the clock's
    tick."""
    import operating_point as op
    req = type("R", (), {"network": network})()
    net = copy.deepcopy(_net_for(req))
    ts = _resolve_tick(source, timestamp)
    meas = prepare_measurement_df(_lookup_measurement_df(ts, source))
    net, _report = _assign_tick(net, meas, ts, _resolve_dataset(source)[1])
    nid = str(app_data.get("loaded_fingerprint") or "local")
    if format == "json":
        import semantics as sm
        out = {}
        for table, cols in (("load", ("p_mw", "q_mvar")), ("gen", ("p_mw", "vm_pu")), ("sgen", ("p_mw", "q_mvar")),
                            ("storage", ("p_mw", "q_mvar"))):
            if table in net and len(net[table]):
                ids = sm.row_mrids(net, table, nid)
                for i in net[table].index:
                    row = {c: float(net[table].at[i, c]) for c in cols if c in net[table].columns
                           and pd.notna(net[table].at[i, c])}
                    row["in_service"] = bool(net[table].at[i, "in_service"])
                    if table == "load" and "substation_name" in net.load.columns:
                        row["measurement"] = net.load.at[i, "substation_name"]
                    out[ids[int(i)]] = {"table": table, "name": net[table].at[i, "name"]
                                        if "name" in net[table].columns else None, **row}
        return {"network": network or BASE_NETWORK, "timestamp": ts, "elements": out}
    xml = op.ssh_profile(net, nid, description=f"{network or BASE_NETWORK} at {ts}", created=ts)
    return Response(xml, media_type="application/rdf+xml",
                    headers={"Content-Disposition": f'attachment; filename="moment-{ts.replace(":", "")}_SSH.xml"'})


@app.get("/api/network/cim/solved")
@_off_event_loop
async def network_cim_solved(network: str | None = None, timestamp: str | None = None, source: str = "measurements",
                             format: str = "xml"):
    """The network solved at a moment, as CGMES state variables (an SV profile against its model: each node's
    voltage and angle, the power at every terminal, the tap positions — the model's own identifiers for a network
    loaded as CIM), so another tool can read CONDUCTOR's solution or compare it with its own. `json`: what was
    solved. Default: the base, the clock's tick."""
    import operating_point as op
    req = type("R", (), {"network": network})()
    net = copy.deepcopy(_net_for(req))
    ts = _resolve_tick(source, timestamp)
    meas = prepare_measurement_df(_lookup_measurement_df(ts, source)) if ts != nom.NOMINAL else None
    net, _report = _assign_tick(net, meas, ts, _resolve_dataset(source)[1])
    try:
        pp.runpp(net)
    except Exception as exc:  # noqa: BLE001 — said
        raise HTTPException(status_code=422, detail=f"The power flow does not solve at {ts} ({exc}).")
    nid = str(app_data.get("loaded_fingerprint") or "local")
    if format == "json":
        return {"network": network or BASE_NETWORK, "timestamp": ts, "converged": True,
                "nodes": int(net.res_bus["vm_pu"].notna().sum()),
                "lowest_vm_pu": round(float(net.res_bus["vm_pu"].min()), 5),
                "highest_vm_pu": round(float(net.res_bus["vm_pu"].max()), 5),
                "identifiers": "the model's own" if _cim_model() is not None else "the written model's"}
    xml = op.sv_profile(net, nid, description=f"{network or BASE_NETWORK} solved at {ts}", created=ts)
    return Response(xml, media_type="application/rdf+xml",
                    headers={"Content-Disposition": f'attachment; filename="solved-{ts.replace(":", "")}_SV.xml"'})


@app.get("/api/network/cim/proposal")
@_off_event_loop
async def network_cim_proposal(network: str, format: str = "xml"):
    """A proposal as the change it makes to the CIM model: an IEC 61970-552 difference model (`xml`), or its summary
    and how its edits were translated (`json`). 404 when none could be made (the proposal is then studied by its
    edits)."""
    import cim_changes as cc
    proposal = _proposals().get(network)
    if proposal is None:
        raise HTTPException(status_code=404, detail=f"No proposal {network!r}.")
    diff = proposal.get("cim_difference")
    if not diff:
        raise HTTPException(status_code=404, detail="No CIM difference could be made for this proposal ("
                                                    f"{proposal.get('cim_error') or 'unknown'}); it is studied by "
                                                    "its edits.")
    if format == "json":
        return {"proposal": network, "summary": proposal.get("cim_summary"),
                "translation": proposal.get("cim_translation")}
    return Response(cc.to_xml(diff, description=f"Proposal {network}", created=proposal.get("updated", "")),
                    media_type="application/rdf+xml",
                    headers={"Content-Disposition": f'attachment; filename="{network}-cim-difference.xml"'})


@app.get("/api/network/cim/difference")
@_off_event_loop
async def network_cim_difference(network: str | None = None, format: str = "xml"):
    """A proposal as a CIM difference model against the base (IEC 61970-552, the way CGMES exchanges changes:
    forward and reverse differences), or (`format=summary`) what it changes in the CIM layer, element by
    element, in words."""
    import datetime as _dt

    import cim_export as ce
    from fastapi.responses import Response
    base, proposal, network_id, name = _proposal_difference(network)
    if format == "summary":
        return {"proposal": name, **ce.difference_summary(ce.difference(base, proposal, network_id))}
    if format != "xml":
        raise HTTPException(status_code=400, detail="format must be 'xml' (the difference model) or 'summary'.")
    text = ce.to_difference_rdf_xml(base, proposal, network_id, description=f"Proposal {name} against the base",
                                    created=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"))
    return Response(text, media_type="application/rdf+xml",
                    headers={"Content-Disposition": f'attachment; filename="conductor-{name}-difference.xml"'})


class CimLinksRequest(BaseModel):
    """Texts from a study's result that may name elements, each with a kind hint (bus, branch, unit, load or
    none), in the result's order; `network`: the proposal the study ran on (none: the base). `moment`:
    {timestamp, data_source} — the one moment the study ran at, on the base network's own demand (the agent
    sends it only then: no load scaling, no proposal, no option), for the MW at that moment."""
    names: list[list] = []
    network: str | None = None
    moment: dict | None = None
    # What the study's arguments name — the element studied (an outage, a bus, units left out): texts with a kind
    # hint, and elements by type and index ({"type": "line", "index": 10}). Linked first, marked "studied".
    studied: list[list] = []
    refs: list[dict] = []


_DEMAND_CACHE_SIZE = 64


def _demand_at(network: str | None, moment: dict | None) -> tuple[dict | None, dict | None]:
    """({load index: MW}, {timestamp, data_source, data_key}) at a study's moment, read as the study read it —
    the base network, the loads' measured (or forecast, or nominal) values at that timestamp — or (None, None):
    no moment, a proposal, a moment the data do not have. Reads the data only: no study runs, nothing is kept."""
    import copy
    if not moment or network not in (None, "", "base"):
        return None, None
    ts, source = moment.get("timestamp"), moment.get("data_source") or "measurements"
    try:
        _stamps, table, label = _resolve_dataset(source)
    except HTTPException:
        return None, None
    if not isinstance(ts, str) or ts not in table:
        return None, None
    # Read once per network, moment and data: every link and every later reading of a study's links asks again,
    # and each reading copies the network.
    base = _net_for(None)
    key = (app_data.get("loaded_fingerprint"), id(base), ts, label, _data_key())
    cache = app_data.setdefault("_demand_cache", {})
    if key in cache:
        demand = cache[key]
        return dict(demand), {"timestamp": ts, "data_source": label, "data_key": key[-1]}
    net = copy.deepcopy(base)
    try:
        if ts == nom.NOMINAL:
            net = nom.apply(net, _nominal_snapshot())
        else:
            # Active power only: the load power factor sets Q, never P.
            net, _ = lg.assign_load_values_from_measurements(net, table[ts], substations,
                                                             power_factor=_load_pf_setting()[0])
    except (HTTPException, nom.NominalError, KeyError, ValueError):
        return None, None
    demand = {int(i): float(p) for i, p in net.load["p_mw"].items() if pd.notna(p)}
    if len(cache) >= _DEMAND_CACHE_SIZE:
        cache.pop(next(iter(cache)))                    # the oldest first
    cache[key] = demand
    return dict(demand), {"timestamp": ts, "data_source": label, "data_key": key[-1]}


def _resolved(facts: dict, network: str | None, targets: list[dict], demand: dict | None = None) -> dict:
    import types
    net = _net_for(types.SimpleNamespace(network=network))
    return sem.context(net, facts, targets, demand)


@app.post("/api/network/cim/links")
@_off_event_loop
async def network_cim_links(request: CimLinksRequest):
    """Links from a study's result to the CIM layer: the elements its texts name (at most `semantics.MAX_LINKED`),
    each by its mRID, with the layer's version (`semantics.layer_version`) — and what the layer says each is, for
    the agent's copy of the result only (`semantics.context`). The result as logged keeps the links; whatever
    reads them later resolves them (GET /api/network/cim/resolve) and learns whether the layer has changed."""
    facts = _semantics(request.network)
    pairs = [(p[0], p[1] if len(p) > 1 else None) for p in request.names if p]
    # The element studied first (from the arguments), then every element the result names — placed cheaply; the
    # first few are linked and described in full.
    studied = sem.ref_targets(facts, request.refs) + sem.link_targets(
        facts, [(p[0], p[1] if len(p) > 1 else None) for p in request.studied if p], limit=sem.MAX_STUDIED)
    seen = {t["mrid"] for t in studied}
    studied = [t for i, t in enumerate(studied) if t["mrid"] not in {x["mrid"] for x in studied[:i]}]
    named = studied + [t for t in sem.link_targets(facts, pairs, limit=sem.MAX_GROUPED) if t["mrid"] not in seen]
    targets = named[:sem.MAX_LINKED]
    demand, moment = _demand_at(request.network, request.moment) if targets else (None, None)
    context = _resolved(facts, request.network, targets, demand) if targets else {}
    roles = {t["mrid"] for t in studied}
    return {"version": sem.layer_version(facts), "network": request.network,
            "elements": [{"name": t["name"], "type": t["type"], "mrid": t["mrid"],
                          **({"role": "studied"} if t["mrid"] in roles else {})} for t in targets],
            "context": context, "named": len(named), "where": sem.where(sem.locate(facts, named)),
            "ties": sem.feeder_ties(facts, [(f.get("feeder") or {}).get("value") for f in context.values()]),
            **({"moment": moment} if moment else {})}


@app.get("/api/network/cim/resolve")
@_off_event_loop
async def network_cim_resolve(mrids: str = "", version: str | None = None, network: str | None = None,
                              timestamp: str | None = None, data_source: str | None = None,
                              data_key: str | None = None):
    """What the CIM layer says now about the elements a study's links name (`mrids`, comma-separated), and
    whether the layer has changed since the links were made (`version`). An mRID the layer no longer has is
    listed under `missing`. With the study's moment (`timestamp`, `data_source`, `data_key`), the MW at that
    moment too — unless other data have been loaded since (`demand` then says so)."""
    facts = _semantics(network)
    wanted = [m.strip().lstrip("_").lower() for m in mrids.split(",") if m.strip()]
    targets, missing = [], []
    for m in wanted:
        hit = _by_mrid(facts, m)
        if hit is None or hit[0] not in ("bus", "line", "trafo", "gen", "sgen", "storage", "load"):
            missing.append(m)
            continue
        kind, idx = hit
        targets.append({"type": kind, "index": idx, "mrid": m})
    now = sem.layer_version(facts)
    demand, moment, demand_note = None, None, None
    if timestamp and targets:
        if data_key and data_key != _data_key():
            demand_note = "Other data have been loaded since the study ran: its moment's demand is not shown."
        else:
            demand, moment = _demand_at(network, {"timestamp": timestamp, "data_source": data_source})
    context = _resolved(facts, network, targets, demand) if targets else {}
    return {"version": now, "changed": bool(version) and version != now, "network": network,
            "context": context, "where": sem.where(sem.locate(facts, targets)), "missing": missing,
            "ties": sem.feeder_ties(facts, [(f.get("feeder") or {}).get("value") for f in context.values()]),
            **({"moment": moment} if moment else {}), **({"demand": demand_note} if demand_note else {})}


class DeclarationRequest(BaseModel):
    """What the network does not state, declared by the operator: units'
    energy sources [{unit, source}] and loads' categories [{load, category}]
    ('unknown' withdraws one); `reset` withdraws all."""
    units: list[dict] = []
    loads: list[dict] = []
    reset: bool = False


@app.post("/api/network/declare")
async def declare_units(request: DeclarationRequest):
    """Declare what drives units the network does not describe (kept for this
    network, like renames). Returns the units by source afterwards."""
    with _STATE_LOCK:
        if app_data.get("net_loaded") is None:
            raise HTTPException(status_code=503, detail="No network loaded yet.")
        if not request.reset and not request.units and not request.loads:
            raise HTTPException(status_code=400, detail="Give units, loads, or reset.")
        try:
            declared = app_data.get("unit_sources") or {}
            loads = app_data.get("load_categories") or {}
            if request.reset:
                declared, loads = {}, {}
            # "The units on feeder Line 1-2 are solar": each unit the CIM layer finds there (`semantics.select`).
            if request.units:
                declared = sem.normalise_declarations(_net_for(None), _expand_by_meaning(request.units, "units",
                                                                                         key="unit"), declared)
            if request.loads:
                loads = sem.normalise_load_declarations(_net_for(None), _expand_by_meaning(request.loads, "loads",
                                                                                           key="load"), loads)
        except sem.DeclarationError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        app_data["unit_sources"], app_data["load_categories"] = declared, loads
        _save_assumptions()
    facts = _semantics(None)
    return {"status": "declared", "declared": declared, "declared_loads": loads,
            "units_by_source": facts["units_by_source"],
            "loads_by_category": {k: len(v) for k, v in facts["loads_by_category"].items()}}


def _find_element(net, name, wanted: tuple[str, ...]) -> "rv.Match":
    """The element `name` means among `wanted` kinds (bus, line, trafo, gen,
    sgen, load); raises the HTTP error the lookup's failure calls for."""
    branchy = tuple(k for k in wanted if k in rv.KINDS)
    units = tuple(k for k in wanted if k in (*rv.UNIT_TABLES, "storage"))
    # Buses and branches first, then units, then loads: a name found by an
    # earlier lookup is that element; only "not found" moves on.
    lookups = ([lambda: rv.find(net, name, branchy)] if branchy else []) \
        + ([lambda: rv.find_unit(net, name, units)] if units else []) \
        + ([lambda: rv.find(net, name, ("load",))] if "load" in wanted else [])
    first = None
    for lookup in lookups:
        try:
            found = lookup()
            break
        except rv.ResolveError as exc:
            first = first or exc
            if exc.reason != "not_found":
                raise _resolution_http(exc) from None
    else:
        raise _resolution_http(first or rv.ResolveError("Nothing to look up.", "not_found")) from None
    return found


@app.get("/api/network/resolve")
@_off_event_loop
async def resolve_name(name: str, network: str | None = None, kinds: str = "bus,line,trafo", facts: bool = False):
    """The bus, line, transformer, unit or load a name means (`resolve.find` /
    `find_unit`) — the one lookup every study uses, for a caller that has only
    a name: {element_type, index, name, how}. Nothing found is 404 with the
    closest names; an ambiguity, or a name that is not an element (the
    external grid), is 400 saying which or what it is."""
    import types
    net = _net_for(types.SimpleNamespace(network=network))
    layer_now = _semantics(network) if _MRID_RE.fullmatch(str(name or "").strip()) else None
    hit = _by_mrid(layer_now, name) if layer_now else None
    if hit and hit[0] in ("switch", "shunt", "ext_grid"):
        # Not a bus, branch, unit or load: said as what it is, by its own name in the layer.
        pool = {"switch": layer_now.get("switches"), "shunt": layer_now.get("shunts")}.get(hit[0])
        entry = (pool and next(x for x in pool if x["index"] == hit[1])) or \
            (layer_now.get("external_grids") or [])[hit[1]]
        return {"element_type": hit[0], "index": int(entry.get("index", hit[1])), "name": entry["name"],
                "how": "mrid"}
    if hit and hit[0] != "substation":
        found = rv.Match(hit[0], int(hit[1]), rv.display(net, hit[0], int(hit[1])), "mrid")
    else:
        found = _find_element(net, name, tuple(k.strip() for k in kinds.split(",") if k.strip()))
    out = {"element_type": found.etype, "index": found.idx, "name": found.label, "how": found.how}
    if facts:
        # What it is, with the basis of each fact (`semantics`): its voltage and
        # substation, its class, a unit's energy source and control.
        layer = _semantics(network)
        pool = {"bus": layer["buses"], "line": layer["branches"], "trafo": layer["branches"],
                "gen": layer["units"], "sgen": layer["units"], "storage": layer["units"],
                "load": layer["loads"]}.get(found.etype, [])
        entry = next((e for e in pool if e["index"] == found.idx
                      and e.get("element_type", found.etype) == found.etype), None)
        if entry:
            out["facts"] = {k: v for k, v in entry.items() if k not in ("name", "index", "element_type", "ends_index")}
        ext = next((e for e in layer["external_grids"] if found.etype == "bus" and e["bus_index"] == found.idx), None)
        if ext:
            out["facts"]["external_grid"] = {"connected_here": True, "carried_by": ext["branches"]}
    return out


@app.get("/api/network/tables")
@_off_event_loop
async def network_tables(network: str | None = None, tables: str = ""):
    """The network's own data tables — pandapower's standard element tables,
    uninterpreted (`raw_tables`) — of the network loaded or a proposal. The
    baseline the semantic layer is measured against (`CONDUCTOR_ONTOLOGY=tables`):
    the agent reads these instead of the layer. `tables`: comma-separated names
    (default all)."""
    import types
    import raw_tables as rt
    net = _net_for(types.SimpleNamespace(network=network))
    try:
        return {"tables": rt.raw_tables(net, [t.strip() for t in tables.split(",") if t.strip()] or None)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.get("/api/network/topology")
@_off_event_loop
async def network_topology(network: str | None = None):
    """Buses and branches of the network currently loaded — or of a proposal
    (`?network=<id>`), whose buses and branches added by its edits carry
    `"added": true`.

    The shape of the system, so a caller can draw it or reason about how it is
    connected. `/api/grid_constants` reports counts and names; this reports
    what is joined to what.

    Read from the live network rather than from the file it came from: after
    an upload the two differ, and a picture drawn from the file would show a
    system nobody is analysing.
    """
    import types
    request = types.SimpleNamespace(network=network)
    net = _net_for(request)
    proposed = _network_name(request) != BASE_NETWORK

    def added(table, idx) -> dict:
        if not proposed or "proposed" not in net[table].columns:
            return {}
        return {"added": True} if net[table].at[idx, "proposed"] is True else {}

    buses = [
        {
            "index": int(idx),
            "name": _bus_display_name(net, int(idx)),
            "vn_kv": _safe_float(net.bus.at[idx, "vn_kv"]) or 0.0,
            "in_service": bool(net.bus.at[idx, "in_service"])
            if "in_service" in net.bus.columns else True,
            **added("bus", idx),
        }
        for idx in net.bus.index
    ]

    branches = []
    for idx in net.line.index:
        branches.append({
            "index": int(idx),
            "name": _line_display_name(net, int(idx)),
            "from_bus": int(net.line.at[idx, "from_bus"]),
            "to_bus": int(net.line.at[idx, "to_bus"]),
            "kind": "line",
            "in_service": bool(net.line.at[idx, "in_service"])
            if "in_service" in net.line.columns else True,
            **added("line", idx),
        })
    for idx in net.trafo.index:
        hv, lv = int(net.trafo.at[idx, "hv_bus"]), int(net.trafo.at[idx, "lv_bus"])
        branches.append({
            "index": int(idx),
            "name": _trafo_display_name(net, int(idx)),
            "from_bus": hv,
            "to_bus": lv,
            "kind": "trafo",
            "in_service": bool(net.trafo.at[idx, "in_service"])
            if "in_service" in net.trafo.columns else True,
            **added("trafo", idx),
        })

    external_grids = [
        {
            "name": _clean_label(net.ext_grid.at[idx, "name"]) or f"External grid {position + 1}",
            "bus": int(net.ext_grid.at[idx, "bus"]),
            "in_service": bool(net.ext_grid.at[idx, "in_service"])
            if "in_service" in net.ext_grid.columns else True,
        }
        for position, idx in enumerate(net.ext_grid.index)
    ]

    profile = app_data.get("grid_profile", {}) or {}
    return {
        "name": str(profile.get("name") or getattr(net, "name", "") or "network"),
        **({"network": _proposal_card(_network_name(request))} if proposed else {}),
        "buses": buses,
        "branches": branches,
        "external_grids": external_grids,
        **_node_breaker_drawing(net),
        "counts": {
            "buses": len(buses),
            "lines": int(len(net.line)),
            "trafos": int(len(net.trafo)),
            "loads": int(len(net.load)),
            "generators": int(len(net.sgen)) + int(len(net.gen)),
            "storage": int(len(getattr(net, "storage", []))),
        },
        "voltage_levels": sorted({b["vn_kv"] for b in buses}, reverse=True),
        **({"voltage_note": sb.PLACEHOLDER_KV_NOTE} if sb.placeholder_voltages(net) else {}),
    }


@app.get("/api/grid_constants")
async def get_grid_constants_endpoint():
    """Return grid metadata for the currently loaded network.

    The agent's config.py fetches this on every turn so the system prompt
    stays current after a runtime network upload.
    """
    net = app_data.get("net")
    if net is None:
        raise HTTPException(status_code=503, detail="No network loaded yet.")
    profile = app_data.get("grid_profile", {})
    subs = get_substation_names(net)

    meas_ts = app_data.get("timestamps") or []
    fc_ts = app_data.get("forecast_timestamps") or []
    # A forecast uploaded for a period that was also measured shares its
    # timestamps; the agent is told how many rather than assuming none.
    shared = sorted(set(meas_ts) & set(fc_ts))
    measurements_info = {
        "loaded": bool(meas_ts),
        "n_timestamps": len(meas_ts),
        "first_timestamp": meas_ts[0] if meas_ts else None,
        "last_timestamp": meas_ts[-1] if meas_ts else None,
        "source": app_data.get("measurements_source", "synthetic"),
        "reactive_measured": dq.has_reactive(app_data.get("measurements") or {}),
        "voltage_units_not_following_measured_q": next(
            (f.get("substations") for f in ((_data_quality("measurements") or {}).get("findings") or [])
             if f["code"] == "reactive_at_voltage_units"), []),
    }
    forecast_info = {
        "loaded": bool(fc_ts),
        "n_timestamps": len(fc_ts),
        "first_timestamp": fc_ts[0] if fc_ts else None,
        "last_timestamp": fc_ts[-1] if fc_ts else None,
        "source": app_data.get("forecasts_source", "synthetic"),
        "reactive_measured": dq.has_reactive(app_data.get("forecasts") or {}),
        "n_shared_with_measurements": len(shared),
        "first_shared": shared[0] if shared else None,
        "last_shared": shared[-1] if shared else None,
    }
    return {
        "name": profile.get("name", "Unknown Grid"),
        "scenario": scn.SCENARIOS.get(app_data.get("scenario") or "", {}).get("label"),
        # Buses are every node; substations are the buses with at least one
        # load, plus the bus of any named generator (get_substation_names) —
        # what the data and most tools are keyed by. Both are reported: with
        # only the second, "how many buses?" was answered with 11, not 14.
        "n_buses": len(net.bus),
        "n_substations": len(subs),
        "n_lines": len(net.line),
        "n_trafos": len(net.trafo),
        "substation_names": subs,
        # The units, named as the optimisation and every result name them: the
        # keys of `pg_max_overrides`, `fixed_setpoints` and the like (on a
        # network of voltage-controlled units these are not substation names).
        "unit_names": [gm.unit_name(net, t, i) for t in ("sgen", "gen") for i in net[t].index
                       if not lg._proposed_mask(net[t]).loc[i]],
        # The network as loaded: the same after the operator renames elements
        # (the agent keys its conversation on it, and must not reset on a rename).
        "network_id": app_data.get("loaded_fingerprint"),
        "names_key": _names_key(),
        "measurements": measurements_info,
        "forecasts": forecast_info,
        "vm_lower": profile.get("vm_lower", 0.9),
        "vm_upper": profile.get("vm_upper", 1.1),
        "max_loading_pct": profile.get("max_loading_pct", 100.0),
        "slack_max_mw_default": profile.get("slack_max_mw", 999.0),
        "slack_max_mw_max": profile.get("slack_max_mw", 999.0),
        "slack_name": profile.get("slack_name", "External Grid"),
        "grid_type": profile.get("grid_type", "unknown"),
        "description": profile.get("description", ""),
        "voltage_level_kv": profile.get("voltage_level_kv", 0.0),
        "load_scaling_max": profile.get("load_scaling_max", 4.0),
        # Network proposals, so the agent knows what it can study.
        "proposals": [{"id": pid, "edits": list(p["summary"]["edits"])}
                      for pid, p in (app_data.get("proposals") or {}).items()],
    }


@app.get("/api/time/current")
async def get_current_time():
    """Return the timestamp the simulation is currently working on.

    Used by the frontend on page load to initialize the Simulation Time
    display before the user has clicked ``Advance 15 Mins``.
    """
    if not app_data["timestamps"]: raise HTTPException(status_code=500, detail="No timestamps loaded.")
    return {"current_timestamp": app_data["timestamps"][app_data["current_index"]]}


@app.get("/api/time/timeline")
async def get_timeline():
    """Return the full measurement timeline plus the forecast horizon.

    Powers the sidebar time scrubber: the measurement timestamps are the
    positions the simulation clock can occupy; the forecast block is the
    read-only look-ahead range that tools query via ``data_source="forecasts"``.
    """
    ts = app_data.get("timestamps") or []
    fc = app_data.get("forecast_timestamps") or []
    idx = app_data.get("current_index", 0)
    return {
        "timestamps": ts,
        "n": len(ts),
        "current_index": idx,
        "current_timestamp": ts[idx] if ts and idx < len(ts) else None,
        "measurements_source": app_data.get("measurements_source", "synthetic"),
        "forecast_timestamps": fc,
        "forecast": {
            "first": fc[0] if fc else None,
            "last": fc[-1] if fc else None,
            "n": len(fc),
            "source": app_data.get("forecasts_source", "synthetic"),
        },
        "nominal": dict(zip(("available", "reason"), nom.usable(app_data.get("nominal")))),
        "reactive_measured": {"measurements": dq.has_reactive(app_data.get("measurements") or {}),
                              "forecasts": dq.has_reactive(app_data.get("forecasts") or {})},
    }


class FollowMeasuredRequest(BaseModel):
    """Substations whose voltage-controlled units should follow the measured
    reactive generation instead (switched to fixed Q)."""
    substations: list[str] = []


@app.post("/api/generators/follow_measured")
async def follow_measured_reactive(request: FollowMeasuredRequest):
    """Switch the voltage-controlled units at these substations to fixed Q, so
    the measured reactive generation is used at every tick that has it; their
    fixed value (the substation's median measured Q) applies where it is
    missing. Condensers stay on voltage control (reported)."""
    dataset = app_data.get("measurements") or {}
    if not dq.has_reactive(dataset)["production"]:
        raise HTTPException(status_code=400, detail="The measured data carry no reactive generation to follow.")
    frame = pd.concat([df[["substation_name", "production_q"]] for df in dataset.values()], ignore_index=True)
    median = frame.groupby("substation_name")["production_q"].median()
    with _STATE_LOCK:
        base, loaded = _net_for(None), app_data.get("net_loaded")
        names = list(substations)
        units = {u["unit"]: u for u in gm.describe(base)}
        wanted = set(request.substations or [])
        changes, skipped = [], []
        for idx in base.gen.index[~lg._proposed_mask(base.gen)] if len(base.gen) else []:
            bus = int(base.gen.at[idx, "bus"])
            sub = sb.measurement_key_for_bus(base, bus, names) or measurement_name(base, bus)
            if sub not in wanted:
                continue
            name = gm.unit_name(base, "gen", idx)
            if units.get(name, {}).get("condenser"):
                skipped.append(f"{name} (a condenser: it stays on voltage control)")
                continue
            q = median.get(sub)
            # The model is keyed by the unit's name as loaded (a renamed unit keeps its model).
            changes.append({"unit": gm.unit_key(base, "gen", idx), "control": "fixed_q",
                            "q_mvar": float(q) if pd.notna(q) else 0.0})
        if not changes:
            raise HTTPException(status_code=400, detail="No voltage-controlled generator at those substations"
                                + (f" ({'; '.join(skipped)})" if skipped else "") + ".")
        try:
            current = app_data.get("generator_model") or {}
            model = gm.merge(current, gm.normalise(loaded, changes, current))
            dropped = _apply_generator_model(model)
        except gm.ModelError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        _save_assumptions()
        out = _generators_payload()
    shown = naming.unit_renames(_net_for(None))
    out.update({"switched": [shown.get(c["unit"], c["unit"]) for c in changes], "skipped": skipped,
                "proposals_dropped": dropped})
    return out


def _template_csv(hours: int = 1) -> str:
    """An upload CSV for the loaded network: its substation names, the loaded
    data's first hour as example values (zeros without data), and the optional
    reactive columns (filled when the loaded data carry them, else empty)."""
    dataset = app_data.get("measurements") or {}
    ts = sorted(dataset)[: max(1, 4 * hours)]
    names = list(dict.fromkeys(str(n) for n in substations))
    if ts:
        names = list(dict.fromkeys(dataset[ts[0]]["substation_name"].astype(str))) or names
    stamps = ts or [f"2026-01-01 {h:02d}:{m:02d}:00" for h in range(hours) for m in (0, 15, 30, 45)]
    rows = ["timestamp,substation_name,consumption_mw,production_mw,consumption_mvar,production_mvar"]

    def fmt(v):
        return "" if v is None or pd.isna(v) else f"{float(v):.4f}"
    for t in stamps:
        frame = dataset[t].set_index(dataset[t]["substation_name"].astype(str)) if ts else None
        for n in names:
            if frame is None or n not in frame.index:
                rows.append(f"{t},{n},0,0,,")
                continue
            r = frame.loc[n]
            rows.append(f"{t},{n},{fmt(r['consumption'])},{fmt(r['production'])},"
                        f"{fmt(r.get('consumption_q'))},{fmt(r.get('production_q'))}")
    return "\n".join(rows) + "\n"


@app.get("/api/data/template")
async def data_template(hours: int = 1):
    """A CSV to start an upload from, for the loaded network: every substation
    name it expects, the loaded data's first hour as example values, and the
    optional reactive columns."""
    hours = min(max(int(hours), 1), 24)
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", str((app_data.get("grid_profile") or {}).get("name") or "network")).strip("_") or "network"
    return Response(_template_csv(hours), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="conductor_template_{name}.csv"'})


@app.get("/api/data/quality")
async def data_quality():
    """What the loaded datasets look like: reactive columns, coverage, and
    anything implausible (data_quality.py). Never changes the data."""
    return {"measurements": _data_quality("measurements"), "forecasts": _data_quality("forecasts")}


class ScenarioRequest(BaseModel):
    name: str


@app.get("/api/scenario")
async def get_scenario():
    """What is loaded (Resume or a demo) and what can be loaded."""
    return _scenario_payload()


@app.post("/api/scenario")
async def set_scenario(request: ScenarioRequest):
    """Load a scenario. Demos never touch the uploaded network and data, so
    Resume stays available; each network keeps its own saved proposals and
    assumptions. The choice is remembered for the next start."""
    name = (request.name or "").strip()
    if name not in scn.SCENARIOS:
        raise HTTPException(status_code=400, detail=f"Unknown scenario {request.name!r}. Use one of "
                                                    f"{list(scn.SCENARIOS)}.")
    if name == "resume" and not _has_uploads():
        raise HTTPException(status_code=400, detail="Nothing to resume yet: upload a network or data first.")
    with _STATE_LOCK:
        try:
            if name in scn.DEMOS:
                _load_demo(name)
            else:
                _load_resume()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"Could not load {name}: {exc}")
        _restore_assumptions()
        _restore_proposals()
        _save_scenario(app_data["scenario"])
        _note_where_changes_are_kept()
        return _scenario_payload()


class ForgetRequest(BaseModel):
    """Clear what is saved for a scenario's network: renames, costs, unit
    models, the load power factor and its proposals."""
    name: str


@app.post("/api/scenario/forget")
async def forget_scenario_changes(request: ForgetRequest):
    """Start fresh on a scenario's network. When it is the one loaded, the
    session goes back to the network as loaded too."""
    networks = ((_read_json(_SCENARIO_FILE) if os.path.isfile(_SCENARIO_FILE) else None) or {}).get("networks") or {}
    keys = networks.get((request.name or "").strip())
    if not keys:
        raise HTTPException(status_code=400, detail=f"Nothing is saved for {request.name!r}.")
    with _STATE_LOCK:
        if keys.get("fingerprint") == app_data.get("loaded_fingerprint"):
            app_data["load_power_factor"] = None
            app_data["unit_costs"] = {}
            # What the operator declared units and loads to be goes too: Start fresh is the network as loaded.
            app_data["unit_sources"] = {}
            app_data["load_categories"] = {}
            _apply_generator_model({}, {})
            _discard_proposals()
            # The data as the network loads with them, when the operator had generated others.
            syn = app_data.get("synthetic")
            if syn and _synthetic_chosen():
                if app_data.get("measurements_source") == "synthetic":
                    _apply_synthetic(syn["base"], persist=True)
                else:
                    syn.update(settings=syn["base"], shapes=syn["loaded_shapes"], load_shapes=syn["loaded_load_shapes"])
        for path, key in ((_ASSUMPTIONS_FILE, "fingerprint"), (_PROPOSALS_FILE, "proposals_fingerprint")):
            store = _read_store(path)
            if store.pop(keys.get(key), None) is not None:
                _write_store(path, store)
        return _scenario_payload()


class AssumptionsRequest(BaseModel):
    """Change the session's study assumptions. `load_power_factor` None goes
    back to the default."""
    load_power_factor: float | None = None

    @field_validator("load_power_factor")
    @classmethod
    def _valid(cls, value):
        if value is not None and not (LOAD_PF_MIN <= value <= 1.0):
            raise ValueError(f"load_power_factor must be between {LOAD_PF_MIN} and 1.0 (lagging).")
        return value


def _assumptions_key() -> str:
    """Changes whenever an assumption does: the UI keys its caches on it, so a
    map drawn before a change is never shown after it."""
    payload = {"pf": app_data.get("load_power_factor"), "gm": app_data.get("generator_model") or {},
               "costs": app_data.get("unit_costs") or {}, "names": app_data.get("element_names") or {},
               # What the operator declared a unit or a load to be: the CIM export and the views change with it.
               "sources": app_data.get("unit_sources") or {}, "categories": app_data.get("load_categories") or {},
               # Other data (uploaded, or generated again): the map and the export show another operating point.
               "data": _data_key()}
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _dataset_key(dataset: dict) -> str:
    """Identifies a loaded series by its content (a few sums), so it survives a
    restart and changes whenever other data are loaded."""
    if not dataset:
        return "none"
    ts = sorted(dataset)
    parts = [len(ts), ts[0], ts[-1]]
    for t in (ts[0], ts[len(ts) // 2], ts[-1]):
        frame = dataset[t]
        parts += [round(float(pd.to_numeric(frame[c], errors="coerce").sum()), 6)
                  for c in ("consumption", "production", "consumption_q", "production_q") if c in frame]
    return hashlib.sha1(json.dumps(parts, default=str).encode()).hexdigest()[:12]


def _data_key() -> str:
    """Changes whenever other measurements or forecasts are loaded: an answer
    stamped with an older key was computed on other data."""
    m, f = app_data.get("measurements") or {}, app_data.get("forecasts") or {}
    marker = (id(m), len(m), id(f), len(f))
    cached = app_data.get("_data_key_cache")
    if not cached or cached[0] != marker:
        cached = (marker, f"{_dataset_key(m)}-{_dataset_key(f)}")
        app_data["_data_key_cache"] = cached
    return cached[1]


def _renamed_measurement_rows() -> dict:
    """{measurement row name: the bus's name now}, for every renamed bus."""
    if app_data.get("net") is None:
        return {}
    base = _net_for(None)
    if "loaded_name" not in base.bus.columns:
        return {}
    return {measurement_name(base, b): _bus_display_name(base, b) for b in base.bus.index
            if isinstance(base.bus.at[b, "loaded_name"], str)}


def _names_key() -> str:
    """Changes whenever the operator renames an element: an answer stamped
    with an older key shows the names it ran with."""
    return hashlib.sha1(json.dumps(app_data.get("element_names") or {}, sort_keys=True)
                        .encode()).hexdigest()[:8]


def _cim_layer_summary() -> dict:
    """For the System tab's chip: how many facts the operator declared, and how many units' energy source the
    network does not state (they are not treated as wind or solar until declared). Cached per network and
    declarations: the chip is drawn on every page."""
    loaded = app_data.get("net_loaded")
    declared = app_data.get("unit_sources") or {}
    categories = app_data.get("load_categories") or {}
    if loaded is None:
        return {}
    key = (app_data.get("loaded_fingerprint"), json.dumps([declared, categories], sort_keys=True))
    cached = app_data.get("_cim_summary")
    if cached and cached[0] == key:
        return cached[1]
    profile = (app_data.get("grid_profile") or {}).get("unit_sources") or {}
    unknown = sum(1 for table in ("gen", "sgen") for i in loaded[table].index
                  if sem.unit_source(loaded, table, i, declared, profile, cim=_cim_model())["basis"] == sem.UNKNOWN)
    out = {"declared": len(declared) + len(categories), "units_unknown": unknown}
    app_data["_cim_summary"] = (key, out)
    return out


def _assumptions_payload() -> dict:
    value, source = _load_pf_setting()
    return {"key": _assumptions_key(), "data_key": _data_key(), "names_key": _names_key(),
            "scenario": app_data.get("scenario"),
            "generator_model": app_data.get("generator_model") or {},
            "unit_costs": app_data.get("unit_costs") or {},
            "element_names": (naming.describe(_net_for(None), app_data.get("element_names") or {})
                              if app_data.get("net") is not None else []),
            "reactive_measured": {"measurements": dq.has_reactive(app_data.get("measurements") or {}),
                                  "forecasts": dq.has_reactive(app_data.get("forecasts") or {})},
            "cim_layer": _cim_layer_summary(),
            "load_power_factor": {
        "value": value, "default": _default_load_pf()[0], "source": source, "lagging": True,
        "meaning": "The measurements carry active power only: each measured load's reactive power is "
                   "P·tan(acos pf). Every study uses this unless it is given its own load_power_factor; "
                   "the nominal point keeps the case's own reactive power."}}


@app.get("/api/assumptions")
async def get_assumptions():
    """The session's study assumptions (today: the load power factor)."""
    return _assumptions_payload()


@app.post("/api/assumptions")
async def set_assumptions(request: AssumptionsRequest):
    """Set (or, with null, reset) the session's load power factor. Kept for
    this network across a restart, like a proposal."""
    with _STATE_LOCK:
        before = _load_pf_setting()
        app_data["load_power_factor"] = request.load_power_factor
        _save_assumptions()
        out = _assumptions_payload()
    out["previous"] = {"value": before[0], "source": before[1]}
    return out


class GeneratorModelRequest(BaseModel):
    """Change how units are modelled (generators.py). `changes`: one object per
    unit — unit, and any of control, vm_pu, pf, absorbing, q_min_mvar,
    q_max_mvar, dispatchable. `reset` takes every unit back to how it was
    loaded."""
    changes: list[dict] = []
    reset: bool = False


def _renames_now() -> dict:
    """{name as loaded: name now} for every renamed unit and load."""
    if app_data.get("net") is None:
        return {}
    base = _net_for(None)
    return {**naming.unit_renames(base), **naming.load_renames(base)}


def _by_name_now(keyed: dict) -> dict:
    """A {unit or load name as loaded: …} table under their names now."""
    now = _renames_now()
    return {now.get(k, k): v for k, v in keyed.items()}


def _known_names(kind: str) -> set[str]:
    """Every name an element of `kind` ("units" or "loads") answers to now — as loaded and as renamed —
    casefolded."""
    base = _net_for(None)
    if kind == "units":
        names = {gm.unit_name(base, t, i) for t in ("gen", "sgen") for i in base[t].index}
        names |= {gm.unit_key(base, t, i) for t in ("gen", "sgen") for i in base[t].index}
        names |= set(_sgen_names(base))
    else:
        names = {sem.load_key(base, i) for i in base.load.index}
        names |= {str(n) for n in base.load.get("name", []) if isinstance(n, str)}
    return {str(n).strip().casefold() for n in names if str(n).strip()}


def _expand_by_meaning(entries: list, kind: str = "units", key: str | None = None,
                       network: str | None = None) -> list:
    """Entries that name elements by meaning — "the solar units on feeder Line 1-2", "industrial loads at
    20 kV" (`semantics.select`) — replaced by the elements the CIM layer gives, one entry per element; an
    entry that is an element's own name, or that the layer cannot read, is kept as it is (and checked where
    it is used). `key`: the field of a dict entry that names the element ("unit", "load")."""
    known = None
    out: list = []
    for entry in entries or []:
        text = entry.get(key) if key and isinstance(entry, dict) else entry
        if not isinstance(text, str) or not text.strip():
            out.append(entry)
            continue
        known = known if known is not None else _known_names(kind)
        if text.strip().casefold() in known:
            out.append(entry)
            continue
        try:
            chosen = sem.select(_semantics(network), text)
        except ValueError:
            out.append(entry)
            continue
        if chosen["kind"] != kind:
            out.append(entry)
            continue
        # Units here are generators: storage is not declared, priced or re-modelled the same way.
        elements = [e for e in chosen["elements"] if kind != "units" or e["type"] in ("gen", "sgen")]
        for element in elements:
            out.append({**entry, key: element["name"]} if key and isinstance(entry, dict) else element["name"])
    return out


def _by_name_loaded(changes: list) -> list:
    """Unit changes named as the operator sees the units now, keyed back to
    their names as loaded (what the model and costs are kept under)."""
    now = _renames_now()
    back = {v.casefold(): k for k, v in now.items()}
    out = []
    for c in changes or []:
        if isinstance(c, dict) and isinstance(c.get("unit"), str) and c["unit"].strip().casefold() in back:
            c = {**c, "unit": back[c["unit"].strip().casefold()]}
        out.append(c)
    return out


def _generators_payload() -> dict:
    base = _net_for(None)
    ok, why = gm.editable(app_data.get("net_loaded") if app_data.get("net_loaded") is not None else base)
    return {
        "editable": ok, "reason": why,
        "units": [{**u, "bus_name": _bus_display_name(base, u["bus"])} for u in gm.describe(base)],
        "changed": _by_name_now(app_data.get("generator_model") or {}),
        "meaning": {
            "voltage": "holds its voltage set-point; its reactive power is what that takes (within "
                       "q_min/q_max in the OPF; power flows do not enforce the limits)",
            "power_factor": "injects its active power at a fixed power factor (injecting, or absorbing "
                            "reactive power); pf 1.0 is no reactive power",
            "dispatchable": "the OPF may move its active power; otherwise it keeps its output",
        },
    }


@app.get("/api/generators")
async def get_generators():
    """Every unit of the loaded network and how it is modelled now."""
    return _generators_payload()


@app.post("/api/generators")
async def set_generators(request: GeneratorModelRequest):
    """Change units' models (or reset them all). Applied to the network as
    loaded; proposals are re-checked; kept for this network across a restart."""
    with _STATE_LOCK:
        loaded = app_data.get("net_loaded")
        if loaded is None:
            raise HTTPException(status_code=503, detail="No network loaded yet.")
        try:
            if request.reset:
                model = {}
            else:
                if not request.changes:
                    raise gm.ModelError("Give at least one unit change, or reset=true.")
                current = app_data.get("generator_model") or {}
                changes = _expand_by_meaning(request.changes, "units", key="unit")
                model = gm.merge(current, gm.normalise(loaded, _by_name_loaded(changes), current))
            dropped = _apply_generator_model(model)
        except gm.ModelError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        _save_assumptions()
        out = _generators_payload()
    out["proposals_dropped"] = dropped
    return out


class CostsRequest(BaseModel):
    """Change what units cost (costs.py). `changes`: one object per unit —
    unit, and any of cost_eur_per_h, cost_eur_per_mwh, cost_eur_per_mw2h,
    up_eur_per_mwh, down_eur_per_mwh, q_eur_per_mvarh (units), q_band_tan_phi,
    q_penalty_eur_per_mvarh (the external grid) — null = back to the default.
    `reset` takes every unit back to its default."""
    changes: list[dict] = []
    reset: bool = False


def _costs_payload() -> dict:
    loaded = app_data.get("net_loaded")
    if loaded is None:
        raise HTTPException(status_code=503, detail="No network loaded yet.")
    rows = uc.table(loaded, app_data.get("unit_costs") or {}, _variable_units(loaded))
    loads = uc.load_table(loaded, app_data.get("unit_costs") or {})
    base = _net_for(None)
    now = {**naming.unit_renames(base), **naming.load_renames(base)}
    for r in rows + loads:
        r["unit"] = now.get(r["unit"], r["unit"])
        r["bus_name"] = _bus_display_name(base, r["bus"])
        for k in ("table", "index", "proposed"):
            r.pop(k, None)
    return {
        "units": rows, "changed": _by_name_now(app_data.get("unit_costs") or {}), "currency": "EUR",
        # Per load: demand response and load relief — the remedies after redispatch.
        "loads": [r for r in loads], "loads_rule": uc.LOAD_RULE,
        "synthetic_rule": uc.RULE,
        "used_by": "They price the flexibility options and find the cheapest one; the default corrective "
                   "dispatch (least disturbance) does not use them.",
        "meaning": {
            "cost_eur_per_h / cost_eur_per_mwh / cost_eur_per_mw2h": "production cost c0 + c1·P + c2·P² "
                                                                    "(for the external grid, c1 is the import price)",
            "up_eur_per_mwh": "what each MWh of upward redispatch costs the operator",
            "down_eur_per_mwh": "what each MWh of downward redispatch (curtailment, for renewables) costs",
            "q_eur_per_mvarh": "a unit's price per Mvarh of reactive power it is asked to change, injecting or "
                               "absorbing",
            "q_band_tan_phi / q_penalty_eur_per_mvarh": "external grid: reactive exchange within |Q| ≤ tan φ·|P| "
                                                        "is free; each Mvarh beyond costs the penalty",
            "source": "per figure: 'case' (the network file's gencost), 'synthetic' (the rule) or 'operator'",
            "dr_share_pct / dr_eur_per_mwh": "a load: the share that can be reduced on request (demand response) "
                                             "and its price",
            "relief_eur_per_mwh": "a load: involuntary load relief beyond its demand response, the last resort",
        },
    }


@app.get("/api/costs")
async def get_costs():
    """Every unit's production and redispatch costs, and where each comes from."""
    return _costs_payload()


@app.post("/api/costs")
async def set_costs(request: CostsRequest):
    """Change units' costs (or reset them all). Kept for this network across a restart."""
    with _STATE_LOCK:
        loaded = app_data.get("net_loaded")
        if loaded is None:
            raise HTTPException(status_code=503, detail="No network loaded yet.")
        try:
            if request.reset:
                model = {}
            else:
                current = app_data.get("unit_costs") or {}
                changes = _expand_by_meaning(request.changes, "units", key="unit")
                model = uc.merge(current, uc.normalise(loaded, _by_name_loaded(changes), current,
                                                       variable=_variable_units(loaded)))
        except uc.CostError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        app_data["unit_costs"] = model
        _save_assumptions()
        return _costs_payload()


class NamesRequest(BaseModel):
    """Rename elements (naming.py). `changes`: one object per element —
    element_type (bus, line, trafo, load, gen, sgen), element (any label
    results show, or its index) and name (empty: back to the name as loaded).
    `reset` restores every name as loaded."""
    changes: list[dict] = []
    reset: bool = False


def _names_payload() -> dict:
    base = _net_for(None)
    return {"elements": naming.elements(base),
            "renamed": naming.describe(base, app_data.get("element_names") or {}),
            "meaning": "A rename changes how every result names the element from the next study on. "
                       "Measurements stay matched to the name as loaded; a bus's lines and transformers are "
                       "relabelled with it. Kept for this network across restarts."}


@app.get("/api/names")
async def get_names():
    """Every nameable element: its name now and whether it was renamed."""
    return _names_payload()


@app.post("/api/names")
async def set_names(request: NamesRequest):
    """Rename elements (or restore every name as loaded)."""
    with _STATE_LOCK:
        if app_data.get("net_loaded") is None:
            raise HTTPException(status_code=503, detail="No network loaded yet.")
        before = {(r["element_type"], r["index"]): r["name"]
                  for r in naming.describe(_net_for(None), app_data.get("element_names") or {})}
        try:
            names = {} if request.reset else naming.normalise(
                _net_for(None), request.changes, app_data.get("element_names") or {})
            dropped = _apply_generator_model(app_data.get("generator_model") or {}, names)
        except (naming.RenameError, gm.ModelError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        _save_assumptions()
        out = _names_payload()
    out["proposals_dropped"] = dropped
    out["previous"] = [{"element_type": t, "index": i, "name": n} for (t, i), n in before.items()]
    return out


def _settings_snapshot() -> dict:
    """The session's settings as stored — what an answer could change and
    Undo puts back — plus how to name their subjects now."""
    base = _net_for(None) if app_data.get("net") is not None else None
    return {
        "load_power_factor": app_data.get("load_power_factor"),
        "generator_model": copy.deepcopy(app_data.get("generator_model") or {}),
        "unit_costs": copy.deepcopy(app_data.get("unit_costs") or {}),
        "element_names": copy.deepcopy(app_data.get("element_names") or {}),
        # For the note only: units by their names now, renamed elements' names as loaded.
        "unit_names_now": naming.unit_renames(base) if base is not None else {},
        "names_as_loaded": ({f"{r['element_type']}:{r['index']}": r["loaded_name"]
                             for r in naming.describe(base, app_data.get("element_names") or {})}
                            if base is not None else {}),
        "default_load_power_factor": _default_load_pf()[0],
    }


@app.get("/api/settings")
async def get_settings():
    """The session's settings (load power factor, generator models, unit
    costs, names) as stored: the app compares them before and after an answer."""
    return _settings_snapshot()


class SettingsRevertRequest(BaseModel):
    """Undo what one answer changed: the settings before it and after it.
    Only the items that differ between the two are put back."""
    before: dict
    after: dict


def _flat_names(model: dict | None) -> dict:
    return {f"{table}:{key}": name for table, names in (model or {}).items() for key, name in (names or {}).items()}


@app.post("/api/settings/revert")
async def revert_settings(request: SettingsRevertRequest):
    """Put back what an answer changed — only if each of those settings is
    still as the answer left it; otherwise nothing changes (409), so a later
    change made by hand is never overwritten."""
    before, after = request.before or {}, request.after or {}
    with _STATE_LOCK:
        if app_data.get("net_loaded") is None:
            raise HTTPException(status_code=503, detail="No network loaded yet.")
        now = _settings_snapshot()
        changed_since, reverted = [], []

        new_pf = now["load_power_factor"]
        if before.get("load_power_factor") != after.get("load_power_factor") \
                and now["load_power_factor"] != before.get("load_power_factor"):    # not already back
            if now["load_power_factor"] != after.get("load_power_factor"):
                changed_since.append("the load power factor")
            else:
                new_pf = before.get("load_power_factor")
                reverted.append("load power factor")

        units_now = now["unit_names_now"]

        def revert_map(key: str, what: str, flat=lambda m: dict(m or {}),
                       shown=lambda item: units_now.get(item, item)) -> dict:
            b, a, cur = flat(before.get(key)), flat(after.get(key)), flat(now[key])
            for item in sorted(set(b) | set(a)):
                if b.get(item) == a.get(item) or cur.get(item) == b.get(item):    # unchanged, or already back
                    continue
                if cur.get(item) != a.get(item):
                    changed_since.append(f"{what} {shown(item)}")
                    continue
                if b.get(item) is None:
                    cur.pop(item, None)
                else:
                    cur[item] = b[item]
                reverted.append(f"{what} {shown(item)}")
            return cur

        new_gm = revert_map("generator_model", "the generator model of")
        new_costs = revert_map("unit_costs", "the costs of")
        new_names_flat = revert_map("element_names", "the name of", flat=_flat_names,
                                    shown=lambda item: item.replace(":", " "))
        if changed_since:
            raise HTTPException(status_code=409, detail=(
                "Not undone: changed again since — " + ", ".join(changed_since)
                + ". Change it in the System tab instead."))
        if not reverted:
            return {"reverted": [], "settings": now, "proposals_dropped": []}

        loaded = app_data["net_loaded"]
        old = {"pf": app_data.get("load_power_factor"), "gm": app_data.get("generator_model"),
               "costs": app_data.get("unit_costs"), "names": app_data.get("element_names")}
        try:
            # Validated as if entered by hand, then applied together.
            model = gm.merge({}, gm.normalise(loaded, [{"unit": u, **d} for u, d in new_gm.items()])) \
                if new_gm else {}
            costs = uc.merge({}, uc.normalise(loaded, [{"unit": u, **d} for u, d in new_costs.items()],
                                              variable=_variable_units(loaded))) \
                if new_costs else {}
            current_names = _flat_names(app_data.get("element_names"))
            renames = [{"element_type": k.split(":")[0], "element": int(k.split(":")[1]),
                        "name": new_names_flat.get(k) or ""}
                       for k in sorted(set(current_names) | set(new_names_flat))
                       if current_names.get(k) != new_names_flat.get(k)]
            names = (naming.normalise(_net_for(None), renames, app_data.get("element_names") or {})
                     if renames else (app_data.get("element_names") or {}))
            app_data["load_power_factor"] = new_pf
            app_data["unit_costs"] = costs
            dropped = _apply_generator_model(model, names)
        except (gm.ModelError, uc.CostError, naming.RenameError) as exc:
            app_data.update({"load_power_factor": old["pf"], "unit_costs": old["costs"]})
            _apply_generator_model(old["gm"] or {}, old["names"] or {})
            raise HTTPException(status_code=400, detail=f"Could not undo: {exc}")
        _save_assumptions()
        return {"reverted": reverted, "settings": _settings_snapshot(), "proposals_dropped": dropped}


class DataSeriesRequest(BaseModel):
    """What the data viewer asks for: one dataset, system totals, and the
    substations named in `substations` (none by default)."""
    data_source: str = "measurements"
    substations: list[str] = []
    max_points: int = 2000


@app.post("/api/data/series")
@_off_event_loop
async def data_series(request: DataSeriesRequest):
    """The loaded measurement or forecast series, for the UI's data viewer.

    Raw data as it was loaded — consumption and production per substation, no
    power flow. Long series are thinned to about `max_points` evenly spaced
    ticks (a year of 15-minute data is ~35k), and the response says so.
    """
    timestamps, dataset, label = _window_dataset(request.data_source)
    if not timestamps:
        return {"data_source": label, "timestamps": [], "n_total": 0, "available_substations": [],
                "totals": {"consumption": [], "production": []}, "substations": {}}
    stride = max(1, -(-len(timestamps) // max(1, int(request.max_points))))
    picked = timestamps[::stride]
    wanted = set(request.substations or [])
    totals_c, totals_p, totals_qc, totals_qp = [], [], [], []
    per: dict = {name: {"consumption": [], "production": [], "consumption_q": [], "production_q": []}
                 for name in wanted}
    available: set = set()
    for ts in picked:
        df = prepare_measurement_df(dataset[ts])
        totals_c.append(round(float(df["consumption"].sum()), 4))
        totals_p.append(round(float(df["production"].sum()), 4))
        for col, acc in (("consumption_q", totals_qc), ("production_q", totals_qp)):
            if col in df.columns:
                v = df[col].sum(min_count=1)
                acc.append(None if pd.isna(v) else round(float(v), 4))
        by_name = df.set_index("substation_name")
        available.update(str(n) for n in by_name.index)
        for name in wanted:
            row = by_name.loc[name] if name in by_name.index else None
            if isinstance(row, pd.DataFrame):  # a name listed twice: its total
                row = row.sum(numeric_only=True)
            per[name]["consumption"].append(None if row is None else round(float(row["consumption"]), 4))
            per[name]["production"].append(None if row is None else round(float(row["production"]), 4))
            for col in ("consumption_q", "production_q"):
                v = None if row is None or col not in row.index else row[col]
                per[name][col].append(None if v is None or pd.isna(v) else round(float(v), 4))
    source = app_data.get("measurements_source" if label == "measurements" else "forecasts_source")
    return {
        "data_source": label,
        "source": source,
        "timestamps": picked,
        "n_total": len(timestamps),
        "stride": stride,
        "available_substations": sorted(available),
        # {name the data are filed under: the bus's name now} for renamed buses.
        "renamed": _renamed_measurement_rows(),
        "totals": {"consumption": totals_c, "production": totals_p,
                   **({"consumption_q": totals_qc} if totals_qc else {}),
                   **({"production_q": totals_qp} if totals_qp else {})},
        "substations": per,
        "reactive_measured": dq.has_reactive(dataset),
        # The network's own values, drawn as a reference beside the series.
        "nominal": _nominal_for_series(wanted),
    }


def _nominal_for_series(wanted: set) -> dict | None:
    """The nominal point in the data viewer's shape: totals and the wanted
    substations. None when the loaded network has no usable nominal point."""
    if not nom.usable(app_data.get("nominal"))[0]:
        return None
    df = _nominal_measurements().groupby("substation_name")[["consumption", "production"]].sum()
    return {
        "totals": {"consumption": round(float(df["consumption"].sum()), 4),
                   "production": round(float(df["production"].sum()), 4)},
        "substations": {name: {"consumption": round(float(df.at[name, "consumption"]), 4),
                               "production": round(float(df.at[name, "production"]), 4)}
                        for name in wanted if name in df.index},
    }


class SyntheticPreviewRequest(BaseModel):
    """Settings to preview: the ones to change; the rest stay as they are now."""
    settings: dict = {}
    max_points: int = 700


class SyntheticRequest(SyntheticPreviewRequest):
    """Generate the synthetic data again. `reset`: with the settings the
    network loads with; `replace`: confirms replacing uploaded data."""
    reset: bool = False
    replace: bool = False


def _thin(timestamps: list, *series: list, max_points: int) -> tuple:
    stride = max(1, -(-len(timestamps) // max(1, int(max_points))))
    return (stride, timestamps[::stride], *(s[::stride] for s in series))


@app.get("/api/data/synthetic")
@_off_event_loop
async def synthetic_data():
    """How the synthetic data are generated: the settings in use, those the
    network loads with, the choices, and units drawn with a shape their
    declared source no longer has."""
    return _synthetic_payload()


@app.post("/api/data/synthetic/preview")
@_off_event_loop
async def synthetic_preview(request: SyntheticPreviewRequest):
    """The system totals the settings would give (nothing changes), beside the data in use."""
    syn = app_data.get("synthetic")
    if not syn or app_data.get("net") is None:
        raise HTTPException(status_code=409, detail="No network with synthetic data is loaded.")
    try:
        settings = synth.normalise_settings(request.settings, syn["settings"])
    except synth.SettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    new = synth.preview(syn["basis"], settings, _current_unit_shapes(), _current_load_shapes())
    stride, ts, cons, prod = _thin(new["timestamps"], new["consumption"], new["production"],
                                   max_points=request.max_points)
    by_shape = {shape: series[::stride] for shape, series in new["production_by_shape"].items()}
    current = {}
    measured, ticks = app_data.get("measurements") or {}, app_data.get("timestamps") or []
    if ticks:
        _, picked = _thin(ticks, max_points=request.max_points)
        frames = [prepare_measurement_df(measured[t]) for t in picked]
        current = {"timestamps": picked, "source": app_data.get("measurements_source", "synthetic"),
                   "consumption": [round(float(f["consumption"].sum()), 4) for f in frames],
                   "production": [round(float(f["production"].sum()), 4) for f in frames]}
    return {"settings": settings, "summary": synth.describe(settings), "n_ticks": len(new["timestamps"]),
            "stride": stride, "timestamps": ts, "consumption": cons, "production": prod,
            "production_by_shape": by_shape,
            "peaks": {"consumption": max(new["consumption"], default=0.0),
                      "production": max(new["production"], default=0.0)},
            "current": current}


@app.post("/api/data/synthetic")
@_off_event_loop
async def synthetic_generate(request: SyntheticRequest):
    """Generate the measurements and the forecast again, with the settings
    given (or, `reset`, those the network loads with) and the units' shapes as
    their sources are now. Kept for this network across restarts. Uploaded
    data are replaced only with `replace`. (`_off_event_loop` holds the state
    lock: no study runs meanwhile.)"""
    syn = app_data.get("synthetic")
    if not syn or app_data.get("net") is None:
        raise HTTPException(status_code=409, detail="No network with synthetic data is loaded.")
    try:
        settings = syn["base"] if request.reset else synth.normalise_settings(request.settings, syn["settings"])
    except synth.SettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    origin = {"uploaded": "uploaded", "demo": "the demo's own"}
    theirs = [f"the {what} in use ({origin[app_data.get(key)]})"
              for what, key in (("measurements", "measurements_source"), ("forecast", "forecasts_source"))
              if app_data.get(key) in origin]
    if theirs and not request.replace:
        return {"status": "confirm_required",
                "message": f"This replaces {' and '.join(theirs)} with synthetic data. Upload them again to go back."}
    _apply_synthetic(settings, persist=True)
    _save_assumptions()
    ts = app_data["timestamps"]
    return {"status": "success", "n_timestamps": len(ts), "first_timestamp": ts[0], "last_timestamp": ts[-1],
            "clock": ts[app_data["current_index"]], "n_forecast_timestamps": len(app_data["forecast_timestamps"]),
            **_synthetic_payload()}


@app.post("/api/time/advance")
@_off_event_loop
async def advance_time(request: AdvanceTimeRequest = AdvanceTimeRequest()):
    """Advance the simulation clock by one tick (typically 15 minutes).

    If ``request.target_timestamp`` is provided, jump directly to that
    timestamp instead of stepping forward. Prefix matching is supported.
    Otherwise bumps app_data["current_index"] by 1 unless we are already at
    the last available timestamp, in which case we return a ``finished``
    sentinel and leave the cursor in place.
    """
    timestamps = app_data["timestamps"]
    if request.target_timestamp is not None:
        ts = request.target_timestamp
        if ts in timestamps:
            idx = timestamps.index(ts)
        else:
            matches = [i for i, t in enumerate(timestamps) if t.startswith(ts)]
            if not matches:
                raise HTTPException(
                    status_code=404,
                    detail=f"Timestamp '{ts}' not found. Use get_current_timestamp to see the available range.",
                )
            idx = matches[0]
        app_data["current_index"] = idx
        return {"status": "success", "new_timestamp": timestamps[idx]}

    if app_data["current_index"] < len(timestamps) - 1:
        app_data["current_index"] += 1
        return {"status": "success", "new_timestamp": timestamps[app_data["current_index"]]}
    return {"status": "finished", "message": "No more timestamps"}


@app.post("/api/data/upload")
@_off_event_loop
async def upload_timeseries(
    file: UploadFile = File(...),
    kind: str = Form("measurements"),
    overwrite: bool = Form(False),
):
    """Replace either the measurement or the forecast timeseries with a CSV.

    ``kind`` selects the target dataset:
      - ``"measurements"`` (default) → historical actuals that drive the
        simulation clock. Replaces ``app_data["measurements"]`` /
        ``["timestamps"]``, resets ``current_index`` to 0, and applies the
        first timestamp to the live network so RSA reflects the new data.
      - ``"forecasts"`` → read-only look-ahead series used by planning and
        rescheduling tools. Replaces ``app_data["forecasts"]`` /
        ``["forecast_timestamps"]`` only — the live network and the simulation
        clock are left untouched.

    Expected CSV format (long, comma-separated, UTF-8):

        timestamp,substation_name,production_mw,consumption_mw
        2022-01-01 00:00:00,Bus 1,2.5,1.2
        2022-01-01 00:00:00,Bus 2,0.0,3.4
        ...

    All four columns are required.  ``timestamp`` must be parseable by
    ``pandas.to_datetime``; any regular interval is accepted (15 min
    recommended).  ``substation_name`` must match the bus names used by
    the loaded pandapower network (fuzzy-matched by
    ``load_gen_assignment.match_substation``).
    """
    if app_data.get("net") is None:
        raise HTTPException(status_code=503, detail="Network not loaded yet — backend still starting up.")

    kind_norm = (kind or "measurements").strip().lower()
    if kind_norm in ("forecast", "forecasts"):
        kind_norm = "forecasts"
    elif kind_norm in ("measurement", "measurements"):
        kind_norm = "measurements"
    else:
        raise HTTPException(status_code=400, detail=f"Unknown kind {kind!r}. Use 'measurements' or 'forecasts'.")

    # Overwrite guard: if a *user-uploaded* dataset of this kind is already loaded,
    # ask for confirmation before replacing it. Synthetic (auto-generated) data is
    # treated as a placeholder and replaced without prompting.
    if not overwrite:
        src_key = "measurements_source" if kind_norm == "measurements" else "forecasts_source"
        ts_key = "timestamps" if kind_norm == "measurements" else "forecast_timestamps"
        existing_ts = app_data.get(ts_key) or []
        if app_data.get(src_key) == "uploaded" and existing_ts:
            return {
                "status": "confirm_required",
                "kind": kind_norm,
                "message": (
                    f"{kind_norm.capitalize()} data is already loaded from a previous upload "
                    f"({len(existing_ts)} timestamps, {existing_ts[0]} → {existing_ts[-1]}). "
                    f"Uploading will replace it."
                ),
                "existing": {
                    "n_timestamps": len(existing_ts),
                    "first_timestamp": existing_ts[0],
                    "last_timestamp": existing_ts[-1],
                },
            }

    content = await file.read()
    _check_upload_size(content, "The uploaded file")
    # Parsed before anything is written: a file that fails to parse must not
    # replace the one the next restart would load.
    try:
        new_measurements, new_timestamps = _parse_timeseries_csv(content, kind_norm)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}")
    stored_path = _persist_uploaded_bytes(
        DATA_FILES_DIR,
        file.filename,
        content,
        f"uploaded_{kind_norm}",
        ".csv",
    )

    # --- Forecast path: store as read-only look-ahead; never touch live net/clock.
    if kind_norm == "forecasts":
        app_data["forecasts"] = new_measurements
        app_data["forecast_timestamps"] = new_timestamps
        app_data["forecasts_source"] = "uploaded"
        _write_forecast_sentinel(stored_path, source="uploaded")
        return {
            "status": "success",
            "kind": "forecasts",
            "n_timestamps": len(new_timestamps),
            "first_timestamp": new_timestamps[0],
            "last_timestamp": new_timestamps[-1],
            "unmatched_buses": [],
            "stored_path": stored_path,
            "quality": _data_quality("forecasts"),
        }

    # --- Measurement path: drives the simulation clock.
    app_data["measurements"] = new_measurements
    app_data["timestamps"] = new_timestamps
    app_data["current_index"] = 0
    app_data["measurements_source"] = "uploaded"

    # Measurements upload should not imply forecast availability. If the current
    # forecast is only synthetic placeholder data, clear it.
    if app_data.get("forecasts_source") == "synthetic":
        app_data["forecasts"] = {}
        app_data["forecast_timestamps"] = []
        app_data["forecasts_source"] = "none"
        try:
            if os.path.isfile(_LAST_FORECAST_SENTINEL):
                with open(_LAST_FORECAST_SENTINEL, encoding="utf-8") as fh:
                    _fc = json.load(fh)
                if _fc.get("source") == "synthetic":
                    os.remove(_LAST_FORECAST_SENTINEL)
                    print(f"[upload] Cleared synthetic forecast sentinel: {_LAST_FORECAST_SENTINEL}")
        except Exception as exc:
            print(f"[upload] WARNING: Could not clear synthetic forecast sentinel: {exc}")

    # Apply first timestamp to the live network so RSA calls reflect new data.
    try:
        initial_meas = prepare_measurement_df(app_data["measurements"][new_timestamps[0]])
        net = app_data["net"]
        net, unmatched_loads = lg.assign_load_values_from_measurements(net, initial_meas, substations)
        net, unmatched_gens = lg.assign_generators_values_from_measurements(net, initial_meas, substations)
        app_data["net"] = net
    except Exception as exc:
        # Data loaded but network assignment failed — warn but don't block.
        return {
            "status": "partial",
            "kind": "measurements",
            "warning": f"Data loaded but network assignment failed: {exc}",
            "n_timestamps": len(new_timestamps),
            "first_timestamp": new_timestamps[0],
            "last_timestamp": new_timestamps[-1],
            "stored_path": stored_path,
        }

    unmatched = sorted(set(unmatched_loads) | set(unmatched_gens))
    _write_timeseries_sentinel(stored_path, source="uploaded")
    app_data["scenario"] = "resume"
    _save_scenario("resume")
    return {
        "status": "success",
        "kind": "measurements",
        "n_timestamps": len(new_timestamps),
        "first_timestamp": new_timestamps[0],
        "last_timestamp": new_timestamps[-1],
        "unmatched_buses": unmatched,
        "stored_path": stored_path,
        "quality": _data_quality("measurements"),
    }


@app.post("/api/network/upload")
@_off_event_loop
async def upload_network(
    file: UploadFile = File(...),
    convert_gen_to_sgen: bool = Form(True),
    tap_policy: str = Form("current"),
):
    """Replace the in-memory pandapower network with an uploaded one.

    Accepts MATPOWER (.m), pandapower JSON or Excel, UCTE (.uct) and CGMES (.zip) files,
    runs a base-case power flow to initialise the operating point, and
    generates a synthetic 7-day, 15-minute measurement and forecast series
    from the network's base-case load and generation, so every study works
    immediately. A network that brings its own units keeps them at every tick
    (`network_loader.keep_own_units`).

    The admittance database (``db_full``) is rebuilt from the uploaded network;
    contingency optimisation needs no per-outage database (the outaged branch
    is left out of it).

    Returns
    -------
    dict
        ``status``, ``n_buses``, ``n_lines``, ``n_trafos``,
        ``first_timestamp``, ``bus_names`` (first 30), ``note``.
    """
    content = await file.read()
    _check_upload_size(content, "The uploaded file")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    ext = os.path.splitext(file.filename or "")[1].lower()
    _SUPPORTED_EXTS = {".m", ".json", ".xlsx", ".uct", ".zip"}
    if ext not in _SUPPORTED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{ext}'. Accepted: .m  .json  .xlsx  .uct  .zip (CGMES)",
        )

    # The converters read from a path, so the upload is parsed from a
    # temporary copy and kept only once it has parsed. Writing it to its final
    # name first meant a broken upload with the active network's filename
    # overwrote that network on disk even though the request returned 400.
    import tempfile
    with tempfile.TemporaryDirectory() as scratch:
        probe_path = os.path.join(scratch, f"upload{ext}")
        with open(probe_path, "wb") as fh:
            fh.write(content)
        try:
            if ext == ".m":
                net = nl.read_matpower(probe_path)
            elif ext == ".json":
                net = pp.from_json(probe_path)
            elif ext == ".xlsx":
                net = pp.from_excel(probe_path)
            elif ext == ".uct":
                from pandapower.converter.ucte.from_ucte import from_ucte
                net = from_ucte(probe_path)
            elif ext == ".zip":
                net = nl.read_cgmes(probe_path)
        except nl.CgmesError as exc:
            raise HTTPException(status_code=400, detail=f"Could not use this CGMES model: {exc}")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not parse {ext} file: {exc}")
    stored_path = _persist_uploaded_bytes(
        SYSTEMS_DIR,
        file.filename,
        content,
        "uploaded_system",
        ext,
    )

    try:
        tap_policy_norm = _normalize_tap_policy(tap_policy)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    _apply_tap_policy(net, tap_policy_norm, context="upload")

    # Optionally convert net.gen (PV-bus) → net.sgen for OPF/flexibility tools.
    gen_conversion_note = ""
    nl.keep_own_units(net)
    # A CGMES model states each machine's control (RegulatingControl): its
    # synchronous machines keep it, as loaded. Turned into static generators
    # they lost their voltage control (a 118-bus model no longer converged)
    # and their stated type.
    if ext == ".zip" and len(net.gen) and convert_gen_to_sgen:
        convert_gen_to_sgen = False
        gen_conversion_note = (f" The model's {len(net.gen)} synchronous machine(s) keep the control it states "
                               "(no conversion to static generators).")
    if convert_gen_to_sgen and len(net.gen) > 0:
        net, created_names, kept_condensers = nl.gen_to_sgen(net)
        if created_names or kept_condensers:
            parts = []
            if created_names:
                parts.append(
                    f"{len(created_names)} generator(s) converted to controllable sgen "
                    f"(participate in OPF/flexibility dispatch): "
                    + ", ".join(created_names) + "."
                )
            if kept_condensers:
                parts.append(
                    f"{len(kept_condensers)} synchronous condenser(s) kept as PV buses "
                    f"(provide reactive power for voltage regulation, no real-power dispatch): "
                    + ", ".join(kept_condensers) + "."
                )
            gen_conversion_note = " " + " ".join(parts)
            print(f"[upload] gen→sgen conversion: {created_names}, kept condensers: {kept_condensers}")

    # Run NR power flow to initialise operating point (non-fatal if it fails).
    try:
        pp.runpp(net, algorithm="nr", calculate_voltage_angles=True)
    except Exception:
        pass

    # bus_name_map for the response; handles empty strings from MATPOWER networks.
    bus_name_map = {
        int(idx): (str(row["name"]).strip()
                   if "name" in net.bus.columns and pd.notna(row["name"]) and str(row["name"]).strip()
                   else f"Bus_{idx}")
        for idx, row in net.bus.iterrows()
    }

    # Build synthetic multi-timestamp measurement series (7 days, 15-min resolution).
    print(f"[upload] Generating synthetic timeseries ({len(net.load)} load buses, {len(net.sgen)} sgens, {len(net.gen)} gens remaining)...")
    shapes = _unit_shapes(net, {})
    # With a synthetic forecast: the last 2 measured days with a day-ahead-sized
    # error (so forecast and measured can be compared) and the 7 days after
    # (an independent realisation). Measurements are the historical actuals
    # that drive the simulation clock; forecasts are read-only, for planning.
    timestamps, measurements, forecast_timestamps, forecasts = _start_synthetic(net, _synthetic_defaults(), shapes,
                                                                                load_shapes=_load_shapes(net, {}))
    print(f"[upload] Timeseries ready: {len(timestamps)} timestamps from {timestamps[0]} to {timestamps[-1]}.")
    print(f"[upload] Forecast ready: {len(forecast_timestamps)} timestamps from "
          f"{forecast_timestamps[0]} to {forecast_timestamps[-1]}.")

    # Replace global app_data atomically.
    net_name = os.path.splitext(file.filename)[0] if file.filename else "Uploaded Network"
    app_data["nominal"] = nom.snapshot(net)
    app_data["net"] = net
    app_data["measurements"] = measurements
    app_data["timestamps"] = timestamps
    app_data["current_index"] = 0
    app_data["forecasts"] = forecasts
    app_data["forecast_timestamps"] = forecast_timestamps
    app_data["measurements_source"] = "synthetic"
    app_data["forecasts_source"] = "synthetic"
    app_data["db_full"] = None
    app_data["admittance_source"] = "generated"
    _discard_proposals()
    # A new network starts from its own saved assumptions and proposals, if it
    # has been loaded before (each network keeps its own entry), else defaults.
    app_data["load_power_factor"] = None
    app_data["scenario"] = "resume"
    _save_scenario("resume")
    # Derive the ext_grid active power cap from the .m file (Pmax of the slack-bus
    # generator).  Fall back to 999 (effectively uncapped) if the column is absent.
    _ext_pmax = None
    if 'max_p_mw' in net.ext_grid.columns:
        _vals = net.ext_grid['max_p_mw'].dropna()
        if len(_vals) > 0 and float(_vals.max()) > 0:
            _ext_pmax = float(_vals.max())
    _slack_cap = _ext_pmax if _ext_pmax is not None else 999.0

    _vm_lower, _vm_upper = _extract_vm_limits(net)
    print(f"[upload] Voltage limits from network: vm_lower={_vm_lower}, vm_upper={_vm_upper}")

    app_data["slack_max_mw"] = _slack_cap
    app_data["default_vm_lower"] = _vm_lower
    app_data["default_vm_upper"] = _vm_upper
    app_data["grid_profile"] = {
        "name": net_name,
        "profile_name": "uploaded_system",
        "source": ext.lstrip("."),
        "tap_policy": tap_policy_norm,
        "measurement_source": "synthetic",
        "vm_lower": _vm_lower,
        "vm_upper": _vm_upper,
        "max_loading_pct": 100.0,
        "slack_max_mw": _slack_cap,
        "slack_name": "External Grid",
        "grid_type": "transmission",
        "description": (
            f"Uploaded MATPOWER network: {file.filename}. "
            f"{len(net.bus)} buses, {len(net.line)} lines, {len(net.trafo)} trafos. "
            "Synthetic 7-day 15-min measurement + forecast series generated on upload."
        ),
        "voltage_level_kv": 0.0,
        "load_scaling_max": 4.0,
    }

    substations.clear()
    substations.extend(get_substation_names(net))
    print(f"[upload] Substation list ({len(substations)} entries): {substations}")
    PG_MAX_DATA.clear()
    PG_MAX_DATA.update(get_pg_max_data(net))
    print(f"[upload] PG_MAX_DATA populated ({len(PG_MAX_DATA)} generators): {PG_MAX_DATA}")
    _remember_loaded(net, stored_path if ext == ".zip" else None)

    # Build admittance databases on-the-fly (required for OPF / RSA / N-1)
    print(f"[upload] Building admittance databases ({len(net.line)} lines, {len(net.trafo)} trafos)...")
    t0 = time.perf_counter()
    ybus_note = ""
    try:
        app_data["db_full"] = nl.build_ybus_full(net)
        app_data["admittance_source"] = "generated"
        print(f"[upload] Admittance database built in {time.perf_counter() - t0:.1f}s.")
    except Exception as _ybus_exc:
        print(f"[upload] WARNING: Ybus build failed: {_ybus_exc} — OPF disabled.")
        app_data["admittance_source"] = "generated"
        ybus_note = f" Admittance build failed ({_ybus_exc}); OPF unavailable."

    bus_names = [bus_name_map[i] for i in sorted(bus_name_map.keys())]
    # Separate buses that have loads/gens from pure transit buses so the guide
    # can highlight the ones the user actually needs in their CSV.
    load_buses = set(int(r["bus"]) for _, r in net.load.iterrows())
    gen_buses  = set(int(r["bus"]) for _, r in net.sgen.iterrows()) | \
                 set(int(r["bus"]) for _, r in net.gen.iterrows())
    active_bus_ids = load_buses | gen_buses
    active_bus_names = [bus_name_map[i] for i in sorted(active_bus_ids) if i in bus_name_map]

    # Persist the generated synthetic series to data_files and point the timeseries
    # + forecast sentinels at them (source="synthetic"). This supersedes any
    # previously uploaded CSVs (which referenced the old network's buses) and makes
    # the generated data the dataset restored on the next restart — same model as a
    # user upload, just auto-generated.
    try:
        meas_path = _persist_generated_series(measurements, timestamps, "measurements")
        _write_timeseries_sentinel(meas_path, source="synthetic")
        fc_path = _persist_generated_series(forecasts, forecast_timestamps, "forecast")
        _write_forecast_sentinel(fc_path, source="synthetic")
    except Exception as exc:
        print(f"[upload] WARNING: Could not persist generated series: {exc}")

    # Persist sentinel so this network is restored automatically on next restart.
    _write_upload_sentinel(stored_path, app_data["grid_profile"], convert_gen_to_sgen, tap_policy_norm)

    return {
        "status": "ok",
        "n_buses": len(net.bus),
        "n_lines": len(net.line),
        "n_trafos": len(net.trafo),
        "n_timestamps": len(timestamps),
        "first_timestamp": timestamps[0],
        "n_forecast_timestamps": len(forecast_timestamps),
        "forecast_first_timestamp": forecast_timestamps[0],
        "forecast_last_timestamp": forecast_timestamps[-1],
        "bus_names": bus_names,
        "active_bus_names": active_bus_names,
        "stored_path": stored_path,
        "note": f"Network loaded.{gen_conversion_note}{ybus_note}"
                + "".join(" " + n for n in (net.get("_import_notes") or [])),
        "restored": {"proposals": _restore_proposals_after_upload()},
        "n_sgens": len(net.sgen),
        "n_gens_remaining": len(net.gen),
        "gen_conversion_applied": convert_gen_to_sgen and bool(gen_conversion_note),
        "tap_policy_applied": tap_policy_norm,
    }


@app.post("/api/network/upload_advanced_admittance")
@_off_event_loop
async def upload_advanced_admittance(
    core_file: UploadFile = File(...),
    meta_file: UploadFile = File(...),
    overwrite: bool = Form(False),
):
    """Upload advanced OPF admittance data (2 CSV files).

    This endpoint is network-scoped and **does not upload timeseries**.
    It only replaces the optimizer admittance databases consumed by OPF-related
    endpoints (flexibility, contingency optimize, KPI evaluate/forecast).

    Required files:
      1) core_file: outage_scope/outage_index/section/from_bus/to_bus/tap/value
      2) meta_file: outage_scope/outage_index/meta_type/from_bus/to_bus/trafo_index/tap/value
    """
    if app_data.get("net") is None:
        raise HTTPException(status_code=503, detail="Network not loaded yet — upload a network first.")

    if not overwrite and app_data.get("admittance_source") == "uploaded_csv":
        return {
            "status": "confirm_required",
            "message": "Advanced admittance data is already uploaded. Uploading again will replace it.",
        }

    core_content = await core_file.read()
    meta_content = await meta_file.read()
    _check_upload_size(core_content, "The admittance core file")
    _check_upload_size(meta_content, "The admittance metadata file")
    if not core_content or not meta_content:
        raise HTTPException(status_code=400, detail="Both core_file and meta_file must be non-empty CSV files.")

    try:
        db_full, db_n1_line, db_n1_trafo, summary = _parse_upload_admittance_csvs(
            core_content,
            meta_content,
            app_data["net"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse advanced admittance CSVs: {exc}")

    # Reject data built for a different network version *before* installing it —
    # a mismatched upload would otherwise silently corrupt every OPF endpoint.
    _validate_uploaded_admittance(db_full, app_data["net"])

    # Persist uploaded CSVs for traceability/reuse.
    core_path = _persist_uploaded_bytes(DATA_FILES_DIR, core_file.filename, core_content, "uploaded_admittance_core", ".csv")
    meta_path = _persist_uploaded_bytes(DATA_FILES_DIR, meta_file.filename, meta_content, "uploaded_admittance_meta", ".csv")

    # Per-outage entries are accepted for compatibility but not used: an
    # outage is the full database without the outaged branch.
    app_data["db_full"] = db_full
    app_data["_proposal_cache"] = {}
    app_data["admittance_source"] = "uploaded_csv"

    return {
        "status": "success",
        "admittance_source": "uploaded_csv",
        "summary": summary,
        "stored_paths": {
            "core_file": core_path,
            "meta_file": meta_path,
        },
        "note": (
            "Advanced admittance uploaded. This only affects OPF-related endpoints; "
            "RSA and contingency simulation continue to use power-flow calculations from the loaded network. "
            + (f"The {len(db_n1_line) + len(db_n1_trafo)} per-outage entries are not needed and not "
               "used: contingency optimisation leaves the outaged branch out of the full database."
               if (db_n1_line or db_n1_trafo) else "")
        ),
    }


@app.post("/api/network/reset_active")
@_off_event_loop
async def reset_active_network(request: ResetActiveNetworkRequest = ResetActiveNetworkRequest()):
    """Reload active in-memory state from a YAML profile without restarting the backend."""
    profile_name = (request.profile_name or DEFAULT_GRID_PROFILE).strip().lower()
    if not profile_name:
        profile_name = DEFAULT_GRID_PROFILE

    # The reset used to reload the profile and then re-apply the previous
    # network's saved measurements and forecasts — none of whose names match,
    # so every tick silently fell back to the same static load — and left the
    # upload record in place, so the next restart loaded the old network again.
    # Only the records go; the uploaded files themselves stay on disk.
    for record in (_LAST_UPLOAD_SENTINEL, _LAST_TIMESERIES_SENTINEL, _LAST_FORECAST_SENTINEL, _SCENARIO_FILE):
        try:
            os.remove(record)
        except FileNotFoundError:
            pass

    try:
        _lifespan_generic(profile_name, BACKEND_DIR)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to reset active network: {exc}")
    _forget_saved_proposals()
    _forget_saved_assumptions()
    app_data["scenario"] = scn.demo_for_profile(profile_name)

    net = app_data.get("net")
    if net is None:
        raise HTTPException(
            status_code=500,
            detail="Reset endpoint ran but no active network is loaded.",
        )

    ts = app_data.get("timestamps") or []
    fc = app_data.get("forecast_timestamps") or []
    return {
        "status": "success",
        "profile_name": profile_name,
        "n_buses": len(net.bus),
        "n_lines": len(net.line),
        "n_trafos": len(net.trafo),
        "n_timestamps": len(ts),
        "first_timestamp": ts[0] if ts else None,
        "n_forecast_timestamps": len(fc),
        "forecast_first_timestamp": fc[0] if fc else None,
        "forecast_last_timestamp": fc[-1] if fc else None,
        "admittance_source": app_data.get("admittance_source", "generated"),
    }


@app.post("/api/network/snapshot")
@_off_event_loop
async def network_snapshot(request: _TimeseriesRequest = _TimeseriesRequest()):
    """Return the network state at a timestamp.

    Loads and generator set-points come from the measurement-assigned tables.
    Reactive output of voltage-controlled units, the external grid's exchange
    and the losses are results of a power flow, so one is run; they used to be
    reported as 0.0 without it — the agent then told an operator that
    condensers holding their bus voltages produced no reactive power. If the
    power flow does not converge, those fields are None and say so.
    Honors ``data_source`` / ``timestamp`` (defaults to the live measurement clock).
    """
    current_ts = _resolve_tick(request.data_source, request.timestamp)
    meas_df = prepare_measurement_df(_lookup_measurement_df(current_ts, request.data_source))

    net_copy = copy.deepcopy(_net_for(request))
    net_copy, _ = _assign_tick(net_copy, meas_df, current_ts, _dataset_of(request))
    pg_max = _pg_max_for(request, net_copy)
    try:
        pp.runpp(net_copy)
        solved = bool(net_copy.converged)
    except Exception:  # noqa: BLE001 — reported as unknown below
        solved = False

    if not net_copy.ext_grid.empty and "name" in net_copy.ext_grid.columns:
        _raw = net_copy.ext_grid["name"].iloc[0]
        slack_name = str(_raw).strip() if _raw and str(_raw).strip() else "Slack"
    else:
        slack_name = "Slack"

    # --- Generators: read from assigned p_mw / q_mvar columns directly ---
    #
    # Each entry carries the bus it sits on as well as its own name. A unit is
    # named after its substation while a bus is named with its voltage level
    # ("Oscar" against "Oscar A"), so a caller given only the name has
    # to guess which bus is meant — and on this network three units have no
    # bus of the same name at all. The bus is known here; reporting it removes
    # the guess.
    generators = []
    if not net_copy.sgen.empty:
        key_col = "substation_name" if "substation_name" in net_copy.sgen.columns else "name"
        for _, row in net_copy.sgen.iterrows():
            bus_id = int(row["bus"])
            name = str(row.get(key_col) or "").strip() or f"Bus_{bus_id}"
            on = bool(row.get("in_service", True))
            generators.append({
                "name": name,
                "bus": _bus_display_name(net_copy, bus_id),
                "bus_index": bus_id,
                # A unit switched off injects nothing, whatever its measured share.
                "Pg_mw": (_safe_float(row["p_mw"]) or 0.0) if on else 0.0,
                "Qg_mvar": (_safe_float(row.get("q_mvar") or 0.0) or 0.0) if on else 0.0,
                "Pg_max_mw": _safe_float(pg_max[name]) if name in pg_max else None,
                "Pg_min_mw": 0.0,
                **({} if on else {"in_service": False}),
            })
    if not net_copy.gen.empty:
        for gen_idx, row in net_copy.gen.iterrows():
            bus_id = int(row.get("bus", 0))
            raw_name = row.get("name", None)
            name = str(raw_name).strip() if (raw_name and str(raw_name).strip()) else f"Gen_bus{bus_id}"
            on = bool(row.get("in_service", True))
            generators.append({
                "name": name,
                "bus": _bus_display_name(net_copy, bus_id),
                "bus_index": bus_id,
                "Pg_mw": (_safe_float(row["p_mw"]) or 0.0) if on else 0.0,
                **({} if on else {"in_service": False}),
                # Voltage-controlled: its Q is whatever holds the bus voltage.
                "Qg_mvar": (_safe_float(net_copy.res_gen.at[gen_idx, "q_mvar"]) if solved else None) if on else 0.0,
                "vm_setpoint_pu": _safe_float(row.get("vm_pu")),
                "Pg_max_mw": _safe_float(row.get("max_p_mw") or 0.0) or 0.0,
                "Pg_min_mw": _safe_float(row.get("min_p_mw") or 0.0) or 0.0,
            })

    # --- Loads: read from assigned p_mw / q_mvar columns directly ---
    loads = []
    for _, row in net_copy.load.iterrows():
        bus_id = int(row["bus"])
        bus_name = net_copy.bus.at[bus_id, "name"] if "name" in net_copy.bus.columns else ""
        label = str(bus_name).strip() if (bus_name and str(bus_name).strip()) else f"Bus_{bus_id}"
        on = bool(row.get("in_service", True))
        loads.append({
            "bus": label,
            # Bus names are not unique on every network — this one has four
            # buses sharing a name — so the index is reported alongside it.
            "bus_index": bus_id,
            "P_mw": (_safe_float(row["p_mw"]) or 0.0) if on else 0.0,
            "Q_mvar": (_safe_float(row.get("q_mvar") or 0.0) or 0.0) if on else 0.0,
            **({} if on else {"in_service": False}),
        })

    # --- External grid: from the power flow; without one, only the balance ---
    total_gen_mw = round(sum(g["Pg_mw"] for g in generators), 4)
    total_load_mw = round(sum(l["P_mw"] for l in loads), 4)
    if solved and not net_copy.res_ext_grid.empty:
        total_import_mw = round(float(net_copy.res_ext_grid["p_mw"].sum()), 4)
        ext_q = round(float(net_copy.res_ext_grid["q_mvar"].sum()), 4)
        losses = round(float(net_copy.res_line["pl_mw"].sum()
                             + (net_copy.res_trafo["pl_mw"].sum() if len(net_copy.trafo) else 0.0)), 4)
    else:
        # Load minus generation: an estimate that leaves out the losses.
        total_import_mw = round(total_load_mw - total_gen_mw, 4)
        ext_q = None
        losses = None
    ext_grid = {
        "name": slack_name,
        "P_import_mw": total_import_mw,
        "Q_mvar": ext_q,
    }

    return {
        "timestamp": current_ts,
        "data_source": _dataset_label(request),
        "generators": generators,
        "loads": loads,
        "ext_grid": ext_grid,
        "totals": {
            "total_generation_mw": total_gen_mw,
            "total_load_mw": total_load_mw,
            "net_import_mw": total_import_mw,
            # From the power flow; None (never an invented 0.0, which the
            # provenance check would treat as grounded) when it did not converge.
            "total_losses_mw": losses,
        },
        "power_flow_converged": solved,
        **({} if solved else {"note": "The power flow did not converge: reactive output of "
                                      "voltage-controlled units, the external grid's reactive "
                                      "exchange and the losses are unknown; import is load minus "
                                      "generation."}),
        **({"nominal": _nominal_relation(meas_df)} if current_ts == nom.NOMINAL else {}),
    }


def _nominal_relation(nominal_df: pd.DataFrame) -> dict:
    """At the nominal point: what it is, and how the loaded datasets relate to
    it — per substation, the nominal demand against the series' range."""
    out = {"meaning": "The network's own operating point as loaded (the case file's values, as the "
                      "twin models it) — the design point the synthetic data are built from. It has "
                      "no time.",
           "totals": nom.totals(_nominal_snapshot())}
    nominal = nominal_df.set_index("substation_name")
    for label in ("measurements", "forecasts"):
        timestamps, dataset, _ = _resolve_dataset(label) if (
            label == "measurements" or app_data.get("forecast_timestamps")) else ([], {}, label)
        if not timestamps:
            continue
        frames = [prepare_measurement_df(dataset[t])[["substation_name", "consumption", "production"]]
                  .assign(_t=t) for t in timestamps]
        series = pd.concat(frames, ignore_index=True)
        total = series.groupby("_t")[["consumption", "production"]].sum()
        nom_load = float(nominal["consumption"].sum())
        rows = []
        for sub, grp in series.groupby("substation_name"):
            if sub not in nominal.index:
                continue
            n_load = float(nominal.at[sub, "consumption"])
            c = grp["consumption"]
            rows.append({"substation": sub, "nominal_load_mw": round(n_load, 4),
                         "min_mw": round(float(c.min()), 4), "mean_mw": round(float(c.mean()), 4),
                         "max_mw": round(float(c.max()), 4),
                         "share_of_ticks_above_nominal": round(float((c > n_load + 1e-9).mean()), 4)})
        rows.sort(key=lambda r: -abs(r["max_mw"] - r["nominal_load_mw"]))
        out[label] = {
            "source": app_data.get(f"{label}_source"),
            "n_ticks": len(timestamps),
            "total_load_mw": {"nominal": round(nom_load, 4),
                              "min": round(float(total["consumption"].min()), 4),
                              "mean": round(float(total["consumption"].mean()), 4),
                              "max": round(float(total["consumption"].max()), 4)},
            "share_of_ticks_above_nominal_load": round(float((total["consumption"] > nom_load + 1e-9).mean()), 4),
            "by_substation": rows[:15],
        }
    return out


def _sgen_names(net) -> pd.Series:
    """Each static generator's name, as the OPF engine names it.

    `substation_name` exists only on networks whose measurements were matched
    to substations; MATPOWER and pandapower cases (the default profile among
    them) have just `name`, often empty. Indexing `substation_name` directly
    made contingency optimisation, and any `disabled_generators` request, fail
    with a KeyError on those networks. Same fallback as
    `flex_engine._sgen_name`, so the names the agent sees in a dispatch result
    are the names these endpoints match against.
    """
    col = "substation_name" if "substation_name" in net.sgen.columns else "name"

    def _name(idx):
        value = net.sgen.at[idx, col] if col in net.sgen.columns else None
        text = str(value).strip() if value is not None and not pd.isna(value) else ""
        return text or f"sgen_{idx}"

    return pd.Series({idx: _name(idx) for idx in net.sgen.index}, dtype=object)


def _drop_disabled_units(net, disabled: list) -> None:
    """Take the named units out of `net` (in place), by the names results use.

    Static generators and voltage-controlled units (`gen`) alike: a `gen`
    named here used to stay in the OPF. An unknown name is refused, as
    `hold_units` refuses one, instead of being ignored. Indices are kept, so
    an unnamed unit (`sgen_4`) keeps its name after another is dropped.
    """
    wanted = {str(n).strip().casefold() for n in disabled}
    names = {"sgen": _sgen_names(net),
             "gen": pd.Series({idx: gm.unit_name(net, "gen", idx) for idx in net.gen.index}, dtype=object)}
    known = {n.casefold() for series in names.values() for n in series}
    unknown = sorted(n for n in disabled if str(n).strip().casefold() not in known)
    if unknown:
        raise HTTPException(status_code=400, detail=(
            f"disabled_generators: there is no unit {', '.join(map(repr, unknown))}. Units: "
            f"{', '.join(sorted(n for series in names.values() for n in series))}."))
    for table, series in names.items():
        drop = [idx for idx, name in series.items() if name.casefold() in wanted]
        net[table] = net[table].drop(index=drop)


def _branch_labeller(net):
    """(bus, bus) → the branch's display name, as tables and N-1 results show it."""
    names = {}
    for idx, row in net.line.iterrows():
        names.setdefault(tuple(sorted((int(row.from_bus), int(row.to_bus)))), _line_display_name(net, idx))
    for idx, row in net.trafo.iterrows():
        names.setdefault(tuple(sorted((int(row.hv_bus), int(row.lv_bus)))), _trafo_display_name(net, idx))

    def label(i: int, j: int) -> str:
        return names.get(tuple(sorted((int(i), int(j)))), f"Bus_{i}–Bus_{j}")
    return label


def _with_last_resort(failed: dict, request, ts: str, model, net, net_base, held: dict | None,
                      caps_shown: dict | None, fixed: dict | None, cap: float | None,
                      outage: dict | None = None) -> dict:
    """A failed dispatch — no redispatch of the units clears the violations —
    with the remedies beyond redispatch: the options that also reduce load
    (demand response, then load relief; flex_options.last_resort) and single
    branches whose opening helps (checked by power flow). Asked for options,
    the answer is those options; otherwise the failure stays the answer and
    carries them as `last_resort`. `model`: a clone of the failed model."""
    if model is None or not hasattr(model, "LFlex") or getattr(request, "n1", None):
        return failed
    try:
        if cap is not None:
            _cap_exchange(model, cap, getattr(request, "slack_q_max_mvar", None), fixed)
        rescue = _flexibility_options(request, ts, model, net, net_base, cap if cap is not None else float(
            _physical_exchange_cap()), held, outage=outage, caps_shown=caps_shown,
            last_resort={"why": failed.get("message"), "restart": fe._restart,
                         "proved": (failed.get("no_dispatch_check") or {}).get("verdict") == rx.NO_DISPATCH})
        switching = _switching_remedies(net, None, request.opf_vm_lower, request.opf_vm_upper,
                                        _network_limits()["max_line_loading_pct"])
    except Exception:  # noqa: BLE001 — the failure is still the answer
        logging.getLogger(__name__).warning("Last resort failed.", exc_info=True)
        return failed
    if switching:
        rescue["switching"] = switching
    if getattr(request, "options", False) and rescue.get("status") == "options":
        return {**rescue, "redispatch_alone": {**rescue.get("redispatch_alone", {}), "status": failed.get("status"),
                                               **({"diagnosis": failed["infeasibility_diagnosis"]}
                                                  if failed.get("infeasibility_diagnosis") else {}),
                                               **({"no_dispatch_check": failed["no_dispatch_check"]}
                                                  if failed.get("no_dispatch_check") else {})}}
    failed["last_resort"] = {k: v for k, v in rescue.items() if k not in ("timestamp", "mode")}
    return failed


# The OPF returns no result when IPOPT itself raised (Fold 2): not a verdict
# on the grid. It used to surface as a bare 500 with no reason.
_SOLVER_RAISED = ("The optimisation solver (IPOPT) stopped with an error before returning any result, so "
                  "nothing is known about whether a dispatch exists; the backend log has the solver's message.")


# A dispatch IPOPT found only when restarted from the relaxation's solution.
_FOUND_BY_RELAXATION = ("IPOPT found no dispatch from the power flow; restarted from the solution of the convex "
                        "relaxation (relaxation.second_look), it found this one.")


def _second_look(model) -> dict:
    """`relaxation.second_look`, never fatal: a failed check leaves the
    failure as it was ("not proven")."""
    if model is None:
        return {"verdict": rx.NOT_PROVEN, "relaxation": None, "why": "no model", "model": None}
    try:
        return rx.second_look(model)
    except Exception as exc:  # noqa: BLE001
        logging.getLogger(__name__).warning("Relaxation check failed.", exc_info=True)
        return {"verdict": rx.NOT_PROVEN, "relaxation": None, "why": f"the check failed ({str(exc)[:120]})",
                "model": None}


def _with_proof(failed: dict, look: dict, scope: str = "") -> dict:
    """A failed result with what the relaxation proved (or not); a proof
    leads the message."""
    block = rx.proof_block(look, scope)
    failed["no_dispatch_check"] = block
    if block["verdict"] == rx.NO_DISPATCH:
        rest = failed.get("message", "")
        failed["message"] = block["meaning"] + " " + rest[:1].upper() + rest[1:]
    return failed


def _with_infeasibility_diagnosis(failed: dict, model, net=None) -> dict:
    """A failed OPF result, with the reason when one can be found.

    "Infeasible." alone left the operator — and the agent — to guess. See
    `flex_engine.diagnose_infeasible`: it re-solves with the grid-connection
    voltage free, then with branch limits lifted, and reports what that would
    take. The result stays a failure either way.
    """
    try:
        label = _branch_labeller(net) if net is not None else None
        diagnosis = fe.diagnose_infeasible(model, label) if model is not None else None
    except Exception:  # noqa: BLE001
        diagnosis = None
    if diagnosis:
        failed["infeasibility_diagnosis"] = diagnosis
        failed["message"] = diagnosis["explanation"]
    return failed


def _check_outage_element(element_type: str, element_index: int, net=None) -> None:
    """Refuse an outage of something that is not a line or transformer of
    this network, before any copy of it is touched.

    An unknown index used to be written with `.at[...]`, which silently
    *appended* a garbage row and then failed the power flow with a 500; an
    unknown type reached an unbound variable in contingency optimisation.
    """
    if element_type not in ("line", "trafo"):
        raise HTTPException(
            status_code=400,
            detail=f"element_type must be 'line' or 'trafo' for an outage; got {element_type!r}.",
        )
    net = _net_for() if net is None else net
    table = net.line if element_type == "line" else net.trafo
    if element_index not in table.index:
        valid = [int(i) for i in table.index]
        raise HTTPException(
            status_code=404,
            detail=f"No {element_type} with index {element_index}. Valid indices: "
                   f"{valid[:40]}{' …' if len(valid) > 40 else ''}. "
                   "Use locate_network_element to find an index by name.",
        )


_WORST_CASE_METRICS = frozenset(
    {"violations", "slack_import", "max_voltage", "min_voltage", "max_loading"})


def _dataset_label(request) -> str:
    """The dataset a result was computed from, normalised ("measurements" or
    "forecasts") so the agent's consistency check compares like with like."""
    return _resolve_dataset(request.data_source)[2]


def _thresholds_used(request) -> dict[str, float]:
    """The limits a result was judged against, echoed so the agent's
    consistency check can compare them across the tools of one turn."""
    return {
        "vm_upper_pu": request.vm_upper_pu,
        "vm_lower_pu": request.vm_lower_pu,
        "max_line_loading_pct": request.max_line_loading_pct,
        "max_trafo_loading_pct": request.max_trafo_loading_pct,
    }


# A value at its limit is judged with the RSA's own tolerance everywhere
# (rsa_engine.FLOAT_TOL, p.u. and %): a loading of 100.0000001 % is rounding,
# not a violation. The scans compared strictly, so one state could have a
# violation in a scan and none in the RSA.
_LIMIT_TOL = rs.FLOAT_TOL


def _effective_thresholds(request) -> tuple[float, float, float, float]:
    """(vm_lower, vm_upper, max_line_loading, max_trafo_loading) for a request.

    The request already holds the effective values — anything the caller did
    not send was filled with the network's limits when it was validated.
    """
    return (request.vm_lower_pu, request.vm_upper_pu,
            request.max_line_loading_pct, request.max_trafo_loading_pct)


def _voltage_controlled_buses(net) -> list[dict]:
    """Buses whose voltage a unit holds at a setpoint, and that unit's margin.

    In a power flow such a bus sits exactly at its setpoint whatever the load,
    so its distance to a voltage limit is not a margin: 0.942 p.u. on a
    0.94 floor read as "close to the limit" at every hour of the week. The
    margin is the unit's reactive headroom — how much more it can supply
    before it stops holding the voltage. The external grid holds its bus too,
    with no reactive limit in the model.
    """
    out = []
    if len(net.gen) and len(net.res_gen):
        for idx, row in net.gen.iterrows():
            if not bool(row.get("in_service", True)) or idx not in net.res_gen.index:
                continue
            q = _safe_float(net.res_gen.at[idx, "q_mvar"])
            q_max = _safe_float(row.get("max_q_mvar"))
            q_min = _safe_float(row.get("min_q_mvar"))
            bus = int(row["bus"])
            raw = row.get("name")
            out.append({
                "bus": _bus_display_name(net, bus), "bus_index": bus,
                "unit": str(raw).strip() if raw and str(raw).strip() else f"Gen_bus{bus}",
                "setpoint_pu": _safe_float(row.get("vm_pu")),
                "q_mvar": q, "q_max_mvar": q_max, "q_min_mvar": q_min,
                "q_headroom_up_mvar": round(q_max - q, 3) if q is not None and q_max is not None else None,
                "q_headroom_down_mvar": round(q - q_min, 3) if q is not None and q_min is not None else None,
            })
    for idx, row in net.ext_grid.iterrows():
        if not bool(row.get("in_service", True)):
            continue
        bus = int(row["bus"])
        out.append({
            "bus": _bus_display_name(net, bus), "bus_index": bus, "unit": "external grid",
            "setpoint_pu": _safe_float(row.get("vm_pu")),
            "q_mvar": _safe_float(net.res_ext_grid.at[idx, "q_mvar"]) if idx in net.res_ext_grid.index else None,
            "q_max_mvar": None, "q_min_mvar": None,
            "q_headroom_up_mvar": None, "q_headroom_down_mvar": None,
        })
    return out


def _prepared_net(timestamp: str, request, applied: tuple | None = None):
    """The network of a study at one moment: its measurements, the load and
    renewable scaling asked for, then — `applied`, (option set, option[, held])
    — a corrective option's outage and dispatch. Returns (net, pg_max)."""
    net_copy = copy.deepcopy(_net_for(request))
    measurement_prod_cons = prepare_measurement_df(_lookup_measurement_df(timestamp, request.data_source))

    net_copy, _ = _assign_tick(net_copy, measurement_prod_cons, timestamp, _dataset_of(request))
    pg_max = _pg_max_for(request, net_copy)
    _scale_loads(net_copy, request.load_scaling_factor)
    if getattr(request, "sgen_scaling_factor", 1.0) != 1.0:
        _scale_renewables(net_copy, request.sgen_scaling_factor)
    if applied:
        stored, option, *rest = applied
        _apply_stored_option(net_copy, stored, option, held=bool(rest and rest[0]))
    return net_copy, pg_max


def _run_rsa_snapshot(timestamp: str, request: GridRequest, applied: tuple | None = None) -> dict:
    """Run the existing RSA pipeline for one explicit timestamp. `applied`:
    (option set, option[, held]) — its dispatch (and outage) applied first."""
    net_copy, pg_max = _prepared_net(timestamp, request, applied)

    _vlo, _vhi, _mll, _mtl = _effective_thresholds(request)
    net_calculated, df_results_rsa = rs.real_time_security_assessment(
        net_copy, timestamp,
        vm_lower=_vlo,
        vm_upper=_vhi,
        max_line_loading_pct=_mll,
        max_trafo_loading_pct=_mtl,
    )

    # Guard against serialization crash when power flow did not converge.
    # pandapower leaves NaN values in res_bus after a failed run; json.dumps
    # rejects NaN floats with ValueError.
    if net_calculated.res_bus.empty or net_calculated.res_bus["vm_pu"].isna().all():
        raise HTTPException(
            status_code=503,
            detail=(
                f"Power flow did not converge at timestamp {timestamp}. "
                "The grid state may be infeasible at this operating point. "
                "Try advancing to the next timestamp."
            ),
        )

    if isinstance(df_results_rsa, list): df_results_rsa = pd.DataFrame(df_results_rsa)

    violations_json = []
    if not df_results_rsa.empty:
        df_results_rsa["timestamp"] = df_results_rsa["timestamp"].astype(str)
        violations_json = df_results_rsa.to_dict(orient="records")
        # Each record here is a violation by construction. Saying so in the
        # record itself costs a field and lets a reader — a guard, or the
        # model — judge a sentence about this element without re-deriving the
        # verdict from a value and a limit it may not have both of.
        for _entry in violations_json:
            _entry["violated"] = True
        # Phase 3 Placeholder: publish_rsa_results(df_results_rsa, current_ts, topic="topic6907"...)

    df_bus = net_calculated.res_bus.reset_index()
    df_bus["bus_name"] = [
        (str(net_calculated.bus.at[i, "name"]).strip()
         if "name" in net_calculated.bus.columns
         and pd.notna(net_calculated.bus.at[i, "name"])
         and str(net_calculated.bus.at[i, "name"]).strip()
         else f"Bus_{i}")
        for i in df_bus["index"]
    ]

    # Exclude buses not in service and rows with non-finite vm_pu from the
    # chart payload. This keeps RSA visuals aligned with the active network.
    bus_in_service_map = net_calculated.bus.get("in_service", pd.Series(True, index=net_calculated.bus.index)).to_dict()
    all_voltages = []
    for _, row in df_bus.iterrows():
        bus_idx = int(row["index"])
        if not bool(bus_in_service_map.get(bus_idx, True)):
            continue
        vm = _safe_float(row["vm_pu"])
        if vm is None:
            continue
        all_voltages.append({"bus_name": row["bus_name"], "vm_pu": vm})

    df_line = net_calculated.res_line.reset_index()
    df_line["line_name"] = [_line_display_name(net_calculated, int(i)) for i in df_line["index"]]
    # An open branch carries nothing; it is marked so a 0 % is never read as
    # a lightly loaded line (only out-of-service rows carry the field).
    def _off(table, idx) -> dict:
        return {} if bool(table.at[idx, "in_service"]) else {"in_service": False}

    all_line_loading = [
        {"line_name": row["line_name"], "loading_percent": _safe_float(row["loading_percent"]),
         **_off(net_calculated.line, int(row["index"]))}
        for _, row in df_line.iterrows()
    ]

    df_trafo = net_calculated.res_trafo.reset_index()
    df_trafo["trafo_name"] = [_trafo_display_name(net_calculated, int(i)) for i in df_trafo["index"]]
    all_trafo_loading = [
        {"trafo_name": row["trafo_name"], "loading_percent": _safe_float(row["loading_percent"]),
         **_off(net_calculated.trafo, int(row["index"]))}
        for _, row in df_trafo.iterrows()
    ]

    df_sgen = net_calculated.res_sgen.reset_index()
    # Named as the OPF and the snapshot name them. Without `substation_name`
    # (every PGLib case) units used to be called "0", "1" here — so no name
    # matched the Pmax table and the headroom below was always 0.
    df_sgen["gen_name"] = _sgen_names(net_calculated).reindex(df_sgen["index"]).values
    in_service = net_calculated.sgen["in_service"].astype(bool).reindex(df_sgen["index"]).values
    df_sgen = df_sgen[in_service]

    # Voltage-controlled units (`gen`) too: the default IEEE 30 has all five
    # there, and its assessment used to list only the external grid and
    # report 0 MW available.
    df_gen = net_calculated.res_gen.reset_index()
    df_gen["gen_name"] = [gm.unit_name(net_calculated, "gen", int(i)) for i in df_gen["index"]]
    df_gen = df_gen[net_calculated.gen["in_service"].astype(bool).reindex(df_gen["index"]).values]
    units = pd.concat([df_sgen[["gen_name", "p_mw", "q_mvar"]], df_gen[["gen_name", "p_mw", "q_mvar"]]],
                      ignore_index=True)

    total_available_flex_mw = sum(
        max(0, pg_max.get(row["gen_name"], row["p_mw"]) - row["p_mw"]) for _, row in units.iterrows()
        if pd.notna(row["p_mw"]))

    gen_dispatch = [
        {"name": row["gen_name"], "Pg_mw": _safe_float(row["p_mw"]), "Qg_mvar": _safe_float(row["q_mvar"])}
        for _, row in units.iterrows()
    ]
    total_load_mw = _safe_float(net_calculated.res_load["p_mw"].sum()) if not net_calculated.res_load.empty else 0.0
    slack_import_mw = None
    if not net_calculated.res_ext_grid.empty:
        _ext_raw = (
            net_calculated.ext_grid["name"].iloc[0]
            if "name" in net_calculated.ext_grid.columns
            else None
        )
        ext_name = (
            str(_ext_raw).strip()
            if _ext_raw is not None and pd.notna(_ext_raw) and str(_ext_raw).strip()
            else "Slack"
        )
        gen_dispatch.append({
            "name": ext_name,
            "Pg_mw": _safe_float(net_calculated.res_ext_grid["p_mw"].iloc[0]),
            "Qg_mvar": _safe_float(net_calculated.res_ext_grid["q_mvar"].iloc[0]),
        })
        slack_import_mw = _safe_float(net_calculated.res_ext_grid["p_mw"].iloc[0])

    return {
        "timestamp": timestamp, "total_violations": len(violations_json),
        "voltage_controlled_buses": _voltage_controlled_buses(net_calculated),
        # The engine's own verdict, stated rather than implied. An answer that
        # calls this operating point secure can then be checked against it
        # instead of against a violation count the prose may never mention.
        "secure": len(violations_json) == 0,
        "converged": True,
        "violations": violations_json, "all_voltages": all_voltages,
        "all_line_loading": all_line_loading, "all_trafo_loading": all_trafo_loading,
        "gen_dispatch": gen_dispatch,
        "total_load_mw": total_load_mw,
        "slack_import_mw": slack_import_mw,
        "flexibility_metrics": {"total_available_capacity_mw": round(total_available_flex_mw, 3)},
        "data_source": _dataset_label(request),
        "thresholds_used": {
            "vm_upper_pu": _vhi,
            "vm_lower_pu": _vlo,
            "max_line_loading_pct": _mll,
            "max_trafo_loading_pct": _mtl,
        },
    }


def _lookup_measurement_df(ts: str, data_source: str | None = None):
    """Return the measurement slice for a timestamp.

    With `data_source`, only that dataset is read. Without it, measurements
    are tried before forecasts — which is only safe while the two time ranges
    are disjoint. Nothing enforces that: an uploaded forecast for days already
    measured is the obvious way to compare a forecast with what happened, and
    the old lookup then answered every `data_source="forecasts"` request with
    the measurements, while tools reading the dataset directly used the
    forecast — two answers in one turn, both labelled as the forecast.
    """
    if data_source is not None:
        _timestamps, dataset, label = _resolve_dataset(data_source)
        if ts in dataset:
            return dataset[ts]
        raise HTTPException(status_code=404, detail=f"Timestamp {ts!r} not found in {label}.")
    meas = app_data.get("measurements", {}) or {}
    if ts in meas:
        return meas[ts]
    fc = app_data.get("forecasts", {}) or {}
    if ts in fc:
        return fc[ts]
    raise HTTPException(status_code=404, detail=f"Timestamp {ts!r} not found in measurements or forecasts.")


def _resolve_tick(data_source: str = "measurements", requested_ts: str | None = None) -> str:
    """Resolve the single timestamp a point-in-time tool should operate on.

    Honors the LLM-chosen ``data_source``:
      - ``"measurements"`` → defaults to the live simulation clock
        (``current_index``); an explicit ``requested_ts`` is prefix-matched
        within the measurement series.
      - ``"forecasts"`` → has no clock, so defaults to the first forecast tick;
        an explicit ``requested_ts`` is prefix-matched within the forecast series.

    Raises HTTP 400 if forecasts are requested but none are loaded.
    """
    timestamps, _dataset, label = _resolve_dataset(data_source)
    if label == nom.NOMINAL:
        if requested_ts is not None and str(requested_ts).strip() not in ("", nom.NOMINAL):
            raise HTTPException(
                status_code=400,
                detail="The nominal operating point has no time: leave timestamp out with "
                       "data_source='nominal', or use 'measurements' / 'forecasts' for a moment.")
        return nom.NOMINAL
    if requested_ts is not None and str(requested_ts).strip():
        try:
            return _resolve_window_timestamp(requested_ts, "timestamp", timestamps=timestamps)
        except HTTPException as exc:
            first = _first_moment_of(str(requested_ts), timestamps) if exc.status_code == 400 else None
            if first is None:
                raise
            return first
    idx = app_data["current_index"] if label == "measurements" else 0
    if not timestamps:
        raise HTTPException(status_code=500, detail=f"No {label} timestamps loaded.")
    return timestamps[min(idx, len(timestamps) - 1)]


# A day ("2000-01-06") or an hour ("2000-01-06 20") asked for as one moment.
_PERIOD_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}))?$")


def _first_moment_of(requested: str, timestamps: list) -> str | None:
    """The first moment of a day or an hour asked for as a single moment, and
    a note saying so in the result (`timestamp_resolved`); None for anything
    else, which stays ambiguous.

    "At 20:00" came back from the model as "2000-01-06 20", which matches
    20:00, 20:15, 20:30 and 20:45 and was refused, costing a step every time.
    20:00 is how an hour is named, and the moment that stands for it (a tick's
    timestamp starts its interval). Only for studies of one moment: a window's
    bound keeps its prefix meaning (the whole hour or day).
    """
    needle = requested.strip()
    match = _PERIOD_RE.match(needle)
    if not match:
        return None
    within = sorted(ts for ts in timestamps if str(ts).startswith(needle.replace("T", " ")))
    if not within:
        return None
    period = "hour" if match.group(2) else "day"
    note = {"asked": needle, "used": within[0], "why": f"the first moment of the {period} asked for"}
    notes = getattr(_study, "tick_resolved", None)
    if notes is not None and note not in notes:
        notes.append(note)
    return within[0]


def _resolve_window_timestamp(requested_ts: str | None, label: str, timestamps: list | None = None) -> str | None:
    if requested_ts is None:
        return None
    needle = str(requested_ts).strip()
    if not needle:
        return None
    if timestamps is None:
        timestamps = app_data.get("timestamps", []) or []
    needle = re.sub(r"^(\d{4}-\d{2}-\d{2})T", r"\1 ", needle)       # ISO "T" written as a space
    exact_match = next((ts for ts in timestamps if ts == needle), None)
    if exact_match is not None:
        return exact_match
    prefix_matches = [ts for ts in timestamps if str(ts).startswith(needle)]
    if len(prefix_matches) == 1:
        return prefix_matches[0]
    if len(prefix_matches) > 1:
        raise HTTPException(
            status_code=400,
            detail=f"{label} '{needle}' is ambiguous; provide a longer timestamp prefix.",
        )
    snapped = _snap_to_tick(needle, label, timestamps)
    if snapped is not None:
        return snapped
    span = f" The data run from {str(timestamps[0])[:16]} to {str(timestamps[-1])[:16]}." if timestamps else ""
    raise HTTPException(
        status_code=404,
        detail=f"{label} '{needle}' was not found in the available timestamps.{span}",
    )


_CLOCK_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{1,2}:\d{2}(:\d{2})?$")


def _snap_to_tick(needle: str, label: str, timestamps: list) -> str | None:
    """A moment between two of the data's (observed live: a window ending at
    '23:59' on 15-minute data, refused): a start takes the first moment at or
    after it, anything else the moment at or before it — the one whose interval
    holds it. Said in the result (`timestamp_resolved`). None outside the data,
    or for anything that is not a clock time."""
    if not timestamps or not _CLOCK_RE.match(needle):
        return None
    try:
        at = pd.Timestamp(needle)
        stamps = [pd.Timestamp(t) for t in timestamps]
    except (ValueError, TypeError):
        return None
    if not stamps[0] <= at <= stamps[-1]:
        return None
    if "start" in label:
        k = next(i for i, t in enumerate(stamps) if t >= at)
        why = "the first moment in the data at or after it"
    else:
        k = max(i for i, t in enumerate(stamps) if t <= at)
        why = "the moment in the data at or before it"
    note = {"asked": needle, "used": timestamps[k], "why": why}
    notes = getattr(_study, "tick_resolved", None)
    if notes is not None and note not in notes:
        notes.append(note)
    return timestamps[k]


def _parse_historical_target(target: str) -> tuple[str, str | None]:
    raw_target = str(target or "all").strip()
    if not raw_target or raw_target.lower() == "all":
        return "all", None
    if ":" in raw_target:
        kind, identifier = raw_target.split(":", 1)
        kind = kind.strip().lower()
        identifier = identifier.strip()
        if kind in {"bus", "line", "trafo"} and identifier:
            return kind, identifier
    raise HTTPException(
        status_code=400,
        detail="target must be 'all' or one of 'bus:<name>', 'line:<name>', 'trafo:<name>'.",
    )


def _extract_historical_metric(snapshot: dict, target_kind: str, target_name: str | None, request: HistoricalRiskRequest) -> dict:
    if target_kind == "all":
        total_violations = int(snapshot.get("total_violations", 0) or 0)
        return {
            "timestamp": snapshot.get("timestamp"),
            "target_label": "System-wide",
            "units": "violation_count",
            "value": float(total_violations),
            "limit": 0.0,
            "severity": float(total_violations),
            "is_violation": total_violations > 0,
            "near_miss": False,
        }

    if target_kind == "bus":
        for row in snapshot.get("all_voltages", []):
            if str(row.get("bus_name", "")).strip() != target_name:
                continue
            vm_pu = _safe_float(row.get("vm_pu"))
            upper_margin = vm_pu - request.vm_upper_pu
            lower_margin = request.vm_lower_pu - vm_pu
            severity = max(upper_margin, lower_margin)
            near_miss = (not severity > _LIMIT_TOL) and (severity >= -abs(request.near_miss_band))
            return {
                "timestamp": snapshot.get("timestamp"),
                "target_label": target_name,
                "units": "pu_margin",
                "value": vm_pu,
                "limit": 0.0,
                "severity": float(severity),
                "is_violation": severity > _LIMIT_TOL,
                "near_miss": near_miss,
            }
        raise HTTPException(status_code=404, detail=f"Bus '{target_name}' was not found in RSA output.")

    collection_key = "all_line_loading" if target_kind == "line" else "all_trafo_loading"
    name_key = "line_name" if target_kind == "line" else "trafo_name"
    loading_limit = request.max_line_loading_pct if target_kind == "line" else request.max_trafo_loading_pct
    for row in snapshot.get(collection_key, []):
        if str(row.get(name_key, "")).strip() != target_name:
            continue
        loading = _safe_float(row.get("loading_percent"))
        severity = loading - loading_limit
        near_miss = (severity <= _LIMIT_TOL) and (severity >= -abs(request.near_miss_band_pct))
        return {
            "timestamp": snapshot.get("timestamp"),
            "target_label": target_name,
            "units": "pct_margin",
            "value": loading,
            "limit": float(loading_limit),
            "severity": float(severity),
            "is_violation": severity > _LIMIT_TOL,
            "near_miss": near_miss,
        }
    entity_name = "Line" if target_kind == "line" else "Transformer"
    raise HTTPException(status_code=404, detail=f"{entity_name} '{target_name}' was not found in RSA output.")


def _extract_condition_value(snapshot: dict, timestamp: str, condition: str | None) -> float | int | None:
    cond = str(condition or "").strip().lower()
    if not cond:
        return None

    if cond == "hour":
        try:
            return int(pd.to_datetime(timestamp).hour)
        except Exception:
            return None

    if cond in {"load", "load_mw", "total_load"}:
        value = _safe_float(snapshot.get("total_load_mw"))
        return value if value is not None else None

    if cond in {"slack", "slack_import", "slack_import_mw", "cable_flow"}:
        value = _safe_float(snapshot.get("slack_import_mw"))
        return value if value is not None else None

    return None


def _build_conditional_bins(
    metric_rows: list[dict],
    condition_rows: list[float | int | None],
    condition: str,
    n_bins: int,
) -> list[dict]:
    try:
        cond = str(condition).strip().lower()
        paired_rows = [
            (row, cond_val)
            for row, cond_val in zip(metric_rows, condition_rows)
            if cond_val is not None
        ]
        if not paired_rows:
            return []

        if cond == "hour":
            grouped: dict[int, list[dict]] = {}
            for row, cond_val in paired_rows:
                hour = int(cond_val)
                grouped.setdefault(hour, []).append(row)

            bins = []
            for hour in sorted(grouped.keys()):
                rows = grouped[hour]
                n_steps = len(rows)
                exceedance_count = sum(1 for r in rows if r.get("is_violation"))
                near_miss_count = sum(1 for r in rows if r.get("near_miss"))
                bins.append({
                    "label": f"{hour:02d}:00-{hour:02d}:59",
                    "range_low": float(hour),
                    "range_high": float(hour),
                    "n_timesteps": n_steps,
                    "exceedance_frequency": (exceedance_count / n_steps) if n_steps else 0.0,
                    "near_miss_frequency": (near_miss_count / n_steps) if n_steps else 0.0,
                })
            return bins

        numeric_values = np.array([float(cond_val) for _, cond_val in paired_rows], dtype=float)
        if numeric_values.size == 0:
            return []

        quantiles = np.linspace(0.0, 1.0, max(2, int(n_bins) + 1))
        raw_edges = np.quantile(numeric_values, quantiles)

        # Collapse duplicate edges if the conditioning signal has plateaus.
        edges: list[float] = []
        for edge in raw_edges:
            edge = float(edge)
            if not edges or abs(edge - edges[-1]) > 1e-12:
                edges.append(edge)

        if len(edges) < 2:
            rows = [row for row, _ in paired_rows]
            n_steps = len(rows)
            exceedance_count = sum(1 for r in rows if r.get("is_violation"))
            near_miss_count = sum(1 for r in rows if r.get("near_miss"))
            val = float(edges[0]) if edges else 0.0
            return [{
                "label": f"{cond}={val:.3f}",
                "range_low": val,
                "range_high": val,
                "n_timesteps": n_steps,
                "exceedance_frequency": (exceedance_count / n_steps) if n_steps else 0.0,
                "near_miss_frequency": (near_miss_count / n_steps) if n_steps else 0.0,
            }]

        row_bins: list[list[dict]] = [[] for _ in range(len(edges) - 1)]
        for row, cond_val in paired_rows:
            value = float(cond_val)
            idx = int(np.searchsorted(edges, value, side="right") - 1)
            idx = max(0, min(idx, len(edges) - 2))
            row_bins[idx].append(row)

        bins = []
        for idx, rows in enumerate(row_bins):
            if not rows:
                continue
            low = float(edges[idx])
            high = float(edges[idx + 1])
            n_steps = len(rows)
            exceedance_count = sum(1 for r in rows if r.get("is_violation"))
            near_miss_count = sum(1 for r in rows if r.get("near_miss"))
            bins.append({
                "label": f"[{low:.3f}, {high:.3f}]",
                "range_low": low,
                "range_high": high,
                "n_timesteps": n_steps,
                "exceedance_frequency": (exceedance_count / n_steps) if n_steps else 0.0,
                "near_miss_frequency": (near_miss_count / n_steps) if n_steps else 0.0,
            })

        return bins
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"conditional binning failed ({cond}): {type(exc).__name__}: {exc}",
        )


@app.post("/api/grid/rsa")
@_off_event_loop
async def run_security_assessment(request: GridRequest):
    """Real-Time Security Assessment on the current timestamp.

    Pipeline
    1. Deep-copy the base network so this request is isolated.
    2. Assign load + generator values from the current timestamp's
       measurement slice.
    3. Apply the UI's ``load_scaling_factor`` to
       every load's P and Q.
    4. Hand the scaled network to ``rsa_engine.real_time_security_assessment``
       which runs ``pp.runpp`` under the hood and flags any voltage /
       thermal violations.
    5. Package the result in a json dictionary so the frontend can render:
       * total violation count,
       * a table of violation rows,
       * a scatter of per-bus voltages, and
       * the total available upward flexibility (MW) capped by
         :data:`PG_MAX_DATA`.

    Note on transformer taps
    ------------------------
    Every endpoint — assessments and optimisations alike — uses the taps of
    the network as loaded. The OPF's equations always did (its admittance
    database is built from them), but its endpoints reset taps to neutral for
    the power flow that sets the starting point, so the base dispatch and base
    voltages they reported came from a grid the assessments never showed
    (review 2.2).
    """
    if request.option:
        # The assessment with a corrective option applied — at its moment, or
        # held to a later one.
        stored, option, request, held = _option_context(request, later=True)
        current_ts = _resolve_tick(request.data_source, request.timestamp)
        result = _run_rsa_snapshot(current_ts, request, applied=(stored, option, held))
        return {**result, "option": _option_echo(stored, option, current_ts, held)}
    current_ts = _resolve_tick(request.data_source, request.timestamp)
    return _run_rsa_snapshot(current_ts, request)


@app.post("/api/rsa/historical_risk")
@_off_event_loop
async def compute_historical_risk(request: HistoricalRiskRequest):
    """Empirical risk statistics over a historical window.

    Exceedance / near-miss statistics, the worst episodes, a duration curve
    (the signed limit margin of one element; the violation count system-wide)
    and, with `condition`, statistics per bin of hour, load or generation.
    """
    if not 0.0 <= request.near_miss_band <= 1.0:
        raise HTTPException(status_code=400, detail="near_miss_band must be within [0, 1].")
    if request.worst_n < 1:
        raise HTTPException(status_code=400, detail="worst_n must be at least 1.")
    if request.n_bins < 1:
        raise HTTPException(status_code=400, detail="n_bins must be at least 1.")
    if request.max_workers is not None and request.max_workers < 1:
        raise HTTPException(status_code=400, detail="max_workers must be at least 1 when provided.")

    condition_aliases = {
        "": None,
        "none": None,
        "hour": "hour",
        "load": "load",
        "load_mw": "load",
        "total_load": "load",
        "slack": "slack_import",
        "slack_import": "slack_import",
        "slack_import_mw": "slack_import",
        "cable_flow": "slack_import",
    }
    normalized_condition = condition_aliases.get(str(request.condition or "").strip().lower())
    if str(request.condition or "").strip().lower() not in condition_aliases:
        raise HTTPException(
            status_code=400,
            detail=(
                "condition must be one of: none, hour, load (aliases: load_mw, total_load), "
                "slack_import (aliases: slack, slack_import_mw, cable_flow)."
            ),
        )

    (request.vm_lower_pu, request.vm_upper_pu,
     request.max_line_loading_pct, request.max_trafo_loading_pct) = _effective_thresholds(request)
    timestamps, measurements, source_label = _window_dataset(request.data_source)
    grid_profile = app_data.get("grid_profile", {}) or {}
    system_name = str(grid_profile.get("name") or grid_profile.get("grid_type") or "active system")
    if not timestamps or not measurements:
        return {
            "error": (
                f"compute_historical_risk requires an attached {source_label} time series; "
                f"the active system '{system_name}' does not expose {source_label}."
            ),
            "system_name": system_name,
            "target": request.target,
        }

    start_ts = _resolve_window_timestamp(request.window_start, "window_start", timestamps=timestamps) or timestamps[0]
    end_ts = _resolve_window_timestamp(request.window_end, "window_end", timestamps=timestamps) or timestamps[-1]
    start_idx = timestamps.index(start_ts)
    end_idx = timestamps.index(end_ts)
    if end_idx < start_idx:
        raise HTTPException(status_code=400, detail="window_end must be at or after window_start.")

    selected_timestamps = timestamps[start_idx : end_idx + 1]
    if not selected_timestamps:
        raise HTTPException(status_code=400, detail="Requested window is empty.")

    target_kind, target_name = _parse_historical_target(request.target)
    rsa_request = GridRequest(
        data_source=request.data_source,
        network=request.network,
        load_scaling_factor=request.load_scaling_factor,
        vm_upper_pu=request.vm_upper_pu,
        vm_lower_pu=request.vm_lower_pu,
        max_line_loading_pct=request.max_line_loading_pct,
        max_trafo_loading_pct=request.max_trafo_loading_pct,
    )

    use_parallel = bool(request.parallel) and len(selected_timestamps) > 1
    max_workers_default = min(8, os.cpu_count() or 4)
    effective_max_workers = min(
        len(selected_timestamps),
        request.max_workers if request.max_workers is not None else max_workers_default,
    )

    metric_rows: list[dict] = []
    condition_rows: list[float | int | None] = []
    # One tick whose power flow does not converge used to fail the whole
    # window with a 503 — the opposite of the other scans, which dropped such
    # ticks silently. Both were wrong: the tick is recorded and reported, and
    # the window goes on.
    non_converged: list[str] = []

    def _snapshot(timestamp):
        try:
            return _run_rsa_snapshot(timestamp, rsa_request)
        except HTTPException as exc:
            if exc.status_code == 503:
                return None
            raise

    if use_parallel:
        indexed_rows: list[tuple[int, dict, float | int | None]] = []
        with ThreadPoolExecutor(max_workers=effective_max_workers) as pool:
            future_map = {
                pool.submit(_in_this_study(_snapshot), timestamp): idx
                for idx, timestamp in enumerate(selected_timestamps)
            }
            for future in as_completed(future_map):
                idx = future_map[future]
                snapshot = future.result()
                timestamp = selected_timestamps[idx]
                if snapshot is None:
                    non_converged.append(timestamp)
                    continue
                metric_row = _extract_historical_metric(snapshot, target_kind, target_name, request)
                cond_val = _extract_condition_value(snapshot, timestamp, normalized_condition)
                indexed_rows.append((idx, metric_row, cond_val))
        indexed_rows.sort(key=lambda item: item[0])
        metric_rows = [row for _, row, _ in indexed_rows]
        condition_rows = [cond_val for _, _, cond_val in indexed_rows]
    else:
        for timestamp in selected_timestamps:
            snapshot = _snapshot(timestamp)
            if snapshot is None:
                non_converged.append(timestamp)
                continue
            metric_rows.append(_extract_historical_metric(snapshot, target_kind, target_name, request))
            condition_rows.append(_extract_condition_value(snapshot, timestamp, normalized_condition))

    non_converged.sort()
    if not metric_rows:
        raise HTTPException(
            status_code=503,
            detail=f"The power flow did not converge at any of the {len(non_converged)} "
                   "ticks in the window, so no statistics can be computed.")
    exceedance_rows = [row for row in metric_rows if row["is_violation"]]
    near_miss_rows = [row for row in metric_rows if row.get("near_miss")]
    exceedance_count = len(exceedance_rows)
    near_miss_count = len(near_miss_rows)
    total_steps = len(metric_rows)

    worst_timestamp = None
    if metric_rows:
        worst_timestamp = max(metric_rows, key=lambda row: float(row.get("severity", float("-inf"))))["timestamp"]

    # An episode is a run of consecutive ticks of the window in violation. A
    # tick with no converged power flow ends it: runs over the converged rows
    # alone merged two episodes across it, and counted it in their duration.
    episode_rows = []
    active_episode = None
    by_timestamp = {row["timestamp"]: row for row in metric_rows}
    for row in (by_timestamp.get(t) for t in selected_timestamps):
        if row is not None and row["is_violation"]:
            if active_episode is None:
                active_episode = {
                    "start": row["timestamp"],
                    "end": row["timestamp"],
                    "peak_severity": float(row["severity"]),
                    "peak_value": float(row["value"]),
                    "limit": float(row["limit"]),
                    "duration_steps": 1,
                }
            else:
                active_episode["end"] = row["timestamp"]
                active_episode["duration_steps"] += 1
                if float(row["severity"]) > float(active_episode["peak_severity"]):
                    active_episode["peak_severity"] = float(row["severity"])
                    active_episode["peak_value"] = float(row["value"])
                    active_episode["limit"] = float(row["limit"])
        elif active_episode is not None:
            episode_rows.append(active_episode)
            active_episode = None
    if active_episode is not None:
        episode_rows.append(active_episode)

    episode_rows.sort(key=lambda row: (float(row["peak_severity"]), int(row["duration_steps"])), reverse=True)
    worst_episodes = episode_rows[: request.worst_n]

    sorted_rows = sorted(metric_rows, key=lambda row: float(row.get("severity", float("-inf"))), reverse=True)
    n_full = len(sorted_rows)
    max_curve_points = 400
    if n_full <= max_curve_points:
        sampled_indices = list(range(n_full))
    else:
        # Quantile-like sampling across the full sorted range keeps the curve
        # shape and zero-crossing aligned with full-window frequencies.
        sampled_indices = []
        for i in range(max_curve_points):
            idx = int(round(i * (n_full - 1) / (max_curve_points - 1)))
            if not sampled_indices or idx != sampled_indices[-1]:
                sampled_indices.append(idx)

    duration_curve = [
        {
            "rank_fraction": (idx / (n_full - 1)) if n_full > 1 else 0.0,
            "severity": float(sorted_rows[idx]["severity"]),
            "value": float(sorted_rows[idx]["value"]),
            "timestamp": sorted_rows[idx]["timestamp"],
        }
        for idx in sampled_indices
    ]

    conditional_bins = None
    if normalized_condition is not None:
        conditional_bins = _build_conditional_bins(metric_rows, condition_rows, normalized_condition, request.n_bins)

    curve_metric = "violation_count" if target_kind == "all" else "signed_limit_margin"
    notes = [
        "The duration curve sorts " + ("the number of violations per tick." if target_kind == "all" else
                                       "the signed margin to the limit per tick (positive = beyond it)."),
    ]
    if non_converged:
        notes.append(
            f"{len(non_converged)} tick(s) had no converged power flow and are excluded from "
            "the statistics; exceedance_frequency_upper_bound counts them as exceedances.")
    if normalized_condition is None:
        notes.append("Conditional binning disabled for this request (condition not set).")
    elif conditional_bins:
        notes.append(
            f"Conditional bins computed for '{normalized_condition}' using "
            f"{'hour groups' if normalized_condition == 'hour' else f'{len(conditional_bins)} quantile bins'}.")
    else:
        notes.append(
            f"Condition '{normalized_condition}' requested but unavailable for the selected window/system.")

    return {
        "target": request.target,
        "target_kind": target_kind,
        "target_label": metric_rows[0]["target_label"] if metric_rows else request.target,
        "system_name": system_name,
        "window_start": selected_timestamps[0],
        "window_end": selected_timestamps[-1],
        "n_timestamps": total_steps,
        "data_source": _dataset_label(request),
        "thresholds_used": {
            "vm_upper_pu": request.vm_upper_pu,
            "vm_lower_pu": request.vm_lower_pu,
            "max_line_loading_pct": request.max_line_loading_pct,
            "max_trafo_loading_pct": request.max_trafo_loading_pct,
        },
        "exceedance_count": exceedance_count,
        "exceedance_frequency": (exceedance_count / total_steps) if total_steps else 0.0,
        # Over converged ticks only. The bound counts every non-converged tick
        # as an exceedance — a tick with no solution is often the worst one.
        "n_non_converged": len(non_converged),
        "non_converged_timestamps": non_converged[:50],
        "exceedance_frequency_upper_bound": (
            (exceedance_count + len(non_converged)) / (total_steps + len(non_converged))
            if total_steps + len(non_converged) else 0.0),
        "near_miss_count": near_miss_count,
        "near_miss_frequency": (near_miss_count / total_steps) if total_steps else 0.0,
        "worst_timestamp": worst_timestamp,
        "worst_episodes": worst_episodes,
        "duration_curve": duration_curve,
        "duration_curve_limit": 0.0,
        "duration_curve_metric": curve_metric,
        # True when no tick exceeded the limit: the curve then shows margins only.
        "used_margin_fallback": exceedance_count == 0,
        "execution_mode": "parallel" if use_parallel else "sequential",
        "max_workers_used": effective_max_workers if use_parallel else 1,
        "condition_used": normalized_condition,
        "conditional_bins": conditional_bins,
        "notes": notes,
    }


def _fast_runpp(net, *, recycle_pq: bool = False) -> None:
    """Fast AC power flow using warm-start (`init='results'`) and optional Ybus/ppc
    recycling (`recycle_pq=True`, valid when only load/sgen P/Q changed), falling
    back transparently to a cold `init='auto'` solve if warm-start fails."""
    has_state = (getattr(net, "converged", False)
                 and getattr(net, "_ppc", None) is not None
                 and not net.res_bus.empty)
    if has_state:
        try:
            if recycle_pq:
                pp.runpp(net, algorithm="nr", init="results",
                         recycle={"trafo": False, "bus_pq": True, "gen": False}, numba=False)
            else:
                pp.runpp(net, algorithm="nr", init="results", numba=False)
            return
        except Exception:  # noqa: BLE001 — fall back to cold start
            pass
    pp.runpp(net, algorithm="nr", numba=False)


@app.post("/api/rsa/worst_case")
@_off_event_loop
async def worst_case_scan(request: WorstCaseRequest):
    """Scan timestamps for the worst-case grid operating point.

    Iterates through timestamps **without** mutating ``app_data["current_index"]``.
    Runs pandapower (no OPF) at each tick, collecting key security metrics per
    tick. Returns the worst timestamp per metric plus the full scan series for
    charting.

    ``data_source`` selects which series to scan:
      - ``"measurements"`` (default): historical actuals, scanned forward from
        the current simulation index.
      - ``"forecasts"``: the look-ahead planning series, scanned from its start.

    Metrics available
    -----------------
    violations   : total count of voltage + thermal limit breaches
    slack_import : total external-grid active-power import (MW)
    max_voltage  : highest bus voltage (p.u.)
    min_voltage  : lowest bus voltage (p.u.)
    max_loading  : highest line or transformer loading (%)

    A value at its limit is judged with the RSA's tolerance (`_LIMIT_TOL`).
    """
    # Refused rather than guessed: an unknown metric used to scan for
    # "violations" while echoing the requested name, and n_steps <= 0 became
    # a 500 after scanning nothing.
    if request.metric not in _WORST_CASE_METRICS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown metric {request.metric!r}; use one of {sorted(_WORST_CASE_METRICS)}.",
        )
    if request.n_steps is not None and request.n_steps <= 0:
        raise HTTPException(status_code=400, detail="n_steps must be a positive number of ticks.")
    timestamps, dataset, source_label = _window_dataset(request.data_source)
    vlo, vhi, mll, mtl = _effective_thresholds(request)
    # Forecasts have no simulation clock — always scan from their start.
    start = app_data["current_index"] if source_label == "measurements" else 0
    n = len(timestamps)

    end = min(start + request.n_steps, n) if request.n_steps is not None else n
    indices = list(range(start, end, max(1, request.step_size)))

    series: dict[str, list] = {
        "timestamps": [], "violation_counts": [], "slack_import_mw": [],
        "min_voltage": [], "max_voltage": [], "max_line_loading": [], "max_trafo_loading": [],
    }

    def _finite_array(values) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        return arr[np.isfinite(arr)]

    # Ticks whose power flow did not converge used to vanish from the scan
    # without trace — and a tick that does not converge is often the voltage
    # collapse the scan is looking for. They are now reported.
    non_converged: list[str] = []
    base_net_ref = _net_for(request)
    net_work = copy.deepcopy(base_net_ref)
    for idx in indices:
        ts = timestamps[idx]
        try:
            meas = prepare_measurement_df(dataset[ts])
            net_work, _ = _assign_tick(net_work, meas, ts, dataset)
            _fast_runpp(net_work, recycle_pq=False)
        except HTTPException:
            raise  # a request error (unknown network, profile) is not a non-converged tick
        except Exception:
            non_converged.append(ts)
            net_work = copy.deepcopy(base_net_ref)
            continue

        vm_series = net_work.res_bus["vm_pu"]
        bus_in_service = net_work.bus.get("in_service", pd.Series(True, index=net_work.bus.index))
        active_mask = bus_in_service.reindex(vm_series.index).fillna(True).astype(bool)
        vm = _finite_array(vm_series.loc[active_mask].values)
        line_load = _finite_array(net_work.res_line.get("loading_percent", pd.Series(dtype=float)).values)
        trafo_load = _finite_array(net_work.res_trafo.get("loading_percent", pd.Series(dtype=float)).values)
        # Total import: every external grid, not the first one only.
        slack_mw = _safe_float(net_work.res_ext_grid["p_mw"].sum()) if len(net_work.res_ext_grid) else None

        # Skip timestamps that produce unusable metrics (typically islanding/non-converged residue).
        if vm.size == 0:
            non_converged.append(ts)
            net_work = copy.deepcopy(base_net_ref)
            continue

        v_viol = int(((vm < vlo - _LIMIT_TOL) | (vm > vhi + _LIMIT_TOL)).sum())
        l_viol = int((line_load > mll + _LIMIT_TOL).sum()) if line_load.size else 0
        t_viol = int((trafo_load > mtl + _LIMIT_TOL).sum()) if trafo_load.size else 0

        series["timestamps"].append(ts)
        series["violation_counts"].append(v_viol + l_viol + t_viol)
        series["slack_import_mw"].append(slack_mw if slack_mw is not None else 0.0)
        series["min_voltage"].append(_safe_float(vm.min()) if vm.size else None)
        series["max_voltage"].append(_safe_float(vm.max()) if vm.size else None)
        series["max_line_loading"].append(_safe_float(line_load.max(), ndigits=2) if line_load.size else 0.0)
        series["max_trafo_loading"].append(_safe_float(trafo_load.max(), ndigits=2) if trafo_load.size else 0.0)

    if not series["timestamps"]:
        raise HTTPException(status_code=500, detail="No timestamps could be scanned.")

    def _worst(key: str, maximize: bool = True) -> dict:
        vals = [v for v in series[key] if v is not None]
        if not vals:
            return {"timestamp": None, "value": None}
        best_val = max(vals) if maximize else min(vals)
        best_idx = series[key].index(best_val)
        return {"timestamp": series["timestamps"][best_idx], "value": best_val}

    worst_per_metric = {
        "violations": _worst("violation_counts"),
        "slack_import": _worst("slack_import_mw"),
        "max_voltage": _worst("max_voltage"),
        "min_voltage": _worst("min_voltage", maximize=False),
        # Lines and transformers, as the violation count has them.
        "max_loading": max((_worst("max_line_loading"), _worst("max_trafo_loading")),
                           key=lambda w: -math.inf if w["value"] is None else w["value"]),
    }

    primary = worst_per_metric.get(request.metric, worst_per_metric["violations"])

    return {
        "metric": request.metric,
        "data_source": source_label,
        "worst_timestamp": primary["timestamp"],
        "worst_value": primary["value"],
        "current_timestamp": timestamps[start],
        "scan_window": {"start": series["timestamps"][0], "end": series["timestamps"][-1]},
        "n_scanned": len(series["timestamps"]),
        "n_non_converged": len(non_converged),
        "non_converged_timestamps": non_converged[:50],
        "series": series,
        "worst_per_metric": worst_per_metric,
        "thresholds_used": {
            "vm_upper_pu": vhi,
            "vm_lower_pu": vlo,
            "max_line_loading_pct": mll,
            "max_trafo_loading_pct": mtl,
        },
    }


def _scan_one_scenario(
    sgen_scale: float,
    indices: list,
    timestamps: list,
    net,
    measurements: dict,
    substations_list: list,
    load_scaling_factor: float,
    vm_upper_pu: float,
    vm_lower_pu: float,
    max_line_loading_pct: float,
    max_trafo_loading_pct: float,
    renewable_rows: list[tuple[str, int]] | None = None,
) -> dict:
    """Run a full timestamp scan for one sgen_scale (applied to the wind and
    solar units, `renewable_rows`). Thread-safe — all shared data is
    read-only; each call does its own deep-copy per tick."""
    out_timestamps: list[str] = []
    series: dict[str, list] = {
        "violations": [], "slack_import_mw": [],
        "max_vm_pu": [], "min_vm_pu": [], "max_line_loading_pct": [],
    }
    # Per-element violation counters: element_name -> number of ticks it violated
    bus_viol_counts: dict[str, int] = {}
    line_viol_counts: dict[str, int] = {}
    trafo_viol_counts: dict[str, int] = {}
    # Violated-ticks detail: only ticks with at least one violation
    violations_per_tick: list[dict] = []

    # Ticks whose power flow did not converge used to vanish from the scan
    # without trace — and a tick that does not converge is often the voltage
    # collapse the scan is looking for. They are now reported.
    non_converged: list[str] = []
    net_copy = copy.deepcopy(net)
    bus_names = {int(i): _bus_display_name(net_copy, int(i)) for i in net_copy.bus.index}
    line_names = {int(i): _line_display_name(net_copy, int(i)) for i in net_copy.line.index}
    trafo_names = {int(i): _trafo_display_name(net_copy, int(i)) for i in net_copy.trafo.index}
    v_hi_lim = vm_upper_pu + _LIMIT_TOL
    v_lo_lim = vm_lower_pu - _LIMIT_TOL
    l_lim = max_line_loading_pct + _LIMIT_TOL
    t_lim = max_trafo_loading_pct + _LIMIT_TOL

    for idx in indices:
        ts = timestamps[idx]
        try:
            meas = prepare_measurement_df(measurements[ts])
            net_copy, _ = _assign_tick(net_copy, meas, ts, measurements, subs=substations_list)
            if load_scaling_factor != 1.0:
                _scale_loads(net_copy, load_scaling_factor)
            if sgen_scale != 1.0:
                _scale_renewables(net_copy, sgen_scale, renewable_rows or [])
            _fast_runpp(net_copy, recycle_pq=False)
        except HTTPException:
            raise  # a request error (unknown network, profile) is not a non-converged tick
        except Exception:
            non_converged.append(ts)
            net_copy = copy.deepcopy(net)
            continue

        # ---- vectorized violation extraction -------------------------------
        viol = 0
        tick_buses: list[str] = []
        tick_lines: list[str] = []
        tick_trafos: list[str] = []

        vm_arr = net_copy.res_bus["vm_pu"].to_numpy(dtype=np.float64, copy=False)
        b_idx_arr = net_copy.res_bus.index.to_numpy()
        b_mask = (vm_arr > v_hi_lim) | (vm_arr < v_lo_lim)
        if np.any(b_mask):
            seen_b: set[str] = set()
            for bus_idx in b_idx_arr[b_mask]:
                viol += 1
                name = bus_names.get(int(bus_idx)) or _bus_display_name(net_copy, int(bus_idx))
                if name not in seen_b:
                    seen_b.add(name)
                    bus_viol_counts[name] = bus_viol_counts.get(name, 0) + 1
                tick_buses.append(name)

        if not net_copy.res_line.empty:
            ll_arr = net_copy.res_line["loading_percent"].to_numpy(dtype=np.float64, copy=False)
            l_idx_arr = net_copy.res_line.index.to_numpy()
            l_mask = ll_arr > l_lim
            if np.any(l_mask):
                seen_l: set[str] = set()
                for line_idx in l_idx_arr[l_mask]:
                    viol += 1
                    name = line_names.get(int(line_idx)) or _line_display_name(net_copy, int(line_idx))
                    if name not in seen_l:
                        seen_l.add(name)
                        line_viol_counts[name] = line_viol_counts.get(name, 0) + 1
                    tick_lines.append(name)
            max_ll = round(float(np.nanmax(ll_arr)), 2)
        else:
            max_ll = 0.0

        if not net_copy.res_trafo.empty:
            tl_arr = net_copy.res_trafo["loading_percent"].to_numpy(dtype=np.float64, copy=False)
            t_idx_arr = net_copy.res_trafo.index.to_numpy()
            t_mask = tl_arr > t_lim
            if np.any(t_mask):
                seen_t: set[str] = set()
                for trafo_idx in t_idx_arr[t_mask]:
                    viol += 1
                    name = trafo_names.get(int(trafo_idx)) or _trafo_display_name(net_copy, int(trafo_idx))
                    if name not in seen_t:
                        seen_t.add(name)
                        trafo_viol_counts[name] = trafo_viol_counts.get(name, 0) + 1
                    tick_trafos.append(name)

        if tick_buses or tick_lines or tick_trafos:
            violations_per_tick.append({
                "timestamp": ts,
                "buses": tick_buses,
                "lines": tick_lines,
                "trafos": tick_trafos,
            })

        slack_mw = float(net_copy.res_ext_grid["p_mw"].iloc[0]) if not net_copy.res_ext_grid.empty else 0.0
        out_timestamps.append(ts)
        series["violations"].append(viol)
        series["slack_import_mw"].append(round(slack_mw, 4))
        series["max_vm_pu"].append(round(float(np.nanmax(vm_arr)), 5))
        series["min_vm_pu"].append(round(float(np.nanmin(vm_arr)), 5))
        series["max_line_loading_pct"].append(max_ll)

    total_viol = sum(series["violations"])
    worst_ts = None
    if out_timestamps and series["violations"]:
        worst_ts = out_timestamps[series["violations"].index(max(series["violations"]))]

    if abs(sgen_scale - 1.0) < 1e-6:
        label = "Baseline (×1.0)"
    elif sgen_scale < 1.0:
        label = f"Low renewables (×{sgen_scale:.2f})"
    else:
        label = f"High renewables (×{sgen_scale:.2f})"

    # Sort by violation count descending for easy reading
    def _sorted_desc(d: dict) -> dict:
        return dict(sorted(d.items(), key=lambda x: x[1], reverse=True))

    return {
        "sgen_scale": sgen_scale,
        "label": label,
        "n_scanned": len(out_timestamps),
        "n_non_converged": len(non_converged),
        "non_converged_timestamps": non_converged[:50],
        "timestamps": out_timestamps,
        "series": series,
        "summary": {
            "total_violations": total_viol,
            "max_slack_import_mw": round(max(series["slack_import_mw"]), 4) if series["slack_import_mw"] else 0.0,
            "mean_violations_per_tick": round(total_viol / len(out_timestamps), 3) if out_timestamps else 0.0,
            "worst_timestamp": worst_ts,
        },
        "violation_summary": {
            "buses": _sorted_desc(bus_viol_counts),
            "lines": _sorted_desc(line_viol_counts),
            "trafos": _sorted_desc(trafo_viol_counts),
        },
        "violations_per_tick": violations_per_tick,
    }


@app.post("/api/rsa/scan_scenarios")
@_off_event_loop
async def scan_scenarios_endpoint(request: ScanScenariosRequest):
    """Run RSA across a time range for multiple sgen scaling factors in parallel.

    Each scenario (sgen_scale) is scanned in its own thread — the scans are
    fully independent and pandapower's C solver releases the GIL, so
    ``ThreadPoolExecutor`` gives near-linear speedup with scenario count.

    ``app_data["current_index"]`` is **never mutated** by this endpoint.
    """
    (request.vm_lower_pu, request.vm_upper_pu,
     request.max_line_loading_pct, request.max_trafo_loading_pct) = _effective_thresholds(request)
    all_timestamps, scenario_measurements, source_label = _window_dataset(request.data_source)
    n = len(all_timestamps)
    # Forecasts have no simulation clock — default the window start to index 0.
    default_start = app_data["current_index"] if source_label == "measurements" else 0

    # ---- resolve time window (same rule as element_timeseries_scan) --------
    # An unmatched bound is an error, not the whole dataset: a request for May
    # 2022 used to scan every tick of January 2000 and report it as May.
    start = _window_index(all_timestamps, request.start_timestamp, "start_timestamp",
                          source_label, last=False, default=default_start)
    end = _window_index(all_timestamps, request.end_timestamp, "end_timestamp",
                        source_label, last=True, default=n - 1) + 1
    if end <= start:
        raise HTTPException(
            status_code=400,
            detail=f"end_timestamp ({request.end_timestamp}) is before start "
                   f"({all_timestamps[start]}).",
        )

    if request.n_steps is not None:
        end = min(start + request.n_steps, end)

    indices = list(range(start, end, max(1, request.step_size)))
    scales = request.sgen_scales if request.sgen_scales else [0.7, 1.0, 1.3]

    # ---- run scenarios in parallel -----------------------------------------
    scenario_results: list[dict | None] = [None] * len(scales)
    max_workers = min(len(scales), 4)
    renewable_rows, renewables = _renewable_rows(_net_for(request))

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _in_this_study(_scan_one_scenario),
                scale, indices, all_timestamps,
                _net_for(request), scenario_measurements, substations,
                request.load_scaling_factor,
                request.vm_upper_pu, request.vm_lower_pu,
                request.max_line_loading_pct, request.max_trafo_loading_pct,
                renewable_rows,
            ): i
            for i, scale in enumerate(scales)
        }
        for future in as_completed(futures):
            i = futures[future]
            scenario_results[i] = future.result()

    n_scanned = max((s["n_scanned"] for s in scenario_results if s), default=0)
    return {
        "scenarios": scenario_results,
        "n_scanned": n_scanned,
        "renewables_scaled": renewables,
        "thresholds": {
            "vm_upper_pu": request.vm_upper_pu,
            "vm_lower_pu": request.vm_lower_pu,
            "max_line_loading_pct": request.max_line_loading_pct,
            "max_trafo_loading_pct": request.max_trafo_loading_pct,
        },
    }


def _run_probabilistic_sample(
    sgen_mult: float,
    load_mult: float,
    net_base,
    sgen_p_base,
    sgen_p_ceiling,
    sgen_p_max,
    vm_upper_pu: float,
    vm_lower_pu: float,
    max_line_loading_pct: float,
    max_trafo_loading_pct: float,
) -> dict | None:
    """Run one Monte Carlo sample. net_base already has measurements assigned.
    Thread-safe — deep-copies net_base before any mutation."""
    try:

        net_copy = copy.deepcopy(net_base)

        # Generation uncertainty model (Step 2):
        #   xi = clip(P_base + e, 0, P_max), where e is forecast error.
        #   P_inj = min(P_ceiling, xi).
        # We encode e via a relative draw (sgen_mult), so:
        #   xi = clip(P_base * sgen_mult, 0, P_max).
        # For probabilistic RSA, P_ceiling is the current/base setpoint.
        if len(net_copy.sgen.index) > 0:
            # `sgen_mult` is per unit: the draw for wind and solar, 1 for the others.
            xi = np.clip(sgen_p_base * np.asarray(sgen_mult, dtype=float), 0.0, sgen_p_max)
            p_inj = np.minimum(sgen_p_ceiling, xi)
            net_copy.sgen["p_mw"] = p_inj

        if abs(load_mult - 1.0) > 1e-6:
            _scale_loads(net_copy, load_mult)
        pp.runpp(net_copy, algorithm="nr", numba=False)
    except Exception:
        return None

    viol_buses: list[str] = []
    viol_lines: list[str] = []
    viol_trafos: list[str] = []
    bus_vm: dict[str, float] = {}
    excluded_buses: list[str] = []

    for bus_idx, row in net_copy.res_bus.iterrows():
        name = _bus_display_name(net_copy, int(bus_idx))
        vm = float(row["vm_pu"])
        # Out-of-service buses come back with vm_pu = NaN. Carried through,
        # they made the whole response unserialisable — json.dumps rejects NaN
        # and the endpoint returned 500 with the analysis already done — and
        # they corrupt the percentile sort, since NaN has no ordering. Skipped
        # and reported, the way the OPF endpoints already handle them.
        if not math.isfinite(vm):
            excluded_buses.append(name)
            continue
        bus_vm[name] = round(vm, 5)
        if vm > vm_upper_pu + _LIMIT_TOL or vm < vm_lower_pu - _LIMIT_TOL:
            viol_buses.append(name)

    for line_idx, row in net_copy.res_line.iterrows():
        if row["loading_percent"] > max_line_loading_pct + _LIMIT_TOL:
            name = _line_display_name(net_copy, int(line_idx))
            viol_lines.append(name)

    for trafo_idx, row in net_copy.res_trafo.iterrows():
        if row["loading_percent"] > max_trafo_loading_pct + _LIMIT_TOL:
            viol_trafos.append(_trafo_display_name(net_copy, int(trafo_idx)))

    return {
        "viol_buses": viol_buses,
        "viol_lines": viol_lines,
        "viol_trafos": viol_trafos,
        "bus_vm": bus_vm,
        "excluded_buses": excluded_buses,
        "total_violations": len(viol_buses) + len(viol_lines) + len(viol_trafos),
    }


_DEFAULT_RUN_PROBABILISTIC_SAMPLE = _run_probabilistic_sample


def _run_envelope_point(
    p_mw: float,
    q_mvar: float,
    net_base,
    sgen_idx: int,
    vm_upper: float,
    vm_lower: float,
    max_line: float,
    max_trafo: float,
    *,
    in_place: bool = False,
) -> dict:
    """Run one power flow for the (P, Q) grid sweep. When `in_place=True`, reuses
    `net_base` with warm-start + PQ recycling (worker-local copy)."""
    _net = net_base if in_place else copy.deepcopy(net_base)
    _net.sgen.at[sgen_idx, "p_mw"] = p_mw
    _net.sgen.at[sgen_idx, "q_mvar"] = q_mvar
    try:
        if in_place:
            _fast_runpp(_net, recycle_pq=True)
        else:
            pp.runpp(_net, algorithm="nr", numba=False)
    except Exception:
        return {
            "p_mw": round(p_mw, 5), "q_mvar": round(q_mvar, 5),
            "feasible": False, "converged": False,
            "max_vm_pu": None, "min_vm_pu": None,
            "max_loading_pct": None, "violations": -1,
            "binding_constraint": "no_convergence",
        }

    max_vm = float(_net.res_bus["vm_pu"].max())
    min_vm = float(_net.res_bus["vm_pu"].min())
    max_line_load = float(_net.res_line["loading_percent"].max()) if len(_net.res_line) > 0 else 0.0
    max_trafo_load = float(_net.res_trafo["loading_percent"].max()) if len(_net.res_trafo) > 0 else 0.0
    max_loading = max(max_line_load, max_trafo_load)

    viol_upper   = max_vm > vm_upper + _LIMIT_TOL
    viol_lower   = min_vm < vm_lower - _LIMIT_TOL
    # Which elements: those outside their limits at every point of the sweep
    # are no matter of this unit's output (`compute_flexibility_envelope`).
    vm = _net.res_bus["vm_pu"]
    violated = [f"bus:{int(i)}" for i in vm.index[(vm > vm_upper + _LIMIT_TOL) | (vm < vm_lower - _LIMIT_TOL)]]
    for etype, limit in (("line", max_line), ("trafo", max_trafo)):
        res = _net[f"res_{etype}"]
        if len(res):
            violated += [f"{etype}:{int(i)}" for i in res.index[res["loading_percent"] > limit + _LIMIT_TOL]]
    # Lines against the line limit and transformers against the transformer
    # limit. Both against the larger of the two let a line at 90 % pass an
    # 80 % line limit whenever transformers were allowed 100 % (review 2.12).
    line_over  = max_line_load > max_line + _LIMIT_TOL
    trafo_over = max_trafo_load > max_trafo + _LIMIT_TOL
    viol_thermal = line_over or trafo_over
    feasible = not (viol_upper or viol_lower or viol_thermal)
    thermal = None
    if viol_thermal:
        r_line = max_line_load / max_line if max_line else 0.0
        r_trafo = max_trafo_load / max_trafo if max_trafo else 0.0
        kind = "line" if (line_over and (not trafo_over or r_line >= r_trafo)) else "trafo"
        thermal = {"branch_type": kind,
                   "value": round(max_line_load if kind == "line" else max_trafo_load, 2),
                   "limit": float(max_line if kind == "line" else max_trafo)}

    if viol_upper:
        binding = "upper_voltage"
    elif viol_thermal:
        binding = "thermal"
    elif viol_lower:
        binding = "lower_voltage"
    else:
        binding = None

    return {
        "p_mw": round(p_mw, 5), "q_mvar": round(q_mvar, 5),
        "feasible": feasible, "converged": True,
        "max_vm_pu": round(max_vm, 5), "min_vm_pu": round(min_vm, 5),
        "max_loading_pct": round(max_loading, 2),
        "violations": int(viol_upper) + int(viol_lower) + int(viol_thermal),
        "binding_constraint": binding,
        "thermal": thermal,
        "violated": violated,
    }


@app.post("/api/rsa/probabilistic")
@_off_event_loop
async def probabilistic_rsa(request: ProbabilisticRSARequest):
    """Monte Carlo probabilistic security assessment at the current timestamp.

    Draws ``n_samples`` Latin Hypercube samples of generation/load uncertainty.
    Generation is modeled as clipped forecast-error availability with setpoint
    ceiling (``P_inj = min(P_ceiling, xi)``), while load stays multiplicative.
    Runs ``pp.runpp`` for each
    sample in parallel, and returns:
    - Per-bus / per-line / per-trafo violation probability
    - Voltage P5/P50/P95 envelopes per bus
    - Distribution of total violation count across samples
    - Overall probability that any violation occurs

    ``app_data["current_index"]`` is **never mutated** by this endpoint.
    """
    from scipy.stats.qmc import LatinHypercube
    from scipy.stats import norm as sp_norm

    net = _net_for(request)
    (request.vm_lower_pu, request.vm_upper_pu,
     request.max_line_loading_pct, request.max_trafo_loading_pct) = _effective_thresholds(request)
    ts = _resolve_tick(request.data_source, request.timestamp)

    # Assign measurements once; net_base is read-only after this
    meas = prepare_measurement_df(_lookup_measurement_df(ts, request.data_source))
    net_base = copy.deepcopy(net)
    net_base, _ = _assign_tick(net_base, meas, ts, _dataset_of(request))

    out_of_service_names = {
        _bus_display_name(net_base, int(idx))
        for idx in net_base.bus.index
        if "in_service" in net_base.bus.columns
        and not bool(net_base.bus.at[idx, "in_service"])
    }

    # Generation uncertainty: on the units stated, named or declared wind or
    # solar (`_renewable_mask`); every other unit keeps its output.
    renewable_mask, renewables_note = _renewable_mask(net_base)
    if len(net_base.sgen.index) > 0:

        sgen_p_base = net_base.sgen["p_mw"].to_numpy(dtype=float, copy=True)
        sgen_p_ceiling = sgen_p_base.copy()  # pre-OPF probabilistic RSA

        if "max_p_mw" in net_base.sgen.columns:
            raw_pmax = net_base.sgen["max_p_mw"].to_numpy(dtype=float, copy=True)
        else:
            raw_pmax = sgen_p_base.copy()
        sgen_p_max = np.where(np.isfinite(raw_pmax), raw_pmax, sgen_p_base)
        sgen_p_max = np.maximum(sgen_p_max, 0.0)
    else:
        sgen_p_base = []
        sgen_p_ceiling = []
        sgen_p_max = []

    # LHC sampling: draw n points in [0,1]^2, map to N(1, sigma) and clip.
    # When sigma is zero, use deterministic multipliers = 1.0.
    n = max(10, min(request.n_samples, 1000))
    sampler = LatinHypercube(d=2, seed=42)
    unit_samples = sampler.random(n=n)           # shape (n, 2)
    if request.sgen_sigma <= 0:
        sgen_mults = np.ones(n)
    else:
        sgen_mults = sp_norm.ppf(unit_samples[:, 0], loc=1.0, scale=request.sgen_sigma).clip(0.01, 3.0)
    if request.load_sigma <= 0:
        load_mults = np.ones(n)
    else:
        load_mults = sp_norm.ppf(unit_samples[:, 1], loc=1.0, scale=request.load_sigma).clip(0.01, 3.0)

    # Pre-solve net_base once so worker-local copies warm-start & recycle Ybus/ppc.
    try:
        pp.runpp(net_base, algorithm="nr", numba=False)
    except Exception:  # noqa: BLE001
        pass

    bus_names_mc = {int(i): _bus_display_name(net_base, int(i)) for i in net_base.bus.index}
    line_names_mc = {int(i): _line_display_name(net_base, int(i)) for i in net_base.line.index}
    trafo_names_mc = {int(i): _trafo_display_name(net_base, int(i)) for i in net_base.trafo.index}
    load_p0 = net_base.load["p_mw"].to_numpy(dtype=np.float64, copy=True) if len(net_base.load) else None
    load_q0 = net_base.load["q_mvar"].to_numpy(dtype=np.float64, copy=True) if len(net_base.load) else None
    v_hi_mc = request.vm_upper_pu + _LIMIT_TOL
    v_lo_mc = request.vm_lower_pu - _LIMIT_TOL
    l_lim_mc = request.max_line_loading_pct + _LIMIT_TOL
    t_lim_mc = request.max_trafo_loading_pct + _LIMIT_TOL

    def _run_mc_chunk(indices_chunk: list[int]) -> list[tuple[int, dict | None]]:
        net_work = copy.deepcopy(net_base)
        has_sgen = len(net_work.sgen.index) > 0
        has_load = load_p0 is not None and len(net_work.load.index) > 0
        out_chunk: list[tuple[int, dict | None]] = []
        for i in indices_chunk:
            try:
                if has_sgen:
                    sm_vec = np.where(renewable_mask, float(sgen_mults[i]), 1.0)
                    xi = np.clip(sgen_p_base * sm_vec, 0.0, sgen_p_max)
                    net_work.sgen["p_mw"] = np.minimum(sgen_p_ceiling, xi)
                if has_load:
                    lm = float(load_mults[i])
                    net_work.load["p_mw"] = load_p0 * lm
                    net_work.load["q_mvar"] = load_q0 * lm
                _fast_runpp(net_work, recycle_pq=True)
            except Exception:
                net_work = copy.deepcopy(net_base)
                out_chunk.append((i, None))
                continue

            vm_arr = net_work.res_bus["vm_pu"].to_numpy(dtype=np.float64, copy=False)
            b_idx_arr = net_work.res_bus.index.to_numpy()
            viol_buses: list[str] = []
            bus_vm: dict[str, float] = {}
            excluded_buses: list[str] = []
            for b_i, vm in zip(b_idx_arr, vm_arr):
                bi = int(b_i)
                name = bus_names_mc[bi]
                vm_f = float(vm)
                if not math.isfinite(vm_f):
                    excluded_buses.append(name)
                    continue
                bus_vm[name] = round(vm_f, 5)
                if vm_f > v_hi_mc or vm_f < v_lo_mc:
                    viol_buses.append(name)

            viol_lines: list[str] = []
            if not net_work.res_line.empty:
                ll_arr = net_work.res_line["loading_percent"].to_numpy(dtype=np.float64, copy=False)
                l_mask = ll_arr > l_lim_mc
                if np.any(l_mask):
                    viol_lines = [line_names_mc[int(li)] for li in net_work.res_line.index.to_numpy()[l_mask]]

            viol_trafos: list[str] = []
            if not net_work.res_trafo.empty:
                tl_arr = net_work.res_trafo["loading_percent"].to_numpy(dtype=np.float64, copy=False)
                t_mask = tl_arr > t_lim_mc
                if np.any(t_mask):
                    viol_trafos = [trafo_names_mc[int(ti)] for ti in net_work.res_trafo.index.to_numpy()[t_mask]]

            out_chunk.append((i, {
                "viol_buses": viol_buses,
                "viol_lines": viol_lines,
                "viol_trafos": viol_trafos,
                "bus_vm": bus_vm,
                "excluded_buses": excluded_buses,
                "total_violations": len(viol_buses) + len(viol_lines) + len(viol_trafos),
            }))
        return out_chunk

    # Run chunks in parallel: 1 net copy per worker (zero per-sample deepcopy).
    # If a caller/test monkeypatched `_run_probabilistic_sample`, honor the override.
    raw_results: list[dict | None] = [None] * n
    n_workers = min(n, 8)
    if _run_probabilistic_sample is _DEFAULT_RUN_PROBABILISTIC_SAMPLE:
        chunks = [list(range(w, n, n_workers)) for w in range(n_workers)]
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for chunk_res in pool.map(_run_mc_chunk, chunks):
                for idx_i, res_i in chunk_res:
                    raw_results[idx_i] = res_i
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = {
                pool.submit(
                    _run_probabilistic_sample,
                    np.where(renewable_mask, float(sgen_mults[i]), 1.0), float(load_mults[i]),
                    net_base,
                    sgen_p_base, sgen_p_ceiling, sgen_p_max,
                    request.vm_upper_pu, request.vm_lower_pu,
                    request.max_line_loading_pct, request.max_trafo_loading_pct,
                ): i
                for i in range(n)
            }
            for future in as_completed(futures):
                raw_results[futures[future]] = future.result()

    converged = [r for r in raw_results if r is not None]
    n_converged = len(converged)
    if n_converged == 0:
        raise HTTPException(status_code=500, detail="All Monte Carlo samples failed to converge.")

    # --- Aggregate ---
    bus_viol_counts: dict[str, int] = {}
    line_viol_counts: dict[str, int] = {}
    trafo_viol_counts: dict[str, int] = {}
    bus_vm_samples: dict[str, list[float]] = {}
    total_viol_dist: list[int] = []
    any_violation_count = 0

    for r in converged:
        # Each name once per sample. Several buses can share a display name
        # (one real network has four called "Værket A_aux"), and counting each
        # of them made a "probability" of 5.0. Shared names are reported
        # together: the probability that any element of that name violates.
        for name in set(r["viol_buses"]):
            bus_viol_counts[name] = bus_viol_counts.get(name, 0) + 1
        for name in set(r["viol_lines"]):
            line_viol_counts[name] = line_viol_counts.get(name, 0) + 1
        for name in set(r["viol_trafos"]):
            trafo_viol_counts[name] = trafo_viol_counts.get(name, 0) + 1
        for bname, vm in r["bus_vm"].items():
            bus_vm_samples.setdefault(bname, []).append(vm)
        total_viol_dist.append(r["total_violations"])
        if r["total_violations"] > 0:
            any_violation_count += 1

    def _to_prob(d: dict) -> dict:
        return dict(sorted(
            {k: round(v / n_converged, 4) for k, v in d.items()}.items(),
            key=lambda x: x[1], reverse=True,
        ))

    # Voltage P5 / P50 / P95 per bus — the estimator the robust study uses
    # (linear interpolation). Picked by index with uneven offsets, P50 was the
    # lower middle value and P5 and P95 were not symmetric.
    voltage_percentiles: dict[str, dict] = {}
    for bname, vm_list in bus_vm_samples.items():
        p5, p50, p95 = np.percentile(vm_list, [5, 50, 95])
        voltage_percentiles[bname] = {"p5": round(float(p5), 5), "p50": round(float(p50), 5),
                                      "p95": round(float(p95), 5)}

    max_viol = max(total_viol_dist) if total_viol_dist else 0
    viol_histogram = {k: total_viol_dist.count(k) for k in range(max_viol + 1)}

    # Buses with no finite voltage in any sample. Reported rather than
    # dropped silently, so a caller can tell "this bus is secure" apart from
    # "this bus was never assessed" — the same distinction the OPF endpoints
    # make with excluded_buses_post_opf.
    excluded_bus_names = sorted({
        name for r in converged for name in r.get("excluded_buses") or ()
    })
    excluded_buses = [
        {"bus_name": name,
         "reason": "out_of_service" if name in out_of_service_names else "non_finite_voltage"}
        for name in excluded_bus_names
    ]

    return {
        "timestamp": ts,
        "data_source": _dataset_label(request),
        "n_samples": n,
        "n_converged": n_converged,
        "n_non_converged": n - n_converged,
        "excluded_buses": excluded_buses,
        "excluded_bus_count": len(excluded_buses),
        # A sample whose power flow does not converge counts as a violation
        # (most often a voltage collapse); dropped, the risk read lower than the
        # samples showed. The figures below it are over the converged samples,
        # where elements can be judged.
        "p_any_violation": round((any_violation_count + n - n_converged) / n, 4),
        "per_sample_figures_over": f"the {n_converged} converged samples",
        "expected_violations": round(sum(total_viol_dist) / n_converged, 3),
        "bus_violation_probability": _to_prob(bus_viol_counts),
        "line_violation_probability": _to_prob(line_viol_counts),
        "trafo_violation_probability": _to_prob(trafo_viol_counts),
        "voltage_percentiles": voltage_percentiles,
        "violation_count_histogram": viol_histogram,
        "renewables_uncertain": renewables_note,
        "samples_summary": {
            "sgen_mean": 1.0,
            "sgen_sigma": request.sgen_sigma,
            "load_mean": 1.0,
            "load_sigma": request.load_sigma,
        },
        "thresholds": {
            "vm_upper_pu": request.vm_upper_pu,
            "vm_lower_pu": request.vm_lower_pu,
            "max_line_loading_pct": request.max_line_loading_pct,
            "max_trafo_loading_pct": request.max_trafo_loading_pct,
        },
    }


def _window_index(timestamps: list, prefix: str | None, label: str, source: str,
                  *, last: bool, default: int) -> int:
    """Index of the first (or last) timestamp starting with `prefix`.

    `default` when no bound was given; HTTP 404 when one was given and nothing
    matches — never a silent substitute.
    """
    if prefix is None or not str(prefix).strip():
        return default
    prefix = str(prefix).strip().replace("T", " ")
    matched = [i for i, t in enumerate(timestamps) if t.startswith(prefix)]
    if not matched:
        # A moment between two of the data's: the one that holds it (said in the result).
        snapped = _snap_to_tick(prefix, "end" if last else "start", timestamps)
        if snapped is not None:
            return timestamps.index(snapped)
        span = f"{timestamps[0]} to {timestamps[-1]}" if timestamps else "no data"
        raise HTTPException(
            status_code=404,
            detail=f"{label} {prefix!r} matches no timestamp in the {source} ({span}).",
        )
    return matched[-1] if last else matched[0]


_DISPLAY_NAMES = {
    "bus": _bus_display_name,
    "line": _line_display_name,
    "trafo": _trafo_display_name,
}


def _resolution_http(exc: "rv.ResolveError") -> HTTPException:
    """A failed lookup as an HTTP error: nothing found is 404; an ambiguity, or
    a name that is not an element (the external grid), is 400 — the message
    lists the candidates or the closest names, for the caller to correct."""
    return HTTPException(status_code=404 if exc.reason == "not_found" else 400, detail=str(exc))


def _resolve_element(net, etype: str, tbl, name: str) -> tuple[int, str]:
    """(index, display name) for a bus, line or transformer named by the agent
    — by any name it answers to (`resolve.find`): its label, with or without
    its tag, the tag alone, its ends, its index."""
    try:
        found = rv.find(net, name, (etype,))
    except rv.ResolveError as exc:
        raise _resolution_http(exc) from None
    return found.idx, found.label


@app.post("/api/grid/element_timeseries")
@_off_event_loop
async def element_timeseries_scan(request: ElementTimeseriesRequest):
    """Scan a time range and return the evolution of one specific element.

    Iterates through timestamps in [start, end) **without** mutating
    ``app_data["current_index"]``.  Runs ``pp.runpp`` at each tick and
    extracts the requested element's key metrics.

    Supported element types and returned series keys
    -------------------------------------------------
    ``bus``   → vm_pu, p_mw, q_mvar
    ``line``  → loading_percent, p_from_mw, i_ka
    ``trafo`` → loading_percent, p_hv_mw, q_hv_mvar
    """
    (request.vm_lower_pu, request.vm_upper_pu,
     request.max_line_loading_pct, request.max_trafo_loading_pct) = _effective_thresholds(request)
    all_timestamps, ets_measurements, ets_source = _window_dataset(request.data_source)
    n = len(all_timestamps)
    default_start = app_data["current_index"] if ets_source == "measurements" else 0

    # ---- resolve the window --------------------------------------------------
    # A window bound that matches nothing is an error. It used to fall back to
    # the simulation clock (start) or the end of the data (end), so asking for
    # 2022-01-02 returned a series from 2000-01-01 described as the day asked.
    start = _window_index(all_timestamps, request.start_timestamp, "start_timestamp",
                          ets_source, last=False, default=default_start)
    end = _window_index(all_timestamps, request.end_timestamp, "end_timestamp",
                        ets_source, last=True, default=n - 1) + 1
    if end <= start:
        raise HTTPException(
            status_code=400,
            detail=f"end_timestamp ({request.end_timestamp}) is before start "
                   f"({all_timestamps[start]}).",
        )

    if request.n_steps is not None:
        end = min(start + request.n_steps, end)

    indices = list(range(start, end, max(1, request.step_size)))

    # ---- locate the element ------------------------------------------------
    etype = request.element_type.lower().strip()
    net_ref = _net_for(request)

    if etype == "bus":
        tbl = net_ref.bus
    elif etype == "line":
        tbl = net_ref.line
    elif etype == "trafo":
        tbl = net_ref.trafo
    else:
        raise HTTPException(
            status_code=400,
            detail=f"element_type must be 'bus', 'line', or 'trafo'; got '{request.element_type}'.",
        )

    elem_idx, elem_name = _resolve_element(net_ref, etype, tbl, request.element_name)

    # ---- prepare series containers -----------------------------------------
    out_timestamps: list[str] = []
    if etype == "bus":
        series: dict[str, list] = {"vm_pu": [], "p_mw": [], "q_mvar": []}
        primary_metric = "vm_pu"
    elif etype == "line":
        series = {"loading_percent": [], "p_from_mw": [], "i_ka": []}
        primary_metric = "loading_percent"
    else:
        series = {"loading_percent": [], "p_hv_mw": [], "q_hv_mvar": []}
        primary_metric = "loading_percent"

    # ---- scan --------------------------------------------------------------
    # Non-converged ticks are reported, not silently dropped (see worst case).
    non_converged: list[str] = []
    for idx in indices:
        ts = all_timestamps[idx]
        try:
            net_copy = copy.deepcopy(_net_for(request))
            meas = prepare_measurement_df(ets_measurements[ts])
            net_copy, _ = _assign_tick(net_copy, meas, ts, ets_measurements)
            if request.load_scaling_factor != 1.0:
                _scale_loads(net_copy, request.load_scaling_factor)
            pp.runpp(net_copy, algorithm="nr", numba=False)
        except HTTPException:
            raise  # a request error (unknown network, profile) is not a non-converged tick
        except Exception:
            non_converged.append(ts)
            continue

        out_timestamps.append(ts)
        if etype == "bus":
            series["vm_pu"].append(round(float(net_copy.res_bus.at[elem_idx, "vm_pu"]), 5))
            series["p_mw"].append(round(float(net_copy.res_bus.at[elem_idx, "p_mw"]), 4))
            series["q_mvar"].append(round(float(net_copy.res_bus.at[elem_idx, "q_mvar"]), 4))
        elif etype == "line":
            series["loading_percent"].append(
                round(float(net_copy.res_line.at[elem_idx, "loading_percent"]), 2))
            series["p_from_mw"].append(
                round(float(net_copy.res_line.at[elem_idx, "p_from_mw"]), 4))
            series["i_ka"].append(
                round(float(net_copy.res_line.at[elem_idx, "i_ka"]), 5))
        else:  # trafo
            series["loading_percent"].append(
                round(float(net_copy.res_trafo.at[elem_idx, "loading_percent"]), 2))
            series["p_hv_mw"].append(
                round(float(net_copy.res_trafo.at[elem_idx, "p_hv_mw"]), 4))
            series["q_hv_mvar"].append(
                round(float(net_copy.res_trafo.at[elem_idx, "q_hv_mvar"]), 4))

    if not out_timestamps:
        raise HTTPException(
            status_code=500,
            detail="No timestamps could be processed for the requested element.",
        )

    return {
        "element_type": etype,
        "element_name": elem_name,
        "element_index": elem_idx,
        "primary_metric": primary_metric,
        "timestamps": out_timestamps,
        "series": series,
        "n_scanned": len(out_timestamps),
        "n_non_converged": len(non_converged),
        "non_converged_timestamps": non_converged[:50],
        "start_timestamp": out_timestamps[0],
        "end_timestamp": out_timestamps[-1],
        "thresholds": {
            "vm_upper_pu": request.vm_upper_pu,
            "vm_lower_pu": request.vm_lower_pu,
            "max_line_loading_pct": request.max_line_loading_pct,
            "max_trafo_loading_pct": request.max_trafo_loading_pct,
        },
    }


def _supply_lost(net, element_type: str, element_index: int) -> dict:
    """Which buses the outage leaves without a path to a source.

    Answers the question an operator actually asks of a contingency — "what
    goes dark" — which the violation table cannot. Zero violations does not
    mean nothing was islanded: an unsupplied bus has no voltage to violate.

    Without this the agent had no way to answer it and tried to walk the
    network one lookup at a time, exhausting its turn budget before saying
    anything. Computing it here costs one graph traversal.
    """
    try:
        import pandapower.topology as top

        unsupplied = sorted(int(b) for b in top.unsupplied_buses(net))
    except Exception:  # noqa: BLE001
        return {"supply_analysis": "unavailable for this network"}

    named = [_bus_display_name(net, b) for b in unsupplied]
    # Loads are what an operator means by "loses supply"; a de-energised bus
    # with nothing on it is not an outage anyone notices.
    affected_load_mw = 0.0
    if not net.load.empty and "bus" in net.load.columns:
        cut = net.load[net.load["in_service"].astype(bool) & net.load["bus"].astype(int).isin(unsupplied)]
        scale = cut["scaling"].fillna(1.0) if "scaling" in cut.columns else 1.0
        affected_load_mw = float((cut["p_mw"] * scale).sum())

    return {
        "unsupplied_buses": named,
        "unsupplied_bus_count": len(named),
        "unsupplied_load_mw": round(affected_load_mw, 4),
        "supply_analysis": (
            "Every bus keeps a path to a source; nothing is islanded."
            if not named else
            f"{len(named)} bus(es) lose their path to a source with "
            f"{element_type} {element_index} out."
        ),
    }


def _restoring_ties(intact, network: str | None, element_type: str, element_index: int, limits: dict) -> list[dict]:
    """The normally open ties that could restore what an outage cuts off, each
    checked with a power flow on `intact` (the study's network at its moment,
    before the outage): what closing it restores, the lowest voltage, the
    highest loading, the study's limits broken (`_tie_checker`)."""
    try:
        import pandapower.topology as top
        before = {int(b) for b in top.unsupplied_buses(intact)}
        outaged = copy.deepcopy(intact)
        outaged[element_type].at[element_index, "in_service"] = False
        lost = {int(b) for b in top.unsupplied_buses(outaged)} - before
        if not lost:
            return []
        names = {(b["element_type"], b["index"]): b["name"] for b in _semantics(network)["branches"]}
        check = _tie_checker(intact, at_tick=True, limits=limits)
        return [check({"etype": element_type, "index": int(element_index)}, switch, label, lost)
                for switch, label in sem.tie_switches(intact, names, lost)[:sem.MAX_TIES_CHECKED]]
    except Exception as exc:  # noqa: BLE001 — the outage's result stands without the ties
        print(f"[contingency] Restoring ties not checked: {exc}")
        return []


@app.post("/api/contingency/simulate")
@_off_event_loop
async def simulate_contingency(request: ContingencyRequest):
    """Single-element N-1 outage simulation *without* corrective action.

    Takes one specific line or transformer out of service, runs the
    power flow, and reports whatever violations appear. Used by the
    *"Simulate Single Outage"* button in the UI.

    For the full sweep across every line + transformer, use
    ``/api/contingency/simulate_all`` instead — it is ~40× cheaper
    than calling this endpoint in a loop.

    No optimization is performed — see ``/api/contingency/optimize`` for
    the cure-the-blackout variant.
    """
    _check_outage_element(request.element_type, request.element_index, _net_for(request))

    applied = None
    if request.option:
        # The outage with a corrective option applied: at its moment, or held to a later one.
        stored, option, request, held = _option_context(request, later=True)
        applied = (stored, option, held)
    current_ts = _resolve_tick(request.data_source, request.timestamp)
    net_copy = copy.deepcopy(_net_for(request))
    measurement_prod_cons = prepare_measurement_df(_lookup_measurement_df(current_ts, request.data_source))

    net_copy, _ = _assign_tick(net_copy, measurement_prod_cons, current_ts, _dataset_of(request))
    _scale_loads(net_copy, request.load_scaling_factor)
    if applied:
        _apply_stored_option(net_copy, applied[0], applied[1], held=applied[2])

    def echoed(result: dict) -> dict:
        return {**result, "option": _option_echo(applied[0], applied[1], current_ts, applied[2])} if applied else result

    intact = copy.deepcopy(net_copy)          # before the outage: where a restoring tie is checked from
    if request.element_type == "line":
        net_copy.line.at[request.element_index, "in_service"] = False
    elif request.element_type == "trafo":
        net_copy.trafo.at[request.element_index, "in_service"] = False

    try:
        # The screen's tolerance (solver precision), so one outage reads the same here and in the screen.
        df_results_ca, _ = ca.contingency_assessment_single(
            net_copy, request.element_type, request.element_index, current_ts,
            vm_lower=request.vm_lower_pu - _SCREEN_VM_TOL,
            vm_upper=request.vm_upper_pu + _SCREEN_VM_TOL,
            max_line_loading_pct=request.max_line_loading_pct + _SCREEN_LOADING_TOL,
            max_trafo_loading_pct=request.max_trafo_loading_pct + _SCREEN_LOADING_TOL,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed: {str(e)}")
    supply = _supply_lost(net_copy, request.element_type, request.element_index)
    # Load cut off is not a limit violation, but the outage is not secure.
    cuts_load = (supply.get("unsupplied_load_mw") or 0.0) > 1e-6
    if cuts_load:
        ties = _restoring_ties(intact, getattr(request, "network", None), request.element_type,
                               request.element_index, _thresholds_used(request))
        if ties:
            supply["ties_that_could_restore"] = ties
            supply["ties_checked_by"] = ("a power flow per normally open tie at this moment, with the element "
                                         "out and the tie closed, against this study's limits")

    if isinstance(df_results_ca, list): df_results_ca = pd.DataFrame(df_results_ca)

    # The engine returns an empty violation table when the post-outage power
    # flow does not converge, which this endpoint used to report as secure —
    # an outage that collapses the system, presented as harmless.
    if not getattr(net_copy, "converged", True):
        return echoed({"timestamp": current_ts, "system_secure": False, "converged": False,
                "total_violations": None, "violations": [],
                "message": "The power flow did not converge after this outage — the "
                           "system has no stable operating point without this element. "
                           "Treat it as insecure.",
                "data_source": _dataset_label(request),
                "thresholds_used": _thresholds_used(request),
                **supply})

    if df_results_ca.empty:
        return echoed({"timestamp": current_ts, "system_secure": not cuts_load, "total_violations": 0,
                "violations": [],
                **({"message": f"No limit breaks, but the outage cuts off {supply['unsupplied_load_mw']:g} MW of "
                               "load: not secure."} if cuts_load else {}),
                "data_source": _dataset_label(request),
                "thresholds_used": _thresholds_used(request),
                **supply})

    element_names = []
    for _, row in df_results_ca.iterrows():
        v_idx = int(row["violation_element_index"])
        if row["violation_type"] == "bus_vm_pu":
            name = _bus_display_name(net_copy, v_idx)
        elif row["violation_type"] == "line_loading":
            name = _line_display_name(net_copy, v_idx)
        elif row["violation_type"] == "trafo_loading":
            name = _trafo_display_name(net_copy, v_idx)
        else:
            name = f"Element_{v_idx}"
        element_names.append(name)

    df_results_ca["element_name"] = element_names
    df_results_ca["timestamp"] = df_results_ca["timestamp"].astype(str)

    # Placeholder: publish_ca_results(df_results_ca, current_ts, topic="topic6913"...)

    rows = df_results_ca.to_dict(orient="records")
    temporary = _with_temporary_limits(rows, net_copy)
    return echoed({"timestamp": current_ts, "system_secure": False, "total_violations": len(df_results_ca),
            "violations": rows, **temporary,
            "data_source": _dataset_label(request),
            "thresholds_used": _thresholds_used(request),
            **supply})


_SCREEN_VM_TOL, _SCREEN_LOADING_TOL = 1e-4, 0.01      # p.u., % — solver precision, not a violation


def _temporary_limits(net) -> dict:
    """{(table, index): [{"type", "held_for_s", "limit_pct"}…], longest first} — the temporary limits (TATL) a CIM
    model states for each line and transformer, as a share of its permanent limit (PATL, the rating the loadings
    are a percentage of). Empty for a network that did not come as CIM. Kept per network."""
    cim = _cim_model()
    if cim is None:
        return {}
    key = (app_data.get("loaded_fingerprint"), id(cim))
    kept = app_data.get("_temporary_limits")
    if kept and kept[0] == key:
        return kept[1]
    out: dict = {}
    for table in ("line", "trafo"):
        df = net[table] if table in net else None
        if df is None or not len(df) or "origin_id" not in df.columns:
            continue
        for i in df.index:
            own = sem._origin(net, table, i)
            if not own:
                continue
            by_kind: dict = {}
            for lim in cim.limits(own):
                if lim.get("value") is None:
                    continue
                by_kind.setdefault(lim["kind"], []).append(lim)
            ratings = []
            for kind, lims in by_kind.items():
                patl = next((x["value"] for x in lims if x["permanent"]), None)
                if not patl:
                    continue
                for x in lims:
                    temporary = not x["permanent"] and (x.get("limit_type") in (None, "tatl")) and x.get("duration_s")
                    if temporary and x["value"] > patl:
                        ratings.append({"type": x.get("type") or "TATL", "held_for_s": float(x["duration_s"]),
                                        "limit_pct": round(100.0 * x["value"] / patl, 2)})
            if ratings:
                out[(table, int(i))] = sorted(ratings, key=lambda r: -r["held_for_s"])
    app_data["_temporary_limits"] = (key, out)
    return out


def _with_temporary_limits(rows: list[dict], net) -> dict:
    """Each loading violation above its permanent limit, against the model's temporary limits (in place): the
    longest it may be held (`temporary_limit`) or `beyond_temporary_limits`; and the time left to act — the
    shortest over the violations (0: one is beyond every temporary limit). Empty when the model states none."""
    limits = _temporary_limits(net)
    if not limits:
        return {}
    shortest = None
    for row in rows:
        table = {"line_loading": "line", "trafo_loading": "trafo"}.get(row.get("violation_type"))
        ratings = limits.get((table, int(row.get("violation_element_index", -1)))) if table else None
        value = row.get("value")
        if not ratings or value is None or float(value) <= 100.0:
            continue
        fits = [r for r in ratings if float(value) <= r["limit_pct"]]
        if fits:
            best = max(fits, key=lambda r: r["held_for_s"])
            row["temporary_limit"] = {**best, "basis": "stated", "from": "the model's temporary limit"}
            held = best["held_for_s"]
        else:
            row["beyond_temporary_limits"] = True
            held = 0.0
        shortest = held if shortest is None else min(shortest, held)
    if shortest is None:
        return {}
    return {"time_to_act_s": shortest,
            "temporary_limits_note": ("Above its permanent limit, a line or transformer may be held up to the "
                                      "model's temporary limit for as long as that limit says (TATL): "
                                      "`time_to_act_s` is the shortest of these over the violations — 0 means one "
                                      "is beyond every temporary limit and needs action at once.")}


def _load_cut_off(net) -> tuple[list[str], float]:
    """After a power flow: the in-service buses it left without a voltage — no
    path to a source — that carry load, and that load (MW). An unsupplied bus
    has no voltage to violate, so the violation table alone reads such an
    outage as harmless."""
    if net.res_bus.empty or net.load.empty:
        return [], 0.0
    live = set(net.bus.index[net.bus["in_service"].astype(bool)])
    dark = live & set(net.res_bus.index[net.res_bus["vm_pu"].isna()])
    if not dark:
        return [], 0.0
    loads = net.load[net.load["in_service"].astype(bool) & net.load["bus"].isin(dark)]
    scale = loads["scaling"].fillna(1.0) if "scaling" in loads.columns else 1.0
    per_bus = (loads["p_mw"] * scale).groupby(loads["bus"]).sum()
    per_bus = per_bus[per_bus > 1e-6]
    return [_bus_display_name(net, int(b)) for b in per_bus.index], round(float(per_bus.sum()), 4)


def _ptdf_lodf_screen_lines(net_solved, max_line_loading_pct: float, margin_pct: float = 15.0) -> set[int] | None:
    """Optional DC PTDF/LODF fast thermal screen for large networks: returns indices
    of in-service lines whose estimated post-outage flow could exceed
    `(max_line_loading_pct - margin_pct)` or whose outage could disconnect a bus
    (LODF singular). Returns None if PTDF/LODF cannot be computed (fall back to full AC)."""
    try:
        from pandapower.pypower.makeLODF import makeLODF
        from pandapower.pypower.makePTDF import makePTDF
        ppc = net_solved._ppc["internal"]
        base_mva = float(ppc["baseMVA"])
        ptdf = makePTDF(base_mva, ppc["bus"], ppc["branch"])
        lodf = makeLODF(ppc["branch"], ptdf)
        f_br, _t_br = net_solved._pd2ppc_lookups["branch"]["line"]
        br_status = net_solved._ppc["branch"][:, 10].astype(bool)
        br_cumsum = np.cumsum(br_status) - 1
        line_indices = list(net_solved.line.index)
        p_base = np.zeros(len(ppc["branch"]), dtype=np.float64)
        s_lim = np.full(len(ppc["branch"]), np.inf, dtype=np.float64)
        line_int_map: dict[int, int] = {}
        for pos, pp_idx in enumerate(line_indices):
            br_ppc = f_br + pos
            if br_ppc < len(br_status) and br_status[br_ppc]:
                ib = int(br_cumsum[br_ppc])
                line_int_map[int(pp_idx)] = ib
                pf = float(net_solved.res_line.at[pp_idx, "p_from_mw"])
                p_base[ib] = pf if math.isfinite(pf) else 0.0
                load_pct = float(net_solved.res_line.at[pp_idx, "loading_percent"])
                if load_pct > 1e-3 and abs(pf) > 1e-6:
                    s_lim[ib] = abs(pf) / (load_pct / 100.0)
        threshold = max(0.0, float(max_line_loading_pct) - margin_pct) / 100.0
        flagged: set[int] = set()
        for pp_idx, ib in line_int_map.items():
            col = lodf[:, ib]
            if not np.all(np.isfinite(col)):
                flagged.add(pp_idx)
                continue
            post_p = np.abs(p_base + col * p_base[ib])
            post_p[ib] = 0.0
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = post_p / s_lim
            if np.any(ratio >= threshold):
                flagged.add(pp_idx)
        return flagged
    except Exception:  # noqa: BLE001
        return None


def _n1_sweep(net_copy, current_ts: str, vm_lower: float, vm_upper: float,
              max_line_loading_pct: float, max_trafo_loading_pct: float, only: set | None = None,
              fast_screen: bool = False) -> dict:
    """Every single outage of an in-service line or transformer, one power
    flow each, on `net_copy` as prepared (an operating point, maybe a dispatch
    applied, maybe a branch already out). Returns the counts, the violation
    rows (each with its `outage_cause`), the outages that did not converge, and
    the outages that cut load off (`outages_disconnecting_load`: buses and MW) —
    not limit violations, but not secure either."""
    if not getattr(net_copy, "converged", False) or net_copy.res_bus.empty:
        try:
            pp.runpp(net_copy, algorithm="nr", numba=False)
        except Exception:  # noqa: BLE001
            pass

    live_buses = net_copy.bus.index[net_copy.bus["in_service"].astype(bool)]
    outage_items: list[tuple[str, int]] = []
    for el_type, table, ends in (("line", net_copy.line, ("from_bus", "to_bus")),
                                 ("trafo", net_copy.trafo, ("hv_bus", "lv_bus"))):
        live = table["in_service"].astype(bool) & table[ends[0]].isin(live_buses) & table[ends[1]].isin(live_buses)
        for idx in table.index[live]:
            ii = int(idx)
            if only is not None and (el_type, ii) not in only:
                continue
            outage_items.append((el_type, ii))

    total_tested = len(outage_items)
    if fast_screen and total_tested > 50 and only is None:
        flagged_lines = _ptdf_lodf_screen_lines(net_copy, max_line_loading_pct)
        if flagged_lines is not None:
            outage_items = [(et, ii) for et, ii in outage_items if et != "line" or ii in flagged_lines]

    bus_names = {int(i): _bus_display_name(net_copy, int(i)) for i in net_copy.bus.index}
    line_names = {int(i): _line_display_name(net_copy, int(i)) for i in net_copy.line.index}
    trafo_names = {int(i): _trafo_display_name(net_copy, int(i)) for i in net_copy.trafo.index}

    def _run_outage_chunk(chunk: list[tuple[str, int]], shared_net=None):
        net_w = shared_net if shared_net is not None else copy.deepcopy(net_copy)
        c_violations: list[dict] = []
        c_outages_with_viol = 0
        c_non_conv: list[str] = []
        c_disc: list[dict] = []
        for el_type, idx in chunk:
            table = net_w.line if el_type == "line" else net_w.trafo
            oc_name = line_names[idx] if el_type == "line" else trafo_names[idx]
            table.at[idx, "in_service"] = False
            try:
                df_results_ca, _ = ca.contingency_assessment_single(
                    net_w, el_type, idx, current_ts,
                    vm_lower=vm_lower - _SCREEN_VM_TOL,
                    vm_upper=vm_upper + _SCREEN_VM_TOL,
                    max_line_loading_pct=max_line_loading_pct + _SCREEN_LOADING_TOL,
                    max_trafo_loading_pct=max_trafo_loading_pct + _SCREEN_LOADING_TOL,
                )
            except Exception:
                table.at[idx, "in_service"] = True
                c_non_conv.append(oc_name)
                continue
            converged = getattr(net_w, "converged", True)
            lost_buses, lost_mw = _load_cut_off(net_w) if converged else ([], 0.0)
            table.at[idx, "in_service"] = True
            if not converged:
                c_non_conv.append(oc_name)
                continue
            if lost_buses:
                c_disc.append({"outage": oc_name, "buses": lost_buses, "load_mw": lost_mw})
            if isinstance(df_results_ca, list):
                df_results_ca = pd.DataFrame(df_results_ca)
            if df_results_ca.empty:
                continue
            c_outages_with_viol += 1
            v_types = df_results_ca["violation_type"].tolist()
            v_idxs = df_results_ca["violation_element_index"].tolist()
            element_names = [
                (bus_names.get(int(vi)) if vt == "bus_vm_pu"
                 else line_names.get(int(vi)) if vt == "line_loading"
                 else trafo_names.get(int(vi)) if vt == "trafo_loading"
                 else f"Element_{int(vi)}") or f"Element_{int(vi)}"
                for vt, vi in zip(v_types, v_idxs)
            ]
            df_results_ca["element_name"] = element_names
            df_results_ca["timestamp"] = df_results_ca["timestamp"].astype(str)
            df_results_ca["outage_cause"] = oc_name
            if "value" in df_results_ca.columns:
                df_results_ca["value"] = df_results_ca["value"].round(3)
            c_violations.extend(df_results_ca.to_dict(orient="records"))
        return c_violations, c_outages_with_viol, c_non_conv, c_disc

    all_violations: list[dict] = []
    outages_with_violations = 0
    non_converged_outages: list[str] = []
    disconnecting: list[dict] = []

    if len(outage_items) > 50:
        n_workers = min(8, os.cpu_count() or 4, max(2, len(outage_items) // 16))
        chunk_size = math.ceil(len(outage_items) / n_workers)
        chunks = [outage_items[k:k + chunk_size] for k in range(0, len(outage_items), chunk_size)]
        with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
            for c_v, c_owv, c_nc, c_d in pool.map(_run_outage_chunk, chunks):
                all_violations.extend(c_v)
                outages_with_violations += c_owv
                non_converged_outages.extend(c_nc)
                disconnecting.extend(c_d)
    else:
        all_violations, outages_with_violations, non_converged_outages, disconnecting = _run_outage_chunk(
            outage_items, shared_net=net_copy
        )

    temporary = _with_temporary_limits(all_violations, net_copy)
    return {"total_outages_tested": total_tested, "total_outages_causing_violations": outages_with_violations,
            "total_violations": len(all_violations), "violations": all_violations, **temporary,
            "non_converged_outages": non_converged_outages,
            "total_outages_disconnecting_load": len(disconnecting), "outages_disconnecting_load": disconnecting}


@app.post("/api/contingency/simulate_all")
@_off_event_loop
async def simulate_all_contingencies(request: ContingencySweepRequest):
    """Full N-1 sweep in a single backend call.

    Equivalent to calling ``/api/contingency/simulate`` once per line and
    once per transformer, but condensed into one HTTP round-trip and
    one ``deepcopy`` of the base net. This replaces the frontend's
    40-iteration Python loop, which previously caused a ~6-second stall
    on the UI every time the user clicked *Simulate All Contingencies*.

    Pipeline
    --------
    1. Deep-copy the base net and apply measurements + load scaling **once**
       (and renewable scaling, then a corrective option if one is named).
    2. ``_n1_sweep``: for each in-service line and transformer whose buses are
       in service, switch it out, run the power flow, tag the violations with
       their ``outage_cause``, note the load the outage cuts off, restore it.

    Response shape
    --------------
    ``{
        timestamp: str,
        total_outages_tested: int,
        total_outages_causing_violations: int,
        total_violations: int,
        system_n1_secure: bool,   # no violation, no failed power flow, no load cut off
        non_converged_outages: [str],
        outages_disconnecting_load: [ {outage, buses, load_mw} ],
        violations: [ {..., outage_cause: "LINE 3", element_name, value, ...} ]
     }``.

    Notes
    -----
    * Uses one shared ``net_copy`` and toggles ``in_service`` rather than
      re-copying per iteration. The CA engine is read-only w.r.t.
      anything else on the net, so this is safe.
    * An outage whose power flow fails (or whose assessment raises) is listed
      in ``non_converged_outages`` and makes the system not N-1 secure — never
      counted as zero violations.
    """
    chosen = None
    # Network comparisons call this with a plain GridRequest: no option there.
    if getattr(request, "option", None):
        # At the option's own network and load level — at its moment, or a
        # later one with its set-points held.
        stored, option, request, held = _option_context(request, later=True)
        chosen = (stored, option, held)

    current_ts = _resolve_tick(request.data_source, request.timestamp)
    net_copy = copy.deepcopy(_net_for(request))
    measurement_prod_cons = prepare_measurement_df(_lookup_measurement_df(current_ts, request.data_source))

    net_copy, _ = _assign_tick(net_copy, measurement_prod_cons, current_ts, _dataset_of(request))
    _scale_loads(net_copy, request.load_scaling_factor)
    # Renewable scaling first: an option's dispatch, applied next, is the
    # option's own and is not rescaled.
    if request.sgen_scaling_factor != 1.0:
        _scale_renewables(net_copy, request.sgen_scaling_factor)
    screened_with = None
    if chosen:
        stored, option, held = chosen
        # An option computed after an outage keeps it out, and the sweep
        # screens every further one (N-1-1).
        _apply_stored_option(net_copy, stored, option, held=held)
        screened_with = _option_echo(stored, option, current_ts, held,
                                     screen="N-1-1" if stored.get("outage") else "N-1")

    only, scope = None, None
    asked = getattr(request, "scope", None)        # other studies call the sweep with a plain GridRequest
    if asked:
        try:
            only, covers = sem.scope_branches(_semantics(getattr(request, "network", None)), asked)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        scope = {"asked": asked, "covers": covers, "outages_in_scope": len(only),
                 "note": "Only these outages were tested; violations are looked for in the whole network."}
    sweep = _n1_sweep(net_copy, current_ts, request.vm_lower_pu, request.vm_upper_pu,
                      request.max_line_loading_pct, request.max_trafo_loading_pct, only=only)
    all_violations, non_converged_outages = sweep["violations"], sweep["non_converged_outages"]
    total_tested, outages_with_violations = sweep["total_outages_tested"], sweep["total_outages_causing_violations"]
    disconnecting = sweep["outages_disconnecting_load"]

    return {
        **({"scope": scope} if scope else {}),
        "timestamp": current_ts,
        "total_outages_tested": total_tested,
        "total_outages_causing_violations": outages_with_violations,
        "total_violations": len(all_violations),
        "system_n1_secure": len(all_violations) == 0 and not non_converged_outages and not disconnecting,
        "n_non_converged_outages": len(non_converged_outages),
        "non_converged_outages": non_converged_outages,
        # Outages that cut load off: no limit breaks on a bus with no supply, but it is lost.
        "total_outages_disconnecting_load": len(disconnecting),
        "outages_disconnecting_load": disconnecting,
        "violations": all_violations,
        **{k: sweep[k] for k in ("time_to_act_s", "temporary_limits_note") if k in sweep},
        "data_source": _dataset_label(request),
        "thresholds_used": _thresholds_used(request),
        # The corrective option this screen ran with, applied — not the schedule.
        **({"option": screened_with} if screened_with else {}),
    }


@app.post("/api/contingency/optimize")
@_off_event_loop
async def optimize_contingency(request: ContingencyOptimizeRequest):
    """Take one line or transformer out, then find a dispatch that clears the
    violations of the grid without it.

    Pipeline
    1. Copy the network, assign the moment's measurements and scale the
       loads. Transformers stay at the taps of the network as loaded.
    2. The outage, as the N-1 power flows apply it: the element out of
       service, and any bus left without a path to a source out with it
       (its load reported as `load_not_supplied_mw`).
    3. A power flow of the grid without the element: the state the dispatch
       moves from, and the solver's starting point.
    4. The admittances: the intact database without the outaged branch, or
       rebuilt from the post-outage network when a parallel branch shares its
       buses (`_outage_admittances`).
    5. Solve ``flex_engine.optimization_model_base``, then again under the
       network's exchange cap (`_physical_exchange_cap`), as every other
       optimisation does.
    6. Optimal: the dispatch (or the options, with ``options``). Otherwise
       the status, the diagnosis (the exchange the outage would need when only
       the cap fails; `_with_infeasibility_diagnosis` otherwise) and the
       remedies beyond redispatch (`_with_last_resort`).

    Raises
    HTTPException 400 / 404
        An element type other than line or trafo, or an unknown index.
    HTTPException 422
        Set-points outside their unit's range, or no admittances for the
        post-outage network.
    HTTPException 500
        If the Ipopt solver itself raises during the solve.
    """
    _check_outage_element(request.element_type, request.element_index, _net_for(request))

    current_ts = _resolve_tick(request.data_source, request.timestamp)
    net_copy = copy.deepcopy(_net_for(request))
    measurement_prod_cons = prepare_measurement_df(_lookup_measurement_df(current_ts, request.data_source))

    net_copy, _ = _assign_tick(net_copy, measurement_prod_cons, current_ts, _dataset_of(request))
    _scale_loads(net_copy, request.load_scaling_factor)
    # Transformers stay at the taps of the network as loaded — the ones the
    # assessments use and the admittance database was built at; the starting
    # point used to come from a neutral-tap power flow (review 2.2).
    net_base = copy.deepcopy(net_copy)
    # This hour's intact-grid power flow: the fallback "before" when the grid
    # without the element has none (a failed flow leaves NaN). The tables
    # otherwise held the stored network's startup flow, another hour's.
    try:
        pp.runpp(net_base)
    except Exception:  # noqa: BLE001 — NaN results: no fallback, said so where used
        pass

    # The outage, as the N-1 power flows apply it: the element switched out of
    # service, and any bus left without a path to a source switched out with
    # it (its loads unsupplied, its units unavailable). It used to be cut out
    # of the tables and the remaining buses renumbered: a still-meshed bus and
    # its loads could be deleted, lines re-attached to the wrong bus, and the
    # OPF crashed for line 10 and every transformer (code review 5.2).
    modified_net = copy.deepcopy(net_copy)
    outaged = modified_net.line if request.element_type == "line" else modified_net.trafo
    outaged.at[request.element_index, "in_service"] = False
    islanded = sorted(int(b) for b in pp.topology.unsupplied_buses(modified_net))
    if islanded:
        modified_net.bus.loc[islanded, "in_service"] = False
    cut = net_copy.load[net_copy.load["in_service"].astype(bool) & net_copy.load.bus.isin(islanded)]
    lost_load = round(float((cut["p_mw"] * (cut["scaling"].fillna(1.0) if "scaling" in cut.columns else 1.0)).sum()), 4)

    try:
        pp.runpp(modified_net)
    except pp.powerflow.LoadflowNotConverged:
        pass

    # Admittances: the network's full database, as before (the N-1 databases
    # built at startup are identical to it). The OPF only reads the branches
    # still in service, so the outaged one drops out. Building them from the
    # outaged network instead changes results through the transformer taps the
    # database was built at — review 2.2, a separate decision.
    adm = _db_for("full", request)
    if adm is None:
        raise HTTPException(status_code=503, detail="Admittance database not loaded.")
    # A branch with a parallel circuit between the same buses: the database summed them.
    try:
        adm = _outage_admittances(adm, net_copy, modified_net, request.element_type, request.element_index)
    except RuntimeError:
        raise HTTPException(status_code=422, detail=(
            "The outage leaves a parallel circuit whose post-outage admittances could not be built: the power "
            "flow after the outage does not converge."))
    Yff_r, Yff_i, Yft_r, Yft_i = adm["Yff_r"], adm["Yff_i"], adm["Yft_r"], adm["Yft_i"]
    TAPS, trafo_ranges = adm["TAPS"], adm["trafo_ranges"]
    trafo_defaults, branch_to_trafo = adm["trafo_defaults"], adm["branch_to_trafo"]
    islanding = {"islanded_buses": [_bus_display_name(net_copy, b) for b in islanded],
                 "load_not_supplied_mw": lost_load}
    fixed_setpoints, held = _held_at_schedule(net_base, request)
    caps, caps_shown = _branch_caps(net_base, request.branch_limits)

    try:
        results_opt, model_opt = fe.optimization_model_base(
            modified_net, net_base, Yff_r, Yff_i, Yft_r, Yft_i, TAPS, trafo_ranges, trafo_defaults,
            branch_to_trafo,
            opf_vm_lower=request.opf_vm_lower, opf_vm_upper=request.opf_vm_upper,
            lambda_p=request.opf_lambda_p, lambda_q=request.opf_lambda_q,
            pg_max_overrides=request.pg_max_overrides or None,
            pg_min_overrides=request.pg_min_overrides or None,
            min_power_factor=request.opf_min_power_factor,
            current_safety_margin=request.opf_current_safety_margin,
            fixed_setpoints=fixed_setpoints or None,
            branch_limits=caps or None,
            load_flex=_load_flex(modified_net),
        )
    except fe.PinnedOutsideBounds as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Solver crashed: {str(e)}")

    if results_opt is None:
        raise HTTPException(status_code=500, detail=_SOLVER_RAISED)

    tc = getattr(results_opt.solver, "termination_condition", None)
    outage = {"element_type": request.element_type, "element_index": request.element_index,
              "element": (_line_display_name if request.element_type == "line" else _trafo_display_name)(
                  net_copy, request.element_index)}
    # The same exchange limits as every other optimisation: the network's cap
    # on the connection (the flexibility study solves again under it too).
    exchange_cap = _physical_exchange_cap()
    uncapped = None
    # No dispatch from the power flow: proof that none exists, or a second
    # start from the convex relaxation (relaxation.second_look).
    look, found_by_relaxation = None, False
    if tc != TerminationCondition.optimal:
        look = _second_look(model_opt)
        if look["verdict"] == rx.FOUND:
            model_opt, tc, found_by_relaxation = look["model"], TerminationCondition.optimal, True
    if tc == TerminationCondition.optimal:
        uncapped = _exchange_of(model_opt)
        capped, capped_model = solve_constrained_slack_scenario(model_opt, exchange_cap,
                                                                fixed_setpoints=fixed_setpoints or None)
        capped_tc = getattr(getattr(capped, "solver", None), "termination_condition", None)
        if capped_tc != TerminationCondition.optimal:
            look = _second_look(capped_model)
            if look["verdict"] == rx.FOUND:
                capped_model, capped_tc, found_by_relaxation = look["model"], TerminationCondition.optimal, True
        if capped_tc == TerminationCondition.optimal:
            model_opt, uncapped = capped_model, None
        else:
            tc = "cap_infeasible"
    if tc == TerminationCondition.optimal and request.options:
        # Options for the corrective action after the outage: priced against
        # the post-outage schedule, each checked by a power flow of the network
        # without the outaged element.
        result = _flexibility_options(request, current_ts, model_opt, modified_net, net_base,
                                      exchange_cap, held, outage=outage, caps_shown=caps_shown)
        if found_by_relaxation:
            result["found_by_relaxation"] = True
            result["message"] = result.get("message", "") + " " + _FOUND_BY_RELAXATION
        return {**result, "outage": outage, **islanding}
    if tc == TerminationCondition.optimal:
        # Base values from the post-outage power flow (before redispatch), the
        # state the OPF starts from — not `net_base`, the grid with the element
        # in. (Its tables once held the stored network's startup flow: the
        # external grid read 245 MW "before" at an hour importing 186 MW.)
        regulation_data = extract_flexibility_results(model_opt, modified_net, current_ts)
        # Issue 1: extract post-OPF bus voltages
        voltage_data = fe.extract_post_opf_voltages(model_opt, modified_net)
        # Phase 3 Placeholder: publish_flex_ca_results(df, current_ts, topic="topic6919"...)
        # `status` is a solver string; `feasible` and `converged` are the same
        # verdict as booleans. A reader checking whether a dispatch may be
        # described as deliverable should not have to know which of Pyomo's
        # termination strings count as success.
        result = {"timestamp": current_ts, "status": "optimal",
                  "message": "Optimization successful." + (" " + _FOUND_BY_RELAXATION if found_by_relaxation else ""),
                  **({"found_by_relaxation": True} if found_by_relaxation else {}),
                  "feasible": True, "converged": True,
                  "activated_resources": regulation_data, "outage": outage, **islanding,
                  **({"held_units": held} if held else {}), **({"branch_limits": caps_shown} if caps_shown else {})}
        result.update(voltage_data)
        _remember_dispatch(regulation_data, current_ts, request,
                           outage=f"{request.element_type} {request.element_index}")
        return result
    else:
        failed = {"timestamp": current_ts, "status": str(tc), "message": "Infeasible.",
                  "feasible": False, "converged": False, "activated_resources": [], "outage": outage, **islanding,
                  **({"held_units": held} if held else {}), **({"branch_limits": caps_shown} if caps_shown else {})}
        rescue = model_opt.clone() if model_opt is not None else None      # the diagnosis changes the model
        if uncapped is not None:
            # Feasible without the exchange limit, not with it: that is the
            # diagnosis, no re-solve needed.
            failed["infeasibility_diagnosis"] = _exchange_cap_diagnosis(uncapped, model_opt, " after the outage")
            failed["message"] = failed["infeasibility_diagnosis"]["explanation"]
            failed["slack_max_mw"] = exchange_cap
        else:
            failed = _with_infeasibility_diagnosis(failed, model_opt, modified_net)
        if look is not None:
            scope = (f" after the outage, with the exchange within ±{exchange_cap:.0f} MW" if uncapped is not None
                     else " after the outage")
            failed = _with_proof(failed, look, scope)
        out = _with_last_resort(failed, request, current_ts, rescue, modified_net, net_base, held, caps_shown,
                                fixed_setpoints, cap=exchange_cap, outage=outage)
        return {**out, "outage": outage, **islanding}


# ---------------------------------------------------------------------------
# Robust OPF — constraint-tightening (back-off) endpoint
# ---------------------------------------------------------------------------

class RobustFlexibilityRequest(_TimeseriesRequest):
    robust_method: str = "heuristic"  # "heuristic" | "scenario"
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


@app.post("/api/flexibility/robust")
@_off_event_loop
async def robust_flexibility(request: RobustFlexibilityRequest):
    """Robust OPF with selectable methods.

    robust_method="heuristic" (default): existing percentile back-off loop.
    robust_method="scenario": scenario-based chance-constrained AC-OPF
    with shared first-stage dispatch and scenario-indexed AC states.

    Scenario K sizing uses the convex Calafiore-Campi style bound:
      K >= (2/alpha) * (ln(1/beta) + d)
    where d is the number of first-stage decision variables.

    Warm start for scenario mode:
    1) solve deterministic flex OPF on forecast base case,
    2) initialize Pg/Qg and scenario V/theta from that solved state,
    3) solve scenario AC-OPF with IPOPT warm-start options.

    Renewable min() handling in scenario mode uses smooth inequalities:
      P_inj[g,k] <= P_new[g], P_inj[g,k] <= xi[g,k]
    plus a tiny injection reward in the objective so P_inj follows min().

    Heuristic steps:
    1. Run probabilistic RSA to get per-bus voltage percentile envelope.
    2. Compute per-bus back-offs from probabilistic voltage envelopes:
       - upper: Δu_b = max(0, V_b,pct - V_b,base)
       - lower: Δl_b = max(0, V_b,base - V_b,1-pct)
    3. Solve OPF with tightened per-bus bounds:
       - vm_upper_b = vm_upper_pu - Δu_b
       - vm_lower_b = vm_lower_pu + Δl_b
    4. Re-run probabilistic RSA with the new dispatch applied to quantify
       the risk reduction (p_any_violation_after).

    Returns everything from optimize_flexibility plus:
    - back_off_per_bus: {bus_name: Δu_b} (legacy alias for upper back-off)
    - tightened_bounds: {bus_name: effective_upper} (legacy alias for upper bounds)
    - back_off_upper_per_bus / back_off_lower_per_bus
    - tightened_upper_bounds / tightened_lower_bounds
    - p_any_violation_before / p_any_violation_after
    - n_samples, sgen_sigma, confidence used
    """
    from scipy.stats.qmc import LatinHypercube
    import scipy.stats as sp_norm_mod
    import numpy as np

    if _db_for("full", request) is None:
        raise HTTPException(status_code=503, detail="Data not loaded.")

    current_ts = _resolve_tick(request.data_source, request.timestamp)
    net_base = copy.deepcopy(_net_for(request))
    measurement_prod_cons = prepare_measurement_df(_lookup_measurement_df(current_ts, request.data_source))
    net_base, _ = _assign_tick(net_base, measurement_prod_cons, current_ts, _dataset_of(request))

    bus_idx_to_name = {int(idx): _bus_display_name(net_base, int(idx))
                       for idx in net_base.bus.index}

    line_idx_to_name = {int(idx): _line_display_name(net_base, int(idx))
                        for idx in net_base.line.index}
    trafo_idx_to_name = {int(idx): _trafo_display_name(net_base, int(idx))
                         for idx in net_base.trafo.index}

    try:
        pp.runpp(net_base, algorithm="nr", numba=False)
    except Exception:
        raise HTTPException(status_code=500, detail="Base power flow did not converge.")

    # -- Step 1: base voltages -------------------------------------------------
    base_vm = {bus_idx_to_name.get(int(i), str(i)): float(net_base.res_bus.at[i, "vm_pu"])
               for i in net_base.bus.index}

    # Generation uncertainty: on the units stated, named or declared wind or
    # solar (`_renewable_mask`); every other unit keeps its output.
    renewable_mask, renewables_note = _renewable_mask(net_base)
    if len(net_base.sgen.index) > 0:
        base_sgen_p = net_base.sgen["p_mw"].to_numpy(dtype=float, copy=True)
        if "max_p_mw" in net_base.sgen.columns:
            raw_pmax = net_base.sgen["max_p_mw"].to_numpy(dtype=float, copy=True)
        else:
            raw_pmax = base_sgen_p.copy()
        sgen_p_max = np.where(np.isfinite(raw_pmax), raw_pmax, base_sgen_p)
        sgen_p_max = np.maximum(sgen_p_max, 0.0)
    else:
        base_sgen_p = np.array([], dtype=float)
        sgen_p_max = np.array([], dtype=float)

    robust_method = str(request.robust_method or "heuristic").strip().lower()
    if robust_method not in {"heuristic", "scenario"}:
        raise HTTPException(status_code=400, detail="robust_method must be 'heuristic' or 'scenario'.")

    # Canonical risk parameter with deterministic precedence:
    # risk_target wins. Aliases alpha/confidence are consulted only when
    # risk_target is absent. Inconsistent duplicates are rejected.
    fields_set = set(getattr(request, "model_fields_set", set()))
    risk_tolerance = 1e-6
    risk_default = 0.05

    risk_target_raw = request.risk_target if "risk_target" in fields_set else None
    alpha_alias = request.alpha if "alpha" in fields_set else None
    confidence_alias = request.confidence if "confidence" in fields_set else None

    if risk_target_raw is not None:
        if alpha_alias is not None and abs(float(alpha_alias) - float(risk_target_raw)) > risk_tolerance:
            raise HTTPException(status_code=400, detail="Inconsistent risk inputs: risk_target conflicts with alpha.")
        if confidence_alias is not None and abs((1.0 - float(confidence_alias)) - float(risk_target_raw)) > risk_tolerance:
            raise HTTPException(status_code=400, detail="Inconsistent risk inputs: risk_target conflicts with confidence.")
        risk_target = float(risk_target_raw)
        risk_source = "risk_target"
    else:
        if alpha_alias is not None and confidence_alias is not None:
            if abs(float(alpha_alias) - (1.0 - float(confidence_alias))) > risk_tolerance:
                raise HTTPException(status_code=400, detail="Inconsistent risk inputs: alpha conflicts with confidence.")
        if alpha_alias is not None:
            risk_target = float(alpha_alias)
            risk_source = "alpha_alias"
        elif confidence_alias is not None:
            risk_target = 1.0 - float(confidence_alias)
            risk_source = "confidence_alias"
        else:
            risk_target = risk_default
            risk_source = "default"

    risk_target = max(1e-4, min(risk_target, 0.5))
    confidence_effective = max(0.5, min(0.999, 1.0 - risk_target))
    alpha_effective = risk_target
    target_p_any_effective = float(request.target_p_any) if request.target_p_any is not None else risk_target

    deprecated_aliases_used: list[str] = []
    if "alpha" in fields_set:
        deprecated_aliases_used.append("alpha")
    if "confidence" in fields_set:
        deprecated_aliases_used.append("confidence")
    if "target_p_any" in fields_set:
        deprecated_aliases_used.append("target_p_any")

    ignored_parameters: list[dict] = []

    def _mark_ignored(name: str, active_mode: str, reason: str):
        ignored_parameters.append({"name": name, "active_mode": active_mode, "reason": reason})

    def _is_non_default(name: str, value, default):
        if name not in fields_set:
            return False
        if default is None:
            return value is not None
        if isinstance(default, float):
            return abs(float(value) - float(default)) > 1e-12
        return value != default

    if robust_method == "scenario":
        if _is_non_default("max_iter", request.max_iter, 3):
            _mark_ignored("max_iter", "scenario", "Only used by heuristic iterative tightening.")
        if _is_non_default("min_improvement", request.min_improvement, 0.005):
            _mark_ignored("min_improvement", "scenario", "Only used by heuristic iterative tightening.")
        if _is_non_default("target_p_any", request.target_p_any, None):
            _mark_ignored("target_p_any", "scenario", "Scenario mode uses risk_target/alpha and K-based constraints.")
    else:
        if _is_non_default("beta", request.beta, 1e-3):
            _mark_ignored("beta", "heuristic", "Only used by scenario method K sizing/guarantee metadata.")
        if _is_non_default("n_scenarios", request.n_scenarios, None):
            _mark_ignored("n_scenarios", "heuristic", "Only used by scenario method.")
        if _is_non_default("scenario_k_cap", request.scenario_k_cap, 120):
            _mark_ignored("scenario_k_cap", "heuristic", "Only used by scenario method.")
        if _is_non_default("allowed_violation_fraction", request.allowed_violation_fraction, 0.0):
            _mark_ignored("allowed_violation_fraction", "heuristic", "Only used by scenario discard variant.")

    response_param_meta = {
        "risk_target": round(float(risk_target), 6),
        "risk_target_source": risk_source,
        "confidence_effective": round(float(confidence_effective), 6),
        "alpha_effective": round(float(alpha_effective), 6),
        "target_p_any_effective": round(float(target_p_any_effective), 6),
        "deprecated_aliases_used": deprecated_aliases_used,
        "ignored_parameters": ignored_parameters,
    }

    # -- Step 2: sampling (calibration + validation) -------------------------
    n = max(10, min(request.n_samples, 1000))
    n_validation = max(10, min(request.validation_samples if request.validation_samples is not None else n, 1000))
    sigma_s = max(0.0, request.sgen_sigma)
    sigma_l = max(0.0, request.load_sigma)
    pctile = confidence_effective

    def _draw_multipliers(n_draws: int, seed: int):
        sampler = LatinHypercube(d=2, seed=seed)
        u = sampler.random(n=n_draws)
        if sigma_s <= 0:
            sm = np.ones(n_draws)
        else:
            sm = sp_norm_mod.norm.ppf(u[:, 0], loc=1.0, scale=sigma_s).clip(0.01, 3.0)
        if sigma_l <= 0:
            lm = np.ones(n_draws)
        else:
            lm = sp_norm_mod.norm.ppf(u[:, 1], loc=1.0, scale=sigma_l).clip(0.01, 3.0)
        return sm, lm

    sgen_mults_cal, load_mults_cal = _draw_multipliers(n, seed=42)
    sgen_mults_val, load_mults_val = _draw_multipliers(n_validation, seed=4242)

    def _extract_violation_sets(_net):
        bus_over = {
            bus_idx_to_name.get(int(i), str(i))
            for i in _net.bus.index
            if float(_net.res_bus.at[i, "vm_pu"]) > request.vm_upper_pu + _LIMIT_TOL
        }
        bus_under = {
            bus_idx_to_name.get(int(i), str(i))
            for i in _net.bus.index
            if float(_net.res_bus.at[i, "vm_pu"]) < request.vm_lower_pu - _LIMIT_TOL
        }
        bus_viol = bus_over | bus_under

        line_viol = set()
        if len(_net.line.index) > 0 and "loading_percent" in _net.res_line.columns:
            for i in _net.line.index:
                lp = _net.res_line.at[i, "loading_percent"]
                if pd.notna(lp) and float(lp) > request.max_line_loading_pct + _LIMIT_TOL:
                    line_viol.add(line_idx_to_name.get(int(i), f"Line_{int(i)}"))

        trafo_viol = set()
        if len(_net.trafo.index) > 0 and "loading_percent" in _net.res_trafo.columns:
            for i in _net.trafo.index:
                tp = _net.res_trafo.at[i, "loading_percent"]
                if pd.notna(tp) and float(tp) > request.max_trafo_loading_pct + _LIMIT_TOL:
                    trafo_viol.add(trafo_idx_to_name.get(int(i), f"Trafo_{int(i)}"))
        return bus_viol, bus_over, bus_under, line_viol, trafo_viol

    def _build_center_net(p_ceiling: np.ndarray, q_set: np.ndarray):
        _net = copy.deepcopy(net_base)
        if len(_net.sgen.index) > 0:
            _net.sgen["p_mw"] = p_ceiling
            _net.sgen["q_mvar"] = q_set
        _scale_loads(_net, request.load_scaling_factor)
        return _net

    def _to_prob_dict(counts: dict[str, int], denom: int) -> dict[str, float]:
        if denom <= 0:
            return {}
        return {
            k: round(v / denom, 4)
            for k, v in counts.items()
            if v > 0
        }

    def _evaluate_dispatch(p_ceiling: np.ndarray, q_set: np.ndarray, sm_arr, lm_arr, collect_vm: bool = False):
        center_net = _build_center_net(p_ceiling, q_set)
        try:
            pp.runpp(center_net, algorithm="nr", numba=False)
        except Exception:
            return None

        base_vm_current = {
            bus_idx_to_name.get(int(i), str(i)): float(center_net.res_bus.at[i, "vm_pu"])
            for i in center_net.bus.index
        }

        bus_viol_counts: dict[str, int] = {name: 0 for name in base_vm_current}
        bus_over_counts: dict[str, int] = {name: 0 for name in base_vm_current}
        bus_under_counts: dict[str, int] = {name: 0 for name in base_vm_current}
        line_viol_counts: dict[str, int] = {name: 0 for name in line_idx_to_name.values()}
        trafo_viol_counts: dict[str, int] = {name: 0 for name in trafo_idx_to_name.values()}
        vm_samples: dict[str, list[float]] = {name: [] for name in base_vm_current} if collect_vm else {}
        viol_count_list: list[int] = []
        any_bus_over = 0
        any_bus_under = 0
        curtailment_samples: list[float] = []

        def _run_one(sm, lm):
            _net = copy.deepcopy(center_net)
            curtailment_mw = 0.0
            if len(_net.sgen.index) > 0:
                xi = np.clip(base_sgen_p * np.where(renewable_mask, float(sm), 1.0), 0.0, sgen_p_max)
                p_inj = np.minimum(p_ceiling, xi)
                _net.sgen["p_mw"] = p_inj
                _net.sgen["q_mvar"] = q_set
                curtailment_mw = float(np.maximum(xi - p_ceiling, 0.0).sum())
            _scale_loads(_net, float(lm))
            try:
                pp.runpp(_net, algorithm="nr", numba=False)
            except Exception:
                return None
            vms = {
                bus_idx_to_name.get(int(i), str(i)): float(_net.res_bus.at[i, "vm_pu"])
                for i in _net.bus.index
            }
            bus_viol, bus_over, bus_under, line_viol, trafo_viol = _extract_violation_sets(_net)
            n_viol = len(bus_viol) + len(line_viol) + len(trafo_viol)
            return vms, n_viol, bus_viol, bus_over, bus_under, line_viol, trafo_viol, curtailment_mw

        with ThreadPoolExecutor(max_workers=min(len(sm_arr), 8)) as pool:
            futures = {
                pool.submit(_run_one, sm, lm): i
                for i, (sm, lm) in enumerate(zip(sm_arr, lm_arr))
            }
            for fut in as_completed(futures):
                r = fut.result()
                if r is None:
                    continue
                vms, n_viol, bus_viol, bus_over, bus_under, line_viol, trafo_viol, curtailment_mw = r
                viol_count_list.append(n_viol)
                curtailment_samples.append(curtailment_mw)
                if bus_over:
                    any_bus_over += 1
                if bus_under:
                    any_bus_under += 1
                for name in set(bus_viol):  # once per sample; see probabilistic_rsa
                    if name in bus_viol_counts:
                        bus_viol_counts[name] += 1
                for name in bus_over:
                    if name in bus_over_counts:
                        bus_over_counts[name] += 1
                for name in bus_under:
                    if name in bus_under_counts:
                        bus_under_counts[name] += 1
                for name in line_viol:
                    if name in line_viol_counts:
                        line_viol_counts[name] += 1
                for name in trafo_viol:
                    if name in trafo_viol_counts:
                        trafo_viol_counts[name] += 1
                if collect_vm:
                    for bname, vm in vms.items():
                        if bname in vm_samples:
                            vm_samples[bname].append(vm)

        n_conv = len(viol_count_list)
        if n_conv <= 0:
            return None
        # A sample whose power flow does not converge counts as a violation:
        # most often it is the voltage collapse the study is about. Dropped, it
        # made the risk look lower than the samples showed (probabilistic
        # hosting capacity already counted it). Per-element figures stay over
        # the converged samples, where elements can be judged.
        n_failed = len(sm_arr) - n_conv
        out = {
            "n_converged": n_conv,
            "n_non_converged": n_failed,
            "p_any": (sum(1 for v in viol_count_list if v > 0) + n_failed) / (n_conv + n_failed),
            "p_any_bus_over": any_bus_over / n_conv,
            "p_any_bus_under": any_bus_under / n_conv,
            "bus_violation_probability": _to_prob_dict(bus_viol_counts, n_conv),
            "bus_overvoltage_probability": _to_prob_dict(bus_over_counts, n_conv),
            "bus_undervoltage_probability": _to_prob_dict(bus_under_counts, n_conv),
            "line_violation_probability": _to_prob_dict(line_viol_counts, n_conv),
            "trafo_violation_probability": _to_prob_dict(trafo_viol_counts, n_conv),
            "expected_curtailment_mw": float(np.mean(curtailment_samples)) if curtailment_samples else 0.0,
            "base_vm": base_vm_current,
        }

        if collect_vm:
            pctile_vm_upper: dict[str, float] = {}
            pctile_vm_lower: dict[str, float] = {}
            for bname, vals in vm_samples.items():
                if vals:
                    pctile_vm_upper[bname] = float(np.percentile(vals, pctile * 100))
                    pctile_vm_lower[bname] = float(np.percentile(vals, (1.0 - pctile) * 100))

            back_off_upper: dict[str, float] = {}
            back_off_lower: dict[str, float] = {}
            tightened_upper: dict[str, float] = {}
            tightened_lower: dict[str, float] = {}
            for bname, base_v in base_vm_current.items():
                p_v_up = pctile_vm_upper.get(bname, base_v)
                p_v_low = pctile_vm_lower.get(bname, base_v)
                delta_up = max(0.0, p_v_up - base_v)
                delta_low = max(0.0, base_v - p_v_low)
                back_off_upper[bname] = round(delta_up, 6)
                back_off_lower[bname] = round(delta_low, 6)
                tightened_upper[bname] = round(request.vm_upper_pu - delta_up, 6)
                tightened_lower[bname] = round(request.vm_lower_pu + delta_low, 6)

            out.update({
                "back_off_upper": back_off_upper,
                "back_off_lower": back_off_lower,
                "tightened_upper": tightened_upper,
                "tightened_lower": tightened_lower,
            })

        return out

    # ------------------------------------------------------------------
    # Scenario mode: sample-based chance-constrained AC-OPF
    # ------------------------------------------------------------------
    base_q_set = (
        net_base.sgen["q_mvar"].to_numpy(dtype=float, copy=True)
        if len(net_base.sgen.index) > 0 else np.array([], dtype=float)
    )

    if robust_method == "scenario":
        # Baseline risk before control using calibration draws.
        eval_before = _evaluate_dispatch(base_sgen_p.copy(), base_q_set.copy(), sgen_mults_cal, load_mults_cal, collect_vm=False)
        if eval_before is None:
            raise HTTPException(status_code=500, detail="Scenario mode baseline risk evaluation failed.")

        # Build deterministic warm-start dispatch on base forecast.
        db = _db_for("full", request)
        net_warm = copy.deepcopy(net_base)
        _scale_loads(net_warm, request.load_scaling_factor)
        try:
            pp.runpp(net_warm, algorithm="nr", numba=False)
        except Exception:
            pass

        det_results, det_model = fe.optimization_model_base(
            net_warm,
            net_base,
            db["Yff_r"], db["Yff_i"], db["Yft_r"], db["Yft_i"],
            db["TAPS"], db["trafo_ranges"], db["trafo_defaults"], db["branch_to_trafo"],
            missing_substation=None,
            opf_vm_lower=request.vm_lower_pu,
            opf_vm_upper=request.vm_upper_pu,
            lambda_p=request.opf_lambda_p,
            lambda_q=request.opf_lambda_q,
            pg_max_overrides=None,
            pg_min_overrides=None,
            min_power_factor=request.opf_min_power_factor,
            current_safety_margin=_current_margin_within_limits(request),
            fixed_setpoints=None,
            vm_upper_per_bus=None,
            vm_lower_per_bus=None,
        )
        tc_det = getattr(det_results.solver, "termination_condition", None) if det_results is not None else None
        if tc_det != TerminationCondition.optimal:
            return {
                "timestamp": current_ts,
                "status": str(tc_det),
                "message": (
                    "Scenario warm-start deterministic OPF failed. Consider setting "
                    "allowed_violation_fraction to 0.01-0.02 to relax from strict-robust "
                    "semantics to chance/discard semantics."
                ),
                "feasible": False,
                "guarantee_met": False,
                "robust_method_requested": robust_method,
                "robust_method_effective": "scenario",
                "reason_code": "scenario_warmstart_infeasible",
                "fallback_policy_used": "none",
                "activated_resources": [],
                **response_param_meta,
            }

        ws_pg = {str(g): float(value(det_model.Pg_new[g])) for g in det_model.G}
        ws_qg = {str(g): float(value(det_model.Qg_new[g])) for g in det_model.G}
        ws_v = {int(b): float(value(det_model.V[b])) for b in det_model.B}
        ws_theta = {int(b): float(value(det_model.theta[b])) for b in det_model.B}

        # First-stage decision count d = |Pg_new| + |Qg_new|.
        d = 2 * len(list(det_model.G))
        alpha = max(1e-4, min(float(alpha_effective), 0.5))
        beta = max(1e-9, min(float(request.beta), 0.5))

        # Convex scenario bound (Calafiore-Campi style):
        # K >= (2/alpha) * (ln(1/beta) + d)
        k_computed = int(math.ceil((2.0 / alpha) * (math.log(1.0 / beta) + d)))
        k_requested = int(request.n_scenarios) if request.n_scenarios is not None else k_computed
        k_cap = max(1, int(request.scenario_k_cap))
        k_effective = min(k_requested, k_cap)
        k_capped = bool(k_effective < k_requested)
        effective_alpha_upper_bound = min(1.0, max(1e-6, 2.0 * (math.log(1.0 / beta) + d) / max(1, k_effective)))
        # The bound is scenario theory for *convex* programs (Calafiore-Campi);
        # the AC OPF is not convex, so it is a nominal figure, not a
        # certificate. The out-of-sample validation risk is the evidence
        # (code review 2.6).
        guarantee_interpretation = "nominal_bound_convex_scenario_theory_not_certified_for_ac_opf"
        guarantee_note = (
            "effective_alpha_upper_bound comes from scenario theory for convex problems; the AC OPF is "
            "not convex, so it is a nominal figure, not a certificate. guarantee_met means only that the "
            "scenario count reached that nominal bound. p_any_violation_after_validation (out of sample) "
            "is the evidence of the risk that remains."
        )
        guarantee_met = not k_capped

        # Training scenarios: K draws. Sliced from the calibration pool when it
        # is large enough (as before); drawn on their own when it is not — the
        # slice silently trained on n_samples scenarios while reporting K.
        if len(sgen_mults_cal) >= k_effective:
            sm_train = sgen_mults_cal[:k_effective]
            lm_train = load_mults_cal[:k_effective]
        else:
            sm_train, lm_train = _draw_multipliers(k_effective, seed=42)

        # Build scenario xi[g,k] for uncertain sgens; non-uncertain entries
        # default to Pg_max in the engine.
        sgen_name_by_idx = {}
        for idx, row in net_base.sgen.iterrows():
            raw_sub = row.get("substation_name", None)
            raw_name = row.get("name", None)
            name = None
            if pd.notna(raw_sub) and str(raw_sub).strip():
                name = str(raw_sub).strip()
            elif pd.notna(raw_name) and str(raw_name).strip():
                name = str(raw_name).strip()
            else:
                name = f"sgen_{int(idx)}"
            sgen_name_by_idx[int(idx)] = name

        xi_by_gen = {}
        xi_min_seen = float("inf")
        xi_max_seen = float("-inf")
        xi_oob_count = 0
        for idx in range(len(base_sgen_p)):
            if not renewable_mask[idx]:
                continue          # not wind or solar: no uncertain resource, dispatchable to its capacity
            gname = sgen_name_by_idx.get(int(net_base.sgen.index[idx]), f"sgen_{int(net_base.sgen.index[idx])}")
            vals = np.clip(base_sgen_p[idx] * sm_train, 0.0, sgen_p_max[idx]).tolist()
            xi_by_gen[gname] = [float(v) for v in vals]
            if vals:
                vmin = float(min(vals))
                vmax = float(max(vals))
                xi_min_seen = min(xi_min_seen, vmin)
                xi_max_seen = max(xi_max_seen, vmax)
                pmax = float(sgen_p_max[idx])
                xi_oob_count += int(sum((v < -1e-9) or (v > pmax + 1e-9) for v in vals))

        if not np.isfinite(xi_min_seen):
            xi_min_seen = 0.0
        if not np.isfinite(xi_max_seen):
            xi_max_seen = 0.0

        sc_results, sc_model, sc_meta = fe.scenario_optimization_model_base(
            net_warm,
            net_base,
            db["Yff_r"], db["Yff_i"], db["Yft_r"], db["Yft_i"],
            db["TAPS"], db["trafo_ranges"], db["trafo_defaults"], db["branch_to_trafo"],
            xi_by_gen=xi_by_gen,
            load_multipliers=[float(x) for x in lm_train],
            opf_vm_lower=request.vm_lower_pu,
            opf_vm_upper=request.vm_upper_pu,
            lambda_p=request.opf_lambda_p,
            lambda_q=request.opf_lambda_q,
            pg_max_overrides=None,
            pg_min_overrides=None,
            min_power_factor=request.opf_min_power_factor,
            current_safety_margin=_current_margin_within_limits(request),
            fixed_setpoints=None,
            # The exchange cap the deterministic study applies: the request's,
            # within the connection's own capacity. The scenario method had none.
            max_slack_mw=(_physical_exchange_cap() if request.slack_max_mw is None
                          else min(float(request.slack_max_mw), _physical_exchange_cap())),
            allowed_violation_fraction=max(0.0, min(float(request.allowed_violation_fraction), 0.5)),
            warm_start={"Pg_new": ws_pg, "Qg_new": ws_qg, "V": ws_v, "theta": ws_theta},
        )

        tc_sc = getattr(sc_results.solver, "termination_condition", None) if sc_results is not None else None
        if tc_sc != TerminationCondition.optimal:
            infeasible_reason = "k_required_exceeds_cap" if k_capped else "scenario_model_infeasible"
            infeasible_msg = (
                "Scenario robust OPF infeasible. Consider setting allowed_violation_fraction to 0.01-0.02 "
                "to relax from strict-robust semantics to chance/discard semantics."
            )
            return {
                "timestamp": current_ts,
                "status": str(tc_sc),
                "message": infeasible_msg,
                "feasible": False,
                "guarantee_met": False,
                "robust_method": "scenario",
                "robust_method_requested": robust_method,
                "robust_method_effective": "scenario",
                "reason_code": infeasible_reason,
                "fallback_policy_used": "none",
                "alpha": alpha,
                "beta": beta,
                "d": d,
                "K": k_effective,
                "K_requested": k_requested,
                "K_computed": k_computed,
                "K_capped": k_capped,
                "effective_alpha_upper_bound": round(float(effective_alpha_upper_bound), 6),
                "effective_beta_fixed": round(float(beta), 12),
                "guarantee_interpretation": guarantee_interpretation,
                "guarantee_note": guarantee_note,
                "K_trained": int(len(sm_train)),
                "implied_alpha": round(float(effective_alpha_upper_bound), 6),
                "allowed_violation_fraction": max(0.0, min(float(request.allowed_violation_fraction), 0.5)),
                "scenario_discard_indicator_relaxation": bool(sc_meta.get("discard_indicator_relaxation", False)),
                "scenario_warnings": ([f"Computed K={k_requested} exceeded cap {k_cap}; clamped to {k_effective}."] if k_capped else []),
                "scenario_xi_min": round(float(xi_min_seen), 6),
                "scenario_xi_max": round(float(xi_max_seen), 6),
                "scenario_xi_oob_count": int(xi_oob_count),
                "p_any_violation_before": round(float(eval_before["p_any"]), 4),
                "p_any_bus_overvoltage_before": round(float(eval_before["p_any_bus_over"]), 4),
                "p_any_bus_undervoltage_before": round(float(eval_before["p_any_bus_under"]), 4),
                "activated_resources": [],
                **response_param_meta,
            }

        # Extract scenario solution to arrays and UI-compatible outputs.
        p_ceiling_after = base_sgen_p.copy()
        q_set_after = base_q_set.copy()

        for g in sc_model.G:
            gname = str(g)
            pnew = float(value(sc_model.Pg_new[g]))
            qnew = float(value(sc_model.Qg_new[g]))
            if gname in sgen_name_by_idx.values():
                # Map back by name; fallback by first matching index.
                idx_match = None
                for idx, nm in sgen_name_by_idx.items():
                    if nm == gname:
                        idx_match = int(np.where(net_base.sgen.index.to_numpy() == idx)[0][0])
                        break
                if idx_match is not None:
                    p_ceiling_after[idx_match] = pnew
                    q_set_after[idx_match] = qnew

        eval_after_operational = _evaluate_dispatch(
            p_ceiling_after,
            q_set_after,
            sgen_mults_cal,
            load_mults_cal,
            collect_vm=False,
        )
        eval_after_validation = _evaluate_dispatch(
            p_ceiling_after,
            q_set_after,
            sgen_mults_val,
            load_mults_val,
            collect_vm=False,
        )

        p_any_before = float(eval_before["p_any"])
        p_any_after_fair_ab = float(eval_after_operational["p_any"]) if eval_after_operational is not None else None
        p_any_after_operational = p_any_after_fair_ab
        p_any_after_validation = float(eval_after_validation["p_any"]) if eval_after_validation is not None else None
        p_any_after = p_any_after_validation if p_any_after_validation is not None else p_any_after_fair_ab

        # Activated resources from scenario first-stage dispatch.
        # Keep all controllable elements (including unchanged ones) so the
        # dispatch chart shows the full generator/slack portfolio.
        activated_resources = []
        for g in sc_model.G:
            gname = str(g)
            pg_base = float(value(sc_model.Pg_base[g]))
            pg_new = float(value(sc_model.Pg_new[g]))
            qg_base = float(value(sc_model.Qg_base[g]))
            qg_new = float(value(sc_model.Qg_new[g]))
            activated_resources.append({
                "element": gname,
                "type": "Generator",
                "Pg_base": round(pg_base, 4),
                "Pg_new": round(pg_new, 4),
                "Pg_up": round(max(pg_new - pg_base, 0.0), 4),
                "Pg_down": round(max(pg_base - pg_new, 0.0), 4),
                "Qg_base": round(qg_base, 4),
                "Qg_new": round(qg_new, 4),
                "Qg_up": round(max(qg_new - qg_base, 0.0), 4),
                "Qg_down": round(max(qg_base - qg_new, 0.0), 4),
            })

        for e in sc_model.Ext:
            ename = str(e)
            pext_new = float(value(sc_model.Pext[e, 0]))
            qext_new = float(value(sc_model.Qext[e, 0]))
            if hasattr(net_warm, "res_ext_grid") and not net_warm.res_ext_grid.empty:
                pext_base = float(net_warm.res_ext_grid["p_mw"].iloc[0])
                qext_base = float(net_warm.res_ext_grid["q_mvar"].iloc[0])
            else:
                pext_base = pext_new
                qext_base = qext_new

            activated_resources.append({
                "element": ename,
                "type": "External Grid",
                "Pg_base": round(pext_base, 4),
                "Pg_new": round(pext_new, 4),
                "Pg_up": round(max(pext_new - pext_base, 0.0), 4),
                "Pg_down": round(max(pext_base - pext_new, 0.0), 4),
                "Qg_base": round(qext_base, 4),
                "Qg_new": round(qext_new, 4),
                "Qg_up": round(max(qext_new - qext_base, 0.0), 4),
                "Qg_down": round(max(qext_base - qext_new, 0.0), 4),
            })

        voltage_data = fe.extract_post_opf_voltages_scenario(
            sc_model,
            net_warm,
            scenario_idx=0,
            display_vm_lower=request.vm_lower_pu,
            display_vm_upper=request.vm_upper_pu,
        )
        # Voltages and exchange shown at the central forecast (resource and
        # load multipliers 1): the power flow of the shared dispatch, as the
        # heuristic shows its own. They were those of training scenario 0, one
        # random draw.
        centre = _build_center_net(p_ceiling_after, q_set_after)
        try:
            pp.runpp(centre, algorithm="nr", numba=False)
        except Exception:  # noqa: BLE001
            post_opf_state = ("training scenario 0 (one random draw): the power flow of the dispatch at the "
                              "central forecast did not converge")
        else:
            post_opf_state = "the central forecast: the power flow of the dispatch with no forecast error"
            vm_c = centre.res_bus["vm_pu"]
            voltage_data["bus_voltages_post_opf"] = [
                {"bus": int(i), "bus_name": bus_idx_to_name.get(int(i), f"Bus_{int(i)}"),
                 "vm_pu": round(float(vm_c.at[i]), 6)}
                for i in centre.bus.index if np.isfinite(vm_c.at[i])
            ]
            ext_rows = [r for r in activated_resources if r["type"] == "External Grid"]
            for row, (_, res) in zip(ext_rows, centre.res_ext_grid.iterrows()):
                p_new, q_new = float(res["p_mw"]), float(res["q_mvar"])
                row.update({"Pg_new": round(p_new, 4), "Qg_new": round(q_new, 4),
                            "Pg_up": round(max(p_new - row["Pg_base"], 0.0), 4),
                            "Pg_down": round(max(row["Pg_base"] - p_new, 0.0), 4),
                            "Qg_up": round(max(q_new - row["Qg_base"], 0.0), 4),
                            "Qg_down": round(max(row["Qg_base"] - q_new, 0.0), 4)})
        voltage_data["post_opf_state"] = post_opf_state

        # Curtailment the plan relies on in its scenarios: reported so the
        # operator sees it — the dispatch above is setpoints, not injections.
        try:
            curtailment = fe.scenario_curtailment(sc_model)
        except Exception:  # noqa: BLE001
            curtailment = None

        # Shared response structure with heuristic path.
        sc_msg = "Scenario robust OPF solved successfully."
        if curtailment and curtailment["scenarios_with_curtailment"]:
            top = curtailment["by_unit"][0]
            sc_msg += (
                f" In {curtailment['scenarios_with_curtailment']} of {curtailment['n_scenarios']} "
                f"scenarios the plan relies on curtailing renewable output (up to "
                f"{curtailment['max_total_mw']:.2f} MW in total; most at {top['unit']}, up to "
                f"{top['max_mw']:.2f} MW). The dispatch shown is the setpoint, not what is "
                "injected in those scenarios."
            )
        _excluded_sc = int(voltage_data.get("excluded_bus_count_post_opf") or 0)
        if _excluded_sc > 0:
            sc_msg += f" Excluded {_excluded_sc} bus(es) from post-OPF voltage output; see excluded_buses_post_opf for details."

        result = {
            "timestamp": current_ts,
            "status": "optimal",
            "message": sc_msg,
            "feasible": True,
            "guarantee_met": guarantee_met,
            "nominal_bound_met": guarantee_met,
            "activated_resources": activated_resources,
            "scenario_curtailment": curtailment,
            **voltage_data,
            "back_off_per_bus": {},
            "tightened_bounds": {},
            "back_off_upper_per_bus": {},
            "back_off_lower_per_bus": {},
            "tightened_upper_bounds": {},
            "tightened_lower_bounds": {},
            "p_any_violation_before": round(p_any_before, 4),
            "p_any_violation_after": round(p_any_after, 4) if p_any_after is not None else None,
            "p_any_violation_after_operational": round(p_any_after_operational, 4) if p_any_after_operational is not None else None,
            "p_any_violation_after_fair_ab": round(p_any_after_fair_ab, 4) if p_any_after_fair_ab is not None else None,
            "p_any_violation_after_validation": round(p_any_after_validation, 4) if p_any_after_validation is not None else None,
            "p_any_bus_overvoltage_before": round(float(eval_before["p_any_bus_over"]), 4),
            "p_any_bus_undervoltage_before": round(float(eval_before["p_any_bus_under"]), 4),
            "p_any_bus_overvoltage_after": round(float(eval_after_validation["p_any_bus_over"]), 4) if eval_after_validation is not None else None,
            "p_any_bus_undervoltage_after": round(float(eval_after_validation["p_any_bus_under"]), 4) if eval_after_validation is not None else None,
            "p_any_bus_overvoltage_after_operational": round(float(eval_after_operational["p_any_bus_over"]), 4) if eval_after_operational is not None else None,
            "p_any_bus_undervoltage_after_operational": round(float(eval_after_operational["p_any_bus_under"]), 4) if eval_after_operational is not None else None,
            "p_any_bus_overvoltage_after_fair_ab": round(float(eval_after_operational["p_any_bus_over"]), 4) if eval_after_operational is not None else None,
            "p_any_bus_undervoltage_after_fair_ab": round(float(eval_after_operational["p_any_bus_under"]), 4) if eval_after_operational is not None else None,
            "bus_violation_probability_before": eval_before["bus_violation_probability"],
            "bus_overvoltage_probability_before": eval_before["bus_overvoltage_probability"],
            "bus_undervoltage_probability_before": eval_before["bus_undervoltage_probability"],
            "line_violation_probability_before": eval_before["line_violation_probability"],
            "trafo_violation_probability_before": eval_before["trafo_violation_probability"],
            "bus_violation_probability_after": eval_after_validation["bus_violation_probability"] if eval_after_validation is not None else {},
            "bus_overvoltage_probability_after": eval_after_validation["bus_overvoltage_probability"] if eval_after_validation is not None else {},
            "bus_undervoltage_probability_after": eval_after_validation["bus_undervoltage_probability"] if eval_after_validation is not None else {},
            "line_violation_probability_after": eval_after_validation["line_violation_probability"] if eval_after_validation is not None else {},
            "trafo_violation_probability_after": eval_after_validation["trafo_violation_probability"] if eval_after_validation is not None else {},
            "bus_violation_probability_after_operational": eval_after_operational["bus_violation_probability"] if eval_after_operational is not None else {},
            "bus_overvoltage_probability_after_operational": eval_after_operational["bus_overvoltage_probability"] if eval_after_operational is not None else {},
            "bus_undervoltage_probability_after_operational": eval_after_operational["bus_undervoltage_probability"] if eval_after_operational is not None else {},
            "line_violation_probability_after_operational": eval_after_operational["line_violation_probability"] if eval_after_operational is not None else {},
            "trafo_violation_probability_after_operational": eval_after_operational["trafo_violation_probability"] if eval_after_operational is not None else {},
            "bus_violation_probability_after_fair_ab": eval_after_operational["bus_violation_probability"] if eval_after_operational is not None else {},
            "bus_overvoltage_probability_after_fair_ab": eval_after_operational["bus_overvoltage_probability"] if eval_after_operational is not None else {},
            "bus_undervoltage_probability_after_fair_ab": eval_after_operational["bus_undervoltage_probability"] if eval_after_operational is not None else {},
            "line_violation_probability_after_fair_ab": eval_after_operational["line_violation_probability"] if eval_after_operational is not None else {},
            "trafo_violation_probability_after_fair_ab": eval_after_operational["trafo_violation_probability"] if eval_after_operational is not None else {},
            "bus_violation_probability_after_validation": eval_after_validation["bus_violation_probability"] if eval_after_validation is not None else {},
            "bus_overvoltage_probability_after_validation": eval_after_validation["bus_overvoltage_probability"] if eval_after_validation is not None else {},
            "bus_undervoltage_probability_after_validation": eval_after_validation["bus_undervoltage_probability"] if eval_after_validation is not None else {},
            "line_violation_probability_after_validation": eval_after_validation["line_violation_probability"] if eval_after_validation is not None else {},
            "trafo_violation_probability_after_validation": eval_after_validation["trafo_violation_probability"] if eval_after_validation is not None else {},
            "expected_curtailment_mw_before": round(float(eval_before["expected_curtailment_mw"]), 4),
            "expected_curtailment_mw_after": round(float(eval_after_validation["expected_curtailment_mw"]), 4) if eval_after_validation is not None else None,
            "expected_curtailment_mw_after_operational": round(float(eval_after_operational["expected_curtailment_mw"]), 4) if eval_after_operational is not None else None,
            "expected_curtailment_mw_after_fair_ab": round(float(eval_after_operational["expected_curtailment_mw"]), 4) if eval_after_operational is not None else None,
            "expected_curtailment_mw_after_validation": round(float(eval_after_validation["expected_curtailment_mw"]), 4) if eval_after_validation is not None else None,
            "deterministic_setpoint_curtailment_mw_post_opf": float(np.maximum(base_sgen_p - p_ceiling_after, 0.0).sum()) if len(base_sgen_p) > 0 else 0.0,
            "risk_comparison_mode": "fair_ab_paired_common_random_numbers_with_validation_split",
            "robust_loop_stop_reason": "scenario_single_solve",
            "robust_loop_iterations": [],
            "n_samples": n,
            "n_samples_validation": n_validation,
            "n_converged": int(eval_before["n_converged"]),
            "sgen_sigma": request.sgen_sigma,
            "renewables_uncertain": renewables_note,
            "confidence": confidence_effective,
            "vm_upper_per_bus_applied": {},
            "vm_lower_per_bus_applied": {},
            "robust_method": "scenario",
            "robust_method_requested": robust_method,
            "robust_method_effective": "scenario",
            "reason_code": ("k_required_exceeds_cap" if k_capped else None),
            "fallback_policy_used": "none",
            "alpha": alpha,
            "beta": beta,
            "d": int(d),
            "K": int(k_effective),
            "K_requested": int(k_requested),
            "K_computed": int(k_computed),
            "K_capped": bool(k_capped),
            "scenario_k_cap": int(k_cap),
            "allowed_violation_fraction": max(0.0, min(float(request.allowed_violation_fraction), 0.5)),
            "effective_alpha_upper_bound": round(float(effective_alpha_upper_bound), 6),
            "effective_beta_fixed": round(float(beta), 12),
            "guarantee_interpretation": guarantee_interpretation,
            "guarantee_note": guarantee_note,
            "K_trained": int(len(sm_train)),
            "implied_alpha": round(float(effective_alpha_upper_bound), 6),
            "scenario_discard_indicator_relaxation": bool(sc_meta.get("discard_indicator_relaxation", False)),
            "scenario_warnings": ([f"Computed K={k_requested} exceeded cap {k_cap}; clamped to {k_effective}."] if k_capped else []),
            "scenario_xi_min": round(float(xi_min_seen), 6),
            "scenario_xi_max": round(float(xi_max_seen), 6),
            "scenario_xi_oob_count": int(xi_oob_count),
            **response_param_meta,
        }
        _remember_dispatch(activated_resources, current_ts, request)
        return result

    # Name lookup for applying OPF dispatch back into arrays: each unit's
    # position in `net_base.sgen` (the arrays' order). Its index label was
    # stored, so a network whose sgen index is not 0..n-1 had set-points
    # written to the wrong unit, or past the end of the array.
    sgen_name_to_idx: dict[str, int] = {}
    for sidx, (_, row) in enumerate(net_base.sgen.iterrows()):
        raw_sub = row.get("substation_name", None)
        if pd.notna(raw_sub) and str(raw_sub).strip():
            sgen_name_to_idx[str(raw_sub).strip()] = sidx
        raw_name = row.get("name", None)
        if pd.notna(raw_name) and str(raw_name).strip():
            sgen_name_to_idx[str(raw_name).strip()] = sidx
        bus_val = row.get("bus", None)
        try:
            bus_int = int(bus_val)
            sgen_name_to_idx[f"Bus {bus_int}"] = sidx
            sgen_name_to_idx[f"Gen_bus{bus_int}"] = sidx
        except Exception:
            pass

    def _apply_opf_dispatch_to_arrays(opf_res: dict, p_prev: np.ndarray, q_prev: np.ndarray):
        p_new = p_prev.copy()
        q_new = q_prev.copy()
        for res_row in opf_res.get("activated_resources", []):
            elem = str(res_row.get("element", ""))
            idx = sgen_name_to_idx.get(elem)
            if idx is None:
                continue
            if res_row.get("Pg_new") is not None:
                p_new[idx] = float(res_row["Pg_new"])
            if res_row.get("Qg_new") is not None:
                q_new[idx] = float(res_row["Qg_new"])
        return p_new, q_new

    # -- Step 3-6: iterative robust loop ------------------------------------
    p_ceiling_current = base_sgen_p.copy()
    q_set_current = net_base.sgen["q_mvar"].to_numpy(dtype=float, copy=True) if len(net_base.sgen.index) > 0 else np.array([], dtype=float)
    max_iter = max(1, min(int(request.max_iter), 10))
    min_improvement = max(0.0, float(request.min_improvement))
    target_p_any = target_p_any_effective

    iteration_history: list[dict] = []
    p_any_prev: float | None = None
    first_eval = None
    last_eval = None
    opf_result: dict = {}
    vm_upper_per_bus: dict[str, float] = {}
    vm_lower_per_bus: dict[str, float] = {}
    stop_reason = "max_iter"

    for iter_idx in range(1, max_iter + 1):
        eval_cal = _evaluate_dispatch(p_ceiling_current, q_set_current, sgen_mults_cal, load_mults_cal, collect_vm=True)
        if eval_cal is None:
            raise HTTPException(status_code=500, detail="Robust calibration samples failed to converge.")

        if first_eval is None:
            first_eval = eval_cal
        last_eval = eval_cal

        back_off_upper = eval_cal["back_off_upper"]
        back_off_lower = eval_cal["back_off_lower"]
        tightened_upper = eval_cal["tightened_upper"]
        tightened_lower = eval_cal["tightened_lower"]
        vm_upper_per_bus = {b: v for b, v in tightened_upper.items() if back_off_upper[b] > 0.0001}
        vm_lower_per_bus = {b: v for b, v in tightened_lower.items() if back_off_lower[b] > 0.0001}

        iteration_history.append({
            "iteration": iter_idx,
            "p_any_calibration": round(float(eval_cal["p_any"]), 4),
            "p_any_bus_overvoltage_calibration": round(float(eval_cal["p_any_bus_over"]), 4),
            "p_any_bus_undervoltage_calibration": round(float(eval_cal["p_any_bus_under"]), 4),
            "expected_curtailment_mw_calibration": round(float(eval_cal["expected_curtailment_mw"]), 4),
            "n_converged_calibration": int(eval_cal["n_converged"]),
            "n_buses_tightened_upper": int(len(vm_upper_per_bus)),
            "n_buses_tightened_lower": int(len(vm_lower_per_bus)),
        })

        if target_p_any is not None and float(eval_cal["p_any"]) <= float(target_p_any):
            stop_reason = "target_reached"
            break

        if p_any_prev is not None and abs(float(p_any_prev) - float(eval_cal["p_any"])) < min_improvement:
            stop_reason = "min_improvement"
            break
        p_any_prev = float(eval_cal["p_any"])

        flex_req = FlexibilityRequest(
            # The operating point must follow the request into the sub-call.
            # Without it the OPF resolved its own tick from the simulation
            # clock and solved a different day than the back-off calibration
            # above, then stamped the whole robust result with that day.
            timestamp=request.timestamp,
            data_source=request.data_source,
            network=request.network,
            load_scaling_factor=request.load_scaling_factor,
            slack_max_mw=request.slack_max_mw,
            opf_vm_upper=request.vm_upper_pu,
            opf_vm_lower=request.vm_lower_pu,
            opf_lambda_p=request.opf_lambda_p,
            opf_lambda_q=request.opf_lambda_q,
            # The request's own limits reach the OPF: its minimum power factor
            # was dropped, and the OPF planned to its default 0.95.
            opf_min_power_factor=request.opf_min_power_factor,
            opf_current_safety_margin=_current_margin_within_limits(request),
            vm_upper_per_bus=vm_upper_per_bus,
            vm_lower_per_bus=vm_lower_per_bus,
        )
        # Called in-process. It used to go over HTTP to a hard-coded
        # localhost:8000, which ignores BACKEND_PORT — on any other port the
        # sub-call failed, or reached a different backend with a different
        # network loaded. A refused OPF ends the loop exactly as before.
        try:
            opf_result = await optimise_flexibility(flex_req)
        except HTTPException as e:
            opf_result = {"status": "error", "detail": e.detail}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"OPF sub-call failed: {e}")

        if str(opf_result.get("status", "")).lower() != "optimal":
            stop_reason = "opf_nonoptimal"
            break

        if len(p_ceiling_current) > 0:
            p_ceiling_current, q_set_current = _apply_opf_dispatch_to_arrays(opf_result, p_ceiling_current, q_set_current)

    # If no OPF run happened in-loop, build a minimal compatible result view.
    if not opf_result:
        center_net_final = _build_center_net(p_ceiling_current, q_set_current)
        try:
            pp.runpp(center_net_final, algorithm="nr", numba=False)
            bus_voltages_post = [
                {
                    "bus": int(i),
                    "bus_name": bus_idx_to_name.get(int(i), f"Bus_{int(i)}"),
                    "vm_pu": round(float(center_net_final.res_bus.at[i, "vm_pu"]), 6),
                }
                for i in center_net_final.bus.index
            ]
        except Exception:
            bus_voltages_post = []
        fallback_status = "already_secure" if stop_reason == "target_reached" else "skipped"
        fallback_message = (
            "Robust target already satisfied at the current operating point; no OPF redispatch was required."
            if fallback_status == "already_secure"
            else f"Robust loop stopped ({stop_reason}) before OPF dispatch update."
        )
        opf_result = {
            "timestamp": current_ts,
            "status": fallback_status,
            "message": fallback_message,
            "activated_resources": [],
            "bus_voltages_post_opf": bus_voltages_post,
            "opf_vm_lower_used": request.vm_lower_pu,
            "opf_vm_upper_used": request.vm_upper_pu,
            "bus_voltages_base": [
                {
                    "bus": int(i),
                    "bus_name": bus_idx_to_name.get(int(i), f"Bus_{int(i)}"),
                    "vm_pu": round(float(net_base.res_bus.at[i, "vm_pu"]), 6),
                }
                for i in net_base.bus.index
            ],
        }

    # -- Step 7: calibration vs certification split --------------------------
    eval_after_operational = _evaluate_dispatch(
        p_ceiling_current,
        q_set_current,
        sgen_mults_cal,
        load_mults_cal,
        collect_vm=False,
    )
    eval_after_validation = _evaluate_dispatch(
        p_ceiling_current,
        q_set_current,
        sgen_mults_val,
        load_mults_val,
        collect_vm=False,
    )

    if first_eval is None:
        raise HTTPException(status_code=500, detail="Robust calibration did not produce any converged samples.")

    # Before is the first calibration evaluation (pre-control baseline).
    p_any_before = float(first_eval["p_any"])
    p_any_bus_overvoltage_before = round(float(first_eval["p_any_bus_over"]), 4)
    p_any_bus_undervoltage_before = round(float(first_eval["p_any_bus_under"]), 4)
    bus_violation_probability_before = first_eval["bus_violation_probability"]
    bus_overvoltage_probability_before = first_eval["bus_overvoltage_probability"]
    bus_undervoltage_probability_before = first_eval["bus_undervoltage_probability"]
    line_violation_probability_before = first_eval["line_violation_probability"]
    trafo_violation_probability_before = first_eval["trafo_violation_probability"]
    expected_curtailment_mw_before = round(float(first_eval["expected_curtailment_mw"]), 4)
    n_converged = int(first_eval["n_converged"])

    # Fair A/B (paired) currently uses calibration sample set.
    p_any_after_fair_ab = float(eval_after_operational["p_any"]) if eval_after_operational is not None else None
    p_any_after_operational = p_any_after_fair_ab

    if eval_after_operational is not None:
        p_any_bus_overvoltage_after_operational = round(float(eval_after_operational["p_any_bus_over"]), 4)
        p_any_bus_undervoltage_after_operational = round(float(eval_after_operational["p_any_bus_under"]), 4)
        p_any_bus_overvoltage_after_fair_ab = p_any_bus_overvoltage_after_operational
        p_any_bus_undervoltage_after_fair_ab = p_any_bus_undervoltage_after_operational
        bus_violation_probability_after_operational = eval_after_operational["bus_violation_probability"]
        line_violation_probability_after_operational = eval_after_operational["line_violation_probability"]
        trafo_violation_probability_after_operational = eval_after_operational["trafo_violation_probability"]
        bus_overvoltage_probability_after_operational = eval_after_operational["bus_overvoltage_probability"]
        bus_undervoltage_probability_after_operational = eval_after_operational["bus_undervoltage_probability"]
        bus_violation_probability_after_fair_ab = bus_violation_probability_after_operational
        line_violation_probability_after_fair_ab = line_violation_probability_after_operational
        trafo_violation_probability_after_fair_ab = trafo_violation_probability_after_operational
        bus_overvoltage_probability_after_fair_ab = bus_overvoltage_probability_after_operational
        bus_undervoltage_probability_after_fair_ab = bus_undervoltage_probability_after_operational
        expected_curtailment_mw_after_operational = round(float(eval_after_operational["expected_curtailment_mw"]), 4)
        expected_curtailment_mw_after_fair_ab = expected_curtailment_mw_after_operational
    else:
        p_any_bus_overvoltage_after_operational = None
        p_any_bus_undervoltage_after_operational = None
        p_any_bus_overvoltage_after_fair_ab = None
        p_any_bus_undervoltage_after_fair_ab = None
        bus_violation_probability_after_operational = {}
        line_violation_probability_after_operational = {}
        trafo_violation_probability_after_operational = {}
        bus_overvoltage_probability_after_operational = {}
        bus_undervoltage_probability_after_operational = {}
        bus_violation_probability_after_fair_ab = {}
        line_violation_probability_after_fair_ab = {}
        trafo_violation_probability_after_fair_ab = {}
        bus_overvoltage_probability_after_fair_ab = {}
        bus_undervoltage_probability_after_fair_ab = {}
        expected_curtailment_mw_after_operational = None
        expected_curtailment_mw_after_fair_ab = None

    # Certification (headline after-risk) uses independent validation set.
    if eval_after_validation is not None:
        p_any_after_validation = float(eval_after_validation["p_any"])
        p_any_bus_overvoltage_after_validation = round(float(eval_after_validation["p_any_bus_over"]), 4)
        p_any_bus_undervoltage_after_validation = round(float(eval_after_validation["p_any_bus_under"]), 4)
        bus_violation_probability_after_validation = eval_after_validation["bus_violation_probability"]
        line_violation_probability_after_validation = eval_after_validation["line_violation_probability"]
        trafo_violation_probability_after_validation = eval_after_validation["trafo_violation_probability"]
        bus_overvoltage_probability_after_validation = eval_after_validation["bus_overvoltage_probability"]
        bus_undervoltage_probability_after_validation = eval_after_validation["bus_undervoltage_probability"]
        expected_curtailment_mw_after_validation = round(float(eval_after_validation["expected_curtailment_mw"]), 4)
    else:
        p_any_after_validation = None
        p_any_bus_overvoltage_after_validation = None
        p_any_bus_undervoltage_after_validation = None
        bus_violation_probability_after_validation = {}
        line_violation_probability_after_validation = {}
        trafo_violation_probability_after_validation = {}
        bus_overvoltage_probability_after_validation = {}
        bus_undervoltage_probability_after_validation = {}
        expected_curtailment_mw_after_validation = None

    # Headline after values prefer validation (honest certification).
    p_any_after = p_any_after_validation if p_any_after_validation is not None else p_any_after_fair_ab
    p_any_bus_overvoltage_after = (
        p_any_bus_overvoltage_after_validation
        if p_any_bus_overvoltage_after_validation is not None
        else p_any_bus_overvoltage_after_fair_ab
    )
    p_any_bus_undervoltage_after = (
        p_any_bus_undervoltage_after_validation
        if p_any_bus_undervoltage_after_validation is not None
        else p_any_bus_undervoltage_after_fair_ab
    )
    bus_violation_probability_after = (
        bus_violation_probability_after_validation
        if bus_violation_probability_after_validation
        else bus_violation_probability_after_fair_ab
    )
    line_violation_probability_after = (
        line_violation_probability_after_validation
        if line_violation_probability_after_validation
        else line_violation_probability_after_fair_ab
    )
    trafo_violation_probability_after = (
        trafo_violation_probability_after_validation
        if trafo_violation_probability_after_validation
        else trafo_violation_probability_after_fair_ab
    )
    bus_overvoltage_probability_after = (
        bus_overvoltage_probability_after_validation
        if bus_overvoltage_probability_after_validation
        else bus_overvoltage_probability_after_fair_ab
    )
    bus_undervoltage_probability_after = (
        bus_undervoltage_probability_after_validation
        if bus_undervoltage_probability_after_validation
        else bus_undervoltage_probability_after_fair_ab
    )
    expected_curtailment_mw_after = (
        expected_curtailment_mw_after_validation
        if expected_curtailment_mw_after_validation is not None
        else expected_curtailment_mw_after_fair_ab
    )

    deterministic_setpoint_curtailment_mw = (
        float(np.maximum(base_sgen_p - p_ceiling_current, 0.0).sum()) if len(base_sgen_p) > 0 else 0.0
    )

    # Use latest calibration back-offs if available.
    back_off_upper = last_eval["back_off_upper"] if last_eval is not None else {}
    back_off_lower = last_eval["back_off_lower"] if last_eval is not None else {}
    tightened_upper = last_eval["tightened_upper"] if last_eval is not None else {}
    tightened_lower = last_eval["tightened_lower"] if last_eval is not None else {}

    result_status = str(opf_result.get("status", "")).lower()
    guarantee_met = (
        p_any_after is not None
        and (target_p_any is None or float(p_any_after) <= float(target_p_any))
        and result_status in {"optimal", "already_secure"}
    )
    result_feasible = result_status in {"optimal", "already_secure"}

    result = {
        **opf_result,
        "feasible": result_feasible,
        "guarantee_met": guarantee_met,
        "robust_method": "heuristic",
        "robust_method_requested": robust_method,
        "robust_method_effective": "heuristic",
        # Legacy aliases preserved for renderers currently plotting upper-tail tightening.
        "back_off_per_bus": back_off_upper,
        "tightened_bounds": tightened_upper,
        # New explicit symmetric tightening outputs.
        "back_off_upper_per_bus": back_off_upper,
        "back_off_lower_per_bus": back_off_lower,
        "tightened_upper_bounds": tightened_upper,
        "tightened_lower_bounds": tightened_lower,
        "p_any_violation_before": round(p_any_before, 4),
        "p_any_violation_after": round(p_any_after, 4) if p_any_after is not None else None,
        "p_any_violation_after_operational": (
            round(p_any_after_operational, 4) if p_any_after_operational is not None else None
        ),
        "p_any_violation_after_fair_ab": (
            round(p_any_after_fair_ab, 4) if p_any_after_fair_ab is not None else None
        ),
        "p_any_violation_after_validation": (
            round(p_any_after_validation, 4) if p_any_after_validation is not None else None
        ),
        "p_any_bus_overvoltage_before": p_any_bus_overvoltage_before,
        "p_any_bus_undervoltage_before": p_any_bus_undervoltage_before,
        "p_any_bus_overvoltage_after": p_any_bus_overvoltage_after,
        "p_any_bus_undervoltage_after": p_any_bus_undervoltage_after,
        "p_any_bus_overvoltage_after_operational": p_any_bus_overvoltage_after_operational,
        "p_any_bus_undervoltage_after_operational": p_any_bus_undervoltage_after_operational,
        "p_any_bus_overvoltage_after_fair_ab": p_any_bus_overvoltage_after_fair_ab,
        "p_any_bus_undervoltage_after_fair_ab": p_any_bus_undervoltage_after_fair_ab,
        "p_any_bus_overvoltage_after_validation": p_any_bus_overvoltage_after_validation,
        "p_any_bus_undervoltage_after_validation": p_any_bus_undervoltage_after_validation,
        "bus_violation_probability_before": bus_violation_probability_before,
        "bus_overvoltage_probability_before": bus_overvoltage_probability_before,
        "bus_undervoltage_probability_before": bus_undervoltage_probability_before,
        "line_violation_probability_before": line_violation_probability_before,
        "trafo_violation_probability_before": trafo_violation_probability_before,
        "bus_violation_probability_after": bus_violation_probability_after,
        "bus_overvoltage_probability_after": bus_overvoltage_probability_after,
        "bus_undervoltage_probability_after": bus_undervoltage_probability_after,
        "line_violation_probability_after": line_violation_probability_after,
        "trafo_violation_probability_after": trafo_violation_probability_after,
        "bus_violation_probability_after_operational": bus_violation_probability_after_operational,
        "bus_overvoltage_probability_after_operational": bus_overvoltage_probability_after_operational,
        "bus_undervoltage_probability_after_operational": bus_undervoltage_probability_after_operational,
        "line_violation_probability_after_operational": line_violation_probability_after_operational,
        "trafo_violation_probability_after_operational": trafo_violation_probability_after_operational,
        "bus_violation_probability_after_fair_ab": bus_violation_probability_after_fair_ab,
        "bus_overvoltage_probability_after_fair_ab": bus_overvoltage_probability_after_fair_ab,
        "bus_undervoltage_probability_after_fair_ab": bus_undervoltage_probability_after_fair_ab,
        "line_violation_probability_after_fair_ab": line_violation_probability_after_fair_ab,
        "trafo_violation_probability_after_fair_ab": trafo_violation_probability_after_fair_ab,
        "bus_violation_probability_after_validation": bus_violation_probability_after_validation,
        "bus_overvoltage_probability_after_validation": bus_overvoltage_probability_after_validation,
        "bus_undervoltage_probability_after_validation": bus_undervoltage_probability_after_validation,
        "line_violation_probability_after_validation": line_violation_probability_after_validation,
        "trafo_violation_probability_after_validation": trafo_violation_probability_after_validation,
        "expected_curtailment_mw_before": expected_curtailment_mw_before,
        "expected_curtailment_mw_after": expected_curtailment_mw_after,
        "expected_curtailment_mw_after_operational": expected_curtailment_mw_after_operational,
        "expected_curtailment_mw_after_fair_ab": expected_curtailment_mw_after_fair_ab,
        "expected_curtailment_mw_after_validation": expected_curtailment_mw_after_validation,
        "deterministic_setpoint_curtailment_mw_post_opf": deterministic_setpoint_curtailment_mw,
        "risk_comparison_mode": "fair_ab_paired_common_random_numbers_with_validation_split",
        "robust_loop_stop_reason": stop_reason,
        "robust_loop_iterations": iteration_history,
        "n_samples": n,
        "n_samples_validation": n_validation,
        "n_converged": n_converged,
        "sgen_sigma": request.sgen_sigma,
        "renewables_uncertain": renewables_note,
        "confidence": confidence_effective,
        "alpha": alpha_effective,
        "vm_upper_per_bus_applied": vm_upper_per_bus,
        "vm_lower_per_bus_applied": vm_lower_per_bus,
        **response_param_meta,
    }
    result.update(_largest_back_offs(back_off_upper, back_off_lower, tightened_upper, tightened_lower))
    if not guarantee_met:
        result.update(_why_not_met(result, request.risk_target))
    # In the message, which answers relay: a field of its own was left out (observed live).
    result["message"] = " ".join(x for x in (str(result.get("message") or "").strip(), result.get("why_not_met", ""),
                                             result["back_off_summary"]) if x)
    _remember_dispatch(result.get("activated_resources", []) or [], current_ts, request)
    return result


def _why_not_met(result: dict, risk_target) -> dict:
    """Why the robust dispatch misses its risk target: the back-off tightens
    voltage limits only, so a thermal risk is beyond its reach, and a voltage
    risk left after it needs more than a back-off. Observed live: the answer
    said the target was missed, not why, nor what was tightened."""
    target = float(risk_target) if risk_target is not None else 0.05

    def over(key: str) -> list[str]:
        d = result.get(key) or {}
        return [f"{name} ({100 * p:.1f} %)" for name, p in sorted(d.items(), key=lambda kv: -kv[1]) if p > target]
    thermal = over("line_violation_probability_after") + over("trafo_violation_probability_after")
    voltage = over("bus_undervoltage_probability_after") + over("bus_overvoltage_probability_after")
    parts = []
    if thermal:
        parts.append("the back-off tightens voltage limits only, so it cannot lower the overload risk of "
                     + ", ".join(thermal[:3]))
    if voltage:
        parts.append("the voltage risk at " + ", ".join(voltage[:3]) + " remains after it")
    if not parts:
        return {}
    return {"why_not_met": f"The {100 * target:g} % risk target is missed: " + "; and ".join(parts) + ".",
            "risks_beyond_target": {"thermal": thermal, "voltage": voltage}}


_BACK_OFF_SHOWN = 5
_BACK_OFF_MIN_PU = 1e-4


def _largest_back_offs(upper: dict, lower: dict, tightened_upper: dict, tightened_lower: dict) -> dict:
    """The buses whose voltage limits the robust dispatch tightened most, and a
    sentence naming them. Observed live: thirty per-bus back-offs, most of them
    0, and the answer named none — which ones matter is for the result to say."""
    by_bus: dict[str, dict] = {}
    for side, d, t in (("upper", upper or {}, tightened_upper or {}), ("lower", lower or {}, tightened_lower or {})):
        for bus, v in d.items():
            if v is None or float(v) < _BACK_OFF_MIN_PU:
                continue
            row = by_bus.setdefault(bus, {"bus": bus, "back_off_pu": 0.0, "sides": {}})
            row["sides"][side] = {"back_off_pu": round(float(v), 4),
                                  **({"tightened_to_pu": round(float(t[bus]), 4)} if bus in t else {})}
            row["back_off_pu"] = max(row["back_off_pu"], round(float(v), 4))
    rows = sorted(by_bus.values(), key=lambda r: -r["back_off_pu"])
    if not rows:
        return {"largest_back_offs": [], "back_off_summary": "No bus's voltage limits had to be tightened."}
    shown = rows[:_BACK_OFF_SHOWN]

    def said(r: dict) -> str:
        band = [f"{side} to {d['tightened_to_pu']:.3f}" for side, d in sorted(r["sides"].items(), reverse=True)
                if "tightened_to_pu" in d]
        return f"{r['bus']} (by up to {r['back_off_pu']:.4f} p.u." + (f"; {', '.join(band)} p.u." if band else "") + ")"
    return {"largest_back_offs": shown,
            "back_off_summary": (f"Voltage limits tightened at {len(rows)} bus(es), most at "
                                 + "; ".join(said(r) for r in shown) + "."
                                 + (f" The largest back-off is {shown[0]['back_off_pu']:.4f} p.u.: a small "
                                    "margin." if shown[0]["back_off_pu"] < 0.01 else ""))}


@app.post("/api/flexibility/envelope")
@_off_event_loop
async def compute_flexibility_envelope(request: FlexibilityEnvelopeRequest):
    """PQ feasibility map for a single generator at the current operating point.

    Holds all other generators at their current SCADA setpoints, sweeps the
    target generator over a rectangular (P, Q) grid, and runs ``pp.runpp``
    at each point in parallel. Returns a feasibility map and the safe Q range
    at the generator's current active power output.

    The capability curve (PF=0.9 circle) is returned as metadata so the
    renderer can overlay it on the heatmap — it is NOT used to skip points.
    """
    import math
    import numpy as np

    net = _net_for(request)
    ts = _resolve_tick(request.data_source, request.timestamp)
    meas = prepare_measurement_df(_lookup_measurement_df(ts, request.data_source))

    net_base = copy.deepcopy(net)
    net_base, _ = _assign_tick(net_base, meas, ts, _dataset_of(request))
    _scale_loads(net_base, request.load_scaling_factor)

    reference_state_requested = str(request.reference_state or "scada").strip().lower()
    if reference_state_requested not in {"scada", "post_opf", "custom"}:
        raise HTTPException(status_code=400, detail="reference_state must be one of: scada, post_opf, custom")

    reference_state_used = "scada"
    reference_dispatch_applied = False
    reference_dispatch_summary = {"reason": "scada_baseline"}

    if reference_state_requested == "post_opf":
        cached_rows = app_data.get("last_dispatch_result") or []
        cached_ts = app_data.get("last_dispatch_timestamp")
        if not cached_rows:
            reference_dispatch_summary = {"reason": "no_cached_dispatch"}
        elif cached_ts != ts:
            reference_dispatch_summary = {
                "reason": "cached_dispatch_timestamp_mismatch",
                "cached_timestamp": cached_ts,
                "current_timestamp": ts,
            }
        elif app_data.get("last_dispatch_context") != _dispatch_context(request):
            # Same moment, another study: a dispatch for a proposal, other
            # data, another load scaling or after an outage was applied here
            # whenever the timestamp matched.
            reference_dispatch_summary = {
                "reason": "cached_dispatch_context_mismatch",
                "cached_for": app_data.get("last_dispatch_context"),
                "requested": _dispatch_context(request),
            }
        else:
            apply_summary = _apply_dispatch_to_net(net_base, cached_rows)
            reference_dispatch_applied = apply_summary.get("applied", 0) > 0
            reference_dispatch_summary = apply_summary
            if reference_dispatch_applied:
                reference_state_used = "post_opf"

    elif reference_state_requested == "custom":
        custom_rows = _dispatch_rows_from_overrides(request.dispatch_overrides)
        if not custom_rows:
            raise HTTPException(
                status_code=400,
                detail="dispatch_overrides must include at least one valid setpoint when reference_state='custom'.",
            )
        apply_summary = _apply_dispatch_to_net(net_base, custom_rows)
        reference_dispatch_applied = apply_summary.get("applied", 0) > 0
        reference_dispatch_summary = apply_summary
        if reference_dispatch_applied:
            reference_state_used = "custom"

    # Run base power flow to get the current operating point
    try:
        pp.runpp(net_base, algorithm="nr", numba=False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Base power flow failed: {e}")

    # A voltage-controlled unit (net.gen) is studied as what the envelope
    # sweeps: an injection of active and reactive power, from where it runs
    # now. Only this study's copy changes; the note says so.
    converted = _voltage_unit_as_injection(net_base, request.gen_name)
    as_injection, unit_q_limits = converted if converted else (None, None)

    # The unit swept, by any name it answers to (`resolve.find_unit`).
    try:
        target = rv.find_unit(net_base, request.gen_name, ("sgen",))
    except rv.ResolveError:
        units = [rv.display(net_base, t, int(i)) for t in ("gen", "sgen") for i in net_base[t].index]
        raise HTTPException(status_code=404, detail=f"No unit named {request.gen_name!r}. Units: {units[:20]}.")
    sgen_idx = target.idx
    resolved_gen_name = target.label

    # Base operating point from the power flow result
    pg_base = round(float(net_base.res_sgen.at[sgen_idx, "p_mw"]), 5)
    qg_base = round(float(net_base.res_sgen.at[sgen_idx, "q_mvar"]), 5)

    # Build sweep ranges
    pg_max_data = _pg_max_for(request, net_base)
    pg_max = pg_max_data.get(
        resolved_gen_name,
        pg_max_data.get(request.gen_name, max(1.0, pg_base * 1.5)),
    )
    p_min = request.p_min_mw if request.p_min_mw is not None else 0.0
    p_max = request.p_max_mw if request.p_max_mw is not None else pg_max
    tan_phi = math.tan(math.acos(0.9))          # PF=0.9 capability boundary
    # Default Q range: exactly the PF=0.9 capability arc at the base active power.
    # Using the rated capability (p_max) would make the range too wide and cause
    # coarse grid spacing near the actual feasibility boundary — which is always
    # close to the base operating point.  A minimum of 0.3 MVAr ensures a sensible
    # range even for near-zero generators.
    q_cap_base  = max(pg_base * tan_phi, 0.3)   # exact capability at base P
    q_min = request.q_min_mvar if request.q_min_mvar is not None else -q_cap_base
    q_max = request.q_max_mvar if request.q_max_mvar is not None else  q_cap_base
    if unit_q_limits:
        # A synchronous unit's own reactive limits, not a PF 0.9 arc: what the
        # grid accepts within what the machine can give (and the base point
        # is inside them: it ran there).
        q_min = request.q_min_mvar if request.q_min_mvar is not None else min(unit_q_limits[0], qg_base)
        q_max = request.q_max_mvar if request.q_max_mvar is not None else max(unit_q_limits[1], qg_base)

    resolution = max(5, min(request.resolution, 25))
    # Always include the base operating point in the grid so safe_q_range_at_base_p
    # is computed at the exact (pg_base, qg_base) and not a nearby grid cell.
    # Without this, a coarse grid can place qg_base between two grid Q values,
    # making the safe range appear lower than the actual feasibility boundary.
    p_values = sorted(set(list(np.linspace(p_min, p_max, resolution)) + [pg_base]))
    q_values = sorted(set(list(np.linspace(q_min, q_max, resolution)) + [qg_base]))
    grid_points = [(p, q) for p in p_values for q in q_values]

    # Parallel sweep: 1 net copy per worker with warm-start + PQ recycling (zero per-point deepcopy)
    try:
        pp.runpp(net_base, algorithm="nr", numba=False)
    except Exception:  # noqa: BLE001
        pass

    def _run_env_chunk(pts: list[tuple[float, float]]) -> list[dict]:
        net_work = copy.deepcopy(net_base)
        out = []
        for p, q in pts:
            r = _run_envelope_point(
                p, q, net_work, sgen_idx,
                request.vm_upper_pu, request.vm_lower_pu,
                request.max_line_loading_pct, request.max_trafo_loading_pct,
                in_place=True,
            )
            if not r["converged"]:
                net_work = copy.deepcopy(net_base)
            out.append(r)
        return out

    results: list[dict] = []
    n_workers = min(len(grid_points), 8)
    chunk_size = math.ceil(len(grid_points) / max(1, n_workers))
    chunks = [grid_points[k:k + chunk_size] for k in range(0, len(grid_points), chunk_size)]
    with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        for chunk_out in pool.map(_run_env_chunk, chunks):
            results.extend(chunk_out)

    results.sort(key=lambda r: (round(r["p_mw"], 4), round(r["q_mvar"], 4)))

    # Elements outside their limits at every point converged: no output of this
    # unit clears them. Observed live: at the evening peak the line from the
    # external grid is overloaded whatever Gen_bus7 does, every point was red,
    # and the envelope said nothing about what the unit could do.
    converged_points = [r for r in results if r["converged"]]
    everywhere = set.intersection(*(set(r.get("violated") or []) for r in converged_points)) \
        if converged_points else set()
    for r in results:
        r["feasible_apart"] = r["converged"] and set(r.get("violated") or []) <= everywhere

    def _element_label(key: str) -> str:
        etype, idx = key.split(":")
        return _bus_display_name(net_base, int(idx)) if etype == "bus" else _DISPLAY_NAMES[etype](net_base, int(idx))

    # Safe Q range at the closest grid column to pg_base: the unbroken run of
    # feasible points around the base Q — a feasible point past an infeasible
    # one is not reached by moving Q alone, and [min, max] of every feasible Q
    # spanned such gaps. Clipped to the capability the sweep uses (PF 0.9 at
    # the base P, at least 0.3 Mvar): without that floor the range of a unit
    # near 0 MW collapsed to 0, or came out inverted.
    q_cap_at_base_p = round(q_cap_base, 5)
    p_arr = sorted(set(round(r["p_mw"], 4) for r in results))
    closest_p = min(p_arr, key=lambda p: abs(p - pg_base))
    column = sorted((r for r in results if round(r["p_mw"], 4) == closest_p), key=lambda r: r["q_mvar"])
    cap_lo, cap_hi = (min(unit_q_limits[0], qg_base), max(unit_q_limits[1], qg_base)) if unit_q_limits \
        else (-q_cap_at_base_p, q_cap_at_base_p)

    def _safe_range(ok: str):
        feasible_at = [k for k, r in enumerate(column) if r[ok]]
        if not feasible_at:
            return None
        lo_k = hi_k = min(feasible_at, key=lambda k: abs(column[k]["q_mvar"] - qg_base))
        while lo_k > 0 and column[lo_k - 1][ok]:
            lo_k -= 1
        while hi_k < len(column) - 1 and column[hi_k + 1][ok]:
            hi_k += 1
        lo = max(column[lo_k]["q_mvar"], cap_lo)
        hi = min(column[hi_k]["q_mvar"], cap_hi)
        return [round(lo, 5), round(hi, 5)] if lo <= hi else None
    safe_q_range = _safe_range("feasible")
    safe_apart = _safe_range("feasible_apart") if everywhere else None

    n_feasible = sum(1 for r in results if r["feasible"])
    n_converged = sum(1 for r in results if r["converged"])
    unit = resolved_gen_name
    own = (f" (its own limits: {unit_q_limits[0]:g} to {unit_q_limits[1]:g} Mvar)" if unit_q_limits else "")
    stuck = sorted(_element_label(k) for k in everywhere)
    q_step = (q_max - q_min) / max(resolution - 1, 1)

    def _between(rng) -> str:
        # One point of the sweep is a narrow range, as wide as its step at most.
        if abs(rng[1] - rng[0]) < 1e-6:
            return f"only about {rng[0]:.2f} Mvar (the sweep checks every {q_step:.2f} Mvar)"
        return f"between {rng[0]:.2f} and {rng[1]:.2f} Mvar"
    if safe_q_range:
        message = f"At {pg_base:.2f} MW, {unit} can give {_between(safe_q_range)} with every element within its limits{own}."
    else:
        message = f"At {pg_base:.2f} MW, no reactive output of {unit} keeps every element within its limits{own}."
    if stuck:
        one = len(stuck) == 1
        message += (f" {', '.join(stuck)} {'is' if one else 'are'} outside {'its' if one else 'their'} limits at every "
                    f"point of the sweep: {unit} alone cannot clear {'it' if one else 'them'}.")
        message += (f" Apart from {'it' if one else 'them'}, it can give {_between(safe_apart)} without putting "
                    "anything else outside its limits." if safe_apart else
                    f" Apart from {'it' if one else 'them'}, no reactive output keeps everything else within its "
                    "limits either.")

    return {
        "timestamp": ts,
        "gen_name": request.gen_name,
        "resolved_gen_name": resolved_gen_name,
        **({"unit_studied_as_injection": as_injection} if as_injection else {}),
        "reference_state_requested": reference_state_requested,
        "reference_state_used": reference_state_used,
        "reference_dispatch_applied": reference_dispatch_applied,
        "reference_dispatch_summary": reference_dispatch_summary,
        "p_range": [round(p_min, 5), round(p_max, 5)],
        "q_range": [round(q_min, 5), round(q_max, 5)],
        "q_step_mvar": round(q_step, 4),
        "resolution": resolution,
        "n_feasible": n_feasible,
        "n_converged": n_converged,
        "n_total": len(results),
        "base_point": {"p_mw": pg_base, "q_mvar": qg_base},
        "safe_q_range_at_base_p": safe_q_range,
        **({"violated_everywhere": stuck, "safe_q_range_apart_from_them": safe_apart} if stuck else {}),
        "message": message,
        "q_cap_at_base_p": q_cap_at_base_p,
        **({"unit_q_limits_mvar": [round(unit_q_limits[0], 5), round(unit_q_limits[1], 5)],
            "capability": "the unit's own reactive limits"} if unit_q_limits else
           {"capability_curve_pf": 0.9, "capability": "power factor 0.9 at its present output"}),
        "vm_upper_pu": request.vm_upper_pu,
        "vm_lower_pu": request.vm_lower_pu,
        "envelope": results,
    }


def _resolve_hosting_bus(net, bus_input: int | str) -> int:
    """A bus by index or by any name it answers to (`resolve.find`)."""
    try:
        return rv.find(net, bus_input, ("bus",)).idx
    except rv.ResolveError as exc:
        raise _resolution_http(exc) from None


def _hosting_q_target(
    mode: str,
    p_mw: float,
    base_q_mvar: float,
    power_factor: float,
    pf_sign: str,
    q_cap_mvar: float,
) -> float:
    """Compute the candidate Q dispatch for a trial P under selected q mode."""
    mode_key = str(mode).strip().lower()
    if mode_key == "unity":
        return 0.0
    if mode_key == "fixed_pf":
        q_mag = abs(float(p_mw)) * math.tan(math.acos(float(power_factor)))
        # pandapower sgen sign convention: injection positive, absorption negative.
        return -q_mag if pf_sign == "absorbing" else q_mag
    if mode_key in {"reactive_proxy", "voltage_control"}:
        # First deterministic slice: hold baseline Q and saturate at capability.
        return float(max(-q_cap_mvar, min(q_cap_mvar, base_q_mvar)))
    raise HTTPException(status_code=400, detail="q_mode must be one of: all, unity, fixed_pf, reactive_proxy")


def _build_hosting_binding(
    point_result: dict,
    vm_upper: float,
    vm_lower: float,
    thermal_limit: float,
) -> dict:
    """Convert envelope point feasibility diagnostics into a binding-constraint object."""
    binding = point_result.get("binding_constraint")
    if binding == "upper_voltage":
        return {
            "type": "voltage_upper",
            "element": "max_bus_vm_pu",
            "value": float(point_result.get("max_vm_pu") or 0.0),
            "limit": float(vm_upper),
            "units": "p.u.",
        }
    if binding == "lower_voltage":
        return {
            "type": "voltage_lower",
            "element": "min_bus_vm_pu",
            "value": float(point_result.get("min_vm_pu") or 0.0),
            "limit": float(vm_lower),
            "units": "p.u.",
        }
    if binding == "thermal":
        # The branch type that binds, against its own limit (review 2.12);
        # `thermal_limit` remains the fallback for results without it.
        own = point_result.get("thermal") or {}
        out = {
            "type": "thermal",
            "element": "max_branch_loading",
            "value": float(own.get("value", point_result.get("max_loading_pct") or 0.0)),
            "limit": float(own.get("limit", thermal_limit)),
            "units": "%",
        }
        if own.get("branch_type"):
            out["branch_type"] = own["branch_type"]
        return out
    if binding == "no_convergence":
        return {
            "type": "no_convergence",
            "element": "power_flow",
            "value": 1.0,
            "limit": 0.0,
            "units": "flag",
        }
    if binding == "search_cap":
        return {
            "type": "search_cap",
            "element": "search_upper_bound",
            "value": float(point_result.get("p_mw") or 0.0),
            "limit": float(point_result.get("search_limit_mw") or 0.0),
            "units": "MW",
        }
    return {
        "type": "none",
        "element": "none",
        "value": 0.0,
        "limit": 0.0,
        "units": "n/a",
    }


# Bisection steps of both hosting-capacity searches (deterministic and
# probabilistic: 40 and 30 before); the tolerance ends either long before.
_HOSTING_MAX_ITER = 40


def _solve_hosting_capacity_mode(
    net_base,
    bus_idx: int,
    mode: str,
    power_factor: float,
    pf_sign: str,
    base_q_mvar: float,
    p_max_search_mw: float,
    tolerance_mw: float,
    vm_upper_pu: float,
    vm_lower_pu: float,
    max_line_loading_pct: float,
    max_trafo_loading_pct: float,
) -> dict:
    """Deterministic single-mode hosting capacity via bisection."""
    net_probe = copy.deepcopy(net_base)
    test_idx = int(net_probe.sgen.index.max() + 1) if len(net_probe.sgen.index) else 0
    pp.create_sgen(
        net_probe,
        bus=int(bus_idx),
        p_mw=0.0,
        q_mvar=0.0,
        name=f"HC_TEST_{mode}_{bus_idx}",
        in_service=True,
    )

    if mode == "reactive_proxy":
        q_cap_mvar = max(0.1, float(p_max_search_mw) * math.tan(math.acos(0.9)))
    else:
        q_cap_mvar = max(0.1, float(p_max_search_mw) * math.tan(math.acos(float(power_factor))))

    low = 0.0
    high = float(p_max_search_mw)
    best_p = 0.0
    best_diag = None
    first_infeasible_p = None
    first_infeasible_diag = None
    last_diag = None
    converged = False
    max_iter = _HOSTING_MAX_ITER

    # Pre-solve net_probe once so bisection reuses it in-place with warm-start + PQ recycling.
    try:
        pp.runpp(net_probe, algorithm="nr", numba=False)
    except Exception:  # noqa: BLE001
        pass

    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        q_mid = _hosting_q_target(mode, mid, base_q_mvar, power_factor, pf_sign, q_cap_mvar)
        diag = _run_envelope_point(
            mid,
            q_mid,
            net_probe,
            test_idx,
            vm_upper_pu,
            vm_lower_pu,
            max_line_loading_pct,
            max_trafo_loading_pct,
            in_place=True,
        )
        last_diag = diag
        if diag.get("feasible"):
            best_p = mid
            best_diag = diag
            low = mid
        else:
            # Track the nearest infeasible point from above the feasible frontier.
            if first_infeasible_p is None or mid < first_infeasible_p:
                first_infeasible_p = mid
                first_infeasible_diag = diag
            high = mid
        if (high - low) <= tolerance_mw:
            converged = True
            break

    had_feasible = best_diag is not None
    if best_diag is None:
        best_diag = last_diag or {
            "binding_constraint": "no_convergence",
            "max_vm_pu": None,
            "min_vm_pu": None,
            "max_loading_pct": None,
        }

    hit_search_cap = first_infeasible_diag is None and best_p >= (float(p_max_search_mw) - float(tolerance_mw))
    if (not had_feasible) and first_infeasible_diag is not None:
        binding_diag = first_infeasible_diag
        binding_source = "first_infeasible"
        termination_reason = "no_feasible_point"
    elif first_infeasible_diag is not None:
        binding_diag = first_infeasible_diag
        binding_source = "first_infeasible"
        termination_reason = "limit_found" if converged else "max_iter"
    elif hit_search_cap:
        binding_diag = {
            "binding_constraint": "search_cap",
            "p_mw": float(best_p),
            "search_limit_mw": float(p_max_search_mw),
        }
        binding_source = "search_cap"
        termination_reason = "search_cap_reached"
    else:
        binding_diag = best_diag
        binding_source = "best_feasible"
        termination_reason = "converged_feasible"

    payload = {
        "q_mode": mode,
        "hosting_capacity_mw": round(float(best_p), 4),
        "binding_constraint": _build_hosting_binding(
            binding_diag,
            vm_upper_pu,
            vm_lower_pu,
            max(float(max_line_loading_pct), float(max_trafo_loading_pct)),
        ),
        "converged": bool(converged),
        "termination_reason": termination_reason,
        "binding_source": binding_source,
        "p_first_infeasible_mw": round(float(first_infeasible_p), 4) if first_infeasible_p is not None else None,
        "feasibility_gap_mw": (
            round(float(first_infeasible_p - best_p), 4)
            if first_infeasible_p is not None else None
        ),
    }
    # A bisection that did not converge still carries a `hosting_capacity_mw`,
    # and nothing in the number itself says it is the last iterate rather than
    # an answer. Withdrawing it leaves `p_first_infeasible_mw` and the
    # termination reason, so the turn still has true figures to report.
    if not converged:
        withdrawal.mark_unusable(
            payload,
            "The hosting-capacity bisection did not converge; the value is the "
            "last iterate, not a determined capacity.",
        )
        payload["hosting_capacity_mw_unconverged"] = payload.pop("hosting_capacity_mw")
        payload["hosting_capacity_mw"] = None
    return payload


def _uses_measured_dataset(grid_profile: dict) -> bool:
    """Return whether the active profile is backed by measured historical data."""
    measurement_source = str(grid_profile.get("measurement_source") or "").strip().casefold()
    return measurement_source in {"measured", "pickle", "historical"}


def _draw_hosting_uncertainty_samples(
    n_samples: int,
    added_gen_sigma: float,
    load_sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw bounded availability and load multipliers for hosting analysis."""
    from scipy.stats.qmc import LatinHypercube
    from scipy.stats import norm as sp_norm

    n = max(10, min(int(n_samples), 1000))
    sampler = LatinHypercube(d=2, seed=42)
    unit_samples = sampler.random(n=n)

    if float(added_gen_sigma) <= 0.0:
        availability = np.ones(n, dtype=float)
    else:
        availability = sp_norm.ppf(unit_samples[:, 0], loc=1.0, scale=float(added_gen_sigma)).clip(0.0, 1.0)

    if float(load_sigma) <= 0.0:
        load_mults = np.ones(n, dtype=float)
    else:
        load_mults = sp_norm.ppf(unit_samples[:, 1], loc=1.0, scale=float(load_sigma)).clip(0.01, 3.0)

    return availability, load_mults


def _run_hosting_probabilistic_sample(
    availability: float,
    load_mult: float,
    net_base,
    sgen_idx: int,
    p_candidate_mw: float,
    q_mode: str,
    power_factor: float,
    pf_sign: str,
    base_q_mvar: float,
    q_cap_mvar: float,
    vm_upper_pu: float,
    vm_lower_pu: float,
    max_line_loading_pct: float,
    max_trafo_loading_pct: float,
) -> dict:
    """Evaluate one uncertain realization for a hosting-capacity candidate."""
    net_copy = copy.deepcopy(net_base)
    if abs(float(load_mult) - 1.0) > 1e-6 and len(net_copy.load.index) > 0:
        _scale_loads(net_copy, float(load_mult))

    realized_p = max(0.0, float(availability) * float(p_candidate_mw))
    q_mvar = _hosting_q_target(q_mode, realized_p, base_q_mvar, power_factor, pf_sign, q_cap_mvar)
    return _run_envelope_point(
        realized_p,
        q_mvar,
        net_copy,
        sgen_idx,
        vm_upper_pu,
        vm_lower_pu,
        max_line_loading_pct,
        max_trafo_loading_pct,
        in_place=True,
    )


def _aggregate_hosting_probabilistic_binding(
    sample_diags: list[dict],
    risk_threshold: float,
    n_samples: int,
    vm_upper_pu: float,
    vm_lower_pu: float,
    thermal_limit: float,
) -> dict:
    """Summarize the dominant violation mechanism at a probabilistic boundary."""
    non_converged = sum(1 for diag in sample_diags if not diag.get("converged", False))
    if non_converged:
        return {
            "type": "no_convergence",
            "element": "monte_carlo_samples",
            "value": float(non_converged),
            "limit": 0.0,
            "units": "count",
            "sample_probability": round(non_converged / max(1, int(n_samples)), 4),
            "risk_threshold": float(risk_threshold),
        }

    feasible = [diag for diag in sample_diags if diag.get("converged", False)]
    if not feasible:
        return {
            "type": "no_convergence",
            "element": "monte_carlo_samples",
            "value": 1.0,
            "limit": 0.0,
            "units": "flag",
            "sample_probability": 1.0,
            "risk_threshold": float(risk_threshold),
        }

    counts = {
        "upper_voltage": sum(1 for diag in feasible if diag.get("binding_constraint") == "upper_voltage"),
        "lower_voltage": sum(1 for diag in feasible if diag.get("binding_constraint") == "lower_voltage"),
        "thermal": sum(1 for diag in feasible if diag.get("binding_constraint") == "thermal"),
    }
    dominant = max(counts, key=counts.get)
    dominant_count = counts[dominant]
    if dominant_count <= 0:
        return {
            "type": "none",
            "element": "none",
            "value": 0.0,
            "limit": float(risk_threshold),
            "units": "probability",
            "sample_probability": 0.0,
            "risk_threshold": float(risk_threshold),
        }

    if dominant == "upper_voltage":
        worst_diag = max(
            (diag for diag in feasible if diag.get("binding_constraint") == "upper_voltage"),
            key=lambda diag: float(diag.get("max_vm_pu") or -1.0),
        )
    elif dominant == "lower_voltage":
        worst_diag = min(
            (diag for diag in feasible if diag.get("binding_constraint") == "lower_voltage"),
            key=lambda diag: float(diag.get("min_vm_pu") or 99.0),
        )
    else:
        worst_diag = max(
            (diag for diag in feasible if diag.get("binding_constraint") == "thermal"),
            key=lambda diag: float(diag.get("max_loading_pct") or -1.0),
        )

    binding = _build_hosting_binding(worst_diag, vm_upper_pu, vm_lower_pu, thermal_limit)
    binding["sample_probability"] = round(dominant_count / max(1, int(n_samples)), 4)
    binding["risk_threshold"] = float(risk_threshold)
    return binding


def _solve_hosting_capacity_mode_probabilistic(
    net_base,
    bus_idx: int,
    q_mode: str,
    power_factor: float,
    pf_sign: str,
    base_q_mvar: float,
    p_max_search_mw: float,
    tolerance_mw: float,
    vm_upper_pu: float,
    vm_lower_pu: float,
    max_line_loading_pct: float,
    max_trafo_loading_pct: float,
    risk_threshold: float,
    n_samples: int,
    added_gen_sigma: float,
    load_sigma: float,
) -> dict:
    """Probabilistic single-mode hosting capacity via bisection on violation risk."""
    net_probe = copy.deepcopy(net_base)
    test_idx = int(net_probe.sgen.index.max() + 1) if len(net_probe.sgen.index) else 0
    pp.create_sgen(
        net_probe,
        bus=int(bus_idx),
        p_mw=0.0,
        q_mvar=0.0,
        name=f"HC_TEST_{q_mode}_{bus_idx}",
        in_service=True,
    )

    if q_mode == "reactive_proxy":
        q_cap_mvar = max(0.1, float(p_max_search_mw) * math.tan(math.acos(0.9)))
    else:
        q_cap_mvar = max(0.1, float(p_max_search_mw) * math.tan(math.acos(float(power_factor))))

    low = 0.0
    high = float(p_max_search_mw)
    best_p = 0.0
    best_eval = None
    first_infeasible_p = None
    first_infeasible_eval = None
    last_eval = None
    converged = False
    max_iter = _HOSTING_MAX_ITER

    # Hoist LHS draw, base PF solve, worker-local net copies, and thread pool OUTSIDE the bisection loop:
    # eliminates up to 2 * n_samples * max_iter deepcopies per bus!
    availability, load_mults = _draw_hosting_uncertainty_samples(n_samples, added_gen_sigma, load_sigma)
    n_s = len(availability)
    try:
        pp.runpp(net_probe, algorithm="nr", numba=False)
    except Exception:  # noqa: BLE001
        pass
    load_p0 = net_probe.load["p_mw"].to_numpy(dtype=np.float64, copy=True) if len(net_probe.load) else None
    load_q0 = net_probe.load["q_mvar"].to_numpy(dtype=np.float64, copy=True) if len(net_probe.load) else None
    has_load = load_p0 is not None and len(load_p0) > 0
    n_workers = min(n_s, 8)
    worker_nets = [copy.deepcopy(net_probe) for _ in range(n_workers)]
    worker_chunks = [list(range(w, n_s, n_workers)) for w in range(n_workers)]

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for _ in range(max_iter):
            mid = 0.5 * (low + high)

            def _eval_hc_chunk(worker_idx: int, p_cand: float = mid) -> list[dict]:
                net_w = worker_nets[worker_idx]
                out_w: list[dict] = []
                for i in worker_chunks[worker_idx]:
                    if has_load:
                        lm = float(load_mults[i])
                        net_w.load["p_mw"] = load_p0 * lm
                        net_w.load["q_mvar"] = load_q0 * lm
                    realized_p = max(0.0, float(availability[i]) * p_cand)
                    q_mvar = _hosting_q_target(q_mode, realized_p, base_q_mvar, power_factor, pf_sign, q_cap_mvar)
                    diag_i = _run_envelope_point(
                        realized_p,
                        q_mvar,
                        net_w,
                        test_idx,
                        vm_upper_pu,
                        vm_lower_pu,
                        max_line_loading_pct,
                        max_trafo_loading_pct,
                        in_place=True,
                    )
                    if not diag_i.get("converged", False):
                        net_w = worker_nets[worker_idx] = copy.deepcopy(net_probe)
                    out_w.append(diag_i)
                return out_w

            diags: list[dict] = []
            for chunk_out in pool.map(_eval_hc_chunk, range(n_workers)):
                diags.extend(chunk_out)

            if not diags:
                eval_res = {
                    "p_mw": float(mid),
                    "n_samples": int(n_s),
                    "n_converged": 0,
                    "p_any_violation": 1.0,
                    "binding_constraint": {
                        "type": "no_convergence",
                        "element": "monte_carlo_samples",
                        "value": 1.0,
                        "limit": 0.0,
                        "units": "flag",
                        "sample_probability": 1.0,
                        "risk_threshold": float(risk_threshold),
                    },
                    "feasible": False,
                }
            else:
                violation_count = sum(1 for diag in diags if not diag.get("feasible", False))
                p_any_violation = violation_count / len(diags)
                eval_res = {
                    "p_mw": float(mid),
                    "n_samples": int(n_s),
                    "n_converged": int(len(diags)),
                    "p_any_violation": round(p_any_violation, 4),
                    "binding_constraint": _aggregate_hosting_probabilistic_binding(
                        diags,
                        risk_threshold,
                        n_s,
                        vm_upper_pu,
                        vm_lower_pu,
                        max(float(max_line_loading_pct), float(max_trafo_loading_pct)),
                    ),
                    "feasible": p_any_violation <= float(risk_threshold),
                }

            last_eval = eval_res
            if eval_res["feasible"]:
                best_p = mid
                best_eval = eval_res
                low = mid
            else:
                if first_infeasible_p is None or mid < first_infeasible_p:
                    first_infeasible_p = mid
                    first_infeasible_eval = eval_res
                high = mid

            if (high - low) <= tolerance_mw:
                converged = True
                break

    had_feasible = best_eval is not None
    if best_eval is None:
        best_eval = last_eval or {
            "p_mw": 0.0,
            "n_samples": max(10, min(int(n_samples), 1000)),
            "n_converged": 0,
            "p_any_violation": 1.0,
            "binding_constraint": {
                "type": "no_convergence",
                "element": "monte_carlo_samples",
                "value": 1.0,
                "limit": 0.0,
                "units": "flag",
                "sample_probability": 1.0,
                "risk_threshold": float(risk_threshold),
            },
            "feasible": False,
        }

    hit_search_cap = first_infeasible_eval is None and best_p >= (float(p_max_search_mw) - float(tolerance_mw))
    if (not had_feasible) and first_infeasible_eval is not None:
        binding = first_infeasible_eval["binding_constraint"]
        binding_source = "first_infeasible"
        termination_reason = "no_feasible_point"
    elif first_infeasible_eval is not None:
        binding = first_infeasible_eval["binding_constraint"]
        binding_source = "first_infeasible"
        termination_reason = "risk_limit_found" if converged else "max_iter"
    elif hit_search_cap:
        binding = {
            "type": "search_cap",
            "element": "search_upper_bound",
            "value": float(best_p),
            "limit": float(p_max_search_mw),
            "units": "MW",
            "sample_probability": float(best_eval.get("p_any_violation") or 0.0),
            "risk_threshold": float(risk_threshold),
        }
        binding_source = "search_cap"
        termination_reason = "search_cap_reached"
    else:
        binding = best_eval["binding_constraint"]
        binding_source = "best_feasible"
        termination_reason = "converged_feasible"

    payload = {
        "q_mode": q_mode,
        "hosting_capacity_mw": round(float(best_p), 4),
        "binding_constraint": binding,
        "converged": bool(converged),
        "termination_reason": termination_reason,
        "binding_source": binding_source,
        "risk_threshold": float(risk_threshold),
        "n_samples": int(best_eval.get("n_samples") or max(10, min(int(n_samples), 1000))),
        "n_converged": int(best_eval.get("n_converged") or 0),
        "p_any_violation_at_best": round(float(best_eval.get("p_any_violation") or 0.0), 4),
        "p_first_infeasible_mw": round(float(first_infeasible_p), 4) if first_infeasible_p is not None else None,
        "feasibility_gap_mw": (
            round(float(first_infeasible_p - best_p), 4)
            if first_infeasible_p is not None else None
        ),
    }
    # Withdrawn as the deterministic search withdraws its own: a bisection
    # that did not converge carries its last iterate, not a capacity.
    if not converged:
        withdrawal.mark_unusable(
            payload,
            "The hosting-capacity bisection did not converge; the value is the "
            "last iterate, not a determined capacity.",
        )
        payload["hosting_capacity_mw_unconverged"] = payload.pop("hosting_capacity_mw")
        payload["hosting_capacity_mw"] = None
    return payload


@app.post("/api/flexibility/hosting_capacity")
@_off_event_loop
async def compute_hosting_capacity(request: HostingCapacityRequest):
    """Hosting-capacity scan for one bus.

    Supports deterministic mode and a first probabilistic slice with bounded
    uncertainty on the added injection.
    """
    if str(request.q_mode).strip().lower() in {"all", ""}:
        modes = ["unity", "fixed_pf", "reactive_proxy"]
    else:
        requested_mode = str(request.q_mode).strip().lower()
        modes = ["reactive_proxy" if requested_mode == "voltage_control" else requested_mode]

    invalid_modes = [m for m in modes if m not in {"unity", "fixed_pf", "reactive_proxy"}]
    if invalid_modes:
        raise HTTPException(status_code=400, detail="q_mode must be one of: all, unity, fixed_pf, reactive_proxy")
    requested_run_mode = str(request.mode).strip().lower()
    if requested_run_mode not in {"deterministic", "probabilistic"}:
        raise HTTPException(status_code=400, detail="mode must be 'deterministic' or 'probabilistic'.")
    if not 0.8 <= float(request.power_factor) <= 1.0:
        raise HTTPException(status_code=400, detail="power_factor must be within [0.8, 1.0].")
    if str(request.pf_sign).strip().lower() not in {"absorbing", "injecting"}:
        raise HTTPException(status_code=400, detail="pf_sign must be 'absorbing' or 'injecting'.")
    if float(request.tolerance_mw) <= 0.0:
        raise HTTPException(status_code=400, detail="tolerance_mw must be > 0.")
    if not 0.0 <= float(request.risk_threshold) <= 1.0:
        raise HTTPException(status_code=400, detail="risk_threshold must be within [0, 1].")
    if int(request.n_samples) <= 0:
        raise HTTPException(status_code=400, detail="n_samples must be > 0.")
    if float(request.added_gen_sigma) < 0.0:
        raise HTTPException(status_code=400, detail="added_gen_sigma must be >= 0.")
    if float(request.load_sigma) < 0.0:
        raise HTTPException(status_code=400, detail="load_sigma must be >= 0.")
    uncertainty_scope = str(request.uncertainty_scope).strip().lower()
    if uncertainty_scope not in {"added_generation_only", "added_generation_plus_load"}:
        raise HTTPException(
            status_code=400,
            detail="uncertainty_scope must be 'added_generation_only' or 'added_generation_plus_load'.",
        )

    timestamps = app_data.get("timestamps", []) or []
    measurements = app_data.get("measurements", {}) or {}
    grid_profile = app_data.get("grid_profile", {}) or {}
    system_name = str(grid_profile.get("name") or grid_profile.get("grid_type") or "active system")
    if not timestamps or not measurements:
        return {
            "error": (
                f"compute_hosting_capacity requires an attached time series or initialized operating point; "
                f"the active system '{system_name}' does not expose measurements in this run."
            ),
            "system_name": system_name,
            "bus": request.bus,
        }

    target_ts = _resolve_tick(request.data_source, request.timestamp)
    measurement_prod_cons = prepare_measurement_df(_lookup_measurement_df(target_ts, request.data_source))
    net_base = copy.deepcopy(_net_for(request))
    net_base, _ = _assign_tick(net_base, measurement_prod_cons, target_ts, _dataset_of(request))

    bus_input_text = str(request.bus).strip().lower()
    scan_all_buses = bool(requested_run_mode == "deterministic" and bus_input_text == "all")
    if requested_run_mode == "probabilistic" and bus_input_text == "all":
        raise HTTPException(
            status_code=400,
            detail="bus='all' is currently supported only for deterministic mode.",
        )

    if request.p_max_search_mw is not None:
        p_max_search_mw = float(request.p_max_search_mw)
    else:
        p_existing = float(net_base.sgen["p_mw"].abs().max()) if not net_base.sgen.empty else 1.0
        p_max_search_mw = max(1.0, 2.0 * p_existing)

    if p_max_search_mw <= 0.0:
        raise HTTPException(status_code=400, detail="p_max_search_mw must be > 0.")

    def _base_q_for_bus(local_bus_idx: int) -> float:
        """Reactive baseline of the units already at this bus: half of what
        they inject at this tick, absorbed.

        Read from the set-points this tick gave them — a static generator
        injects exactly its set-point, scaled. `res_sgen` held the stored
        network's last power flow (another tick, as no power flow had run on
        this copy), and an out-of-service unit counted with its set-point.
        """
        sg = net_base.sgen
        if sg.empty or "bus" not in sg.columns:
            return 0.0
        rows = sg[(sg["bus"].astype(int) == int(local_bus_idx)) & sg["in_service"].astype(bool)]
        if rows.empty:
            return 0.0
        scaling = rows["scaling"].fillna(1.0) if "scaling" in rows.columns else 1.0
        return -0.5 * float((rows["q_mvar"].fillna(0.0) * scaling).sum())

    bus_targets = (
        [{"bus_index": int(idx), "bus": _bus_display_name(net_base, int(idx))} for idx in net_base.bus.index]
        if scan_all_buses
        else [{"bus_index": int(_resolve_hosting_bus(net_base, request.bus)), "bus": _bus_display_name(net_base, int(_resolve_hosting_bus(net_base, request.bus)))}]
    )

    if len(bus_targets) == 1 and not scan_all_buses:
        # avoid duplicate resolver calls in the single-bus branch
        bus_targets[0]["bus_index"] = int(_resolve_hosting_bus(net_base, request.bus))
        bus_targets[0]["bus"] = _bus_display_name(net_base, int(bus_targets[0]["bus_index"]))

    bus_results = []
    synthetic_uncertainty = bool(requested_run_mode == "probabilistic" and not _uses_measured_dataset(grid_profile))
    effective_load_sigma = float(request.load_sigma) if uncertainty_scope == "added_generation_plus_load" else 0.0
    for bus_target in bus_targets:
        bus_idx = int(bus_target["bus_index"])
        base_q_mvar = _base_q_for_bus(bus_idx)
        mode_results = []
        for mode in modes:
            if requested_run_mode == "probabilistic":
                mode_res = _solve_hosting_capacity_mode_probabilistic(
                    net_base=net_base,
                    bus_idx=bus_idx,
                    q_mode=mode,
                    power_factor=float(request.power_factor),
                    pf_sign=str(request.pf_sign).strip().lower(),
                    base_q_mvar=float(base_q_mvar),
                    p_max_search_mw=p_max_search_mw,
                    tolerance_mw=float(request.tolerance_mw),
                    vm_upper_pu=float(request.vm_upper_pu),
                    vm_lower_pu=float(request.vm_lower_pu),
                    max_line_loading_pct=float(request.max_line_loading_pct),
                    max_trafo_loading_pct=float(request.max_trafo_loading_pct),
                    risk_threshold=float(request.risk_threshold),
                    n_samples=int(request.n_samples),
                    added_gen_sigma=float(request.added_gen_sigma),
                    load_sigma=effective_load_sigma,
                )
            else:
                mode_res = _solve_hosting_capacity_mode(
                    net_base=net_base,
                    bus_idx=bus_idx,
                    mode=mode,
                    power_factor=float(request.power_factor),
                    pf_sign=str(request.pf_sign).strip().lower(),
                    base_q_mvar=float(base_q_mvar),
                    p_max_search_mw=p_max_search_mw,
                    tolerance_mw=float(request.tolerance_mw),
                    vm_upper_pu=float(request.vm_upper_pu),
                    vm_lower_pu=float(request.vm_lower_pu),
                    max_line_loading_pct=float(request.max_line_loading_pct),
                    max_trafo_loading_pct=float(request.max_trafo_loading_pct),
                )
            mode_results.append(mode_res)

        bus_results.append(
            {
                "bus": str(bus_target["bus"]),
                "bus_index": int(bus_idx),
                "results": mode_results,
            }
        )

    results = bus_results[0]["results"] if len(bus_results) == 1 else []

    notes = []
    if requested_run_mode == "probabilistic":
        notes.append("Probabilistic hosting uses bounded availability uncertainty on the added generator, so realized injection stays between zero and the candidate hosting value.")
        notes.append(f"Uncertainty scope: {uncertainty_scope}.")
        if uncertainty_scope == "added_generation_plus_load" and effective_load_sigma > 0.0:
            notes.append("Load uncertainty is applied multiplicatively on top of the current operating point during each sample.")
        if synthetic_uncertainty:
            notes.append("Synthetic uncertainty is active because the current system does not have an attached measured historical dataset.")
    else:
        notes.append("First hosting-capacity slice: deterministic only.")
        if scan_all_buses:
            notes.append("Deterministic all-bus scan evaluated every network bus independently at the same operating point.")
    notes.append("reactive_proxy uses a damped current-Q baseline clipped to capability as an initial approximation.")

    bus_scan_summary = None
    if scan_all_buses:
        ranking_rows = []
        ranking_rows_by_mode = {
            "unity": [],
            "fixed_pf": [],
            "reactive_proxy": [],
        }
        for entry in bus_results:
            for mode_row in entry["results"]:
                row = {
                    "bus": entry["bus"],
                    "bus_index": int(entry["bus_index"]),
                    "q_mode": mode_row.get("q_mode"),
                    "hosting_capacity_mw": float(mode_row.get("hosting_capacity_mw") or 0.0),
                    "binding_type": str((mode_row.get("binding_constraint") or {}).get("type", "none")),
                }
                ranking_rows.append(row)
                mode_key = str(mode_row.get("q_mode") or "").strip().lower()
                if mode_key in ranking_rows_by_mode:
                    ranking_rows_by_mode[mode_key].append(row)
        ranking_rows.sort(key=lambda row: row["hosting_capacity_mw"], reverse=True)
        top_n = ranking_rows[: min(15, len(ranking_rows))]
        top_rows_by_mode = {}
        for mode_key, rows in ranking_rows_by_mode.items():
            rows_sorted = sorted(rows, key=lambda row: row["hosting_capacity_mw"], reverse=True)
            top_rows_by_mode[mode_key] = rows_sorted[: min(5, len(rows_sorted))]
        bus_scan_summary = {
            "n_buses_evaluated": len(bus_results),
            "n_rows": len(ranking_rows),
            "top_rows": top_n,
            "top_rows_by_mode": top_rows_by_mode,
        }

    return {
        "bus": "all" if scan_all_buses else f"{bus_results[0]['bus']}",
        "bus_index": None if scan_all_buses else int(bus_results[0]["bus_index"]),
        "mode": requested_run_mode,
        "risk_threshold": float(request.risk_threshold) if requested_run_mode == "probabilistic" else None,
        "synthetic_uncertainty": synthetic_uncertainty,
        "uncertainty_scope": uncertainty_scope if requested_run_mode == "probabilistic" else None,
        "scan_scope": "all_buses" if scan_all_buses else "single_bus",
        "timestamp": target_ts,
        "q_mode_requested": request.q_mode,
        "power_factor": float(request.power_factor),
        "pf_sign": str(request.pf_sign).strip().lower(),
        "p_max_search_mw": float(p_max_search_mw),
        "tolerance_mw": float(request.tolerance_mw),
        "n_samples": int(request.n_samples) if requested_run_mode == "probabilistic" else None,
        "uncertainty_model": (
            {
                "added_generation": {
                    "distribution": "bounded_normal_availability",
                    "sigma": float(request.added_gen_sigma),
                    "bounds": [0.0, 1.0],
                },
                "load_multiplier": {
                    "distribution": "normal",
                    "sigma": float(effective_load_sigma),
                    "bounds": [0.01, 3.0],
                    "active": bool(uncertainty_scope == "added_generation_plus_load" and effective_load_sigma > 0.0),
                },
            }
            if requested_run_mode == "probabilistic" else None
        ),
        "data_source": _dataset_label(request),
        "thresholds_used": {
            "vm_upper_pu": float(request.vm_upper_pu),
            "vm_lower_pu": float(request.vm_lower_pu),
            "max_line_loading_pct": float(request.max_line_loading_pct),
            "max_trafo_loading_pct": float(request.max_trafo_loading_pct),
        },
        "bus_results": bus_results if scan_all_buses else None,
        "bus_scan_summary": bus_scan_summary,
        "results": results,
        "notes": notes,
    }


def _flex_prices(net, model) -> tuple[fo.Prices, dict]:
    """The cost table's prices for the units and external grid in `model`, and
    where each came from. Units a proposal added get the default for their kind."""
    loaded = app_data.get("net_loaded")
    rows = ({r["unit"]: r for r in uc.table(loaded, app_data.get("unit_costs") or {}, _variable_units(loaded))}
            if loaded is not None else {})
    added = {r["unit"]: r for r in uc.defaults(net) if r.get("proposed")}
    key_of = {gm.unit_name(net, t, i): gm.unit_key(net, t, i) for t in ("gen", "sgen") for i in net[t].index}
    up, down, q, sources = {}, {}, {}, {}
    for g in model.G:
        row = rows.get(key_of.get(g, g)) or added.get(g)
        if row is None:
            continue
        up[g], down[g], q[g] = row.get("up_eur_per_mwh"), row.get("down_eur_per_mwh"), row.get("q_eur_per_mvarh")
        sources[g] = sorted({(row.get("source") or {}).get(k, "synthetic")
                             for k in ("up_eur_per_mwh", "down_eur_per_mwh", "q_eur_per_mvarh")})
    imp, band, penalty = {}, {}, {}
    for position, e in enumerate(model.Ext):
        idx = net.ext_grid.index[position] if position < len(net.ext_grid) else None
        row = rows.get(uc.ext_grid_name(net, idx)) if idx is not None else None
        if row is None:
            continue
        imp[e], band[e], penalty[e] = (row.get("cost_eur_per_mwh"), row.get("q_band_tan_phi"),
                                       row.get("q_penalty_eur_per_mvarh"))
        sources[str(e)] = sorted({(row.get("source") or {}).get(k, "synthetic")
                                  for k in ("cost_eur_per_mwh", "q_band_tan_phi", "q_penalty_eur_per_mvarh")})
    _avail, dr, relief, _src = _load_prices(net)
    return fo.Prices(up, down, q, imp, band, penalty, dr=dr, relief=relief), sources


def _load_prices(net) -> tuple[dict, dict, dict, list]:
    """Per load of `net` (by index): the MW of demand response available now
    (its share of the load as it stands — scaled, at this moment), and the
    €/MWh of demand response and of load relief, from the cost table; and
    where those figures come from. A load a proposal added has the defaults."""
    loaded = app_data.get("net_loaded")
    rows = ({r["unit"]: r for r in uc.load_table(loaded, app_data.get("unit_costs") or {})}
            if loaded is not None else {})
    added = {r["unit"]: r for r in uc.load_defaults(net)}
    avail, dr, relief, sources = {}, {}, {}, set()
    for idx in net.load.index:
        name = uc.load_name(net, idx)
        row = rows.get(name) or added.get(name)
        if row is None:
            continue
        scale = net.load.at[idx, "scaling"] if "scaling" in net.load.columns else 1.0
        scale = 1.0 if scale is None or scale != scale else float(scale)
        p = max(float(net.load.at[idx, "p_mw"]) * scale, 0.0)
        avail[int(idx)] = p * float(row.get("dr_share_pct") or 0.0) / 100.0
        dr[int(idx)], relief[int(idx)] = row.get("dr_eur_per_mwh"), row.get("relief_eur_per_mwh")
        sources |= set((row.get("source") or {}).values())
    return avail, dr, relief, sorted(sources)


def _load_flex(net) -> dict:
    """What the OPF may reduce at each load (`flex_engine` load_flex): its
    demand response, MW. Load relief covers the rest. Used only when a
    strategy frees them; the default dispatch never touches a load."""
    return _load_prices(net)[0]


def _load_label(net, idx) -> dict:
    """A load as results name it: its name now and its bus."""
    idx = int(idx)
    if idx not in net.load.index:
        return {"load": f"Load {idx}", "bus": None}
    return {"load": naming.display(net, "load", idx), "bus": _bus_display_name(net, int(net.load.at[idx, "bus"]))}


def _load_actions(net, option) -> list[dict]:
    """The load reductions an option asks for, by load: demand response and
    load relief, MW."""
    out = []
    for idx in sorted(set(option.dr or {}) | set(option.relief or {})):
        dr_mw, relief_mw = (option.dr or {}).get(idx, 0.0), (option.relief or {}).get(idx, 0.0)
        out.append({**_load_label(net, idx), "demand_response_mw": round(dr_mw, 3),
                    "load_relief_mw": round(relief_mw, 3)})
    return out


def _finite_exchange(net) -> bool:
    res = getattr(net, "res_ext_grid", None)
    return (res is not None and len(res) == len(net.ext_grid) and len(res) > 0
            and bool(np.isfinite(res["p_mw"].to_numpy(dtype=float)).all()))


# An option the power flow confirms: within the band (this close), at most 100 %
# of every rating (this close: an option at its rating is within it), every
# unit within its reactive limits (this close).
_PF_VM_TOL, _PF_LOADING_MAX, _PF_LOADING_TOL, _PF_Q_TOL = 0.002, 100.0, 0.1, 0.5


def _apply_option_dispatch(net, option, units: bool = True, loads: bool = True, held: bool = False) -> None:
    """An option's dispatch onto `net` (in place): every unit's active power,
    the set-point of a unit that holds a voltage, the reactive output of one
    that does not; and its load reductions. The external grid takes the
    balance, as in the OPF. `held` (at a later moment than it was computed
    for): only what the option told a unit to change stays — every other unit
    follows its own schedule there, as it would in operation."""
    where = {gm.unit_name(net, table, idx): (table, idx) for table in ("gen", "sgen") for idx in net[table].index}
    told = option.instructions if held else None
    for unit, p in (option.p if units else {}).items():
        if unit not in where or (told is not None and unit not in told):
            continue
        what = told.get(unit, "") if told is not None else "P+V+Q"
        table, idx = where[unit]
        if "P" in what:
            net[table].at[idx, "p_mw"] = p
        bus = (option.vc_bus or {}).get(unit)
        if table == "gen" and bus is not None and option.v.get(bus) is not None:
            if "V" in what:
                net.gen.at[idx, "vm_pu"] = option.v[bus]      # the set-point the option gives it
        elif table == "sgen" and "Q" in what:
            net.sgen.at[idx, "q_mvar"] = option.q.get(unit, net.sgen.at[idx, "q_mvar"])
    # Load reductions (demand response, load relief), each load keeping its power factor.
    for idx in (set(option.dr or {}) | set(option.relief or {})) if loads else ():
        if idx not in net.load.index:
            continue
        scale = net.load.at[idx, "scaling"] if "scaling" in net.load.columns else 1.0
        scale = 1.0 if scale is None or scale != scale else float(scale)
        served = float(net.load.at[idx, "p_mw"]) * scale
        cut = (option.dr or {}).get(idx, 0.0) + (option.relief or {}).get(idx, 0.0)
        share = max(1.0 - cut / served, 0.0) if served > 1e-9 else 1.0
        net.load.at[idx, "p_mw"] = float(net.load.at[idx, "p_mw"]) * share
        net.load.at[idx, "q_mvar"] = float(net.load.at[idx, "q_mvar"]) * share


def _conditions_key() -> str:
    """What an option's dispatch depends on besides its moment: how the units
    are modelled and named, and the load power factor."""
    return json.dumps({"gm": app_data.get("generator_model") or {}, "names": app_data.get("element_names") or {},
                       "pf": app_data.get("load_power_factor")}, sort_keys=True, default=str)


_MAX_OPTION_SETS = 20


def _remember_options(request, ts: str, kept: list, outage: dict | None, held: dict | None) -> str:
    """Keep a set of options in memory so a later study can apply one of them
    (the N-1 screen): its moment, network, load level, outage, conditions and
    each option's dispatch. Returns the set's id ("S3")."""
    sets = app_data.setdefault("option_sets", {})
    app_data["option_set_counter"] = app_data.get("option_set_counter", 0) + 1
    set_id = f"S{app_data['option_set_counter']}"
    sets[set_id] = {"id": set_id, "timestamp": ts, "network": request.network or "base",
                    "data_source": request.data_source, "load_scaling_factor": request.load_scaling_factor,
                    "outage": outage, "held_units": held or {}, "conditions": _conditions_key(),
                    "options": {o.id: o for o, _ in kept}}
    for old in list(sets)[:-_MAX_OPTION_SETS]:
        sets.pop(old)
    _save_option_sets()
    return set_id


def _resolve_option(ref: str) -> tuple[dict, object]:
    """A stored option by its reference: "S3:cheapest", or "cheapest" (the
    newest set that has one). Refuses, with the reason, an unknown one and one
    computed under other unit models, names or load power factor."""
    sets = app_data.get("option_sets") or {}
    text = str(ref or "").strip().replace("·", ":")
    set_id, _, oid = text.rpartition(":")
    oid = oid.strip()
    candidates = [sets[set_id.strip()]] if set_id.strip() in sets else (
        [] if set_id.strip() else [s for s in reversed(sets.values()) if oid in s["options"]])
    found = next((s for s in candidates if oid in s["options"]), None)
    if found is None:
        known = [f"{s['id']}:{o}" for s in list(sets.values())[-3:] for o in s["options"]]
        raise HTTPException(status_code=400, detail=(
            f"option: there is no option {ref!r}" + (f". Options kept now: {', '.join(known)}." if known else
            ". No options are kept (none computed since the backend started, or another network was loaded): "
            "compute the options first.")))
    if found["conditions"] != _conditions_key():
        raise HTTPException(status_code=400, detail=(
            f"option: {found['id']}:{oid} was computed before the unit models, names or load power factor "
            "changed; compute the options again."))
    return found, found["options"][oid]


def _option_context(request, later: bool = True, ref: str | None = None) -> tuple[dict, object, object, bool]:
    """Resolve `request.option` for a study that applies it: (its set, the
    option, the request at the option's network, data and load level, held).
    The moment is the option's own unless the request names a later one — then
    (`later`) its set-points are held since it was computed, `held` True.
    Refused: an unknown option, another network or load level, an earlier
    moment (or any other moment, when not `later`)."""
    stored, option = _resolve_option(ref or request.option)
    own = stored["timestamp"]
    asked = _resolve_tick(stored["data_source"], request.timestamp) if request.timestamp else None
    clashes = [what for what, asked_, own_ in (
        ("network", request.network, stored["network"] if request.network else None),
        ("load scaling", request.load_scaling_factor if request.load_scaling_factor != 1.0 else None,
         stored["load_scaling_factor"] if request.load_scaling_factor != 1.0 else None))
        if asked_ is not None and asked_ != own_]
    if asked is not None and asked != own and (not later or own == nom.NOMINAL or str(asked) < str(own)):
        clashes.append("moment" + (" (before it was computed)" if later and str(asked) < str(own) else ""))
    if clashes:
        raise HTTPException(status_code=400, detail=(
            f"option: {stored['id']}:{option.id} was computed at {own} on {stored['network']} with loads "
            f"×{stored['load_scaling_factor']:g}; this study asked for another {' and '.join(clashes)}. "
            + ("Use it at its own moment or a later one (its set-points held), or compute options for this one."
               if later else "Screen it at its own moment, or compute options for this one.")))
    at = asked or own
    request = request.model_copy(update={
        "timestamp": at, "data_source": stored["data_source"],
        "network": None if stored["network"] == "base" else stored["network"],
        "load_scaling_factor": stored["load_scaling_factor"]})
    return stored, option, request, at != own


def _apply_stored_option(net, stored: dict, option, units: bool = True, loads: bool = True,
                         held: bool = False) -> None:
    """An option onto `net` (in place): the outage it was computed after, if
    any (buses it leaves without supply out of service too), then its dispatch
    — `held` at a later moment: its instructions only (`_apply_option_dispatch`)."""
    outage = stored.get("outage")
    if outage:
        table = net.line if outage["element_type"] == "line" else net.trafo
        table.at[outage["element_index"], "in_service"] = False
        islanded = sorted(int(b) for b in pp.topology.unsupplied_buses(net))
        if islanded:
            net.bus.loc[islanded, "in_service"] = False
    _apply_option_dispatch(net, option, units=units, loads=loads, held=held)


def _option_echo(stored: dict, option, at: str, held: bool, **extra) -> dict:
    """What a study ran with, said in its result: the option, when it was
    computed, when it is applied, and whether its set-points are held."""
    return {"ref": f"{stored['id']}:{option.id}", "label": option.label, "timestamp": stored["timestamp"],
            "applied_at": at, "held": held, "network": stored["network"],
            # Held at a later moment: what it told units to change stays; the rest follow their schedule.
            **({"held_instructions": dict(sorted(option.instructions.items()))} if held else {}),
            "load_scaling_factor": stored["load_scaling_factor"], "held_units": stored.get("held_units") or {},
            "after_outage": (stored.get("outage") or {}).get("element"),
            **({"load_reduction_mw": round(option.load_reduction, 3)} if option.load_reduction else {}), **extra}


def _power_flow_check(net, option, vm_lower: float, vm_upper: float, caps: dict | None = None,
                      max_loading_pct: float = _PF_LOADING_MAX) -> dict:
    """The option's dispatch applied to the network and solved by an ordinary
    AC power flow — its own voltages, loadings and reactive outputs, not the
    OPF's. Independent of the OPF model (its taps, its current limits), so an
    option it does not confirm is reported as such."""
    n = copy.deepcopy(net)
    _apply_option_dispatch(n, option)
    try:
        pp.runpp(n, algorithm="nr", calculate_voltage_angles=True, numba=False)
    except Exception:  # noqa: BLE001 — not converging is the finding
        return {"converged": False, "confirmed": False, "violations": ["the power flow did not converge"]}
    live = n.bus.index[n.bus["in_service"]] if "in_service" in n.bus.columns else n.bus.index
    vm = n.res_bus.vm_pu.reindex(live).dropna()
    violations = []
    for b, v in vm.items():
        if v < vm_lower - _PF_VM_TOL or v > vm_upper + _PF_VM_TOL:
            violations.append(f"{_bus_display_name(n, b)} at {v:.3f} p.u.")
    worst = (None, None)
    for table, label in (("line", _line_display_name), ("trafo", _trafo_display_name)):
        res = n.get(f"res_{table}")
        if res is None or not len(res):
            continue
        for idx, pct in res["loading_percent"].dropna().items():
            name = label(n, idx)
            if worst[0] is None or pct > worst[0]:
                worst = (float(pct), name)
            cap = (caps or {}).get(name)
            if pct > max_loading_pct + _PF_LOADING_TOL:
                violations.append(f"{name} at {pct:.1f} %")
            elif cap is not None and pct > cap + _PF_LOADING_TOL:
                violations.append(f"{name} at {pct:.1f} %, above its {cap:g} % cap")
    for idx in n.gen.index:
        q = float(n.res_gen.at[idx, "q_mvar"])
        lo, hi = n.gen.at[idx, "min_q_mvar"], n.gen.at[idx, "max_q_mvar"]
        if pd.notna(hi) and q > float(hi) + _PF_Q_TOL or pd.notna(lo) and q < float(lo) - _PF_Q_TOL:
            violations.append(f"{gm.unit_name(n, 'gen', idx)} needs {q:.1f} Mvar, beyond its "
                              f"{float(lo):.1f}…{float(hi):.1f} Mvar")
    return {"converged": True, "confirmed": not violations,
            "min_vm_pu": round(float(vm.min()), 4), "max_vm_pu": round(float(vm.max()), 4),
            "max_loading_pct": round(worst[0], 2) if worst[0] is not None else None,
            "max_loading_element": worst[1],
            "import_mw": round(float(n.res_ext_grid["p_mw"].sum()), 4),
            "violations": violations[:6]}


_SWITCH_SHOWN = 3              # switching candidates reported, best first
_SWITCH_GAIN_PCT = 10.0        # an opening must relieve at least this share of the excess, or clear a violation


def _pf_violations(n, lo: float, hi: float, limit_pct: float) -> list[tuple[str, float]]:
    """What a solved power flow breaks, worst first: (in words, excess) —
    loading above the limit in % of rating, voltage outside the band in
    hundredths of a p.u."""
    out = []
    live = n.bus.index[n.bus["in_service"]] if "in_service" in n.bus.columns else n.bus.index
    for b, v in n.res_bus.vm_pu.reindex(live).dropna().items():
        if v < lo - _PF_VM_TOL or v > hi + _PF_VM_TOL:
            out.append((f"{_bus_display_name(n, b)} at {v:.3f} p.u.", 100.0 * max(lo - v, v - hi)))
    for table, label in (("line", _line_display_name), ("trafo", _trafo_display_name)):
        res = n.get(f"res_{table}")
        if res is None or not len(res):
            continue
        for idx, pct in res["loading_percent"].dropna().items():
            if pct > limit_pct + _PF_LOADING_TOL:
                out.append((f"{label(n, idx)} at {pct:.1f} %", float(pct) - limit_pct))
    return sorted(out, key=lambda x: -x[1])


def _switching_remedies(net, option, lo: float, hi: float, limit_pct: float) -> list[dict]:
    """Single lines or transformers whose opening clears or relieves what
    `net` (an operating point; an outage already applied, maybe; `option`'s
    dispatch applied when given) breaks — each opening checked by an AC power
    flow, any that leaves a bus without supply skipped. Best first, at most
    _SWITCH_SHOWN. A screen, not an optimisation: protection, supply paths
    and switching sequence are the operator's to check."""
    n = copy.deepcopy(net)
    if option is not None:
        _apply_option_dispatch(n, option)
    try:
        pp.runpp(n, algorithm="nr", calculate_voltage_angles=True, numba=False)
    except Exception:  # noqa: BLE001 — nothing to compare against
        return []
    before = _pf_violations(n, lo, hi, limit_pct)
    if not before:
        return []
    severity = sum(e for _, e in before)
    found = []
    for table, label in (("line", _line_display_name), ("trafo", _trafo_display_name)):
        frame = n.get(table)
        if frame is None or not len(frame):
            continue
        for idx in frame.index[frame["in_service"].astype(bool)]:
            frame.at[idx, "in_service"] = False
            try:
                if len(pp.topology.unsupplied_buses(n)):
                    continue
                pp.runpp(n, algorithm="nr", calculate_voltage_angles=True, numba=False)
                after = _pf_violations(n, lo, hi, limit_pct)
                left = sum(e for _, e in after)
                if left < severity and (100.0 * (severity - left) / severity >= _SWITCH_GAIN_PCT
                                        or len(after) < len(before)):
                    found.append({"open": label(n, idx), "clears_all": not after,
                                  "relieves_pct": round(100.0 * (severity - left) / severity),
                                  "remaining": [text for text, _ in after[:3]], "checked_by_power_flow": True,
                                  "_left": left})
            except Exception:  # noqa: BLE001 — an opening the power flow cannot solve is not offered
                pass
            finally:
                frame.at[idx, "in_service"] = True
    found.sort(key=lambda f: (not f["clears_all"], f["_left"]))
    return [{k: v for k, v in f.items() if k != "_left"} for f in found[:_SWITCH_SHOWN]]


_N1_MAX_OUTAGES = 8            # outages a study takes on at once (the most severe first)
_PLAN_MW, _PLAN_VM = 0.1, 0.002   # the smallest corrective instruction worth issuing
_N1_ROUNDS = 2                 # solve, screen, add what newly fails, solve again


def _natural(name) -> list:
    """Gen_bus4 before Gen_bus10."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(name))]


def _outage_net(net, table: str, idx: int):
    """`net` without one branch, and the buses that leaves without supply."""
    n = copy.deepcopy(net)
    n[table].at[idx, "in_service"] = False
    islanded = sorted(int(b) for b in pp.topology.unsupplied_buses(n))
    return n, islanded


def _outage_admittances(db: dict, net, net_k, table: str, idx: int) -> dict:
    """The admittances the OPF should use after an outage. The database sums
    parallel branches between the same pair of buses, and the OPF reads only
    branches in service, so an outage simply drops its pair — unless another
    branch joins the same buses: the pair's summed admittance would then stay
    whole with only the surviving rating. In that case the post-outage
    network's own database is built (it needs that network's power flow)."""
    ends = {"line": ("from_bus", "to_bus"), "trafo": ("hv_bus", "lv_bus")}
    f, s = ends[table]
    pair = {int(net[table].at[idx, f]), int(net[table].at[idx, s])}
    for t, (tf, ts) in ends.items():
        rows = net[t][net[t]["in_service"].astype(bool)]
        if any((t, j) != (table, idx) and {int(r[tf]), int(r[ts])} == pair for j, r in rows.iterrows()):
            return nl.build_ybus_full(net_k)
    return db


def _critical_outages(sweep: dict, limit_pct: float, band: tuple = (1.0, 1.0)) -> list[tuple]:
    """The outages a screen found violations after, most severe first:
    (name, table, index, severity) — severity the summed excess beyond the
    limits, loading in % and voltage in hundredths of a p.u. beyond the band
    (`band`, (lower, upper)), as the switching screen measures it."""
    by: dict[tuple, float] = {}
    lo, hi = band
    for v in sweep.get("violations") or []:
        key = (v.get("outage_cause"), v.get("outage_type"), v.get("outage_element_index"))
        value_ = float(v.get("value") or 0.0)
        excess = (value_ - limit_pct) if v.get("violation_type") in ("line_loading", "trafo_loading") else \
            100 * max(value_ - hi, lo - value_, 0.0)
        by[key] = by.get(key, 0.0) + max(excess, 0.01)
    return [(k[0], k[1], int(k[2]), round(s, 3)) for k, s in sorted(by.items(), key=lambda kv: -kv[1])
            if k[0] and k[1] in ("line", "trafo") and k[2] is not None]


def _n1_study(request, ts: str, model, net, net_base, prices, pext0: dict, qext0: dict, held: dict | None) -> dict:
    """An N-1 security study (scopf.py): the least-disturbance and cheapest
    options for reference, and the dispatch secure after each critical outage
    — preventive, corrective, or both — every one screened under N-1 the same
    way. Returns {"kept": [(option, cost)], "info": per option id, "study": …}."""
    modes = [scopf.PREVENTIVE, scopf.CORRECTIVE] if request.n1 == "both" else [request.n1]
    lo, hi = request.opf_vm_lower, request.opf_vm_upper
    emergency = float(request.n1_emergency_loading_pct or _network_limits()["max_line_loading_pct"])
    first = fo.capture(model, "least_disturbance")
    cheapest = fo.cheapest(model, first, prices, pext0, qext0)

    def screen(option, base_net=None):
        n = copy.deepcopy(base_net if base_net is not None else net)
        _apply_option_dispatch(n, option)
        return _n1_sweep(n, ts, lo, hi, emergency, emergency)

    def summary(sweep):
        return {"outages_tested": sweep["total_outages_tested"],
                "outages_with_violations": sweep["total_outages_causing_violations"],
                "violations": sweep["total_violations"], "not_converged": len(sweep["non_converged_outages"])}

    reference = screen(first)
    # Which outages: the operator's, or the critical ones after the least-disturbance option.
    if request.n1_outages:
        wanted, unknown = [], []
        for raw in request.n1_outages:
            hit = _branch_named(net, raw, "n1_outages")
            (wanted.append((hit[0], hit[2], hit[3], None)) if hit else unknown.append(str(raw)))
        if unknown:
            raise HTTPException(status_code=400, detail=(
                f"n1_outages: there is no line or transformer {', '.join(map(repr, unknown))}."))
        candidates = list(dict.fromkeys(wanted))
    else:
        candidates = _critical_outages(reference, emergency, (lo, hi))

    def cuts_load(name, table, idx) -> dict | None:
        """The skip entry for an outage that cuts load off (no dispatch keeps an
        island supplied), else None. An outage that only disconnects a unit is
        studied: the others must cover what it produced."""
        _, islanded = _outage_net(net, table, idx)
        loads = net.load[net.load["in_service"].astype(bool) & net.load["bus"].isin(islanded)]
        if not len(loads) or float(loads["p_mw"].sum()) <= 1e-6:
            return None
        return {"outage": name, "reason": (
            f"it leaves {', '.join(_bus_display_name(net, b) for b in islanded[:4])} without supply: no "
            "dispatch keeps their load supplied")}

    skipped, usable = [], []
    for name, table, idx, _sev in candidates:
        cut = cuts_load(name, table, idx)
        (skipped.append(cut) if cut else usable.append((name, table, idx)))
    if len(usable) > _N1_MAX_OUTAGES:
        skipped += [{"outage": u[0], "reason": f"beyond the {_N1_MAX_OUTAGES} most severe outages studied at once; "
                                               "the screen still checks it"} for u in usable[_N1_MAX_OUTAGES:]]
        usable = usable[:_N1_MAX_OUTAGES]

    db = _db_for("full", request)
    fixed, held_now = _held_at_schedule(net_base, request)
    engine_kwargs = dict(opf_vm_lower=lo, opf_vm_upper=hi, lambda_p=request.opf_lambda_p,
                         lambda_q=request.opf_lambda_q, pg_max_overrides=request.pg_max_overrides or None,
                         pg_min_overrides=request.pg_min_overrides or None,
                         min_power_factor=request.opf_min_power_factor,
                         current_safety_margin=request.opf_current_safety_margin,
                         fixed_setpoints=fixed or None, load_flex=_load_flex(net))
    keep = set(held or {}) | set(held_now)
    load_reduction = bool(getattr(request, "n1_load_reduction", True))
    reach = {g: float(request.n1_reach_pct) / 100.0 * max(float(value(model.Pg_max[g])), 0.0) for g in model.G}

    # Cache built contingency Pyomo blocks across SCOPF rounds and preventive/corrective modes
    # (built via build_opf_model with 0 throwaway IPOPT solves, instead of 1–2 IPOPT solves/outage).
    m_k_cache: dict[tuple[str, int], object] = {}

    def solve_mode(mode, outages):
        base = model.clone()
        scopf.release(base, keep)
        states, built = {}, []
        for name, table, idx in outages:
            ckey = (table, idx)
            template = m_k_cache.get(ckey)
            if template is None:
                net_k, islanded = _outage_net(net, table, idx)
                # Only units can be on an island studied here (load would have been skipped):
                # out of service with it, so their output is lost and the others cover it.
                if islanded:
                    net_k.bus.loc[islanded, "in_service"] = False
                try:
                    pp.runpp(net_k)
                except Exception:  # noqa: BLE001 — the OPF starts from wherever it can
                    pass
                try:
                    db_k = _outage_admittances(db, net, net_k, table, idx)
                    template = fe.build_opf_model(net_k, net_base, db_k["Yff_r"], db_k["Yff_i"], db_k["Yft_r"],
                                                  db_k["Yft_i"], db_k["TAPS"], db_k["trafo_ranges"],
                                                  db_k["trafo_defaults"], db_k["branch_to_trafo"], **engine_kwargs)
                except Exception:  # noqa: BLE001 — an outage the model cannot be built for is reported
                    skipped.append({"outage": name, "reason": "the post-outage model could not be built"})
                    continue
                if template is None:
                    skipped.append({"outage": name, "reason": "the post-outage model could not be built"})
                    continue
                scopf.release(template, keep, free_held_q=True)
                scopf.soften(template, emergency / 100.0, lo, hi)
                for e in template.Ext:                                   # the same grid-connection limits after the outage
                    if e in base.Ext:
                        for var in ("Pext", "Qext"):
                            getattr(template, var)[e].setlb(getattr(base, var)[e].lb)
                            getattr(template, var)[e].setub(getattr(base, var)[e].ub)
                m_k_cache[ckey] = template
            states[name] = template.clone()
            built.append((name, table, idx))
        top = scopf.build(base, states, mode, reach, request.opf_lambda_p, request.opf_lambda_q,
                          load_reduction=load_reduction)
        if not fo.solve(top):
            return None, built
        scopf.secure_first(top)
        fo.solve(top)              # if stage 2 fails, stage 1's solution stands (load_solutions=False)
        return top, built

    # A branch in a finding is named as everywhere else ("Bus_21 -> Bus_23 [L30]"),
    # whichever end the model measured it at.
    by_pair: dict[frozenset, list] = {}
    for name, pair, _t, _i in _branch_index(net).values():
        if name not in by_pair.setdefault(frozenset(pair), []):
            by_pair[frozenset(pair)].append(name)

    def branch_name(i, j) -> str:
        return " / ".join(by_pair.get(frozenset((i, j))) or
                          [f"{_bus_display_name(net, i)} -> {_bus_display_name(net, j)}"])

    info, kept, study_outages = {}, [(first, fo.action_cost(first, prices, pext0, qext0))], []
    info["least_disturbance"] = {"screen": summary(reference)}
    if cheapest is not None:
        kept.append((cheapest, fo.action_cost(cheapest, prices, pext0, qext0)))
        info["cheapest"] = {"screen": summary(screen(cheapest))}
    for mode in modes:
        outages, rounds = list(usable), 0
        top = built = None
        while outages and rounds < _N1_ROUNDS:
            rounds += 1
            solved, solved_built = solve_mode(mode, outages)
            if solved is None:
                rounds -= 1 if top is not None else 0    # a failed second round: the first one's dispatch stands
                break
            top, built = solved, solved_built
            if request.n1_outages:
                break                          # the operator's outages, and only those
            # Outages the new dispatch fails that were not studied: added (or skipped, with the reason).
            sweep = screen(fo.capture(top.base, f"n1_{mode}"))
            names = {o[0] for o in outages} | {s_["outage"] for s_ in skipped}
            new = []
            for n, t, i, _ in _critical_outages(sweep, emergency, (lo, hi)):
                if n in names:
                    continue
                cut = cuts_load(n, t, i)
                (skipped.append(cut) if cut else new.append((n, t, i)))
            if not new or len(outages) >= _N1_MAX_OUTAGES:
                break
            outages += new[:_N1_MAX_OUTAGES - len(outages)]
        sid = f"n1_{mode}"
        if not usable:
            info[sid] = {"not_offered": "no outage to study: the screen found none with violations" if not candidates
                         else "every critical outage cuts load off, which no dispatch prevents (see skipped)"}
            continue
        if top is None:
            info[sid] = {"not_offered": "the security-constrained OPF found no solution"}
            continue
        option = fo.capture(top.base, sid)
        kept.append((option, fo.action_cost(option, prices, pext0, qext0)))
        studied = [n for n, _, _ in built]
        study_outages = list(dict.fromkeys(study_outages + studied))
        detail = {"screen": summary(screen(option)), "studied": studied, "rounds": rounds}
        not_secured, plan = [], []
        for k, (name, table, idx) in enumerate(built):
            block = getattr(top, f"c{k}")
            remaining = scopf.residuals(block, branch_name, lambda b, n=net: _bus_display_name(n, b))
            if remaining:
                # What else might: opening one more branch after it (power flow),
                # with this option's dispatch — after its corrective action, if any.
                net_k, _ = _outage_net(net, table, idx)
                dispatch = fo.capture(block, sid) if mode == scopf.CORRECTIVE else option
                switching = _switching_remedies(net_k, dispatch, lo, hi, emergency)
                not_secured.append({"outage": name, "remaining": remaining[:4],
                                    **({"switching": switching} if switching else {})})
            if mode == scopf.CORRECTIVE:
                net_k, _ = _outage_net(net, table, idx)
                # First the dispatch alone: an outage it already survives needs no plan.
                alone = _power_flow_check(net_k, option, lo, hi, max_loading_pct=emergency)
                if alone.get("confirmed"):
                    plan.append({"outage": name, "actions": [], "no_action_needed": True,
                                 "checked_by_power_flow": True, "after_action": []})
                    continue
                after = fo.capture(block, sid)
                check = _power_flow_check(net_k, after, lo, hi, max_loading_pct=emergency)
                actions = []
                for g in sorted(after.p, key=_natural):
                    dp = round(after.p[g] - option.p[g], 2) + 0.0
                    bus = (option.vc_bus or {}).get(g)
                    dv = abs(after.v.get(bus, 0) - option.v.get(bus, 0)) if bus is not None else 0.0
                    # A unit held to a power factor may be told a new reactive output after the outage.
                    dq = round(after.q.get(g, 0.0) - option.q.get(g, 0.0), 2) + 0.0 if bus is None else 0.0
                    if abs(dp) < _PLAN_MW and dv < _PLAN_VM and abs(dq) < fo.MOVE_MVAR:
                        continue                      # solver residue, not an instruction anyone would issue
                    actions.append({"unit": g, "dp_mw": dp,
                                    **({"setpoint_vm_pu_before": round(option.v.get(bus, 0), 3),
                                        "setpoint_vm_pu_after": round(after.v.get(bus, 0), 3)}
                                       if bus is not None and dv >= _PLAN_VM else {}),
                                    **({"dq_mvar": dq} if abs(dq) >= fo.MOVE_MVAR else {})})
                loads = _load_actions(net, after)
                plan.append({"outage": name, "actions": actions, "no_action_needed": False,
                             # When moving the units is not enough: load reduced after the outage.
                             **({"loads": loads} if loads else {}),
                             "checked_by_power_flow": check.get("confirmed"),
                             "after_action": check.get("violations") or []})
        detail["secured"] = len(built) - len(not_secured)
        if mode == scopf.CORRECTIVE:
            unsecured = {x["outage"] for x in not_secured}
            detail["secured_with_load_reduction"] = sum(1 for p in plan if p.get("loads")
                                                        and p["outage"] not in unsecured)
            detail["load_reduction_allowed"] = load_reduction
        detail["not_secured"] = not_secured
        if plan:
            detail["corrective_plan"] = plan
            detail["screen_is"] = "before any corrective action"
        info[sid] = detail
    study = {"modes": modes, "outages_studied": study_outages, "skipped": skipped,
             "emergency_loading_pct": emergency, "post_outage_band_pu": [lo, hi],
             **({"reach_pct": request.n1_reach_pct} if scopf.CORRECTIVE in modes else {}),
             "outages_tested_by_screen": reference["total_outages_tested"]}
    return {"kept": kept, "info": info, "study": study}


# A study that reads a moment's indicators (`_kpi_moment`) sets a dict here
# and gets, besides the options, the solved model they came from: the flexibility
# the moment requires and how far the units can go are solved on the same model.
_FLEX_MODEL_SINK: contextvars.ContextVar = contextvars.ContextVar("flex_model_sink", default=None)


def _flexibility_options(request, ts: str, model, net, net_base, slack_cap: float, held: dict | None = None,
                         outage: dict | None = None, caps_shown: dict | None = None,
                         last_resort: dict | None = None) -> dict:
    """Several corrective dispatches from the solved, capped least-disturbance
    model, scored the same way. The operator chooses; nothing here ranks them.
    `last_resort` ({"why", "restart"}): unit redispatch alone found no
    dispatch on `model`; the options are those that also reduce load."""
    # The exchange at the studied point (its loads, generation at schedule) —
    # not the unscaled network's, or a load-scaling study would count the extra
    # load itself as a cost of the corrective action.
    ref = net if _finite_exchange(net) else net_base
    pext0 = {e: float(ref.res_ext_grid["p_mw"].values[i]) for i, e in enumerate(model.Ext)}
    qext0 = {e: float(ref.res_ext_grid["q_mvar"].values[i]) for i, e in enumerate(model.Ext)}
    common = {"timestamp": ts, "mode": "options", "slack_max_mw": slack_cap,
              "opf_vm_lower_used": request.opf_vm_lower, "opf_vm_upper_used": request.opf_vm_upper,
              "current_safety_margin": request.opf_current_safety_margin,
              # The operator's conditions: units kept at their schedule in every option,
              # branches held below a share of their rating.
              **({"held_units": held} if held else {}), **({"branch_limits": caps_shown} if caps_shown else {})}
    # A held unit gets no instruction at all: its set-point is kept too, not
    # only its active power (pinned already).
    model, kept_too = (fo.with_setpoints_kept(model, [g for g in (held or {}) if g in model.G])
                       if not last_resort else (model, True))
    if held and not kept_too:
        common["held_note"] = ("Their active power is held; keeping their voltage set-points as well has no "
                               "feasible dispatch, so those may change.")
    sink = _FLEX_MODEL_SINK.get()
    if sink is not None:
        sink.update(model=model, net=net, pext0=pext0, qext0=qext0, last_resort=bool(last_resort))
    first = fo.capture(model, "least_disturbance")
    # No action: the schedule itself (active and reactive output as scheduled)
    # meets every limit. Not "no instruction": a condenser past its reactive
    # limit cannot hold its set-point, and its bus voltage differs untouched.
    n1 = getattr(request, "n1", None)
    # An N-1 study goes on even then: secure now is not secure after an outage.
    if not last_resort and not n1 and not first.moved and all(
            abs(first.q[g] - first.q0[g]) < fo.MOVE_MVAR for g in first.q):
        return {**common, "status": "no_action_needed", "feasible": True, "converged": True, "options": [],
                "message": "The schedule already meets every limit: no corrective action is needed, so there "
                           "are no options to compare."}
    prices, sources = _flex_prices(net, model)
    budget = None
    n1_info = {}
    if last_resort:
        kept, not_offered = fo.last_resort(model, prices, pext0, qext0, restart=last_resort.get("restart"))
        cheapest_total = min((c["total"] for _, c in kept), default=None)
        common.update({"set": "last_resort",
                       # Why the units alone could not: the diagnosis, in words. A remedy
                       # it names is another way out, not a condition of these options
                       # (seen live: "raise the grid voltage" read as a prerequisite).
                       "redispatch_alone": {"clears_violations": False, "why": last_resort.get("why"),
                                            "note": "Why redispatching the units alone fails. Any other remedy "
                                                    "named here (e.g. raising the grid-connection voltage) is "
                                                    "an alternative to the load-reduction options, not part of "
                                                    "them: they need nothing else changed."}})
        if not kept:
            return {**common, "status": "infeasible", "feasible": False, "converged": False, "options": [],
                    "not_offered": not_offered,
                    "message": "Neither redispatching the units nor reducing load clears the violations: "
                               + "; ".join(n["reason"] for n in not_offered) + "."}
    elif n1:
        study = _n1_study(request, ts, model, net, net_base, prices, pext0, qext0, held)
        kept, n1_info = study["kept"], study["info"]
        not_offered = [{"id": sid, "label": fo.STRATEGIES[sid][0], "reason": entry["not_offered"]}
                       for sid, entry in n1_info.items() if entry.get("not_offered")]
        cheapest_total = next((c["total"] for o, c in kept if o.id == "cheapest"), None)
        common.update({"set": "n1", "n1_study": study["study"]})
    elif request.near_optimal:
        methods = tuple(request.near_optimal_methods or fo.NEAR_OPTIMAL_METHODS)
        kept, not_offered, cheapest_total, budget, ranges = fo.generate_near_optimal(
            model, prices, pext0, qext0, request.near_optimal_pct, methods=methods,
            count=request.near_optimal_count)
        common.update({"set": "near_optimal", "near_optimal_pct": request.near_optimal_pct,
                       "budget_eur_per_h": budget, "near_optimal_methods": list(methods),
                       # How far each unit can go within the margin — what the
                       # alternatives have in common, and where they differ.
                       **({"near_optimal_ranges": ranges} if ranges else {})})
    else:
        kept, not_offered, cheapest_total = fo.generate(model, prices, pext0, qext0)
    best = next((o for o, _ in kept if o.id == "cheapest"), None)
    set_id = (_remember_options(request, ts, kept, outage, held)
              if kept and getattr(request, "remember", True) is not False else None)
    if set_id:
        common["set_id"] = set_id

    def bus(b: int) -> str:
        return _bus_display_name(net, b) if b in net.bus.index else f"Bus_{b}"

    options = []
    for option, cost in kept:
        moved_q = {g: option.q[g] - option.q0[g] for g in option.q if abs(option.q[g] - option.q0[g]) >= fo.MOVE_MVAR}
        told = option.instructions

        def row(g):
            out = {"unit": g, "p_mw_before": round(option.p0[g], 4), "p_mw_after": round(option.p[g], 4),
                   "dp_mw": round(option.p[g] - option.p0[g], 4), "q_mvar_before": round(option.q0[g], 4),
                   "q_mvar_after": round(option.q[g], 4), "dq_mvar": round(option.q[g] - option.q0[g], 4),
                   "instruction": told.get(g)}
            b = (option.vc_bus or {}).get(g)
            if b is not None and option.v0 and b in option.v0:
                # A unit that holds a voltage: its instruction is the set-point;
                # its reactive output follows from it.
                out["setpoint_vm_pu_before"] = round(option.v0[b], 4)
                out["setpoint_vm_pu_after"] = round(option.v.get(b, option.v0[b]), 4)
            return out
        rows = [row(g) for g in option.p if g in told or g in moved_q]
        for position, e in enumerate(option.pext):
            grid = uc.ext_grid_name(net, net.ext_grid.index[position]) if position < len(net.ext_grid) else str(e)
            rows.append({"unit": grid, "p_mw_before": round(pext0[e], 4),
                         "p_mw_after": round(option.pext[e], 4), "dp_mw": round(option.pext[e] - pext0[e], 4),
                         "q_mvar_before": round(qext0[e], 4), "q_mvar_after": round(option.qext[e], 4),
                         "dq_mvar": round(option.qext[e] - qext0[e], 4)})
        volts = [v for v in option.v.values() if v is not None]
        entry = {
            "id": option.id, "label": option.label, "how": option.how,
            # Its reference: a later study applies this option by it (the N-1 screen).
            "ref": f"{set_id}:{option.id}",
            # Strategies that came out as this same dispatch: "least disturbance
            # is also the cheapest" is an answer in itself.
            "also": [d["label"] for d in not_offered if d.get("same_as") == option.id],
            # Units given an instruction: active power, and the voltage set-point
            # of a unit that holds one (or the reactive output of one that does
            # not). A held voltage moves reactive output with no instruction.
            "units_called": sorted(told),
            "n_units_called": len(told),
            "instructions": dict(sorted(told.items())),
            "units_changing_p": sorted(option.moved),
            "moved_mw": round(sum(abs(v) for v in option.moved.values()), 4),
            "moved_mvar": round(sum(abs(v) for v in moved_q.values()), 4),
            "import_mw": round(sum(option.pext.values()), 4),
            "cost_eur_per_h": cost["total"],
            "cost_breakdown_eur_per_h": {k: v for k, v in cost.items() if k != "total"},
            "min_vm_pu": round(min(volts), 4) if volts else None,
            "max_vm_pu": round(max(volts), 4) if volts else None,
            "max_loading_pct": round(option.max_loading_pct, 2) if option.max_loading_pct is not None else None,
            "max_loading_branch": (f"{bus(option.max_loading_branch[0])} – {bus(option.max_loading_branch[1])}"
                                   if option.max_loading_branch else None),
            "dispatch": rows,
            # The same dispatch, re-solved by an ordinary AC power flow.
            "power_flow_check": _power_flow_check(net, option, request.opf_vm_lower, request.opf_vm_upper,
                                                  caps_shown),
            # In an N-1 study: its N-1 screen, and for a secure option what it
            # studied, what it could not secure and (corrective) its plan.
            **({"n1": {k: v for k, v in n1_info[option.id].items() if k != "not_offered"}}
               if option.id in n1_info else {}),
            # Load reductions, where an option has them: demand response and
            # load relief, by load — instructions to customers, not units.
            **({"load_actions": _load_actions(net, option), "loads_called": len(_load_actions(net, option)),
                "load_reduction_mw": round(option.load_reduction, 3),
                "demand_response_mw": round(sum((option.dr or {}).values()), 3),
                "load_relief_mw": round(sum((option.relief or {}).values()), 3)}
               if option.load_reduction else {}),
        }
        if cheapest_total is not None:
            gap = cost["total"] - cheapest_total
            entry["above_cheapest_eur_per_h"] = round(gap, 2)
            if cheapest_total > 0.01:
                entry["above_cheapest_pct"] = round(100.0 * gap / cheapest_total, 1)
        if option.id.startswith("near_optimal") and best is not None:
            # What this alternative does without: the units the cheapest changes
            # and it does not — the reason to look at it.
            avoids = sorted(set(best.moved) - set(option.moved))
            adds = sorted(set(option.moved) - set(best.moved))
            entry["avoids"], entry["adds"] = avoids, adds
            gap_text = (f"{entry['above_cheapest_pct']:.1f} % above the cheapest" if "above_cheapest_pct" in entry
                        else f"{entry.get('above_cheapest_eur_per_h', 0):+.2f} €/h against the cheapest")
            changes = ([f"avoids {', '.join(avoids)}"] if avoids else []) + ([f"adds {', '.join(adds)}"] if adds else [])
            # How it was found (the MGA method), then what it does differently.
            entry["found_by"] = option.how
            entry["how"] = "; ".join([gap_text, option.how, "; ".join(changes) or "the same units, moved differently"])
        options.append(entry)
    counts: dict = {}
    for kinds in sources.values():
        for k in kinds:
            counts[k] = counts.get(k, 0) + 1
    used_loads = sorted({i for o, _ in kept for i in set(o.dr or {}) | set(o.relief or {})})
    # How far the cheapest option can be from the best possible: a lower bound
    # on its cost from a convex relaxation of its own problem (relaxation.py).
    # Not for the last resort, whose options reduce load.
    optimality = None
    if not last_resort and cheapest_total is not None:
        try:
            optimality = rx.optimality(rx.cost_lower_bound(model, prices, pext0, qext0), cheapest_total)
        except Exception as exc:  # noqa: BLE001 — the options stand without it
            optimality = {"cheapest_eur_per_h": cheapest_total, "lower_bound_eur_per_h": None,
                          "why": f"the relaxation failed ({str(exc)[:120]})"}
    return {**common, "status": "options", "feasible": True, "converged": True,
            "message": ((("Redispatching the units alone cannot clear the violations — proved by a convex relaxation "
                          "of the same optimisation (`no_dispatch_check`). "
                          if last_resort.get("proved") else
                          "Redispatching the units alone cannot clear the violations (why: `redispatch_alone`). ")
                         + f"{len(options)} option(s) that also reduce load — demand response first, load relief only "
                         "beyond it — each meeting every limit with nothing else changed; the operator chooses."
                         if last_resort else
                         f"N-1 security study: {len(common['n1_study']['outages_studied'])} critical outage(s) "
                         "studied; the options are compared by their N-1 screens, each meets every limit with "
                         "everything in service; the operator chooses." if n1 else
                         f"The cheapest option and {len(options) - 1} near-optimal alternative(s), each costing at "
                         f"most {budget:.2f} €/h ({request.near_optimal_pct:g} % above the cheapest) and picked to "
                         "be as different from the others as the margin allows (how each was found is in `how`); "
                         "each meets every limit; the operator chooses." if request.near_optimal and budget is not None
                         else "The cheapest option could not be solved, so there is no budget for near-optimal "
                              "alternatives: the least-disturbance dispatch is shown alone (`not_offered`)."
                         if request.near_optimal else
                         f"{len(options)} corrective option(s), each meeting every limit; the operator chooses.")
                        + rx.sentence(optimality)
                        + " Costs are of the corrective action (doing nothing costs 0)."),
            "options": options, "not_offered": not_offered,
            **({"optimality": optimality} if optimality else {}),
            "costs": {"currency": "EUR", "prices_from": counts,
                      "meaning": "Prices from the cost table (System tab): the case file, a synthetic rule, or "
                                 "the operator's changes. Say which when quoting a cost.",
                      "prices": {"up_eur_per_mwh": prices.up, "down_eur_per_mwh": prices.down,
                                 "reactive_eur_per_mvarh": prices.q, "import_eur_per_mwh": prices.import_,
                                 "reactive_band_tan_phi": prices.band,
                                 "beyond_band_eur_per_mvarh": prices.penalty},
                      # The loads the options reduce, with their prices (cost table, per load).
                      **({"load_prices": {_load_label(net, i)["load"]: {
                          "demand_response_eur_per_mwh": (prices.dr or {}).get(i),
                          "load_relief_eur_per_mwh": (prices.relief or {}).get(i)} for i in used_loads}}
                         if used_loads else {})}}


def _branch_index(net) -> dict:
    """Every line and transformer under each name an operator may use: the
    results' name ("Bus_21 -> Bus_23 [L30]"), its tag ("L30") and its buses
    ("Bus_21 -> Bus_23"). alias (casefolded) -> (name, pair of buses, table, index)."""
    names: dict[str, tuple] = {}
    for table, label in (("line", _line_display_name), ("trafo", _trafo_display_name)):
        frame = net.get(table)
        if frame is None or not len(frame):
            continue
        a, b = ("from_bus", "to_bus") if table == "line" else ("hv_bus", "lv_bus")
        for idx in frame.index:
            name = label(net, idx)
            pair = (int(frame.at[idx, a]), int(frame.at[idx, b]))
            for alias in {name, name.split(" [")[0], name.rsplit("[", 1)[-1].rstrip("]") if "[" in name else name}:
                names.setdefault(alias.casefold(), (name, pair, table, int(idx)))
    return names


def _branch_named(net, raw, field: str) -> tuple | None:
    """(name, pair of buses, table, index) of the line or transformer named —
    by any name it answers to (`resolve.find`); None when there is none. An
    ambiguity is refused with the candidates."""
    try:
        found = rv.find(net, raw, ("line", "trafo"))
    except rv.ResolveError as exc:
        if exc.reason == "not_found":
            return None
        raise HTTPException(status_code=400, detail=f"{field}: {exc}") from None
    frame = net[found.etype]
    a, b = ("from_bus", "to_bus") if found.etype == "line" else ("hv_bus", "lv_bus")
    return found.label, (int(frame.at[found.idx, a]), int(frame.at[found.idx, b])), found.etype, found.idx


def _branch_caps(net, raw: dict | None) -> tuple[dict, dict]:
    """`branch_limits` as the engine takes them — {(from bus, to bus): fraction
    of the rating} — and as results show them: {branch name: %}. A branch is
    named as the results name it ("Bus_21 -> Bus_23 [L30]"), by its tag ("L30",
    "T1") or by its buses ("Bus_21 -> Bus_23"). Refuses an unknown branch or a
    share outside 10–100 %, with the reason."""
    if not raw:
        return {}, {}
    names = _branch_index(net)
    engine, shown, unknown = {}, {}, []
    for key, pct in raw.items():
        found = _branch_named(net, key, "branch_limits")
        if found is None:
            unknown.append(str(key))
            continue
        try:
            pct = float(pct)
        except (TypeError, ValueError):
            pct = -1.0
        if not 10.0 <= pct <= 100.0:
            raise HTTPException(status_code=400, detail=(
                f"branch_limits: {found[0]} at {pct:g} % — a cap is a share of the rating, 10–100 %."))
        engine[found[1]] = pct / 100.0
        shown[found[0]] = pct
    if unknown:
        examples = sorted({v[0] for v in names.values()})[:6]
        raise HTTPException(status_code=400, detail=(
            f"branch_limits: there is no line or transformer {', '.join(map(repr, unknown))}. Name one as the results "
            f"do, by its tag or by its buses — e.g. {', '.join(examples)}."))
    return engine, shown


def _held_at_schedule(net, request) -> tuple[dict, dict]:
    """`hold_units` as set-points at their schedule (MW at this moment), merged
    into `fixed_setpoints` (an explicit set-point wins). Returns (set-points,
    the units held with their MW). An unknown unit is refused by name: the
    engine would ignore it, and the dispatch would move the unit after all."""
    fixed = dict(request.fixed_setpoints or {})
    if not request.hold_units:
        return fixed, {}
    schedule = {gm.unit_name(net, table, idx): float(net[table].at[idx, "p_mw"])
                for table in ("sgen", "gen") for idx in net[table].index}
    by_fold = {name.casefold(): name for name in schedule}
    held, unknown = {}, []
    for raw in request.hold_units:
        name = by_fold.get(str(raw).strip().casefold())
        if name is None:
            unknown.append(str(raw))
            continue
        held[name] = round(schedule[name], 4)
        fixed.setdefault(name, held[name])
    if unknown:
        raise HTTPException(status_code=400, detail=(
            f"hold_units: there is no unit {', '.join(map(repr, unknown))}. Units: {', '.join(sorted(schedule))}."))
    return fixed, held


@app.post("/api/flexibility/optimize")
@_off_event_loop
async def optimise_flexibility(request: FlexibilityRequest):
    """Find a dispatch of the local units that clears the violations.

    Uses the **intact-grid** admittance database (``db_full``) — this
    endpoint does not model any outage, only the voltage / thermal issues
    of the moment, optionally under a load scaling.

    Pipeline
    --------
    1. Copy the network, assign the moment's measurements (taps stay as
       loaded: the OPF reads each transformer at its neutral tap's
       admittances).
    2. Optionally take units offline (``disabled_generators``: static and
       voltage-controlled units, by name; an unknown name is refused).
    3. Power flow of the moment (swallowed on failure).
    4. Scale the loads on a copy and run its power flow: the state the
       dispatch moves from, the external grid's "before" included.
    5. Solve ``flex_engine.optimization_model_base``: the exchange within
       the connection's own capacity (``flex_engine._exchange_bounds``).
       A failed solve is diagnosed (``_with_infeasibility_diagnosis``) and
       offered the remedies beyond redispatch (``_with_last_resort``).
    6. **Capped re-solve** (:func:`solve_constrained_slack_scenario`) under
       ``slack_max_mw``, never above that capacity. If it fails the result
       is ``cap_infeasible``, with the exchange the moment would need; the
       uncapped dispatch is attached only as ``uncapped_reference_dispatch``.
    7. Return the **full** regulation table from
       :func:`flex_engine.prepare_regulation_df_rsa` (every unit and the
       external grid), or the options when ``options`` / ``n1`` is asked.

    Two folds inside ``flex_engine``: Fold 1 checks whether the moment is
    secure with every unit at its schedule; Fold 2 frees them and minimises
    the weighted squared change of P and Q
    (``lambda_p·ΣΔP² + lambda_q·ΣΔQ²``). Prices enter only with ``options``.
    """
    if _db_for("full", request) is None: raise HTTPException(status_code=503)
    start = None
    if request.from_option:
        stored, held_option, request, held_since = _option_context(request, later=True, ref=request.from_option)
        if stored.get("outage"):
            raise HTTPException(status_code=400, detail=(
                f"from_option: {stored['id']}:{held_option.id} was computed after the outage of "
                f"{stored['outage']['element']}; start from it with optimize_contingency for that outage."))
        start = (stored, held_option, held_since)

    def echoed(result: dict) -> dict:
        if not start or not isinstance(result, dict):
            return result
        return {**result, "from_option": _option_echo(start[0], start[1], result.get("timestamp") or "", start[2])}
    if request.n1 and request.near_optimal:
        raise HTTPException(status_code=400, detail=(
            "n1 and near_optimal are two different option sets: ask for the N-1 secure options, or for "
            "near-optimal alternatives, one at a time."))

    current_ts = _resolve_tick(request.data_source, request.timestamp)
    net_base = copy.deepcopy(_net_for(request))
    measurement_prod_cons = prepare_measurement_df(_lookup_measurement_df(current_ts, request.data_source))

    net_base, _ = _assign_tick(net_base, measurement_prod_cons, current_ts, _dataset_of(request))
    if start:
        _apply_option_dispatch(net_base, start[1], loads=False, held=start[2])   # the held set-points: the schedule now

    # "Without the CHP units", "no wind units": each unit the CIM layer finds (`semantics.select`).
    disabled_gens = _expand_by_meaning(request.disabled_generators, "units", network=getattr(request, "network", None))

    # Issue 3: capture the full-grid operating point *before* any generators are
    # removed so the dispatch chart can show all three stages:
    #   P_pre_disable → P_base (post-disable seed) → P_new (OPF result).
    dispatch_pre_disable = None
    if disabled_gens:
        _net_pre = copy.deepcopy(net_base)
        try:
            pp.runpp(_net_pre)
            names = _sgen_names(_net_pre)
            dispatch_pre_disable = {
                names[idx]: round(float(_net_pre.res_sgen.at[idx, 'p_mw']), 4)
                for idx in _net_pre.sgen.index
            }
            dispatch_pre_disable.update({gm.unit_name(_net_pre, "gen", idx): round(float(_net_pre.res_gen.at[idx, "p_mw"]), 4)
                                         for idx in _net_pre.gen.index})
            slack_label = str((app_data.get("grid_profile") or {}).get("slack_name") or "External Grid")
            dispatch_pre_disable[slack_label] = round(
                float(_net_pre.res_ext_grid['p_mw'].values[0]), 4
            )
        except Exception:
            dispatch_pre_disable = None
        _drop_disabled_units(net_base, disabled_gens)

    try:
        pp.runpp(net_base)
    except Exception:
        pass
    fixed_setpoints, held = _held_at_schedule(net_base, request)
    caps, caps_shown = _branch_caps(net_base, request.branch_limits)

    net = copy.deepcopy(net_base)
    _scale_loads(net, request.load_scaling_factor)
    if start:
        _apply_option_dispatch(net, start[1], units=False, held=start[2])        # and its load reductions, if any

    try:
        pp.runpp(net)
    except Exception:
        pass

    db = _db_for("full", request)

    try:
        results_opt, model_opt = fe.optimization_model_base(
            net, net_base, db["Yff_r"], db["Yff_i"], db["Yft_r"], db["Yft_i"],
            db["TAPS"], db["trafo_ranges"], db["trafo_defaults"], db["branch_to_trafo"],
            missing_substation=disabled_gens or None,
            opf_vm_lower=request.opf_vm_lower, opf_vm_upper=request.opf_vm_upper,
            lambda_p=request.opf_lambda_p, lambda_q=request.opf_lambda_q,
            pg_max_overrides=request.pg_max_overrides or None,
            pg_min_overrides=request.pg_min_overrides or None,
            min_power_factor=request.opf_min_power_factor,
            current_safety_margin=request.opf_current_safety_margin,
            fixed_setpoints=fixed_setpoints or None,
            vm_upper_per_bus=request.vm_upper_per_bus or None,
            vm_lower_per_bus=request.vm_lower_per_bus or None,
            branch_limits=caps or None,
            load_flex=_load_flex(net),
        )
    except fe.PinnedOutsideBounds as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    if results_opt is None:
        raise HTTPException(status_code=500, detail=_SOLVER_RAISED)

    tc = getattr(results_opt.solver, "termination_condition", None)
    # No dispatch from the power flow: the convex relaxation either proves that
    # none exists, or gives IPOPT a second start (relaxation.second_look).
    look, found_by_relaxation = None, False
    if tc != TerminationCondition.optimal:
        look = _second_look(model_opt)
        if look["verdict"] == rx.FOUND:
            model_opt, tc, found_by_relaxation = look["model"], TerminationCondition.optimal, True
    if tc != TerminationCondition.optimal:
        _phys_cap = _physical_exchange_cap()
        _reported_cap = float(_phys_cap if request.slack_max_mw is None else min(request.slack_max_mw, _phys_cap))
        failed = {"timestamp": current_ts, "status": str(tc), "message": "Infeasible.",
                  "feasible": False, "converged": False,
                  "activated_resources": [], "slack_max_mw": _reported_cap,
                  **({"held_units": held} if held else {}), **({"branch_limits": caps_shown} if caps_shown else {})}
        rescue = model_opt.clone() if model_opt is not None else None      # the diagnosis changes the model
        failed = _with_proof(_with_infeasibility_diagnosis(failed, model_opt, net), look)
        return echoed(_with_last_resort(failed, request, current_ts, rescue, net, net_base, held, caps_shown,
                                        fixed_setpoints, cap=_reported_cap))

    # Capped re-solve so the dispatch respects the exchange cap
    # (`slack_max_mw`). If it fails the result is `cap_infeasible`, with the
    # uncapped dispatch only as a labelled reference (below).
    _phys_cap = _physical_exchange_cap()
    slack_cap = float(max(0.0, _phys_cap if request.slack_max_mw is None else min(request.slack_max_mw, _phys_cap)))
    # Snapshot regulation + voltages from the unconstrained (connected) solve BEFORE
    # solve_constrained_slack_scenario mutates model_opt's Pext bounds.  If the
    # constrained re-solve is infeasible the snapshot is the physically valid fallback.
    df_reg_flex_rsa = fe.prepare_regulation_df_rsa(model_opt, net, net_base, current_ts)
    voltage_data = fe.extract_post_opf_voltages(model_opt, net)
    # Whether the dispatch returned actually respects the cap. When it does
    # not, the result used to say status "optimal" and "Grid restored at slack
    # cap ±X MW" — with the uncapped dispatch (190 MW against a 10 MW cap, in
    # a reproduction) as the answer, cached for the envelope tool. A failed
    # capped solve is now a failed result; the uncapped dispatch is kept only
    # as a labelled reference (the withhold rule: never hand over a figure as
    # an answer to a question it does not answer).
    cap_respected = True
    cap_failure = ""
    uncapped = _exchange_of(model_opt)
    try:
        cscen_results, cscen_model = solve_constrained_slack_scenario(model_opt, slack_cap, slack_q_max_mvar=request.slack_q_max_mvar, fixed_setpoints=fixed_setpoints or None)
        cscen_tc = (getattr(cscen_results.solver, "termination_condition", None)
                    if cscen_results is not None else None)
        cap_look = None
        if cscen_tc != TerminationCondition.optimal:
            cap_look = _second_look(cscen_model)
            if cap_look["verdict"] == rx.FOUND:
                cscen_model, cscen_tc, found_by_relaxation = cap_look["model"], TerminationCondition.optimal, True
        if cscen_tc == TerminationCondition.optimal:
            df_reg_flex_rsa = fe.prepare_regulation_df_rsa(cscen_model, net, net_base, current_ts)
            voltage_data = fe.extract_post_opf_voltages(cscen_model, net)
        else:
            cap_respected = False
            cap_failure = f"the capped solve ended {cscen_tc or 'without a solution'}"
    except Exception as e:
        cap_respected = False
        cap_look = None
        cap_failure = f"the capped solve failed: {e}"

    # ----------------------------------------------------------------------
    # Numerical-noise filter for the dispatch table.
    # Ipopt converges to a tolerance of ~1e-8, so unchanged generators show
    # Pg_up / Pg_down values like 5.3e-9 — physically meaningless, just
    # solver residuals. We zero those out and round all P-columns to
    # 4 decimals (0.1 kW resolution) so the table is readable.
    # We deliberately DO NOT zero Pg_base / Pg_new below the same threshold
    # because some substations have legitimately small baselines (e.g.
    # Juliet South ≈ 0.00023 MW = 0.23 kW) that we want to keep visible.
    # ----------------------------------------------------------------------
    NOISE_THRESHOLD_MW = 1e-4
    DECIMALS = 4
    for _col in ('Pg_up', 'Pg_down', 'Qg_up', 'Qg_down'):
        if _col in df_reg_flex_rsa.columns:
            mask = df_reg_flex_rsa[_col].abs() < NOISE_THRESHOLD_MW
            df_reg_flex_rsa.loc[mask, _col] = 0.0
    for _col in ('Pg_base', 'Pg_new', 'Pg_up', 'Pg_down',
                 'Qg_base', 'Qg_new', 'Qg_up', 'Qg_down'):
        if _col in df_reg_flex_rsa.columns:
            df_reg_flex_rsa[_col] = df_reg_flex_rsa[_col].round(DECIMALS)

    # Ensure NaN/inf from solver artifacts cannot leak into JSON payloads.
    df_reg_flex_rsa = df_reg_flex_rsa.replace([np.inf, -np.inf], np.nan)
    df_reg_flex_rsa = df_reg_flex_rsa.where(pd.notna(df_reg_flex_rsa), None)
    regulation_data = df_reg_flex_rsa.to_dict(orient="records")
    if cap_respected:
        msg = f"Grid restored at slack cap ±{slack_cap:.0f} MW."
    else:
        cap_diagnosis = _exchange_cap_diagnosis(uncapped, model_opt)
        msg = (f"{cap_diagnosis['explanation']} (cap ±{slack_cap:.0f} MW; {cap_failure}.) The dispatch "
               "without the cap is attached only as `uncapped_reference_dispatch`; it does not respect the cap.")
    excluded_count = int(voltage_data.get("excluded_bus_count_post_opf") or 0)
    if excluded_count > 0:
        msg += f" Excluded {excluded_count} bus(es) from post-OPF voltage output; see excluded_buses_post_opf for details."

    # Base bus voltages (pre-OPF power flow on the scaled network)
    # so the frontend can render ΔV = V_post_opf − V_base per bus.
    try:
        bus_voltages_base = []
        for i in net.bus.index:
            vm = _safe_float(net.res_bus.at[i, "vm_pu"], ndigits=6)
            if vm is None:
                continue
            bus_voltages_base.append(
                {
                    "bus": int(i),
                    "bus_name": (str(net.bus.at[i, "name"]).strip() or f"Bus_{int(i)}") if "name" in net.bus.columns else f"Bus_{int(i)}",
                    "vm_pu": vm,
                }
            )
    except Exception:
        bus_voltages_base = []

    # Phase 3 Placeholder: publish_flex_rsa_results(df, current_ts, topic="topic6916"...)
    if not cap_respected:
        failed = {
            "timestamp": current_ts, "status": "cap_infeasible", "message": msg,
            "feasible": False, "converged": True, "slack_cap_respected": False,
            "activated_resources": [], "slack_max_mw": slack_cap,
            "uncapped_reference_dispatch": regulation_data,
            "infeasibility_diagnosis": cap_diagnosis,
            **({"held_units": held} if held else {}), **({"branch_limits": caps_shown} if caps_shown else {}),
        }
        if cap_look is not None:
            failed = _with_proof(failed, cap_look, f" with the exchange within ±{slack_cap:.0f} MW")
        return echoed(_with_last_resort(failed, request, current_ts, model_opt.clone(), net, net_base, held,
                                        caps_shown, fixed_setpoints, cap=slack_cap))
    if found_by_relaxation:
        msg += " " + _FOUND_BY_RELAXATION
    if request.options or request.n1:          # an N-1 study is a set of options
        _remember_dispatch(regulation_data, current_ts, request)
        options = _flexibility_options(request, current_ts, cscen_model, net, net_base, slack_cap, held,
                                       caps_shown=caps_shown)
        if found_by_relaxation:
            options["found_by_relaxation"] = True
            options["message"] = options.get("message", "") + " " + _FOUND_BY_RELAXATION
        return echoed(options)
    response = {
        "timestamp": current_ts, "status": "optimal", "message": msg,
        "feasible": True, "converged": True, "slack_cap_respected": True,
        "activated_resources": regulation_data, "slack_max_mw": slack_cap,
        **({"found_by_relaxation": True} if found_by_relaxation else {}),
        # The operator's conditions: units kept at their schedule, with the MW,
        # and branches held below a share of their rating.
        **({"held_units": held} if held else {}), **({"branch_limits": caps_shown} if caps_shown else {}),
    }
    response.update(voltage_data)
    if bus_voltages_base:
        response["bus_voltages_base"] = bus_voltages_base
    if dispatch_pre_disable is not None:
        response["dispatch_pre_disable"] = dispatch_pre_disable
    _remember_dispatch(regulation_data, current_ts, request)
    return echoed(response)


class HoldOptionRequest(GridRequest):
    """Request body for ``POST /api/flexibility/hold``: a corrective option
    (`option`, required) held from its moment over the next `hours` hours;
    `n1` adds the N-1 screen of the held dispatch at each moment studied."""
    hours: float = Field(default=6, gt=0, le=48)
    n1: bool = False


_HOLD_MAX_TICKS = 49             # moments studied at most (sampled evenly beyond)
_HOLD_N1_MAX_TICKS = 13          # with the N-1 screen at each


def _ticks_within(timestamps: list, start: str, hours: float, most: int) -> list:
    """The series' moments from `start` to `hours` after it, at most `most`
    of them. When there are more, they are evenly spaced with the first and
    the last always kept — on a round step where one lands on the last and
    keeps at least half of `most` (16:00–00:00 every 15 min, at most 6:
    16:00, 18:00, …, 00:00), else as evenly as the series allows."""
    first = timestamps.index(start)
    try:
        end = pd.Timestamp(start) + pd.Timedelta(hours=float(hours))
        ticks = [t for t in timestamps[first:] if pd.Timestamp(t) <= end]
    except (ValueError, TypeError):
        ticks = timestamps[first:first + int(hours) + 1]
    if len(ticks) > most:
        last = len(ticks) - 1
        fewest = max(2, (most + 1) // 2)
        step = next((s for s in range(math.ceil(last / (most - 1)), last + 1)
                     if last % s == 0 and last // s + 1 >= fewest), None)
        picks = range(0, last + 1, step) if step else sorted({round(i * last / (most - 1)) for i in range(most)})
        ticks = [ticks[i] for i in picks]
    return ticks


def _rsa_brief(result: dict) -> dict:
    """An assessment in a line: its violations and worst figures."""
    rows = result.get("violations") or []

    def words(v):
        name = v.get("element_name") or v.get("element") or "?"
        value_ = v.get("value")
        unit = " p.u." if "vm" in str(v.get("violation_type")) else " %"
        return f"{name} at {value_:.3f}{unit}" if unit == " p.u." and isinstance(value_, (int, float)) else \
            f"{name} at {value_:.1f}{unit}" if isinstance(value_, (int, float)) else str(name)
    loadings = [r.get("loading_percent") for r in result.get("all_line_loading") or []
                if isinstance(r.get("loading_percent"), (int, float))]
    volts = [r.get("vm_pu") for r in result.get("all_voltages") or [] if isinstance(r.get("vm_pu"), (int, float))]
    return {"violations": int(result.get("total_violations") or 0),
            "max_line_loading_pct": round(max(loadings), 2) if loadings else None,
            "min_vm_pu": round(min(volts), 4) if volts else None,
            "worst": [words(v) for v in rows[:3]]}


@app.post("/api/flexibility/hold")
@_off_event_loop
async def hold_option(request: HoldOptionRequest):
    """Hold a corrective option from its moment over the next hours: at each
    tick, the assessment with its instructions kept (every other unit follows
    its schedule; load reductions stay) beside the schedule untouched — how
    long the action keeps the grid within limits, and when a new one is
    needed. With `n1`, each tick's N-1 screen of the held dispatch too."""
    if not request.option:
        raise HTTPException(status_code=400, detail="option: give the reference of a corrective option "
                                                    "(e.g. S3:cheapest) to hold.")
    stored, option, req, _ = _option_context(request.model_copy(update={"timestamp": None}), later=True)
    timestamps, _dataset, _label = _resolve_dataset(stored["data_source"])
    if stored["timestamp"] not in timestamps:
        raise HTTPException(status_code=400, detail=(
            f"option: {stored['id']}:{option.id} was computed at {stored['timestamp']}, which has no hours "
            "after it in the data; hold an option computed at a moment of the series."))
    ticks = _ticks_within(timestamps, stored["timestamp"], request.hours,
                          _HOLD_N1_MAX_TICKS if request.n1 else _HOLD_MAX_TICKS)
    note = None
    rows, lo, hi = [], req.vm_lower_pu, req.vm_upper_pu
    for k, ts in enumerate(ticks):
        held = k > 0
        schedule = _rsa_brief(_run_rsa_snapshot(ts, req))
        applied = (stored, option, held)
        with_option = _rsa_brief(_run_rsa_snapshot(ts, req, applied=applied))
        row = {"timestamp": ts, "held": held, "schedule": schedule, "with_option": with_option}
        if request.n1:
            net_held, _ = _prepared_net(ts, req, applied)
            sweep = _n1_sweep(net_held, ts, lo, hi, req.max_line_loading_pct, req.max_trafo_loading_pct)
            row["with_option"]["n1_outages_with_violations"] = sweep["total_outages_causing_violations"]
            row["with_option"]["n1_outages_tested"] = sweep["total_outages_tested"]
        rows.append(row)
    failing = next((r for r in rows if r["with_option"]["violations"]), None)
    holds_until = None
    for r in rows:
        if r["with_option"]["violations"]:
            break
        holds_until = r["timestamp"]
    echo = _option_echo(stored, option, stored["timestamp"], len(rows) > 1)
    if failing is None:
        message = (f"Held from {stored['timestamp']}, {option.label} keeps every limit through {rows[-1]['timestamp']} "
                   f"({len(rows) - 1} hour(s) after it).")
    elif failing is rows[0]:
        message = f"{option.label} does not meet every limit even at its own moment ({failing['timestamp']})."
    else:
        message = (f"Held from {stored['timestamp']}, {option.label} keeps every limit until {holds_until}; at "
                   f"{failing['timestamp']} it no longer does ({'; '.join(failing['with_option']['worst'][:2])}). "
                   f"A new corrective action is needed then — options from it: optimize_flexibility with "
                   f"from_option={echo['ref']} at {failing['timestamp']}.")
    return {"timestamp": stored["timestamp"], "mode": "hold", "option": echo, "hours": rows,
            "holds_until": holds_until, "first_failure": failing["timestamp"] if failing else None,
            "message": message + (f" {note}" if note else ""),
            "data_source": _dataset_label(req), "thresholds_used": _thresholds_used(req)}


class _WindowRequest(_TimeseriesRequest):
    """A window of moments: from `start` (default the clock, or the first
    forecast tick) to `end`, or `hours` after it; `moments` of them at most,
    evenly spaced."""
    start: str | None = None
    end: str | None = None
    hours: float = Field(default=6, gt=0, le=48)
    moments: int = Field(default=6, ge=2, le=12)
    load_scaling_factor: float = 1.0
    vm_upper_pu: float = 1.05            # the network's own limits unless sent (_NetworkLimitsMixin)
    vm_lower_pu: float = 0.95
    max_line_loading_pct: float = 90.0
    max_trafo_loading_pct: float = 90.0
    opf_vm_lower: float | None = None
    opf_vm_upper: float | None = None
    hold_units: list[str] = []
    branch_limits: dict[str, float] = {}
    # A caller-chosen id to follow a long study's progress (GET /api/progress/{id}).
    progress_id: str | None = Field(default=None, max_length=64)


def _window(request: _WindowRequest) -> list[str]:
    """The moments a window study runs at (the nominal point refused: it has no time)."""
    timestamps, _dataset, _label = _window_dataset(request.data_source)
    start = _resolve_tick(request.data_source, request.start or request.timestamp)
    hours = request.hours
    if request.end:
        end = _resolve_tick(request.data_source, request.end)
        if str(end) <= str(start):
            raise HTTPException(status_code=400, detail=f"end ({end}) must come after start ({start}).")
        hours = (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() / 3600.0
    ticks = _ticks_within(timestamps, start, hours, request.moments)
    if len(ticks) < 2:
        raise HTTPException(status_code=400, detail=f"The window from {start} holds one moment only; make it longer.")
    return ticks


def _gaps(ticks: list[str]) -> list[float]:
    """Hours between consecutive moments (a ramp limit is per gap)."""
    times = [pd.Timestamp(t) for t in ticks]
    return [(b - a).total_seconds() / 3600.0 for a, b in zip(times, times[1:])]


def _weights(ticks: list[str]) -> list[float]:
    """Hours each moment stands for in a total over the window — half the gap
    to each neighbour (the trapezoid rule), so the total covers exactly the
    window from the first moment to the last: 16:00–00:00 is eight hours,
    not nine."""
    gaps = _gaps(ticks)
    if not gaps:
        return [0.0] * len(ticks)
    return [(gaps[k - 1] if k > 0 else 0.0) / 2 + (gaps[k] if k < len(gaps) else 0.0) / 2
            for k in range(len(ticks))]


class KPIOverTimeRequest(_KPIStudy, _WindowRequest):
    """Request body for ``POST /api/kpi/over_time``: the indicators at each
    moment of a window."""


class SecurityOverTimeRequest(_WindowRequest):
    """Request body for ``POST /api/flexibility/security_over_time``."""
    n1: Literal["preventive", "corrective", "both"] = "preventive"


# ---------------------------------------------------------------------------
# Long studies: progress, and moments in parallel worker processes
# ---------------------------------------------------------------------------

# Progress of a long study, by the id its caller chose (`progress_id`), read
# while the study runs (GET /api/progress/{id}) — that endpoint takes no lock.
_PROGRESS: dict[str, dict] = {}
_PROGRESS_LOCK = threading.Lock()
_PROGRESS_KEEP_S = 3600.0


def _report_progress(job: str | None, **fields) -> None:
    if not job:
        return
    now = time.time()
    with _PROGRESS_LOCK:
        for old in [k for k, v in _PROGRESS.items() if now - v.get("updated", now) > _PROGRESS_KEEP_S]:
            _PROGRESS.pop(old, None)
        _PROGRESS.setdefault(job, {"started": now}).update(fields, updated=now)


@app.get("/api/progress/{job}")
async def study_progress(job: str):
    """How far a long study has got: {"done", "total", "last", "elapsed_s"}."""
    with _PROGRESS_LOCK:
        entry = dict(_PROGRESS.get(job) or {})
    if not entry:
        return {"known": False}
    return {"known": True, **{k: v for k, v in entry.items() if k not in ("started", "updated")},
            "elapsed_s": round(time.time() - entry["started"], 1)}


# Inside a study worker process: it computes and returns; saving to disk is
# the parent's (two workers writing one file would race).
_IN_WORKER = False
_MAX_STUDY_WORKERS = 4


def _study_workers(n: int) -> int:
    """How many worker processes a study of `n` independent moments uses: one
    per moment, at most _MAX_STUDY_WORKERS and one less than the cores; 1
    (in turn, in this process) where processes cannot be forked (Windows) or
    CONDUCTOR_STUDY_WORKERS says so."""
    import multiprocessing
    wanted = os.environ.get("CONDUCTOR_STUDY_WORKERS", "").strip()
    if "fork" not in multiprocessing.get_all_start_methods() or n <= 1:
        return 1
    cap = int(wanted) if wanted.isdigit() else _MAX_STUDY_WORKERS
    return max(1, min(n, cap, (os.cpu_count() or 2) - 1))


def _worker_start() -> None:
    global _IN_WORKER
    _IN_WORKER = True
    # One thread per solve in a worker whatever the parent was told: several
    # workers each using every core only fight over the cores.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"


def _run_coroutine(coro):
    """A coroutine that never suspends — the study endpoints compute, they do
    not wait — run to its result without an event loop (a forked worker has
    none of its own)."""
    try:
        coro.send(None)
    except StopIteration as done:
        return done.value
    coro.close()
    raise RuntimeError("the study suspended")


def _security_moment(request, ts: str) -> tuple[dict, dict]:
    """One moment of security_over_time — the same study a question at that
    moment gets — as (its row, the option sets it created)."""
    before = set(app_data.get("option_sets") or {})
    modes = ["preventive", "corrective"] if request.n1 == "both" else [request.n1]
    limits = {k: getattr(request, k) for k in ("vm_upper_pu", "vm_lower_pu", "max_line_loading_pct",
                                               "max_trafo_loading_pct")}
    opf = {k: v for k, v in (("opf_vm_lower", request.opf_vm_lower), ("opf_vm_upper", request.opf_vm_upper))
           if v is not None}
    study = FlexibilityRequest(timestamp=ts, data_source=request.data_source, network=request.network,
                               load_scaling_factor=request.load_scaling_factor, n1=request.n1,
                               hold_units=request.hold_units, branch_limits=request.branch_limits,
                               load_power_factor=request.load_power_factor, **opf, **limits)
    sweep_req = GridRequest(timestamp=ts, data_source=request.data_source, network=request.network,
                            load_scaling_factor=request.load_scaling_factor,
                            load_power_factor=request.load_power_factor, **limits)
    net_now, _ = _prepared_net(ts, sweep_req)
    schedule = _n1_sweep(net_now, ts, sweep_req.vm_lower_pu, sweep_req.vm_upper_pu,
                         sweep_req.max_line_loading_pct, sweep_req.max_trafo_loading_pct)
    row = {"timestamp": ts, "schedule_n1_outages_with_violations": schedule["total_outages_causing_violations"],
           "outages_tested": schedule["total_outages_tested"]}
    try:
        # The study itself, not its locked wrapper: this thread (or worker) already runs one.
        result = _run_coroutine(optimise_flexibility.__wrapped__(study))
    except HTTPException as exc:
        return {**row, "status": "error", "why": str(exc.detail)[:300]}, {}
    created = {sid: entry for sid, entry in (app_data.get("option_sets") or {}).items() if sid not in before}
    if result.get("status") != "options":
        return {**row, "status": result.get("status"), "why": (result.get("message") or "")[:300]}, created
    by_id = {o["id"]: o for o in result.get("options") or []}

    def brief(o):
        n1 = o.get("n1") or {}
        # The full N-1 screen (of the row's outages_tested) and, apart, the few
        # outages the security-constrained OPF studied and how many it secured.
        return {"ref": o.get("ref"), "cost_eur_per_h": o.get("cost_eur_per_h"),
                "n1_outages_with_violations": (n1.get("screen") or {}).get("outages_with_violations"),
                **({"outages_studied_by_the_opf": len(n1.get("studied") or []),
                    "of_those_secured": n1["secured"]} if "secured" in n1 else {}),
                **({"secured_with_load_reduction": n1["secured_with_load_reduction"]}
                   if n1.get("secured_with_load_reduction") else {})}
    # Whether the schedule itself meets every normal-operation limit (the
    # OPF's current margin included): where it does not, it is a reference,
    # not an option — security is compared with the cheapest action.
    least = by_id.get("least_disturbance") or {}
    row.update({"status": "options", "cheapest": brief(by_id["cheapest"]) if "cheapest" in by_id else None,
                "schedule_meets_limits": not least.get("n_units_called") and not least.get("moved_mw")})
    for mode in modes:
        option = by_id.get(f"n1_{mode}")
        if option is None:
            why = next((n["reason"] for n in result.get("not_offered") or [] if n["id"] == f"n1_{mode}"), None)
            row[mode] = {"not_offered": why or "not found"}
            continue
        row[mode] = brief(option)
        if row["cheapest"] is not None:
            row[mode]["security_cost_eur_per_h"] = round(option["cost_eur_per_h"] - row["cheapest"]["cost_eur_per_h"], 2)
    return row, created


def _moment_in_worker(moment, request, ts: str) -> tuple[str, dict, dict]:
    return (ts, *moment(request, ts))


def _adopt_option_sets(created: dict) -> dict:
    """Option sets a worker created, kept here under fresh ids (the worker's
    own ids were from its copy). Returns {its id: id here}."""
    sets = app_data.setdefault("option_sets", {})
    renamed = {}
    for old in sorted(created, key=lambda sid: int(sid[1:]) if sid[1:].isdigit() else 0):
        app_data["option_set_counter"] = app_data.get("option_set_counter", 0) + 1
        new = f"S{app_data['option_set_counter']}"
        sets[new] = {**created[old], "id": new}
        renamed[old] = new
    for old in list(sets)[:-_MAX_OPTION_SETS]:
        sets.pop(old)
    return renamed


def _renamed_refs(row: dict, renamed: dict) -> dict:
    """A row's option references ("S5:cheapest") under the ids kept here:
    every `ref` or `*_ref` string, however deep."""
    def walk(node):
        if isinstance(node, dict):
            for key, val in node.items():
                if (key == "ref" or key.endswith("_ref")) and isinstance(val, str) and ":" in val:
                    sid, oid = val.split(":", 1)
                    node[key] = f"{renamed.get(sid, sid)}:{oid}"
                else:
                    walk(val)
        elif isinstance(node, list):
            for val in node:
                walk(val)
    walk(row)
    return row


def _run_moments(request, ticks: list[str], job: str | None, moment=None) -> tuple[list[dict], int]:
    """Every moment's row — `moment(request, ts)`, (row, option sets it
    created); the cost of security by default — in order: in parallel worker
    processes when the platform allows (each a fork of this one: the network,
    data and settings as they are now), else in turn. A worker pool that fails
    falls back to running what is left in turn. Returns (rows, workers used)."""
    moment = moment or _security_moment
    workers = _study_workers(len(ticks))
    rows: dict[str, dict] = {}

    def note():
        last = max(rows, default=None)
        _report_progress(job, done=len(rows), total=len(ticks), last=last, workers=workers)

    note()
    if workers > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        from concurrent.futures.process import BrokenProcessPool
        try:
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"),
                                     initializer=_worker_start) as pool:
                futures = [pool.submit(_moment_in_worker, moment, request, ts) for ts in ticks]
                for future in as_completed(futures):
                    ts, row, created = future.result()
                    rows[ts] = _renamed_refs(row, _adopt_option_sets(created))
                    note()
        except (BrokenProcessPool, OSError, RuntimeError):
            logging.getLogger(__name__).warning("Study workers failed; finishing in turn.", exc_info=True)
            workers = 1
        _save_option_sets()
    for ts in ticks:
        if ts not in rows:
            rows[ts], _created = moment(request, ts)
            note()
    return [rows[ts] for ts in ticks], workers


@app.post("/api/flexibility/security_over_time")
@_off_event_loop
async def security_over_time(request: SecurityOverTimeRequest):
    """The cost of N-1 security over a window: at each moment the same study
    a single question gets (the cheapest corrective action, and the N-1
    secure option — preventive and/or corrective — with every option's N-1
    screen), then hour by hour what security costs above the cheapest, and in
    total over the window (each moment weighted by half the time to its
    neighbours, see `_weights`). The moments run
    in parallel worker processes where the platform allows; `progress_id`
    lets the caller follow them (GET /api/progress/{id})."""
    ticks = _window(request)
    modes = ["preventive", "corrective"] if request.n1 == "both" else [request.n1]
    started = time.time()
    rows, workers = _run_moments(request, ticks, request.progress_id)
    spans = _weights(ticks)
    totals = {}
    for mode in modes:
        priced = [(r[mode]["security_cost_eur_per_h"], h) for r, h in zip(rows, spans)
                  if isinstance(r.get(mode), dict) and "security_cost_eur_per_h" in r[mode]]
        if priced:
            totals[mode] = {"security_cost_eur": round(sum(c * h for c, h in priced), 2),
                            "moments_priced": len(priced),
                            "highest_eur_per_h": max(c for c, _ in priced)}
            if len(priced) < len(rows):
                # Not scaled up: a moment without a price (no secure option,
                # no options at all, an error) has no cost to extrapolate.
                # Said, so the total is not read as the whole window's.
                covered = sum(h for _, h in priced)
                totals[mode]["hours_priced"] = round(covered, 3)
                totals[mode]["note"] = (f"Covers {len(priced)} of {len(rows)} moments ({covered:g} of "
                                        f"{sum(spans):g} h); the others have no security cost (see each "
                                        "moment's status), so this is not the whole window's.")
    worst = max(rows, key=lambda r: r.get("schedule_n1_outages_with_violations") or 0)
    lines = [f"{len(rows)} moments from {ticks[0]} to {ticks[-1]}"]
    short = [r["timestamp"] for r in rows if r.get("schedule_meets_limits") is False]
    def span(counts):
        counts = [c for c in counts if isinstance(c, int)]
        return "" if not counts else f"{min(counts)}" if min(counts) == max(counts) else f"{min(counts)}–{max(counts)}"
    tested = next((r["outages_tested"] for r in rows if r.get("outages_tested")), None)
    for mode, t in totals.items():
        screened = span([(r.get(mode) or {}).get("n1_outages_with_violations") for r in rows])
        lines.append(f"N-1 {mode}: {t['security_cost_eur']:.2f} € above the cheapest over "
                     + (f"the {t['moments_priced']} priced moments of the window" if t.get("note") else "the window")
                     + f" (at most {t['highest_eur_per_h']:.2f} €/h)"
                     + (f", and in the full N-1 screen {screened} of {tested} outages still with violations"
                        if screened and tested else ""))
    if tested:
        lines.append(f"the cheapest: {span([(r.get('cheapest') or {}).get('n1_outages_with_violations') for r in rows])}"
                     f" of {tested}; the schedule: {span([r.get('schedule_n1_outages_with_violations') for r in rows])}"
                     f" of {tested}")
    return {"timestamp": ticks[0], "mode": "security_over_time", "modes": modes, "moments": rows,
            "hours_each": [round(h, 3) for h in spans], "totals": totals,
            "worst_moment": worst["timestamp"],
            "message": "; ".join(lines) + ". Each moment is the same study as asking at that moment — secure only "
                       "for the outages its optimisation studied (outages_studied_by_the_opf, of_those_secured), so "
                       "report the full screen (n1_outages_with_violations of outages_tested) as the chart does; the total "
                       f"covers the {sum(spans):g} h from the first moment to the last, each moment weighted by half "
                       "the time to its neighbours — an estimate between the moments studied."
                       + (f" At {len(short)} of the {len(rows)} moments the schedule itself breaks a normal-operation "
                          "limit (the 90 % current margin included), so it is a reference, not an option: compare the "
                          "secure option with the cheapest corrective action, not with the schedule." if short else ""),
            "schedule_breaks_limits_at": short,
            "computed_in": {"seconds": round(time.time() - started, 1), "workers": workers},
            "data_source": _dataset_label(request)}


class PlanRequest(_WindowRequest):
    """Request body for ``POST /api/flexibility/plan``."""
    objective: Literal["least_disturbance", "cheapest"] = "least_disturbance"
    # How strongly the plan keeps an instruction from one moment to the next
    # (0: each moment on its own; 1: the default).
    steadiness: float = Field(default=1.0, ge=0, le=10)
    # Ramp limit between consecutive moments, % of a unit's capacity per hour (None: none).
    ramp_pct_per_h: float | None = Field(default=None, gt=0, le=1000)


_PLAN_CHANGE_MW = fo.MOVE_MW      # an instruction changes when it moves at all (as options count units moved)


@app.post("/api/flexibility/plan")
@_off_event_loop
async def plan_over_time(request: PlanRequest):
    """A corrective plan across a window (an evening peak): one OPF over every
    moment, each meeting every limit, linked so that an instruction is kept
    from one moment to the next unless changing it is worth it (`steadiness`),
    and — when given — within each unit's ramp. Compared with solving each
    moment on its own: how many active-power instructions each issues, the MW
    moved and, for the cheapest, the cost."""
    if _db_for("full", request) is None:
        raise HTTPException(status_code=503)
    from pyomo.environ import ConcreteModel, Constraint, NonNegativeReals, Objective, Var, minimize, value as pv
    ticks = _window(request)
    spans, gaps = _weights(ticks), _gaps(ticks)
    lo = request.opf_vm_lower if request.opf_vm_lower is not None else _network_limits()["opf_vm_lower"]
    hi = request.opf_vm_upper if request.opf_vm_upper is not None else _network_limits()["opf_vm_upper"]
    cap = float(_physical_exchange_cap())
    db = _db_for("full", request)
    blocks, nets, prices_at, ext0 = [], [], [], []
    held_any: dict = {}
    for ts in ticks:
        req = FlexibilityRequest(timestamp=ts, data_source=request.data_source, network=request.network,
                                 load_scaling_factor=request.load_scaling_factor, hold_units=request.hold_units,
                                 load_power_factor=request.load_power_factor)
        net_base, _ = _prepared_net(ts, GridRequest(timestamp=ts, data_source=request.data_source,
                                                    network=request.network, load_power_factor=request.load_power_factor))
        try:
            pp.runpp(net_base)
        except Exception:  # noqa: BLE001
            pass
        fixed, held = _held_at_schedule(net_base, req)
        held_any.update(held)
        caps, _shown = _branch_caps(net_base, request.branch_limits)
        net = copy.deepcopy(net_base)
        _scale_loads(net, request.load_scaling_factor)
        try:
            pp.runpp(net)
        except Exception:  # noqa: BLE001
            pass
        m = fe.build_opf_model(
            net, net_base, db["Yff_r"], db["Yff_i"], db["Yft_r"], db["Yft_i"], db["TAPS"], db["trafo_ranges"],
            db["trafo_defaults"], db["branch_to_trafo"], opf_vm_lower=lo, opf_vm_upper=hi,
            fixed_setpoints=fixed or None, branch_limits=caps or None,
            current_safety_margin=_current_margin_within_limits(request))
        _cap_exchange(m, cap, None, fixed)
        scopf.release(m, set(held))
        blocks.append(m)
        nets.append(net)
        prices_at.append(_flex_prices(net, m)[0])
        ref = net if _finite_exchange(net) else net_base
        ext0.append(({e: float(ref.res_ext_grid["p_mw"].values[i]) for i, e in enumerate(m.Ext)},
                     {e: float(ref.res_ext_grid["q_mvar"].values[i]) for i, e in enumerate(m.Ext)}))
    units = sorted((g for g in blocks[0].G if all(g in set(b.G) for b in blocks)), key=_natural)

    # Each moment weighs by the hours it stands for, as the reported cost and
    # MWh do (`_weights`; relative to their mean, so the steadiness weight
    # keeps its scale). Unweighted, the optimum did not minimise the totals
    # the plan reports. Every moment still meets every limit.
    weights = [h / (sum(spans) / len(spans)) for h in spans] if sum(spans) > 0 else [1.0] * len(spans)

    def solve_window(link: bool):
        top = ConcreteModel()
        objective = 0.0
        copies = [b.clone() for b in blocks]
        for k, m in enumerate(copies):
            setattr(top, f"t{k}", m)
            for obj in list(m.component_objects(Objective, active=True)):
                obj.deactivate()
            if request.objective == "cheapest":
                objective += weights[k] * (fo.add_cost(m, prices_at[k], *ext0[k]) + 1e-3 * fo._disturbance(m))
            else:
                objective += weights[k] * (0.01 * sum((m.Pg_new[g] - m.Pg_base[g]) ** 2 for g in m.G)
                                           + 0.001 * sum((m.Qg_new[g] - m.Qg_base[g]) ** 2 for g in m.G))
        if link and len(copies) > 1:
            # Per MW of change: a 5 MW move at least-disturbance prices ~0.1 at the
            # margin, so the default holds an instruction unless changing it moves
            # a good deal more (cheapest: € per MW).
            weight = (6.0 if request.objective == "cheapest" else 0.15) * request.steadiness
            # Every change of an instruction counts — the first one too (from
            # the schedule), or the plan would issue at the first moment what
            # only a later one needs, to save a "change".
            pairs = [(k, g) for k in range(len(copies)) for g in units]
            top.change = Var(pairs, within=NonNegativeReals, initialize=0.0)

            def delta(k, g):
                if k < 0:
                    return 0.0
                m = copies[k]
                return m.Pg_new[g] - m.Pg_base[g]
            top.change_up = Constraint(pairs, rule=lambda t, k, g: t.change[k, g] >= delta(k, g) - delta(k - 1, g))
            top.change_down = Constraint(pairs, rule=lambda t, k, g: t.change[k, g] >= delta(k - 1, g) - delta(k, g))
            objective += weight * sum(top.change[p] for p in pairs)
            pairs = [(k, g) for k in range(1, len(copies)) for g in units]
            if request.ramp_pct_per_h:
                # A unit's capacity: its largest Pmax over the window (the
                # first moment's alone understated a unit whose Pmax follows
                # its resource).
                pmax = {g: max(float(pv(c.Pg_max[g])) for c in copies) for g in units}
                ramp = {(k, g): request.ramp_pct_per_h / 100.0 * pmax[g] * gaps[k - 1] for k, g in pairs}
                top.ramp_up = Constraint(pairs, rule=lambda t, k, g: (
                    copies[k].Pg_new[g] - copies[k - 1].Pg_new[g] <= ramp[k, g]))
                top.ramp_down = Constraint(pairs, rule=lambda t, k, g: (
                    copies[k - 1].Pg_new[g] - copies[k].Pg_new[g] <= ramp[k, g]))
        top.obj = Objective(expr=objective, sense=minimize)
        if not fo.solve(top):
            return None
        return [fo.capture(m, "least_disturbance" if request.objective == "least_disturbance" else "cheapest")
                for m in copies]

    plan = solve_window(link=True)
    if plan is None:
        raise HTTPException(status_code=422, detail=(
            "No plan meets every limit at every moment of the window"
            + (" within the ramp limit" if request.ramp_pct_per_h else "")
            + ". Ask for the options at the worst moment, or relax the ramp."))
    separate = solve_window(link=False)

    def describe(options):
        steps, issued, moved, cost = [], 0, 0.0, 0.0
        previous = {g: 0.0 for g in units}
        for k, (o, ts) in enumerate(zip(options, ticks)):
            dp = {g: o.p[g] - o.p0[g] for g in units}
            changed = [g for g in units if abs(dp[g] - previous[g]) >= _PLAN_CHANGE_MW]
            issued += len(changed)
            moved += sum(abs(v) for v in dp.values()) * spans[k]
            c = fo.action_cost(o, prices_at[k], *ext0[k])["total"]
            cost += c * spans[k]
            volts = [v for v in o.v.values() if v is not None]
            steps.append({"timestamp": ts, "dp_mw": {g: round(dp[g], 2) + 0.0 for g in units},
                          "changed": changed, "cost_eur_per_h": c,
                          "max_loading_pct": round(o.max_loading_pct, 2) if o.max_loading_pct is not None else None,
                          "min_vm_pu": round(min(volts), 4) if volts else None,
                          "power_flow_check": _power_flow_check(nets[k], o, lo, hi).get("confirmed")})
            previous = dp
        return {"steps": steps, "instructions_issued": issued, "mwh_moved": round(moved, 2),
                "cost_eur": round(cost, 2)}
    planned = describe(plan)
    alone = describe(separate) if separate else None
    msg = (f"A plan over {len(ticks)} moments from {ticks[0]} to {ticks[-1]}: {planned['instructions_issued']} "
           f"active-power instruction(s)" + (f" against {alone['instructions_issued']} solving each moment on its "
                                             f"own" if alone else "")
           + f"; {planned['mwh_moved']:.1f} MWh moved, {planned['cost_eur']:.2f} € of corrective action at the cost "
             f"table's prices over the {sum(spans):g} h window. Every moment meets every limit.")
    return {"timestamp": ticks[0], "mode": "plan", "objective": request.objective, "units": units,
            "moments": ticks, "hours_each": [round(h, 3) for h in spans], "steadiness": request.steadiness,
            **({"ramp_pct_per_h": request.ramp_pct_per_h} if request.ramp_pct_per_h else {}),
            **({"held_units": held_any} if held_any else {}),
            "plan": planned, "each_moment_alone": alone, "message": msg,
            "data_source": _dataset_label(request)}


# ---------------------------------------------------------------------------
# Key performance indicators (kpis.py): the schedule against a corrective action
# ---------------------------------------------------------------------------

def _kpi_state(ts: str, req: GridRequest, applied: tuple | None = None) -> dict:
    """One state of a moment, by AC power flow — the schedule, or `applied`
    ((option set, option, held)) on it: its violations and margins to the
    limits, its N-1 screen, each unit's output, the supply and the import."""
    net, pmax = _prepared_net(ts, req, applied)
    vlo, vhi, mll, mtl = _effective_thresholds(req)
    sweep = _n1_sweep(copy.deepcopy(net), ts, vlo, vhi, mll, mtl)
    net_c, found = rs.real_time_security_assessment(net, ts, vm_lower=vlo, vm_upper=vhi,
                                                    max_line_loading_pct=mll, max_trafo_loading_pct=mtl)
    if net_c.res_bus.empty or net_c.res_bus["vm_pu"].isna().all():
        raise HTTPException(status_code=503, detail=f"The power flow did not converge at {ts}"
                                                    + (" with the option applied." if applied else "."))
    found = pd.DataFrame(found) if isinstance(found, list) else found
    records = found.to_dict(orient="records") if not found.empty else []

    def in_service(table):
        return net_c[table].index[net_c[table]["in_service"].astype(bool)] if len(net_c[table]) else []

    vm = net_c.res_bus.loc[in_service("bus"), "vm_pu"].dropna()
    lines = net_c.res_line.loc[in_service("line"), "loading_percent"].dropna()
    trafos = net_c.res_trafo.loc[in_service("trafo"), "loading_percent"].dropna() if len(net_c.trafo) else pd.Series()
    margins = [m for m in ((vm.min() - vlo) if len(vm) else None, (vhi - vm.max()) if len(vm) else None)
               if m is not None]
    headroom = [h for h in ((mll - lines.max()) if len(lines) else None, (mtl - trafos.max()) if len(trafos) else None)
                if h is not None]
    units = {gm.unit_name(net_c, t, i): (float(net_c[f"res_{t}"].at[i, "p_mw"]), float(net_c[f"res_{t}"].at[i, "q_mvar"]))
             for t in ("gen", "sgen") for i in in_service(t)}
    ext_p = [float(v) for v in net_c.res_ext_grid["p_mw"].values]
    ext_q = [float(v) for v in net_c.res_ext_grid["q_mvar"].values]
    return {
        "violations": len(records), "worst": _rsa_brief({"violations": records})["worst"],
        "min_vm_pu": round(float(vm.min()), 4) if len(vm) else None,
        "min_vm_bus": _bus_display_name(net_c, int(vm.idxmin())) if len(vm) else None,
        "max_vm_pu": round(float(vm.max()), 4) if len(vm) else None,
        "max_vm_bus": _bus_display_name(net_c, int(vm.idxmax())) if len(vm) else None,
        "vm_margin_pu": round(float(min(margins)), 4) + 0.0 if margins else None,       # never "-0.0"
        "max_line_loading_pct": round(float(lines.max()), 2) if len(lines) else None,
        "max_line": _line_display_name(net_c, int(lines.idxmax())) if len(lines) else None,
        **({"max_trafo_loading_pct": round(float(trafos.max()), 2),
            "max_trafo": _trafo_display_name(net_c, int(trafos.idxmax()))} if len(trafos) else {}),
        "loading_headroom_pct": round(float(min(headroom)), 2) + 0.0 if headroom else None,
        "n1_outages_with_violations": sweep["total_outages_causing_violations"],
        "n1_outages_tested": sweep["total_outages_tested"],
        "supply_mw": round(sum(p for p, _ in units.values()) + sum(ext_p), 3),
        "load_mw": round(float(net_c.res_load["p_mw"].sum()), 3) if len(net_c.load) else 0.0,
        "import_mw": round(sum(ext_p), 3),
        # For the indicators; not shown.
        "_p": {u: p for u, (p, _) in units.items()}, "_q": {u: q for u, (_, q) in units.items()},
        "_ext": (ext_p, ext_q), "_pmax": {**pmax, **(getattr(req, "pg_max_overrides", None) or {})},
    }


def _kpi_public(state: dict | None) -> dict | None:
    return None if state is None else {k: v for k, v in state.items() if not k.startswith("_")}


def _kpi_option_cost(option, held: bool, before: dict, after: dict, sink: dict) -> float | None:
    """An option's cost at this moment, at the cost table's prices: as the
    options study prices it at its own moment; held at a later one, the change
    from this moment's schedule its power flow shows."""
    if sink.get("model") is None:
        return None
    prices, _ = _flex_prices(sink["net"], sink["model"])
    if not held:
        return round(fo.action_cost(option, prices, sink["pext0"], sink["qext0"])["total"], 2)
    exts = list(sink["model"].Ext)
    (p0, q0), (p1, q1) = before["_ext"], after["_ext"]
    change = option._replace(p=dict(after["_p"]), p0=dict(before["_p"]), q=dict(after["_q"]), q0=dict(before["_q"]),
                             pext={e: p1[i] for i, e in enumerate(exts) if i < len(p1)},
                             qext={e: q1[i] for i, e in enumerate(exts) if i < len(q1)})
    return round(fo.action_cost(change, prices, {e: p0[i] for i, e in enumerate(exts) if i < len(p0)},
                                {e: q0[i] for i, e in enumerate(exts) if i < len(q0)})["total"], 2)


def _kpi_deliverable(model, state: dict | None) -> dict | None:
    """`fo.deliverable` from a state's dispatch, rounded for the result, with
    each unit's spare capacity beside its range (what it has, against what the
    network lets it deliver). A range the solver found no dispatch for: None."""
    if model is None or state is None:
        return None
    found = fo.deliverable(model, {g: state["_p"][g] for g in model.G if g in state["_p"]})
    if found is None:
        return None
    r = lambda v: round(v, 2) if v is not None else None  # noqa: E731
    pmax, p = state["_pmax"], state["_p"]
    return {"up_mw": r(found["up_mw"]), "down_mw": r(found["down_mw"]),
            "units": {g: {"up_mw": r((u or {}).get("up_mw")), "down_mw": r((u or {}).get("down_mw")),
                          "spare_mw": r(max(float(pmax[g]) - p[g], 0.0)) if pmax.get(g) is not None else None}
                      for g, u in sorted(found["units"].items(), key=lambda kv: _natural(kv[0]))}}


_KPI_FLEX_FIELDS = ("load_scaling_factor", "load_power_factor", "slack_max_mw", "slack_q_max_mvar", "opf_vm_upper",
                    "opf_vm_lower", "opf_lambda_p", "opf_lambda_q", "pg_max_overrides", "pg_min_overrides",
                    "fixed_setpoints", "opf_min_power_factor", "opf_current_safety_margin", "hold_units",
                    "branch_limits", "n1")


def _kpi_option(request, ts: str) -> tuple:
    """`request.option` for the indicators at `ts`: (its set, the option,
    held). Refused: an option computed after an outage — the schedule it would
    be compared with has every branch in service."""
    stored, option, _req, held = _option_context(request.model_copy(update={"timestamp": ts}), later=True)
    if stored.get("outage"):
        raise HTTPException(status_code=400, detail=(
            f"option: {stored['id']}:{option.id} was computed after the outage of {stored['outage']['element']}; "
            "the indicators compare it with the schedule, every branch in service. Screen it with "
            "simulate_all_contingencies or assess it with run_rsa instead."))
    return stored, option, held


def _kpi_moment(request, ts: str) -> tuple[dict, dict]:
    """The indicators of one moment (`kpis.py`), as (row, option sets created):
    the schedule and a corrective action — `request.option` (held from its own
    moment at a later one), else the cheapest at this moment — each checked by
    AC power flow; the flexibility required and deliverable solved on the
    options' own model. Never raises: a moment that cannot be studied says why."""
    before_sets = set(app_data.get("option_sets") or {})
    try:
        return _kpi_moment_unguarded(request, ts, before_sets)
    except HTTPException as exc:
        why = str(exc.detail)
    except Exception as exc:  # noqa: BLE001 — one moment's failure is reported, not the window's
        logging.getLogger(__name__).warning("KPI moment %s failed", ts, exc_info=True)
        why = f"{type(exc).__name__}: {exc}"
    created = {sid: e for sid, e in (app_data.get("option_sets") or {}).items() if sid not in before_sets}
    return {"timestamp": ts, "status": "error", "why": why[:300]}, created


def _kpi_moment_unguarded(request, ts: str, before_sets: set) -> tuple[dict, dict]:
    limits = {k: getattr(request, k) for k in ("vm_upper_pu", "vm_lower_pu", "max_line_loading_pct",
                                               "max_trafo_loading_pct")}
    grid_req = GridRequest(timestamp=ts, data_source=request.data_source, network=request.network,
                           load_scaling_factor=request.load_scaling_factor,
                           load_power_factor=request.load_power_factor, **limits)
    chosen = _kpi_option(request, ts) if request.option else None
    # The corrective options at this moment, and the model they were solved on.
    sink: dict = {}
    token = _FLEX_MODEL_SINK.set(sink)
    try:
        study = FlexibilityRequest(timestamp=ts, data_source=request.data_source, network=request.network,
                                   options=True, **{k: getattr(request, k) for k in _KPI_FLEX_FIELDS
                                                    if getattr(request, k, None) is not None})
        flex = _run_coroutine(optimise_flexibility.__wrapped__(study))
    except HTTPException as exc:
        flex = {"status": "error", "message": str(exc.detail)[:300]}
    finally:
        _FLEX_MODEL_SINK.reset(token)
    created = {sid: e for sid, e in (app_data.get("option_sets") or {}).items() if sid not in before_sets}
    status = flex.get("status")
    offered = flex.get("options") or []
    by_id = {o["id"]: o for o in offered}
    last_resort = flex.get("set") == "last_resort"
    least = by_id.get("least_disturbance") or {}
    needs_action = last_resort or bool(least.get("n_units_called") or least.get("moved_mw"))

    row = {"timestamp": ts, "status": "ok", "options_status": status}
    pick = None
    if chosen:
        stored, option, held = chosen
        applied = (stored, option, held)
        row.update(after_is="option", after_ref=f"{stored['id']}:{option.id}", after_label=option.label, held=held,
                   option=_option_echo(stored, option, ts, held),
                   **({"held_since": stored["timestamp"]} if held else {}))
    elif status == "no_action_needed" or (status == "options" and not needs_action):
        applied = None
        row.update(after_is="schedule", after_label="the schedule (no action needed)")
    elif status == "options" and offered:
        pick = by_id.get("cheapest") or min(offered, key=lambda o: o.get("cost_eur_per_h") or 0.0)
        stored, option = _resolve_option(pick["ref"])
        applied = (stored, option, False)
        row.update(after_is="last_resort" if last_resort else "cheapest", after_ref=pick["ref"],
                   after_label=pick["label"], held=False)
    else:
        applied = None
        row.update(after_is="none", why=flex.get("message") or f"the options study ended {status}")

    before = _kpi_state(ts, grid_req)
    after = before if row["after_is"] == "schedule" else _kpi_state(ts, grid_req, applied) if applied else None
    model = None if sink.get("last_resort") else sink.get("model")

    # Flexibility: what the moment requires, what the action activates, how far the units can go.
    required = (0.0 if status == "no_action_needed" else
                fo.least_moved_mw(model) if model is not None and status == "options" else None)
    moved = None
    if after is not None:
        moved = sum(abs(after["_p"][u] - p) for u, p in before["_p"].items()
                    if u in after["_p"] and abs(after["_p"][u] - p) >= kp.NOISE_MW)
        moved += max(before["load_mw"] - after["load_mw"], 0.0)       # loads the action reduces
    deliver_after = _kpi_deliverable(model, after)
    deliver_before = deliver_after if row["after_is"] == "schedule" else (
        _kpi_deliverable(model, before) if status == "no_action_needed" else None)
    k1 = {"schedule": kp.target_demand_flexibility(before["_p"], before["_pmax"], before["supply_mw"]),
          "after": kp.target_demand_flexibility(after["_p"], after["_pmax"], after["supply_mw"]) if after else None}
    k2 = kp.flexibility_utilisation(required, moved, violations=before["violations"])
    k3 = kp.prevented_violation_ratio(before["violations"], after["violations"] if after else None)

    # Costs: the action's, the cheapest at this moment, and N-1 security above it.
    cheapest = (by_id["cheapest"]["cost_eur_per_h"] if "cheapest" in by_id else
                0.0 if status == "no_action_needed" else None)
    cost = (0.0 if row["after_is"] == "schedule" else pick["cost_eur_per_h"] if pick else
            _kpi_option_cost(chosen[1], chosen[2], before, after, sink) if chosen and after else None)
    n1_costs = {}
    for mode in (("preventive", "corrective") if request.n1 == "both" else (request.n1,) if request.n1 else ()):
        secure = by_id.get(f"n1_{mode}")
        if secure is not None and cheapest is not None:
            n1_costs[mode] = round(secure["cost_eur_per_h"] - cheapest, 2)
        elif secure is None:
            why = next((n["reason"] for n in flex.get("not_offered") or [] if n.get("id") == f"n1_{mode}"), None)
            n1_costs[mode] = None
            row.setdefault("n1_not_offered", {})[mode] = why or "not found"
    a = after or {}
    values = {
        "violations": (before["violations"], a.get("violations")),
        "vm_margin_pu": (before["vm_margin_pu"], a.get("vm_margin_pu")),
        "loading_headroom_pct": (before["loading_headroom_pct"], a.get("loading_headroom_pct")),
        "n1_outages_with_violations": (before["n1_outages_with_violations"], a.get("n1_outages_with_violations")),
        "kpi_3_prevented_violation_ratio_pct": (None, k3["pct"]),
        "kpi_1_target_demand_flex_pct": (k1["schedule"]["pct"], (k1["after"] or {}).get("pct")),
        "spare_up_mw": (k1["schedule"]["spare_mw"], (k1["after"] or {}).get("spare_mw")),
        "deliverable_up_mw": ((deliver_before or {}).get("up_mw"), (deliver_after or {}).get("up_mw")),
        "deliverable_down_mw": ((deliver_before or {}).get("down_mw"), (deliver_after or {}).get("down_mw")),
        "required_mw": (None, round(required, 3) if required is not None else None),
        "moved_mw": (0.0, round(moved, 3) if moved is not None else None),
        "kpi_2_flex_utilization_pct": (None, k2["pct"]),
        "cost_eur_per_h": (0.0, cost),
    }
    if request.n1:
        known = [c for c in n1_costs.values() if c is not None]
        values["n1_security_eur_per_h"] = (None, min(known) if known else None)
    row.update(
        schedule=_kpi_public(before), after=_kpi_public(after) if after is not before else _kpi_public(before),
        indicators=kp.indicator_rows(values),
        kpi_details={"kpi_1": k1, "kpi_2": k2, "kpi_3": k3},
        deliverable={"with_action": deliver_after, "schedule": deliver_before,
                     **({"note": "the units the operator holds are not among them"} if request.hold_units else {})},
        costs={"action_eur_per_h": cost, "cheapest_eur_per_h": cheapest,
               **({"n1_security_above_cheapest_eur_per_h": n1_costs} if request.n1 else {})},
    )
    return row, created


@app.post("/api/kpi/evaluate")
@_off_event_loop
async def evaluate_kpis(request: KPIRequest):
    """The key performance indicators at one moment (`kpis.py`): the schedule
    against a corrective action — the cheapest at that moment, or `option`
    (held from its own moment when applied later) — each checked by AC power
    flow. The three of the project notebook (target demand flexibility,
    flexibility utilisation, prevented violation ratio), N-0 and N-1 security
    margins, the flexibility the units can deliver within every limit, the
    flexibility required, and costs (`n1`: of N-1 security too)."""
    if _db_for("full", request) is None:
        raise HTTPException(status_code=503, detail="Admittance database not loaded.")
    ts = _resolve_tick(request.data_source, request.timestamp)
    if request.option:                  # refused with the reason before anything runs (another moment, network…)
        _kpi_option(request, ts)
    started = time.time()
    row, _created = _kpi_moment(request, ts)
    if row.get("status") == "error":
        raise HTTPException(status_code=503, detail=f"No indicators at {ts}: {row.get('why')}")
    return {**row, "mode": "kpis", "message": kp.moment_message(row), "metrics": kp.flat_metrics(row["indicators"]),
            "computed_in_s": round(time.time() - started, 1), "data_source": _dataset_label(request)}


@app.post("/api/kpi/over_time")
@_off_event_loop
async def kpis_over_time(request: KPIOverTimeRequest):
    """The indicators at each moment of a window, as `/api/kpi/evaluate` gives
    them, and over the window: each indicator's range and worst moment, the
    cost of the actions and the MWh moved and required (each moment weighted by
    half the time to its neighbours). `option` is held from its moment. The
    moments run in parallel where the platform allows; `progress_id` lets the
    caller follow them (GET /api/progress/{id})."""
    if _db_for("full", request) is None:
        raise HTTPException(status_code=503, detail="Admittance database not loaded.")
    ticks = _window(request)
    if request.option:                               # an option from after the window's start: refused now
        _kpi_option(request, ticks[0])
    started = time.time()
    rows, workers = _run_moments(request, ticks, request.progress_id, _kpi_moment)
    weights = _weights(ticks)
    summary = kp.window_summary(rows, weights)
    return {"timestamp": ticks[0], "mode": "kpis_over_time", **kp.compact_moments(rows),
            "hours_each": [round(h, 3) for h in weights], "summary": summary,
            "message": kp.window_message(ticks, summary),
            **({"option": request.option} if request.option else {}), **({"n1": request.n1} if request.n1 else {}),
            "computed_in": {"seconds": round(time.time() - started, 1), "workers": workers},
            "data_source": _dataset_label(request)}

EDDK_VALUES_URL = "https://admin.energydata.dk/api/v1/datastreams/values"


# -------------------------------------------------------------------
# Transformer datastream IDs this endpoint fetches.
#
# A token is licensed for a specific set of datastreams, and an id outside
# that set returns 403 rather than an empty result — an earlier, larger set
# stopped working for exactly that reason. Only a few are fetched, which keeps
# the resulting chart readable; extend the list once the map documents
# metadata for the additional datastreams.
#
# Read from the datastream map rather than written here: real ids identify
# real measurement points on a real utility's network. See backend/README.md,
# "The datastream map".
# -------------------------------------------------------------------
EDDK_PUBLIC_IDS = eddk_pipe.get_public_ids()


def _resolve_eddk_token() -> tuple[str | None, str]:
    """Resolve the EDDK token from any supported source.

    Lookup order (deliberately *config.json first*):
      1. ``config.json`` at the project root or next to the Backend
         folder, key ``EDDK_token`` .
      2. ``EDDK_API_TOKEN`` environment variable (``.env``) — fallback
         for users who manage their own token.

    Returns
    tuple[str | None, str]
        ``(token, source)``. ``source`` is ``"config.json"``,
        ``".env"``, or ``"none"`` for diagnostics. ``token`` is the
        first non-empty value encountered, or ``None``.

    Looked up at request time, not import time, so the user can swap
    files without restarting uvicorn.
    """
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    cfg_candidates = [
        os.path.abspath(os.path.join(backend_dir, "..", "config.json")),
        os.path.join(backend_dir, "config.json"),
    ]
    import json as _json
    for path in cfg_candidates:
        if os.path.isfile(path):
            try:
                with open(path, "r") as f:
                    cfg = _json.load(f)
                tok = cfg.get("EDDK_token") or cfg.get("EDDK_API_TOKEN")
                if tok:
                    return tok, "config.json"
            except Exception:
                continue

    env_token = os.getenv("EDDK_API_TOKEN")
    if env_token:
        return env_token, ".env"

    return None, "none"


def _eddk_preflight(token: str, probe_ids: list[int], start: str, end: str) -> dict | None:
    """Tiny diagnostic probe so we can surface real EDDK errors.

    ``pipeline_functions.fetch_timespan_values`` silently returns ``[]``
    on any HTTP failure, which leaves the UI showing a blank chart with
    no hint as to *why*. This helper sends the same request shape with
    a minimal ID batch and inspects the HTTP status ourselves.

    Returns
    -------
    None
        If the probe succeeded (HTTP 200). Caller should proceed with
        the real fetch.
    dict
        ``{"status": "error", "message": ..., "http_status": ...}`` if the
        probe failed. Caller should short-circuit and return this to the UI.
    """
    try:
        r = requests.get(
            EDDK_VALUES_URL,
            headers={"Accept": "application/json", "Authorization": f"Bearer {token}"},
            params={"ids": ",".join(map(str, probe_ids[:3])), "from": start, "to": end},
            timeout=15,
        )
    except requests.exceptions.Timeout:
        return {"status": "error", "message": "EDDK timed out after 15s.", "http_status": None}
    except Exception as e:
        return {"status": "error", "message": f"EDDK network error: {e}", "http_status": None}

    if r.status_code == 200:
        return None  # preflight OK, proceed with real fetch

    # Try to surface the server's error payload so the user sees
    # "Token not authorized to view listed datastream IDs" etc.
    detail = r.text.strip()[:300] if r.text else f"HTTP {r.status_code}"
    if r.status_code == 401:
        msg = ("EDDK rejected the token (401 Unauthorized). Check EDDK_API_TOKEN in "
               ".env or EDDK_token in config.json — the token may be expired or wrong.")
    elif r.status_code == 403:
        msg = (
            "EDDK 403 — token authenticated but lacks license for these "
            "the configured transformer datastreams."
            f"Server said: {detail}"
        )
    elif r.status_code == 404:
        msg = f"EDDK 404 — the datastream IDs do not exist. Server said: {detail}"
    else:
        msg = f"EDDK HTTP {r.status_code}. Server said: {detail}"

    return {"status": "error", "message": msg, "http_status": r.status_code}


@app.post("/api/eddk/fetch")
@_off_event_loop
async def fetch_eddk_data(request: FetchDataRequest):
    """Pull transformer time-series from the EDDK data space.

    Pipeline
    --------
    1. Resolve the API token via :func:`_resolve_eddk_token` —
       ``config.json`` first, ``.env`` as fallback.
    2. Build ISO timespan via ``pipeline_functions.define_timespan``.
    3. **Preflight probe**: 3-ID HTTP call so we can surface the real
       EDDK status (401 / 403 / etc.) instead of a silent empty chart
       — necessary because the engine helper swallows all HTTP failures
       into ``[]``.
    4. Real fetch via
    ``pipeline_functions.fetch_timespan_values_transformer_p_c``.
       Returns ``{datastream_id, timestamp, value, substation, parameter}``
       per row, decorated with metadata from the engine.
    5. **Post-process labelling**: when the engine's metadata lookup
       comes back ``"Unknown"`` (it does not yet carry entries for every
       fetched datastream), substitute ``f"ID {datastream_id}"`` so the
       frontend's ``groupby('substation')`` gives one line per ID
       rather than collapsing everything onto a single "Unknown" line.

    Response shape
    --------------
    Success: ``{"status": "success", "data": [...], "total_ids": N,
    "token_source": "config.json" | ".env"}``.
    Failure: ``{"status": "error", "message": "...", "http_status": 403}``
    (HTTP 200 with error body so the frontend can render a clean alert
    rather than a generic 500 blob).
    """
    token, token_source = _resolve_eddk_token()
    if not token:
        raise HTTPException(
            status_code=500,
            detail=("EDDK token missing. Drop a config.json with key "
                    "'EDDK_token' at the project root, or set EDDK_API_TOKEN "
                    "in .env."),
        )

    try:
        start, end = eddk_pipe.define_timespan(request.start_date, request.end_date)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Bad date format (expected YYYY-MM-DD): {e}")

    ids = list(EDDK_PUBLIC_IDS)

    preflight = _eddk_preflight(token, ids, start, end)
    if preflight is not None:
        preflight["token_source"] = token_source
        return preflight

    try:
        data = eddk_pipe.fetch_timespan_values_transformer_p_c(token, ids, start, end)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"EDDK fetch crashed: {e}")

    if not data:
        return {
            "status": "error",
            "message": ("Preflight passed but EDDK returned zero rows. "
                        "Verify the date range overlaps the dataset's coverage "
                        "(the new datastreams have data from 2025-02-01 onwards)."),
            "http_status": 200,
            "token_source": token_source,
        }

    # Replace engine's "Unknown" label with the datastream ID or a known substation name.
    id_to_substation = eddk_pipe.get_public_id_labels()
    for row in data:
        ds_id = row.get("datastream_id")
        if ds_id in id_to_substation:
            row["substation"] = id_to_substation[ds_id]
        elif row.get("substation") in (None, "Unknown", ""):
            row["substation"] = f"ID {ds_id}"

    return {
        "status": "success",
        "data": data,
        "total_ids": len(ids),
        "token_source": token_source,
    }


@app.post("/api/eddk/push")
@_off_event_loop
async def push_eddk_data():
    """Placeholder for publishing simulation results back to EDDK.

    The real MQTT / REST upload is not wired up. It used to answer "successfully
    pushed" unconditionally — a report of something that did not happen.
    """
    return {"status": "not_implemented",
            "message": "Publishing to the EDDK Data Space is not implemented yet; nothing was sent."}


class _NoOption(BaseModel):
    """For a study that does not apply a corrective option: refused, not ignored."""

    @field_validator("option", check_fields=False)
    @classmethod
    def _no_option(cls, value):
        if value:
            raise ValueError("option is not applied by this study; run it on the schedule, or use the N-1 "
                             "screen, the assessment or a single outage with the option.")
        return value


class AttributionRequest(_NoOption, GridRequest):
    """Request body for ``POST /api/rsa/attribution``.

    Attributes
    top_n_sources : int
        Cap on how many injections are perturbed, largest first. Each source
        costs two power flows, so this bounds runtime on large networks.
    top_n_drivers : int
        How many ranked drivers to return per violated element.
    delta_mw / delta_mvar : float
        Finite-difference step sizes. Small enough that the linearisation
        holds, large enough to stay clear of the power flow's tolerance.
    """
    top_n_sources: int = 20
    top_n_drivers: int = 5
    delta_mw: float = 0.1
    delta_mvar: float = 0.1


@app.post("/api/rsa/attribution")
@_off_event_loop
async def violation_attribution(request: AttributionRequest):
    """Rank the injections driving each violated element at one operating point.

    The security engines report *which* elements violate. This reports *what is
    driving them*, by measuring the sensitivity of each violated quantity to each
    injection on the same validated power flow — perturb, re-solve, measure.

    Returns per-violation driver rankings with the movement each source would
    need to clear the violation. Percentage contribution shares are deliberately
    not reported: they require choosing a baseline, and different baselines give
    different answers.

    ``app_data["current_index"]`` is **never mutated** by this endpoint.
    """
    import attribution_engine as attr

    (request.vm_lower_pu, request.vm_upper_pu,
     request.max_line_loading_pct, request.max_trafo_loading_pct) = _effective_thresholds(request)
    ts = _resolve_tick(request.data_source, request.timestamp)

    meas = prepare_measurement_df(_lookup_measurement_df(ts, request.data_source))
    net_copy = copy.deepcopy(_net_for(request))
    net_copy, _ = _assign_tick(net_copy, meas, ts, _dataset_of(request))
    _scale_loads(net_copy, request.load_scaling_factor)
    if request.sgen_scaling_factor != 1.0:
        _scale_renewables(net_copy, request.sgen_scaling_factor)

    result = attr.attribute_violations(
        net_copy,
        timestamp=str(ts),
        vm_lower=request.vm_lower_pu,
        vm_upper=request.vm_upper_pu,
        max_line_loading_pct=request.max_line_loading_pct,
        max_trafo_loading_pct=request.max_trafo_loading_pct,
        delta_mw=request.delta_mw,
        delta_mvar=request.delta_mvar,
        top_n_sources=request.top_n_sources,
        top_n_drivers=request.top_n_drivers,
    )
    result["data_source"] = _dataset_label(request)
    result["thresholds_used"] = {
        "vm_lower_pu": request.vm_lower_pu,
        "vm_upper_pu": request.vm_upper_pu,
        "max_line_loading_pct": request.max_line_loading_pct,
        "max_trafo_loading_pct": request.max_trafo_loading_pct,
    }
    return result


# ---------------------------------------------------------------------------
# Investigation: why something in the grid is what it is (investigation.py).
# The attribution says what moves an element now; this says what changed since
# a state where it was fine, and how much of the change is each cause — for
# one element, for the whole grid, after an outage, or over a window.
# ---------------------------------------------------------------------------

# The automatic reference is searched for up to a week of 15-minute ticks each
# way; each tick costs one power flow, and the nearest one is usually close.
_REFERENCE_SEARCH_TICKS = 672
# A "comfortable" reference: this far inside the limits.
_COMFORT_PU, _COMFORT_PCT = 0.01, 10.0
# A reference this close to the limit explains only the last push over it.
_NEAR_LIMIT_PU, _NEAR_LIMIT_PCT = 0.005, 5.0
_REFERENCE_MODES = ("within_limits", "comfortable", "previous_day")
_GRID = {"all", "grid", "the grid", "network", "system", "everything"}
_INVESTIGATION_METHOD = (
    "Every combination of the factors, each at its value now or in the reference state, was solved by "
    "AC power flow. A factor's share is its Shapley value — its average effect over every order in which "
    "the changes could have happened — so the shares add up to the change, interactions included.")


class InvestigateRequest(_NoOption, GridRequest):
    """Request body for ``POST /api/investigate``.

    element : str | None
        The bus, line or transformer, named as other results name it, or "all"
        for the whole grid (the number of elements outside their limits).
        Omitted: the only element outside its limits at that moment (several:
        the result lists them and the caller asks which); over a window, the grid.
    element_type : str | None
        "bus", "line" or "trafo", when the name alone is ambiguous.
    reference_timestamp / reference_data_source / reference_network : str | None
        The state compared with: another moment, the other dataset at the same
        moment, another network (the base, a proposal) at the same moment, or a
        mix. All omitted: chosen by `reference_mode`.
    reference_mode : str | None
        "within_limits" (default): the nearest earlier moment within limits.
        "comfortable": the nearest earlier moment well inside them (0.01 p.u.,
        10 points of loading), to see why it got close at all. "previous_day":
        the same moment a day earlier.
    outage : str | None
        A line or transformer out of service in both states: why this outage is
        critical now (and was not then).
    reference_outage : str | None
        Another outage in the reference state ("none": the intact network):
        why this outage is worse than that one.
    start_timestamp / end_timestamp : str | None
        Investigate a window instead of a moment (prefixes, inclusive).
    reference_start_timestamp / reference_end_timestamp : str | None
        The window compared with; omitted, the window of the same length just before.
    levers : bool
        Add what to move now to clear the violation (the sensitivity attribution).
    hypotheses : list[dict] | None
        The caller's own factors, each {"name", "elements"} (at most five): a
        bus name covers the demand at it, a unit its output and set-point, a
        branch (name or tag, "L38") its state, "external grid" its voltage,
        "demand" / "units" all of them. Everything else that changed is one more
        factor, "other changes". The shares and verdicts are measured the same way.
    classical : list[str] | None
        Classical views beside the exact shares, when the caller wants them:
        "linear" (each factor estimated from sensitivities; LODF for a branch
        out), "tracing" (who feeds and who draws an investigated branch's flow).
    """
    element: str | None = None
    element_type: str | None = None
    reference_timestamp: str | None = None
    reference_data_source: str | None = None
    reference_network: str | None = None
    reference_mode: str | None = None
    classical: list[str] | None = None
    # Repeat the decomposition against the other references and say whether
    # the main cause holds. None: when the reference was chosen automatically.
    check_references: bool | None = None
    # Every episode of the window (by default the whole dataset) outside the
    # limits, each investigated, and their main causes gathered.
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
            return None                                   # [] or blanks: the standard grouping
        if len(given) > inv.MAX_HYPOTHESES:
            raise ValueError(f"at most {inv.MAX_HYPOTHESES} hypotheses (each is one factor; the rest of the "
                             "changes form one more).")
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

    @field_validator("element", "element_type", "reference_timestamp", "reference_data_source",
                     "reference_network", "reference_mode", "outage", "reference_outage", "start_timestamp",
                     "end_timestamp", "reference_start_timestamp", "reference_end_timestamp")
    @classmethod
    def _blank_is_not_given(cls, value):
        # A model filling every optional field sends "" for the ones it means to leave out.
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


def _outside_limits(net, limits: dict) -> list[dict]:
    """Every element of a solved network outside its limits, named as the
    assessment names it."""
    out = []
    for idx in net.bus.index:
        if not bool(net.bus.at[idx, "in_service"]):
            continue
        value = inv.measure(net, "bus", int(idx))
        if value is not None and not inv.within(value, "bus", limits):
            out.append({"element": _bus_display_name(net, int(idx)), "element_type": "bus", "index": int(idx),
                        "value": round(value, 5)})
    for etype in ("line", "trafo"):
        for idx in net[etype].index:
            if not bool(net[etype].at[idx, "in_service"]):
                continue
            value = inv.measure(net, etype, int(idx))
            if value is not None and not inv.within(value, etype, limits):
                out.append({"element": _DISPLAY_NAMES[etype](net, int(idx)), "element_type": etype,
                            "index": int(idx), "value": round(value, 3)})
    return out


def _investigated_element(net, name: str, etype: str | None, kinds=("bus", "line", "trafo")) -> tuple[str, int, str]:
    """(type, index, display name) of the element named, among `kinds` (or the
    type given) — by any name it answers to (`resolve.find`)."""
    kinds = [etype.strip().lower()] if etype else list(kinds)
    if any(k not in _DISPLAY_NAMES for k in kinds):
        raise HTTPException(status_code=400, detail=f"element_type must be 'bus', 'line' or 'trafo', not {etype!r}.")
    try:
        found = rv.find(net, name, tuple(kinds))
    except rv.ResolveError as exc:
        raise _resolution_http(exc) from None
    return found.etype, found.idx, found.label


def _element_buses(net, etype: str, idx: int) -> set[int]:
    if etype == "bus":
        return {idx}
    a, b = ("from_bus", "to_bus") if etype == "line" else ("hv_bus", "lv_bus")
    return {int(net[etype].at[idx, a]), int(net[etype].at[idx, b])}


def _limit_of(etype: str, value: float, limits: dict) -> tuple[float, str]:
    """The limit a value is judged against, and how it stands."""
    if etype == "bus":
        lo, hi = limits["vm_lower_pu"], limits["vm_upper_pu"]
        if value < lo - rs.FLOAT_TOL:
            return lo, "undervoltage"
        if value > hi + rs.FLOAT_TOL:
            return hi, "overvoltage"
        return (lo if value - lo < hi - value else hi), "within"
    limit = limits["max_line_loading_pct" if etype == "line" else "max_trafo_loading_pct"]
    return limit, ("overload" if value > limit + rs.FLOAT_TOL else "within")


def _margin(etype: str, value: float, limits: dict) -> float:
    """Distance to the nearest limit: positive inside, negative outside."""
    if etype == "bus":
        return min(value - limits["vm_lower_pu"], limits["vm_upper_pu"] - value)
    return limits["max_line_loading_pct" if etype == "line" else "max_trafo_loading_pct"] - value


def _comfortable(etype: str, value: float, limits: dict, margin_now: float) -> bool:
    """Well inside the limits — 0.01 p.u. or 10 points of loading, and at least
    twice the margin it has now — a reference that shows why it got close at
    all. Observed live: an element 0.015 p.u. inside its band met a fixed
    0.01 p.u. itself, and the "comfortable" reference came 15 minutes earlier."""
    floor = _COMFORT_PU if etype == "bus" else _COMFORT_PCT
    return _margin(etype, value, limits) >= max(floor, 2 * margin_now)


def _state_label(ts: str, request, outage: str | None = None) -> str:
    """A state as an operator would name it: its moment, dataset, network and outage."""
    label = "the nominal point" if ts == nom.NOMINAL else str(ts)[:16]
    if _dataset_label(request) == "forecasts":
        label += " (forecast)"
    if _network_name(request) != BASE_NETWORK:
        label += f" on proposal {_network_name(request)}"
    if outage:
        label += f" after losing {outage}"
    return label


def _outage_of(net, spec: str | None) -> tuple[str, int, str] | None:
    """(type, index, name) of the line or transformer an outage names; None for
    none (or "none": the intact network)."""
    if not spec or spec.strip().lower() in ("none", "intact", "no outage"):
        return None
    return _investigated_element(net, spec, None, kinds=("line", "trafo"))


def _with_outage(net, outage: tuple[str, int, str] | None):
    if outage is not None:
        net[outage[0]].at[outage[1], "in_service"] = False
    return net


def _state_net(ts: str, request, outage):
    """A study's network at one moment, with the outage applied."""
    net, _ = _prepared_net(ts, request)
    return _with_outage(net, outage)


def _reference_request(request: InvestigateRequest, ts: str):
    """The request of the state compared with, and why it is that one; None
    when what was given names the state investigated itself (a model filling
    every field with the current moment, dataset and network), which leaves the
    reference to the automatic search."""
    source = request.reference_data_source or request.data_source
    network = request.reference_network or request.network
    ref_ts = _resolve_tick(source, request.reference_timestamp) if request.reference_timestamp else ts
    ref = request.model_copy(update={"data_source": source, "network": network, "timestamp": ref_ts})
    same = [ref_ts == ts, _dataset_label(ref) == _dataset_label(request),
            _network_name(ref) == _network_name(request), request.reference_outage is None]
    if all(same):
        return None
    why = []
    if not same[0]:
        why.append("the moment asked for")
    if not same[1]:
        why.append(f"the {_dataset_label(ref)}" + (" for the same moment" if same[0] else ""))
    if not same[2]:
        other = "the base network" if _network_name(ref) == BASE_NETWORK else f"proposal {_network_name(ref)}"
        why.append(other + (" at the same moment" if same[0] else ""))
    if not same[3]:
        why.append("the intact network" if request.reference_outage.lower() in ("none", "intact", "no outage")
                   else f"the outage of {request.reference_outage}")
    return ref, ref_ts, ", ".join(why)


def _search_reference(request, ts: str, target, outage, accept, earlier_only: bool = False):
    """(moment, direction, first moment outside) of the nearest moment whose
    value `accept` takes, earlier first; None if none within the search."""
    timestamps, _dataset, label = _resolve_dataset(request.data_source)
    if label == nom.NOMINAL or ts not in timestamps:
        return None
    pos = timestamps.index(ts)
    n = _REFERENCE_SEARCH_TICKS
    sides = [("earlier", range(pos - 1, max(-1, pos - 1 - n), -1))]
    if not earlier_only:
        sides.append(("later", range(pos + 1, min(len(timestamps), pos + 1 + n))))
    for direction, ticks in sides:
        edge = ts
        for i in ticks:
            net = _state_net(timestamps[i], request, outage)
            value = target.metric(net) if inv._solve(net) else None
            if value is not None and accept(value):
                return timestamps[i], direction, (edge if direction == "earlier" else None)
            edge = timestamps[i]
    return None


def _injection_series(request) -> tuple[list, dict]:
    """Every load's and unit's active power at every moment of the request's
    dataset, as the moments assign them (no load scaling), cached per dataset
    and network: the history a measured change is judged against."""
    timestamps, dataset, label = _resolve_dataset(request.data_source)
    key = (label, _network_name(request), id(dataset), len(timestamps),
           timestamps[0] if timestamps else None, timestamps[-1] if timestamps else None,
           getattr(_study, "load_pf", None))
    cache = app_data.setdefault("_injection_series", {})
    if key not in cache:
        cache.clear()
        series: dict[tuple, list] = {}
        # One copy, given each moment's values in turn: a deep copy per moment
        # cost most of the time (a week took 8 s; this takes about 2).
        net = copy.deepcopy(_net_for(request))
        for ts in timestamps:
            meas = prepare_measurement_df(_lookup_measurement_df(ts, request.data_source))
            net, _ = _assign_tick(net, meas, ts, dataset)
            for table in ("load", "sgen", "gen"):
                tbl = net[table]
                for idx in tbl.index:
                    on = bool(tbl.at[idx, "in_service"])
                    series.setdefault((table, int(idx)), []).append(float(tbl.at[idx, "p_mw"]) if on else 0.0)
        cache[key] = (list(timestamps), {k: np.asarray(v) for k, v in series.items()})
    return cache[key]


def _data_inspector(request, ref_request, ts: str, ref_ts: str):
    """The plausibility check for an investigation comparing two moments of the
    same data and network; None for any other comparison (a proposal, the other
    dataset), whose changes are not measurements that could be wrong."""
    import plausibility

    if (_dataset_label(ref_request) != _dataset_label(request) or _network_name(ref_request) != _network_name(request)
            or ts == ref_ts or ts == nom.NOMINAL):
        return None
    timestamps, series = _injection_series(request)
    if ts not in timestamps or ref_ts not in timestamps:
        return None
    i_cur, i_ref = timestamps.index(ts), timestamps.index(ref_ts)
    res_min = None
    if len(timestamps) >= 2:
        try:
            dts = pd.to_datetime(timestamps[:min(24, len(timestamps))])
            diffs = np.diff(dts.asi8) / 60e9
            pos = diffs[diffs > 0]
            if len(pos):
                res_min = float(np.median(pos))
        except Exception:  # noqa: BLE001
            res_min = None

    def inspect(table: str, idx: int) -> dict | None:
        values = series.get((table, int(idx)))
        return None if values is None else plausibility.check(values, i_ref, i_cur, resolution_min=res_min)
    return inspect


def _reference_robustness(request, ts: str, cur_net, target, outage, used: str, accept_for, main_row: dict) -> dict:
    """The decomposition again against the other references (within limits, well
    inside them, the day before), and whether its main cause holds — compared by
    kind, since the same demand groups differently against another moment.
    Shapley shares depend on the reference; this says how much."""
    timestamps, _dataset, _label = _resolve_dataset(request.data_source)
    checked = [{"mode": used, "main_cause": main_row.get("factor"), "kind": inv.cause_kind(main_row),
                "share_pct": main_row.get("share_pct"), "used": True}]
    for mode in _REFERENCE_MODES:
        if mode == used:
            continue
        if mode == "previous_day":
            day = (pd.Timestamp(ts) - pd.Timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
            ref_ts = day if day in timestamps else None
        else:
            accept = accept_for(mode)
            found = _search_reference(request, ts, target, outage, accept, earlier_only=True) if accept else None
            ref_ts = found[0] if found else None
        if ref_ts is None:
            checked.append({"mode": mode, "available": False})
            continue
        dec = inv.decompose(_state_net(ref_ts, request, outage), cur_net, target, hypotheses=request.hypotheses,
                            drill=False)
        row = next((f for f in dec.get("factors") or [] if f["factor"] == dec.get("main_cause")), None)
        checked.append({"mode": mode, "timestamp": ref_ts, "status": dec["status"],
                        "main_cause": row.get("factor") if row else None, "kind": inv.cause_kind(row),
                        "share_pct": row.get("share_pct") if row else None})
    kinds = {c["kind"] for c in checked if c.get("available", True) and c.get("status", "explained") == "explained"}
    compared = [c for c in checked if c.get("available", True)]
    holds = len(compared) > 1 and len(kinds) == 1 and None not in kinds
    word = {"within_limits": "the last moment within limits", "comfortable": "a moment well inside the limits",
            "previous_day": "the day before", "asked": "the reference asked for"}
    shown = "; ".join(f"{word[c['mode']]} {c['share_pct']:.0f} %" for c in compared if c.get("share_pct") is not None)
    if len(compared) < 2:
        message = "No other reference was available to check the main cause against."
    elif holds:
        message = f"The main cause is {next(iter(kinds))} against every reference checked ({shown})."
    else:
        message = ("The main cause depends on the reference: " + "; ".join(
            f"{word[c['mode']]}: {c.get('main_cause') or 'none'}" for c in compared) + ".")
    return {"holds": holds if len(compared) > 1 else None, "checked": checked, "message": message}


def _levers(cur_net, ts: str, etype: str, idx: int, limits: dict) -> dict:
    """What to move now to clear the violation: the sensitivity attribution's
    controllable drivers for this element."""
    import attribution_engine as attr

    found = attr.attribute_violations(
        copy.deepcopy(cur_net), timestamp=str(ts), vm_lower=limits["vm_lower_pu"], vm_upper=limits["vm_upper_pu"],
        max_line_loading_pct=limits["max_line_loading_pct"], max_trafo_loading_pct=limits["max_trafo_loading_pct"])
    entry = next((v for v in found.get("violations") or [] if v["kind"] == etype and v["index"] == idx), None)
    note = ("What to move now, from the sensitivities at this moment (as compute_violation_attribution). "
            "What changed since the reference is not necessarily what to move.")
    if entry is None:
        return {"drivers": [], "note": "The sensitivity attribution found no lever for this element."}
    out = {"drivers": [d for d in entry.get("drivers") or [] if d.get("controllable")][:3],
           "recommended_action": entry.get("recommended_action"), "note": note}
    if entry.get("setpoint_levers"):
        out["setpoint_levers"] = entry["setpoint_levers"]
    if entry.get("voltage_controlled_by"):
        out["voltage_controlled_by"] = entry["voltage_controlled_by"]
        out["explanation"] = entry.get("explanation")
    return out


@app.post("/api/investigate")
@_off_event_loop
async def investigate(request: InvestigateRequest):
    """Why something in the grid is what it is.

    The value now — an element's voltage or loading, or the number of elements
    outside their limits — is compared with a reference state (by default the
    nearest earlier moment at which it was fine), and the change is divided
    among the differences between the two states that caused it
    (investigation.py): exact Shapley values over at most six factors, each
    share from AC power flows, with a verdict per factor (cause, contributes,
    ruled out, counteracts) and the pairs that amplify or dampen each other.
    The levers to act on now are added from the sensitivity attribution.

    With `outage`, both states have that line or transformer out: why the
    outage is critical now. With `start_timestamp`, a window is compared with
    another (`_investigate_window`).

    A symptom that is not there is said, not explained: one within its limits
    with no reference given returns `no_symptom`. Several elements outside
    their limits and none named returns `choose`.

    Nothing is stored and `app_data["current_index"]` is never moved.
    """
    started = time.time()
    if request.recurring:
        return _investigate_recurring(request, started)
    if request.start_timestamp or request.end_timestamp:
        request = _one_moment_window(request)
        if request.start_timestamp:
            return _investigate_window(request, started)
    limits = _thresholds_used(request)
    ts = _resolve_tick(request.data_source, request.timestamp)
    cur_net, _ = _prepared_net(ts, request)
    outage = _outage_of(cur_net, request.outage)
    _with_outage(cur_net, outage)
    outage_name = outage[2] if outage else None
    solved = copy.deepcopy(cur_net)
    if not inv._solve(solved):
        raise HTTPException(status_code=503, detail=f"The power flow does not converge at {ts}"
                                                    + (f" after losing {outage_name}" if outage else "")
                                                    + ", so there is no state to investigate.")
    label_now = _state_label(ts, request, outage_name)
    base = {"timestamp": ts, "data_source": _dataset_label(request), "thresholds_used": limits,
            **({"outage": outage_name} if outage else {})}

    whole = bool(request.element) and request.element.strip().lower() in _GRID
    narrowed = None
    if whole:
        outside_now = _outside_limits(solved, limits)
        if len(outside_now) == 1:
            # One element outside its limits: the grid's 0 → 1 is that element's
            # problem, and its own voltage or loading divides the causes far more
            # finely than a count of one (observed live: "demand 100 %").
            whole, narrowed = False, outside_now[0]["element"]
    if narrowed:
        etype, idx, name = _investigated_element(solved, narrowed, None)
    elif request.element and not whole:
        etype, idx, name = _investigated_element(solved, request.element, request.element_type)
    elif not whole:
        outside = _outside_limits(solved, limits)
        if not outside:
            return {**base, "status": "no_symptom", "violations": [],
                    "message": f"No element is outside its limits at {label_now}, so there is nothing wrong to "
                               "investigate. To explain a change, name the element and a reference moment."}
        if len(outside) > 1:
            return {**base, "status": "choose", "violations": outside,
                    "message": f"{len(outside)} elements are outside their limits at {label_now}. Ask the operator "
                               "which one to investigate — or investigate the grid as a whole (element 'all')."}
        etype, idx, name = outside[0]["element_type"], outside[0]["index"], outside[0]["element"]

    if whole:
        etype, idx, name = "grid", None, "the grid"
        target = inv.violations_target(limits)
        value = target.metric(solved)
        symptom = {"timestamp": ts, "data_source": _dataset_label(request), "network": _network_name(request),
                   "value": value, "limit": 0, "violated": value > 0, "kind": "insecure" if value else "secure",
                   "label": label_now, "elements": [v["element"] for v in _outside_limits(solved, limits)]}
        accept = target.within
    else:
        target = inv.element_target(etype, idx, name, _element_buses(cur_net, etype, idx), limits)
        value = inv.measure(solved, etype, idx)
        if value is None:
            raise HTTPException(status_code=422, detail=f"{name} has no {('voltage' if etype == 'bus' else 'loading')} "
                                                        f"at {label_now} (out of service or not supplied).")
        limit, kind = _limit_of(etype, value, limits)
        margin_now = _margin(etype, value, limits)
        symptom = {"timestamp": ts, "data_source": _dataset_label(request), "network": _network_name(request),
                   "value": round(value, 5), "limit": limit, "violated": kind != "within", "kind": kind,
                   "label": label_now,
                   # Distance to the nearest limit: positive inside, negative outside.
                   "margin": round(margin_now, 5 if etype == "bus" else 2)}
        accept = (lambda v: _comfortable(etype, v, limits, margin_now)) if request.reference_mode == "comfortable" \
            else target.within
    violated = symptom["violated"]
    head = {**base, "element": name, "element_type": etype, "symptom": symptom,
            **({"narrowed": f"Asked about the whole grid; {name} is the only element outside its limits, so its "
                            f"own {'voltage' if etype == 'bus' else 'loading'} was investigated."}
               if narrowed else {})}

    asked = _reference_request(request, ts) if any(
        v is not None for v in (request.reference_timestamp, request.reference_data_source,
                                request.reference_network, request.reference_outage)) else None
    mode = request.reference_mode or "within_limits"
    if asked is None and not violated and mode == "within_limits":
        unit = "p.u." if etype == "bus" else "%"
        state = (f"No element is outside its limits at {label_now}" if whole else
                 f"{name} is within its limits at {label_now} ({value:.3f} {unit}; limit {symptom['limit']:g} {unit})")
        return {**head, "status": "no_symptom",
                "message": f"{state}, so there is nothing wrong to investigate. To explain a change, give a "
                           "reference moment to compare with."}

    since = None
    if asked is not None:
        ref_request, ref_ts, why = asked
    elif mode == "previous_day":
        timestamps, _dataset, _label = _resolve_dataset(request.data_source)
        day_before = (pd.Timestamp(ts) - pd.Timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
        if day_before not in timestamps:
            raise HTTPException(status_code=404, detail=f"{day_before} is not in the {_label}: there is no "
                                                        "previous day to compare with.")
        ref_request, ref_ts, why = request, day_before, "the same moment the previous day"
    else:
        found = _search_reference(request, ts, target, outage, accept)
        if found is None:
            what = "comfortably inside its limits" if mode == "comfortable" else "within its limits"
            out = {**head, "status": "no_reference",
                   "message": f"{name} is not {what} at any moment searched (up to {_REFERENCE_SEARCH_TICKS} ticks "
                              "each way), so there is no state without the problem to compare with. Give a "
                              "reference moment to explain a change."}
            if request.levers and violated and not whole:
                out["levers"] = _levers(cur_net, ts, etype, idx, limits)
            return out
        ref_ts, direction, since = found
        ref_request = request
        if mode == "comfortable":
            why = ("the last moment before it well inside its limits (at least twice today's margin)"
                   if direction == "earlier" else "the next moment well inside its limits")
        else:
            why = ("the last moment before it, within its limits" if direction == "earlier" else
                   "the next moment within its limits; it was outside them at every earlier moment searched")
    ref_outage = outage if request.reference_outage is None else _outage_of(cur_net, request.reference_outage)
    ref_net = _state_net(ref_ts, ref_request, ref_outage)
    try:
        dec = inv.decompose(ref_net, cur_net, target, hypotheses=request.hypotheses, classical=request.classical,
                            inspect=_data_inspector(request, ref_request, ts, ref_ts))
    except inv.InvestigationError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    ref_value = dec.get("reference_value")
    reference = {"timestamp": ref_ts, "data_source": _dataset_label(ref_request),
                 "network": _network_name(ref_request),
                 "value": round(ref_value, 5) if ref_value is not None else None,
                 "within_limits": target.within(ref_value) if ref_value is not None else None,
                 "why": why, "label": _state_label(ref_ts, ref_request, ref_outage[2] if ref_outage else None),
                 **({"outage": ref_outage[2] if ref_outage else "none"} if request.reference_outage else {})}
    result = {**head, "status": dec["status"], "reference": reference, "reference_mode": mode,
              **{k: v for k, v in dec.items() if k not in ("value", "reference_value", "status")}}
    if "change" in result:
        result["change"] = round(result["change"], target.decimals + 1)
    if since and since != ts and mode == "within_limits":
        result["outside_limits_since"] = since
    if dec["status"] == "not_decomposed" and request.reference_outage and dec.get("reason", "").startswith("Some mixes"):
        dec["reason"] += (" Here a mix has both outages at once, which the network cannot survive; compare each "
                          "outage with the intact network instead (reference_outage='none').")
    if outage and request.reference_outage and request.reference_outage.lower() in ("none", "intact", "no outage") \
            and ref_ts != ts:
        result["reference_note"] = (
            "The reference is another moment without the outage, so the shares mix the outage with what changed "
            "between the moments. To ask why the outage is critical now and not then, keep the outage in both "
            "(leave reference_outage empty).")
    if not whole and ref_value is not None and mode == "within_limits" and asked is None:
        close = (abs(ref_value - symptom["limit"]) < _NEAR_LIMIT_PU if etype == "bus"
                 else symptom["limit"] - ref_value < _NEAR_LIMIT_PCT)
        if close:
            result["reference_note"] = (
                "The reference was itself close to the limit, so the shares explain the last push over it. "
                "To see why it was near the limit at all, compare with a moment well inside it "
                "(reference_mode='comfortable').")
    result["message"] = inv.sentence(result) if dec["status"] == "explained" else dec["reason"]
    doubts = [{"factor": f["factor"], **d} for f in result.get("factors") or []
              for d in (f.get("data_check") or {}).get("suspicious") or []]
    if doubts:
        # A cause that may be a fault in the data: said first, before anyone acts on it.
        result["data_check"] = {"suspicious": doubts, "message": (
            "Check the data before acting on this: " + "; ".join(
                f"{d['member']} shows {d['flags'][0]}" for d in doubts[:3]) + ".")}
        result["message"] += " " + result["data_check"]["message"]
    elif any("data_check" in f for f in result.get("factors") or []):
        result["data_check"] = {"suspicious": [], "message": "The measured changes behind the causes look "
                                                             "physical: no unusual jump, level or frozen value."}
    check = request.check_references if request.check_references is not None else asked is None
    if check and dec["status"] == "explained" and result.get("main_cause") and mode in _REFERENCE_MODES:
        main_row = next(f for f in result["factors"] if f["factor"] == result["main_cause"])

        def accept_for(m):
            if m == "comfortable":
                return None if whole else (lambda v: _comfortable(etype, v, limits, margin_now))
            return target.within
        result["reference_robustness"] = _reference_robustness(
            request, ts, cur_net, target, outage, mode if asked is None else "asked", accept_for, main_row)
        result["message"] += " " + result["reference_robustness"]["message"]
    if violated and request.levers and not whole:
        result["levers"] = _levers(cur_net, ts, etype, idx, limits)
    result["method"] = _INVESTIGATION_METHOD
    result["elapsed_s"] = round(time.time() - started, 2)
    return result


def _one_moment_window(request: InvestigateRequest) -> InvestigateRequest:
    """A "window" of one moment on each side is a comparison of two moments:
    asked as one, so the element (or the only one outside its limits) is
    investigated rather than a count over a window. Observed live: a model
    filling every field sent start = end = 18:00 against 15:00, and the grid's
    0 → 1 violation was split 50/50 instead of explaining the bus's voltage."""
    timestamps, _dataset, source = _window_dataset(request.data_source)
    window = _window_ticks(timestamps, request.start_timestamp, request.end_timestamp, source)
    if len(window) != 1:
        return request
    ref = None
    if request.reference_start_timestamp or request.reference_end_timestamp:
        ref_stamps, _rd, ref_source = _window_dataset(request.reference_data_source or request.data_source)
        ref_window = _window_ticks(ref_stamps, request.reference_start_timestamp, request.reference_end_timestamp,
                                   ref_source)
        if len(ref_window) != 1:
            return request
        ref = ref_window[0]
    update = {"timestamp": window[0], "start_timestamp": None, "end_timestamp": None,
              "reference_start_timestamp": None, "reference_end_timestamp": None}
    if ref is not None:
        update["reference_timestamp"] = ref
    if request.element and request.element.strip().lower() in _GRID and request.element_type:
        update["element"] = None                          # "all" with an element type: not the grid
    return request.model_copy(update=update)


# ---------------------------------------------------------------------------
# Recurring causes: every episode of a window, each investigated
# ---------------------------------------------------------------------------

_RECURRING_MAX_TICKS = 1344        # two weeks of 15-minute data, one power flow each
_RECURRING_MAX_EVENTS = 10         # the most severe episodes, each a full decomposition
_RECURRING_SHARE = 0.6             # a cause main in this share of the episodes recurs


def _episodes(series: list[tuple[str, float | None]], within) -> list[dict]:
    """Runs of consecutive moments outside the limits: start, end, the moment
    just before (the reference) and the worst moment (the peak)."""
    out, run = [], None
    for i, (_ts, v) in enumerate(series):
        bad = v is not None and not within(v)
        if bad and run is None:
            run = {"start_i": i}
        if not bad and run is not None:
            run["end_i"] = i - 1
            out.append(run)
            run = None
    if run is not None:
        run["end_i"] = len(series) - 1
        out.append(run)
    return out


def _investigate_recurring(request: InvestigateRequest, started: float) -> dict:
    """Every episode of a window outside the limits, each investigated at its
    worst moment against the moment just before it began, and the main causes
    gathered by kind: a cause that recurs points to a structural problem (a
    reinforcement, a contract), not an operating one."""
    limits = _thresholds_used(request)
    timestamps, _dataset, source = _window_dataset(request.data_source)
    window = _window_ticks(timestamps, request.start_timestamp, request.end_timestamp, source) \
        if (request.start_timestamp or request.end_timestamp) else list(timestamps)
    if len(window) > _RECURRING_MAX_TICKS:
        raise HTTPException(status_code=400, detail=f"The window holds {len(window)} moments; recurring causes are "
                                                    f"searched over at most {_RECURRING_MAX_TICKS} (two weeks of "
                                                    "15-minute data). Narrow it with start/end_timestamp.")
    probe, _ = _prepared_net(window[0], request)
    outage = _outage_of(probe, request.outage)
    # One pass over the window: every moment solved once, every element judged.
    solved = []
    for ts in window:
        net = _state_net(ts, request, outage)
        solved.append((ts, net if inv._solve(net) else None))
    if request.element and request.element.strip().lower() not in _GRID:
        etype, idx, name = _investigated_element(probe, request.element, request.element_type)
        picked = None
    else:
        counts: dict[tuple, int] = {}
        for _ts, net in solved:
            for v in _outside_limits(net, limits) if net is not None else []:
                key = (v["element_type"], v["index"], v["element"])
                counts[key] = counts.get(key, 0) + 1
        if not counts:
            return {"mode": "recurring", "status": "no_symptom", "data_source": source,
                    "message": f"No element is outside its limits between {window[0][:16]} and {window[-1][:16]}."}
        (etype, idx, name), n_out = max(counts.items(), key=lambda kv: kv[1])
        picked = (f"No element named: {name} is the one outside its limits most often in the window "
                  f"({n_out} moments).")
    target = inv.element_target(etype, idx, name, _element_buses(probe, etype, idx), limits)
    series = [(ts, target.metric(net) if net is not None else None) for ts, net in solved]
    found = _episodes(series, target.within)
    for e in found:
        span = series[e["start_i"]:e["end_i"] + 1]
        worst = max(range(len(span)), key=lambda j: target.excess(span[j][1]) if span[j][1] is not None else -1)
        e.update(start=series[e["start_i"]][0], end=series[e["end_i"]][0], peak=span[worst][0],
                 peak_value=span[worst][1], moments=len(span), severity=target.excess(span[worst][1]))
    hours = 0.25
    if len(timestamps) > 1:
        hours = max((pd.Timestamp(timestamps[1]) - pd.Timestamp(timestamps[0])).total_seconds() / 3600, 1e-6)
    base = {"mode": "recurring", "data_source": source, "thresholds_used": limits, "element": name,
            "element_type": etype, "window": {"start": window[0], "end": window[-1], "moments": len(window)},
            **({"picked": picked} if picked else {}), **({"outage": outage[2]} if outage else {})}
    if not found:
        return {**base, "status": "no_symptom",
                "message": f"{name} stays within its limits between {window[0][:16]} and {window[-1][:16]}."}
    chosen = sorted(found, key=lambda e: -e["severity"])[:_RECURRING_MAX_EVENTS]
    events = []
    for e in sorted(chosen, key=lambda e: e["start"]):
        before = e["start_i"] - 1
        event = {"start": e["start"], "end": e["end"], "peak": e["peak"],
                 "peak_value": round(e["peak_value"], target.decimals), "hours_outside": round(e["moments"] * hours, 2)}
        if before < 0 or series[before][1] is None:
            events.append({**event, "status": "no_reference", "main_cause": None})
            continue
        ref_net = _state_net(series[before][0], request, outage)
        cur_net = _state_net(e["peak"], request, outage)
        dec = inv.decompose(ref_net, cur_net, target, hypotheses=request.hypotheses, drill=False)
        row = next((f for f in dec.get("factors") or [] if f["factor"] == dec.get("main_cause")), None)
        events.append({**event, "reference": series[before][0], "status": dec["status"],
                       "main_cause": row.get("factor") if row else None, "kind": inv.cause_kind(row),
                       "share_pct": row.get("share_pct") if row else None,
                       "factors": [{"factor": f["factor"], "kind": inv.cause_kind(f), "share_pct": f["share_pct"],
                                    "verdict": f["verdict"]} for f in dec.get("factors") or []]})
    explained = [ev for ev in events if ev.get("kind")]
    causes: dict[str, dict] = {}
    for ev in explained:
        c = causes.setdefault(ev["kind"], {"cause": ev["kind"], "episodes": 0, "shares": []})
        c["episodes"] += 1
        c["shares"].append(ev["share_pct"])
    ranked = sorted(causes.values(), key=lambda c: -c["episodes"])
    for c in ranked:
        c["share_range_pct"] = [min(c["shares"]), max(c["shares"])]
        c["main_in_pct"] = round(100 * c["episodes"] / len(explained), 1)
        del c["shares"]
    top = ranked[0] if ranked else None
    recurs = bool(top and len(explained) >= 2 and top["main_in_pct"] >= 100 * _RECURRING_SHARE)
    span = f"between {window[0][:16]} and {window[-1][:16]}"
    if recurs:
        lo, hi = top["share_range_pct"]
        message = (f"{name} was outside its limits in {len(found)} episode(s) {span}. In {top['episodes']} of the "
                   f"{len(explained)} investigated, the main cause was {top['cause']} ({lo:.0f}–{hi:.0f} % of the "
                   "change): a recurring cause, which points to a structural problem rather than an operating one.")
    else:
        message = (f"{name} was outside its limits in {len(found)} episode(s) {span}, with no single cause main in "
                   f"most of them (" + "; ".join(f"{c['cause']} in {c['episodes']}" for c in ranked) + ").")
    return {**base, "status": "explained", "episodes_found": len(found), "events": events, "causes": ranked,
            "recurs": recurs, "message": message,
            "method": ("Each episode is investigated at its worst moment against the moment just before it began "
                       "(Shapley values over AC power flows); the main causes are gathered by kind."),
            "elapsed_s": round(time.time() - started, 2)}


# ---------------------------------------------------------------------------
# Prevention: could the episode have been avoided, and how early was it seen
# ---------------------------------------------------------------------------

_PREVENTION_SEARCH_TICKS = 192      # how far the episode and its warning are followed each way
_PREVENTION_MOMENTS = 24            # moments of the period an action is checked at, evenly spread
_PREVENTION_BISECTIONS = 6          # halvings to find the smallest sufficient action
_PREVENTION_ACTIONS = 4
_PREVENTION_MAX_SCALE = 4.0         # an action short of enough is tried up to this many times its size


class PreventionRequest(_NoOption, GridRequest):
    """Request body for ``POST /api/investigate/prevention``.

    element : str | None
        The bus, line or transformer; omitted, the only one outside its limits.
    actions : list[dict] | None
        Candidate actions, each one of: {"unit", "setpoint_pu"} (a voltage
        set-point), {"unit", "setpoint_change"} (p.u.), {"unit", "p_change_mw"}.
        Omitted: the levers the attribution finds at that moment.
    warning_margin : float | None
        How close to the limit counts as a warning: 0.01 p.u. for a voltage, 10
        points for a loading by default.
    combine : bool
        Also try all the actions together, as one more candidate.
    outage : str | None
        A line or transformer out throughout (the episode after an outage).
    """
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

    @field_validator("actions")
    @classmethod
    def _valid_actions(cls, value):
        given = [a for a in value or [] if isinstance(a, dict) and str(a.get("unit") or "").strip()]
        if len(given) > _PREVENTION_ACTIONS:
            raise ValueError(f"at most {_PREVENTION_ACTIONS} actions.")
        for a in given:
            kinds = [k for k in ("setpoint_pu", "setpoint_change", "p_change_mw") if a.get(k) not in (None, "", 0)]
            if len(kinds) != 1:
                raise ValueError(f"action on {a.get('unit')!r}: give exactly one of setpoint_pu, setpoint_change, "
                                 "p_change_mw.")
        return given or None


def _unit_at(net, name: str) -> tuple[str, int]:
    """(table, index) of a unit — by its name, 'Gen_bus7' or its bus (`resolve.find_unit`)."""
    try:
        found = rv.find_unit(net, name)
    except rv.ResolveError as exc:
        raise _resolution_http(exc) from None
    return found.etype, found.idx


def _units_of(action: dict) -> list[str]:
    return [a["unit"] for a in action["together"]] if "together" in action else [action["unit"]]


def _apply_action(net, action: dict, scale: float) -> str | None:
    """Apply `scale` of an action (or of several together) to a prepared
    network; a reason if it cannot."""
    if "together" in action:
        for part in action["together"]:
            reason = _apply_action(net, part, scale)
            if reason:
                return reason
        return None
    table, idx = _unit_at(net, action["unit"])
    if action.get("setpoint_pu") is not None or action.get("setpoint_change") is not None:
        if table != "gen":
            return f"{action['unit']} holds no voltage set-point"
        now = float(net.gen.at[idx, "vm_pu"])
        delta = (float(action["setpoint_pu"]) - now) if action.get("setpoint_pu") is not None \
            else float(action["setpoint_change"])
        net.gen.at[idx, "vm_pu"] = now + scale * delta
        return None
    net[table].at[idx, "p_mw"] = float(net[table].at[idx, "p_mw"]) + scale * float(action["p_change_mw"])
    return None


def _describe_action(action: dict, scale: float = 1.0) -> str:
    if "together" in action:
        return "together: " + "; ".join(_describe_action(a, scale) for a in action["together"])
    if action.get("setpoint_pu") is not None:
        return f"set {action['unit']}'s voltage set-point to {action['setpoint_pu']:.3f} p.u."
    if action.get("setpoint_change") is not None:
        d = scale * float(action["setpoint_change"])
        frm = action.get("setpoint_from")
        to = f" (from {frm:.3f} to {frm + d:.3f} p.u.)" if frm is not None else ""
        return f"{'raise' if d > 0 else 'lower'} {action['unit']}'s voltage set-point by {abs(d):.3f} p.u.{to}"
    d = scale * float(action["p_change_mw"])
    return f"{'raise' if d > 0 else 'lower'} {action['unit']}'s output by {abs(d):.1f} MW"


def _check_action(moments: list[str], request, outage, target, etype, limits, action: dict, scale: float,
                  before: dict[str, set]) -> dict:
    """The action at `scale`, held at every moment: the element within its limits,
    no element outside its limits that was not before, the unit within its range."""
    worst, new, problem, values = None, set(), None, []
    for ts in moments:
        net = _state_net(ts, request, outage)
        reason = _apply_action(net, action, scale)
        if reason:
            return {"works": False, "reason": reason}
        if not inv._solve(net):
            return {"works": False, "reason": f"the power flow does not converge at {ts[:16]}"}
        value = target.metric(net)
        if value is None:
            return {"works": False, "reason": f"{target.label} is not supplied at {ts[:16]}"}
        excess = target.excess(value)
        values.append(round(value, target.decimals))
        worst = value if worst is None or excess > target.excess(worst) else worst
        now = {v["element"] for v in _outside_limits(net, limits)}
        new |= now - before[ts] - {target.label}
        for unit in _units_of(action):
            table, idx = _unit_at(net, unit)
            if table == "gen" and problem is None:
                q = float(net.res_gen.at[idx, "q_mvar"])
                lo, hi = net.gen.at[idx, "min_q_mvar"], net.gen.at[idx, "max_q_mvar"]
                if pd.notna(lo) and pd.notna(hi) and not (float(lo) - 1e-6 <= q <= float(hi) + 1e-6):
                    problem = f"{unit} would need {q:.1f} Mvar at {ts[:16]}, outside {lo:g} to {hi:g} Mvar"
            p = float(net[table].at[idx, "p_mw"])
            cap = net[table].at[idx, "max_p_mw"] if "max_p_mw" in net[table].columns else None
            if problem is None and (p < -1e-6 or (cap is not None and pd.notna(cap) and p > float(cap) + 1e-6)):
                problem = f"{unit} would produce {p:.1f} MW at {ts[:16]}, outside its range"
    ok = target.excess(worst) <= 0 and not new and problem is None
    return {"works": ok, "worst_value": round(worst, target.decimals), "new_violations": sorted(new),
            "values": values, **({"reason": problem} if problem else {})}


@app.post("/api/investigate/prevention")
@_off_event_loop
async def investigate_prevention(request: PreventionRequest):
    """Could an episode outside the limits have been avoided, and how early was it seen?

    From a moment in the episode: the episode itself (the run of moments
    outside the limits around it), the warning before it (the run of moments
    just inside, within `warning_margin` of the limit), and, for each candidate
    action held from the warning to the end of the episode, whether it keeps
    the element within its limits at every moment — with no element outside
    its limits that was not before and the unit within its range — and the
    smallest share of it that still does (bisection). Every moment is checked
    by an AC power flow (up to `_PREVENTION_MOMENTS`, evenly spread).

    The model is static: an action held from the warning on is the same, at
    each moment, as one taken just before the episode. What the warning gives
    is the time there was to decide.
    """
    started = time.time()
    limits = _thresholds_used(request)
    timestamps, _dataset, source = _window_dataset(request.data_source)
    ts = _resolve_tick(request.data_source, request.timestamp)
    probe, _ = _prepared_net(ts, request)
    outage = _outage_of(probe, request.outage)
    _with_outage(probe, outage)
    solved = copy.deepcopy(probe)
    if not inv._solve(solved):
        raise HTTPException(status_code=503, detail=f"The power flow does not converge at {ts}.")
    if request.element:
        etype, idx, name = _investigated_element(solved, request.element, request.element_type)
    else:
        outside = _outside_limits(solved, limits)
        if len(outside) != 1:
            return {"status": "choose" if outside else "no_symptom", "violations": outside,
                    "message": ("Name the element: " + ", ".join(v["element"] for v in outside)) if outside else
                               f"No element is outside its limits at {ts[:16]}."}
        etype, idx, name = outside[0]["element_type"], outside[0]["index"], outside[0]["element"]
    return _prevention(request, ts, etype, idx, name, probe, outage, limits, timestamps, source, started)


def _prevention(request, ts: str, etype: str, idx: int, name: str, probe, outage, limits: dict, timestamps: list,
                source: str, started: float, span: tuple[int, int] | None = None) -> dict:
    """The prevention check of one element's episode around `ts` (see
    `investigate_prevention`); also run by `look_ahead` on the forecast, with
    `span` — the first and last positions of an episode that briefly comes
    back inside its limits — held as one episode."""
    target = inv.element_target(etype, idx, name, _element_buses(probe, etype, idx), limits)
    value_at = {}

    def value_of(i: int) -> float | None:
        if i not in value_at:
            net = _state_net(timestamps[i], request, outage)
            value_at[i] = target.metric(net) if inv._solve(net) else None
        return value_at[i]

    pos = timestamps.index(ts)
    if value_of(pos) is None or target.within(value_of(pos)):
        return {"status": "no_symptom", "element": name,
                "message": f"{name} is within its limits at {ts[:16]}: there is no episode to prevent."}
    start = pos
    while start > 0 and pos - start < _PREVENTION_SEARCH_TICKS and value_of(start - 1) is not None \
            and not target.within(value_of(start - 1)):
        start -= 1
    end = pos
    while end < len(timestamps) - 1 and end - pos < _PREVENTION_SEARCH_TICKS and value_of(end + 1) is not None \
            and not target.within(value_of(end + 1)):
        end += 1
    if span:
        start, end = min(start, span[0]), max(end, span[1])
    margin = request.warning_margin if request.warning_margin is not None else (
        _COMFORT_PU if etype == "bus" else _COMFORT_PCT)
    warn = start
    while warn > 0 and start - warn < _PREVENTION_SEARCH_TICKS and value_of(warn - 1) is not None \
            and target.within(value_of(warn - 1)) and _margin(etype, value_of(warn - 1), limits) < margin:
        warn -= 1
    hours = 0.25
    if len(timestamps) > 1:
        hours = max((pd.Timestamp(timestamps[1]) - pd.Timestamp(timestamps[0])).total_seconds() / 3600, 1e-6)
    period = timestamps[warn:end + 1]
    moments = [period[i] for i in _thinned(len(period), _PREVENTION_MOMENTS)]
    before = {}
    for m in moments:
        net = _state_net(m, request, outage)
        before[m] = {v["element"] for v in _outside_limits(net, limits)} if inv._solve(net) else set()

    actions = request.actions
    source_of_actions = "asked"
    if not actions:
        levers = _levers(probe, ts, etype, idx, limits)
        actions, source_of_actions = [], "the attribution's levers at this moment"
        for lv in (levers.get("setpoint_levers") or [])[:2]:
            actions.append({"unit": lv["unit"], "setpoint_change": round(lv["setpoint_new"] - lv["setpoint_now"], 4)})
        for d in levers.get("drivers") or []:
            relief = d.get("relief_mw")
            if relief is not None and len(actions) < 3:
                actions.append({"unit": d["source"], "p_change_mw": round(relief, 2)})
    # Every set-point action as a change from the set-point it starts from, so
    # a share of it is said as the set-point it gives (observed: a share of
    # "set to 1.011 p.u." was still described as 1.011).
    def as_change(a: dict) -> dict:
        out = dict(a)
        try:
            table, uidx = _unit_at(probe, a["unit"])
        except HTTPException:
            return out
        if table == "gen" and (a.get("setpoint_pu") is not None or a.get("setpoint_change") is not None):
            now = float(probe.gen.at[uidx, "vm_pu"])
            change = (float(a["setpoint_pu"]) - now) if a.get("setpoint_pu") is not None else float(a["setpoint_change"])
            out.pop("setpoint_pu", None)
            out.update(setpoint_change=round(change, 4), setpoint_from=round(now, 4))
        return out
    actions = [as_change(a) for a in actions]
    if request.combine and len(actions) > 1:
        actions = actions + [{"together": [dict(a) for a in actions]}]
    tested = []
    for action in actions:
        full = _check_action(moments, request, outage, target, etype, limits, action, 1.0, before)
        row = {"action": _describe_action(action), "as_given": full,
               **{k: action[k] for k in action if k != "together"},
               **({"together": [_describe_action(a) for a in action["together"]]} if "together" in action else {})}
        hi = 1.0 if full["works"] else None
        if not full["works"] and not full.get("reason") and not full.get("new_violations"):
            # Short of enough, and nothing else wrong: how much more would do.
            scale = 1.0
            while scale < _PREVENTION_MAX_SCALE:
                scale = min(2 * scale, _PREVENTION_MAX_SCALE)
                bigger = _check_action(moments, request, outage, target, etype, limits, action, scale, before)
                if bigger["works"]:
                    hi = scale
                    break
                if bigger.get("reason") or bigger.get("new_violations"):
                    row["larger"] = {"share_of_action": scale, "action": _describe_action(action, scale), **bigger}
                    break
        if hi is not None:
            lo = 0.0 if full["works"] else hi / 2
            for _ in range(_PREVENTION_BISECTIONS):
                mid = (lo + hi) / 2
                if _check_action(moments, request, outage, target, etype, limits, action, mid, before)["works"]:
                    hi = mid
                else:
                    lo = mid
            row["smallest"] = {"share_of_action": round(hi, 3), "action": _describe_action(action, hi),
                               **_check_action(moments, request, outage, target, etype, limits, action, hi, before)}
        tested.append(row)
    works = [r for r in tested if "smallest" in r]
    lead = (pd.Timestamp(timestamps[start]) - pd.Timestamp(timestamps[warn])).total_seconds() / 60
    episode = {"start": timestamps[start], "end": timestamps[end], "moments": end - start + 1,
               "hours": round((end - start + 1) * hours, 2),
               "worst_value": round(max((v for i in range(start, end + 1) if (v := value_of(i)) is not None),
                                        key=target.excess), target.decimals)}
    warning = {"start": timestamps[warn], "lead_minutes": round(lead), "margin": margin,
               "seen": warn < start}
    head = (f"{name} was outside its limits from {episode['start'][:16]} to {episode['end'][:16]} "
            f"({episode['hours']:g} h). ")
    head += (f"It came within {margin:g} {'p.u.' if etype == 'bus' else 'points'} of its limit at "
             f"{warning['start'][:16]}, {warning['lead_minutes']} minutes before. " if warning["seen"] else
             "It went from comfortably inside its limits to outside them with no warning moment in between. ")
    if works:
        best = works[0]
        head += (f"Held from {period[0][:16]} to {period[-1][:16]}, {best['smallest']['action']} would have "
                 "kept it within its limits at every moment checked, with no new violation"
                 + (" — more than the action as given." if best["smallest"]["share_of_action"] > 1 else ".")
                 + (f" Also sufficient: {'; '.join(r['smallest']['action'] for r in works[1:]).rstrip('.')}."
                    if works[1:] else ""))
    else:
        def obstacle(r: dict) -> str:
            given = r["as_given"]
            if given.get("reason"):
                return given["reason"]
            if given.get("new_violations"):
                return f"it puts {', '.join(given['new_violations'])} outside its limits"
            larger = r.get("larger") or {}
            more = (f"; {larger['action'].split(':')[0] if larger.get('action') else 'more'} would "
                    + (larger["reason"] if larger.get("reason") else
                       f"put {', '.join(larger.get('new_violations') or [])} outside its limits")) if larger else ""
            return f"it falls short ({name} at {given.get('worst_value')} at worst){more}"
        head += ("None of the actions tested would have kept it within its limits throughout: "
                 + "; ".join(f"{r['action']} — {obstacle(r)}" for r in tested[:4]).rstrip(".") + ".")
    # The element at every moment checked: as it was, and with the first
    # sufficient action (its smallest share) — or the closest tested.
    shown = works[0]["smallest"] if works else min(
        (r["as_given"] for r in tested if r["as_given"].get("values")),
        key=lambda g: target.excess(g["worst_value"]), default=None)
    series = {"moments": moments,
              "without": [round(value_of(timestamps.index(m)), target.decimals) for m in moments],
              "with": (shown or {}).get("values"),
              "action": (works[0]["smallest"]["action"] if works else
                         next((r["action"] for r in tested if r["as_given"] is shown), None)),
              "sufficient": bool(works),
              "limit": _limit_of(etype, value_of(pos), limits)[0]}
    for r in tested:
        r["as_given"].pop("values", None)
        if "smallest" in r:
            r["smallest"].pop("values", None)
        if "larger" in r:
            r["larger"].pop("values", None)
    return {"status": "checked", "element": name, "element_type": etype, "data_source": source,
            "thresholds_used": limits, "episode": episode, "warning": warning, "series": series,
            "period_checked": {"start": period[0], "end": period[-1], "moments_checked": len(moments)},
            "actions_from": source_of_actions, "actions": tested, "message": head,
            **({"outage": outage[2]} if outage else {}),
            "method": ("Each action is held from the warning to the end of the episode and checked by an AC power "
                       "flow at every moment checked: the element within its limits, no element outside its "
                       "limits that was not before, the unit within its range. The smallest sufficient share "
                       "of it is found by halving."),
            "elapsed_s": round(time.time() - started, 2)}


# ---------------------------------------------------------------------------
# Looking ahead: what the forecast says is coming, and what would prevent it
# ---------------------------------------------------------------------------

_LOOK_AHEAD_MAX_HOURS = 72
_LOOK_AHEAD_EPISODES = 5
_LOOK_AHEAD_GAP_H = 1.0     # back inside the limits for at most this long: still one episode


class LookAheadRequest(_NoOption, GridRequest):
    """Request body for ``POST /api/investigate/look_ahead``.

    data_source : str
        "forecasts" by default: what is expected, not what happened.
    start_timestamp / hours : str | None, float
        The horizon: from this moment (default: the simulation clock if the
        forecast covers it, else the first forecast moment), this many hours
        (24 by default, 72 at most).
    elements : list[str] | None
        Only these buses, lines or transformers.
    uncertainty_pct : float
        Each action found is checked again with demand this much above the
        forecast, and renewable output this much below it (5 % by default):
        does it still hold?
    max_episodes : int
        The most severe episodes worked out in full (5 by default).
    """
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


def _holds_under(case: str, label: str, harder, ts: str, etype: str, idx: int, name: str, limits: dict,
                 timestamps: list, source: str, positions: tuple[int, int]) -> dict:
    """Whether an action (its smallest share, in `harder.actions`) still prevents
    the episode where the forecast errs against it (`harder`'s scaling)."""
    again = _prevention(harder, ts, etype, idx, name, _prepared_net(ts, harder)[0], None, limits, timestamps,
                        source, time.time(), positions)
    out = {"case": case, "label": label}
    given = ((again.get("actions") or [{}])[0]).get("as_given")
    if again.get("status") == "no_symptom":
        return {**out, "holds": True}
    if given is None:
        return {**out, "holds": None}
    out["holds"] = bool(given.get("works"))
    if not given.get("works"):
        out["why_not"] = given.get("reason") or (
            f"it puts {', '.join(given['new_violations'])} outside its limits"
            if given.get("new_violations") else f"{name} still reaches {given.get('worst_value')}")
        bigger = again["actions"][0].get("smallest") or {}
        if bigger:
            out["enough_then"] = bigger["action"]
    return out


def _scaled_action(action: dict, share: float) -> dict:
    """An action at a share of its size, as a plain change."""
    out = {"unit": action["unit"]}
    if action.get("setpoint_change") is not None:
        out["setpoint_change"] = round(float(action["setpoint_change"]) * share, 4)
    elif action.get("p_change_mw") is not None:
        out["p_change_mw"] = round(float(action["p_change_mw"]) * share, 3)
    return out


@app.post("/api/investigate/look_ahead")
@_off_event_loop
async def look_ahead(request: LookAheadRequest):
    """What is coming, and what would prevent it.

    Over the horizon of the forecast: every moment solved, the episodes outside
    the limits found element by element, and for the most severe ones — when to
    decide (the start of the warning, within a small margin of the limit), the
    main cause (Shapley values against the last comfortable moment before
    it), and the smallest sufficient action, checked by AC power flows through
    the warning and the episode — then checked again with demand
    `uncertainty_pct` above the forecast and renewables as much below it. Expectations from the forecast,
    not facts: the result says so.
    """
    started = time.time()
    limits = _thresholds_used(request)
    timestamps, _dataset, source = _window_dataset(request.data_source)
    moved = None
    if request.start_timestamp and str(request.start_timestamp) < str(timestamps[0])[:len(request.start_timestamp)]:
        # The clock before the forecast begins (observed: the model passes the
        # clock): the horizon starts where the forecast does, and says so.
        first = timestamps[0]
        moved = f"{request.start_timestamp} is before {'the forecast' if source == 'forecasts' else 'the data'} begins; the horizon starts at {first[:16]}."
    elif request.start_timestamp:
        first = _resolve_window_timestamp(request.start_timestamp, "start_timestamp", timestamps=timestamps)
    else:
        clock = app_data["timestamps"][min(app_data["current_index"], len(app_data["timestamps"]) - 1)] \
            if app_data.get("timestamps") else None
        first = clock if clock in timestamps else timestamps[0]
    pos = timestamps.index(first)
    hours_per = 0.25
    if len(timestamps) > 1:
        hours_per = max((pd.Timestamp(timestamps[1]) - pd.Timestamp(timestamps[0])).total_seconds() / 3600, 1e-6)
    window = timestamps[pos:pos + max(1, int(round(request.hours / hours_per)))]
    probe, _ = _prepared_net(window[0], request)
    wanted = None
    if request.elements:
        wanted = {(t, i) for t, i, _n in (_investigated_element(probe, e, None) for e in request.elements)}
    runs: dict[tuple, dict] = {}
    unsolved = 0
    for ts in window:
        net, _ = _prepared_net(ts, request)
        if not inv._solve(net):
            unsolved += 1
            continue
        for v in _outside_limits(net, limits):
            key = (v["element_type"], v["index"], v["element"])
            if wanted is None or key[:2] in wanted:
                runs.setdefault(key, {})[ts] = v["value"]
    episodes = []
    gap = max(1, int(round(_LOOK_AHEAD_GAP_H / hours_per)))
    for (etype, idx, name), seen in runs.items():
        # The moments of one element outside its limits, back inside for at
        # most an hour between them: one episode.
        moments = list(seen)
        group = [moments[0]]
        for ts in moments[1:]:
            if timestamps.index(ts) - timestamps.index(group[-1]) > gap + 1:
                episodes.append((etype, idx, name, group, seen))
                group = []
            group.append(ts)
        episodes.append((etype, idx, name, group, seen))
    basis = "the forecast" if source == "forecasts" else "the measurements"
    span = f"{window[0][:16]} to {window[-1][:16]}"
    base = {"mode": "look_ahead", "basis": source, "data_source": source, "thresholds_used": limits,
            "horizon": {"start": window[0], "end": window[-1], "hours": round(len(window) * hours_per, 2),
                        "moments": len(window), **({"not_converged": unsolved} if unsolved else {})},
            "note": f"Expectations from {basis}, not facts: each figure is a power flow of {basis}.",
            "forecast_errors_checked": (
                f"each action again with demand {request.uncertainty_pct:g} % above and renewable output "
                f"{request.uncertainty_pct:g} % below {basis}" if _renewable_rows(probe)[0] else
                f"each action again with demand {request.uncertainty_pct:g} % above {basis} (no unit of the "
                "network is stated to be wind or solar, so no error in renewable output is checked)"),
            **({"start_note": moved} if moved else {})}
    if not episodes:
        return {**base, "status": "clear", "episodes": [],
                "message": f"Nothing is expected outside its limits from {span} ({basis}).",
                "elapsed_s": round(time.time() - started, 2)}

    def severity(ep) -> float:
        etype, idx, name, group, seen = ep
        target = inv.element_target(etype, idx, name, _element_buses(probe, etype, idx), limits)
        return max(target.excess(seen[ts]) for ts in group)
    chosen = sorted(episodes, key=severity, reverse=True)[:max(1, request.max_episodes)]
    plain = {"data_source", "network", "load_scaling_factor", "sgen_scaling_factor", "vm_lower_pu", "vm_upper_pu",
             "max_line_loading_pct", "max_trafo_loading_pct", "load_power_factor"}
    out = []
    for etype, idx, name, group, seen in sorted(chosen, key=lambda e: e[3][0]):
        target = inv.element_target(etype, idx, name, _element_buses(probe, etype, idx), limits)
        peak = max(group, key=lambda ts: target.excess(seen[ts]))
        positions = (timestamps.index(group[0]), timestamps.index(group[-1]))
        entry = {"element": name, "element_type": etype, "start": group[0], "end": group[-1],
                 "hours_outside": round(len(group) * hours_per, 2), "peak": peak,
                 "peak_value": round(seen[peak], target.decimals),
                 **({"beyond_horizon": True} if group[-1] == window[-1] else {})}
        prev_request = PreventionRequest(**{**request.model_dump(include=plain), "timestamp": peak,
                                            "element": name, "element_type": etype, "combine": True})
        prev = _prevention(prev_request, peak, etype, idx, name, _prepared_net(peak, request)[0], None, limits,
                           timestamps, source, time.time(), positions)
        warn = prev.get("warning") or {}
        entry["decide_by"] = warn["start"] if warn.get("seen") else group[0]
        entry["lead_minutes"] = warn.get("lead_minutes", 0)
        if entry["decide_by"] <= window[0]:
            entry["decide_now"] = True
        # The cause: what changed from the last comfortable moment before it.
        calm = timestamps.index(entry["decide_by"]) - 1
        if calm >= 0:
            dec = inv.decompose(_prepared_net(timestamps[calm], request)[0], _prepared_net(peak, request)[0],
                                target, drill=False)
            row = next((f for f in dec.get("factors") or [] if f["factor"] == dec.get("main_cause")), None)
            if row:
                entry["cause"] = {"main_cause": row["factor"], "kind": inv.cause_kind(row),
                                  "share_pct": row["share_pct"], "verdict": row["verdict"],
                                  "against": timestamps[calm]}
        sufficient = next((a for a in prev.get("actions") or [] if a.get("smallest")), None)
        if not sufficient:
            def obstacle(r: dict) -> str:
                given = r.get("as_given") or {}
                return (given.get("reason") or (f"puts {', '.join(given['new_violations'])} outside its limits"
                                                if given.get("new_violations") else "falls short"))
            entry["action"] = None
            entry["no_action"] = ("None of the actions tested keeps it within its limits: " + "; ".join(
                f"{r['action']} — {obstacle(r)}" for r in (prev.get("actions") or [])[:3]
                if not r.get("together")) + ".") if prev.get("actions") else prev.get("message", "")
            out.append(entry)
            continue
        share = sufficient["smallest"]["share_of_action"]
        entry["action"] = {"text": sufficient["smallest"]["action"], "share_of_action": share,
                           **({"together": sufficient["together"]} if sufficient.get("together") else {})}
        if sufficient.get("unit"):
            # The same action, its smallest share, where the forecast errs against
            # it: demand above forecast, and renewable output below it.
            cases = [("demand_higher", f"demand {request.uncertainty_pct:g} % higher",
                      {"load_scaling_factor": request.load_scaling_factor * (1 + request.uncertainty_pct / 100)})]
            if _renewable_rows(probe)[0]:
                cases.append(("renewables_lower", f"renewables {request.uncertainty_pct:g} % lower",
                              {"sgen_scaling_factor": request.sgen_scaling_factor * (1 - request.uncertainty_pct / 100)}))
            entry["action"]["holds_under"] = [
                _holds_under(case, label, prev_request.model_copy(update={
                    **change, "actions": [_scaled_action(sufficient, share)], "combine": False}),
                    peak, etype, idx, name, limits, timestamps, source, positions)
                for case, label, change in cases]
        out.append(entry)

    def line(e: dict) -> str:
        cause = e.get("cause") or {}
        when = (f"at {e['start'][:16]}" if e["start"] == e["end"] else
                f"from {e['start'][:16]} to {e['end'][11:16] if e['end'][:10] == e['start'][:10] else e['end'][:16]}"
                + (" (and beyond the horizon)" if e.get("beyond_horizon") else ""))
        what = (f"{e['element']} {when}"
                + (f" (main cause: {cause['main_cause']}, {cause['share_pct']:.0f} %)" if cause.get("main_cause")
                   else ""))
        if not e.get("action"):
            return f"{what}: no action tested would prevent it"
        under = e["action"].get("holds_under") or []
        fails = [h for h in under if h["holds"] is False]
        tail = ""
        if fails:
            tail = ", but not with " + " or ".join(
                h["label"] + (f" ({h['enough_then']} would)" if h.get("enough_then") else "") for h in fails)
        elif under and all(h["holds"] for h in under):
            tail = ", and still does with " + " or ".join(h["label"] for h in under)
        decide = ("decide now" if e.get("decide_now") else
                  f"decide by {e['decide_by'][:16]}" if e["lead_minutes"] else
                  f"no warning moment before it, so decide before {e['start'][:16]}")
        return (f"{what}: {decide}; {e['action']['text'].rstrip('.')} would prevent it"
                + tail)
    message = (f"From {span}, {basis} expects {len(episodes)} episode(s) outside the limits"
               + (f"; the {len(out)} most severe" if len(episodes) > len(out) else "") + ": "
               + "; ".join(line(e) for e in out) + ".")
    return {**base, "status": "expected", "episodes_found": len(episodes), "episodes": out, "message": message,
            "method": ("Every moment of the horizon solved by AC power flow; each episode's prevention checked "
                       "through its warning and the episode, the smallest sufficient share found by halving, and "
                       "checked again with demand above and renewables below the forecast; its main cause by "
                       "Shapley values against the last "
                       "comfortable moment before the warning."),
            "elapsed_s": round(time.time() - started, 2)}


def _window_ticks(timestamps: list, start: str | None, end: str | None, source: str) -> list[str]:
    lo = _window_index(timestamps, start, "start_timestamp", source, last=False, default=0)
    hi = _window_index(timestamps, end or start, "end_timestamp", source, last=True, default=len(timestamps) - 1)
    if hi < lo:
        raise HTTPException(status_code=400, detail=f"The window ends ({timestamps[hi]}) before it starts "
                                                    f"({timestamps[lo]}).")
    return timestamps[lo:hi + 1]


def _thinned(n: int, most: int) -> list[int]:
    """At most `most` positions out of n, evenly spread, first and last kept."""
    if n <= most:
        return list(range(n))
    return sorted({round(i * (n - 1) / (most - 1)) for i in range(most)})


def _investigate_window(request: InvestigateRequest, started: float) -> dict:
    """A window compared with another: why an element was outside its limits
    for longer (or the grid insecure more often) this week than last."""
    limits = _thresholds_used(request)
    timestamps, _dataset, source = _window_dataset(request.data_source)
    window = _window_ticks(timestamps, request.start_timestamp, request.end_timestamp, source)
    ref_request = request.model_copy(update={"data_source": request.reference_data_source or request.data_source,
                                             "network": request.reference_network or request.network})
    ref_stamps, _rd, ref_source = _window_dataset(ref_request.data_source)
    if request.reference_start_timestamp or request.reference_end_timestamp:
        ref_window = _window_ticks(ref_stamps, request.reference_start_timestamp, request.reference_end_timestamp,
                                   ref_source)
        why = "the window asked for"
    elif _dataset_label(ref_request) != source or _network_name(ref_request) != _network_name(request):
        ref_window = [t for t in window if t in ref_stamps]
        if not ref_window:
            raise HTTPException(status_code=404, detail=f"None of the window's moments is in the {ref_source}.")
        window = [t for t in window if t in set(ref_window)]
        other = (f"the {ref_source}" if _dataset_label(ref_request) != source else
                 "the base network" if _network_name(ref_request) == BASE_NETWORK else
                 f"proposal {_network_name(ref_request)}")
        why = f"{other} over the same window"
    else:
        first = ref_stamps.index(window[0]) if window[0] in ref_stamps else None
        if first is None or first < len(window):
            raise HTTPException(status_code=400, detail="There is no earlier window of the same length to compare "
                                                        "with; give reference_start_timestamp and "
                                                        "reference_end_timestamp.")
        ref_window = ref_stamps[first - len(window):first]
        why = "the window of the same length just before"
    n = min(len(window), len(ref_window))
    keep = _thinned(n, inv.WINDOW_MAX_MOMENTS)
    hours = 0.25
    if len(timestamps) > 1:
        hours = max((pd.Timestamp(timestamps[1]) - pd.Timestamp(timestamps[0])).total_seconds() / 3600, 1e-6)
    hours *= n / len(keep)                       # each moment prepared stands for the ones between
    probe, _ = _prepared_net(window[0], request)
    outage = _outage_of(probe, request.outage)
    ref_outage = outage if request.reference_outage is None else _outage_of(probe, request.reference_outage)
    whole = not request.element or request.element.strip().lower() in _GRID
    if whole:
        name, etype = "the grid", "grid"
        tick = inv.violations_target(limits)
    else:
        etype, idx, name = _investigated_element(probe, request.element, request.element_type)
        tick = inv.element_target(etype, idx, name, _element_buses(probe, etype, idx), limits)
    pairs = [(_state_net(ref_window[i], ref_request, ref_outage), _state_net(window[i], request, outage))
             for i in keep]
    # How many moments each window spent outside the limits (for the grid: with
    # any element outside), counted on the moments prepared.
    outside_moments = {"reference": 0, "current": 0}
    for ref_net, cur_net in pairs:
        for side, net in (("reference", ref_net), ("current", cur_net)):
            solo = copy.deepcopy(net)
            if inv._solve(solo):
                value = tick.metric(solo)
                outside_moments[side] += int(value is not None and not tick.within(value))
    if whole:
        aggregate, quantity, unit = "violations", "violation_hours", "element-hours outside limits"
    else:
        # Exceedance when it was outside its limits in either window; otherwise its average.
        if outside_moments["reference"] or outside_moments["current"]:
            aggregate = "exceedance"
            quantity, unit = (("exceedance_pu_h", "p.u.·h outside limits") if etype == "bus"
                              else ("exceedance_pct_h", "%·h outside limits"))
        else:
            aggregate = "mean"
            quantity, unit = (("mean_vm_pu", "p.u. (average)") if etype == "bus"
                              else ("mean_loading_percent", "% (average)"))
    dec = inv.decompose_window(pairs, tick, aggregate, hours, hypotheses=request.hypotheses)
    span = lambda w: f"{str(w[0])[:16]} to {str(w[n - 1])[:16]}"  # noqa: E731
    symptom = {"label": span(window) + (f" after losing {outage[2]}" if outage else ""),
               "start": window[0], "end": window[n - 1], "value": round(dec.get("value", 0.0), tick.decimals + 1),
               "violated": aggregate != "mean" and dec.get("value", 0.0) > 1e-9, "data_source": source,
               "network": _network_name(request), "moments_outside_limits": outside_moments["current"],
               "hours_outside_limits": round(outside_moments["current"] * hours, 2)}
    reference = {"label": span(ref_window) + (f" after losing {ref_outage[2]}" if ref_outage else ""),
                 "start": ref_window[0], "end": ref_window[n - 1], "why": why,
                 "value": round(dec.get("reference_value", 0.0), tick.decimals + 1), "data_source": ref_source,
                 "network": _network_name(ref_request), "moments_outside_limits": outside_moments["reference"],
                 "hours_outside_limits": round(outside_moments["reference"] * hours, 2)}
    result = {"timestamp": window[0], "data_source": source, "thresholds_used": limits, "mode": "window",
              "element": name, "element_type": etype, "symptom": symptom, "reference": reference,
              "quantity": quantity, "unit": unit, "moments_in_window": n,
              **({"outage": outage[2]} if outage else {}),
              **{k: v for k, v in dec.items() if k not in ("value", "reference_value", "aggregate")}}
    if "change" in result:
        result["change"] = round(result["change"], tick.decimals + 1)
    solved = result.get("moments_solved", len(keep))
    if solved < n:
        result["thinned"] = (f"{solved} of the {n} moment pairs were solved, evenly spread, each standing for the "
                             "ones around it.")
    result["message"] = inv.sentence(result) if dec["status"] == "explained" else dec.get("reason", "")
    if request.classical:
        result["classical"] = {"not_applicable": "The classical views are computed for one moment, not over a "
                                                 "window; investigate a moment of the window to see them."}
    result["method"] = _INVESTIGATION_METHOD + " Over a window, every combination solves every moment pair."
    result["elapsed_s"] = round(time.time() - started, 2)
    return result


# ---------------------------------------------------------------------------
# Network proposals (sandbox)
#
# A proposal is the base network plus an ordered list of edits (`sandbox.py`).
# These endpoints create, edit, list and discard proposals and compare one
# with the base. Every analysis endpoint studies a proposal when its request
# names it in `network`; the base itself is never modified.
# ---------------------------------------------------------------------------

class ProposalEditRequest(BaseModel):
    """Create a proposal or append edits to it.

    proposal : str
        Its id — letters, digits, `_` and `-`, e.g. "dc_bus9". Created when
        it does not exist yet.
    edits : list[dict]
        Edits in order, each with an `op` (see `sandbox.OPS`).
    replace : bool
        True replaces the proposal's edits instead of appending to them.
    """
    proposal: str
    edits: list[dict] = []
    replace: bool = False


class CompareNetworksRequest(_NoOption, GridRequest):
    """Run one study on the base and on a proposal at the same operating point.

    proposal : str
        The proposal compared with the base.
    study : str
        "rsa" (security assessment), "n1" (all single outages), "opf" (the
        deterministic flexibility OPF: can a corrective dispatch restore
        security, and what does it take) or "scan" (the security assessment
        at every tick of a window, on both networks).
    start_timestamp / end_timestamp : str | None
        scan: the window (prefix match); the whole dataset by default.
    step_size : int | None
        scan: every Nth tick. By default every tick, thinned only when the
        window holds more than `_SCAN_MAX_TICKS`, and the result says so.
    against : str | None
        Compare with this proposal instead of the base ("is B better than A?").
        In the result, "base" is then that proposal; `compared_with` says so.
    proposals : list[str] | None
        Several proposals, each compared with the base (or `against`) in the
        same study at the same operating point, plus a ranking table. Takes
        the place of `proposal`.
    """
    proposal: str = ""
    study: str = "rsa"
    against: str | None = None
    proposals: list[str] | None = None
    start_timestamp: str | None = None
    end_timestamp: str | None = None
    step_size: int | None = None


# A comparison over time runs the full assessment twice per tick (~20 ms each
# on the 14-bus case); above this many ticks the window is thinned and the
# result says so, rather than running for minutes on a year of data.
_SCAN_MAX_TICKS = 700


def _proposal_view(name: str) -> dict:
    p = _proposals()[name]
    return {"id": name, "edits": p["edits"], "edits_hash": p["hash"],
            "summary": p["summary"], "created": p["created"], "updated": p["updated"],
            **({"cim": {"summary": p.get("cim_summary"), "translation": p.get("cim_translation")}}
               if p.get("cim_difference") else {"cim": {"error": p.get("cim_error")}} if p.get("cim_error") else {})}


def _check_profiles_now(net, name: str) -> list[str]:
    """Run every added element's profile at the current measurement tick and
    the first forecast tick, so a profile that cannot be followed (a load
    following a bus with no measured demand, a pv unit on a dataset without
    production) is refused when it is created, not at the first study."""
    checked = []
    for source in ("measurements", "forecasts"):
        try:
            ts = _resolve_tick(source, None)
        except HTTPException:
            continue  # that dataset is not loaded
        meas = prepare_measurement_df(_lookup_measurement_df(ts, source))
        _assign_tick(copy.deepcopy(net), meas, ts, _resolve_dataset(source)[1])
        checked.append(f"{source} at {ts}")
    return checked


@app.get("/api/proposals")
async def list_proposals():
    """Every proposal, oldest first."""
    return {"proposals": [_proposal_view(n) for n in list(_proposals())]}


@app.post("/api/proposals/edit")
@_off_event_loop
async def edit_proposal(request: ProposalEditRequest):
    """Create a proposal or add edits to it; nothing is stored unless the
    whole edit list applies to the base and every profile can be followed."""
    name = request.proposal.strip()
    if not _PROPOSAL_ID.match(name) or name == BASE_NETWORK:
        raise HTTPException(status_code=400, detail=(
            f"Invalid proposal id {request.proposal!r}: use up to 48 letters, digits, "
            "'_' or '-', starting with a letter or digit (and not 'base')."))
    base = app_data.get("net")
    if base is None:
        raise HTTPException(status_code=503, detail="No network loaded yet.")
    existing = _proposals().get(name)
    previous = [] if (existing is None or request.replace) else list(existing["edits"])
    incoming = _include_proposals(name, list(request.edits))
    if not incoming and not previous:
        raise HTTPException(status_code=400, detail="A proposal needs at least one edit.")
    try:
        net, canonical = sb.materialise(base, sb.upgrade_stored(previous) + incoming)
    except sb.EditQuestion as exc:
        # Not an error to report: a decision to put to the operator.
        raise HTTPException(status_code=400, detail={
            "needs_operator": True, "edit": (exc.edit - len(previous)) if exc.edit else None,
            "question": exc.question.split(": ", 1)[-1], "options": exc.options,
            "instruction": "Ask the operator this question with these options; do not choose for them. "
                           "Build the edit once they answer."})
    except sb.EditError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    checked = _check_profiles_now(net, name)
    assumed = _assumed_defaults(net, incoming, canonical[len(previous):])

    now = time.strftime("%Y-%m-%d %H:%M:%S")
    _proposals()[name] = {
        "id": name, "edits": canonical, "hash": sb.edits_hash(canonical),
        "summary": sb.summary(net, canonical),
        "created": existing["created"] if existing else now, "updated": now,
        **_cim_record(name, base, net, canonical),
    }
    app_data.setdefault("_proposal_cache", {}).pop(name, None)
    _save_proposals()
    return {**_proposal_view(name), "status": "created" if existing is None else "updated",
            "profiles_checked": checked,
            **({"assumed": assumed} if assumed else {})}


def _include_proposals(name: str, edits: list) -> list:
    """Expand each `include_proposal` edit into that proposal's stored edits,
    in place — "A + B" is a proposal of A's edits followed by B's. The copies
    are independent: a later change to A does not change this proposal."""
    out = []
    for raw in edits:
        if not (isinstance(raw, dict) and raw.get("op") == "include_proposal"):
            out.append(raw)
            continue
        other = str(raw.get("proposal") or "").strip()
        if other == name:
            raise HTTPException(status_code=400, detail="include_proposal: a proposal cannot include itself.")
        if other not in _proposals():
            raise HTTPException(status_code=400, detail=(
                f"include_proposal: no proposal {other!r}. Proposals: {sorted(_proposals()) or 'none'}."))
        out.extend(sb.upgrade_stored(copy.deepcopy(_proposals()[other]["edits"])))
    return out


def _assumed_defaults(net, raw_edits: list, canonical: list) -> list[dict]:
    """Every value the edit tool filled in that the request did not give —
    to be stated to the operator, who can change any of them."""
    out = []
    for n, (raw, edit) in enumerate(zip(raw_edits, canonical), start=1):
        # A field left blank in a filled-in form is not given: its default is said.
        given = set(sb._without_blanks(raw)) if isinstance(raw, dict) else set()
        filled = {k: v for k, v in edit.items() if k not in given and k != "op"}
        if filled:
            out.append({"edit": n, "description": sb.describe(net, edit), "defaults": filled})
    return out


@app.delete("/api/proposals/{name}")
async def discard_proposal(name: str):
    """Discard a proposal. The base is unaffected."""
    if name not in _proposals():
        raise HTTPException(status_code=404, detail=f"No proposal {name!r}.")
    del _proposals()[name]
    app_data.setdefault("_proposal_cache", {}).pop(name, None)
    _save_proposals()
    return {"status": "discarded", "id": name, "remaining": list(_proposals())}


@app.delete("/api/proposals/{name}/edits/{position}")
@_off_event_loop
async def remove_proposal_edit(name: str, position: int):
    """Remove one edit (1-based). The rest must still apply; the last edit's
    removal discards the proposal."""
    if name not in _proposals():
        raise HTTPException(status_code=404, detail=f"No proposal {name!r}.")
    edits = list(_proposals()[name]["edits"])
    if not 1 <= position <= len(edits):
        raise HTTPException(status_code=400, detail=f"{name!r} has edits 1–{len(edits)}.")
    del edits[position - 1]
    if not edits:
        return await discard_proposal(name)
    return await edit_proposal(ProposalEditRequest(proposal=name, edits=edits, replace=True))


def _rsa_digest(r: dict) -> dict:
    volts = [v["vm_pu"] for v in r.get("all_voltages", []) if v.get("vm_pu") is not None]
    lines = [x["loading_percent"] for x in r.get("all_line_loading", []) if x.get("loading_percent") is not None]
    trafos = [x["loading_percent"] for x in r.get("all_trafo_loading", []) if x.get("loading_percent") is not None]
    return {
        "secure": r.get("secure"), "total_violations": r.get("total_violations"),
        "min_vm_pu": min(volts) if volts else None, "max_vm_pu": max(volts) if volts else None,
        "max_line_loading_pct": max(lines) if lines else None,
        "max_trafo_loading_pct": max(trafos) if trafos else None,
        "total_load_mw": r.get("total_load_mw"), "slack_import_mw": r.get("slack_import_mw"),
    }


def _violation_keys(rows: list[dict], with_cause: bool = False) -> set:
    def name(v):
        # The RSA names the element in `element`, the N-1 sweep in
        # `element_name`; a missing name used to come out as "None".
        for key in ("element", "element_name", "bus_name", "line_name", "trafo_name"):
            if v.get(key) not in (None, ""):
                return str(v[key])
        index = v.get("element_index", v.get("violation_element_index"))
        return f"{v.get('violation_type', 'element')} {index}"
    return {((v.get("outage_cause"),) if with_cause else ()) + (v.get("violation_type"), name(v))
            for v in rows}


def _largest_changes(base_rows, prop_rows, key, value, n=5):
    b = {x[key]: x[value] for x in base_rows if x.get(value) is not None}
    p = {x[key]: x[value] for x in prop_rows if x.get(value) is not None}
    deltas = [(k, b[k], p[k], p[k] - b[k]) for k in b.keys() & p.keys()]
    deltas.sort(key=lambda t: abs(t[3]), reverse=True)
    return [{"element": k, "base": round(vb, 4), "proposal": round(vp, 4), "change": round(d, 4)}
            for k, vb, vp, d in deltas[:n] if abs(d) > 1e-6]


async def _compare_one_network(request: CompareNetworksRequest, study: str, name: str,
                               *, base_cache: dict | None = None) -> dict:
    """Compare one proposal `name` against `_reference(request)`, reusing
    `base_cache` when comparing several proposals so the reference study runs once."""
    if study == "scan":
        return _compare_over_time(request, name, base_cache=base_cache)
    if study == "opf":
        return await _compare_opf(request, name, base_cache=base_cache)
    ts = _resolve_tick(request.data_source, request.timestamp)
    runner = run_security_assessment if study == "rsa" else simulate_all_contingencies

    results = {}
    for label, network in (("base", _reference(request)), ("proposal", name)):
        if label == "base" and base_cache is not None and "base" in base_cache:
            results["base"] = base_cache["base"]
            results["base_added"] = base_cache.get("base_added")
            continue
        req = GridRequest(**request.model_dump(exclude={"proposal", "study", "network", "against",
                                                        "proposals", "timestamp", "data_source"}),
                          network=network, timestamp=ts, data_source=request.data_source)
        _tick_report.first = None
        results[label] = await runner(req)
        results[label + "_added"] = getattr(_tick_report, "first", None)
        if label == "base" and base_cache is not None:
            base_cache["base"] = results["base"]
            base_cache["base_added"] = results["base_added"]
    base, prop = results["base"], results["proposal"]

    out = {"study": study, "timestamp": ts, "data_source": _dataset_label(request),
           "thresholds_used": _thresholds_used(request),
           "load_scaling_factor": request.load_scaling_factor,
           "network": {**_proposal_card(name), "compared_with": _reference(request)}}
    if results["proposal_added"]:
        out["network"]["added_elements_at_tick"] = results["proposal_added"]
    if study == "rsa":
        kb, kp = _violation_keys(base.get("violations", [])), _violation_keys(prop.get("violations", []))
        digest_b, digest_p = _rsa_digest(base), _rsa_digest(prop)
        out.update({
            "base": digest_b, "proposal": digest_p,
            # Stated, so the answer quotes them rather than subtracting two
            # rounded figures (16.96 written over a computed 16.97).
            "changes": {k: round(digest_p[k] - digest_b[k], 4)
                        for k in ("total_load_mw", "slack_import_mw", "min_vm_pu", "max_vm_pu",
                                  "max_line_loading_pct", "max_trafo_loading_pct")
                        if isinstance(digest_b.get(k), (int, float)) and isinstance(digest_p.get(k), (int, float))},
            "new_violations": [{"type": t, "element": e} for t, e in sorted(kp - kb)],
            "resolved_violations": [{"type": t, "element": e} for t, e in sorted(kb - kp)],
            "largest_voltage_changes": _largest_changes(
                base.get("all_voltages", []), prop.get("all_voltages", []), "bus_name", "vm_pu"),
            "largest_line_loading_changes": _largest_changes(
                base.get("all_line_loading", []), prop.get("all_line_loading", []),
                "line_name", "loading_percent"),
            "largest_trafo_loading_changes": _largest_changes(
                base.get("all_trafo_loading", []), prop.get("all_trafo_loading", []),
                "trafo_name", "loading_percent"),
            # Buses the proposal built have no base value to subtract; their
            # voltage is reported as it is.
            "added_buses": [
                {"bus": v["bus_name"], "vm_pu": v["vm_pu"]}
                for v in prop.get("all_voltages", [])
                if v["bus_name"] not in {b["bus_name"] for b in base.get("all_voltages", [])}],
        })
    else:
        keys = ("system_n1_secure", "total_outages_tested", "total_outages_causing_violations",
                "total_violations", "n_non_converged_outages", "non_converged_outages")
        kb = _violation_keys(base.get("violations", []), with_cause=True)
        kp = _violation_keys(prop.get("violations", []), with_cause=True)
        out.update({
            "base": {k: base.get(k) for k in keys}, "proposal": {k: prop.get(k) for k in keys},
            "new_violations": [{"outage": c, "type": t, "element": e} for c, t, e in sorted(kp - kb, key=str)],
            "resolved_violations": [{"outage": c, "type": t, "element": e} for c, t, e in sorted(kb - kp, key=str)],
        })
    return out


@app.post("/api/proposals/compare")
@_off_event_loop
async def compare_networks(request: CompareNetworksRequest):
    """The same study on the base and on a proposal, at the same operating
    point (one timestamp, one dataset, the same limits and stress factors),
    and the difference. Two separate calls could land on two different ticks;
    one call cannot."""
    study = (request.study or "rsa").strip().lower()
    if study not in ("rsa", "n1", "opf", "scan"):
        raise HTTPException(status_code=400, detail="study must be 'rsa', 'n1', 'opf' or 'scan'.")
    ref = _reference(request)
    if ref != BASE_NETWORK and ref not in _proposals():
        raise HTTPException(status_code=400, detail=f"against: no proposal {ref!r}. Existing: {sorted(_proposals())}.")
    if request.proposals:
        return await _compare_several(request, study)
    name = (request.proposal or "").strip()
    if name in ("", BASE_NETWORK):
        raise HTTPException(status_code=400, detail="Name a proposal to compare with the base.")
    if name not in _proposals():
        raise HTTPException(status_code=400, detail=f"No proposal {name!r}. Existing: {sorted(_proposals())}.")
    if name == ref:
        raise HTTPException(status_code=400, detail=f"{name!r} cannot be compared with itself.")
    return await _compare_one_network(request, study, name)


def _reference(request: CompareNetworksRequest) -> str:
    """The network a proposal is compared with: the base, or `against`."""
    return (request.against or "").strip() or BASE_NETWORK


_COMPARE_MAX_PROPOSALS = 6
# Per study, the figures a ranking of several proposals puts side by side.
_RANK_FIELDS = {
    "rsa": ("total_load_mw", "slack_import_mw", "min_vm_pu", "max_vm_pu", "max_line_loading_pct",
            "max_trafo_loading_pct", "secure", "total_violations"),
    "n1": ("system_n1_secure", "total_outages_causing_violations", "total_violations",
           "n_non_converged_outages"),
}


async def _compare_several(request: CompareNetworksRequest, study: str) -> dict:
    """Each proposal against the same reference, one study, one operating
    point; the full comparison of each plus a table to rank them by."""
    names = list(dict.fromkeys(n.strip() for n in request.proposals if n and n.strip()))
    unknown = [n for n in names if n not in _proposals()]
    if unknown:
        raise HTTPException(status_code=400, detail=f"No proposal {unknown}. Existing: {sorted(_proposals())}.")
    names = [n for n in names if n != _reference(request)]
    if not names:
        raise HTTPException(status_code=400, detail="Name at least one proposal other than the reference.")
    if len(names) > _COMPARE_MAX_PROPOSALS:
        raise HTTPException(status_code=400, detail=(
            f"Compare up to {_COMPARE_MAX_PROPOSALS} proposals at once ({len(names)} given)."))
    if study != "scan" and request.timestamp is None:
        # One tick for all: "latest" must not move between the comparisons.
        request = request.model_copy(update={"timestamp": _resolve_tick(request.data_source, None)})
    base_cache: dict = {}
    comparisons = []
    for n in names:
        comparisons.append(
            await _compare_one_network(
                request.model_copy(update={"proposal": n, "proposals": None}),
                study, n, base_cache=base_cache,
            )
        )
    first = comparisons[0]
    table = [{"network": _reference(request), "role": "reference",
              **{k: first["base"].get(k) for k in _RANK_FIELDS.get(study, first["base"].keys())}}]
    for n, c in zip(names, comparisons):
        row = {"network": n, "role": "proposal",
               **{k: c["proposal"].get(k) for k in _RANK_FIELDS.get(study, c["proposal"].keys())}}
        if "new_violations" in c:
            row["new_violations"] = len(c["new_violations"]) if isinstance(c["new_violations"], list) \
                else c["new_violations"]
            row["resolved_violations"] = len(c["resolved_violations"]) \
                if isinstance(c["resolved_violations"], list) else c["resolved_violations"]
        table.append(row)
    return {"study": study, "several": True, "compared_with": _reference(request),
            "timestamp": first.get("timestamp"), "data_source": first.get("data_source"),
            "proposals": names, "table": table, "comparisons": comparisons}


def _compare_over_time(request: CompareNetworksRequest, name: str, *, base_cache: dict | None = None) -> dict:
    """The security assessment on the base and on proposal `name` at every
    tick of one window, with the same dataset, limits and stress factors.

    What a single moment cannot show: at how many ticks the proposal violates
    where the base does not (and the reverse), which elements, for how long,
    and its worst moments — the hour to take an N-1 screen to next.
    """
    timestamps, _dataset, label = _window_dataset(request.data_source)
    if not timestamps:
        raise HTTPException(status_code=400, detail=f"No {label} loaded.")
    start = _window_index(timestamps, request.start_timestamp, "start_timestamp", label,
                          last=False, default=0)
    end = _window_index(timestamps, request.end_timestamp, "end_timestamp", label,
                        last=True, default=len(timestamps) - 1) + 1
    if end <= start:
        raise HTTPException(status_code=400, detail="end_timestamp is before start_timestamp.")
    if request.step_size is not None and request.step_size < 1:
        raise HTTPException(status_code=400, detail="step_size must be at least 1.")
    span = end - start
    step = request.step_size or max(1, math.ceil(span / _SCAN_MAX_TICKS))
    ticks = [timestamps[i] for i in range(start, end, step)]

    common = request.model_dump(exclude={"proposal", "study", "network", "timestamp", "data_source",
                                         "start_timestamp", "end_timestamp", "step_size", "against",
                                         "proposals"})
    requests = {label_: GridRequest(**common, network=network, timestamp=None,
                                    data_source=request.data_source)
                for label_, network in (("base", _reference(request)), ("proposal", name))}

    def keys(rows):
        return {(v.get("violation_type"), str(v.get("element"))): v.get("value") for v in rows}

    per = {"base": [], "proposal": []}
    if base_cache is not None and "scan_base" in base_cache:
        per["base"] = base_cache["scan_base"]
        sides = [("proposal", requests["proposal"])]
    else:
        sides = list(requests.items())
    for ts in ticks:
        for side, req in sides:
            try:
                r = _run_rsa_snapshot(ts, req)
            except HTTPException as exc:
                if exc.status_code != 503:      # 503 = power flow did not converge here
                    raise
                per[side].append(None)
                continue
            volts = [v["vm_pu"] for v in r.get("all_voltages", []) if v.get("vm_pu") is not None]
            lines = [x["loading_percent"] for x in r.get("all_line_loading", [])
                     if x.get("loading_percent") is not None]
            trafos = [x["loading_percent"] for x in r.get("all_trafo_loading", [])
                      if x.get("loading_percent") is not None]
            per[side].append({"violations": keys(r.get("violations", [])),
                              "min_vm": min(volts) if volts else None,
                              "max_vm": max(volts) if volts else None,
                              "max_line": max(lines) if lines else None,
                              "max_trafo": max(trafos) if trafos else None,
                              "slack": r.get("slack_import_mw")})
    if base_cache is not None and "scan_base" not in base_cache:
        base_cache["scan_base"] = per["base"]

    def worst(side, field, highest=True):
        pairs = [(row[field], ts) for row, ts in zip(per[side], ticks)
                 if row is not None and row[field] is not None]
        if not pairs:
            return None
        best, at = (max if highest else min)(pairs)
        return {"timestamp": at, "value": round(best, 4)}

    def digest(side):
        rows = per[side]
        return {
            "ticks_with_violations": sum(1 for r in rows if r and r["violations"]),
            "non_converged_ticks": sum(1 for r in rows if r is None),
            "worst_min_vm": worst(side, "min_vm", highest=False),
            "worst_max_vm": worst(side, "max_vm"),
            "worst_line_loading": worst(side, "max_line"),
            "worst_trafo_loading": worst(side, "max_trafo"),
            "max_slack_import": worst(side, "slack"),
        }

    def differences(a, b):
        """Elements violating on `b` at ticks where they do not on `a`."""
        found: dict = {}
        for ts, ra, rb in zip(ticks, per[a], per[b]):
            if rb is None:
                continue
            before = ra["violations"] if ra else {}
            for key, val in rb["violations"].items():
                if key in before:
                    continue
                entry = found.setdefault(key, {"type": key[0], "element": key[1], "ticks": 0,
                                               "first": ts, "worst_value": val})
                entry["ticks"] += 1
                if val is not None and entry["worst_value"] is not None:
                    low = key[0] == "bus_vm_pu" and val < 1.0
                    entry["worst_value"] = min(entry["worst_value"], val) if low else \
                        max(entry["worst_value"], val)
        out = sorted(found.values(), key=lambda e: -e["ticks"])
        for e in out:
            if isinstance(e["worst_value"], float):
                e["worst_value"] = round(e["worst_value"], 4)
        return out[:15]

    def only(a, b):
        hits = [ts for ts, ra, rb in zip(ticks, per[a], per[b])
                if rb and rb["violations"] and not (ra and ra["violations"])]
        return {"count": len(hits), "first": hits[:10]}

    def column(side, field):
        return [None if r is None or r[field] is None else round(r[field], 4) for r in per[side]]

    proposal_digest = digest("proposal")
    next_hour = (proposal_digest["worst_min_vm"] or proposal_digest["worst_line_loading"] or {}).get("timestamp")
    out = {
        "study": "scan", "data_source": _dataset_label(request),
        "thresholds_used": _thresholds_used(request),
        "load_scaling_factor": request.load_scaling_factor,
        "window": {"start": ticks[0], "end": ticks[-1], "ticks_scanned": len(ticks),
                   "step": step, "ticks_in_window": span,
                   **({"note": f"every {step}th tick: the window holds {span} ticks; narrow it or "
                               "set step_size to scan every tick"} if step > 1 and not request.step_size
                      else {})},
        "network": {**_proposal_card(name), "compared_with": _reference(request)},
        "base": digest("base"), "proposal": proposal_digest,
        "ticks_violating_only_on_proposal": only("base", "proposal"),
        "ticks_violating_only_on_base": only("proposal", "base"),
        "new_violations": differences("base", "proposal"),
        "resolved_violations": differences("proposal", "base"),
        "suggested_next": (f"An N-1 screen of the proposal at {next_hour} (its worst moment in the window)."
                           if next_hour else None),
        # For the chart; the model is sent the summary above, not these.
        "series": {"timestamps": ticks,
                   "base_min_vm": column("base", "min_vm"), "proposal_min_vm": column("proposal", "min_vm"),
                   "base_max_line_loading": column("base", "max_line"),
                   "proposal_max_line_loading": column("proposal", "max_line"),
                   "base_violations": [None if r is None else len(r["violations"]) for r in per["base"]],
                   "proposal_violations": [None if r is None else len(r["violations"])
                                           for r in per["proposal"]]},
    }
    first = getattr(_tick_report, "first", None)
    if first:
        out["network"]["added_elements_at_tick"] = first
    return out


def _opf_digest(r: dict) -> dict:
    """What a flexibility OPF result says, in comparable figures."""
    acts = r.get("activated_resources") or []
    units = [a for a in acts if a.get("type") != "External Grid"]

    def moved(a, key):
        new, base = a.get(f"{key}_new"), a.get(f"{key}_base")
        return abs(float(new) - float(base)) if isinstance(new, (int, float)) and isinstance(base, (int, float)) else 0.0

    grid = next((a for a in acts if a.get("type") == "External Grid"), {})
    volts = [v["vm_pu"] for v in r.get("bus_voltages_post_opf") or []
             if isinstance(v, dict) and isinstance(v.get("vm_pu"), (int, float))]
    out = {
        "status": r.get("status"), "feasible": r.get("feasible"),
        "units_moved": sum(1 for a in units if moved(a, "Pg") > 1e-3 or moved(a, "Qg") > 1e-3),
        "redispatch_mw": round(sum(moved(a, "Pg") for a in units), 4),
        "reactive_redispatch_mvar": round(sum(moved(a, "Qg") for a in units), 4),
        "grid_import_before_mw": grid.get("Pg_base"), "grid_import_after_mw": grid.get("Pg_new"),
        "min_vm_after": min(volts) if volts else None, "max_vm_after": max(volts) if volts else None,
    }
    diagnosis = r.get("infeasibility_diagnosis")
    if not r.get("feasible"):
        out["why_not"] = (diagnosis or {}).get("explanation") or r.get("message")
    return out


async def _compare_opf(request: CompareNetworksRequest, name: str, *, base_cache: dict | None = None) -> dict:
    """The deterministic flexibility OPF on the base and on a proposal at one
    operating point: whether a corrective dispatch exists on each, what it
    takes, and how each unit's dispatch differs."""
    ts = _resolve_tick(request.data_source, request.timestamp)
    # The comparison must not leave the proposal's dispatch as "the last one".
    last = (app_data.get("last_dispatch_result"), app_data.get("last_dispatch_timestamp"),
            app_data.get("last_dispatch_context"))
    results = {}
    try:
        for label, network in (("base", _reference(request)), ("proposal", name)):
            if label == "base" and base_cache is not None and "opf_base" in base_cache:
                results["base"] = base_cache["opf_base"]
                results["base_added"] = base_cache.get("opf_base_added")
                continue
            req = FlexibilityRequest(
                timestamp=ts, data_source=request.data_source, network=network,
                load_scaling_factor=request.load_scaling_factor,
                opf_vm_upper=request.vm_upper_pu, opf_vm_lower=request.vm_lower_pu)
            _tick_report.first = None
            results[label] = await optimise_flexibility(req)
            results[label + "_added"] = getattr(_tick_report, "first", None)
            if label == "base" and base_cache is not None:
                base_cache["opf_base"] = results["base"]
                base_cache["opf_base_added"] = results["base_added"]
    finally:
        (app_data["last_dispatch_result"], app_data["last_dispatch_timestamp"],
         app_data["last_dispatch_context"]) = last
    base, prop = _opf_digest(results["base"]), _opf_digest(results["proposal"])

    def by_unit(r):
        return {a["element"]: a for a in r.get("activated_resources") or []
                if a.get("type") != "External Grid" and a.get("element")}

    def delta(a, key):
        if not a:
            return 0.0
        new, old = a.get(f"{key}_new"), a.get(f"{key}_base")
        return round(float(new) - float(old), 4) if isinstance(new, (int, float)) and isinstance(old, (int, float)) else 0.0

    ub, up = by_unit(results["base"]), by_unit(results["proposal"])
    units = []
    for element in sorted(set(ub) | set(up)):
        row = {"element": element,
               "base_dP_mw": delta(ub.get(element), "Pg"), "proposal_dP_mw": delta(up.get(element), "Pg"),
               "base_dQ_mvar": delta(ub.get(element), "Qg"), "proposal_dQ_mvar": delta(up.get(element), "Qg")}
        if any(abs(v) > 1e-3 for k, v in row.items() if k != "element"):
            units.append(row)
    units.sort(key=lambda r: -max(abs(r["proposal_dP_mw"] - r["base_dP_mw"]),
                                  abs(r["proposal_dQ_mvar"] - r["base_dQ_mvar"])))
    numeric = ("units_moved", "redispatch_mw", "reactive_redispatch_mvar", "grid_import_after_mw")
    out = {
        "study": "opf", "timestamp": ts, "data_source": _dataset_label(request),
        "thresholds_used": _thresholds_used(request), "load_scaling_factor": request.load_scaling_factor,
        "network": {**_proposal_card(name), "compared_with": _reference(request)},
        "base": base, "proposal": prop,
        "changes": {k: round(prop[k] - base[k], 4) for k in numeric
                    if isinstance(prop.get(k), (int, float)) and isinstance(base.get(k), (int, float))},
        "units": units[:12],
    }
    if results["proposal_added"]:
        out["network"]["added_elements_at_tick"] = results["proposal_added"]
    return out
