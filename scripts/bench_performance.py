"""Reproducible performance benchmark for CONDUCTOR (Phase 1 & Phase 2).

Measures wall times, solve counts, and prompt/schema token footprint across
IEEE 30, CIGRE MV, and SmallGrid CGMES without external LLM API calls.

Usage:
    python scripts/bench_performance.py
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))


def _timeit(fn):
    t0 = time.perf_counter()
    res = fn()
    return time.perf_counter() - t0, res


def bench_prompt_and_schemas() -> dict:
    from llm_agent.agent.providers.schema import to_json_schema_tools
    from llm_agent.agent.system_prompt import SYSTEM_PROMPT
    from llm_agent.agent.tool_schemas import TOOLS

    sp_chars = len(SYSTEM_PROMPT)
    t_cold, js = _timeit(lambda: to_json_schema_tools(TOOLS))
    t_warm, _ = _timeit(lambda: to_json_schema_tools(TOOLS))
    ts_chars = len(json.dumps(js))
    tot = sp_chars + ts_chars
    return {
        "system_prompt_chars": sp_chars,
        "system_prompt_est_tokens": sp_chars // 4,
        "tool_schemas_chars": ts_chars,
        "tool_schemas_est_tokens": ts_chars // 4,
        "total_chars": tot,
        "total_est_tokens": tot // 4,
        "to_json_schema_cold_ms": round(t_cold * 1000, 3),
        "to_json_schema_warm_ms": round(t_warm * 1000, 3),
    }


def bench_map_batching() -> dict:
    import pandapower.networks as pn
    from backend import semantics
    from llm_agent.agent import layer_map as lm
    from llm_agent.agent import network_map as nm
    from llm_agent.agent.renderers import render_network_map

    net = pn.case30()
    payload = {
        "name": "IEEE 30",
        "buses": [{"index": int(i), "name": str(r["name"] or f"Bus {i}"), "vn_kv": float(r["vn_kv"]),
                   "in_service": True} for i, r in net.bus.iterrows()],
        "branches": [{"index": int(i), "name": str(r["name"] or f"L{i}"), "from_bus": int(r.from_bus),
                      "to_bus": int(r.to_bus), "kind": "line", "in_service": True} for i, r in net.line.iterrows()],
        "external_grids": [{"bus": int(net.ext_grid.bus.iloc[0])}],
    }
    net_map = nm.from_payload(payload)
    pos = nm.compute_layout(net_map)
    fig_net = render_network_map(net_map, pos)
    layer = semantics.build(net)
    fig_layer = lm.render_layer_map(net_map, pos, layer, "feeder")
    return {
        "n_edges": len(net_map.edges),
        "network_map_traces": len(fig_net.data),
        "layer_map_traces": len(fig_layer.data),
    }


def bench_backend() -> dict:
    os.environ.setdefault("GRID_PROFILE", "pglib_case30")
    import pandapower as pp
    import pandapower.networks as pn
    from fastapi.testclient import TestClient

    import main_backend as mb
    from backend import attribution_engine as ae
    from backend import cim_model, semantics

    out: dict = {}

    # 1. Semantics build cold vs warm
    net30 = pn.case30()
    pp.runpp(net30)
    semantics._STRUCT_CACHE.clear()
    t_sem_cold, _ = _timeit(lambda: semantics.build(net30))
    t_sem_warm, _ = _timeit(lambda: semantics.build(net30))
    out["semantics_ieee30_cold_ms"] = round(t_sem_cold * 1000, 2)
    out["semantics_ieee30_warm_ms"] = round(t_sem_warm * 1000, 2)

    # 2. CGMES SmallGrid zip read cold vs cached
    cgmes_dir = ROOT / "tests" / "fixtures" / "cgmes"
    zips = sorted(cgmes_dir.glob("*.zip")) if cgmes_dir.exists() else []
    if zips:
        cim_model._MODEL_CACHE.clear()
        t_cim_cold, _ = _timeit(lambda: cim_model.CimModel.read_cached(zips[0]))
        t_cim_warm, _ = _timeit(lambda: cim_model.CimModel.read_cached(zips[0]))
        out["cgmes_read_file"] = zips[0].name
        out["cgmes_read_cold_ms"] = round(t_cim_cold * 1000, 2)
        out["cgmes_read_warm_ms"] = round(t_cim_warm * 1000, 4)

    # 3. Attribution (analytical Jacobian vs finite difference)
    net_attr = pn.case30()
    net_attr.load["p_mw"] *= 1.5
    pp.runpp(net_attr)
    t_jac, r_jac = _timeit(lambda: ae.attribute_violations(net_attr, "nominal", vm_lower=0.95, vm_upper=1.05))
    out["attribution_jacobian_ms"] = round(t_jac * 1000, 2)
    out["attribution_power_flows"] = r_jac.get("power_flows_run")

    # 4. End-to-end backend studies on IEEE 30
    client = TestClient(mb.app)
    r0 = client.post("/api/scenario", json={"name": "ieee30"})
    assert r0.status_code == 200

    def _post_ok(path: str, payload: dict):
        r = client.post(path, json=payload)
        assert r.status_code == 200, f"{path} failed: {r.status_code} {r.text[:200]}"
        return r.json()

    t_prsa_200, _ = _timeit(lambda: _post_ok("/api/rsa/probabilistic", {"n_samples": 200, "load_sigma": 0.05}))
    t_prsa_1000, _ = _timeit(lambda: _post_ok("/api/rsa/probabilistic", {"n_samples": 1000, "load_sigma": 0.05}))
    out["probabilistic_rsa_200_s"] = round(t_prsa_200, 3)
    out["probabilistic_rsa_1000_s"] = round(t_prsa_1000, 3)

    t_hc_det, _ = _timeit(lambda: _post_ok("/api/flexibility/hosting_capacity", {"bus": "Bus_9", "q_mode": "unity"}))
    t_hc_prob, _ = _timeit(lambda: _post_ok(
        "/api/flexibility/hosting_capacity",
        {"bus": "Bus_9", "q_mode": "unity", "mode": "probabilistic", "n_samples": 100},
    ))
    out["hosting_capacity_det_s"] = round(t_hc_det, 3)
    out["hosting_capacity_prob100_s"] = round(t_hc_prob, 3)

    t_env, _ = _timeit(lambda: _post_ok("/api/flexibility/envelope", {"gen_name": "Gen_bus1", "resolution": 20}))
    out["flexibility_envelope_20x20_s"] = round(t_env, 3)

    peak = "2000-01-06 20:00:00"
    t_opf, _ = _timeit(lambda: _post_ok("/api/flexibility/optimize", {"timestamp": peak, "load_scaling_factor": 1.2}))
    t_opts, r_opts = _timeit(lambda: _post_ok(
        "/api/flexibility/optimize", {"timestamp": peak, "load_scaling_factor": 1.2, "options": True}
    ))
    t_mga, r_mga = _timeit(lambda: _post_ok(
        "/api/flexibility/optimize",
        {"timestamp": peak, "load_scaling_factor": 1.2, "options": True, "near_optimal": True},
    ))
    t_scopf, _ = _timeit(lambda: _post_ok(
        "/api/flexibility/optimize",
        {"timestamp": peak, "load_scaling_factor": 1.2, "options": True, "n1": "preventive"},
    ))
    out["opf_single_s"] = round(t_opf, 3)
    out["opf_options_s"] = round(t_opts, 3)
    out["opf_options_count"] = len(r_opts.get("options") or [])
    out["opf_near_optimal_s"] = round(t_mga, 3)
    out["opf_near_optimal_count"] = len(r_mga.get("options") or [])
    out["opf_scopf_preventive_s"] = round(t_scopf, 3)

    t_plan, _ = _timeit(lambda: _post_ok(
        "/api/flexibility/plan", {"start": "2000-01-06 17:00:00", "hours": 6, "moments": 6}
    ))
    out["plan_over_time_6m_s"] = round(t_plan, 3)

    # 5. CIGRE MV N-1 sweep
    _post_ok("/api/scenario", {"name": "cigre_mv"})
    t_n1_cigre, _ = _timeit(lambda: _post_ok("/api/contingency/simulate_all", {}))
    out["n1_sweep_cigre_mv_s"] = round(t_n1_cigre, 3)

    # Restore default ieee30
    _post_ok("/api/scenario", {"name": "ieee30"})
    return out


def bench_phase3() -> dict:
    import copy
    from concurrent.futures import ThreadPoolExecutor

    import pandapower.networks as pn
    from fastapi.testclient import TestClient

    import main_backend as mb
    from backend import cim_changes as cc
    from backend import data_quality as dq
    from backend import synthetic_timeseries as synth

    net = pn.create_cigre_network_mv(with_der="all")
    t_gen, (_, store) = _timeit(lambda: synth.generate(net, n_days=31, resolution_min=15, seed=42))
    t_qual, _ = _timeit(lambda: dq.quality(store))

    base = cc.statements(net, "cigre")
    net_mod = copy.deepcopy(net)
    sw_idx = int(net_mod.switch.index[0])
    net_mod.switch.at[sw_idx, "closed"] = not bool(net_mod.switch.at[sw_idx, "closed"])
    diff = cc.difference(base, cc.statements(net_mod, "cigre"))
    t_proj, _ = _timeit(lambda: cc.project_onto(net, base, diff, "cigre"))

    client = TestClient(mb.app)
    client.post("/api/scenario", json={"name": "ieee30"})

    def _one_rsa(_i):
        r = client.post("/api/grid/rsa", json={})
        assert r.status_code == 200
        return r.json()

    t_par, _ = _timeit(lambda: list(ThreadPoolExecutor(max_workers=4).map(_one_rsa, range(4))))
    return {
        "synthetic_31d_2976ticks_ms": round(t_gen * 1000, 2),
        "data_quality_31d_2976ticks_ms": round(t_qual * 1000, 2),
        "cim_direct_project_onto_ms": round(t_proj * 1000, 2),
        "concurrent_4x_rsa_ms": round(t_par * 1000, 2),
    }


def main() -> None:
    report = {
        "prompt_and_schemas": bench_prompt_and_schemas(),
        "map_batching": bench_map_batching(),
        "backend": bench_backend(),
        "phase3": bench_phase3(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
