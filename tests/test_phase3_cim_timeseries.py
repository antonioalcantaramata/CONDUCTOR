"""Phase 3 tests: unified CIM utilities, fast direct project_onto, and 2D TimeSeriesStore."""

from __future__ import annotations

import copy

import numpy as np
import pandapower.networks as pn
import pytest

from backend import (
    cgmes_writer as cw,
    cim_changes as cc,
    cim_export as ce,
    cim_model as cm,
    cim_utils as cu,
    data_quality as dq,
    semantics as sm,
    synthetic_timeseries as synth,
)
from backend.timeseries_store import TimeSeriesStore


def test_cim_utils_is_single_source_of_truth():
    assert ce._UUID is cu.UUID_RE
    assert cc._cu is cu

    assert cu.norm("urn:uuid:abcdef01-2345-6789-abcd-ef0123456789") == "abcdef01-2345-6789-abcd-ef0123456789"
    assert cu.norm("#_abc-123") == "abc-123"
    assert cu.urn("abcdef01-2345-6789-abcd-ef0123456789") == "urn:uuid:abcdef01-2345-6789-abcd-ef0123456789"
    assert cu.urn("abc") == "urn:conductor:mrid:abc"

    # Distinct namespaces remain preserved for backward-compatible persisted IDs.
    assert sm._MRID_NS == cu.MRID_NS
    assert ce._ID_NS == cu.EXPORT_ID_NS
    assert cw._NS == cu.WRITER_NS
    assert len({cu.MRID_NS, cu.EXPORT_ID_NS, cu.WRITER_NS}) == 3

    assert sm._SWITCH_CLASS is cu.SWITCH_CLASS
    assert cm.SWITCH_CLASSES is cu.SWITCH_CLASSES
    assert cm.norm is cu.norm


def test_direct_project_onto_matches_full_roundtrip_on_scalar_edits():
    net = pn.create_cigre_network_mv(with_der="all")
    base = cc.statements(net, "cigre")
    # Build an edited copy with a switch toggle and a load change
    net_mod = copy.deepcopy(net)
    sw_idx = int(net_mod.switch.index[0])
    orig_closed = bool(net_mod.switch.at[sw_idx, "closed"])
    net_mod.switch.at[sw_idx, "closed"] = not orig_closed
    load_idx = int(net_mod.load.index[0])
    orig_p = float(net_mod.load.at[load_idx, "p_mw"])
    net_mod.load.at[load_idx, "p_mw"] = orig_p + 0.25

    after = cc.statements(net_mod, "cigre")
    diff = cc.difference(base, after)

    # Confirm fast direct projection path is taken (zero CGMES zip round-trip)
    from backend import cim_adapter as ca
    assert cc._try_direct_project(copy.deepcopy(net), base, diff, ca.ElementMap.of(net, "cigre")) is True

    # Fast direct projection path
    projected, notes = cc.project_onto(net, base, diff, "cigre")
    assert notes == []
    assert bool(projected.switch.at[sw_idx, "closed"]) is (not orig_closed)
    assert float(projected.load.at[load_idx, "p_mw"]) == pytest.approx(orig_p + 0.25, abs=1e-4)
    # Original network is untouched
    assert bool(net.switch.at[sw_idx, "closed"]) is orig_closed
    assert float(net.load.at[load_idx, "p_mw"]) == pytest.approx(orig_p)


def test_timeseries_store_matrix_and_mapping_compat():
    ts = ["2025-01-01 00:00:00", "2025-01-01 00:15:00", "2025-01-01 00:30:00"]
    subs = ["Bus 1", "Bus 2"]
    cons = np.array([[1.0, 2.0], [1.5, 2.5], [2.0, 3.0]])
    prod = np.array([[0.2, 0.4], [0.3, 0.5], [0.4, 0.6]])
    cons_q = np.array([[0.1, np.nan], [0.15, 0.2], [0.2, 0.3]])

    store = TimeSeriesStore.from_matrices(ts, subs, cons, prod, consumption_q=cons_q, tz="UTC")
    assert len(store) == 3
    assert list(store.keys()) == ts
    assert store.index.tz is not None
    assert store.has_reactive() == {"consumption": True, "production": False}
    assert dq.has_reactive(store) == {"consumption": True, "production": False}

    # Mapping access returns expected DataFrame view
    df0 = store[ts[0]]
    assert list(df0.columns) == ["substation_name", "production", "consumption", "consumption_q"]
    assert df0["consumption"].tolist() == [1.0, 2.0]
    assert np.isnan(df0["consumption_q"].iloc[1])

    # Panel & long-frame fast paths
    panel = store.to_panel_df("consumption")
    assert panel.shape == (3, 2)
    long_df = store.to_long_frame()
    assert len(long_df) == 6
    assert set(long_df["substation_name"]) == {"Bus 1", "Bus 2"}

    # data_quality.quality uses vectorised path cleanly
    q_res = dq.quality(store)
    assert q_res["reactive"] == {"consumption": True, "production": False}

    # Round-trip from legacy mapping
    legacy = {k: store[k] for k in store}
    rebuilt = TimeSeriesStore.from_mapping(legacy)
    assert np.allclose(rebuilt.matrix("consumption"), cons)
    assert np.allclose(rebuilt.matrix("production"), prod)

    # MutableMapping override & delete
    override = df0.copy()
    override["consumption"] = [9.0, 9.0]
    store[ts[0]] = override
    assert not store.is_clean_matrix
    assert store[ts[0]]["consumption"].tolist() == [9.0, 9.0]
    del store[ts[1]]
    assert ts[1] not in store
    assert len(store) == 2


def test_synthetic_generate_and_forecast_return_timeseries_store():
    net = pn.create_cigre_network_mv(with_der="all")
    ts, meas = synth.generate(net, n_days=1, resolution_min=60, seed=42)
    assert isinstance(meas, TimeSeriesStore)
    assert meas.is_clean_matrix
    assert len(meas) == len(ts) == 24

    f_ts, fc = synth.forecast(net, ts, meas, overlap_days=0.5, n_days=1, resolution_min=60, seed=43)
    assert isinstance(fc, TimeSeriesStore)
    assert fc.is_clean_matrix
    assert len(fc) == len(f_ts) == 36
