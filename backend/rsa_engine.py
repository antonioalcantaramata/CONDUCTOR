#!/usr/bin/env python
# coding: utf-8

# In[1]:


import logging

import numpy as np
import pandas as pd
import pandapower as pp

# Violations are joined back onto the topology by element name, so they have
# to be spelled exactly as /api/network/topology spells them.
from element_names import bus_display_name, line_display_name, trafo_display_name

logger = logging.getLogger(__name__)


FLOAT_TOL = 1e-6           # p.u. and %: rounding, not a violation


def extract_violations_fast(
    net,
    timestamp,
    vm_lower: float = 0.95,
    vm_upper: float = 1.05,
    max_line_loading_pct: float = 90.0,
    max_trafo_loading_pct: float = 90.0,
    *,
    float_tol: float = FLOAT_TOL,
    outage_type: str | None = None,
    outage_index: int | None = None,
    with_names: bool = True,
) -> list[dict]:
    """Vectorized extraction of voltage and thermal violations shared by RSA and CA."""
    results: list[dict] = []
    v_min = vm_lower - float_tol
    v_max = vm_upper + float_tol
    l_lim = max_line_loading_pct + float_tol
    t_lim = max_trafo_loading_pct + float_tol

    if not net.res_bus.empty:
        vm_arr = net.res_bus["vm_pu"].to_numpy(dtype=np.float64, copy=False)
        bus_idx_arr = net.res_bus.index.to_numpy()
        v_mask = (vm_arr < v_min) | (vm_arr > v_max)
        if np.any(v_mask):
            for idx, vm in zip(bus_idx_arr[v_mask], vm_arr[v_mask]):
                i = int(idx)
                if outage_type is not None:
                    results.append({
                        "timestamp": timestamp,
                        "outage_type": outage_type,
                        "outage_element_index": outage_index,
                        "violation_type": "bus_vm_pu",
                        "violation_element_index": i,
                        "value": round(float(vm), 3),
                    })
                else:
                    row = {
                        "timestamp": timestamp,
                        "violation_type": "bus_vm_pu",
                        "element_index": idx,
                        "value": float(vm),
                    }
                    if with_names:
                        row["element"] = bus_display_name(net, i)
                    results.append(row)

    if not net.res_line.empty:
        ll_arr = net.res_line["loading_percent"].to_numpy(dtype=np.float64, copy=False)
        line_idx_arr = net.res_line.index.to_numpy()
        l_mask = ll_arr > l_lim
        if np.any(l_mask):
            for idx, loading in zip(line_idx_arr[l_mask], ll_arr[l_mask]):
                i = int(idx)
                if outage_type is not None:
                    results.append({
                        "timestamp": timestamp,
                        "outage_type": outage_type,
                        "outage_element_index": outage_index,
                        "violation_type": "line_loading",
                        "violation_element_index": i,
                        "value": round(float(loading), 2),
                    })
                else:
                    row = {
                        "timestamp": timestamp,
                        "violation_type": "line_loading",
                        "element_index": idx,
                        "value": float(loading),
                    }
                    if with_names:
                        row["element"] = line_display_name(net, i)
                    results.append(row)

    if not net.res_trafo.empty:
        tl_arr = net.res_trafo["loading_percent"].to_numpy(dtype=np.float64, copy=False)
        trafo_idx_arr = net.res_trafo.index.to_numpy()
        t_mask = tl_arr > t_lim
        if np.any(t_mask):
            for idx, loading in zip(trafo_idx_arr[t_mask], tl_arr[t_mask]):
                i = int(idx)
                if outage_type is not None:
                    results.append({
                        "timestamp": timestamp,
                        "outage_type": outage_type,
                        "outage_element_index": outage_index,
                        "violation_type": "trafo_loading",
                        "violation_element_index": i,
                        "value": round(float(loading), 2),
                    })
                else:
                    row = {
                        "timestamp": timestamp,
                        "violation_type": "trafo_loading",
                        "element_index": idx,
                        "value": float(loading),
                    }
                    if with_names:
                        row["element"] = trafo_display_name(net, i)
                    results.append(row)

    return results

def map_bus_names_to_lines(net):
    """
    Map bus names to line endpoints in a pandapower network.

    This function adds two new columns to net.line:
        - 'from_bus_name': The name of the bus at the 'from_bus' end of the line
        - 'to_bus_name': The name of the bus at the 'to_bus' end of the line

    It uses the 'from_bus' and 'to_bus' index values in net.line to look up
    corresponding 'name' entries in net.bus.

    Parameters
    ----------
    net : pandapowerNet
        The pandapower network object. Assumes net.bus has a 'name' column.

    Returns
    -------
    net : pandapowerNet
        The updated pandapower network with 'from_bus_name' and 'to_bus_name'
        columns added to net.line.
    """

    # -------------------- Step 1: Verify the 'name' column exists in net.bus --------------------
    if 'name' not in net.bus.columns:
        raise ValueError("The 'net.bus' DataFrame must contain a 'name' column.")

    # -------------------- Step 2: Create a mapping from bus index to bus name --------------------
    bus_name_map = net.bus['name'].to_dict()  # {bus_index: "bus_name"}

    # -------------------- Step 3: Map from_bus and to_bus to their names --------------------
    net.line['from_bus_name'] = net.line['from_bus'].map(bus_name_map)
    net.line['to_bus_name'] = net.line['to_bus'].map(bus_name_map)

    # -------------------- Step 4: Return the updated network --------------------
    return net


# In[3]:


def real_time_security_assessment(
    net,
    timestamp,
    vm_lower: float = 0.95,
    vm_upper: float = 1.05,
    max_line_loading_pct: float = 90.0,
    max_trafo_loading_pct: float = 90.0,
):
    """
    Perform Real-Time Security Assessment (RSA) on a given pandapower network.

    Parameters
    ----------
    net : pandapowerNet
        The pandapower network object with assigned load and generation (p_mw, q_mvar) values.
    timestamp : str
        Timestamp of the assessment in string format (e.g., "2025-06-19 15:30:00").
    vm_lower : float
        Lower voltage limit in p.u. (default 0.95).
    vm_upper : float
        Upper voltage limit in p.u. (default 1.05).
    max_line_loading_pct : float
        Thermal overload threshold for lines in percent (default 90.0).
    max_trafo_loading_pct : float
        Thermal overload threshold for transformers in percent (default 90.0).

    Returns
    -------
    net : pandapowerNet
        The updated pandapower network with power flow results after security analysis.

    The assessment includes the following components:
        1. Base Case Power Flow Analysis
        2. Voltage Violation Detection
        3. Thermal Overload Detection
        4. Reporting Dashboard

    
    results_df : pandas.DataFrame
            DataFrame containing violation records with columns:
                ['timestamp', 'violation_type', 'element_index', 'element', 'value']
            (the limits used are the arguments; the caller reports them once)
        """


    logger.debug("Running Real-Time Security Assessment at %s", timestamp)
    map_bus_names_to_lines(net)

    try:
        pp.runpp(net)
    except Exception as e:
        logger.debug("Power flow did not converge: %s", e)
        return net, []

    results = extract_violations_fast(
        net,
        timestamp,
        vm_lower=vm_lower,
        vm_upper=vm_upper,
        max_line_loading_pct=max_line_loading_pct,
        max_trafo_loading_pct=max_trafo_loading_pct,
        float_tol=FLOAT_TOL,
        with_names=True,
    )
    logger.debug("RSA finished at %s: %d violation(s)", timestamp, len(results))

    # The timestamp stays as given: "nominal" (the nominal point) is not a
    # date, and parsing it crashed every assessment there with a violation.
    df_results = pd.DataFrame(results)

    return net, df_results
