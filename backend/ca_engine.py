#!/usr/bin/env python
# coding: utf-8

import logging

import pandas as pd
import pandapower as pp
from pandapower.powerflow import LoadflowNotConverged

from rsa_engine import extract_violations_fast

logger = logging.getLogger(__name__)


def contingency_assessment_single(
    net,
    element,
    element_index,
    timestamp,
    vm_lower: float = 0.95,
    vm_upper: float = 1.05,
    max_line_loading_pct: float = 90.0,
    max_trafo_loading_pct: float = 90.0,
):
    """
    Perform a single N-1 contingency assessment for a specified network element.

    Parameters
    ----------
    net : pandapowerNet
        The network with the element already switched out by the caller (it
        is solved in place).
    element : str
        Type of element to be taken out of service: "line" or "trafo".
    element_index : int
        Index of the element (line/trafo) in `net.line` or `net.trafo`.
    timestamp : str
        Time label for storing results (e.g., '2025-06-19 15:30:00').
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
    df_results : pd.DataFrame
        DataFrame listing all violations (voltage or loading).
    net : pandapowerNet
        The same network, solved (its `converged` flag says whether the power
        flow converged).

    Element indices in the rows are the pandapower index labels, which need
    not run 0..n-1.
    """
    logger.debug("Contingency assessment: outage %s index=%s", element, element_index)

    # Attempt power flow (warm-start from existing solution when available, fallback to auto)
    pf_converged = False
    try:
        if getattr(net, "converged", False) and not net.res_bus.empty:
            try:
                pp.runpp(net, init="results")
                pf_converged = True
            except LoadflowNotConverged:
                pp.runpp(net)
                pf_converged = True
        else:
            pp.runpp(net)
            pf_converged = True
    except LoadflowNotConverged:
        pf_converged = False

    # If PF did not converge → return empty result
    if not pf_converged:
        logger.debug("Power flow did NOT converge after outage of %s %s.", element, element_index)
        return pd.DataFrame(), net

    results = extract_violations_fast(
        net,
        timestamp,
        vm_lower=vm_lower,
        vm_upper=vm_upper,
        max_line_loading_pct=max_line_loading_pct,
        max_trafo_loading_pct=max_trafo_loading_pct,
        float_tol=0.0,
        outage_type=element,
        outage_index=element_index,
        with_names=False,
    )

    df_results = pd.DataFrame(results)
    logger.debug("Contingency assessment completed: %d violation(s).", len(results))
    return df_results, net






