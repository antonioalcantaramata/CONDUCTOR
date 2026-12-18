"""Phase 3 tests: TurnAnalysisContext, typed Finding hierarchy, follow-up inheritance,
and expanded entity quantification/enumeration detection."""

from __future__ import annotations

import pandapower.networks as pn

from backend import semantics as sm
from llm_agent.agent import (
    entities as en,
    evidence as ev,
    investigation_record as inv_rec,
    reflection,
    trace,
)
from llm_agent.agent.turn_analysis import (
    EntityFinding,
    EvidenceFinding,
    Finding,
    InvestigationFinding,
    TurnAnalysisContext,
)


def _cigre_record(net, answer: str, user: str = "") -> dict:
    facts = sm.compact(sm.build(net))
    units = facts["units"]
    kept = {
        "per_unit_case": facts["per_unit_case"],
        "voltage_levels_kv": facts["voltage_levels_kv"],
        "external_grids": facts["external_grids"],
        "units_by_source": {
            s: sorted(u for u, f in units.items() if f["source"] == s and f["basis"] != "unknown")
            for s in {f["source"] for f in units.values()} if s != "unknown"
        },
        "buses": {k: v for k, v in facts["buses"].items() if k in answer},
        "branches": {k: v for k, v in facts["branches"].items() if k in answer},
        "units": {k: v for k, v in units.items() if k in answer},
        "loads": {k: v for k, v in facts["loads"].items() if k in answer},
        "names_not_in_network": en.names_not_in_network(
            answer,
            [*facts["buses"], *facts["loads"], *units, *facts["branches"],
             *(k.split(" | ")[0] for k in facts["branches"])],
        ),
    }
    return {"user": user, "assistant": answer, "network_facts": {"base": kept}}


def test_typed_findings_replace_conflict_sentinels():
    # EntityFinding
    net = pn.create_cigre_network_mv(with_der="all")
    ans = "WKA 7, a solar plant, is at 2 MW."
    rec = _cigre_record(net, ans)
    ef = en.as_conflicts(ans, rec)
    assert len(ef) == 1
    assert isinstance(ef[0], EntityFinding) and isinstance(ef[0], Finding)
    assert ef[0].path == "entities" and ef[0].field == en.CONTRADICTED and ef[0].severity == "error"

    # EvidenceFinding
    ev_rec = {
        "user": "Can redispatch fix it?",
        "assistant": "No dispatch of the units exists that clears these violations.",
        "tool_calls": [{"name": "optimize_flexibility", "args": {}}],
        "tool_results": [{"name": "optimize_flexibility", "result": {
            "status": "infeasible", "feasible": False,
            "no_dispatch_check": {"verdict": "not_proven"},
        }}],
    }
    evf = ev.as_conflicts(ev_rec["assistant"], ev_rec)
    assert len(evf) == 1
    assert isinstance(evf[0], EvidenceFinding) and isinstance(evf[0], Finding)
    assert evf[0].path == "evidence" and evf[0].study is True

    # InvestigationFinding (supported hypothesis naming Bus_29 omitted from answer)
    inv_r = {
        "user": "Why did it violate?",
        "assistant": "The load increased overall.",
        "tool_calls": [{"name": "record_investigation", "args": {}}],
        "tool_results": [{"name": "record_investigation", "result": {
            "status": "recorded",
            "hypotheses": [
                {"hypothesis": "Bus_29 demand jumped", "verdict": "supported",
                 "evidence": ["investigate"], "finding": "Load at Bus_29 drove the drop."},
            ],
        }}],
    }
    invf = inv_rec.as_conflicts(inv_r["assistant"], inv_r)
    assert invf and isinstance(invf[0], InvestigationFinding) and invf[0].path == "investigation"


def test_turn_analysis_context_consistent_across_verifiers():
    record = {
        "user": "Is it secure?",
        "assistant": "Bus_29 is at 0.989 p.u. and the cheapest dispatch costs 26.48 €/h (lower bound 22.48 €/h).",
        "tool_calls": [
            {"name": "run_rsa", "args": {}},
            {"name": "optimize_flexibility", "args": {"options": True}},
        ],
        "tool_results": [
            {"name": "run_rsa", "result": {
                "secure": True, "total_violations": 0, "violations": [],
                "all_voltages": [{"bus_name": "Bus_29", "vm_pu": 0.989}],
            }},
            {"name": "optimize_flexibility", "result": {
                "status": "options", "feasible": True,
                "options": [{"id": "cheapest", "cost_eur_per_h": 26.48}],
                "optimality": {"lower_bound_eur_per_h": 22.48, "gap_eur_per_h": 4.0, "best_possible": False},
            }},
        ],
    }
    ctx = TurnAnalysisContext.build(record)
    ledger = ctx.evidence_ledger
    by_text = {c.text: c.level for c in ledger.figures}
    assert by_text["0.989 p.u."] == ev.POWER_FLOW
    assert by_text["26.48"] == ev.OPTIMISED
    assert by_text["22.48"] == ev.PROVED

    findings, report, conflicts, gaps = reflection.check_all(record["assistant"], record)
    assert not findings and not conflicts and not gaps
    assert report.rate == 1.0

    tr = trace.build(record, ctx=ctx)
    assert len(tr.figures) == 3 and all(f.traced for f in tr.figures)


def test_followup_inherits_earlier_evidence_levels_certificates_and_asset_names():
    """Paper Sec. V-C gap 1: a follow-up turn quoting figures, certificates,
    and digit-bearing asset names from `earlier_results` keeps true evidence
    levels and avoids false ungrounded/overstated flags."""
    earlier = [
        {"name": "run_rsa", "result": {
            "secure": False, "total_violations": 1,
            "violations": [{"element": "Bus 6", "vm_pu": 0.942}],
            "gen_dispatch": [{"name": "WKA 7", "Pg_mw": 0.18}],
        }},
        {"name": "optimize_flexibility", "result": {
            "status": "infeasible", "feasible": False,
            "no_dispatch_check": {"verdict": "no_dispatch_exists", "meaning": "Proved."},
            "optimality": {"lower_bound_eur_per_h": 22.48, "best_possible": False},
        }},
    ]
    record = {
        "user": "Summarize why WKA 7 couldn't fix Bus 6.",
        "assistant": (
            "At 0.942 p.u. on Bus 6 with WKA 7 at 0.18 MW, no dispatch of the units exists "
            "that clears the violation (lower bound 22.48 €/h)."
        ),
        "tool_calls": [],
        "tool_results": [],
        "earlier_results": earlier,
    }
    ctx = TurnAnalysisContext.build(record)
    report = ctx.provenance_report
    # Digit '7' in 'WKA 7' is ignored (not extracted as ungrounded), and all 3 figures trace.
    extracted_vals = [v.claim.value for v in report.verdicts]
    assert 7.0 not in extracted_vals
    assert report.rate == 1.0

    ledger = ctx.evidence_ledger
    by_text = {c.text: (c.level, c.note) for c in ledger.figures}
    assert by_text["0.942 p.u."][0] == ev.POWER_FLOW
    assert by_text["0.18 MW"][0] == ev.POWER_FLOW
    assert by_text["22.48"][0] == ev.PROVED
    assert not ledger.overstated
    assert any(a.level == ev.PROVED for a in ledger.assertions)


def test_entities_expanded_quantification_and_enumeration_patterns():
    """Paper Sec. V-C gap 2: parenthetical, including/comprising, predicate-list,
    and markdown-heading enumerations catch misleading names with 0% FP on controls."""
    net = pn.create_cigre_network_mv(with_der="all")
    net.sgen.at[10, "name"] = "Solar Farm North"
    net.sgen.at[11, "name"] = "PV Park East"

    # 1. Parenthetical enumeration
    t1 = "There are 10 solar units (PV 3, PV 4, Solar Farm North, and PV Park East) in this network."
    i1 = en.check_answer(t1, _cigre_record(net, t1))
    assert len(i1) == 2 and all(x.kind == en.CONTRADICTED for x in i1)

    # 2. ", including ..." enumeration
    t2 = "The solar units, including PV 3, Solar Farm North, and PV Park East, are connected to the MV feeder."
    i2 = en.check_answer(t2, _cigre_record(net, t2))
    assert len(i2) == 2 and all(x.kind == en.CONTRADICTED for x in i2)

    # 3. Reverse/predicate list ("A, B, and C are solar units")
    t3 = "PV 3, PV 4, Solar Farm North, and PV Park East are solar units."
    i3 = en.check_answer(t3, _cigre_record(net, t3))
    assert len(i3) == 2 and all(x.kind == en.CONTRADICTED for x in i3)

    # 4. Markdown heading + bullets without trailing colon
    t4 = "### Solar PV units (10)\n- PV 3\n- Solar Farm North\n- PV Park East"
    i4 = en.check_answer(t4, _cigre_record(net, t4))
    assert len(i4) == 2 and all(x.kind == en.CONTRADICTED for x in i4)

    # 5. True controls must produce ZERO false positives
    for control in (
        "There are 8 solar units (PV 3, PV 4, PV 5) beside WKA 7 on the feeder.",
        "PV 3, PV 4, and WKA 7 are solar and wind units.",
        "PV 3, PV 4, and PV 5 are solar units.",
        "### Solar PV units (3)\n- PV 3\n- PV 4\n- PV 5",
    ):
        assert en.check_answer(control, _cigre_record(net, control)) == [], control


def test_provenance_ignores_plural_bus_ranges_and_lists():
    """Live regression: '(Buses 3–11)' and '(Buses 1 and 3–11)' must not extract
    bus IDs as numeric claims, while real MW values right next to them stay."""
    from llm_agent.agent import provenance as prov

    text = (
        "Line 1-2 — 1.95 MW (Buses 3–11); Trafo 0-1 — 10.89 MW (Buses 1 and 3–11); "
        "Trafo 0-12 — 9.28 MW (Buses 12–14); Bus 6 and 20 MW load."
    )
    claims = [(c.value, c.unit) for c in prov.extract_claims(text)]
    assert claims == [(1.95, "MW"), (10.89, "MW"), (9.28, "MW"), (20.0, "MW")]
