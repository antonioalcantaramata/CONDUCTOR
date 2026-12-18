"""cim_utils.py — Single source of truth for shared CIM/CGMES constants and helpers.

Consolidates mRID normalisation, UUID regex/URN helpers, pandapower↔CIM switch
mappings, element tables, CONDUCTOR metadata columns, and derived UUIDv5
namespaces across `semantics.py`, `cim_model.py`, `cim_export.py`,
`cgmes_writer.py`, and `cim_changes.py`.
"""

from __future__ import annotations

import re
import uuid
from urllib.parse import quote

# ---------------------------------------------------------------------------
# Identifiers & UUIDv5 namespaces (preserved verbatim for mRID stability)
# ---------------------------------------------------------------------------

UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)

# Derived element mRIDs (semantics.py), child export IDs (cim_export.py), and
# writer-derived auxiliary parts (cgmes_writer.py).
MRID_NS = uuid.UUID("6f1c2a3e-1d7b-5c4e-9a8f-0c0d0c7a0b11")
EXPORT_ID_NS = uuid.UUID("6f1c2a3e-1d7b-5c4e-9a8f-0c0d0c7a0b12")
WRITER_NS = uuid.UUID("2c5b6f0e-3a7d-5e21-9b44-7d1f0c2a9e31")


def norm(identifier) -> str:
    """An mRID as the layer writes it: no leading '#', '_' or 'urn:uuid:'."""
    s = str(identifier or "").strip()
    if s.startswith("#"):
        s = s[1:]
    if s.lower().startswith("urn:uuid:"):
        s = s[9:]
    return s.lstrip("_")


def urn(mrid_val: str) -> str:
    """The resource IRI of an mRID: UUID as urn:uuid; other identifiers under
    CONDUCTOR's percent-encoded namespace."""
    text = str(mrid_val)
    return f"urn:uuid:{text}" if UUID_RE.fullmatch(text) else f"urn:conductor:mrid:{quote(text, safe='')}"


def derived_mrid(network_id: str, kind: str, key) -> str:
    return str(uuid.uuid5(MRID_NS, f"{network_id}|{kind}|{key}"))


def export_child_id(parent: str, part) -> str:
    return str(uuid.uuid5(EXPORT_ID_NS, f"{parent}|{part}"))


def writer_id(*parts) -> str:
    return str(uuid.uuid5(WRITER_NS, "|".join(str(p) for p in parts)))


# ---------------------------------------------------------------------------
# Shared CIM / pandapower taxonomy tables
# ---------------------------------------------------------------------------

# pandapower switch types → CIM Switch subclasses (aligned across semantics & cgmes_writer).
SWITCH_CLASS: dict[str, str] = {
    "CB": "Breaker",
    "DS": "Disconnector",
    "LBS": "LoadBreakSwitch",
    "LS": "Switch",
}

# CIM Switch subclasses (IEC 61970-301). pandapower converts the first four.
SWITCH_CLASSES: tuple[str, ...] = (
    "Breaker", "Disconnector", "LoadBreakSwitch", "Switch", "Fuse", "Jumper",
    "GroundDisconnector", "Recloser", "Sectionaliser", "ProtectedSwitch",
    "DisconnectingCircuitBreaker", "Cut",
)
CONVERTED_SWITCHES: frozenset[str] = frozenset({"Breaker", "Disconnector", "LoadBreakSwitch", "Switch"})

# Pandapower element tables tracked across CGMES writing and CIM diff projection.
ELEMENT_TABLES: tuple[str, ...] = (
    "bus", "line", "trafo", "trafo3w", "gen", "sgen", "storage", "load", "shunt",
    "ext_grid", "switch", "ward", "xward", "impedance", "motor", "svc", "dcline",
)

# CONDUCTOR's own columns on pandapower tables (sandbox marks/profiles, overrides, loaded identity).
CONDUCTOR_COLUMNS: tuple[str, ...] = (
    "proposed", "profile", "profile_spec", "override", "substation_name", "orig_vm_pu",
    "orig_min_q_mvar", "orig_max_q_mvar", "q_pf", "q_absorbing", "q_set_mvar", "loaded_name",
    "scale_factor", "bus_measured", "bus_moved", "_unscaled_p_mw", "_unscaled_q_mvar",
    "_q_from_meas", "loaded_table", "loaded_index", "loaded_unit",
)
