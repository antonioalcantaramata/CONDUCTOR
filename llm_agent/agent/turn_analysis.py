"""turn_analysis.py — Unified single-pass context and typed findings for answer verification.

Before Phase 3, each verifier (`provenance`, `characterisation`, `entities`,
`evidence`, `reflection`, `trace`, `recommender`) independently walked the
entire `tool_results` JSON tree and re-extracted/re-matched numeric claims on
the same answer text, and non-characterisation checkers wrapped their outputs
in fake `characterisation.Conflict` sentinels with `value=0.0` and
`path="entities"|"evidence"|"investigation"`.

This module provides:
1. A typed `Finding` hierarchy (`GroundingFinding`, `CharacterisationFinding`,
   `EntityFinding`, `EvidenceFinding`, `InvestigationFinding`, `GapFinding`)
   that preserves backward-compatible attributes (`.value`, `.unit`, `.context`,
   `.path`, `.field`, `.detail`, `.study`, `.render()`) for existing callers
   and logs while giving each check a distinct, inspectable type.
2. `TurnAnalysisContext`, built once per `(record, answer)` to perform a single
   traversal of `tool_results` / `earlier_results` and cache cleaned text,
   extracted claims, provenance report, qualified/favourable numbers, and turn
   certificates across every downstream verifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


# ---------------------------------------------------------------------------
# Typed Finding hierarchy
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Finding:
    """Base type for any finding raised by an answer verifier."""

    category: str
    code: str
    severity: str               # "error" | "warning" | "info"
    context: str
    detail: str
    path: str = ""
    value: float = 0.0
    unit: str | None = None
    study: bool = False

    @property
    def field(self) -> str:
        """Backward-compatible alias matching `characterisation.Conflict.field`."""
        return self.code

    def render(self) -> str:
        if self.study or not self.value:
            return f'"{self.context}" — {self.detail} ({self.path})' if self.path else f'"{self.context}" — {self.detail}'
        shown = f"{self.value:g}" + (f" {self.unit}" if self.unit else "")
        return f'{shown} — "{self.context}" — {self.detail} ({self.path}.{self.code})'

    def as_conflict_dict(self) -> dict[str, Any]:
        """Serialisation matching `Reflection.as_record()['conflicts']` entries."""
        return {
            "value": self.value,
            "unit": self.unit,
            "context": self.context,
            "path": self.path,
            "field": self.code,
            "detail": self.detail,
            "study": self.study,
        }


@dataclass(frozen=True)
class GroundingFinding(Finding):
    """A numeric figure that is ungrounded or misattributed."""

    subject: str | None = None
    belongs_to: str | None = None


@dataclass(frozen=True)
class CharacterisationFinding(Finding):
    """A figure or study verdict contradicting an unfavourable qualifier field."""


@dataclass(frozen=True)
class EntityFinding(Finding):
    """An element claim contradicting or unsupported by the CIM semantic layer."""

    def render(self) -> str:
        return f'"{self.context}" — {self.detail} (entities.{self.code})'


@dataclass(frozen=True)
class EvidenceFinding(Finding):
    """An assertion worded with stronger certainty than the turn's evidence backs."""

    def render(self) -> str:
        return f'"{self.context}" — {self.detail} (evidence.{self.code})'


@dataclass(frozen=True)
class InvestigationFinding(Finding):
    """An answer departing from the turn's recorded investigation hypotheses."""

    def render(self) -> str:
        return f'"{self.context}" — {self.detail} (investigation.{self.code})'


@dataclass(frozen=True)
class GapFinding(Finding):
    """A requested figure or answer component omitted from the response."""

    def render(self) -> str:
        return self.detail


# ---------------------------------------------------------------------------
# Single-pass TurnAnalysisContext
# ---------------------------------------------------------------------------

class TurnAnalysisContext:
    """Shared per-turn analysis cache built once and reused across all verifiers.

    Avoids walking `tool_results` / `earlier_results` 7–12 times and re-running
    provenance extraction/matching on the same `(record, answer)` pair.
    """

    def __init__(self, record: dict, answer: str | None = None) -> None:
        self.record: dict = record if isinstance(record, dict) else {}
        self.answer: str = (record.get("assistant") or "") if answer is None else (answer or "")
        self.tool_calls: tuple = tuple(self.record.get("tool_calls") or ())

        # Single-pass extracted payload indices (populated lazily on first use).
        self._walked_results: bool = False
        self._element_names: frozenset[str] = frozenset()
        self._subject_names: frozenset[str] = frozenset()
        self._digit_element_names: frozenset[str] = frozenset()
        self._qualified_numbers: dict[float, list] = {}
        self._favourable_numbers: dict[str, set] = {}
        self._proofs: set[str] = set()
        self._studied: str | None = None

        # Cached derived artefacts.
        self._sources: list | None = None
        self._answer_for_claims: str | None = None
        self._cleaned_text: str | None = None
        self._claims: list | None = None
        self._provenance_report: Any = None
        self._evidence_ledger: Any = None

    @classmethod
    def build(cls, record: dict, answer: str | None = None) -> "TurnAnalysisContext":
        return cls(record, answer=answer)

    # -- single-pass traversal of tool_results & earlier_results -------------

    def _ensure_walked(self) -> None:
        if self._walked_results:
            return
        self._walked_results = True

        from . import characterisation as _char
        from . import provenance as _prov
        from . import tool_registry as _reg

        elem_keys = _prov._ELEMENT_KEYS
        digit_keys = ("name", "element", "bus_name", "line_name", "trafo_name")
        agent_written = _prov.AGENT_WRITTEN
        qualifiers = _char._QUALIFIERS
        inverted = _char._INVERTED
        qualifier_fields = _char._QUALIFIER_FIELDS
        not_a_movement = _char._NOT_A_MOVEMENT

        elems: set[str] = set()
        subjects_raw: set[str] = set()
        digit_names: set[str] = set()
        qualified: dict[float, list] = {}
        favourable: dict[str, set] = {}
        proofs: set[str] = set()
        studied: set[str] = set()

        grid = self.record.get("grid")
        if isinstance(grid, dict):
            for key in ("unit_names", "substation_names"):
                for name in grid.get(key) or ():
                    if isinstance(name, str) and name.strip():
                        digit_names.add(name.strip())

        def walk_current(node: Any, path: str, record_qualifiers: bool, is_agent_written: bool) -> None:
            if isinstance(node, dict):
                # 1. Element names, subject names (violations), digit asset names
                for k in elem_keys:
                    v = node.get(k)
                    if isinstance(v, str) and v.strip():
                        elems.add(v.strip())
                if not is_agent_written:
                    for k in digit_keys:
                        v = node.get(k)
                        if isinstance(v, str) and v.strip():
                            digit_names.add(v.strip())
                violations = node.get("violations")
                if isinstance(violations, list):
                    for item in violations:
                        if isinstance(item, dict):
                            nm = item.get("element")
                            if isinstance(nm, str) and nm.strip():
                                subjects_raw.add(nm.strip())

                # 2. Evidence certificates & power-flow markers (non-agent-written, non-error)
                if not is_agent_written:
                    chk = node.get("no_dispatch_check")
                    if isinstance(chk, dict) and chk.get("verdict") == "no_dispatch_exists":
                        proofs.add("no_dispatch")
                    bnd = node.get("optimality")
                    if isinstance(bnd, dict) and bnd.get("lower_bound_eur_per_h") is not None:
                        proofs.add("bound")
                        if bnd.get("best_possible"):
                            proofs.add("best_possible")
                    if isinstance(node.get("power_flow_check"), dict) or "n1_outages_with_violations" in node:
                        studied.add(_reg.POWER_FLOW)

                # 3. Characterisation qualifiers (unfavourable & favourable)
                unfav = []
                fav_fields = []
                if record_qualifiers:
                    for q in qualifiers:
                        val = node.get(q.field)
                        if val is False:
                            unfav.append(q)
                        elif val is True:
                            fav_fields.append(q.field)
                    for q in inverted:
                        val = node.get(q.field)
                        if val is True:
                            unfav.append(q)
                        elif val is False:
                            fav_fields.append(q.field)

                for key, value in node.items():
                    child = f"{path}.{key}"
                    if isinstance(value, bool):
                        continue
                    if isinstance(value, (int, float)):
                        if record_qualifiers:
                            if fav_fields:
                                rval = round(float(value), 6)
                                for f in fav_fields:
                                    favourable.setdefault(f, set()).add(rval)
                            if (
                                unfav
                                and key not in qualifier_fields
                                and not key.startswith(not_a_movement)
                                and not key.endswith(not_a_movement)
                            ):
                                for q in unfav:
                                    qualified.setdefault(float(value), []).append((child, q))
                    else:
                        walk_current(value, child, record_qualifiers, is_agent_written)
                return

            if isinstance(node, (list, tuple)):
                for index, item in enumerate(node):
                    walk_current(item, f"{path}[{index}]", record_qualifiers, is_agent_written)

        def walk_earlier(node: Any) -> None:
            if isinstance(node, dict):
                for k in digit_keys:
                    v = node.get(k)
                    if isinstance(v, str) and v.strip():
                        digit_names.add(v.strip())
                chk = node.get("no_dispatch_check")
                if isinstance(chk, dict) and chk.get("verdict") == "no_dispatch_exists":
                    proofs.add("no_dispatch")
                bnd = node.get("optimality")
                if isinstance(bnd, dict) and bnd.get("lower_bound_eur_per_h") is not None:
                    proofs.add("bound")
                    if bnd.get("best_possible"):
                        proofs.add("best_possible")
                if isinstance(node.get("power_flow_check"), dict) or "n1_outages_with_violations" in node:
                    studied.add(_reg.POWER_FLOW)
                for value in node.values():
                    walk_earlier(value)
            elif isinstance(node, (list, tuple)):
                for item in node:
                    walk_earlier(item)

        for entry in self.record.get("tool_results") or []:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name", "tool"))
            res = entry.get("result")
            is_aw = name in agent_written
            has_error = isinstance(res, dict) and "error" in res
            if not is_aw and isinstance(res, dict) and not has_error:
                ev = _reg.evidence(name)
                if ev in (_reg.POWER_FLOW, _reg.OPTIMISED, _reg.ESTIMATED):
                    studied.add(ev)
            walk_current(res, name, record_qualifiers=True, is_agent_written=is_aw or has_error)

        for entry in self.record.get("earlier_results") or []:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name", "tool"))
            if name in agent_written:
                continue
            res = entry.get("result")
            if isinstance(res, dict) and "error" not in res:
                ev = _reg.evidence(name)
                if ev in (_reg.POWER_FLOW, _reg.OPTIMISED, _reg.ESTIMATED):
                    studied.add(ev)
                walk_earlier(res)

        self._element_names = frozenset(elems)
        self._subject_names = frozenset(
            name for name in subjects_raw
            if not any(other != name and name in other for other in subjects_raw)
        )
        self._digit_element_names = frozenset(
            n for n in digit_names if any(c.isdigit() for c in n) and any(c.isalpha() for c in n)
        )
        self._qualified_numbers = qualified
        self._favourable_numbers = favourable
        self._proofs = proofs
        self._studied = next(
            (lvl for lvl in (_reg.POWER_FLOW, _reg.OPTIMISED, _reg.ESTIMATED) if lvl in studied),
            None,
        )

    # -- cached accessors ----------------------------------------------------

    @property
    def element_names(self) -> frozenset[str]:
        self._ensure_walked()
        return self._element_names

    @property
    def subject_names(self) -> frozenset[str]:
        self._ensure_walked()
        return self._subject_names

    @property
    def digit_element_names(self) -> frozenset[str]:
        self._ensure_walked()
        return self._digit_element_names

    @property
    def qualified_numbers(self) -> dict[float, list]:
        self._ensure_walked()
        return self._qualified_numbers

    @property
    def favourable_numbers(self) -> dict[str, set]:
        self._ensure_walked()
        return self._favourable_numbers

    @property
    def proofs(self) -> set[str]:
        self._ensure_walked()
        return set(self._proofs)

    @property
    def studied(self) -> str | None:
        self._ensure_walked()
        return self._studied

    @property
    def sources(self) -> list:
        if self._sources is None:
            from . import provenance as _prov
            self._sources = _prov.collect_sources(self.record, vocabulary=self.element_names)
        return self._sources

    @property
    def cleaned_text(self) -> str:
        if self._cleaned_text is None:
            from . import provenance as _prov
            self._cleaned_text = _prov._strip_noise(self.answer)
        return self._cleaned_text

    @property
    def claims(self) -> list:
        if self._claims is None:
            from . import provenance as _prov
            self._claims = _prov.extract_claims(self.cleaned_text)
        return self._claims

    @property
    def provenance_report(self):
        if self._provenance_report is None:
            from . import provenance as _prov
            text = _prov.answer_to_check(self.answer, self.tool_calls)
            self._provenance_report = _prov.check_answer(
                text,
                self.sources,
                subjects=self.subject_names,
                ignore_names=self.digit_element_names,
            )
        return self._provenance_report

    @property
    def evidence_ledger(self):
        if self._evidence_ledger is None:
            from . import evidence as _ev
            rec = self.record if self.record.get("assistant") == self.answer else {**self.record, "assistant": self.answer}
            self._evidence_ledger = _ev.build(rec, ctx=self)
        return self._evidence_ledger
