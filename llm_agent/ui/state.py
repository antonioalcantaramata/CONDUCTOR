"""ui/state.py — Shared session state, backend HTTP memoisation, and cleanup helpers."""

from __future__ import annotations

import json
import logging
import os
import pathlib
import uuid
from datetime import datetime, timezone

import httpx
import streamlit as st

from agent import config as _cfg
from agent import conversations as _conversations
from agent import loop as _loop_module
from agent import recommender as _recommender
from agent import session_context as _sc
from agent import settings_change as _settings_change
from agent import staleness as _staleness
from agent import tools as _tools_module
from agent import update_check as _update_check
from agent.config import (
    HTTP_TIMEOUT,
    fetch_grid_constants,
    is_network_change,
    last_grid_constants_status,
    network_fingerprint,
)
from .theme import _DATA_FILES_DIR, _SYSTEMS_DIR

_AGENT_SLOT: dict = {}
_MAX_ATTEMPTS = 2

def _fetch_scenarios() -> dict | None:
    """What is loaded and what can be (Resume, the demos), from the backend."""
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            r = client.get(f"{_cfg.BASE_URL}/api/scenario")
            r.raise_for_status()
            return r.json()
    except Exception:  # noqa: BLE001
        return None


def _switch_scenario(name: str) -> None:
    """Load a scenario; the caches and the conversation start afresh (they
    described the previous one). Errors are kept for the picker to show."""
    try:
        with httpx.Client(timeout=max(HTTP_TIMEOUT, 120)) as client:
            r = client.post(f"{_cfg.BASE_URL}/api/scenario", json={"name": name})
        if r.status_code >= 400:
            st.session_state._scenario_error = r.json().get("detail", r.text)
            return
    except Exception as exc:  # noqa: BLE001
        st.session_state._scenario_error = str(exc)
        return
    st.cache_data.clear()
    if st.session_state.get("_launched"):
        _reset_conversation_state()
        st.session_state._scenario_note = f"Loaded **{r.json().get('label')}** — a new conversation has started."


def _forget_scenario(name: str) -> None:
    """Clear what is saved for a scenario's network (POST /api/scenario/forget)."""
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            r = client.post(f"{_cfg.BASE_URL}/api/scenario/forget", json={"name": name})
        if r.status_code >= 400:
            st.session_state._scenario_error = r.json().get("detail", r.text)
    except Exception as exc:  # noqa: BLE001
        st.session_state._scenario_error = str(exc)
    st.rerun()


def _current_fingerprint() -> str | None:
    status = fetch_grid_constants()
    return network_fingerprint(status.values) if status.live else None


def _context_in_use() -> "_sc.Context | None":
    data = st.session_state.get("session_context")
    return _sc.Context(**data) if data else None


def _earlier_context_block() -> str | None:
    """What both agents receive from the earlier session in use, if any."""
    ctx = _context_in_use()
    return _sc.prompt_block(ctx, st.session_state.get("_network_fingerprint") or _current_fingerprint()) \
        if ctx else None


def _use_context(ctx: "_sc.Context | None", source: str = "") -> None:
    st.session_state.session_context = ctx._asdict() if ctx else None
    _loop_module.log_event({
        "kind": "context_loaded" if ctx else "context_dropped",
        "conversation": st.session_state.get("ui_conversation_id"),
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        **({"saved": ctx.saved, "network": ctx.network, "turns": ctx.turns, "source": source} if ctx else {}),
    })



def _warn_if_grid_identity_unverified() -> None:
    """
    Say so when the agent doesn't actually know which network is loaded.

    The system prompt falls back to constants for a *different* grid when the
    backend is unreachable. The model is instructed not to describe the grid in
    that state, but the user deserves to see it directly rather than inferring
    it from hedged answers.
    """
    status = last_grid_constants_status()
    if status is None or status.live:
        return
    st.error(
        f"**Backend unreachable — the loaded network cannot be identified.**\n\n"
        f"Analyses and grid details shown may be wrong. The assistant has been "
        f"told not to describe the network until the backend responds again "
        f"(`{_cfg.BASE_URL}`).\n\n"
        f"Reason: {status.error}"
    )


def _run_memo() -> dict:
    """Per-session, per-script-run memo table (replaces process-global `_RUN_MEMO`
    so concurrent Streamlit sessions never share or leak state)."""
    memo = st.session_state.get("_run_memo")
    if not isinstance(memo, dict):
        memo = {}
        st.session_state["_run_memo"] = memo
    return memo


def _invalidate_run_memo(*keys: str) -> None:
    memo = st.session_state.get("_run_memo")
    if not isinstance(memo, dict):
        return
    if not keys:
        memo.clear()
    else:
        for k in keys:
            memo.pop(k, None)



def _fetch_timeline() -> dict:
    """Fetch the measurement timeline + forecast horizon for the scrubber (memoised per rerun)."""
    memo = _run_memo()
    if "timeline" in memo:
        return memo["timeline"]
    try:
        r = _tools_module._get_http_pool().get(f"{_cfg.BASE_URL}/api/time/timeline", timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        memo["timeline"] = data
        return data
    except Exception:
        return {"timestamps": [], "n": 0, "current_timestamp": None, "forecast": {}}


def _jump_to_timestamp(ts: str) -> str:
    """Jump the simulation clock directly to `ts` (any direction, instant)."""
    try:
        r = _tools_module._get_http_pool().post(
            f"{_cfg.BASE_URL}/api/time/advance", json={"target_timestamp": ts}, timeout=HTTP_TIMEOUT
        )
        r.raise_for_status()
        _invalidate_run_memo("timeline")
        return r.json().get("new_timestamp", ts)
    except Exception:
        return st.session_state.current_ts


def _reset_if_network_changed() -> str | None:
    """
    Start a fresh conversation when the backend is serving a different network.

    Prior history holds the *old* grid's tool results and the assistant's own
    statements about them. Carrying that into a new network lets the model blend
    two grids — the system prompt would describe the new one while its memory
    describes the other. Correct constants do not help if the memory is wrong.

    Returns the new network's name when a reset happened, else None.
    """
    status = fetch_grid_constants()
    previous = st.session_state.get("_network_fingerprint")
    changed = is_network_change(previous, status)

    # Only record a fingerprint from a real fetch; the fallback constants
    # describe a different grid and would look like a swap on recovery.
    if status.live:
        st.session_state._network_fingerprint = network_fingerprint(status.values)

    if not changed:
        return None

    _reset_conversation_state()
    return status.values.get("name") or "the loaded network"


def _dedupe_tool_results(results):
    """Drop repeated identical tool results, keeping the first of each.

    Observed live: asked for a percentage, the agent called
    `get_current_conditions` a second time to obtain the operands, and the
    operator saw the same conditions table rendered twice. The two payloads
    were byte-identical, so the second told them nothing and invited reading
    it as a second measurement.

    Identity is (tool name, serialised result). Two calls that returned
    anything different — a different timestamp, a different element, a
    re-solve after a topology change — are separate analyses and both render.
    A result that will not serialise is never treated as a duplicate, since
    the safe failure here is showing a chart twice rather than hiding one.
    """
    seen: set[tuple[str, str]] = set()
    kept = []
    for name, result in results:
        try:
            key = (name, json.dumps(result, sort_keys=True, default=str))
        except (TypeError, ValueError):
            kept.append((name, result))
            continue
        if key in seen:
            continue
        seen.add(key)
        kept.append((name, result))
    return kept


def _sync_conversation_title() -> None:
    """Apply an asynchronously generated agent title to session state once ready."""
    cid = st.session_state.get("ui_conversation_id")
    if not cid:
        return
    ready = _conversations.pop_generated_title(cid)
    if ready and st.session_state.get("_conversation_title_source", "fallback") != "user":
        st.session_state._conversation_title = ready
        st.session_state._conversation_title_source = "agent"


def _persist_current_conversation(*, trigger_auto_title: bool = False, touch: bool = True) -> None:
    """Save the active non-empty conversation to disk and optionally request an agent title."""
    msgs = st.session_state.get("messages") or []
    cid = st.session_state.get("ui_conversation_id")
    if not msgs or not cid:
        return
    _sync_conversation_title()
    fp = st.session_state.get("_network_fingerprint") or _current_fingerprint() or ""
    scn = (_fetch_scenarios() or {}).get("current") or ""
    meta = _conversations.save_conversation(
        cid,
        messages=msgs,
        history=st.session_state.get("history") or [],
        discussions=st.session_state.get("discussions") or [],
        title=st.session_state.get("_conversation_title"),
        title_source=st.session_state.get("_conversation_title_source"),
        network_fingerprint=fp,
        scenario=scn,
        system_ts=st.session_state.get("system_ts"),
        created_at=st.session_state.get("_conversation_created_at"),
        touch=touch,
    )
    if meta:
        st.session_state._conversation_title = meta["title"]
        st.session_state._conversation_title_source = meta["title_source"]
        st.session_state._conversation_created_at = meta["created_at"]
    if trigger_auto_title and st.session_state.get("_conversation_title_source", "fallback") == "fallback":
        first_user = next((m.get("text", "") for m in msgs if m.get("role") == "user"), "")
        first_asst = next((m.get("text", "") for m in msgs if m.get("role") == "assistant"), "")
        if first_user:
            _conversations.start_async_title_suggestion(cid, first_user, first_asst)


def _switch_conversation(conv_id: str) -> None:
    """Save the current chat (without reordering it) and restore `conv_id` from disk."""
    if not conv_id or conv_id == st.session_state.get("ui_conversation_id"):
        return
    if st.session_state.get("messages"):
        _persist_current_conversation(touch=False)
    loaded = _conversations.load_conversation(conv_id)
    if loaded is None:
        return
    st.session_state.ui_conversation_id = loaded["id"]
    st.session_state.messages = loaded.get("messages") or []
    st.session_state.history = loaded.get("history") or []
    st.session_state.discussions = loaded.get("discussions") or []
    st.session_state._conversation_title = loaded.get("title") or "New conversation"
    st.session_state._conversation_title_source = loaded.get("title_source") or "fallback"
    st.session_state._conversation_created_at = loaded.get("created_at") or ""
    if loaded.get("system_ts"):
        st.session_state.system_ts = loaded["system_ts"]
    else:
        st.session_state.pop("system_ts", None)
    st.session_state._box_value = ""
    st.session_state._box_n = st.session_state.get("_box_n", 0) + 1
    st.session_state.pop("_box_pending", None)
    st.session_state.pop("_suggestion_used", None)
    st.session_state.pop("_advisor_request", None)
    st.session_state.pop("_suggestion_request", None)
    st.session_state.pop("_conv_editing_id", None)
    _tools_module._last_tool_results.clear()


def _rename_conversation(conv_id: str, new_title: str) -> None:
    """Persist a user-chosen title for `conv_id`."""
    meta = _conversations.rename_conversation(conv_id, new_title)
    if meta and conv_id == st.session_state.get("ui_conversation_id"):
        st.session_state._conversation_title = meta["title"]
        st.session_state._conversation_title_source = "user"
    st.session_state.pop("_conv_editing_id", None)


def _delete_conversation(conv_id: str) -> None:
    """Delete `conv_id` from disk; if it is open, start a fresh empty chat."""
    _conversations.delete_conversation(conv_id)
    st.session_state.pop("_conv_editing_id", None)
    if conv_id == st.session_state.get("ui_conversation_id"):
        _reset_conversation_state(save_current=False)


def _reset_conversation_state(*, save_current: bool = True) -> None:
    """Clear chat memory so the next prompt starts a fresh LLM conversation."""
    if save_current and st.session_state.get("messages"):
        _persist_current_conversation(touch=False)
    st.session_state.history = []
    st.session_state.messages = []
    st.session_state._box_value = ""
    st.session_state._box_n = st.session_state.get("_box_n", 0) + 1
    st.session_state.pop("_box_pending", None)
    st.session_state.pop("_suggestion_used", None)
    st.session_state.pop("discussions", None)
    st.session_state.pop("_advisor_request", None)
    st.session_state.pop("system_ts", None)
    st.session_state.pop("_conversation_title", None)
    st.session_state.pop("_conversation_title_source", None)
    st.session_state.pop("_conversation_created_at", None)
    st.session_state.pop("_conv_editing_id", None)
    st.session_state.ui_conversation_id = uuid.uuid4().hex[:12]
    _tools_module._last_tool_results.clear()


def _path_within(path: pathlib.Path, base: pathlib.Path) -> bool:
    """Return True when path is inside base (or equal)."""
    try:
        path.resolve().relative_to(base.resolve())
        return True
    except Exception:
        return False


def _read_json_file(path: pathlib.Path) -> dict | None:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return None


# Files in systems/ that are not uploads: the bundled demo cases and the
# backend's saved state.
PROTECTED_SYSTEM_FILES = frozenset({
    ".gitkeep", "pglib_opf_case30_ieee.m", "pglib_opf_case30_as.m",
    "pandapower_network_flex.xlsx",
    "assumptions.json", "scenario.json", "proposals.json", "option_sets.json",
})


def _collect_uploaded_cleanup_groups() -> dict[str, list[pathlib.Path]]:
    """Collect grouped uploaded artifacts that can be safely deleted by user choice."""
    groups: dict[str, list[pathlib.Path]] = {}
    seen: set[pathlib.Path] = set()

    def _add(group_name: str, candidate: pathlib.Path | None) -> None:
        if candidate is None:
            return
        p = candidate.resolve()
        if not p.is_file():
            return
        if not (_path_within(p, _DATA_FILES_DIR) or _path_within(p, _SYSTEMS_DIR)):
            return
        if p in seen:
            return
        groups.setdefault(group_name, []).append(p)
        seen.add(p)

    upload_sentinel = _SYSTEMS_DIR / "last_uploaded.json"
    upload_meta = _read_json_file(upload_sentinel)
    if upload_sentinel.is_file():
        _add("Uploaded network restore metadata", upload_sentinel)
    if isinstance(upload_meta, dict):
        net_path = pathlib.Path(str(upload_meta.get("network_path", "")))
        if net_path:
            _add("Current uploaded network file", net_path)

    ts_sentinel = _DATA_FILES_DIR / "last_uploaded_timeseries.json"
    ts_meta = _read_json_file(ts_sentinel)
    if ts_sentinel.is_file() and isinstance(ts_meta, dict) and ts_meta.get("source") == "uploaded":
        _add("Uploaded measurements CSV + restore metadata", ts_sentinel)
        _add(
            "Uploaded measurements CSV + restore metadata",
            pathlib.Path(str(ts_meta.get("csv_path", ""))),
        )

    fc_sentinel = _DATA_FILES_DIR / "last_uploaded_forecast.json"
    fc_meta = _read_json_file(fc_sentinel)
    if fc_sentinel.is_file() and isinstance(fc_meta, dict) and fc_meta.get("source") == "uploaded":
        _add("Uploaded forecast CSV + restore metadata", fc_sentinel)
        _add(
            "Uploaded forecast CSV + restore metadata",
            pathlib.Path(str(fc_meta.get("csv_path", ""))),
        )

    for p in sorted(_DATA_FILES_DIR.glob("uploaded_admittance*.csv")):
        _add("Advanced admittance uploads", p)
    for p in sorted(_DATA_FILES_DIR.glob("*admittance*upload*.csv")):
        _add("Advanced admittance uploads", p)

    for p in sorted(_DATA_FILES_DIR.glob("uploaded_*.csv")):
        _add("Other uploaded-looking CSV files", p)
    for p in sorted(_SYSTEMS_DIR.glob("uploaded_*")):
        if p.suffix.lower() in {".m", ".json", ".xlsx", ".uct", ".zip"}:
            _add("Other uploaded-looking network files", p)

    # Show non-default network files as optional removable artifacts — never a
    # bundled demo case, nor CONDUCTOR's own saved state (settings, scenario,
    # proposals, option sets), which are JSON beside them.
    for p in sorted(_SYSTEMS_DIR.iterdir()) if _SYSTEMS_DIR.is_dir() else []:
        if not p.is_file() or p.name in PROTECTED_SYSTEM_FILES:
            continue
        if p.suffix.lower() in {".m", ".json", ".xlsx", ".uct", ".zip"}:
            _add("Other network files in systems (non-default)", p)

    return groups


def _delete_uploaded_artifacts(paths: list[pathlib.Path]) -> tuple[int, list[str]]:
    """Delete selected files inside data_files/systems and return (count, errors)."""
    deleted = 0
    errors: list[str] = []
    deduped = []
    seen: set[pathlib.Path] = set()
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            deduped.append(rp)
            seen.add(rp)

    for p in deduped:
        if not (_path_within(p, _DATA_FILES_DIR) or _path_within(p, _SYSTEMS_DIR)):
            errors.append(f"Skipped outside managed folders: {p}")
            continue
        if not p.exists() or not p.is_file():
            continue
        try:
            p.unlink()
            deleted += 1
        except Exception as exc:
            errors.append(f"Could not remove {p.name}: {exc}")
    return deleted, errors


def _reset_active_backend_profile(profile_name: str | None = None) -> tuple[bool, str]:
    """Request backend to reload active in-memory state from a YAML profile."""
    import httpx

    try:
        r = httpx.post(
            f"{_cfg.BASE_URL}/api/network/reset_active",
            json={"profile_name": profile_name},
            timeout=HTTP_TIMEOUT,
        )
        r.raise_for_status()
        payload = r.json() if r.content else {}
        if str(payload.get("status", "")).lower() == "success":
            return True, f"Active backend reset to profile '{profile_name}'."
        return False, f"Reset endpoint returned unexpected payload: {payload}"
    except Exception as exc:
        return False, str(exc)


def _list_proposals() -> list[dict] | None:
    """Every proposal, or None when the backend cannot be read (memoised per rerun)."""
    memo = _run_memo()
    if "proposals" in memo:
        return memo["proposals"]
    try:
        r = _tools_module._get_http_pool().get(f"{_cfg.BASE_URL}/api/proposals", timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        out = r.json().get("proposals") or []
        memo["proposals"] = out
        return out
    except Exception:  # noqa: BLE001 — the card says so
        return None


def _proposal_action(path: str) -> None:
    """DELETE a proposal or one of its edits; errors are shown, not raised."""
    try:
        r = _tools_module._get_http_pool().delete(f"{_cfg.BASE_URL}{path}", timeout=HTTP_TIMEOUT)
        if r.status_code >= 400:
            st.session_state._proposal_error = r.json().get("detail", r.text)
    except Exception as exc:  # noqa: BLE001
        st.session_state._proposal_error = str(exc)
    _invalidate_run_memo("proposals", "assumptions", "settings")


def _fetch_assumptions() -> dict | None:
    """The session's study assumptions from the backend, memoised once per
    script run in `st.session_state` so changes show at once without duplicate
    HTTP calls. None when unreachable."""
    memo = _run_memo()
    if "assumptions" in memo:
        return memo["assumptions"]
    try:
        r = _tools_module._get_http_pool().get(f"{_cfg.BASE_URL}/api/assumptions", timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        memo["assumptions"] = data
        return data
    except Exception:  # noqa: BLE001 — the setting says so
        return None


def _settings_now() -> dict | None:
    memo = _run_memo()
    if "settings" not in memo:
        memo["settings"] = _staleness.current(_fetch_assumptions())
    return memo["settings"]


def _rerun_answer(question: str, why: list[str]) -> None:
    """Ask the question again, as a new turn under the current settings."""
    st.session_state._pending_turn = _staleness.rerun_prompt(question, why)
    st.session_state.pop("_attempts_turn", None)


def _fetch_settings() -> dict | None:
    """The session's settings as stored (GET /api/settings); None when unreachable."""
    try:
        r = _tools_module._get_http_pool().get(f"{_cfg.BASE_URL}/api/settings", timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        return r.json()
    except Exception:  # noqa: BLE001 — no note is better than a wrong one
        return None


def _settings_change_record(before: dict | None, after: dict | None) -> dict | None:
    changes = _settings_change.lines(before, after)
    return {"before": before, "after": after, "lines": changes} if changes else None


def _undo_settings(idx: int) -> None:
    """Put back what answer `idx` changed (POST /api/settings/revert)."""
    change = st.session_state.messages[idx].get("settings_change") or {}
    change.pop("error", None)
    try:
        r = _tools_module._get_http_pool().post(
            f"{_cfg.BASE_URL}/api/settings/revert",
            json={"before": change.get("before"), "after": change.get("after")},
            timeout=HTTP_TIMEOUT,
        )
        if r.status_code >= 400:
            change["error"] = r.json().get("detail", r.text)
            return
        change["undone"] = True
        dropped = r.json().get("proposals_dropped") or []
        if dropped:
            change["error"] = "Undone. These proposals no longer apply and were dropped: " + "; ".join(dropped)
    except Exception as exc:  # noqa: BLE001
        change["error"] = f"Could not undo: {exc}"
    _invalidate_run_memo("settings", "assumptions", "proposals")



def _set_load_pf(value: float | None) -> None:
    """Apply (or with None, reset) the load power factor; errors are shown."""
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            r = client.post(f"{_cfg.BASE_URL}/api/assumptions", json={"load_power_factor": value})
        if r.status_code >= 400:
            st.session_state._pf_error = r.json().get("detail", r.text)
    except Exception as exc:  # noqa: BLE001
        st.session_state._pf_error = str(exc)


_LOAD_PF_EXPLAINED = """
The measured (and forecast) data give each substation's **active power only** — MW of
consumption and production. A load's **reactive power** is therefore an assumption:
**Q = P · tan(acos pf)**, lagging (the load draws reactive power).

**What it changes:** every study that uses a measured moment — the security assessment,
N-1, probabilistic risk, hosting capacity, the OPF and flexibility studies, the scans over
time. A lower power factor means more reactive power drawn through the network: lower
voltages, higher currents (line and transformer loading), more losses, more reactive power
imported from the external grid, and a harder starting point for the OPF.

**What it does not change:** the data themselves (nothing is regenerated), and the
**nominal point**, which keeps the reactive power written in the network file.

CONDUCTOR can also run **one study** at another power factor without changing this
setting, and every result states the value it used.
"""


def _env_reflection() -> str:
    """CONDUCTOR_REFLECTION, as the loop reads it: off, warn or inform."""
    return _loop_module.normalise_mode(_loop_module.REFLECTION_MODE)


def _reflection_mode() -> str:
    """The answer-check mode for this turn: the operator's switch, or the
    research setting from the environment when the switch is off."""
    if st.session_state.get("answer_review"):
        return "inform"
    return "warn" if _env_reflection() == "warn" else "off"


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _update_status() -> dict | None:
    """Whether GitHub has a newer version: the launcher's answer when it gave
    one, else asked once here (read-only, never blocks for long, None when
    it cannot tell)."""
    checked, status = _update_check.from_env()
    if checked:
        return status
    return _update_check.check(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _live_fingerprint() -> str:
    """The network the backend serves now, for keying the System tab's caches.

    `_network_fingerprint` is refreshed only when a question is sent (to reset
    the conversation on a swap), so after an upload it still names the network
    before it: a cache keyed on it drew the old network. The live one is read
    here and never written back, so the conversation's own check is untouched."""
    return _current_fingerprint() or st.session_state.get("_network_fingerprint") or "unknown"


def _state_fingerprint() -> str:
    """The network and the model assumptions together: a change of either
    (load power factor, generator models) redraws the map instead of serving
    the cached one."""
    return (f"{_live_fingerprint()}|"
            f"{st.session_state.get('_assumptions_key') or ''}")



def _agent_busy() -> bool:
    """Whether an AI agent call is about to run in this script run."""
    return bool(st.session_state.get("_suggestion_request") or st.session_state.get("_advisor_request"))


def _ui_busy() -> bool:
    """Whether anything is running — a turn or an AI agent call. The panel's
    controls are disabled meanwhile: a click during a run stops it (Streamlit
    interrupts the script), and the work it was doing was lost."""
    return (
        _agent_busy()
        or st.session_state.get("_pending_turn") is not None
        or st.session_state.get("_active_job") is not None
    )


# A request interrupted all the same (a click elsewhere) is kept and resumed on
# the next run, at most this many times, so it can never loop.
_MAX_ATTEMPTS = 2


def _attempt(key: str) -> bool:
    """Count one more attempt at the pending work under `key`; False once it
    has been tried too often (it is then dropped)."""
    n = st.session_state.get(f"_attempts{key}", 0) + 1
    st.session_state[f"_attempts{key}"] = n
    return n <= _MAX_ATTEMPTS


def _api_request(method: str, path: str, body: dict | None = None, error_key: str = "_api_error") -> dict | None:
    """GET or POST a backend path; an error is kept under `error_key` for the panel to show."""
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            r = (client.get(f"{_cfg.BASE_URL}{path}") if method == "get"
                 else client.post(f"{_cfg.BASE_URL}{path}", json=body or {}))
        if r.status_code >= 400:
            st.session_state[error_key] = r.json().get("detail", r.text)
            return None
        return r.json()
    except Exception as exc:  # noqa: BLE001
        st.session_state[error_key] = str(exc)
        return None


def _safe_attention(record: dict | None) -> list[str]:
    """`needs_attention`, never allowed to cost the answer it describes."""
    try:
        return _recommender.needs_attention(record)
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).warning("Could not compute the attention reasons.", exc_info=True)
        return []

