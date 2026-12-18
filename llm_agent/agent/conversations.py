"""
conversations.py — Persistent multi-conversation store & async agent title suggester.

Each conversation is saved as an atomic JSON file under
`llm_agent/conversations/<id>.json` (override with `CONDUCTOR_CONVERSATIONS_DIR`),
preserving:
  - conversation metadata (`id`, `title`, `title_source`, `network_fingerprint`,
    `scenario`, `created_at`, `updated_at`, `system_ts`)
  - full LLM `history` (provider-neutral message list)
  - full UI `messages` (rehydrating `trace` from each turn's `record` on load)
  - advisor `discussions`

Title lifecycle:
  1. Immediately after the first turn, a clean `fallback_title(...)` is stored so
     the sidebar updates with zero latency.
  2. In parallel on a background daemon thread, `start_async_title_suggestion(...)`
     asks the active LLM provider (tool-less, ~120 tokens) for a concise 3–6 word
     title and updates disk + in-memory cache (`title_source = "agent"`), unless
     the operator has already renamed the conversation (`title_source = "user"`).
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import re
import threading
from datetime import datetime, timezone
from typing import Any

from . import trace as _trace

logger = logging.getLogger(__name__)

_DEFAULT_DIR = pathlib.Path(__file__).resolve().parents[1] / "conversations"
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_MAX_TITLE_LEN = 56
_MAX_FALLBACK_LEN = 46

_STORE_LOCK = threading.Lock()
_TITLE_IN_FLIGHT: set[str] = set()
_GENERATED_TITLES: dict[str, str] = {}

_TITLE_SYSTEM_PROMPT = (
    "You write ultra-concise conversation titles for a power-grid engineering assistant. "
    "Return ONLY a plain title of 3 to 6 words describing the grid topic (no quotes, no "
    "trailing period, no markdown, no prefixes like 'Title:'). Match the user's language."
)


def conversations_dir() -> pathlib.Path | None:
    raw = os.environ.get("CONDUCTOR_CONVERSATIONS_DIR", "").strip()
    if raw:
        return pathlib.Path(raw)
    # Never pollute the operator's real local conversation store during pytest runs
    # unless a test explicitly points CONDUCTOR_CONVERSATIONS_DIR at a temp dir.
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    return _DEFAULT_DIR


def auto_title_enabled() -> bool:
    raw = os.environ.get("CONDUCTOR_AUTO_TITLE", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _path_for(conv_id: str) -> pathlib.Path | None:
    if not isinstance(conv_id, str) or not _SAFE_ID_RE.match(conv_id):
        return None
    root = conversations_dir()
    if root is None:
        return None
    return root / f"{conv_id}.json"


def _clean_title(raw: str, *, max_len: int = _MAX_TITLE_LEN) -> str:
    text = str(raw or "").strip()
    # Keep first non-empty line only.
    for line in text.splitlines():
        line = line.strip()
        if line:
            text = line
            break
    # Strip markdown/quotes/prefixes the model might add.
    text = re.sub(r"^(?:title|título|subject)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = text.strip(" \t\r\n\"'“”‘’`*#-_•")
    text = re.sub(r"\s+", " ", text).rstrip(" .!?;:")
    if len(text) > max_len:
        cut = text[: max_len - 1].rsplit(" ", 1)[0]
        text = (cut if len(cut) >= max_len // 2 else text[: max_len - 1]) + "…"
    return text


def fallback_title(first_user_message: str) -> str:
    """Instant deterministic title derived from the first user prompt."""
    cleaned = _clean_title(first_user_message, max_len=_MAX_FALLBACK_LEN)
    return cleaned or "New conversation"


_RUNTIME_MSG_KEYS = frozenset({"trace", "evidence"})


def _serialise_messages(messages: list[dict]) -> list[dict]:
    """Strip non-JSON runtime objects (`TurnTrace`, `EvidenceLedger`) before writing to disk."""
    out: list[dict] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        clean = {k: v for k, v in msg.items() if k not in _RUNTIME_MSG_KEYS}
        out.append(clean)
    return out


def _rehydrate_messages(messages: list[dict]) -> list[dict]:
    """Rebuild `TurnTrace` objects from persisted turn records on load and strip stale caches."""
    out: list[dict] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        item = {k: v for k, v in msg.items() if k != "evidence"}
        if isinstance(item.get("charts"), list):
            item["charts"] = [
                (pair[0], pair[1])
                for pair in item["charts"]
                if isinstance(pair, (list, tuple)) and len(pair) == 2
            ]
        record = item.get("record")
        if item.get("role") == "assistant" and isinstance(record, dict) and not hasattr(item.get("trace"), "steps"):
            try:
                item["trace"] = _trace.build(record)
            except Exception:  # noqa: BLE001 — never fail a conversation load over a trace
                item["trace"] = None
        else:
            item.setdefault("trace", None)
        out.append(item)
    return out


def _atomic_write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".json.{threading.get_ident()}.tmp")
    raw = json.dumps(payload, ensure_ascii=False, default=str)
    tmp.write_text(raw, encoding="utf-8")
    os.replace(tmp, path)


def _read_json_locked(path: pathlib.Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001 — corrupt file must never break sidebar
        logger.warning("Skipping unreadable conversation file %s", path, exc_info=True)
        return None


def _meta_from(data: dict[str, Any]) -> dict[str, Any]:
    msgs = data.get("messages") or []
    turns = sum(1 for m in msgs if isinstance(m, dict) and m.get("role") == "user")
    return {
        "id": data.get("id", ""),
        "title": data.get("title") or "New conversation",
        "title_source": data.get("title_source") or "fallback",
        "network_fingerprint": data.get("network_fingerprint") or "",
        "scenario": data.get("scenario") or "",
        "created_at": data.get("created_at") or "",
        "updated_at": data.get("updated_at") or "",
        "turns": turns,
    }


def save_conversation(
    conv_id: str,
    *,
    messages: list[dict],
    history: list[dict],
    discussions: list[dict] | None = None,
    title: str | None = None,
    title_source: str | None = None,
    network_fingerprint: str | None = None,
    scenario: str | None = None,
    system_ts: str | None = None,
    created_at: str | None = None,
    touch: bool = True,
) -> dict[str, Any] | None:
    """Persist a conversation atomically to disk. Empty chats are skipped."""
    if not messages:
        return None
    path = _path_for(conv_id)
    if path is None:
        return None

    now = _utc_now()
    first_user = next((m.get("text", "") for m in messages if isinstance(m, dict) and m.get("role") == "user"), "")

    with _STORE_LOCK:
        existing = _read_json_locked(path) or {}
        # Never overwrite an already-saved user or agent title with a weaker fallback title.
        existing_src = existing.get("title_source")
        existing_title = existing.get("title")
        chosen_title = title
        chosen_src = title_source
        if not chosen_title:
            if existing_title:
                chosen_title = existing_title
                chosen_src = existing_src or "fallback"
            else:
                chosen_title = fallback_title(first_user)
                chosen_src = "fallback"
        elif chosen_src == "fallback" and existing_src in ("user", "agent") and existing_title:
            chosen_title = existing_title
            chosen_src = existing_src

        payload = {
            "version": 1,
            "id": conv_id,
            "title": _clean_title(chosen_title) or "New conversation",
            "title_source": chosen_src or "fallback",
            "network_fingerprint": network_fingerprint or existing.get("network_fingerprint") or "",
            "scenario": scenario or existing.get("scenario") or "",
            "created_at": created_at or existing.get("created_at") or now,
            "updated_at": now if (touch or not existing.get("updated_at")) else existing["updated_at"],
            "system_ts": system_ts if system_ts is not None else existing.get("system_ts"),
            "history": list(history or []),
            "messages": _serialise_messages(messages),
            "discussions": list(discussions or []),
        }
        _atomic_write_json(path, payload)
        return _meta_from(payload)


def load_conversation(conv_id: str) -> dict[str, Any] | None:
    """Load one persisted conversation from disk and rehydrate message traces."""
    path = _path_for(conv_id)
    if path is None:
        return None
    with _STORE_LOCK:
        data = _read_json_locked(path)
    if data is None:
        return None
    data["messages"] = _rehydrate_messages(data.get("messages") or [])
    data.setdefault("history", [])
    data.setdefault("discussions", [])
    return data


def list_conversations(*, network_fingerprint: str | None = None) -> list[dict[str, Any]]:
    """List saved conversations sorted newest-first, optionally filtered by network."""
    root = conversations_dir()
    if root is None or not root.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    with _STORE_LOCK:
        files = list(root.glob("*.json"))
        for path in files:
            data = _read_json_locked(path)
            if not data or not data.get("id"):
                continue
            if network_fingerprint and data.get("network_fingerprint") not in (network_fingerprint, ""):
                continue
            rows.append(_meta_from(data))
    rows.sort(key=lambda r: r.get("updated_at") or "", reverse=True)
    return rows


def rename_conversation(conv_id: str, new_title: str) -> dict[str, Any] | None:
    """Rename a saved conversation and mark `title_source = 'user'`."""
    cleaned = _clean_title(new_title)
    if not cleaned:
        return None
    path = _path_for(conv_id)
    if path is None:
        return None
    with _STORE_LOCK:
        data = _read_json_locked(path)
        if data is None:
            return None
        data["title"] = cleaned
        data["title_source"] = "user"
        _atomic_write_json(path, data)
        _GENERATED_TITLES.pop(conv_id, None)
        return _meta_from(data)


def delete_conversation(conv_id: str) -> bool:
    """Delete a saved conversation file from disk."""
    path = _path_for(conv_id)
    if path is None:
        return False
    with _STORE_LOCK:
        _GENERATED_TITLES.pop(conv_id, None)
        if path.is_file():
            try:
                path.unlink()
                return True
            except OSError:
                logger.warning("Could not delete conversation %s", path, exc_info=True)
                return False
        return False


def suggest_title(user_text: str, assistant_text: str = "", *, provider=None) -> str | None:
    """Ask the active LLM provider for a concise 3–6 word title (tool-less, single call).

    Returns the cleaned title string or None on any provider error.
    """
    snippet_q = (user_text or "").strip()[:300]
    snippet_a = (assistant_text or "").strip()[:350]
    if not snippet_q:
        return None
    prompt = f"User question: {snippet_q}"
    if snippet_a:
        prompt += f"\nAssistant answer summary: {snippet_a}"
    try:
        from .providers import get_provider
        from .providers.base import user_message

        llm = provider or get_provider()
        resp = llm.chat([user_message(prompt)], tools=[], system=_TITLE_SYSTEM_PROMPT)
        title = _clean_title(getattr(resp, "text", "") or "")
        return title or None
    except Exception:  # noqa: BLE001 — title generation is best-effort, never fatal
        logger.debug("Agent title suggestion failed; keeping fallback title.", exc_info=True)
        return None


def is_title_pending(conv_id: str) -> bool:
    """True while an async agent title request is in flight for `conv_id`."""
    with _STORE_LOCK:
        return conv_id in _TITLE_IN_FLIGHT


def pop_generated_title(conv_id: str) -> str | None:
    """Return and clear an asynchronously generated title for `conv_id`, if ready."""
    with _STORE_LOCK:
        return _GENERATED_TITLES.pop(conv_id, None)


def start_async_title_suggestion(
    conv_id: str,
    user_text: str,
    assistant_text: str = "",
    *,
    provider=None,
) -> threading.Thread | None:
    """Generate an agent-suggested title on a background daemon thread.

    Updates the on-disk conversation file only if it still has `title_source == 'fallback'`
    (never overwriting a user-edited title).
    """
    if not auto_title_enabled():
        return None
    path = _path_for(conv_id)
    if path is None:
        return None
    with _STORE_LOCK:
        if conv_id in _TITLE_IN_FLIGHT:
            return None
        _TITLE_IN_FLIGHT.add(conv_id)

    def _worker() -> None:
        try:
            title = suggest_title(user_text, assistant_text, provider=provider)
            if not title:
                return
            with _STORE_LOCK:
                data = _read_json_locked(path)
                if data is not None and data.get("title_source") == "fallback":
                    data["title"] = title
                    data["title_source"] = "agent"
                    _atomic_write_json(path, data)
                    _GENERATED_TITLES[conv_id] = title
        finally:
            with _STORE_LOCK:
                _TITLE_IN_FLIGHT.discard(conv_id)

    thread = threading.Thread(target=_worker, daemon=True, name=f"conductor-title-{conv_id[:6]}")
    thread.start()
    return thread
