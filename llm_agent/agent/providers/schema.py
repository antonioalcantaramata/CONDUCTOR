"""
schema.py — Tool schema conversion between provider dialects.

`tool_schemas.TOOLS` stays the single source of truth, expressed in
google-genai's `FunctionDeclaration` types. Providers that speak plain JSON
Schema (Ollama, and the OpenAI-compatible world generally) get a converted
view produced here, so tool definitions never have to be maintained twice.

The only real difference between the two dialects is that genai serialises
`type` as an upper-case enum (`OBJECT`, `STRING`) while JSON Schema wants
lower-case (`object`, `string`). Everything else — nested properties,
`required`, `enum`, array `items` — round-trips unchanged.
"""

from __future__ import annotations

import copy
import threading
from typing import Any

_JSON_SCHEMA_CACHE: dict[tuple[int, ...], list[dict]] = {}
_JSON_SCHEMA_CACHE_LOCK = threading.Lock()
_JSON_SCHEMA_CACHE_MAX = 32


def _normalize(node: Any) -> Any:
    """Recursively lower-case genai `type` enums into JSON Schema types."""
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key == "type":
                # genai dumps either a Type enum or its string name.
                raw = getattr(value, "value", value)
                out[key] = raw.lower() if isinstance(raw, str) else raw
            else:
                out[key] = _normalize(value)
        return out
    if isinstance(node, list):
        return [_normalize(item) for item in node]
    return node


def function_declarations(tools: list) -> list:
    """Flatten genai `Tool` wrappers into their `FunctionDeclaration` list."""
    return [fd for tool in tools for fd in (tool.function_declarations or [])]


def to_json_schema_tools(tools: list) -> list[dict]:
    """
    Convert genai `Tool` objects into OpenAI/Ollama-style tool definitions.

    Returns a list of::

        {"type": "function",
         "function": {"name": ..., "description": ..., "parameters": {...}}}

    The result is plain JSON-serialisable data, ready to POST to Ollama.
    Results are cached per tuple of FunctionDeclaration identities so 36+ schemas
    are not re-serialised on every LLM request.
    """
    fds = function_declarations(tools)
    cache_key = tuple(id(fd) for fd in fds)
    with _JSON_SCHEMA_CACHE_LOCK:
        hit = _JSON_SCHEMA_CACHE.get(cache_key)
    if hit is not None:
        return copy.deepcopy(hit)

    converted: list[dict] = []
    for fd in fds:
        dumped = fd.model_dump(exclude_none=True)
        parameters = _normalize(
            dumped.get("parameters") or {"type": "object", "properties": {}}
        )
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": dumped["name"],
                    "description": dumped.get("description", ""),
                    "parameters": parameters,
                },
            }
        )

    with _JSON_SCHEMA_CACHE_LOCK:
        if len(_JSON_SCHEMA_CACHE) >= _JSON_SCHEMA_CACHE_MAX:
            _JSON_SCHEMA_CACHE.clear()
        _JSON_SCHEMA_CACHE[cache_key] = converted
    return copy.deepcopy(converted)
