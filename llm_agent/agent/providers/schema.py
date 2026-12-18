"""
schema.py — Neutral JSON Schema tool definitions and provider dialect converters.

`tool_schemas.TOOLS` is the single source of truth, expressed in neutral,
zero-dependency JSON Schema types (`ToolBundle`, `ToolDeclaration`, `ToolSchema`)
derived from `backend/schemas.py` Pydantic models + `tool_registry.py` metadata.

Providers that speak plain JSON Schema (OpenAI, Anthropic, Ollama, OpenAI-compat)
consume the neutral format directly via `to_json_schema_tools(...)`, without
importing `google.genai`. Only `GeminiProvider` converts neutral tools into
`google.genai.types.Tool` on demand via `to_gemini_tools(...)`.

Legacy `google.genai.types.Tool` / `FunctionDeclaration` inputs remain accepted
by `to_json_schema_tools` and `function_declarations` for backward compatibility.
"""

from __future__ import annotations

import copy
import threading
from dataclasses import dataclass, field
from typing import Any

_JSON_SCHEMA_CACHE: dict[tuple[int, ...], list[dict]] = {}
_JSON_SCHEMA_CACHE_LOCK = threading.Lock()
_JSON_SCHEMA_CACHE_MAX = 32

_GEMINI_TOOL_CACHE: dict[tuple[int, ...], list[Any]] = {}
_GEMINI_TOOL_CACHE_LOCK = threading.Lock()
_GEMINI_TOOL_CACHE_MAX = 32

# Internal backend fields never exposed directly in tool schemas (handled by
# tool_registry shared-argument injection or backend transport plumbing).
_INTERNAL_MODEL_FIELDS = frozenset({
    "data_source",
    "timestamp",
    "network",
    "load_power_factor",
    "assume_unit_sources",
    "progress_id",
    "remember",
})


# ---------------------------------------------------------------------------
# Neutral, zero-dependency JSON Schema containers
# ---------------------------------------------------------------------------

@dataclass
class ToolSchema:
    """Neutral JSON Schema node with attribute access and dict serialization."""

    type: str = "object"
    description: str | None = None
    properties: dict[str, ToolSchema] | None = None
    required: list[str] | None = None
    items: ToolSchema | None = None
    enum: list[Any] | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | ToolSchema) -> ToolSchema:
        if isinstance(raw, ToolSchema):
            return raw
        if not isinstance(raw, dict):
            # Duck-type legacy genai.types.Schema
            if hasattr(raw, "model_dump"):
                raw = _normalize(raw.model_dump(exclude_none=True))
            else:
                raise TypeError(f"Unsupported schema object: {type(raw)!r}")
        norm = _normalize(raw)
        raw_props = norm.get("properties")
        props = (
            {k: cls.from_dict(v) for k, v in raw_props.items()}
            if isinstance(raw_props, dict)
            else None
        )
        raw_items = norm.get("items")
        items = cls.from_dict(raw_items) if isinstance(raw_items, (dict, ToolSchema)) else None
        req = list(norm["required"]) if norm.get("required") else None
        enum = list(norm["enum"]) if norm.get("enum") is not None else None
        return cls(
            type=str(norm.get("type", "object")).lower(),
            description=norm.get("description"),
            properties=props,
            required=req,
            items=items,
            enum=enum,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.type}
        if self.description is not None:
            out["description"] = self.description
        if self.enum is not None:
            out["enum"] = list(self.enum)
        if self.items is not None:
            out["items"] = self.items.to_dict()
        if self.properties is not None:
            out["properties"] = {k: v.to_dict() for k, v in self.properties.items()}
        if self.required:
            out["required"] = list(self.required)
        return out

    def model_dump(self, *, exclude_none: bool = True) -> dict[str, Any]:
        return self.to_dict()


@dataclass
class ToolDeclaration:
    """Neutral function declaration (provider-independent)."""

    name: str
    description: str = ""
    parameters: ToolSchema = field(default_factory=lambda: ToolSchema(type="object", properties={}))

    def model_dump(self, *, exclude_none: bool = True) -> dict[str, Any]:
        params = self.parameters.to_dict()
        if params.get("type") == "object" and "properties" not in params:
            params["properties"] = {}
        return {
            "name": self.name,
            "description": self.description,
            "parameters": params,
        }

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": self.model_dump(),
        }


@dataclass
class ToolBundle:
    """Neutral group of tool declarations (drop-in shape for `.function_declarations`)."""

    function_declarations: list[ToolDeclaration] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pydantic → Neutral JSON Schema property extractor
# ---------------------------------------------------------------------------

def _unwrap_json_schema_node(node: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    """Simplify a Pydantic v2 JSON Schema property node into clean OpenAPI/JSON Schema."""
    if "$ref" in node:
        ref_name = node["$ref"].rsplit("/", 1)[-1]
        node = defs.get(ref_name, {})

    if "anyOf" in node:
        non_null = [branch for branch in node["anyOf"] if branch.get("type") != "null"]
        if len(non_null) == 1:
            return _unwrap_json_schema_node(non_null[0], defs)
        # Union like `int | str` (e.g. HostingCapacityRequest.bus) → string is most general
        types = {b.get("type") for b in non_null if isinstance(b, dict)}
        if "string" in types:
            return {"type": "string"}
        if "number" in types:
            return {"type": "number"}
        if non_null:
            return _unwrap_json_schema_node(non_null[0], defs)

    out: dict[str, Any] = {}
    kind = node.get("type")
    if kind:
        out["type"] = kind
    elif "enum" in node:
        out["type"] = "string"
    elif "properties" in node or "additionalProperties" in node:
        out["type"] = "object"
    else:
        out["type"] = "string"

    if "enum" in node:
        out["enum"] = list(node["enum"])
    if out["type"] == "array":
        raw_items = node.get("items")
        if isinstance(raw_items, dict):
            out["items"] = _unwrap_json_schema_node(raw_items, defs)
        else:
            out["items"] = {"type": "string"}
    return out


def properties_from_pydantic(
    model_cls: type,
    descriptions: dict[str, str],
    *,
    include: set[str] | tuple[str, ...] | list[str] | None = None,
    exclude: set[str] | tuple[str, ...] | list[str] | None = None,
    overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Derive neutral JSON Schema property specs from a Pydantic BaseModel.

    Uses `model_cls.model_json_schema()` as the single source of truth for
    field types, array items, and Literal enums, pairing each field with its
    concise operator-facing description from `descriptions` (and optional
    structural `overrides` for complex nested objects/arrays).
    """
    raw_schema = model_cls.model_json_schema()
    defs = raw_schema.get("$defs") or {}
    model_props = raw_schema.get("properties") or {}
    excluded = _INTERNAL_MODEL_FIELDS | set(exclude or ())
    included = set(include) if include is not None else None
    overrides = overrides or {}

    result: dict[str, dict[str, Any]] = {}
    for field_name, field_schema in model_props.items():
        if field_name in excluded:
            continue
        if included is not None and field_name not in included:
            continue
        if field_name in overrides:
            spec = copy.deepcopy(overrides[field_name])
            if "description" not in spec and field_name in descriptions:
                spec["description"] = descriptions[field_name]
            result[field_name] = spec
            continue
        if field_name not in descriptions:
            # Fields without a curated tool description are backend-only knobs
            # unless explicitly included via `include`.
            if included is None:
                continue
        spec = _unwrap_json_schema_node(field_schema, defs)
        if field_name in descriptions:
            spec["description"] = descriptions[field_name]
        result[field_name] = spec

    # Append any override-only properties not present on the Pydantic model
    # (e.g. client-side wrapper arguments such as `screen_n1` or `steps`).
    for field_name, spec in overrides.items():
        if field_name not in result:
            merged = copy.deepcopy(spec)
            if "description" not in merged and field_name in descriptions:
                merged["description"] = descriptions[field_name]
            result[field_name] = merged
    return result


# ---------------------------------------------------------------------------
# Dialect normalisation & converters
# ---------------------------------------------------------------------------

def _normalize(node: Any) -> Any:
    """Recursively lower-case genai `type` enums into JSON Schema types."""
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key == "type":
                raw = getattr(value, "value", value)
                out[key] = raw.lower() if isinstance(raw, str) else raw
            else:
                out[key] = _normalize(value)
        return out
    if isinstance(node, list):
        return [_normalize(item) for item in node]
    return node


def function_declarations(tools: list) -> list:
    """Flatten `ToolBundle` or legacy genai `Tool` wrappers into declarations."""
    out: list = []
    for tool in tools:
        if isinstance(tool, ToolDeclaration):
            out.append(tool)
        elif isinstance(tool, dict) and tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            out.append(
                ToolDeclaration(
                    name=fn["name"],
                    description=fn.get("description", ""),
                    parameters=ToolSchema.from_dict(fn.get("parameters") or {"type": "object", "properties": {}}),
                )
            )
        else:
            out.extend(getattr(tool, "function_declarations", None) or [])
    return out


def to_json_schema_tools(tools: list) -> list[dict]:
    """Convert neutral `ToolBundle`s (or legacy genai `Tool`s) into OpenAI/Ollama JSON Schema dicts.

    Returns a list of::

        {"type": "function",
         "function": {"name": ..., "description": ..., "parameters": {...}}}

    Results are cached per tuple of declaration identities so 37+ schemas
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
        if isinstance(fd, ToolDeclaration):
            converted.append(fd.to_openai_dict())
            continue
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


def _to_gemini_schema(node: ToolSchema | dict[str, Any], types_mod: Any) -> Any:
    """Recursively convert a neutral ToolSchema/dict into `google.genai.types.Schema`."""
    d = node.to_dict() if isinstance(node, ToolSchema) else _normalize(node)
    kind = str(d.get("type", "object")).upper()
    kwargs: dict[str, Any] = {"type": getattr(types_mod.Type, kind, types_mod.Type.OBJECT)}
    if d.get("description"):
        kwargs["description"] = d["description"]
    if d.get("enum") is not None:
        kwargs["enum"] = list(d["enum"])
    if d.get("items") is not None:
        kwargs["items"] = _to_gemini_schema(d["items"], types_mod)
    if d.get("properties") is not None:
        kwargs["properties"] = {
            k: _to_gemini_schema(v, types_mod) for k, v in d["properties"].items()
        }
    if d.get("required"):
        kwargs["required"] = list(d["required"])
    return types_mod.Schema(**kwargs)


def to_gemini_tools(tools: list) -> list[Any]:
    """Lazily convert neutral `ToolBundle`s into `google.genai.types.Tool` objects.

    Already-converted `genai.types.Tool` objects or test sentinels are passed
    through unchanged.
    """
    if not tools:
        return []

    needs_convert = any(
        isinstance(t, (ToolBundle, ToolDeclaration, dict)) for t in tools
    )
    if not needs_convert:
        return list(tools)

    fds = function_declarations(tools)
    cache_key = tuple(id(fd) for fd in fds)
    with _GEMINI_TOOL_CACHE_LOCK:
        hit = _GEMINI_TOOL_CACHE.get(cache_key)
    if hit is not None:
        return hit

    from google.genai import types as genai_types

    out: list[Any] = []
    neutral_fds: list[ToolDeclaration] = []
    for item in tools:
        if isinstance(item, ToolBundle):
            neutral_fds.extend(item.function_declarations)
        elif isinstance(item, ToolDeclaration):
            neutral_fds.append(item)
        elif isinstance(item, dict) and item.get("type") == "function":
            fn = item["function"]
            neutral_fds.append(
                ToolDeclaration(
                    name=fn["name"],
                    description=fn.get("description", ""),
                    parameters=ToolSchema.from_dict(fn.get("parameters") or {"type": "object", "properties": {}}),
                )
            )
        else:
            out.append(item)

    if neutral_fds:
        gemini_fds = [
            genai_types.FunctionDeclaration(
                name=fd.name,
                description=fd.description,
                parameters=_to_gemini_schema(fd.parameters, genai_types),
            )
            for fd in neutral_fds
        ]
        out.append(genai_types.Tool(function_declarations=gemini_fds))

    with _GEMINI_TOOL_CACHE_LOCK:
        if len(_GEMINI_TOOL_CACHE) >= _GEMINI_TOOL_CACHE_MAX:
            _GEMINI_TOOL_CACHE.clear()
        _GEMINI_TOOL_CACHE[cache_key] = out
    return out
