"""Zero-latency deterministic JSON repair, optional-null pruning, and strict jsonschema validation."""

from __future__ import annotations

import copy
import json
import math
import re
from typing import Any

import jsonschema
import referencing
import referencing.exceptions

from mcplatch.contracts import SchemaValidationError

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_UNQUOTED_KEY_RE = re.compile(r"([{\s,])([A-Za-z_][A-Za-z0-9_-]*)\s*:")
_PYTHON_LITERAL_RE = re.compile(r"\b(True|False|None)\b")


def _deny_remote_ref(uri: str) -> referencing.Resource[Any]:
    raise SchemaValidationError(f"Remote schema reference blocked: '{uri}'")


_NO_REMOTE_REGISTRY: referencing.Registry[Any] = referencing.Registry(retrieve=_deny_remote_ref)


def repair_malformed_json(raw_text: str) -> dict[str, Any] | None:
    """Deterministically repair common SLM JSON formatting glitches without re-prompting."""
    if not raw_text or not raw_text.strip():
        return None
    text = raw_text.strip()
    fence = _FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()

    parsed = _extract_first_object(text)
    if parsed is not None:
        return parsed

    repaired = _TRAILING_COMMA_RE.sub(r"\1", text)
    repaired = _PYTHON_LITERAL_RE.sub(
        lambda m: {"True": "true", "False": "false", "None": "null"}[m.group(1)],
        repaired,
    )
    repaired = _UNQUOTED_KEY_RE.sub(r'\1"\2":', repaired)

    parsed = _extract_first_object(repaired)
    if parsed is not None:
        return parsed

    if "'" in repaired:
        sq = repaired.replace("'", '"')
        return _extract_first_object(sq)
    return None


def _extract_first_object(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    pos = 0
    while pos < len(text):
        idx = text.find("{", pos)
        if idx == -1:
            return None
        try:
            obj, _ = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        pos = idx + 1
    return None


def _reject_non_finite(value: Any, *, path: str = "$") -> None:
    """Reject NaN, Infinity, and -Infinity anywhere inside a payload (V5)."""
    if isinstance(value, float) and not math.isfinite(value):
        raise SchemaValidationError(f"{path}: non-finite number {value!r} is not allowed")
    if isinstance(value, dict):
        for k, v in value.items():
            _reject_non_finite(v, path=f"{path}.{k}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _reject_non_finite(item, path=f"{path}[{i}]")


def _allows_null(prop_schema: dict[str, Any]) -> bool:
    t = prop_schema.get("type")
    if t == "null":
        return True
    if isinstance(t, list) and "null" in t:
        return True
    if prop_schema.get("const") is None and "const" in prop_schema:
        return True
    if isinstance(prop_schema.get("enum"), list) and None in prop_schema["enum"]:
        return True
    for combiner in ("anyOf", "oneOf"):
        branches = prop_schema.get(combiner)
        if isinstance(branches, list) and any(isinstance(b, dict) and _allows_null(b) for b in branches):
            return True
    return False


def clean_optional_nulls(payload: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Strip None values ONLY for declared optional fields that do not explicitly allow null.

    Undeclared keys are NEVER stripped (even when None) so strict validation rejects them (R5).
    """
    required = set(schema.get("required") or ())
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    cleaned: dict[str, Any] = {}
    for key, val in payload.items():
        if key not in props:
            # Preserve undeclared keys verbatim so additionalProperties=False rejects them.
            cleaned[key] = val
            continue
        prop_schema = props[key]
        if val is None and key not in required:
            if isinstance(prop_schema, dict) and _allows_null(prop_schema):
                cleaned[key] = None
            continue
        if isinstance(val, dict) and isinstance(prop_schema, dict):
            cleaned[key] = clean_optional_nulls(val, prop_schema)
        else:
            cleaned[key] = val
    return cleaned


def _prepare_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy with additionalProperties=False on every object & no remote $ref."""
    out = copy.deepcopy(schema)
    _harden_schema_node(out)
    return out


def _harden_schema_node(node: Any) -> None:
    if isinstance(node, list):
        for item in node:
            _harden_schema_node(item)
        return
    if not isinstance(node, dict):
        return

    ref = node.get("$ref")
    if isinstance(ref, str) and not ref.startswith("#"):
        raise SchemaValidationError(f"Remote schema reference blocked: '{ref}'")

    t = node.get("type")
    is_object_schema = (
        t == "object"
        or (isinstance(t, list) and "object" in t)
        or "properties" in node
    )
    if is_object_schema:
        node["additionalProperties"] = False

    props = node.get("properties")
    if isinstance(props, dict):
        for prop_schema in props.values():
            _harden_schema_node(prop_schema)

    for key in ("items", "additionalProperties", "not", "if", "then", "else", "propertyNames", "contains"):
        sub = node.get(key)
        if isinstance(sub, dict):
            _harden_schema_node(sub)

    for key in ("prefixItems", "allOf", "anyOf", "oneOf"):
        sub_list = node.get(key)
        if isinstance(sub_list, list):
            for item in sub_list:
                _harden_schema_node(item)

    for defs_key in ("$defs", "definitions", "patternProperties"):
        defs_map = node.get(defs_key)
        if isinstance(defs_map, dict):
            for sub_schema in defs_map.values():
                _harden_schema_node(sub_schema)


def validate_tool_arguments(raw_payload: str | dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Reject non-finite floats, prune declared optional nulls, and validate with jsonschema."""
    if isinstance(raw_payload, str):
        parsed = repair_malformed_json(raw_payload)
        if parsed is None:
            raise SchemaValidationError("Could not parse valid JSON object from model output")
    elif isinstance(raw_payload, dict):
        parsed = dict(raw_payload)
    else:
        raise SchemaValidationError(f"Expected dict or JSON string, got {type(raw_payload).__name__}")

    _reject_non_finite(parsed, path="$")

    if not isinstance(schema, dict):
        raise SchemaValidationError("Tool schema must be a JSON object")

    cleaned = clean_optional_nulls(parsed, schema)
    strict_schema = _prepare_strict_schema(schema)

    try:
        jsonschema.Draft202012Validator.check_schema(strict_schema)
        validator = jsonschema.Draft202012Validator(strict_schema, registry=_NO_REMOTE_REGISTRY)
        validator.validate(cleaned)
    except (jsonschema.ValidationError, jsonschema.SchemaError, referencing.exceptions.Unresolvable) as exc:
        raise SchemaValidationError(str(exc)) from exc

    return cleaned
