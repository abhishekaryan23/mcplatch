"""Zero-latency deterministic JSON repair, optional-null pruning, and strict schema validation."""

from __future__ import annotations

import json
import re
from typing import Any

from slm_harness.contracts import SchemaValidationError

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_UNQUOTED_KEY_RE = re.compile(r'([{\s,])([A-Za-z_][A-Za-z0-9_-]*)\s*:')
_PYTHON_LITERAL_RE = re.compile(r"\b(True|False|None)\b")


def repair_malformed_json(raw_text: str) -> dict[str, Any] | None:
    """Deterministically repair common SLM JSON formatting glitches without re-prompting."""
    if not raw_text or not raw_text.strip():
        return None
    text = raw_text.strip()
    fence = _FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()

    # Fast path: valid JSON object already present
    parsed = _extract_first_object(text)
    if parsed is not None:
        return parsed

    # Deterministic repairs: trailing commas, Python booleans/None, single quotes, unquoted keys
    repaired = _TRAILING_COMMA_RE.sub(r"\1", text)
    repaired = _PYTHON_LITERAL_RE.sub(
        lambda m: {"True": "true", "False": "false", "None": "null"}[m.group(1)],
        repaired,
    )
    repaired = _UNQUOTED_KEY_RE.sub(r'\1"\2":', repaired)

    parsed = _extract_first_object(repaired)
    if parsed is not None:
        return parsed

    # Last-resort single-quote normalization when no double quotes exist inside keys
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


def _allows_null(prop_schema: dict[str, Any]) -> bool:
    t = prop_schema.get("type")
    if t == "null":
        return True
    if isinstance(t, list) and "null" in t:
        return True
    return False


def clean_optional_nulls(payload: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Strip None values for optional fields that do not explicitly allow null."""
    required = set(schema.get("required") or ())
    props = schema.get("properties") or {}
    cleaned: dict[str, Any] = {}
    for key, val in payload.items():
        if val is None and key not in required:
            prop_schema = props.get(key)
            if isinstance(prop_schema, dict) and _allows_null(prop_schema):
                cleaned[key] = None
            continue
        cleaned[key] = val
    return cleaned


def _matches_type(value: Any, expected: str | list[str]) -> bool:
    types = expected if isinstance(expected, list) else [expected]
    for t in types:
        if t == "null" and value is None:
            return True
        if t == "boolean" and isinstance(value, bool):
            return True
        if t == "integer" and isinstance(value, int) and not isinstance(value, bool):
            return True
        if t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if t == "string" and isinstance(value, str):
            return True
        if t == "array" and isinstance(value, list):
            return True
        if t == "object" and isinstance(value, dict):
            return True
    return False


def validate_tool_arguments(raw_payload: str | dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Repair, prune optional nulls, and strictly validate a tool's argument object."""
    if isinstance(raw_payload, str):
        parsed = repair_malformed_json(raw_payload)
        if parsed is None:
            raise SchemaValidationError("Could not parse valid JSON object from model output")
    elif isinstance(raw_payload, dict):
        parsed = dict(raw_payload)
    else:
        raise SchemaValidationError(f"Expected dict or JSON string, got {type(raw_payload).__name__}")

    cleaned = clean_optional_nulls(parsed, schema)
    _validate_object(cleaned, schema, path="$")
    return cleaned


def _validate_object(obj: dict[str, Any], schema: dict[str, Any], *, path: str) -> None:
    required = schema.get("required") or []
    props = schema.get("properties") or {}
    additional_allowed = schema.get("additionalProperties", True)

    for req_key in required:
        if req_key not in obj or obj[req_key] is None:
            raise SchemaValidationError(f"{path}.{req_key}: missing required property")

    for key, val in obj.items():
        if key not in props:
            if additional_allowed is False:
                raise SchemaValidationError(f"{path}.{key}: unexpected additional property")
            continue
        _validate_node(val, props[key], path=f"{path}.{key}")


def _validate_node(value: Any, schema: dict[str, Any], *, path: str) -> None:
    if not isinstance(schema, dict):
        return
    expected_type = schema.get("type")
    if expected_type is not None and not _matches_type(value, expected_type):
        raise SchemaValidationError(f"{path}: expected type '{expected_type}', got {type(value).__name__}")
    if "enum" in schema and value not in schema["enum"]:
        raise SchemaValidationError(f"{path}: value {value!r} not in enum {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise SchemaValidationError(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise SchemaValidationError(f"{path}: {value} > maximum {schema['maximum']}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise SchemaValidationError(f"{path}: length {len(value)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise SchemaValidationError(f"{path}: length {len(value)} > maxLength {schema['maxLength']}")
    if isinstance(value, dict) and "properties" in schema:
        _validate_object(value, schema, path=path)
    if isinstance(value, list) and "items" in schema and isinstance(schema["items"], dict):
        for i, item in enumerate(value):
            _validate_node(item, schema["items"], path=f"{path}[{i}]")
