"""Fail-closed semantic argument grounding, AssetRegistry verification & compound-write blocking."""

from __future__ import annotations

import re
from typing import Any

from slm_harness.constrained import validate_tool_arguments
from slm_harness.contracts import AssetRegistry, GroundingVerdict, SchemaValidationError, ToolDefinition

# Generic, domain-neutral action verb synonyms for enum grounding
_GENERIC_ENUM_SYNONYMS: dict[str, tuple[str, ...]] = {
    "start": ("power on", "turn on", "boot", "bring up", "enable", "energize"),
    "stop": ("power off", "turn off", "shut down", "shutdown", "halt", "disable", "de-energize"),
    "restart": ("reboot", "cycle", "reset", "bounce"),
    "pause": ("suspend", "freeze", "hold"),
    "resume": ("unpause", "continue", "release"),
    "create": ("add", "new", "provision", "open", "draft"),
    "delete": ("remove", "destroy", "drop", "purge", "wipe"),
    "read": ("get", "list", "show", "inspect", "check", "status"),
}

# Mutating action verbs used to detect compound multi-step write requests
_WRITE_VERBS: tuple[str, ...] = (
    "delete", "remove", "destroy", "purge", "wipe", "drop",
    "stop", "halt", "shutdown", "shut down", "power off", "turn off", "disable",
    "start", "power on", "turn on", "enable", "restart", "reboot", "reset",
    "resize", "scale", "modify", "update", "patch", "upgrade", "bypass",
    "override", "isolate", "trip", "close", "open", "flush", "drain",
    "create", "provision", "deploy", "rotate", "revoke", "snapshot",
)

_CONJUNCTION_RE = re.compile(r"\b(and\s+then|and|then|plus|also|before|after)\b|[,;]", re.IGNORECASE)
_ASSET_FIELD_HINTS = ("id", "asset", "device", "unit", "node", "host", "service", "target", "breaker", "pump", "valve", "chiller", "cluster")


def detect_compound_write_request(prompt: str) -> tuple[bool, str]:
    """Fail-closed detector for multi-step compound requests involving any mutating action."""
    lower = prompt.lower().strip()
    if not lower:
        return False, ""

    clauses = [c.strip() for c in _CONJUNCTION_RE.split(lower) if c and c.strip()]
    # Filter out the captured conjunction tokens themselves
    conj_words = {"and", "then", "and then", "plus", "also", "before", "after"}
    action_clauses = [c for c in clauses if c not in conj_words]
    if len(action_clauses) < 2:
        return False, ""

    matched_verbs: list[str] = []
    for clause in action_clauses:
        for verb in _WRITE_VERBS:
            if re.search(rf"\b{re.escape(verb)}\b", clause):
                matched_verbs.append(verb)
                break

    if len(matched_verbs) >= 2:
        return (
            True,
            f"Compound multi-write request detected ({' + '.join(matched_verbs[:3])}); split into separate single-action steps.",
        )
    return False, ""


def _enum_grounded(prompt_lower: str, value: str, tool: ToolDefinition) -> bool:
    v_low = value.lower()
    if re.search(rf"\b{re.escape(v_low)}\b", prompt_lower):
        return True
    aliases = tuple(tool.enum_aliases.get(v_low, ())) + _GENERIC_ENUM_SYNONYMS.get(v_low, ())
    return any(re.search(rf"\b{re.escape(alias.lower())}\b", prompt_lower) for alias in aliases)


def _string_grounded(prompt_lower: str, value: str) -> bool:
    v_low = value.strip().lower()
    if not v_low:
        return True
    if v_low in prompt_lower:
        return True
    # Allow normalized hyphen/underscore/space equivalence (e.g. "chiller 02" <-> "CHILLER-02")
    norm_val = re.sub(r"[-_\s]+", " ", v_low)
    norm_prompt = re.sub(r"[-_\s]+", " ", prompt_lower)
    return norm_val in norm_prompt


def _number_grounded(prompt: str, value: int | float) -> bool:
    candidates = {str(value)}
    if isinstance(value, float) and value.is_integer():
        candidates.add(str(int(value)))
    for c in candidates:
        if re.search(rf"(?<![\d.]){re.escape(c)}(?![\d.])", prompt):
            return True
    return False


def _is_asset_field(field_name: str) -> bool:
    low = field_name.lower()
    return any(hint in low for hint in _ASSET_FIELD_HINTS)


def verify_tool_call_grounded(
    prompt: str,
    tool: ToolDefinition,
    raw_arguments: str | dict[str, Any],
    *,
    asset_registry: AssetRegistry | None = None,
    block_compound_writes: bool = True,
) -> GroundingVerdict:
    """Validate schema AND deterministically verify every tool argument is grounded."""
    if block_compound_writes:
        is_compound, comp_reason = detect_compound_write_request(prompt)
        if is_compound:
            return GroundingVerdict(
                passed=False,
                reasons=(comp_reason,),
                compound_write_blocked=True,
            )

    try:
        cleaned = validate_tool_arguments(raw_arguments, tool.json_schema)
    except SchemaValidationError as exc:
        return GroundingVerdict(passed=False, reasons=(f"Schema error: {exc}",))

    prompt_lower = prompt.lower()
    props = tool.json_schema.get("properties") or {}
    reasons: list[str] = []

    for key, val in cleaned.items():
        if val is None:
            continue
        prop_schema = props.get(key) or {}

        if "enum" in prop_schema and isinstance(val, str):
            if not _enum_grounded(prompt_lower, val, tool):
                reasons.append(f"Enum argument '{key}={val}' not grounded in prompt or aliases")
            continue

        if isinstance(val, bool):
            continue

        if isinstance(val, (int, float)):
            if not _number_grounded(prompt, val):
                reasons.append(f"Numeric argument '{key}={val}' not present in prompt")
            continue

        if isinstance(val, str):
            if not _string_grounded(prompt_lower, val):
                reasons.append(f"String argument '{key}={val}' not grounded in prompt")
                continue
            if asset_registry is not None and asset_registry.asset_ids and _is_asset_field(key):
                if not asset_registry.contains(val):
                    reasons.append(f"Asset '{key}={val}' not found in authoritative AssetRegistry")

    return GroundingVerdict(
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
        cleaned_arguments=cleaned,
    )
