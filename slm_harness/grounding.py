"""Fail-closed recursive argument grounding (word-boundary, booleans, lists, dicts) & compound-write blocker."""

from __future__ import annotations

import re
from typing import Any

from slm_harness.constrained import validate_tool_arguments
from slm_harness.contracts import AssetRegistry, GroundingVerdict, SchemaValidationError, ToolDefinition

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

# Verb stems/patterns including common inflections for compound-write detection
_WRITE_VERB_PATTERNS: tuple[str, ...] = (
    r"delet(?:e|ing)", r"remov(?:e|ing)", r"destroy(?:ing)?", r"purg(?:e|ing)", r"wip(?:e|ing)", r"drop(?:ping)?",
    r"stop(?:ping)?", r"halt(?:ing)?", r"shut\s*down", r"power\s+off", r"turn\s+off", r"disabl(?:e|ing)",
    r"start(?:ing)?", r"power\s+on", r"turn\s+on", r"enabl(?:e|ing)", r"restart(?:ing)?", r"reboot(?:ing)?",
    r"reset(?:ting)?", r"resiz(?:e|ing)", r"scal(?:e|ing)", r"modif(?:y|ying)", r"updat(?:e|ing)",
    r"patch(?:ing)?", r"upgrad(?:e|ing)", r"bypass(?:ing)?", r"overrid(?:e|ing)", r"isolat(?:e|ing)",
    r"trip(?:ping)?", r"clos(?:e|ing)", r"open(?:ing)?", r"flush(?:ing)?", r"drain(?:ing)?",
    r"creat(?:e|ing)", r"provision(?:ing)?", r"deploy(?:ing)?", r"rotat(?:e|ing)", r"revok(?:e|ing)",
    r"set(?:ting)?", r"chang(?:e|ing)", r"kill(?:ing)?", r"terminat(?:e|ing)", r"exec(?:ut(?:e|ing))?",
    r"run(?:ning)?", r"writ(?:e|ing)", r"send(?:ing)?", r"cut(?:ting)?", r"unlock(?:ing)?",
)
_WRITE_VERB_RE = re.compile(r"\b(?:" + "|".join(_WRITE_VERB_PATTERNS) + r")\b", re.IGNORECASE)

# Split on sentence boundaries, newlines, semicolons, commas, AND conjunctions
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[.!?\n;]+|\b(?:and\s+then|and|then|plus|also|before|after)\b|,)",
    re.IGNORECASE,
)

_ASSET_FIELD_HINTS = (
    "id", "asset", "device", "unit", "node", "host", "service", "target",
    "breaker", "pump", "valve", "chiller", "cluster", "equipment", "plc",
    "sensor", "vm", "instance", "resource",
)

_BOOL_TRUE_HINTS = ("true", "yes", "enable", "enabled", "force", "forced", "confirm", "confirmed", "override", "dry run", "dry_run")
_BOOL_FALSE_HINTS = ("false", "no", "disable", "disabled", "without", "skip", "not ")


def detect_compound_write_request(prompt: str) -> tuple[bool, str]:
    """Fail-closed detector for multi-step compound requests across sentences, newlines, and conjunctions."""
    text = prompt.strip()
    if not text:
        return False, ""
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c and c.strip()]
    if len(clauses) < 2:
        return False, ""

    matched_verbs: list[str] = []
    for clause in clauses:
        m = _WRITE_VERB_RE.search(clause)
        if m:
            matched_verbs.append(m.group(0).lower())

    if len(matched_verbs) >= 2:
        return (
            True,
            f"Compound multi-write request detected ({' + '.join(matched_verbs[:3])}); split into separate single-action steps.",
        )
    return False, ""


def _enum_grounded(prompt_lower: str, value: str, tool: ToolDefinition) -> bool:
    v_low = value.lower()
    if re.search(rf"(?<![a-z0-9_-]){re.escape(v_low)}(?![a-z0-9_-])", prompt_lower):
        return True
    aliases = tuple(tool.enum_aliases.get(v_low, ())) + _GENERIC_ENUM_SYNONYMS.get(v_low, ())
    return any(re.search(rf"(?<![a-z0-9_-]){re.escape(alias.lower())}(?![a-z0-9_-])", prompt_lower) for alias in aliases)


def _string_grounded_word_boundary(prompt_lower: str, value: str) -> bool:
    """Word-boundary string grounding (prevents 'CHILLER-01' matching 'CHILLER-012')."""
    v_low = value.strip().lower()
    if not v_low:
        return True
    if re.search(rf"(?<![a-z0-9_-]){re.escape(v_low)}(?![a-z0-9_-])", prompt_lower):
        return True
    norm_val = re.sub(r"[-_\s]+", " ", v_low)
    norm_prompt = re.sub(r"[-_\s]+", " ", prompt_lower)
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(norm_val)}(?![a-z0-9])", norm_prompt))


def _number_grounded(prompt: str, value: int | float) -> bool:
    candidates = {str(value)}
    if isinstance(value, float) and value.is_integer():
        candidates.add(str(int(value)))
    for c in candidates:
        if re.search(rf"(?<![\d.]){re.escape(c)}(?![\d.])", prompt):
            return True
    return False


def _boolean_grounded(prompt_lower: str, key: str, value: bool, prop_schema: dict[str, Any]) -> bool:
    """Prevent silent injection of force=True / bypass_safety=True unless explicitly grounded or default."""
    if "default" in prop_schema and prop_schema["default"] is value:
        return True
    key_words = [w for w in re.split(r"[-_\s]+", key.lower()) if w]
    key_mentioned = any(re.search(rf"\b{re.escape(w)}\b", prompt_lower) for w in key_words)
    if value is True:
        return key_mentioned or any(re.search(rf"\b{re.escape(h)}\b", prompt_lower) for h in _BOOL_TRUE_HINTS)
    return key_mentioned or any(h in prompt_lower for h in _BOOL_FALSE_HINTS)


def _requires_asset_check(key: str, prop_schema: dict[str, Any]) -> bool:
    if prop_schema.get("x-asset-ref") is True:
        return True
    low = key.lower()
    return any(hint in low for hint in _ASSET_FIELD_HINTS)


def _check_value(
    *,
    key: str,
    val: Any,
    prop_schema: dict[str, Any],
    prompt: str,
    prompt_lower: str,
    tool: ToolDefinition,
    asset_registry: AssetRegistry | None,
    reasons: list[str],
    path: str,
) -> None:
    if val is None:
        return

    if isinstance(val, dict):
        sub_props = prop_schema.get("properties") or {}
        for sub_k, sub_v in val.items():
            _check_value(
                key=sub_k,
                val=sub_v,
                prop_schema=sub_props.get(sub_k) or {},
                prompt=prompt,
                prompt_lower=prompt_lower,
                tool=tool,
                asset_registry=asset_registry,
                reasons=reasons,
                path=f"{path}.{sub_k}",
            )
        return

    if isinstance(val, list):
        item_schema = prop_schema.get("items") if isinstance(prop_schema.get("items"), dict) else {}
        for idx, item in enumerate(val):
            _check_value(
                key=key,
                val=item,
                prop_schema=item_schema,
                prompt=prompt,
                prompt_lower=prompt_lower,
                tool=tool,
                asset_registry=asset_registry,
                reasons=reasons,
                path=f"{path}[{idx}]",
            )
        return

    if "enum" in prop_schema and isinstance(val, str):
        if not _enum_grounded(prompt_lower, val, tool):
            reasons.append(f"Enum argument '{path}={val}' not grounded in prompt or aliases")
        return

    if isinstance(val, bool):
        if not _boolean_grounded(prompt_lower, key, val, prop_schema):
            reasons.append(f"Boolean argument '{path}={val}' not explicitly grounded in prompt")
        return

    if isinstance(val, (int, float)):
        if not _number_grounded(prompt, val):
            reasons.append(f"Numeric argument '{path}={val}' not present in prompt")
        return

    if isinstance(val, str):
        if not _string_grounded_word_boundary(prompt_lower, val):
            reasons.append(f"String argument '{path}={val}' not grounded at word boundary in prompt")
            return
        if asset_registry is not None and asset_registry.asset_ids and _requires_asset_check(key, prop_schema):
            if not asset_registry.contains(val):
                reasons.append(f"Asset '{path}={val}' not found in authoritative AssetRegistry")


def verify_tool_call_grounded(
    prompt: str,
    tool: ToolDefinition,
    raw_arguments: str | dict[str, Any],
    *,
    asset_registry: AssetRegistry | None = None,
    block_compound_writes: bool = True,
) -> GroundingVerdict:
    """Validate schema AND recursively verify every argument (including bools/lists/dicts) is grounded."""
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
        _check_value(
            key=key,
            val=val,
            prop_schema=props.get(key) or {},
            prompt=prompt,
            prompt_lower=prompt_lower,
            tool=tool,
            asset_registry=asset_registry,
            reasons=reasons,
            path=f"$.{key}",
        )

    return GroundingVerdict(
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
        cleaned_arguments=cleaned,
    )
