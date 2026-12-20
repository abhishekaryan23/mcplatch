"""Fail-closed recursive argument grounding (word-boundary, booleans, lists, dicts) & compound-write blocker."""

from __future__ import annotations

import re
from typing import Any

from mcplatch.constrained import validate_tool_arguments
from mcplatch.contracts import AssetRegistry, GroundingVerdict, SchemaValidationError, ToolDefinition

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

# Split clauses without breaking decimal numbers like 21.5 (only split '.' when NOT between two digits)
_PUNCT_CLAUSE_RE = re.compile(r"(?:(?<!\d)\.|\.(?!\d)|[!\?\n;,])+")
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:(?:(?<!\d)\.|\.(?!\d)|[!\?\n;,&+])+|\b(?:and\s+then|as\s+well\s+as|and|then|plus|also|before|after|while)\b)",
    re.IGNORECASE,
)

_REMINDER_PREFIX_RE = re.compile(
    r"\b(?:do\s+not|don't|dont|never)\s+(?:forget|fail|neglect)\b",
    re.IGNORECASE,
)

# Fixed-length exclusion introducers ONLY (no backtracking wildcards — strictly O(N))
_NEGATION_TOKENS = (
    r"(?:and\s+)?do\s+not|"
    r"(?:and\s+)?don't|"
    r"(?:and\s+)?dont|"
    r"(?:and\s+)?never|"
    r"but\s+not|"
    r"except\s+for|"
    r"except|"
    r"excluding|"
    r"besides|"
    r"other\s+than|"
    r"without|"
    r"instead\s+of|"
    r"rather\s+than|"
    r"ignore|"
    r"avoid|"
    r"skip|"
    r"keep\s+away\s+from|"
    r"must\s+not|"
    r"should\s+not|"
    r"cannot|"
    r"can't|"
    r"not"
)
_NEGATION_SUBSPLIT_RE = re.compile(rf"(?i)\b(?=(?:{_NEGATION_TOKENS})\b)")
_NEGATION_CLAUSE_RE = re.compile(rf"(?i)\b(?:{_NEGATION_TOKENS})\b")

_IDENTIFIER_TOKEN_RE = re.compile(r"\b(?:[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)+|[A-Za-z]+\d+)\b")
_ASSET_ID_SHAPE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*[-_][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*$")
_FROM_TO_TRANSITION_RE = re.compile(r"\bfrom\s+[+-]?\d+(?:\.\d+)?\s+(?=to\s+[+-]?\d)", re.IGNORECASE)

_ASSET_FIELD_HINTS = (
    "id", "asset", "device", "unit", "node", "host", "service", "target",
    "breaker", "pump", "valve", "chiller", "cluster", "equipment", "plc",
    "sensor", "vm", "instance", "resource", "tank", "fan", "motor", "boiler",
    "turbine", "generator", "switch", "panel", "meter", "relay", "compressor",
    "reactor", "vessel", "line", "pipe", "zone", "rack", "server", "endpoint",
    "source",
)
_SOURCE_ROLE_TOKENS = frozenset({"source", "from"})
_TARGET_ROLE_TOKENS = frozenset({"target", "to"})
_OLD_VALUE_TOKENS = frozenset({"from", "old", "source", "min", "start", "initial", "prev", "previous"})

_BOOL_FALSE_RE = re.compile(
    r"\b(?:false|no|without|disable|disabled|skip|not|never|don't|dont|do\s+not)\b",
    re.IGNORECASE,
)


def _split_trailing_negated_pair(clause: str, start_word: str, end_word: str) -> tuple[list[str], list[str]]:
    """O(N) splitter for bounded phrases like 'leave X alone' or 'keep X untouched'."""
    low = clause.lower()
    if end_word not in low or start_word not in low:
        return [clause], []
    end_re = re.compile(rf"\b{re.escape(end_word)}\b")
    start_re = re.compile(rf"\b{re.escape(start_word)}\b")
    end_matches = list(end_re.finditer(low))
    if not end_matches:
        return [clause], []
    # Match each end marker to the closest preceding start marker (single forward pass).
    start_positions = [m.start() for m in start_re.finditer(low)]
    if not start_positions:
        return [clause], []

    neg_ranges: list[tuple[int, int]] = []
    s_idx = 0
    for em in end_matches:
        last_start = -1
        while s_idx < len(start_positions) and start_positions[s_idx] < em.start():
            last_start = start_positions[s_idx]
            s_idx += 1
        if last_start != -1:
            if neg_ranges and last_start <= neg_ranges[-1][1]:
                neg_ranges[-1] = (neg_ranges[-1][0], em.end())
            else:
                neg_ranges.append((last_start, em.end()))

    if not neg_ranges:
        return [clause], []

    aff: list[str] = []
    neg: list[str] = []
    cursor = 0
    for start, end in neg_ranges:
        if start > cursor:
            piece = clause[cursor:start].strip()
            if piece:
                aff.append(piece)
        neg_piece = clause[start:end].strip()
        if neg_piece:
            neg.append(neg_piece)
        cursor = end
    if cursor < len(clause):
        tail = clause[cursor:].strip()
        if tail:
            aff.append(tail)
    return aff, neg


def _split_affirmative_and_negated(prompt: str) -> tuple[str, str]:
    """Split prompt into affirmative and negated/excluded clause text in strict O(N) time."""
    normalized = prompt.replace("\u2019", "'").replace("\u2018", "'")
    normalized = _REMINDER_PREFIX_RE.sub("remember", normalized)

    affirmative: list[str] = []
    negated: list[str] = []
    for raw_clause in _PUNCT_CLAUSE_RE.split(normalized):
        clause = raw_clause.strip()
        if not clause:
            continue
        for sub in _NEGATION_SUBSPLIT_RE.split(clause):
            part = sub.strip()
            if not part:
                continue
            if _NEGATION_CLAUSE_RE.match(part) or _NEGATION_CLAUSE_RE.search(part):
                negated.append(part.lower())
                continue
            pending = [part]
            neg_parts: list[str] = []
            for s_word, e_word in (("leave", "alone"), ("keep", "untouched")):
                next_pending: list[str] = []
                for seg in pending:
                    a_segs, n_segs = _split_trailing_negated_pair(seg, s_word, e_word)
                    next_pending.extend(a_segs)
                    neg_parts.extend(n_segs)
                pending = next_pending
            affirmative.extend(p.lower() for p in pending)
            negated.extend(n.lower() for n in neg_parts)
    return " ".join(affirmative), " ".join(negated)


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


def _enum_grounded(text_lower: str, value: str, tool: ToolDefinition) -> bool:
    v_low = value.lower()
    if re.search(rf"(?<![a-z0-9_-]){re.escape(v_low)}(?![a-z0-9_-])", text_lower):
        return True
    aliases = tuple(tool.enum_aliases.get(v_low, ())) + _GENERIC_ENUM_SYNONYMS.get(v_low, ())
    return any(re.search(rf"(?<![a-z0-9_-]){re.escape(alias.lower())}(?![a-z0-9_-])", text_lower) for alias in aliases)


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


def _strip_asset_tokens(text: str, asset_registry: AssetRegistry | None) -> str:
    """Strip identifier/asset tokens before matching numbers so CHILLER-12 never grounds value=12 (V1)."""
    if not text:
        return text
    cleaned = _IDENTIFIER_TOKEN_RE.sub(" ", text)
    if asset_registry is not None and asset_registry.asset_ids:
        for aid in sorted(asset_registry.asset_ids, key=len, reverse=True):
            if not aid.isdigit():
                cleaned = re.sub(rf"(?<![a-z0-9_-]){re.escape(aid.lower())}(?![a-z0-9_-])", " ", cleaned)
    return cleaned


def _number_matches_signed(text: str, value: int | float) -> bool:
    """Sign-aware number match: -5 never grounds 5, while 40% grounds 40 and 21.5 grounds 21.5 (V2)."""
    candidates = {str(value)}
    if isinstance(value, float) and value.is_integer():
        candidates.add(str(int(value)))
    for c in candidates:
        if re.search(rf"(?<![\d.+-]){re.escape(c)}(?![\d.])", text):
            return True
    return False


def _boolean_grounded(
    prompt_lower: str,
    affirmative_lower: str,
    negated_lower: str,
    key: str,
    value: bool,
    prop_schema: dict[str, Any],
) -> bool:
    """Require the boolean's own name in the prompt with matching whole-word polarity (R5)."""
    if "default" in prop_schema and prop_schema["default"] is value:
        return True
    key_words = [w for w in re.split(r"[-_\s]+", key.lower()) if w]
    if not key_words:
        return False

    def _key_in(text: str) -> bool:
        return any(re.search(rf"(?<![a-z0-9_]){re.escape(w)}(?![a-z0-9_])", text) for w in key_words)

    in_neg = _key_in(negated_lower)
    in_aff = _key_in(affirmative_lower)
    if value is True:
        return in_aff and not in_neg
    return in_neg or (in_aff and bool(_BOOL_FALSE_RE.search(prompt_lower)))


def _requires_asset_check(key: str, prop_schema: dict[str, Any]) -> bool:
    if prop_schema.get("x-asset-ref") is True:
        return True
    tokens = [t for t in re.split(r"[-_\s]+", key.lower()) if t]
    return any(tok in _ASSET_FIELD_HINTS for tok in tokens)


def _looks_like_asset_id(value: str) -> bool:
    return bool(_ASSET_ID_SHAPE_RE.match(value.strip()))


def _role_matches(affirmative_lower: str, key: str, value: str) -> tuple[bool, str]:
    """Ensure source/from fields follow 'from' and target/to fields follow 'to' (V6)."""
    tokens = {t for t in re.split(r"[-_\s]+", key.lower()) if t}
    v_esc = re.escape(value.strip().lower())
    if tokens & _SOURCE_ROLE_TOKENS:
        if not re.search(rf"\bfrom\s+(?:the\s+)?(?:[a-z]+\s+){{0,2}}{v_esc}(?![a-z0-9_-])", affirmative_lower):
            return False, f"Source argument '{key}={value}' is not bound to 'from' in prompt"
    elif tokens & _TARGET_ROLE_TOKENS:
        if not re.search(rf"\bto\s+(?:the\s+)?(?:[a-z]+\s+){{0,2}}{v_esc}(?![a-z0-9_-])", affirmative_lower):
            return False, f"Target argument '{key}={value}' is not bound to 'to' in prompt"
    return True, ""


def _check_value(
    *,
    key: str,
    val: Any,
    prop_schema: dict[str, Any],
    prompt: str,
    prompt_lower: str,
    affirmative_lower: str,
    negated_lower: str,
    aff_num_text: str,
    neg_num_text: str,
    tool: ToolDefinition,
    asset_registry: AssetRegistry | None,
    allow_empty_asset_registry: bool,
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
                affirmative_lower=affirmative_lower,
                negated_lower=negated_lower,
                aff_num_text=aff_num_text,
                neg_num_text=neg_num_text,
                tool=tool,
                asset_registry=asset_registry,
                allow_empty_asset_registry=allow_empty_asset_registry,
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
                affirmative_lower=affirmative_lower,
                negated_lower=negated_lower,
                aff_num_text=aff_num_text,
                neg_num_text=neg_num_text,
                tool=tool,
                asset_registry=asset_registry,
                allow_empty_asset_registry=allow_empty_asset_registry,
                reasons=reasons,
                path=f"{path}[{idx}]",
            )
        return

    if "enum" in prop_schema and isinstance(val, str):
        if _enum_grounded(negated_lower, val, tool):
            reasons.append(f"Enum argument '{path}={val}' is excluded by a negated clause in prompt")
            return
        if not _enum_grounded(affirmative_lower, val, tool):
            reasons.append(f"Enum argument '{path}={val}' not grounded in prompt or aliases")
        return

    if isinstance(val, bool):
        if not _boolean_grounded(prompt_lower, affirmative_lower, negated_lower, key, val, prop_schema):
            reasons.append(f"Boolean argument '{path}={val}' not explicitly grounded in prompt")
        return

    if isinstance(val, (int, float)):
        if _number_matches_signed(neg_num_text, val):
            reasons.append(f"Numeric argument '{path}={val}' is excluded by a negated clause in prompt")
            return
        key_tokens = {t for t in re.split(r"[-_\s]+", key.lower()) if t}
        target_text = aff_num_text if (key_tokens & _OLD_VALUE_TOKENS) else _FROM_TO_TRANSITION_RE.sub(" ", aff_num_text)
        if not _number_matches_signed(target_text, val):
            reasons.append(f"Numeric argument '{path}={val}' not present in affirmative prompt text")
            return
        if isinstance(val, int) and _requires_asset_check(key, prop_schema):
            if asset_registry is None or not asset_registry.asset_ids:
                if not allow_empty_asset_registry:
                    reasons.append(f"Asset '{path}={val}' rejected: AssetRegistry is empty or unconfigured")
            elif not asset_registry.contains(str(val)):
                reasons.append(f"Asset '{path}={val}' not found in authoritative AssetRegistry")
        return

    if isinstance(val, str):
        if _string_grounded_word_boundary(negated_lower, val):
            reasons.append(f"String argument '{path}={val}' is excluded by a negated clause in prompt")
            return
        if not _string_grounded_word_boundary(affirmative_lower, val):
            reasons.append(f"String argument '{path}={val}' not grounded at word boundary in prompt")
            return
        role_ok, role_reason = _role_matches(affirmative_lower, key, val)
        if not role_ok:
            reasons.append(role_reason)
            return
        if _requires_asset_check(key, prop_schema) or _looks_like_asset_id(val):
            if asset_registry is None or not asset_registry.asset_ids:
                if not allow_empty_asset_registry:
                    reasons.append(f"Asset '{path}={val}' rejected: AssetRegistry is empty or unconfigured")
            elif not asset_registry.contains(val):
                reasons.append(f"Asset '{path}={val}' not found in authoritative AssetRegistry")


def verify_tool_call_grounded(
    prompt: str,
    tool: ToolDefinition,
    raw_arguments: str | dict[str, Any],
    *,
    asset_registry: AssetRegistry | None = None,
    allow_empty_asset_registry: bool = False,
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
    affirmative_lower, negated_lower = _split_affirmative_and_negated(prompt)
    aff_num_text = _strip_asset_tokens(affirmative_lower, asset_registry)
    neg_num_text = _strip_asset_tokens(negated_lower, asset_registry)
    props = tool.json_schema.get("properties") or {}
    reasons: list[str] = []

    for key, val in cleaned.items():
        _check_value(
            key=key,
            val=val,
            prop_schema=props.get(key) or {},
            prompt=prompt,
            prompt_lower=prompt_lower,
            affirmative_lower=affirmative_lower,
            negated_lower=negated_lower,
            aff_num_text=aff_num_text,
            neg_num_text=neg_num_text,
            tool=tool,
            asset_registry=asset_registry,
            allow_empty_asset_registry=allow_empty_asset_registry,
            reasons=reasons,
            path=f"$.{key}",
        )

    return GroundingVerdict(
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
        cleaned_arguments=cleaned,
    )
