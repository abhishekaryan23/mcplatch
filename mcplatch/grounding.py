"""Fail-closed recursive argument grounding (whole names, exclusions, numbers, enums, defaults, roles) & compound-write blocker."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math
import re
from typing import Any

from mcplatch.constrained import validate_tool_arguments
from mcplatch.contracts import AssetRegistry, GroundingVerdict, SchemaValidationError, ToolDefinition
from mcplatch.prompt_spans import (
    PromptDocument,
    Token,
    _COMPOUND_CHARS,
    _TWO_WORD_WRITE_VERBS,
    _normalize_quotes,
    _tokenize,
    analyze_prompt,
    has_nospace_script,
    is_write_verb_word,
)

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

_CLAUSE_CONJUNCTION_WORDS: frozenset[str] = frozenset({
    "and", "then", "plus", "also", "before", "after", "while",
})

_ASSET_ID_SHAPE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*[-_][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*$")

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
_ROLE_PREPOSITIONS = frozenset({"from", "to", "into", "onto"})
_TARGET_PREPOSITIONS = frozenset({"to", "into", "onto"})
_OLD_VALUE_TOKENS = frozenset({"from", "old", "source", "min", "start", "initial", "prev", "previous"})

_BOOL_FALSE_WORDS: frozenset[str] = frozenset({
    "false", "no", "without", "disable", "disabled", "skip", "not", "never", "don't", "dont",
})


def _clause_write_verb(clause_tokens: list[Token]) -> str | None:
    """Return the first non-excluded, non-compound write verb in a clause, if any."""
    n = len(clause_tokens)
    for idx, tok in enumerate(clause_tokens):
        if tok.kind != "word" or tok.is_compound or tok.excluded:
            continue
        w = tok.lower
        if is_write_verb_word(w):
            return w
        if idx + 1 < n:
            nxt = clause_tokens[idx + 1]
            if (
                nxt.kind == "word"
                and not nxt.is_compound
                and not nxt.excluded
                and nxt.segment_id == tok.segment_id
                and (w, nxt.lower) in _TWO_WORD_WRITE_VERBS
            ):
                return f"{w} {nxt.lower}"
    return None


def detect_compound_write_request(prompt: str, *, doc: PromptDocument | None = None) -> tuple[bool, str]:
    """Fail-closed detector for multi-step compound write requests (A6: ignores compound names & negated verbs)."""
    if not prompt or not prompt.strip():
        return False, ""
    parsed = doc if doc is not None else analyze_prompt(prompt)
    tokens = parsed.tokens
    if not tokens:
        return False, ""

    clauses: list[list[Token]] = []
    current: list[Token] = []
    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i]
        if tok.kind == "punct" and (
            tok.is_sentence_break or tok.raw in ("!", "?", "\n", ",", ";", "|", ")", "&", "+", "\u2014")
        ):
            if current:
                clauses.append(current)
                current = []
            i += 1
            continue
        if (
            tok.kind == "word"
            and not tok.is_compound
            and tok.lower == "as"
            and i + 2 < n
            and tokens[i + 1].kind == "word"
            and tokens[i + 1].lower == "well"
            and tokens[i + 2].kind == "word"
            and tokens[i + 2].lower == "as"
        ):
            if current:
                clauses.append(current)
                current = []
            i += 3
            continue
        if (
            tok.kind == "word"
            and not tok.is_compound
            and tok.lower == "and"
            and i + 1 < n
            and tokens[i + 1].kind == "word"
            and tokens[i + 1].lower == "then"
        ):
            if current:
                clauses.append(current)
                current = []
            i += 2
            continue
        if tok.kind == "word" and not tok.is_compound and tok.lower in _CLAUSE_CONJUNCTION_WORDS:
            if current:
                clauses.append(current)
                current = []
            i += 1
            continue
        current.append(tok)
        i += 1

    if current:
        clauses.append(current)

    if len(clauses) < 2:
        return False, ""

    matched_verbs: list[str] = []
    for clause in clauses:
        verb = _clause_write_verb(clause)
        if verb is not None:
            matched_verbs.append(verb)

    if len(matched_verbs) >= 2:
        return (
            True,
            f"Compound multi-write request detected ({' + '.join(matched_verbs[:3])}); split into separate single-action steps.",
        )
    return False, ""


def _dash_norm(text_lower: str) -> str:
    return re.sub(r"[-_]+", "-", text_lower)


def _tokens_match_single(pt: Token, val_lower: str, val_dash: str | None) -> bool:
    """Check whether a single non-punct prompt token matches a single-token value."""
    if pt.lower == val_lower:
        return True
    if pt.extra_whole_names and any(x.lower() == val_lower for x in pt.extra_whole_names):
        return True
    if val_dash is not None and ("-" in pt.raw or "_" in pt.raw) and not any(
        c in pt.raw for c in (".", "/", "\\", "@", ":")
    ):
        return _dash_norm(pt.lower) == val_dash
    return False


def _match_nospace_script(doc: PromptDocument, val_lower: str, *, excluded: bool) -> bool:
    """Substring match inside contiguous same-sentence, same-exclusion spans for CJK/Hangul/Kana/Thai."""
    tokens = doc.tokens
    n = len(tokens)
    val_has_comma = "," in val_lower
    val_has_semi = ";" in val_lower
    left_ascii = bool(val_lower) and val_lower[0].isascii() and val_lower[0].isalnum()
    right_ascii = bool(val_lower) and val_lower[-1].isascii() and val_lower[-1].isalnum()

    i = 0
    while i < n:
        if tokens[i].excluded != excluded or (
            tokens[i].kind == "punct"
            and (
                tokens[i].is_sentence_break
                or tokens[i].raw in ("!", "?", "\n")
                or (tokens[i].raw == "," and not val_has_comma)
                or (tokens[i].raw == ";" and not val_has_semi)
            )
        ):
            i += 1
            continue
        run_start = tokens[i].start
        run_sent = tokens[i].sentence_id
        j = i
        while j < n:
            t = tokens[j]
            if t.excluded != excluded or t.sentence_id != run_sent:
                break
            if t.kind == "punct" and (
                t.is_sentence_break
                or t.raw in ("!", "?", "\n")
                or (t.raw == "," and not val_has_comma)
                or (t.raw == ";" and not val_has_semi)
            ):
                break
            j += 1
        run_end = tokens[j - 1].end
        segment_low = doc.text[run_start:run_end].lower()
        pos = segment_low.find(val_lower)
        while pos != -1:
            end_pos = pos + len(val_lower)
            left_ok = not left_ascii or pos == 0 or not (segment_low[pos - 1].isascii() and segment_low[pos - 1].isalnum())
            right_ok = not right_ascii or end_pos == len(segment_low) or not (segment_low[end_pos].isascii() and segment_low[end_pos].isalnum())
            if left_ok and right_ok:
                return True
            pos = segment_low.find(val_lower, pos + 1)
        i = j
    return False


def _string_matches_in_doc(doc: PromptDocument, value: str, *, excluded: bool) -> bool:
    """Whole-name / span-preserving string grounding (A2)."""
    if not value or not value.strip():
        return False
    val_norm = _normalize_quotes(value)
    val_lower = val_norm.lower()
    has_dash_only = ("-" in val_lower or "_" in val_lower) and not any(
        c in val_lower for c in (".", "/", "\\", "@", ":", " ")
    )
    val_dash = _dash_norm(val_lower) if has_dash_only else None

    tokens = doc.tokens
    # 1. Exact whole-token match (including quoted names, compound names, host:port, mailto:)
    for tok in tokens:
        if tok.kind == "punct" or tok.excluded != excluded:
            continue
        if _tokens_match_single(tok, val_lower, val_dash):
            return True

    # 2. No-space script match (Chinese, Japanese, Korean, Thai, etc.)
    if has_nospace_script(val_norm) and not any(c in _COMPOUND_CHARS for c in val_norm):
        if _match_nospace_script(doc, val_lower, excluded=excluded):
            return True

    # 3. Multi-token value match (e.g. "San Pablo, CA", "Oakland, CA", "Smith, Ann", "Main Street")
    val_tokens = _tokenize(val_norm)
    k = len(val_tokens)
    if k >= 2:
        n = len(tokens)
        val_lows = [vt.lower for vt in val_tokens]
        val_dashes = [
            _dash_norm(vl) if (("-" in vl or "_" in vl) and not any(c in vl for c in (".", "/", "\\", "@", ":"))) else None
            for vl in val_lows
        ]
        for i in range(n - k + 1):
            first = tokens[i]
            if first.excluded != excluded:
                continue
            sent = first.sentence_id
            matched = True
            for off in range(k):
                pt = tokens[i + off]
                vt = val_tokens[off]
                if pt.excluded != excluded or pt.sentence_id != sent:
                    matched = False
                    break
                if vt.kind == "punct":
                    if pt.kind != "punct" or pt.raw != vt.raw:
                        matched = False
                        break
                else:
                    if pt.kind == "punct" or not _tokens_match_single(pt, val_lows[off], val_dashes[off]):
                        matched = False
                        break
            if matched:
                return True

    # 4. Hyphenated/underscored ID matching adjacent space-separated words in the SAME segment (no ';', ',', '.')
    if has_dash_only:
        parts = [p for p in re.split(r"[-_]+", val_lower) if p]
        m = len(parts)
        if m >= 2:
            n = len(tokens)
            for i in range(n - m + 1):
                first = tokens[i]
                if first.kind == "punct" or first.excluded != excluded:
                    continue
                seg = first.segment_id
                sent = first.sentence_id
                if all(
                    tokens[i + off].kind != "punct"
                    and not tokens[i + off].is_compound
                    and tokens[i + off].excluded == excluded
                    and tokens[i + off].sentence_id == sent
                    and tokens[i + off].segment_id == seg
                    and tokens[i + off].lower == parts[off]
                    for off in range(m)
                ):
                    return True

    return False


def _simple_plurals(word: str) -> tuple[str, ...]:
    """Generate simple regular English plurals for an option word."""
    if len(word) < 3 or not word.isalpha():
        return ()
    forms = [word + "s"]
    if word.endswith(("s", "x", "z")) or word.endswith(("ch", "sh")):
        forms.append(word + "es")
    if word.endswith("y") and word[-2] not in "aeiou":
        forms.append(word[:-1] + "ies")
    return tuple(forms)


def _split_option_words(option: str) -> tuple[str, ...]:
    opt_low = option.strip().lower()
    if not opt_low:
        return ()
    if any(c in opt_low for c in (".", "/", "\\", "@", ":")):
        return (opt_low,)
    return tuple(w for w in re.split(r"[-_\s]+", opt_low) if w)


def _find_phrase_spans(
    doc: PromptDocument,
    phrase_words: tuple[str, ...],
    *,
    excluded: bool,
    allow_plural: bool,
) -> list[tuple[int, int, bool]]:
    """Find (tok_start, tok_end, is_exact) matches for a normalized word phrase in doc."""
    if not phrase_words:
        return []
    tokens = doc.tokens
    n = len(tokens)
    k = len(phrase_words)
    last_plurals = _simple_plurals(phrase_words[-1]) if allow_plural else ()
    hits: list[tuple[int, int, bool]] = []

    # 1. Single-token matches (plain word or whole hyphenated/underscored compound token)
    for i, tok in enumerate(tokens):
        if tok.kind == "punct" or tok.excluded != excluded:
            continue
        if k == 1:
            if tok.lower == phrase_words[0]:
                hits.append((i, i + 1, True))
            elif allow_plural and not tok.is_compound and tok.lower in last_plurals:
                hits.append((i, i + 1, False))
        elif tok.is_compound and not any(c in tok.raw for c in (".", "/", "\\", "@", ":")):
            parts = tuple(p for p in re.split(r"[-_]+", tok.lower) if p)
            if parts == phrase_words:
                hits.append((i, i + 1, True))
            elif (
                allow_plural
                and len(parts) == k
                and parts[:-1] == phrase_words[:-1]
                and parts[-1] in last_plurals
            ):
                hits.append((i, i + 1, False))

    # 2. Multi-token matches across adjacent plain tokens in the same segment
    if k >= 2:
        for i in range(n - k + 1):
            first = tokens[i]
            if first.kind == "punct" or first.is_compound or first.excluded != excluded:
                continue
            sent = first.sentence_id
            seg = first.segment_id
            prefix_ok = True
            for off in range(k - 1):
                pt = tokens[i + off]
                if (
                    pt.kind == "punct"
                    or pt.is_compound
                    or pt.excluded != excluded
                    or pt.sentence_id != sent
                    or pt.segment_id != seg
                    or pt.lower != phrase_words[off]
                ):
                    prefix_ok = False
                    break
            if not prefix_ok:
                continue
            last_tok = tokens[i + k - 1]
            if (
                last_tok.kind == "punct"
                or last_tok.is_compound
                or last_tok.excluded != excluded
                or last_tok.sentence_id != sent
                or last_tok.segment_id != seg
            ):
                continue
            if last_tok.lower == phrase_words[-1]:
                hits.append((i, i + k, True))
            elif allow_plural and last_tok.lower in last_plurals:
                hits.append((i, i + k, False))

    return hits


def _enum_option_grounded(
    doc: PromptDocument,
    value: str,
    enum_values: list[Any],
    tool: ToolDefinition,
    *,
    excluded: bool,
) -> bool:
    """Enum grounding with '-', '_', space equivalence, simple plurals, and longest-option shadowing (A4)."""
    str_options = [opt for opt in enum_values if isinstance(opt, str)]
    if value not in str_options:
        str_options.append(value)

    # Collect (opt, tok_start, tok_end, is_exact, word_count, is_alias)
    all_matches: list[tuple[str, int, int, bool, int, bool]] = []
    for opt in str_options:
        words = _split_option_words(opt)
        for s, e, exact in _find_phrase_spans(doc, words, excluded=excluded, allow_plural=True):
            all_matches.append((opt, s, e, exact, len(words), False))
        v_low = opt.lower()
        aliases = tuple(tool.enum_aliases.get(v_low, ())) + _GENERIC_ENUM_SYNONYMS.get(v_low, ())
        for alias in aliases:
            a_words = _split_option_words(alias)
            for s, e, exact in _find_phrase_spans(doc, a_words, excluded=excluded, allow_plural=False):
                all_matches.append((opt, s, e, exact, len(a_words), True))

    target_matches = [m for m in all_matches if m[0] == value]
    if not target_matches:
        return False

    for opt, s, e, exact, wc, is_alias in target_matches:
        shadowed = False
        for o_opt, os, oe, o_exact, owc, o_is_alias in all_matches:
            if o_opt == opt:
                continue
            if os <= s and e <= oe:
                if (oe - os) > (e - s):
                    shadowed = True
                    break
                if os == s and oe == e:
                    if owc > wc:
                        shadowed = True
                        break
                    if owc == wc and (not o_is_alias and is_alias):
                        shadowed = True
                        break
                    if owc == wc and o_is_alias == is_alias and o_exact and not exact:
                        shadowed = True
                        break
        if not shadowed:
            return True
    return False


def _number_matches_in_doc(
    doc: PromptDocument,
    value: int | float,
    *,
    excluded: bool,
    allow_transition_old: bool,
    asset_registry: AssetRegistry | None,
) -> bool:
    """Exact numeric match against parsed numbers in PromptDocument (A3)."""
    if isinstance(value, bool):
        return False
    if isinstance(value, float) and not math.isfinite(value):
        return False
    try:
        target = Decimal(str(value))
    except InvalidOperation:
        return False

    for item in doc.numbers:
        if item.excluded != excluded:
            continue
        if not excluded and not allow_transition_old and item.is_transition_old:
            continue
        if (
            asset_registry is not None
            and item.token_raw
            and not item.token_raw.isdigit()
            and asset_registry.contains(item.token_raw)
        ):
            continue
        if item.value == target:
            return True
    return False


def _setting_named_in_doc(doc: PromptDocument, key: str) -> bool:
    """Return True if the setting name itself appears anywhere in the prompt (affirmative or negated)."""
    key_words = _split_option_words(key)
    if not key_words:
        return False
    if _find_phrase_spans(doc, key_words, excluded=False, allow_plural=False):
        return True
    if _find_phrase_spans(doc, key_words, excluded=True, allow_plural=False):
        return True
    return False


def _boolean_grounded(doc: PromptDocument, key: str, value: bool) -> bool:
    """Require the boolean's own name in the prompt with matching whole-word polarity (R5)."""
    key_words = [w for w in re.split(r"[-_\s]+", key.lower()) if w]
    if not key_words:
        return False

    def _key_in(*, excluded: bool) -> bool:
        for w in key_words:
            if _find_phrase_spans(doc, (w,), excluded=excluded, allow_plural=False):
                return True
        return False

    in_neg = _key_in(excluded=True)
    in_aff = _key_in(excluded=False)
    if value is True:
        return in_aff and not in_neg
    has_false_cue = any(
        tok.kind == "word" and not tok.is_compound and tok.lower in _BOOL_FALSE_WORDS
        for tok in doc.tokens
    )
    return in_neg or (in_aff and has_false_cue)


def _requires_asset_check(key: str, prop_schema: dict[str, Any]) -> bool:
    if prop_schema.get("x-asset-ref") is True:
        return True
    tokens = [t for t in re.split(r"[-_\s]+", key.lower()) if t]
    return any(tok in _ASSET_FIELD_HINTS for tok in tokens)


def _looks_like_asset_id(value: str) -> bool:
    return bool(_ASSET_ID_SHAPE_RE.match(value.strip()))


def _default_equals(val: Any, default: Any) -> bool:
    """Strict default equality: True != 1, False != 0, 1.0 == 1."""
    if isinstance(val, bool) or isinstance(default, bool):
        return type(val) is type(default) and val == default
    if isinstance(val, (int, float)) and isinstance(default, (int, float)):
        return val == default
    if type(val) is not type(default):
        return False
    return val == default


def _default_allowed(
    *,
    doc: PromptDocument,
    key: str,
    val: Any,
    prop_schema: dict[str, Any],
    is_required: bool,
    tool: ToolDefinition,
    asset_registry: AssetRegistry | None,
) -> bool:
    """Allow an optional field equal to its schema default when untouched, non-asset, and not overridden (A5)."""
    if is_required or "default" not in prop_schema:
        return False
    if not _default_equals(val, prop_schema["default"]):
        return False
    if _requires_asset_check(key, prop_schema):
        return False
    if isinstance(val, str) and _looks_like_asset_id(val):
        return False
    if asset_registry is not None and not isinstance(val, bool) and asset_registry.contains(str(val)):
        return False
    if _setting_named_in_doc(doc, key):
        return False

    if "enum" in prop_schema and isinstance(val, str):
        enum_vals = prop_schema["enum"]
        if _enum_option_grounded(doc, val, enum_vals, tool, excluded=True):
            return False
        for opt in enum_vals:
            if isinstance(opt, str) and opt != val:
                if _enum_option_grounded(doc, opt, enum_vals, tool, excluded=False):
                    return False
        return True

    if isinstance(val, str):
        if val.strip() and _string_matches_in_doc(doc, val, excluded=True):
            return False
        return True

    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if _number_matches_in_doc(
            doc, val, excluded=True, allow_transition_old=True, asset_registry=asset_registry
        ):
            return False
        return True

    return isinstance(val, bool)


def _role_matches(doc: PromptDocument, key: str, value: str) -> tuple[bool, str]:
    """Ensure source/from follows 'from' and target/to follows 'to'/'into'/'onto' when any role preposition is used (A7)."""
    key_tokens = {t for t in re.split(r"[-_\s]+", key.lower()) if t}
    is_source = bool(key_tokens & _SOURCE_ROLE_TOKENS)
    is_target = bool(key_tokens & _TARGET_ROLE_TOKENS)
    if not (is_source or is_target):
        return True, ""

    # A7: only enforce directional binding when the prompt actually contains from/to/into/onto.
    has_role_prep = any(
        tok.kind == "word" and not tok.is_compound and tok.lower in _ROLE_PREPOSITIONS
        for tok in doc.tokens
    )
    if not has_role_prep:
        return True, ""

    needed_preps = frozenset({"from"}) if is_source else _TARGET_PREPOSITIONS
    val_norm = _normalize_quotes(value)
    val_lower = val_norm.lower()
    has_dash_only = ("-" in val_lower or "_" in val_lower) and not any(
        c in val_lower for c in (".", "/", "\\", "@", ":", " ")
    )
    val_dash = _dash_norm(val_lower) if has_dash_only else None
    val_tokens = _tokenize(val_norm)
    k = len(val_tokens)

    tokens = doc.tokens
    n = len(tokens)
    for i, tok in enumerate(tokens):
        if tok.kind != "word" or tok.is_compound or tok.excluded or tok.lower not in needed_preps:
            continue
        sent = tok.sentence_id
        seg = tok.segment_id
        # Allow 0..3 intervening plain words (e.g., "from the backup server X") in same segment
        j = i + 1
        skipped = 0
        while j < n and skipped <= 3:
            cur = tokens[j]
            if cur.excluded or cur.sentence_id != sent or cur.segment_id != seg:
                break
            if cur.kind == "punct":
                j += 1
                continue
            if k == 1 and _tokens_match_single(cur, val_lower, val_dash):
                return True, ""
            if k >= 2 and j + k <= n:
                if all(
                    tokens[j + off].excluded is False
                    and tokens[j + off].sentence_id == sent
                    and (
                        (val_tokens[off].kind == "punct" and tokens[j + off].kind == "punct" and tokens[j + off].raw == val_tokens[off].raw)
                        or (val_tokens[off].kind != "punct" and tokens[j + off].kind != "punct" and tokens[j + off].lower == val_tokens[off].lower)
                    )
                    for off in range(k)
                ):
                    return True, ""
            if cur.kind != "word" or cur.is_compound:
                break
            skipped += 1
            j += 1

    if is_source:
        return False, f"Source argument '{key}={value}' is not bound to 'from' in prompt"
    return False, f"Target argument '{key}={value}' is not bound to 'to' in prompt"


def _check_asset_registry(
    *,
    key: str,
    val: Any,
    prop_schema: dict[str, Any],
    asset_registry: AssetRegistry | None,
    allow_empty_asset_registry: bool,
    reasons: list[str],
    path: str,
) -> None:
    needs_check = _requires_asset_check(key, prop_schema) or (
        isinstance(val, str) and _looks_like_asset_id(val)
    )
    if not needs_check:
        return
    if asset_registry is None or not asset_registry.asset_ids:
        if not allow_empty_asset_registry:
            reasons.append(f"Asset '{path}={val}' rejected: AssetRegistry is empty or unconfigured")
    elif not asset_registry.contains(str(val)):
        reasons.append(f"Asset '{path}={val}' not found in authoritative AssetRegistry")


def _check_value(
    *,
    key: str,
    val: Any,
    prop_schema: dict[str, Any],
    is_required: bool,
    from_result: bool,
    doc: PromptDocument,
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
        sub_required = set(prop_schema.get("required") or ())
        for sub_k, sub_v in val.items():
            _check_value(
                key=sub_k,
                val=sub_v,
                prop_schema=sub_props.get(sub_k) or {},
                is_required=(sub_k in sub_required),
                from_result=False,
                doc=doc,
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
                is_required=True,
                from_result=False,
                doc=doc,
                tool=tool,
                asset_registry=asset_registry,
                allow_empty_asset_registry=allow_empty_asset_registry,
                reasons=reasons,
                path=f"{path}[{idx}]",
            )
        return

    if not from_result and _default_allowed(
        doc=doc,
        key=key,
        val=val,
        prop_schema=prop_schema,
        is_required=is_required,
        tool=tool,
        asset_registry=asset_registry,
    ):
        return

    if "enum" in prop_schema and isinstance(val, str):
        enum_vals = prop_schema["enum"]
        if _enum_option_grounded(doc, val, enum_vals, tool, excluded=True):
            reasons.append(f"Enum argument '{path}={val}' is excluded by a negated clause in prompt")
            return
        if not from_result and not _enum_option_grounded(doc, val, enum_vals, tool, excluded=False):
            reasons.append(f"Enum argument '{path}={val}' not grounded in prompt or aliases")
        return

    if isinstance(val, bool):
        if not _boolean_grounded(doc, key, val):
            reasons.append(f"Boolean argument '{path}={val}' not explicitly grounded in prompt")
        return

    if isinstance(val, (int, float)):
        if _number_matches_in_doc(
            doc, val, excluded=True, allow_transition_old=True, asset_registry=asset_registry
        ):
            reasons.append(f"Numeric argument '{path}={val}' is excluded by a negated clause in prompt")
            return
        if not from_result:
            key_tokens = {t for t in re.split(r"[-_\s]+", key.lower()) if t}
            allow_old = bool(key_tokens & _OLD_VALUE_TOKENS)
            if not _number_matches_in_doc(
                doc, val, excluded=False, allow_transition_old=allow_old, asset_registry=asset_registry
            ):
                reasons.append(f"Numeric argument '{path}={val}' not present in affirmative prompt text")
                return
        if isinstance(val, int):
            _check_asset_registry(
                key=key,
                val=val,
                prop_schema=prop_schema,
                asset_registry=asset_registry,
                allow_empty_asset_registry=allow_empty_asset_registry,
                reasons=reasons,
                path=path,
            )
        return

    if isinstance(val, str):
        if _string_matches_in_doc(doc, val, excluded=True):
            reasons.append(f"String argument '{path}={val}' is excluded by a negated clause in prompt")
            return
        if not from_result:
            if not _string_matches_in_doc(doc, val, excluded=False):
                reasons.append(f"String argument '{path}={val}' not grounded at word boundary in prompt")
                return
            role_ok, role_reason = _role_matches(doc, key, val)
            if not role_ok:
                reasons.append(role_reason)
                return
        _check_asset_registry(
            key=key,
            val=val,
            prop_schema=prop_schema,
            asset_registry=asset_registry,
            allow_empty_asset_registry=allow_empty_asset_registry,
            reasons=reasons,
            path=path,
        )


def verify_tool_call_grounded(
    prompt: str,
    tool: ToolDefinition,
    raw_arguments: str | dict[str, Any],
    *,
    asset_registry: AssetRegistry | None = None,
    allow_empty_asset_registry: bool = False,
    block_compound_writes: bool = True,
    result_grounded_keys: frozenset[str] = frozenset(),
) -> GroundingVerdict:
    """Validate schema AND recursively verify every argument (including bools/lists/dicts) is grounded."""
    doc = analyze_prompt(prompt)

    if block_compound_writes:
        is_compound, comp_reason = detect_compound_write_request(prompt, doc=doc)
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

    props = tool.json_schema.get("properties") or {}
    required = set(tool.json_schema.get("required") or ())
    reasons: list[str] = []

    for key, val in cleaned.items():
        _check_value(
            key=key,
            val=val,
            prop_schema=props.get(key) or {},
            is_required=(key in required),
            from_result=(key in result_grounded_keys),
            doc=doc,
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
