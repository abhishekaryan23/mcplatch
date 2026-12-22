"""Linear-time (O(N)) span-based prompt analyzer for grounding, exclusions, whole names, numbers, and actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import re
from typing import Literal

TokenKind = Literal["word", "compound", "number", "word_number", "quoted_name", "punct"]

# Write verbs used for A6 compound-write detection (kept aligned with existing policy)
WRITE_VERB_PATTERNS: tuple[str, ...] = (
    r"delet(?:e|ing)", r"remov(?:e|ing)", r"destroy(?:ing)?", r"purg(?:e|ing)", r"wip(?:e|ing)", r"drop(?:ping)?",
    r"stop(?:ping)?", r"halt(?:ing)?", r"disabl(?:e|ing)",
    r"start(?:ing)?", r"enabl(?:e|ing)", r"restart(?:ing)?", r"reboot(?:ing)?",
    r"reset(?:ting)?", r"resiz(?:e|ing)", r"scal(?:e|ing)", r"modif(?:y|ying)", r"updat(?:e|ing)",
    r"patch(?:ing)?", r"upgrad(?:e|ing)", r"bypass(?:ing)?", r"overrid(?:e|ing)", r"isolat(?:e|ing)",
    r"trip(?:ping)?", r"clos(?:e|ing)", r"open(?:ing)?", r"flush(?:ing)?", r"drain(?:ing)?",
    r"creat(?:e|ing)", r"provision(?:ing)?", r"deploy(?:ing)?", r"rotat(?:e|ing)", r"revok(?:e|ing)",
    r"set(?:ting)?", r"chang(?:e|ing)", r"kill(?:ing)?", r"terminat(?:e|ing)", r"exec(?:ut(?:e|ing))?",
    r"run(?:ning)?", r"writ(?:e|ing)", r"send(?:ing)?", r"cut(?:ting)?", r"unlock(?:ing)?",
)
_SINGLE_WRITE_VERB_RE = re.compile(r"^(?:" + "|".join(WRITE_VERB_PATTERNS) + r")$", re.IGNORECASE)
_TWO_WORD_WRITE_VERBS: frozenset[tuple[str, str]] = frozenset({
    ("shut", "down"),
    ("power", "off"),
    ("turn", "off"),
    ("power", "on"),
    ("turn", "on"),
})

# Broader set of imperative/action verbs that start a fresh clause and end an exclusion list (A1)
_EXTRA_ACTION_VERBS: frozenset[str] = frozenset({
    "read", "get", "list", "show", "inspect", "check", "find", "search", "query", "fetch", "view",
    "describe", "ping", "scan", "use", "call", "ask", "invite", "book", "order", "pay", "transfer",
    "move", "copy", "email", "mail", "pull", "push", "install", "connect", "route", "adjust", "tune",
    "lock", "wait", "make", "give", "add", "draft", "edit", "save", "load", "print", "export", "import",
    "download", "upload", "sync", "backup", "restore", "migrate", "archive", "apply", "assign", "grant",
    "allow", "deny", "block", "unblock", "pause", "resume", "cancel", "retry", "abort", "approve",
    "reject", "shut", "shutdown", "power", "turn", "bring", "notify", "alert", "report",
    "clean", "clear", "mark", "tag", "rename", "replace", "swap", "verify", "test", "audit", "watch",
    "monitor", "count", "sum", "sort", "filter", "select", "pick", "choose", "grab", "take", "put",
    "post", "publish", "submit", "trigger", "schedule", "queue", "reopen",
})

_CLAUSE_LEAD_IN_WORDS: frozenset[str] = frozenset({
    "please", "just", "only", "now", "then", "actually", "kindly",
})

# Single-word and multi-word exclusion introducers (A1)
_SINGLE_EXCLUSION_WORDS: frozenset[str] = frozenset({
    "don't", "dont", "never", "except", "excluding", "exclude", "besides", "without",
    "ignore", "ignoring", "avoid", "avoiding", "skip", "skipping", "omit", "omitting",
    "cannot", "can't", "cant", "mustn't", "shouldn't", "won't", "wouldn't", "not",
})
_TWO_WORD_EXCLUSIONS: frozenset[tuple[str, str]] = frozenset({
    ("do", "not"),
    ("but", "not"),
    ("except", "for"),
    ("other", "than"),
    ("instead", "of"),
    ("rather", "than"),
    ("must", "not"),
    ("should", "not"),
    ("will", "not"),
    ("would", "not"),
})
_THREE_WORD_EXCLUSIONS: frozenset[tuple[str, str, str]] = frozenset({
    ("keep", "away", "from"),
    ("stay", "away", "from"),
})

_NO_SPACE_SENTENCE_STARTERS: frozenset[str] = (
    _SINGLE_EXCLUSION_WORDS
    | _EXTRA_ACTION_VERBS
    | frozenset({"do", "must", "should", "instead", "rather", "leave", "keep", "but"})
)

_REMINDER_VERBS: frozenset[str] = frozenset({"forget", "fail", "neglect"})
_LIMIT_VERBS: frozenset[str] = frozenset({"exceed", "surpass"})
_LIMIT_COMPARISONS: frozenset[str] = frozenset({"more", "less", "greater", "fewer"})
_LIMIT_PREPS: frozenset[str] = frozenset({"over", "under", "above", "below"})

_POSITIVE_LIST_HEADERS: frozenset[str] = frozenset({"do", "include", "allow", "only", "yes", "target", "targets"})

# Number parsing patterns (all anchored, strictly linear — zero backtracking)
_INTL_GROUPED_NUM_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_INDIAN_GROUPED_NUM_RE = re.compile(r"^[+-]?\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?$")
_PLAIN_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$")
_UNIT_NUM_RE = re.compile(r"^([+-]?(?:\d+(?:\.\d+)?|\.\d+))([A-Za-z°%]+)$")
_GROUPED_UNIT_NUM_RE = re.compile(
    r"^([+-]?(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?:\.\d+)?)([A-Za-z°%]+)$"
)
_RATE_NUM_RE = re.compile(r"^([+-]?(?:\d+(?:\.\d+)?|\.\d+))/([A-Za-z]+)$")
_FRACTION_TOKEN_RE = re.compile(r"^\d+/\d+$")
_SCHEME_URL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_HOST_PORT_RE = re.compile(r"^(\[[0-9A-Fa-f:]+\]|[A-Za-z0-9][A-Za-z0-9.-]*):(\d{1,5})$")
_URL_AUTHORITY_PORT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://(?:\[[0-9A-Fa-f:]+\]|[^/:?#]+):(\d{1,5})(?:[/?#]|$)")
_PURE_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z']*$")
_EQ_LABEL_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_-]*)=([^\s]+)$")
_COLON_LABEL_RE = re.compile(r"^([A-Za-z][A-Za-z_]+):([^\s]+)$")

_CURRENCY_PREFIXES = frozenset({"$", "€", "£", "¥", "₹"})

# Magnitude / multiplier suffixes that scale a number up (B2: refuse bare number)
_ALWAYS_REFUSED_ATTACHED_SUFFIXES: frozenset[str] = frozenset({
    "k", "kilo", "thousand",
    "bn", "b", "bil", "billion",
    "mn", "mil", "million",
    "tn", "tril", "trillion",
    "hundred", "dozen", "doz",
    "lakh", "lakhs", "lac", "lacs", "cr", "crore", "crores",
})
_CURRENCY_REFUSED_ATTACHED_SUFFIXES: frozenset[str] = frozenset({"m", "mm"})

_WORD_UNITS: dict[str, int] = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
}
_WORD_UNITS_WITH_ONE: dict[str, int] = {"one": 1, **_WORD_UNITS}
_WORD_TEENS: dict[str, int] = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_WORD_TENS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALE_WORDS: frozenset[str] = frozenset({"hundred", "thousand", "million", "billion", "trillion"})
_FRACTION_DENOM_WORDS: frozenset[str] = frozenset({
    "half", "halves", "quarter", "quarters", "third", "thirds",
    "fourth", "fourths", "fifth", "fifths", "sixth", "sixths",
    "seventh", "sevenths", "eighth", "eighths", "ninth", "ninths", "tenth", "tenths",
})
_FOLLOWING_MULTIPLIER_WORDS: frozenset[str] = (
    _SCALE_WORDS
    | _FRACTION_DENOM_WORDS
    | frozenset({
        "k", "bn", "mn", "mil", "dozen", "dozens", "score", "gross",
        "lakh", "lakhs", "crore", "crores", "point",
    })
)
_FRACTION_NUMERATOR_WORDS: frozenset[str] = frozenset({
    "a", "an", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
})
_SIGN_NEG_WORDS: frozenset[str] = frozenset({"minus", "negative"})

_OPEN_WRAPPERS = frozenset({"(", "[", "{", "<", '"', "'", "`"})
_CLOSE_WRAPPERS = frozenset({")", "]", "}", ">", '"', "'", "`"})
_TRAILING_PUNCT = frozenset({".", ",", ";", "!", "?", ":"})
_COMPOUND_CHARS = frozenset({".", "/", "\\", "@", ":", "-", "_"})
_PIECE_SEPARATORS = frozenset({",", ";", "|", "\u2014"})
_URL_CLAUSE_SEPARATORS = frozenset({",", ";", "|", ")"})


def is_nospace_script_char(ch: str) -> bool:
    """Return True for CJK, Kana, Hangul, Thai, Lao, Khmer, Myanmar characters."""
    cp = ord(ch)
    return (
        0x3040 <= cp <= 0x30FF
        or 0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xAC00 <= cp <= 0xD7AF
        or 0x1100 <= cp <= 0x11FF
        or 0x3130 <= cp <= 0x318F
        or 0x0E00 <= cp <= 0x0EFF
        or 0x1000 <= cp <= 0x109F
        or 0x1780 <= cp <= 0x17FF
    )


def has_nospace_script(text: str) -> bool:
    return any(is_nospace_script_char(ch) for ch in text)


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _normalize_quotes(text: str) -> str:
    """1-to-1 quote normalization that preserves exact string length and character offsets."""
    return (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )


def is_write_verb_word(word_lower: str) -> bool:
    return bool(_SINGLE_WRITE_VERB_RE.match(word_lower))


def is_action_verb_word(word_lower: str) -> bool:
    return word_lower in _EXTRA_ACTION_VERBS or is_write_verb_word(word_lower)


@dataclass
class Token:
    """One span in the original prompt with semantic classification and polarity."""

    start: int
    end: int
    raw: str
    kind: TokenKind
    sentence_id: int = 0
    segment_id: int = 0
    excluded: bool = False
    is_compound: bool = False
    extra_whole_names: tuple[str, ...] = ()
    numeric_value: Decimal | None = None
    extra_numbers: tuple[Decimal, ...] = ()
    is_sentence_break: bool = False
    has_currency: bool = False

    @property
    def lower(self) -> str:
        return self.raw.lower()


@dataclass
class ExtractedNumber:
    """One numeric occurrence extracted from the prompt with polarity and transition role."""

    value: Decimal
    start: int
    end: int
    excluded: bool
    is_transition_old: bool = False
    token_raw: str = ""


@dataclass
class PromptDocument:
    """Span-annotated representation of a user prompt (built once in O(N) time)."""

    text: str
    tokens: list[Token]
    numbers: list[ExtractedNumber] = field(default_factory=list)


def _find_quoted_name_spans(text: str) -> dict[int, tuple[int, int, int]]:
    """Single-pass O(N) detector for quoted whole names like 'my file.txt' or \"my.report.pdf\".

    Returns mapping: outer_start -> (outer_end, inner_start, inner_end).
    """
    n = len(text)
    open_idx: dict[str, int] = {}
    spans: dict[int, tuple[int, int, int]] = {}

    for i, ch in enumerate(text):
        if ch == "\n":
            open_idx.clear()
            continue
        if ch not in ("'", '"', "`"):
            continue
        prev_word = i > 0 and _is_word_char(text[i - 1])
        next_word = i + 1 < n and _is_word_char(text[i + 1])
        if prev_word and next_word:
            # Intra-word apostrophe such as don't, o'brien, or Ann's.
            continue
        if ch in open_idx and not next_word:
            start = open_idx.pop(ch)
            inner = text[start + 1 : i]
            if (
                inner
                and inner == inner.strip()
                and not any(c in inner for c in ("\n", ",", ";", "!", "?"))
                and inner.count(" ") <= 8
                and any(c in _COMPOUND_CHARS for c in inner)
            ):
                spans[start] = (i + 1, start + 1, i)
        elif not prev_word:
            open_idx[ch] = i
    return spans


def _is_refused_unit_suffix(num_part: str, suffix: str, *, has_currency: bool) -> bool:
    """Return True if an attached alphabetic suffix scales the number or forms a non-decimal literal (B2)."""
    suf_low = suffix.lower()
    if suf_low in _ALWAYS_REFUSED_ATTACHED_SUFFIXES:
        return True
    if has_currency and suf_low in _CURRENCY_REFUSED_ATTACHED_SUFFIXES:
        return True
    # Refuse hex/binary/octal prefix literals even without trailing digits (e.g. 0xFF)
    clean_num = num_part.lstrip("+-")
    if clean_num == "0" and suf_low.startswith(("x", "b", "o")):
        return True
    return False


def _try_parse_number(raw: str, *, allow_grouped: bool) -> tuple[Decimal, bool] | None:
    """Parse a single token as a number according to A3 + B2 rules.

    Returns (Decimal value, has_currency) or None.
    """
    s = raw
    if not s:
        return None

    # Allow optional leading '~' (approximate value, e.g., ~5, ~10s, ~$50)
    if s[0] == "~":
        s = s[1:]
        if not s:
            return None

    sign = ""
    if s[0] in ("+", "-"):
        sign = s[0]
        s = s[1:]
        if not s:
            return None

    has_currency = False
    if s[0] in _CURRENCY_PREFIXES or s[0] == "#":
        if s[0] == "#" and sign:
            return None
        has_currency = s[0] in _CURRENCY_PREFIXES
        s = s[1:]
        if not s:
            return None
        if not sign and s[0] in ("+", "-"):
            sign = s[0]
            s = s[1:]
            if not s:
                return None

    candidate = sign + s

    # 1. Plain number
    if _PLAIN_NUM_RE.match(candidate):
        try:
            return Decimal(candidate), has_currency
        except InvalidOperation:
            return None

    # 2. Grouped number (international 1,500 or Indian 1,50,000)
    if allow_grouped and (_INTL_GROUPED_NUM_RE.match(candidate) or _INDIAN_GROUPED_NUM_RE.match(candidate)):
        try:
            return Decimal(candidate.replace(",", "")), has_currency
        except InvalidOperation:
            return None

    # 3. Rate notation: number / pure-letters (e.g. 10/min, 50/sec); never matches 3/4
    rm = _RATE_NUM_RE.match(candidate)
    if rm:
        num_part, unit_part = rm.group(1), rm.group(2)
        if not _is_refused_unit_suffix(num_part, unit_part, has_currency=has_currency):
            try:
                return Decimal(num_part), has_currency
            except InvalidOperation:
                return None
        return None

    # 4. Number + attached alphabetic/unit suffix (B2: 30s, 7d, 50G, 512Mi, 18C, 230V, 10am, 3pods, 40%)
    um = _UNIT_NUM_RE.match(candidate)
    if um:
        num_part, unit_part = um.group(1), um.group(2)
        if not _is_refused_unit_suffix(num_part, unit_part, has_currency=has_currency):
            try:
                return Decimal(num_part), has_currency
            except InvalidOperation:
                return None
        return None

    # 5. Grouped number + attached suffix (e.g. 1,500%, 1,500ms, 1,500USD)
    if allow_grouped:
        gum = _GROUPED_UNIT_NUM_RE.match(candidate)
        if gum:
            num_part, unit_part = gum.group(1), gum.group(2)
            if not _is_refused_unit_suffix(num_part, unit_part, has_currency=has_currency):
                try:
                    return Decimal(num_part.replace(",", "")), has_currency
                except InvalidOperation:
                    return None

    return None


def _extract_url_numbers(url: str) -> tuple[Decimal, ...]:
    """Extract port and pure-integer path segments (e.g. /issues/42) from http(s) URLs."""
    low = url.lower()
    if not (low.startswith("http://") or low.startswith("https://")):
        return ()
    found: list[Decimal] = []
    pm = _URL_AUTHORITY_PORT_RE.match(url)
    if pm:
        port_val = int(pm.group(1))
        if 1 <= port_val <= 65535:
            found.append(Decimal(port_val))
    scheme_end = url.find("://") + 3
    path_start = url.find("/", scheme_end)
    if path_start != -1:
        path = url[path_start:]
        for stop_ch in ("?", "#"):
            idx = path.find(stop_ch)
            if idx != -1:
                path = path[:idx]
        for seg in path.split("/"):
            if seg and seg.isdigit():
                found.append(Decimal(seg))
    return tuple(found)


def _extract_path_numbers(path: str) -> tuple[Decimal, ...]:
    """Extract pure-integer path segments (e.g. /issues/42) from leading-slash paths."""
    if not path.startswith("/"):
        return ()
    found: list[Decimal] = []
    for seg in path.split("/"):
        if seg and seg.isdigit():
            found.append(Decimal(seg))
    return tuple(found)


def _extract_cjk_embedded_numbers(raw: str) -> tuple[Decimal, ...]:
    """Extract standalone numbers flanked by no-space script chars (e.g., 买10个汉堡 -> 10)."""
    if not has_nospace_script(raw):
        return ()
    found: list[Decimal] = []
    n = len(raw)
    i = 0
    while i < n:
        if raw[i].isdigit() and (i == 0 or is_nospace_script_char(raw[i - 1])):
            j = i
            while j < n and raw[j].isdigit():
                j += 1
            if j < n and raw[j] == "." and j + 1 < n and raw[j + 1].isdigit():
                j += 1
                while j < n and raw[j].isdigit():
                    j += 1
            if j == n or is_nospace_script_char(raw[j]):
                try:
                    found.append(Decimal(raw[i:j]))
                except InvalidOperation:
                    pass
            i = j
        else:
            i += 1
    return tuple(found)


def _parse_hyphenated_word_number(raw_lower: str) -> Decimal | None:
    """Parse hyphenated English numbers twenty-one .. ninety-nine."""
    if raw_lower.count("-") != 1:
        return None
    left, right = raw_lower.split("-", 1)
    if left in _WORD_TENS and right in _WORD_UNITS_WITH_ONE:
        return Decimal(_WORD_TENS[left] + _WORD_UNITS_WITH_ONE[right])
    return None


def _classify_atom(raw: str, start: int, end: int, *, allow_grouped: bool) -> Token:
    """Classify a single non-whitespace, wrapper-stripped core token."""
    if raw in ("&", "+"):
        return Token(start=start, end=end, raw=raw, kind="punct")

    # 1. URLs / URIs (scheme://...)
    if _SCHEME_URL_RE.match(raw):
        return Token(
            start=start,
            end=end,
            raw=raw,
            kind="compound",
            is_compound=True,
            extra_numbers=_extract_url_numbers(raw),
        )

    # 2. mailto:<email>
    if raw.lower().startswith("mailto:") and "@" in raw[7:]:
        email_part = raw[7:]
        return Token(
            start=start,
            end=end,
            raw=raw,
            kind="compound",
            is_compound=True,
            extra_whole_names=(email_part,),
        )

    # 3. Direct numbers (including currency, sign, ~, grouped, decimals, rates, general unit suffixes)
    parsed_num = _try_parse_number(raw, allow_grouped=allow_grouped)
    if parsed_num is not None:
        num_val, has_currency = parsed_num
        return Token(
            start=start,
            end=end,
            raw=raw,
            kind="number",
            numeric_value=num_val,
            has_currency=has_currency,
        )

    # 4. host:port (single colon, non-path host with letter or dot/colon, numeric port 1..65535)
    hp = _HOST_PORT_RE.match(raw)
    if hp:
        host_raw, port_raw = hp.group(1), hp.group(2)
        port_val = int(port_raw)
        if 1 <= port_val <= 65535 and any(c.isalpha() or c in ".:" for c in host_raw):
            clean_host = host_raw[1:-1] if host_raw.startswith("[") and host_raw.endswith("]") else host_raw
            return Token(
                start=start,
                end=end,
                raw=raw,
                kind="compound",
                is_compound=True,
                extra_whole_names=(clean_host,),
                extra_numbers=(Decimal(port_val),),
            )

    # 5. Hyphenated word numbers (twenty-five .. ninety-nine)
    wn = _parse_hyphenated_word_number(raw.lower())
    if wn is not None:
        return Token(
            start=start,
            end=end,
            raw=raw,
            kind="word_number",
            is_compound=True,
            numeric_value=wn,
        )

    # 6. Paths starting with '/'
    if raw.startswith("/") and len(raw) > 1:
        return Token(
            start=start,
            end=end,
            raw=raw,
            kind="compound",
            is_compound=True,
            extra_numbers=_extract_path_numbers(raw),
        )

    # 7. Compound names containing ., /, \, @, :, -, _
    if any(c in _COMPOUND_CHARS for c in raw):
        cjk_nums = _extract_cjk_embedded_numbers(raw)
        return Token(
            start=start,
            end=end,
            raw=raw,
            kind="compound",
            is_compound=True,
            extra_numbers=cjk_nums,
        )

    # 8. Mixed letter+digit tokens (e.g., 3f9a2, 7d41c, 2e5, 0x10, 5k, 10^6, db01, CJK-embedded digits)
    if any(ch.isdigit() for ch in raw) and any(ch in "^/" or ch.isalpha() for ch in raw):
        cjk_nums = _extract_cjk_embedded_numbers(raw)
        if cjk_nums:
            return Token(
                start=start,
                end=end,
                raw=raw,
                kind="word",
                extra_numbers=cjk_nums,
            )
        return Token(start=start, end=end, raw=raw, kind="word", is_compound=False)

    return Token(start=start, end=end, raw=raw, kind="word", is_compound=False)


def _is_no_space_clause_starter(word_lower: str) -> bool:
    return word_lower in _NO_SPACE_SENTENCE_STARTERS or is_action_verb_word(word_lower)


def _should_split_no_space_dot(core: str, *, has_following_token: bool) -> int:
    """If core ends with '.<action_or_exclusion>' (e.g. PUMP-01.Start), return dot index; else -1."""
    if core.startswith("/") or (len(core) >= 3 and core[1:3] == ":\\"):
        return -1
    dot = core.rfind(".")
    if dot <= 0 or dot >= len(core) - 1:
        return -1
    right = core[dot + 1 :]
    if not _PURE_WORD_RE.match(right):
        return -1
    right_low = right.lower()
    if not _is_no_space_clause_starter(right_low):
        return -1
    if right[0].isupper() or "'" in right or has_following_token:
        return dot
    return -1


def _split_url_trailing_clause(core: str, *, has_following_token: bool) -> tuple[int, str] | None:
    """Detect ',', ';', '|', ')' or '.' followed directly by an action or exclusion word on a URL (B1).

    Preserves URLs whose segments only contain those words (e.g. /stop/not/delete, ?stop=1&mode=not, /a;v=2/b).
    """
    scheme_end = core.find("://") + 3
    n = len(core)
    for idx in range(scheme_end, n - 1):
        ch = core[idx]
        if ch not in _URL_CLAUSE_SEPARATORS:
            continue
        w_start = idx + 1
        while w_start < n and core[w_start] in _URL_CLAUSE_SEPARATORS:
            w_start += 1
        if w_start >= n or not core[w_start].isalpha():
            continue
        w_end = w_start
        while w_end < n and (core[w_end].isalpha() or core[w_end] == "'"):
            w_end += 1
        if w_end == n or core[w_end] in (",", ";", "|", ")", ":", "!", "?", "\u2014"):
            word = core[w_start:w_end]
            if _is_no_space_clause_starter(word.lower()):
                return idx, ch
    dot = _should_split_no_space_dot(core, has_following_token=has_following_token)
    if dot != -1:
        return dot, "."
    return None


def _peel_piece_affixes(
    text: str,
    start: int,
    end: int,
    out: list[Token],
) -> tuple[int, int, list[Token]]:
    """Peel wrappers, matching '*' / '**', leading '@' / '#', and trailing possessive \"'s\" / punct (B3)."""
    p_start = start
    p_end = end
    trailing: list[Token] = []

    # 1. Leading open wrappers
    while p_start < p_end and text[p_start] in _OPEN_WRAPPERS:
        if text[p_start] == "[" and _HOST_PORT_RE.match(text[p_start:p_end]):
            break
        out.append(Token(start=p_start, end=p_start + 1, raw=text[p_start], kind="punct"))
        p_start += 1

    # 2. Trailing sentence/clause punctuation and close wrappers
    while p_end > p_start:
        last = text[p_end - 1]
        if last in _TRAILING_PUNCT:
            is_sent = last in (".", "!", "?")
            trailing.append(
                Token(start=p_end - 1, end=p_end, raw=last, kind="punct", is_sentence_break=is_sent)
            )
            p_end -= 1
        elif last in _CLOSE_WRAPPERS:
            if last == ")" and text[p_start:p_end].count("(") >= text[p_start:p_end].count(")"):
                break
            if last == "]" and _HOST_PORT_RE.match(text[p_start:p_end]):
                break
            trailing.append(Token(start=p_end - 1, end=p_end, raw=last, kind="punct"))
            p_end -= 1
        else:
            break

    # 3. Trailing possessive "'s" (e.g., Ann's, web-01's, db01.example.com's, **srv-09**'s)
    if (
        p_end - p_start >= 3
        and text[p_end - 2] == "'"
        and text[p_end - 1] in ("s", "S")
        and (text[p_end - 3].isalnum() or text[p_end - 3] in ("*", "`"))
    ):
        trailing.append(Token(start=p_end - 2, end=p_end, raw=text[p_end - 2 : p_end], kind="punct"))
        p_end -= 2

    # 4. Matching Markdown emphasis '*' or '**' around a name (preserves lone '*' and globs like '*.log')
    while p_end - p_start >= 3 and text[p_start] == "*" and text[p_end - 1] == "*":
        out.append(Token(start=p_start, end=p_start + 1, raw="*", kind="punct"))
        trailing.append(Token(start=p_end - 1, end=p_end, raw="*", kind="punct"))
        p_start += 1
        p_end -= 1

    # 4b. Possessive "'s" inside emphasis (e.g., **web-01's**)
    if (
        p_end - p_start >= 3
        and text[p_end - 2] == "'"
        and text[p_end - 1] in ("s", "S")
        and text[p_end - 3].isalnum()
    ):
        trailing.append(Token(start=p_end - 2, end=p_end, raw=text[p_end - 2 : p_end], kind="punct"))
        p_end -= 2

    # 5. Leading '@' or '#' handle/channel prefix (e.g., @ann, #ops, #42)
    if p_end - p_start >= 2 and text[p_start] in ("@", "#"):
        out.append(Token(start=p_start, end=p_start + 1, raw=text[p_start], kind="punct"))
        p_start += 1

    trailing.reverse()
    return p_start, p_end, trailing


def _emit_labeled_or_atom(
    text: str,
    p_start: int,
    p_end: int,
    out: list[Token],
    *,
    in_brackets: bool,
    has_following_token: bool,
) -> None:
    """Emit a separator-free piece, handling affixes, 'key=value' / 'label:value', and '.Action' splits (B2/B3)."""
    p_start, p_end, trailing = _peel_piece_affixes(text, p_start, p_end, out)
    if p_start >= p_end:
        out.extend(trailing)
        return

    piece = text[p_start:p_end]

    # URL stays atomic (checked before label splitting)
    if _SCHEME_URL_RE.match(piece):
        out.append(_classify_atom(piece, p_start, p_end, allow_grouped=not in_brackets))
        out.extend(trailing)
        return

    # Key-value label: host=db01.example.com, replicas=5, path=/data/prod/tmp
    eq_m = _EQ_LABEL_RE.match(piece)
    if eq_m:
        eq_pos = piece.index("=")
        key_end = p_start + eq_pos
        val_start = key_end + 1
        out.append(_classify_atom(piece[:eq_pos], p_start, key_end, allow_grouped=not in_brackets))
        out.append(Token(start=key_end, end=val_start, raw="=", kind="punct"))
        v_start, v_end, v_trail = _peel_piece_affixes(text, val_start, p_end, out)
        if v_start < v_end:
            _emit_dot_split_or_atom(
                text[v_start:v_end],
                v_start,
                v_end,
                out,
                in_brackets=in_brackets,
                has_following_token=has_following_token,
            )
        out.extend(v_trail)
        out.extend(trailing)
        return

    # Colon label: name:web-01, host:db01.example.com (never splits ARNs, IPv6, URLs, Windows paths, mailto)
    col_m = _COLON_LABEL_RE.match(piece)
    if col_m:
        label_str, val_str = col_m.group(1), col_m.group(2)
        if (
            label_str.lower() not in ("arn", "mailto")
            and not val_str.startswith((":", "//", "\\"))
            and "::" not in val_str
        ):
            col_pos = len(label_str)
            key_end = p_start + col_pos
            val_start = key_end + 1
            out.append(_classify_atom(label_str, p_start, key_end, allow_grouped=not in_brackets))
            out.append(Token(start=key_end, end=val_start, raw=":", kind="punct"))
            v_start, v_end, v_trail = _peel_piece_affixes(text, val_start, p_end, out)
            if v_start < v_end:
                _emit_dot_split_or_atom(
                    text[v_start:v_end],
                    v_start,
                    v_end,
                    out,
                    in_brackets=in_brackets,
                    has_following_token=has_following_token,
                )
            out.extend(v_trail)
            out.extend(trailing)
            return

    _emit_dot_split_or_atom(
        piece,
        p_start,
        p_end,
        out,
        in_brackets=in_brackets,
        has_following_token=has_following_token,
    )
    out.extend(trailing)


def _emit_dot_split_or_atom(
    piece: str,
    p_start: int,
    p_end: int,
    out: list[Token],
    *,
    in_brackets: bool,
    has_following_token: bool,
) -> None:
    """Emit a separator-free piece, splitting a trailing '.<Action/Exclusion>' if present."""
    if p_start >= p_end:
        return
    dot = _should_split_no_space_dot(piece, has_following_token=has_following_token)
    if dot != -1:
        left = piece[:dot]
        right = piece[dot + 1 :]
        out.append(_classify_atom(left, p_start, p_start + dot, allow_grouped=not in_brackets))
        out.append(
            Token(
                start=p_start + dot,
                end=p_start + dot + 1,
                raw=".",
                kind="punct",
                is_sentence_break=True,
            )
        )
        out.append(_classify_atom(right, p_start + dot + 1, p_end, allow_grouped=not in_brackets))
        return
    out.append(_classify_atom(piece, p_start, p_end, allow_grouped=not in_brackets))


def _emit_core_tokens(
    text: str,
    start: int,
    end: int,
    out: list[Token],
    *,
    in_brackets: bool,
    has_following_token: bool,
) -> None:
    """Iteratively split a wrapper-stripped chunk into atomic tokens in strict O(N) time."""
    if start >= end:
        return
    core = text[start:end]

    # URLs stay atomic except for an attached ',', ';', '|', ')', or '.' followed by action/exclusion (B1)
    if _SCHEME_URL_RE.match(core):
        split_info = _split_url_trailing_clause(core, has_following_token=has_following_token)
        if split_info is not None:
            pos, sep = split_info
            out.append(_classify_atom(core[:pos], start, start + pos, allow_grouped=not in_brackets))
            out.append(
                Token(
                    start=start + pos,
                    end=start + pos + 1,
                    raw=sep,
                    kind="punct",
                    is_sentence_break=(sep == "."),
                )
            )
            # Parse the remainder after the separator iteratively as normal text
            tail_start = start + pos + 1
            if tail_start < end:
                _emit_non_url_pieces(
                    text,
                    tail_start,
                    end,
                    out,
                    in_brackets=in_brackets,
                    has_following_token=has_following_token,
                )
            return
        out.append(_classify_atom(core, start, end, allow_grouped=not in_brackets))
        return

    # Grouped numbers outside brackets stay atomic (do NOT split on comma!)
    if not in_brackets and _try_parse_number(core, allow_grouped=True) is not None:
        out.append(_classify_atom(core, start, end, allow_grouped=True))
        return

    _emit_non_url_pieces(
        text,
        start,
        end,
        out,
        in_brackets=in_brackets,
        has_following_token=has_following_token,
    )


def _emit_non_url_pieces(
    text: str,
    start: int,
    end: int,
    out: list[Token],
    *,
    in_brackets: bool,
    has_following_token: bool,
) -> None:
    """Iteratively split a non-URL core on ',', ';', '|', and em-dash (U+2014) in strict O(N) time."""
    piece_start = start
    for pos in range(start, end):
        ch = text[pos]
        if ch in _PIECE_SEPARATORS:
            if pos > piece_start:
                _emit_labeled_or_atom(
                    text,
                    piece_start,
                    pos,
                    out,
                    in_brackets=in_brackets,
                    has_following_token=True,
                )
            out.append(Token(start=pos, end=pos + 1, raw=ch, kind="punct"))
            piece_start = pos + 1

    if piece_start < end:
        _emit_labeled_or_atom(
            text,
            piece_start,
            end,
            out,
            in_brackets=in_brackets,
            has_following_token=has_following_token,
        )


def _tokenize(text: str) -> list[Token]:
    """Tokenize normalized prompt text in strict O(N) time while preserving exact character spans."""
    n = len(text)
    last_non_ws = n - 1
    while last_non_ws >= 0 and text[last_non_ws].isspace():
        last_non_ws -= 1

    quoted_spans = _find_quoted_name_spans(text)
    tokens: list[Token] = []
    i = 0

    while i < n:
        ch = text[i]
        if ch == "\n":
            tokens.append(Token(start=i, end=i + 1, raw="\n", kind="punct"))
            i += 1
            continue
        if ch.isspace():
            i += 1
            continue
        if i in quoted_spans:
            outer_end, inner_start, inner_end = quoted_spans[i]
            inner_raw = text[inner_start:inner_end]
            tokens.append(
                Token(
                    start=inner_start,
                    end=inner_end,
                    raw=inner_raw,
                    kind="quoted_name",
                    is_compound=True,
                    extra_numbers=_extract_path_numbers(inner_raw) if inner_raw.startswith("/") else (),
                )
            )
            i = outer_end
            continue

        # Read contiguous non-whitespace chunk (stopping before any quoted_name start)
        chunk_start = i
        while i < n and not text[i].isspace() and i not in quoted_spans:
            i += 1
        chunk_end = i

        # Peel leading wrappers (preserving IPv6 literal prefix like [::1]:8080)
        c_start = chunk_start
        c_end = chunk_end
        in_brackets = False
        while c_start < c_end and text[c_start] in _OPEN_WRAPPERS:
            if text[c_start] == "[" and _HOST_PORT_RE.match(text[c_start:c_end]):
                break
            if text[c_start] == "[":
                in_brackets = True
            tokens.append(Token(start=c_start, end=c_start + 1, raw=text[c_start], kind="punct"))
            c_start += 1

        # Peel trailing wrappers and sentence/clause punctuation
        trailing: list[Token] = []
        while c_end > c_start:
            last = text[c_end - 1]
            if last in _TRAILING_PUNCT:
                is_sent = last in (".", "!", "?")
                trailing.append(
                    Token(start=c_end - 1, end=c_end, raw=last, kind="punct", is_sentence_break=is_sent)
                )
                c_end -= 1
            elif last in _CLOSE_WRAPPERS:
                if last == ")" and text[c_start:c_end].count("(") >= text[c_start:c_end].count(")"):
                    break
                if last == "]" and _HOST_PORT_RE.match(text[c_start:c_end]):
                    break
                trailing.append(Token(start=c_end - 1, end=c_end, raw=last, kind="punct"))
                c_end -= 1
            else:
                break

        _emit_core_tokens(
            text,
            c_start,
            c_end,
            tokens,
            in_brackets=in_brackets,
            has_following_token=(chunk_end <= last_non_ws),
        )
        trailing.reverse()
        tokens.extend(trailing)

    return tokens


def _assign_sentence_and_segment_ids(tokens: list[Token]) -> None:
    """Assign sentence_id and segment_id to every token in one linear pass."""
    sent = 0
    seg = 0
    for tok in tokens:
        if tok.kind == "punct":
            tok.sentence_id = sent
            tok.segment_id = seg
            if tok.is_sentence_break or tok.raw in ("!", "?"):
                sent += 1
                seg += 1
            elif tok.raw in ("\n", ",", ";", "|", ":", "&", "+", "\u2014"):
                seg += 1
        else:
            tok.sentence_id = sent
            tok.segment_id = seg


def _next_non_punct_idx(tokens: list[Token], start: int, *, stop_at_newline: bool = False) -> int | None:
    """Return index of the next non-punct token (skipping bullets/wrappers), or None."""
    n = len(tokens)
    j = start
    while j < n:
        tok = tokens[j]
        if tok.kind == "punct":
            if stop_at_newline and tok.raw == "\n":
                return None
            if tok.is_sentence_break or tok.raw in ("!", "?"):
                return None
            j += 1
            continue
        if tok.raw in ("-", "*", "•"):
            j += 1
            continue
        return j
    return None


def _is_reminder_at(tokens: list[Token], after_idx: int) -> bool:
    """Check if an exclusion introducer is followed by forget/fail/neglect."""
    nxt = _next_non_punct_idx(tokens, after_idx, stop_at_newline=True)
    if nxt is None:
        return False
    return tokens[nxt].kind == "word" and tokens[nxt].lower in _REMINDER_VERBS


def _is_limit_at(tokens: list[Token], intro_words: tuple[str, ...], after_idx: int) -> bool:
    """Check for numeric limit phrases like 'not more than 5', 'not less than 5', 'must not exceed 5'."""
    nxt = _next_non_punct_idx(tokens, after_idx, stop_at_newline=True)
    if nxt is None or tokens[nxt].kind != "word":
        return False
    w1 = tokens[nxt].lower
    if w1 in _LIMIT_VERBS:
        return True
    nxt2 = _next_non_punct_idx(tokens, nxt + 1, stop_at_newline=True)
    w2 = tokens[nxt2].lower if (nxt2 is not None and tokens[nxt2].kind == "word") else ""
    if w1 in _LIMIT_COMPARISONS and w2 == "than":
        return True
    if intro_words[-1] == "not" and w1 in _LIMIT_PREPS:
        return True
    if w1 in ("go", "drop", "fall", "be") and w2 in (_LIMIT_PREPS | _LIMIT_COMPARISONS):
        return True
    return False


def _match_exclusion_introducer(tokens: list[Token], i: int) -> tuple[int, tuple[str, ...]] | None:
    """If an exclusion introducer starts at token index i, return (end_idx_exclusive, words)."""
    tok = tokens[i]
    if tok.kind != "word":
        return None
    w0 = tok.lower
    n = len(tokens)

    # Three-word introducers (same sentence, adjacent word tokens)
    if i + 2 < n and tokens[i + 1].kind == "word" and tokens[i + 2].kind == "word":
        tri = (w0, tokens[i + 1].lower, tokens[i + 2].lower)
        if tri in _THREE_WORD_EXCLUSIONS:
            return i + 3, tri

    # Two-word introducers
    if i + 1 < n and tokens[i + 1].kind == "word":
        bi = (w0, tokens[i + 1].lower)
        if bi in _TWO_WORD_EXCLUSIONS:
            return i + 2, bi

    # Single-word introducers
    if w0 in _SINGLE_EXCLUSION_WORDS:
        return i + 1, (w0,)

    return None


def _starts_new_affirmative_clause(tokens: list[Token], start: int, *, colon_list: bool) -> bool:
    """Check if the segment after ',', ';', '|', em-dash, or '\\n' begins a new affirmative action or positive header."""
    n = len(tokens)
    j = start
    saw_bullet = False
    while j < n and (tokens[j].kind == "punct" or tokens[j].raw in ("-", "*", "•")):
        if tokens[j].raw in ("-", "*", "•"):
            saw_bullet = True
        if tokens[j].is_sentence_break or tokens[j].raw in ("!", "?", "\n"):
            return False
        j += 1
    if j >= n:
        return False

    # Under a colon list header like "Not:\n- stop PUMP-02", bulleted items stay excluded.
    if colon_list and saw_bullet:
        return False

    # If the new clause itself starts with a negation introducer, it is NOT affirmative.
    if _match_exclusion_introducer(tokens, j) is not None:
        return False

    # Positive list header like "Do:" on a new line
    if (
        tokens[j].kind == "word"
        and tokens[j].lower in _POSITIVE_LIST_HEADERS
        and j + 1 < n
        and tokens[j + 1].kind == "punct"
        and tokens[j + 1].raw == ":"
    ):
        return True

    # Optional contrast/politeness words before an action verb (e.g., ", please restart B", ", instead stop B")
    k = j
    if tokens[k].kind == "word" and tokens[k].lower in ("instead", "but", "however", "rather"):
        if k + 1 < n and tokens[k + 1].kind == "word" and tokens[k + 1].lower in ("of", "than"):
            return False
        if _match_exclusion_introducer(tokens, k + 1) is not None:
            return False
        k += 1
    while k < n and tokens[k].kind == "word" and tokens[k].lower in _CLAUSE_LEAD_IN_WORDS:
        k += 1
    if k < n and tokens[k].kind == "word" and is_action_verb_word(tokens[k].lower):
        return True
    return False


def _mark_bounded_exclusions(tokens: list[Token]) -> None:
    """Mark 'leave X, Y alone' and 'keep X, Y untouched' in one linear O(N) pass."""
    pending_leave: int | None = None
    pending_keep: int | None = None

    for i, tok in enumerate(tokens):
        if tok.kind == "punct" and (tok.is_sentence_break or tok.raw in ("!", "?")):
            pending_leave = None
            pending_keep = None
            continue
        if tok.kind != "word":
            continue
        w = tok.lower
        if w == "leave":
            pending_leave = i
        elif w == "keep":
            pending_keep = i
        elif w in ("alone", "untouched"):
            start = pending_leave if w == "alone" else pending_keep
            if start is None:
                start = pending_keep if w == "alone" else pending_leave
            if start is not None:
                for idx in range(start, i + 1):
                    tokens[idx].excluded = True
                pending_leave = None
                pending_keep = None


def _mark_exclusions(tokens: list[Token]) -> None:
    """Mark all excluded tokens across lists, commas, semicolons, newlines, 'and', and 'or' in O(N)."""
    _mark_bounded_exclusions(tokens)

    in_excl = False
    colon_list = False
    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i]
        if tok.kind == "punct":
            if tok.is_sentence_break or tok.raw in ("!", "?"):
                in_excl = False
                colon_list = False
                i += 1
                continue
            if in_excl and tok.raw in (",", ";", "|", "\u2014", "\n"):
                if _starts_new_affirmative_clause(tokens, i + 1, colon_list=colon_list):
                    in_excl = False
                    colon_list = False
                    i += 1
                    continue
                tok.excluded = True
                i += 1
                continue
            if in_excl:
                tok.excluded = True
            i += 1
            continue

        intro = _match_exclusion_introducer(tokens, i)
        if intro is not None:
            end_idx, words = intro
            if _is_reminder_at(tokens, end_idx) or _is_limit_at(tokens, words, end_idx):
                i = end_idx
                continue
            in_excl = True
            colon_list = (
                end_idx < n and tokens[end_idx].kind == "punct" and tokens[end_idx].raw == ":"
            )
            for k in range(i, end_idx):
                tokens[k].excluded = True
            i = end_idx
            continue

        if in_excl:
            tok.excluded = True
        i += 1


def _extract_all_numbers(tokens: list[Token]) -> list[ExtractedNumber]:
    """Extract all valid numbers (digit, grouped, units, port/link, word 2..99) with A3 + B2 guards in O(N)."""
    n = len(tokens)

    # Identify space-grouped numbers like "1 000" or "10 000" (refused per A3).
    suppressed_space_grouped: set[int] = set()
    for i in range(n - 1):
        t1, t2 = tokens[i], tokens[i + 1]
        if (
            t1.kind == "number"
            and t2.kind == "number"
            and t1.sentence_id == t2.sentence_id
            and t1.segment_id == t2.segment_id
            and t1.raw.isdigit()
            and 1 <= len(t1.raw) <= 3
            and t2.raw.isdigit()
            and len(t2.raw) == 3
        ):
            suppressed_space_grouped.add(i)
            suppressed_space_grouped.add(i + 1)
            k = i + 2
            while (
                k < n
                and tokens[k].kind == "number"
                and tokens[k].segment_id == t1.segment_id
                and tokens[k].raw.isdigit()
                and len(tokens[k].raw) == 3
            ):
                suppressed_space_grouped.add(k)
                k += 1

    extracted: list[ExtractedNumber] = []
    token_to_extracted: dict[int, int] = {}

    def _prev_word(idx: int) -> str:
        if idx > 0 and tokens[idx - 1].kind == "word" and tokens[idx - 1].segment_id == tokens[idx].segment_id:
            return tokens[idx - 1].lower
        return ""

    def _next_word_at(idx: int, seg_id: int) -> str:
        if idx < n and tokens[idx].kind == "word" and tokens[idx].segment_id == seg_id:
            return tokens[idx].lower
        return ""

    def _is_after_scale(idx: int) -> bool:
        """True if preceded by 'hundred/thousand/...' or 'hundred and' in the same segment."""
        pw = _prev_word(idx)
        if pw in _SCALE_WORDS or pw == "point":
            return True
        if pw == "and" and idx >= 2 and tokens[idx - 2].kind == "word" and tokens[idx - 2].segment_id == tokens[idx].segment_id:
            return tokens[idx - 2].lower in _SCALE_WORDS
        return False

    def _is_before_multiplier_or_fraction(idx: int, *, has_currency: bool = False) -> bool:
        """True if followed by a scale/multiplier word ('8 k', 'two dozen', 'five hundred') or compound fraction ('two and a half')."""
        seg_id = tokens[idx].segment_id
        nw1 = _next_word_at(idx + 1, seg_id)
        if nw1 in _FOLLOWING_MULTIPLIER_WORDS:
            return True
        if has_currency and nw1 in ("m", "b", "mm"):
            return True
        if nw1 == "and":
            nw2 = _next_word_at(idx + 2, seg_id)
            nw3 = _next_word_at(idx + 3, seg_id)
            if nw2 in _FRACTION_NUMERATOR_WORDS and nw3 in _FRACTION_DENOM_WORDS:
                return True
            if (
                idx + 2 < n
                and tokens[idx + 2].segment_id == seg_id
                and _FRACTION_TOKEN_RE.match(tokens[idx + 2].raw)
            ):
                return True
        return False

    i = 0
    while i < n:
        tok = tokens[i]

        # 1. Digit-based numbers
        if tok.kind == "number" and tok.numeric_value is not None:
            if i not in suppressed_space_grouped and not _is_before_multiplier_or_fraction(
                i, has_currency=tok.has_currency
            ):
                val = tok.numeric_value
                if _prev_word(i) in _SIGN_NEG_WORDS and val > 0:
                    val = -val
                token_to_extracted[i] = len(extracted)
                extracted.append(
                    ExtractedNumber(
                        value=val,
                        start=tok.start,
                        end=tok.end,
                        excluded=tok.excluded,
                        token_raw=tok.raw,
                    )
                )
            i += 1
            continue

        # 2. Extra numbers from ports, link path segments (/issues/42), or CJK-embedded digits
        if tok.extra_numbers:
            for val in tok.extra_numbers:
                extracted.append(
                    ExtractedNumber(
                        value=val,
                        start=tok.start,
                        end=tok.end,
                        excluded=tok.excluded,
                        token_raw=tok.raw,
                    )
                )
            i += 1
            continue

        # 3. Hyphenated word numbers (twenty-five .. ninety-nine)
        if tok.kind == "word_number" and tok.numeric_value is not None:
            if not _is_after_scale(i) and not _is_before_multiplier_or_fraction(i):
                val = tok.numeric_value
                if _prev_word(i) in _SIGN_NEG_WORDS:
                    val = -val
                token_to_extracted[i] = len(extracted)
                extracted.append(
                    ExtractedNumber(
                        value=val,
                        start=tok.start,
                        end=tok.end,
                        excluded=tok.excluded,
                        token_raw=tok.raw,
                    )
                )
            i += 1
            continue

        # 4. Word numbers ("two" to "ninety-nine"; refuse standalone "one")
        if tok.kind == "word":
            w = tok.lower
            if w in _WORD_TENS:
                # Check space-separated compound: "twenty five" (21..99)
                if (
                    i + 1 < n
                    and tokens[i + 1].kind == "word"
                    and tokens[i + 1].segment_id == tok.segment_id
                    and tokens[i + 1].excluded == tok.excluded
                    and tokens[i + 1].lower in _WORD_UNITS_WITH_ONE
                ):
                    if not _is_after_scale(i) and not _is_before_multiplier_or_fraction(i + 1):
                        val = Decimal(_WORD_TENS[w] + _WORD_UNITS_WITH_ONE[tokens[i + 1].lower])
                        if _prev_word(i) in _SIGN_NEG_WORDS:
                            val = -val
                        token_to_extracted[i] = len(extracted)
                        token_to_extracted[i + 1] = len(extracted)
                        extracted.append(
                            ExtractedNumber(
                                value=val,
                                start=tok.start,
                                end=tokens[i + 1].end,
                                excluded=tok.excluded,
                                token_raw=f"{tok.raw} {tokens[i + 1].raw}",
                            )
                        )
                    i += 2
                    continue
                if not _is_after_scale(i) and not _is_before_multiplier_or_fraction(i):
                    val = Decimal(_WORD_TENS[w])
                    if _prev_word(i) in _SIGN_NEG_WORDS:
                        val = -val
                    token_to_extracted[i] = len(extracted)
                    extracted.append(
                        ExtractedNumber(
                            value=val,
                            start=tok.start,
                            end=tok.end,
                            excluded=tok.excluded,
                            token_raw=tok.raw,
                        )
                    )
                i += 1
                continue

            if w in _WORD_UNITS or w in _WORD_TEENS:
                if not _is_after_scale(i) and not _is_before_multiplier_or_fraction(i):
                    num_int = _WORD_UNITS.get(w) or _WORD_TEENS[w]
                    val = Decimal(num_int)
                    if _prev_word(i) in _SIGN_NEG_WORDS:
                        val = -val
                    token_to_extracted[i] = len(extracted)
                    extracted.append(
                        ExtractedNumber(
                            value=val,
                            start=tok.start,
                            end=tok.end,
                            excluded=tok.excluded,
                            token_raw=tok.raw,
                        )
                    )
                i += 1
                continue

        i += 1

    # Tag 'from <X> to <Y>' numeric transitions (V3)
    for i in range(n - 3):
        if (
            tokens[i].kind == "word"
            and tokens[i].lower == "from"
            and not tokens[i].excluded
            and (i + 1) in token_to_extracted
        ):
            num_idx = token_to_extracted[i + 1]
            after_x = i + 2
            if after_x < n and token_to_extracted.get(after_x) == num_idx:
                after_x += 1
            if (
                after_x + 1 < n
                and tokens[after_x].kind == "word"
                and tokens[after_x].lower == "to"
                and tokens[after_x].sentence_id == tokens[i].sentence_id
                and (after_x + 1) in token_to_extracted
            ):
                extracted[num_idx].is_transition_old = True

    return extracted


def analyze_prompt(prompt: str) -> PromptDocument:
    """Build a span-annotated PromptDocument in strict O(N) time."""
    text = _normalize_quotes(prompt)
    tokens = _tokenize(text)
    _assign_sentence_and_segment_ids(tokens)
    _mark_exclusions(tokens)
    numbers = _extract_all_numbers(tokens)
    return PromptDocument(text=text, tokens=tokens, numbers=numbers)
