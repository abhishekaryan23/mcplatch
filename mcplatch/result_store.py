"""In-memory, TTL- and size-bounded store for JSON tool results used to ground multi-step calls (A8)."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import math
import re
import secrets
import threading
import time
from typing import Any

_PLAIN_NUMBER_STR_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$")


@dataclass(frozen=True)
class StoredResult:
    """Extracted whole scalar values from one MCPLatch-executed JSON tool result."""

    result_id: str
    server: str
    tool_name: str
    expires_at: float
    string_values: frozenset[str]
    numeric_values: frozenset[Decimal]

    def metadata(self) -> dict[str, str]:
        return {
            "result_id": self.result_id,
            "server": self.server,
            "tool_name": self.tool_name,
        }

    def contains_value(self, value: Any) -> bool:
        """Return True iff value equals one whole non-empty text or finite number in this result.

        Field names, booleans, empty strings, and partial substrings never match.
        Numeric values match the same digits as text (e.g., 42 <-> "42").
        """
        if value is None or isinstance(value, bool):
            return False

        if isinstance(value, str):
            if value == "":
                return False
            if value in self.string_values:
                return True
            if _PLAIN_NUMBER_STR_RE.match(value):
                try:
                    return Decimal(value) in self.numeric_values
                except InvalidOperation:
                    return False
            return False

        if isinstance(value, (int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                return False
            try:
                target = Decimal(str(value))
            except InvalidOperation:
                return False
            if target in self.numeric_values:
                return True
            for s in self.string_values:
                if _PLAIN_NUMBER_STR_RE.match(s):
                    try:
                        if Decimal(s) == target:
                            return True
                    except InvalidOperation:
                        continue
            return False

        return False


def _collect_json_values(
    obj: Any,
    strings: set[str],
    numbers: set[Decimal],
    *,
    max_values: int,
) -> bool:
    """Iteratively extract leaf text and finite number values (skipping keys, bools, nulls, empty strings)."""
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, str):
            if cur != "":
                strings.add(cur)
                if len(strings) + len(numbers) > max_values:
                    return False
            continue
        if isinstance(cur, (int, float)):
            if isinstance(cur, float) and not math.isfinite(cur):
                continue
            try:
                numbers.add(Decimal(str(cur)))
                if len(strings) + len(numbers) > max_values:
                    return False
            except InvalidOperation:
                continue
            continue
        if isinstance(cur, dict):
            # Values ONLY — field names (keys) are never included.
            stack.extend(cur.values())
            continue
        if isinstance(cur, list):
            stack.extend(cur)
    return True


class ResultStore:
    """Thread-safe, in-memory store for MCPLatch-executed JSON tool outputs with TTL & capacity limits."""

    def __init__(
        self,
        *,
        ttl_s: float = 600.0,
        max_entries: int = 1024,
        max_result_bytes: int = 1_048_576,
        max_values_per_result: int = 10_000,
    ) -> None:
        if ttl_s <= 0:
            raise ValueError("ttl_s must be > 0")
        if max_entries <= 0:
            raise ValueError("max_entries must be > 0")
        if max_result_bytes <= 0:
            raise ValueError("max_result_bytes must be > 0")
        self.ttl_s = float(ttl_s)
        self.max_entries = int(max_entries)
        self.max_result_bytes = int(max_result_bytes)
        self.max_values_per_result = int(max_values_per_result)
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, StoredResult] = OrderedDict()

    def _evict_expired_locked(self, now: float) -> None:
        expired = [rid for rid, entry in self._entries.items() if now >= entry.expires_at]
        for rid in expired:
            self._entries.pop(rid, None)

    def store_json_result(
        self,
        *,
        server: str,
        tool_name: str,
        raw_output: str,
    ) -> StoredResult | None:
        """Parse raw_output as JSON object/array and store its values in memory. Returns None if not valid JSON or too large."""
        if not raw_output or len(raw_output.encode("utf-8")) > self.max_result_bytes:
            return None
        try:
            parsed = json.loads(raw_output)
        except (ValueError, TypeError):
            return None
        if not isinstance(parsed, (dict, list)):
            return None

        strings: set[str] = set()
        numbers: set[Decimal] = set()
        if not _collect_json_values(
            parsed, strings, numbers, max_values=self.max_values_per_result
        ):
            return None

        now = time.monotonic()
        result_id = f"res_{secrets.token_hex(16)}"
        entry = StoredResult(
            result_id=result_id,
            server=server,
            tool_name=tool_name,
            expires_at=now + self.ttl_s,
            string_values=frozenset(strings),
            numeric_values=frozenset(numbers),
        )
        with self._lock:
            self._evict_expired_locked(now)
            while len(self._entries) >= self.max_entries:
                self._entries.popitem(last=False)
            self._entries[result_id] = entry
        return entry

    def get(self, result_id: str) -> StoredResult | None:
        """Look up an unexpired result by exact case-sensitive result_id."""
        if not isinstance(result_id, str) or not result_id:
            return None
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(result_id)
            if entry is None:
                return None
            if now >= entry.expires_at:
                self._entries.pop(result_id, None)
                return None
            return entry

    def forget_server(self, server: str) -> int:
        """Remove all stored results originating from the given MCP server."""
        with self._lock:
            to_drop = [rid for rid, entry in self._entries.items() if entry.server == server]
            for rid in to_drop:
                self._entries.pop(rid, None)
            return len(to_drop)

    def __len__(self) -> int:
        now = time.monotonic()
        with self._lock:
            self._evict_expired_locked(now)
            return len(self._entries)
