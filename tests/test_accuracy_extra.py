"""Unit tests covering accuracy plan rules (A1-A8) beyond the locked contract suite."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mcplatch.config import ConfigurationError, EdgeSettings
from mcplatch.contracts import AssetRegistry, ToolDefinition
from mcplatch.grounding import detect_compound_write_request, verify_tool_call_grounded
from mcplatch.mcp_client import MCPHttpClient
from mcplatch.policy import EdgePolicyEngine
from mcplatch.result_store import ResultStore
from mcplatch.sidecar import create_sidecar_app

TEXT: dict[str, Any] = {"type": "string"}
NUMBER: dict[str, Any] = {"type": "number"}
INTEGER: dict[str, Any] = {"type": "integer"}


def _eval(
    prompt: str,
    properties: dict[str, Any],
    arguments: dict[str, Any],
    *,
    required: tuple[str, ...] = (),
    registry: AssetRegistry | None = None,
) -> bool:
    schema = {"type": "object", "properties": properties, "required": list(required)}
    tool = ToolDefinition(name="exec_task", description="Execute task", json_schema=schema)
    return verify_tool_call_grounded(
        prompt, tool, arguments, asset_registry=registry, allow_empty_asset_registry=registry is None
    ).passed


# --- A1 extra coverage ---


def test_a1_keep_untouched_list_and_numeric_limits() -> None:
    assert _eval("Stop VALVE-09 and keep VALVE-10, VALVE-11 untouched", {"name": TEXT}, {"name": "VALVE-09"}) is True
    assert _eval("Stop VALVE-09 and keep VALVE-10, VALVE-11 untouched", {"name": TEXT}, {"name": "VALVE-10"}) is False
    assert _eval("Stop VALVE-09 and keep VALVE-10, VALVE-11 untouched", {"name": TEXT}, {"name": "VALVE-11"}) is False

    # Limits are not exclusions
    assert _eval("Set threshold to not less than 8", {"x": NUMBER}, {"x": 8}) is True
    assert _eval("Must not exceed 12, not 15", {"x": NUMBER}, {"x": 12}) is True
    assert _eval("Must not exceed 12, not 15", {"x": NUMBER}, {"x": 15}) is False

    # Semicolon + politeness + new action ends exclusion
    assert _eval("Don't restart NODE-A; please restart NODE-B", {"name": TEXT}, {"name": "NODE-B"}) is True
    assert _eval("Don't restart NODE-A; please restart NODE-B", {"name": TEXT}, {"name": "NODE-A"}) is False


# --- A2 extra coverage ---


def test_a2_link_segments_ports_cjk_and_no_space_exclusion() -> None:
    # Link path segments & ports
    assert _eval("Check https://tracker.internal/tickets/847", {"url": TEXT}, {"url": "https://tracker.internal/tickets/847"}) is True
    assert _eval("Check https://tracker.internal/tickets/847", {"url": TEXT}, {"url": "https://tracker.internal/tickets"}) is False
    assert _eval("Check https://tracker.internal/tickets/847", {"ticket": INTEGER}, {"ticket": 847}) is True
    assert _eval("Inspect /issues/42", {"issue": INTEGER}, {"issue": 42}) is True
    assert _eval("Inspect /issues/42", {"path": TEXT}, {"path": "/issues"}) is False

    # Host:port (hostname & IPv6)
    assert _eval("Connect to cache01.internal:6379", {"host": TEXT, "port": INTEGER}, {"host": "cache01.internal", "port": 6379}) is True
    assert _eval("Connect to cache01.internal:6379", {"host": TEXT}, {"host": "cache01"}) is False
    assert _eval("Connect to [::1]:8443", {"host": TEXT, "port": INTEGER}, {"host": "::1", "port": 8443}) is True

    # Chinese text without spaces
    assert _eval("查询上海天气", {"city": TEXT}, {"city": "上海"}) is True
    assert _eval("Check 上海, not 北京", {"city": TEXT}, {"city": "上海"}) is True
    assert _eval("Check 上海, not 北京", {"city": TEXT}, {"city": "北京"}) is False

    # No-space dot before exclusion word
    assert _eval("Delete report.csv.Don't delete archive.csv", {"file": TEXT}, {"file": "report.csv"}) is True
    assert _eval("Delete report.csv.Don't delete archive.csv", {"file": TEXT}, {"file": "archive.csv"}) is False


# --- A3 extra coverage ---


def test_a3_currencies_words_and_refused_notations() -> None:
    assert _eval("Charge €49.90 now", {"amt": NUMBER}, {"amt": 49.9}) is True
    assert _eval("Pay £1,200 today", {"amt": NUMBER}, {"amt": 1200}) is True
    assert _eval("Pay ₹2,40,000 today", {"amt": NUMBER}, {"amt": 240000}) is True
    assert _eval("Growth reached 1,500%", {"pct": NUMBER}, {"pct": 1500}) is True

    # Word numbers 2..99, refuse 1, handle minus five
    assert _eval("Use two workers", {"n": INTEGER}, {"n": 2}) is True
    assert _eval("Use twenty-one workers", {"n": INTEGER}, {"n": 21}) is True
    assert _eval("Use ninety-nine workers", {"n": INTEGER}, {"n": 99}) is True
    assert _eval("Use ninety nine workers", {"n": INTEGER}, {"n": 99}) is True
    assert _eval("Use one worker", {"n": INTEGER}, {"n": 1}) is False
    assert _eval("Set offset to minus five", {"n": INTEGER}, {"n": -5}) is True
    assert _eval("Set offset to minus five", {"n": INTEGER}, {"n": 5}) is False
    assert _eval("Scale to two hundred and thirty", {"n": INTEGER}, {"n": 30}) is False
    assert _eval("Scale to two hundred and thirty", {"n": INTEGER}, {"n": 2}) is False

    # Refused notations
    for prompt, bad in (
        ("Budget 5B dollars", 5),
        ("Set to 1.5e3", 1.5),
        ("Set to 2^8", 2),
        ("Mask 0b1010", 0),
        ("Fraction 2/3", 2),
        ("Limit 10 000", 10),
        ("Limit 1 000 000", 1),
    ):
        assert _eval(prompt, {"x": NUMBER}, {"x": bad}) is False, (prompt, bad)

    # Grouped numeric transition
    assert _eval("Change limit from 1,000 to 2,000", {"limit": NUMBER}, {"limit": 1000}) is False
    assert _eval("Change limit from 1,000 to 2,000", {"limit": NUMBER}, {"limit": 2000}) is True
    assert _eval("Change limit from 1,000 to 2,000", {"min_limit": NUMBER}, {"min_limit": 1000}) is True


# --- A4 extra coverage ---


def test_a4_plurals_and_unshadowed_second_occurrence() -> None:
    assert _eval("Apply patches now", {"kind": {"type": "string", "enum": ["patch", "minor"]}}, {"kind": "patch"}) is True
    assert _eval("List categories", {"kind": {"type": "string", "enum": ["category", "tag"]}}, {"kind": "category"}) is True
    assert _eval("Notify team leads", {"role": {"type": "string", "enum": ["team_lead", "member"]}}, {"role": "team_lead"}) is True
    # Shorter option still works when it also appears standalone outside the longer option
    assert _eval(
        "Make it read only and read notes",
        {"mode": {"type": "string", "enum": ["read", "read-only"]}},
        {"mode": "read"},
    ) is True


# --- A5 extra coverage ---


def test_a5_defaults_edge_cases() -> None:
    assert _eval("Run job with dry_run", {"dry_run": {"type": "boolean", "default": False}}, {"dry_run": False}) is False
    assert _eval("List items, not 10", {"limit": {"type": "integer", "default": 10}}, {"limit": 10}) is False
    assert _eval("Set flag", {"enabled": {"type": "boolean", "default": 1}}, {"enabled": True}) is False

    # Default matching a registered asset (without hyphen-digit pattern) is refused
    reg = AssetRegistry(asset_ids=frozenset({"srv01.local"}))
    assert _eval("Check status", {"label": {"type": "string", "default": "srv01.local"}}, {"label": "srv01.local"}, registry=reg) is False


# --- A6 extra coverage ---


def test_a6_compound_write_detector_direct() -> None:
    assert detect_compound_write_request("Stop NODE-01.Start NODE-02")[0] is True
    assert detect_compound_write_request("Open https://dash.internal,stop NODE-01")[0] is True
    assert detect_compound_write_request("Don't restart NODE-A, restart NODE-B")[0] is False
    assert detect_compound_write_request("Delete /srv/stop/start/run.log")[0] is False


# --- A7 extra coverage ---


def test_a7_into_and_onto_role_binding() -> None:
    assert _eval("Copy file-a.txt into file-b.txt", {"target": TEXT}, {"target": "file-b.txt"}) is True
    assert _eval("Copy file-a.txt into file-b.txt", {"target": TEXT}, {"target": "file-a.txt"}) is False
    assert _eval("Deploy build.tar onto host-01", {"target": TEXT}, {"target": "host-01"}) is True
    assert _eval("Deploy build.tar onto host-01", {"target": TEXT}, {"target": "build.tar"}) is False


# --- A8 extra coverage ---


def test_a8_result_store_limits_and_bidirectional_matching() -> None:
    store = ResultStore(ttl_s=60, max_entries=2, max_result_bytes=128)
    r1 = store.store_json_result(server="s1", tool_name="t1", raw_output=json.dumps({"id": "42", "flag": True, "empty": ""}))
    assert r1 is not None
    assert r1.contains_value(42) is True
    assert r1.contains_value("42") is True
    assert r1.contains_value(True) is False
    assert r1.contains_value("true") is False
    assert r1.contains_value("") is False
    assert r1.contains_value("id") is False
    assert r1.contains_value("4") is False

    # Oversized result rejected
    assert store.store_json_result(server="s1", tool_name="t1", raw_output=json.dumps({"blob": "x" * 200})) is None
    # Non-object/array scalar rejected
    assert store.store_json_result(server="s1", tool_name="t1", raw_output="42") is None

    # Capacity eviction drops oldest entry
    r2 = store.store_json_result(server="s1", tool_name="t1", raw_output=json.dumps({"id": "b"}))
    r3 = store.store_json_result(server="s1", tool_name="t1", raw_output=json.dumps({"id": "c"}))
    assert r2 is not None and r3 is not None
    assert store.get(r1.result_id) is None
    assert store.get(r2.result_id) is not None
    assert store.get(r3.result_id) is not None


def test_a8_invalid_result_ttl_env_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    for bad in ("-5", "0", "not-a-number"):
        monkeypatch.setenv("MCPLATCH_RESULT_TTL_S", bad)
        with pytest.raises(ConfigurationError):
            EdgeSettings.from_env()


def test_a8_pre_change_v101_receipt_still_verifies(tmp_path: Path) -> None:
    secret = "v101-compat-signing-secret"
    engine = EdgePolicyEngine(EdgeSettings(signing_key=secret, strict_signing=True, audit_log_path=tmp_path / "a.jsonl"))
    legacy_v101: dict[str, Any] = {
        "seq": 1,
        "prev_hash": "0" * 64,
        "receipt_id": "rcpt_legacy000001",
        "timestamp_utc": "2026-12-20T12:00:00+00:00",
        "policy_mode": "gated_edge_ops",
        "model_id": "m",
        "prompt_sha256": hashlib.sha256(b"p").hexdigest(),
        "tool_name": "t",
        "arguments_sha256": hashlib.sha256(b"{}").hexdigest(),
        "executed": True,
        "verdict": "ALLOW",
        "abstained": False,
        "violations": [],
        "redactions": [],
        "is_mock": False,
        "key_id": "k1",
        "signature_alg": "HMAC-SHA256",
        "approver_id": "alice",
        "approval_id": "chg_0001",
        "tool_source": "plant",
    }
    payload = json.dumps(legacy_v101, sort_keys=True, separators=(",", ":")).encode("utf-8")
    legacy_v101["signature"] = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    assert engine.verify_receipt(legacy_v101) is True
    assert engine.verify_receipt({**legacy_v101, "values_from_results": {}}) is False


def test_a8_unpinned_read_tool_with_from_results_requires_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even in keyless dev mode, an unpinned read tool requires approval when receiving from_results."""
    tools = [
        {
            "name": "list_items",
            "description": "List items",
            "inputSchema": {"type": "object", "properties": {"q": TEXT}, "required": ["q"]},
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "get_item",
            "description": "Get item",
            "inputSchema": {"type": "object", "properties": {"item": TEXT}, "required": ["item"]},
            "annotations": {"readOnlyHint": True},
        },
    ]

    def _fake_rpc(self: MCPHttpClient, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if method == "tools/list":
            return {"tools": tools}
        if method == "tools/call":
            return {"content": [{"type": "text", "text": json.dumps({"items": ["item-99"]})}]}
        return {}

    monkeypatch.setattr(MCPHttpClient, "_rpc", _fake_rpc)
    cfg = EdgeSettings(
        signing_key="keyless-dev-secret-0001",
        approval_secret="keyless-approval-secret",
        allow_localhost_mcp=True,
        allow_empty_asset_registry=True,
        strict_signing=True,
        audit_log_path=tmp_path / "audit.jsonl",
        rate_limit_rpm=0,
    )
    app = create_sidecar_app(cfg, mock_mode=True)
    client = TestClient(app)
    assert client.post("/v1/mcp/servers", json={"name": "inv", "url": "http://127.0.0.1:9009/mcp"}).status_code == 200

    first = client.post(
        "/v1/verify-and-call",
        json={"prompt": "list items matching widgets", "tool_name": "list_items", "arguments": {"q": "widgets"}},
    ).json()
    assert first["verdict"] == "ALLOW" and first["result_id"] is not None

    second = client.post(
        "/v1/verify-and-call",
        json={
            "prompt": "get the item from the list",
            "tool_name": "get_item",
            "arguments": {"item": "item-99"},
            "from_results": {"item": first["result_id"]},
        },
    ).json()
    assert second["verdict"] == "REQUIRE_APPROVAL"


# --- Round 2 (B1, B2, B3) extra coverage ---


def test_b1_matrix_url_with_trailing_action_and_parenthesized_exclusion() -> None:
    # Matrix params stay intact while a trailing ';stop' still triggers compound-write refusal
    assert _eval("Open https://srv.internal/a;v=2/b;stop worker-7", {"item": TEXT}, {"item": "worker-7"}) is False
    assert _eval("Read https://srv.internal/a;v=2/b", {"item": TEXT}, {"item": "https://srv.internal/a;v=2/b"}) is True
    # Exclusion after ')' or ';do not'
    assert _eval("Read (https://srv.internal/info)not worker-7", {"item": TEXT}, {"item": "worker-7"}) is False
    assert _eval("Read https://srv.internal/info;do not touch worker-7", {"item": TEXT}, {"item": "worker-7"}) is False
    # The URL itself before ';not' remains usable
    assert _eval("Read https://srv.internal/info;not worker-7", {"item": TEXT}, {"item": "https://srv.internal/info"}) is True
    # Action word inside query param value stays intact
    assert _eval("Open https://srv.internal/p;stop=1", {"item": TEXT}, {"item": "https://srv.internal/p;stop=1"}) is True


def test_b2_units_rates_currency_multipliers_and_fractions() -> None:
    # Arbitrary units without a hardcoded list
    assert _eval("Set buffer to 64KiB", {"n": NUMBER}, {"n": 64}) is True
    assert _eval("Schedule 12workers", {"n": NUMBER}, {"n": 12}) is True
    assert _eval("Throttle to 2.5/sec", {"n": NUMBER}, {"n": 2.5}) is True
    assert _eval("Set timeout=~45s", {"n": NUMBER}, {"n": 45}) is True
    assert _eval("Set a=10,b=20", {"n": NUMBER}, {"n": 10}) is True
    assert _eval("Set a=10,b=20", {"n": NUMBER}, {"n": 20}) is True
    # Refused magnitude suffixes, Kelvin/thousand ambiguity, currency millions, hex without trailing digits, fractions
    for prompt, bad in (
        ("Heat to 300K", 300),
        ("Heat to 300 K", 300),
        ("Pay €5m", 5),
        ("Pay £2.5M", 2.5),
        ("Pay $5 m", 5),
        ("Value 0xFF", 0),
        ("Add 2 dozen eggs", 2),
        ("Add 2 and 1/2 liters", 2),
        ("Add five and a half hours", 5),
        ("Set x=5k", 5),
        ("Set x=3/4", 3),
    ):
        assert _eval(prompt, {"n": NUMBER}, {"n": bad}) is False, (prompt, bad)


def test_b3_punctuation_labels_emphasis_and_hostile_speed() -> None:
    # Possessive inside and outside emphasis, labels with emphasis, em-dash, handles, channels
    assert _eval("Check **srv-09's** status", {"item": TEXT}, {"item": "srv-09"}) is True
    assert _eval("Check **srv-09**'s status", {"item": TEXT}, {"item": "srv-09"}) is True
    assert _eval("Check host=**db02.internal**", {"item": TEXT}, {"item": "db02.internal"}) is True
    assert _eval("Check host=**db02.internal**", {"item": TEXT}, {"item": "db02"}) is False
    assert _eval("Check @ops-lead's inbox", {"item": TEXT}, {"item": "ops-lead"}) is True
    assert _eval("Post in #alerts today", {"item": TEXT}, {"item": "#alerts"}) is True
    assert _eval("Post in #alerts today", {"item": TEXT}, {"item": "alerts"}) is True
    assert _eval("Restart name:worker-4\u2014stuck", {"item": TEXT}, {"item": "worker-4"}) is True
    assert _eval("Restart name:worker-4\u2014stuck", {"item": TEXT}, {"item": "worker"}) is False
    # Glob pattern without closing '*' stays intact
    assert _eval("Delete *.tmp", {"item": TEXT}, {"item": "*.tmp"}) is True
    # Quoted comma-separated pair without space
    assert _eval("Send 'daily report','weekly'", {"item": TEXT}, {"item": "daily report"}) is True

    # Hostile long text performance on round 2 constructs
    for snippet in (
        "https://a.b;stop ",
        "https://a.b|not ",
        "**a-1** ",
        "*unclosed ",
        "a=1,b=2,",
        "name:a-1,",
        "Ann's,",
        "a\u2014b",
        "10/min ",
        "@a #b ",
    ):
        text = (snippet * 32_768)[:32_768]
        started = time.process_time()
        _eval(text, {"item": TEXT, "n": NUMBER}, {"item": "PUMP-99", "n": 999})
        assert time.process_time() - started < 0.5, snippet
