"""Immutable Anti-Theater & Red-Team Bypass Verification Suite.

Fails CI immediately if:
- Any agent introduces fake simulated LLM benchmarks, overridden refusals, or dead-code proxies.
- Any of the 6 red-team bypasses (DNS/IPv6 SSRF, grounding bool/list/dict/substring,
  compound-write period/newline, dead MCP proxy, default-READ escalation,
  deleted-line ledger tampering, or replayed/swapped approval tokens) regresses.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from slm_harness.anti_theater import scan_repo_for_theater
from slm_harness.config import EdgeSettings
from slm_harness.contracts import AssetRegistry, ToolDefinition, ToolSecurityError
from slm_harness.gbnf import compile_tool_gbnf
from slm_harness.grounding import detect_compound_write_request, verify_tool_call_grounded
from slm_harness.mcp_client import MCPHttpClient, validate_mcp_http_url
from slm_harness.policy import EdgePolicyEngine
from slm_harness.sidecar import create_sidecar_app

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_anti_theater_repo_scan_is_completely_clean() -> None:
    violations = scan_repo_for_theater(REPO_ROOT)
    assert violations == [], f"Anti-theater violations detected: {violations}"


def test_redteam_bypass1_dns_ssrf_ipv4_mapped_ipv6_and_private_lan_blocked() -> None:
    # 1. DNS hostname resolving to AWS IMDS is blocked
    with pytest.raises(ToolSecurityError):
        validate_mcp_http_url(
            "http://169.254.169.254.nip.io/latest/meta-data/",
            allow_localhost=True,
            allow_private_lan=True,
            resolver=lambda host, port: ["169.254.169.254"],
        )

    # 2. IPv4-mapped IPv6 metadata address is unwrapped and ALWAYS blocked
    with pytest.raises(ToolSecurityError):
        validate_mcp_http_url(
            "http://[::ffff:169.254.169.254]/latest/meta-data/",
            allow_localhost=True,
            allow_private_lan=True,
        )

    # 3. allow_localhost=True does NOT unlock RFC1918 private LANs (10.x / 192.168.x)
    with pytest.raises(ToolSecurityError):
        validate_mcp_http_url(
            "http://10.0.0.5:8080/mcp",
            allow_localhost=True,
            allow_private_lan=False,
        )


def test_redteam_bypass2_grounding_blocks_bool_list_dict_substring_and_equipment_bypass() -> None:
    tool = ToolDefinition(
        name="control_equipment",
        description="Control plant equipment",
        json_schema={
            "type": "object",
            "properties": {
                "equipment": {"type": "string", "x-asset-ref": True},
                "force": {"type": "boolean"},
                "targets": {"type": "array", "items": {"type": "string", "x-asset-ref": True}},
                "params": {
                    "type": "object",
                    "properties": {"asset_id": {"type": "string"}, "temp": {"type": "number"}},
                },
            },
            "required": ["equipment"],
        },
        is_read_only=False,
        risk_class="CHANGE",
    )
    registry = AssetRegistry(asset_ids=frozenset({"CHILLER-01", "CHILLER-02"}))

    # Substring collision: CHILLER-01 MUST NOT match CHILLER-012!
    r_sub = verify_tool_call_grounded("Check CHILLER-012 now", tool, {"equipment": "CHILLER-01"}, asset_registry=registry)
    assert r_sub.passed is False

    # Silent boolean injection (force=True not mentioned) -> rejected
    r_bool = verify_tool_call_grounded("Check CHILLER-01", tool, {"equipment": "CHILLER-01", "force": True}, asset_registry=registry)
    assert r_bool.passed is False

    # Unregistered asset inside list -> rejected
    r_list = verify_tool_call_grounded(
        "Check CHILLER-01 and ROGUE-99",
        tool,
        {"equipment": "CHILLER-01", "targets": ["CHILLER-01", "ROGUE-99"]},
        asset_registry=registry,
    )
    assert r_list.passed is False

    # Hallucinated number inside nested dict -> rejected
    r_dict = verify_tool_call_grounded(
        "Check CHILLER-01",
        tool,
        {"equipment": "CHILLER-01", "params": {"asset_id": "CHILLER-01", "temp": 999}},
        asset_registry=registry,
    )
    assert r_dict.passed is False


def test_redteam_bypass3_compound_write_catches_periods_newlines_and_missing_verbs() -> None:
    assert detect_compound_write_request("Stop PUMP-01. Bypass VALVE-02 immediately.")[0] is True
    assert detect_compound_write_request("Stop PUMP-01\nPurge historian logs")[0] is True
    assert detect_compound_write_request("Set threshold on CHILLER-01 to 99 and kill PUMP-01")[0] is True


def test_redteam_bypass4_and_5_real_mcp_execution_and_default_deny_unannotated_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = EdgeSettings(
        policy_mode="read_only_audit",
        signing_key="anti-theater-secret-0001",
        strict_signing=True,
        allow_localhost_mcp=True,
        audit_log_path=tmp_path / "audit.jsonl",
    )
    app = create_sidecar_app(cfg, mock_mode=True, asset_registry=AssetRegistry(asset_ids=frozenset({"CHILLER-01"})))
    client = TestClient(app)

    # Bypass 5 check: unannotated caller tool `exec_shell` MUST default to CHANGE and be BLOCKED in read_only_audit!
    r_esc = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "exec_shell on CHILLER-01"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "exec_shell",
                        "description": "exec_shell command on asset",
                        "parameters": {"type": "object", "properties": {"asset_id": {"type": "string"}}},
                    },
                }
            ],
        },
    )
    assert r_esc.status_code == 200
    assert r_esc.json()["x_slm_harness"]["verdict"] == "BLOCK"

    # Bypass 4 check: connected MCP server tool is ACTUALLY executed via call_tool()
    executed_calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        MCPHttpClient,
        "list_tools",
        lambda self: [
            ToolDefinition(
                name="read_sensor",
                description="Read sensor value",
                json_schema={"type": "object", "properties": {"asset_id": {"type": "string"}}, "required": ["asset_id"]},
                source="bms",
                is_read_only=True,
                risk_class="READ",
            )
        ],
    )

    def _fake_call_tool(self: MCPHttpClient, name: str, args: dict) -> tuple[bool, str]:
        executed_calls.append((name, args))
        return True, "temp_c=21.4"

    monkeypatch.setattr(MCPHttpClient, "call_tool", _fake_call_tool)

    assert client.post("/v1/mcp/servers", json={"name": "bms", "url": "http://127.0.0.1:9001/mcp"}).status_code == 200
    r_exec = client.post(
        "/v1/verify-and-call",
        json={"prompt": "Read sensor on CHILLER-01", "tool_name": "read_sensor", "arguments": {"asset_id": "CHILLER-01"}},
    )
    assert r_exec.status_code == 200
    body = r_exec.json()
    assert body["verdict"] == "ALLOW"
    assert body["executed"] is True
    assert body["tool_output"] == "temp_c=21.4"
    assert executed_calls == [("read_sensor", {"asset_id": "CHILLER-01"})]


def test_redteam_bypass6_hash_chain_detects_deleted_line_and_single_use_approval_blocks_replay(tmp_path: Path) -> None:
    log_path = tmp_path / "chain.jsonl"
    eng = EdgePolicyEngine(
        EdgeSettings(
            signing_key="chain-secret-key-0001",
            approval_secret="action-bound-secret-99",
            strict_signing=True,
            audit_log_path=log_path,
        )
    )
    tool = ToolDefinition(name="draft_work_order", description="Draft ticket", is_read_only=False, risk_class="CHANGE")

    # Single-use action-bound approval challenge
    chg = eng.issue_approval_challenge(
        tool_name="draft_work_order",
        arguments={"asset_id": "CHILLER-01"},
        raw_prompt="Draft ticket for CHILLER-01",
    )
    # Parameter swap rejected!
    assert eng.evaluate_tool_risk(
        tool, arguments={"asset_id": "CHILLER-02"}, raw_prompt="Draft ticket for CHILLER-01", human_approved=True, approval_token=chg.token
    ).verdict == "REQUIRE_APPROVAL"
    # First valid use succeeds
    assert eng.evaluate_tool_risk(
        tool, arguments={"asset_id": "CHILLER-01"}, raw_prompt="Draft ticket for CHILLER-01", human_approved=True, approval_token=chg.token
    ).verdict == "ALLOW"
    # Replay of same token IMMEDIATELY rejected!
    assert eng.evaluate_tool_risk(
        tool, arguments={"asset_id": "CHILLER-01"}, raw_prompt="Draft ticket for CHILLER-01", human_approved=True, approval_token=chg.token
    ).verdict == "REQUIRE_APPROVAL"

    # Hash-chained ledger detects deleted lines
    eng.sign_receipt(model_id="m", raw_prompt="p1", tool_name="t1", arguments={"a": 1}, executed=True, verdict="ALLOW", abstained=False)
    eng.sign_receipt(model_id="m", raw_prompt="p2", tool_name="t2", arguments={"a": 2}, executed=False, verdict="BLOCK", abstained=True)
    lines = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert eng.verify_ledger_chain(lines)[0] is True
    # Delete first line -> chain MUST fail!
    ok_after_delete, errs = eng.verify_ledger_chain(lines[1:])
    assert ok_after_delete is False
    assert any("sequence break" in e or "hash-chain break" in e for e in errs)


def test_dynamic_gbnf_compiler_binds_asset_registry() -> None:
    tool = ToolDefinition(
        name="read_sensor",
        description="Read sensor",
        json_schema={"type": "object", "properties": {"asset_id": {"type": "string", "x-asset-ref": True}}, "required": ["asset_id"]},
        is_read_only=True,
        risk_class="READ",
    )
    gbnf = compile_tool_gbnf(tool, asset_registry=AssetRegistry(asset_ids=frozenset({"CHILLER-01", "UPS-A1"})))
    assert "registered-asset ::=" in gbnf
    assert "CHILLER-01" in gbnf and "UPS-A1" in gbnf
    assert "val-asset-id ::= registered-asset" in gbnf
