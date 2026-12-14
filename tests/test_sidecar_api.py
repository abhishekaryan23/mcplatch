"""In-memory FastAPI sidecar tests: verify-and-call, single-use approvals, SSRF, auth, rate-limit & receipts."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from slm_harness.config import EdgeSettings
from slm_harness.contracts import AssetRegistry, ToolDefinition
from slm_harness.mcp_client import MCPHttpClient
from slm_harness.sidecar import create_sidecar_app


def _sample_tools() -> list[ToolDefinition]:
    return [
        ToolDefinition(
            name="get_health",
            description="Read health metrics for an edge asset",
            json_schema={
                "type": "object",
                "properties": {"asset_id": {"type": "string", "x-asset-ref": True}},
                "required": ["asset_id"],
            },
            is_read_only=True,
            risk_class="READ",
        ),
        ToolDefinition(
            name="draft_work_order",
            description="Create a draft maintenance work order for an asset",
            json_schema={
                "type": "object",
                "properties": {"asset_id": {"type": "string", "x-asset-ref": True}},
                "required": ["asset_id"],
            },
            is_read_only=False,
            risk_class="CHANGE",
        ),
    ]


def test_sidecar_verify_and_call_grounding_single_use_approval_and_receipt_verification(tmp_path: Path) -> None:
    cfg = EdgeSettings(
        signing_key="edge-prod-secret-0001",
        approval_secret="supervisor-fido2-ok",
        api_key="bearer-key-123",
        audit_log_path=tmp_path / "receipts.jsonl",
        strict_signing=True,
    )
    app = create_sidecar_app(
        cfg,
        mock_mode=True,
        asset_registry=AssetRegistry(asset_ids=frozenset({"CHILLER-02"})),
        initial_tools=_sample_tools(),
    )
    client = TestClient(app)
    auth = {"Authorization": "Bearer bearer-key-123"}

    assert client.get("/v1/tools").status_code == 401

    # Grounded READ call -> ALLOW + valid HMAC receipt
    r_ok = client.post(
        "/v1/verify-and-call",
        headers=auth,
        json={"prompt": "Check health of CHILLER-02", "tool_name": "get_health", "arguments": {"asset_id": "CHILLER-02"}},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["verdict"] == "ALLOW"
    rcpt = r_ok.json()["receipt"]
    assert client.post("/v1/receipts/verify", headers=auth, json={"receipt": rcpt}).json()["valid"] is True

    # Hallucinated asset -> ABSTAIN
    r_hall = client.post(
        "/v1/verify-and-call",
        headers=auth,
        json={"prompt": "Check health of CHILLER-02", "tool_name": "get_health", "arguments": {"asset_id": "CHILLER-99"}},
    )
    assert r_hall.json()["verdict"] == "ABSTAIN"

    # Mutating tool without challenge token -> REQUIRE_APPROVAL
    r_req = client.post(
        "/v1/verify-and-call",
        headers=auth,
        json={"prompt": "Draft work order for CHILLER-02", "tool_name": "draft_work_order", "arguments": {"asset_id": "CHILLER-02"}, "human_approved": True},
    )
    assert r_req.json()["verdict"] == "REQUIRE_APPROVAL"

    # Issue single-use action-bound approval challenge -> ALLOW once, replay blocked!
    chg = client.post(
        "/v1/approvals/challenge",
        headers=auth,
        json={"prompt": "Draft work order for CHILLER-02", "tool_name": "draft_work_order", "arguments": {"asset_id": "CHILLER-02"}},
    ).json()
    r_app = client.post(
        "/v1/verify-and-call",
        headers={**auth, "X-SLM-Approval-Token": chg["token"]},
        json={"prompt": "Draft work order for CHILLER-02", "tool_name": "draft_work_order", "arguments": {"asset_id": "CHILLER-02"}, "human_approved": True},
    )
    assert r_app.json()["verdict"] == "ALLOW"

    # Replay of same single-use token -> REQUIRE_APPROVAL!
    r_replay = client.post(
        "/v1/verify-and-call",
        headers={**auth, "X-SLM-Approval-Token": chg["token"]},
        json={"prompt": "Draft work order for CHILLER-02", "tool_name": "draft_work_order", "arguments": {"asset_id": "CHILLER-02"}, "human_approved": True},
    )
    assert r_replay.json()["verdict"] == "REQUIRE_APPROVAL"


def test_sidecar_mcp_discovery_ssrf_headers_gbnf_and_rate_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = EdgeSettings(
        signing_key="edge-prod-secret-0002",
        audit_log_path=tmp_path / "r2.jsonl",
        rate_limit_rpm=5,
        max_prompt_chars=256,
        allow_localhost_mcp=True,
    )
    app = create_sidecar_app(
        cfg,
        mock_mode=True,
        asset_registry=AssetRegistry(asset_ids=frozenset({"CHILLER-02"})),
        initial_tools=_sample_tools(),
    )
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.headers["x-frame-options"] == "DENY"
    assert h.headers["x-content-type-options"] == "nosniff"

    # Dynamic GBNF grammar endpoint returns registered-asset bound grammar
    r_gbnf = client.get("/v1/tools/get_health/gbnf")
    assert r_gbnf.status_code == 200
    assert "CHILLER-02" in r_gbnf.json()["gbnf"]

    # SSRF cloud metadata blocked with 400
    assert client.post("/v1/mcp/servers", json={"name": "bad", "url": "http://169.254.169.254/latest/meta-data/"}).status_code == 400

    # Mocked MCP discovery registers & disconnects cleanly
    monkeypatch.setattr(
        MCPHttpClient,
        "list_tools",
        lambda self: [ToolDefinition(name="sensor_read", description="Read sensor", source="bms", is_read_only=True, risk_class="READ")],
    )
    assert client.post("/v1/mcp/servers", json={"name": "bms", "url": "http://127.0.0.1:9001/mcp"}).status_code == 200
    assert client.delete("/v1/mcp/servers/bms").status_code == 200

    # Oversized prompt rejected with 413
    assert client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "A" * 300}]}).status_code == 413

    # 6th /v1/ call trips 429 rate limit
    r_rl = client.get("/v1/telemetry")
    assert r_rl.status_code == 429
