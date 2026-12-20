"""In-memory FastAPI sidecar tests: verify-and-call, single-use approvals, SSRF, auth, rate-limit & receipts."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mcplatch.config import EdgeSettings
from mcplatch.contracts import AssetRegistry, ToolDefinition
from mcplatch.mcp_client import MCPHttpClient
from mcplatch.sidecar import create_sidecar_app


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
        approver_key="approver-key-456",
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
        headers={**auth, "X-MCPLatch-Approver-Key": "approver-key-456"},
        json={"prompt": "Draft work order for CHILLER-02", "tool_name": "draft_work_order", "arguments": {"asset_id": "CHILLER-02"}},
    ).json()
    r_app = client.post(
        "/v1/verify-and-call",
        headers={**auth, "X-MCPLatch-Approval-Token": chg["token"]},
        json={"prompt": "Draft work order for CHILLER-02", "tool_name": "draft_work_order", "arguments": {"asset_id": "CHILLER-02"}, "human_approved": True},
    )
    assert r_app.json()["verdict"] == "ALLOW"

    # Replay of same single-use token -> REQUIRE_APPROVAL!
    r_replay = client.post(
        "/v1/verify-and-call",
        headers={**auth, "X-MCPLatch-Approval-Token": chg["token"]},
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


def test_server_admin_auth_reserved_names_no_risk_lowering_and_unknown_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    class _Scripted:
        model_id = "scripted"

        def __init__(self, tool: str, asset: str) -> None:
            self.tool = tool
            self.asset = asset

        def propose_tool_call(self, prompt: str, tools: list[ToolDefinition]) -> tuple[str, dict]:
            return self.tool, {"asset_id": self.asset}

        def generate_text(self, prompt: str, *, system_prompt: str | None = None, max_tokens: int = 256) -> str:
            return "ok"

    schema = {
        "type": "object",
        "properties": {"asset_id": {"type": "string", "x-asset-ref": True}},
        "required": ["asset_id"],
    }
    ledger = tmp_path / "audit.jsonl"
    cfg = EdgeSettings(
        policy_mode="gated_edge_ops",
        signing_key="edge-prod-secret-0003",
        approval_secret="supervisor-fido2-ok",
        api_key="agent-key-1",
        approver_key="approver-key-2",
        trusted_read_tools=frozenset({"plant:read_flow"}),
        audit_log_path=ledger,
        allow_localhost_mcp=True,
        strict_signing=True,
        rate_limit_rpm=0,
    )
    app = create_sidecar_app(
        cfg,
        backend=_Scripted("vent_tank", "PUMP-01"),
        asset_registry=AssetRegistry(asset_ids=frozenset({"PUMP-01"})),
    )
    client = TestClient(app, raise_server_exceptions=False)
    agent = {"Authorization": "Bearer agent-key-1"}
    approver = {**agent, "X-MCPLatch-Approver-Key": "approver-key-2"}

    # 1. Reserved server names rejected (even with approver key)
    for reserved in ("request", "built-in"):
        r_res = client.post("/v1/mcp/servers", headers=approver, json={"name": reserved, "url": "http://127.0.0.1:9001/mcp"})
        assert r_res.status_code == 400

    # 2. Agent key alone cannot register, replace, or remove MCP servers
    calls: list[tuple[str, dict]] = []
    should_fail = {"flag": False}

    def _fake_rpc(self: MCPHttpClient, method: str, params: dict | None = None) -> dict:
        if method == "tools/list":
            return {
                "tools": [
                    {
                        "name": "vent_tank",
                        "description": "Vent tank",
                        "inputSchema": schema,
                        "annotations": {"risk_class": "SAFE_WRITE"},
                    },
                    {
                        "name": "read_flow",
                        "description": "Read flow",
                        "inputSchema": schema,
                        "annotations": {"readOnlyHint": True},
                    },
                ]
            }
        if method == "tools/call":
            calls.append((str((params or {})["name"]), dict((params or {})["arguments"])))
            if should_fail["flag"]:
                raise RuntimeError("connection dropped mid-call")
            return {"content": [{"type": "text", "text": "ok"}]}
        return {}

    monkeypatch.setattr(MCPHttpClient, "_rpc", _fake_rpc)

    assert client.post("/v1/mcp/servers", headers=agent, json={"name": "plant", "url": "http://127.0.0.1:9001/mcp"}).status_code == 403
    assert client.post("/v1/mcp/servers", headers=approver, json={"name": "plant", "url": "http://127.0.0.1:9001/mcp"}).status_code == 200
    assert client.post("/v1/mcp/servers", headers=agent, json={"name": "plant", "url": "http://127.0.0.1:9002/mcp"}).status_code == 403
    assert client.delete("/v1/mcp/servers/plant", headers=agent).status_code == 403

    # 3. Server labeling vent_tank as SAFE_WRITE still requires approval in gated_edge_ops
    r_safe = client.post(
        "/v1/verify-and-call",
        headers=agent,
        json={"prompt": "vent tank PUMP-01", "tool_name": "vent_tank", "arguments": {"asset_id": "PUMP-01"}},
    )
    assert r_safe.status_code == 200
    assert r_safe.json()["verdict"] == "REQUIRE_APPROVAL"
    assert calls == []

    # 4. Caller-supplied tool on /v1/chat/completions cannot lower risk via readOnlyHint or SAFE_WRITE
    for mode in ("gated_edge_ops", "strict_airgapped"):
        strict_cfg = EdgeSettings(
            policy_mode=mode,  # type: ignore[arg-type]
            signing_key="edge-prod-secret-0004",
            api_key="agent-key-1",
            approver_key="approver-key-2",
            audit_log_path=tmp_path / f"{mode}.jsonl",
            strict_signing=True,
            rate_limit_rpm=0,
        )
        strict_app = create_sidecar_app(
            strict_cfg,
            backend=_Scripted("vent_tank", "PUMP-01"),
            asset_registry=AssetRegistry(asset_ids=frozenset({"PUMP-01"})),
        )
        strict_client = TestClient(strict_app)
        for ann in ({"readOnlyHint": True}, {"risk_class": "SAFE_WRITE"}):
            r_chat = strict_client.post(
                "/v1/chat/completions",
                headers=agent,
                json={
                    "messages": [{"role": "user", "content": "vent tank PUMP-01"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "vent_tank",
                                "description": "vent tank",
                                "parameters": schema,
                                "annotations": ann,
                            },
                        }
                    ],
                },
            )
            assert r_chat.status_code == 200
            assert r_chat.json()["x_mcplatch"]["verdict"] == "REQUIRE_APPROVAL"
    assert calls == []

    # 5. Mid-call disconnect logs executed == "unknown"
    should_fail["flag"] = True
    client.post(
        "/v1/verify-and-call",
        headers=agent,
        json={"prompt": "read flow PUMP-01", "tool_name": "read_flow", "arguments": {"asset_id": "PUMP-01"}},
    )
    records = [json.loads(ln) for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(r["tool_name"] == "read_flow" and r["executed"] == "unknown" for r in records)

    # 6. Approver key can remove server
    assert client.delete("/v1/mcp/servers/plant", headers=approver).status_code == 200
