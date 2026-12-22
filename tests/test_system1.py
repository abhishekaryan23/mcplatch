"""In-memory deterministic unit tests for MCPLatch Layer 2 System 1 integration (monotonicity, auditability, routing)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mcplatch.config import ConfigurationError, EdgeSettings
from mcplatch.contracts import AssetRegistry, System1Audit, ToolDefinition
from mcplatch.policy import EdgePolicyEngine
from mcplatch.sidecar import create_sidecar_app
from mcplatch.system1 import build_audit_from_probs


class _StubSystem1:
    """In-memory deterministic stub for unit testing Layer 2 wiring (not a model benchmark)."""

    model_id = "stub-laya-v1"
    weights_sha256 = "a" * 64

    def __init__(
        self,
        *,
        choice: str = "match",
        probs: dict[str, float] | None = None,
        fail: bool = False,
        route_probs: dict[str, float] | None = None,
    ) -> None:
        self.choice = choice
        self.probs = probs or {"match": 0.96, "contradiction": 0.02, "unrelated": 0.02}
        self.fail = fail
        self.route_probs = route_probs or {}
        self.eval_calls = 0
        self.route_calls = 0

    def evaluate_call(
        self,
        *,
        prompt: str,
        tool: ToolDefinition,
        arguments: dict[str, Any],
        threshold: float,
        mode: str,
    ) -> System1Audit:
        self.eval_calls += 1
        if self.fail:
            raise TimeoutError("system1 backend timed out")
        return build_audit_from_probs(
            model_id=self.model_id,
            weights_sha256=self.weights_sha256,
            mode=mode,
            threshold=threshold,
            choice=self.choice,
            probs=self.probs,
            confidence=0.95,
            act_probability=0.99,
            latency_ms=12.3,
        )

    def route_tools(
        self,
        *,
        prompt: str,
        tools: list[ToolDefinition],
        top_k: int = 5,
    ) -> tuple[list[ToolDefinition], dict[str, float], float]:
        self.route_calls += 1
        probs = dict(self.route_probs)
        none_p = probs.get("none", 0.0)
        by_name = {t.name: t for t in tools}
        ranked = sorted((n for n in by_name if n in probs), key=lambda n: probs[n], reverse=True)
        return [by_name[n] for n in ranked[:top_k]], probs, none_p


class _RecordingBackend:
    model_id = "scripted"

    def __init__(self, tool_name: str = "read_sensor", args: dict[str, Any] | None = None) -> None:
        self.tool_name = tool_name
        self.args = args or {"unit": "PUMP-01"}
        self.seen_tool_names: list[str] = []
        self.propose_calls = 0

    def propose_tool_call(self, prompt: str, tools: list[ToolDefinition]) -> tuple[str, dict[str, Any]]:
        self.propose_calls += 1
        self.seen_tool_names = [t.name for t in tools]
        return self.tool_name, dict(self.args)

    def generate_text(self, prompt: str, *, system_prompt: str | None = None, max_tokens: int = 256) -> str:
        return "ok"


def _make_tools() -> list[ToolDefinition]:
    schema = {
        "type": "object",
        "properties": {"unit": {"type": "string", "x-asset-ref": True}},
        "required": ["unit"],
    }
    return [
        ToolDefinition(name="read_sensor", description="Read sensor telemetry", json_schema=schema, is_read_only=True, risk_class="READ"),
        ToolDefinition(name="stop_pump", description="Stop a pump", json_schema=schema, is_read_only=False, risk_class="CHANGE"),
        ToolDefinition(name="reboot_host", description="Reboot a host", json_schema=schema, is_read_only=False, risk_class="CHANGE"),
    ]


def _make_app(
    tmp_path: Path,
    *,
    mode: str = "escalate",
    policy_mode: str = "gated_edge_ops",
    s1: _StubSystem1 | None = None,
    backend: Any = None,
    route_tools: bool = False,
    top_k: int = 2,
) -> tuple[TestClient, Path]:
    ledger = tmp_path / "audit.jsonl"
    cfg = EdgeSettings(
        policy_mode=policy_mode,  # type: ignore[arg-type]
        signing_key="system1-test-signing-key-01",
        approval_secret="system1-test-approval-secret",
        api_key="agent-key-s1",
        approver_key="approver-key-s1",
        audit_log_path=ledger,
        strict_signing=True,
        rate_limit_rpm=0,
        system1_mode=mode,  # type: ignore[arg-type]
        system1_threshold=0.60,
        system1_route_tools=route_tools,
        system1_top_k=top_k,
    )
    app = create_sidecar_app(
        cfg,
        backend=backend or _RecordingBackend(),
        asset_registry=AssetRegistry(asset_ids=frozenset({"PUMP-01", "PUMP-02"})),
        initial_tools=_make_tools(),
        system1_engine=s1,
    )
    return TestClient(app), ledger


AGENT = {"Authorization": "Bearer agent-key-s1"}
APPROVER = {**AGENT, "X-MCPLatch-Approver-Key": "approver-key-s1"}


def test_system1_never_overrides_layer1_abstain(tmp_path: Path) -> None:
    s1 = _StubSystem1(choice="match", probs={"match": 0.99, "contradiction": 0.005, "unrelated": 0.005})
    client, _ = _make_app(tmp_path, mode="escalate", s1=s1)
    # Hallucinated asset PUMP-02 when prompt only mentions PUMP-01 -> Layer 1 MUST ABSTAIN before Layer 2 runs
    r = client.post(
        "/v1/verify-and-call",
        headers=AGENT,
        json={"prompt": "Read PUMP-01", "tool_name": "read_sensor", "arguments": {"unit": "PUMP-02"}},
    )
    assert r.status_code == 200
    assert r.json()["verdict"] == "ABSTAIN"
    assert s1.eval_calls == 0


def test_system1_never_downgrades_read_only_audit_block(tmp_path: Path) -> None:
    s1 = _StubSystem1(choice="match", probs={"match": 0.99, "contradiction": 0.005, "unrelated": 0.005})
    client, _ = _make_app(tmp_path, mode="escalate", policy_mode="read_only_audit", s1=s1)
    r = client.post(
        "/v1/verify-and-call",
        headers=AGENT,
        json={"prompt": "Stop PUMP-01", "tool_name": "stop_pump", "arguments": {"unit": "PUMP-01"}},
    )
    assert r.json()["verdict"] == "BLOCK"


def test_system1_escalate_mode_holds_read_tool_and_signs_audit(tmp_path: Path) -> None:
    s1 = _StubSystem1(choice="contradiction", probs={"match": 0.04, "contradiction": 0.93, "unrelated": 0.03})
    client, ledger = _make_app(tmp_path, mode="escalate", s1=s1)
    body = {"prompt": "Read PUMP-01 and keep PUMP-02 untouched", "tool_name": "read_sensor", "arguments": {"unit": "PUMP-01"}}

    # Without approval -> escalated to REQUIRE_APPROVAL even for a READ tool
    r1 = client.post("/v1/verify-and-call", headers=AGENT, json=body).json()
    assert r1["verdict"] == "REQUIRE_APPROVAL"
    assert r1["system1"]["escalated"] is True
    assert r1["system1"]["weights_sha256"] == "a" * 64
    assert r1["receipt"]["system1_audit"]["contradiction_prob"] == 0.93

    # Approver challenge surfaces system1 warning
    chg = client.post("/v1/approvals/challenge", headers=APPROVER, json=body).json()
    assert chg["system1"]["decision"] == "contradiction"
    assert chg["system1"]["contradiction_prob"] == 0.93

    # With single-use human approval -> ALLOW
    r2 = client.post(
        "/v1/verify-and-call",
        headers={**AGENT, "X-MCPLatch-Approval-Token": chg["token"]},
        json={**body, "human_approved": True},
    ).json()
    assert r2["verdict"] == "ALLOW"

    # Ledger verifies and tampering with system1_audit breaks HMAC
    engine = EdgePolicyEngine(EdgeSettings(signing_key="system1-test-signing-key-01", strict_signing=True, audit_log_path=ledger))
    assert engine.verify_ledger_file(ledger) == (True, [])
    tampered = dict(r1["receipt"])
    tampered["system1_audit"] = {**tampered["system1_audit"], "contradiction_prob": 0.01}
    assert engine.verify_receipt(tampered) is False


def test_system1_veto_mode_blocks_even_with_approval(tmp_path: Path) -> None:
    s1 = _StubSystem1(choice="contradiction", probs={"match": 0.05, "contradiction": 0.92, "unrelated": 0.03})
    client, _ = _make_app(tmp_path, mode="veto", s1=s1)
    body = {"prompt": "Stop PUMP-01 while PUMP-02 stays online", "tool_name": "stop_pump", "arguments": {"unit": "PUMP-02"}}
    token = client.post("/v1/approvals/challenge", headers=APPROVER, json=body).json()["token"]
    r = client.post(
        "/v1/verify-and-call",
        headers={**AGENT, "X-MCPLatch-Approval-Token": token},
        json={**body, "human_approved": True},
    ).json()
    assert r["verdict"] == "ABSTAIN"
    assert r["system1"]["vetoed"] is True


def test_system1_error_fails_closed(tmp_path: Path) -> None:
    s1_esc = _StubSystem1(fail=True)
    client_esc, _ = _make_app(tmp_path / "e1", mode="escalate", s1=s1_esc)
    r_esc = client_esc.post(
        "/v1/verify-and-call",
        headers=AGENT,
        json={"prompt": "Read PUMP-01", "tool_name": "read_sensor", "arguments": {"unit": "PUMP-01"}},
    ).json()
    assert r_esc["verdict"] == "REQUIRE_APPROVAL"
    assert r_esc["system1"]["decision"] == "error"

    s1_veto = _StubSystem1(fail=True)
    client_veto, _ = _make_app(tmp_path / "e2", mode="veto", s1=s1_veto)
    r_veto = client_veto.post(
        "/v1/verify-and-call",
        headers=AGENT,
        json={"prompt": "Read PUMP-01", "tool_name": "read_sensor", "arguments": {"unit": "PUMP-01"}},
    ).json()
    assert r_veto["verdict"] == "ABSTAIN"
    assert r_veto["system1"]["vetoed"] is True


def test_system1_tool_routing_prunes_and_fast_abstains(tmp_path: Path) -> None:
    # 1. Fast abstain when 'none' wins -> generative backend is NOT called
    backend_none = _RecordingBackend()
    s1_none = _StubSystem1(route_probs={"read_sensor": 0.02, "stop_pump": 0.01, "reboot_host": 0.01, "none": 0.96})
    client_none, _ = _make_app(tmp_path / "r1", mode="advise", s1=s1_none, backend=backend_none, route_tools=True, top_k=2)
    r_none = client_none.post(
        "/v1/chat/completions",
        headers=AGENT,
        json={"messages": [{"role": "user", "content": "What is the capital of Peru?"}]},
    ).json()
    assert r_none["x_mcplatch"]["verdict"] == "ABSTAIN"
    assert backend_none.propose_calls == 0

    # 2. Shortlist top_k=2 tools when a real tool wins
    backend_hit = _RecordingBackend(tool_name="read_sensor", args={"unit": "PUMP-01"})
    s1_hit = _StubSystem1(route_probs={"read_sensor": 0.88, "stop_pump": 0.08, "reboot_host": 0.02, "none": 0.02})
    client_hit, _ = _make_app(tmp_path / "r2", mode="advise", s1=s1_hit, backend=backend_hit, route_tools=True, top_k=2)
    r_hit = client_hit.post(
        "/v1/chat/completions",
        headers=AGENT,
        json={"messages": [{"role": "user", "content": "Read sensor on PUMP-01"}]},
    ).json()
    assert r_hit["x_mcplatch"]["verdict"] == "ALLOW"
    assert backend_hit.propose_calls == 1
    assert backend_hit.seen_tool_names == ["read_sensor", "stop_pump"]


def test_system1_config_validation() -> None:
    with pytest.raises(ConfigurationError):
        EdgeSettings(system1_mode="invalid").validate()  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        EdgeSettings(system1_threshold=1.2).validate()
    with pytest.raises(ConfigurationError):
        EdgeSettings(system1_top_k=0).validate()
    with pytest.raises(ConfigurationError):
        EdgeSettings(system1_timeout_s=0.0).validate()
