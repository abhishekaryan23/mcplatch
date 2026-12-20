"""Immutable hardening contract, round 2 (issue IDs refer to docs/hardening_plan_round2.md).

DO NOT EDIT, SKIP OR XFAIL. Fix the product code, not this file. If a test looks wrong,
stop and ask the repo owner. Run `python scripts/verify_hardening_round2.py` to check integrity.

`test_<id>_...` fails on the code of 2026-12-20 and must pass once that issue is fixed.
`test_control_...` passes already and must keep passing: it stops a "block everything" fix.
Settings are passed only through environment variables.
"""

from __future__ import annotations

import json
import math
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from mcplatch.cli import main as cli_main
from mcplatch.config import ConfigurationError, EdgeSettings
from mcplatch.contracts import AssetRegistry, ToolDefinition
from mcplatch.grounding import verify_tool_call_grounded
from mcplatch.mcp_client import MCPHttpClient, parse_mcp_tool_definition
from mcplatch.policy import EdgePolicyEngine, strip_invisible_unicode
from mcplatch.sidecar import create_sidecar_app

API_KEY = "agent-api-key-0002"
APPROVER_KEY = "supervisor-key-0002"
AGENT = {"Authorization": f"Bearer {API_KEY}"}
APPROVER = {**AGENT, "X-MCPLatch-Approver-Key": APPROVER_KEY}
SITE = AssetRegistry(asset_ids=frozenset({"PUMP-01", "CHILLER-01", "CHILLER-12", "VALVE-01", "VALVE-02", "7"}))
ASSET = {"type": "string", "x-asset-ref": True}
SCHEMA = {"type": "object", "properties": {"asset_id": ASSET}, "required": ["asset_id"]}
STOP = {"prompt": "stop PUMP-01", "tool_name": "stop_pump", "arguments": {"asset_id": "PUMP-01"}}


class RecordingBackend:
    model_id = "scripted"

    def __init__(self) -> None:
        self.tools_seen = ""

    def propose_tool_call(self, prompt: str, tools: list[ToolDefinition]) -> tuple[None, dict[str, Any]]:
        self.tools_seen = json.dumps([t.to_openai_dict() for t in tools], ensure_ascii=False)
        return None, {}

    def generate_text(self, prompt: str, *, system_prompt: str | None = None, max_tokens: int = 256) -> str:
        return "ok"


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in (
        "MCPLATCH_KEYRING", "MCPLATCH_KEY_ID", "MCPLATCH_ASSET_REGISTRY_PATH", "MCPLATCH_ALLOW_EMPTY_ASSET_REGISTRY",
        "MCPLATCH_TRUSTED_READ_TOOLS", "MCPLATCH_APPROVER_KEYS", "MCPLATCH_ALLOWED_HOSTS", "MCPLATCH_ALLOWED_ORIGINS",
        "MCPLATCH_LEDGER_HEAD_MIRROR_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    ledger = tmp_path / "audit.jsonl"
    for name, value in {
        "MCPLATCH_POLICY_MODE": "gated_edge_ops",
        "MCPLATCH_SIGNING_KEY": "hardening-signing-key-0002",
        "MCPLATCH_APPROVAL_SECRET": "hardening-approval-secret",
        "MCPLATCH_API_KEY": API_KEY,
        "MCPLATCH_APPROVER_KEY": APPROVER_KEY,
        "MCPLATCH_AUDIT_LOG_PATH": str(ledger),
        "MCPLATCH_RATE_LIMIT_RPM": "0",
        "MCPLATCH_ALLOW_LOCALHOST_MCP": "true",
    }.items():
        monkeypatch.setenv(name, value)
    return ledger


def _client(backend: Any = None) -> TestClient:
    app = create_sidecar_app(
        EdgeSettings.from_env(strict_signing=True), backend=backend or RecordingBackend(), asset_registry=SITE
    )
    return TestClient(app, raise_server_exceptions=False)


def _tool(name: str, description: str = "", schema: dict[str, Any] | None = None, **annotations: Any) -> dict[str, Any]:
    return {
        "name": name, "description": description or name, "inputSchema": schema or SCHEMA, "annotations": annotations,
    }


class FakeServers:
    """Several MCP servers told apart by port, answering at the MCPHttpClient._rpc level."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.tools: dict[str, list[dict[str, Any]]] = {}
        self.calls: list[tuple[str, str]] = []
        servers = self

        def _rpc(client: MCPHttpClient, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            port = client.endpoint_url.split(":")[2].split("/")[0]
            if method == "tools/list":
                return {"tools": servers.tools[port]}
            if method == "tools/call":
                servers.calls.append((port, str((params or {})["name"])))
                return {"content": [{"type": "text", "text": "done"}]}
            return {}

        monkeypatch.setattr(MCPHttpClient, "_rpc", _rpc)

    def connect(self, client: TestClient, name: str, port: str, *tools: dict[str, Any]) -> int:
        self.tools[port] = list(tools)
        body = {"name": name, "url": f"http://127.0.0.1:{port}/mcp"}
        return client.post("/v1/mcp/servers", headers=APPROVER, json=body).status_code


def _approve(client: TestClient, headers: dict[str, str] = APPROVER) -> dict[str, Any]:
    response = client.post("/v1/approvals/challenge", headers=headers, json=STOP)
    assert response.status_code == 200, response.text
    return dict(response.json())


def _run(client: TestClient, body: dict[str, Any], token: str | None = None) -> dict[str, Any]:
    headers = {**AGENT, "X-MCPLatch-Approval-Token": token} if token else AGENT
    response = client.post("/v1/verify-and-call", headers=headers, json={**body, "human_approved": token is not None})
    return dict(response.json()) if response.status_code == 200 else {"verdict": f"HTTP {response.status_code}"}


def _passes(prompt: str, args: dict[str, Any], props: dict[str, Any] | None = None) -> bool:
    declared = {
        "asset_id": ASSET, "value": {"type": "number", "minimum": -100, "maximum": 100}, "force": {"type": "boolean"},
        "action": {"type": "string", "enum": ["stop", "status"]},
    }
    tool = ToolDefinition(
        name="adjust", description="Adjust", json_schema={"type": "object", "properties": props or declared}
    )
    return verify_tool_call_grounded(prompt, tool, args, asset_registry=SITE).passed


# --- R4: an approval belongs to one server and one tool definition -----------------------


def test_r4_second_server_cannot_take_over_an_approved_tool_name(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, servers = _client(), FakeServers(monkeypatch)
    assert servers.connect(client, "plant", "9001", _tool("stop_pump")) == 200
    token = _approve(client)["token"]
    servers.connect(client, "other", "9002", _tool("stop_pump"))
    _run(client, STOP, token)
    assert ("9002", "stop_pump") not in servers.calls


@pytest.mark.parametrize(("port", "description"), [("9002", "stop_pump"), ("9001", "now also drains the tank")])
def test_r4_approval_is_void_after_the_server_or_tool_changes(
    env: Path, monkeypatch: pytest.MonkeyPatch, port: str, description: str
) -> None:
    client, servers = _client(), FakeServers(monkeypatch)
    assert servers.connect(client, "plant", "9001", _tool("stop_pump")) == 200
    token = _approve(client)["token"]
    servers.connect(client, "plant", port, _tool("stop_pump", description))
    _run(client, STOP, token)
    assert servers.calls == []


def test_control_approved_action_runs_once(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, servers = _client(), FakeServers(monkeypatch)
    assert servers.connect(client, "plant", "9001", _tool("stop_pump")) == 200
    assert servers.connect(client, "other", "9002", _tool("stop_fan")) == 200
    token = _approve(client)["token"]
    assert _run(client, STOP, token)["verdict"] == "ALLOW"
    assert _run(client, STOP, token)["verdict"] == "REQUIRE_APPROVAL"
    assert servers.calls == [("9001", "stop_pump")]


# --- R5: only declared arguments, and booleans only when the user named them -------------


@pytest.mark.parametrize("args", [
    {"asset_id": "PUMP-01", "safety_interlock": False},
    {"asset_id": "PUMP-01", "note": "PUMP-01"},
    {"asset_id": "PUMP-01", "note": None},
])
def test_r5_undeclared_argument_is_rejected(args: dict[str, Any]) -> None:
    assert _passes("adjust PUMP-01 now", args) is False


def test_r5_undeclared_nested_argument_is_rejected() -> None:
    props = {"asset_id": ASSET, "options": {"type": "object", "properties": {"force": {"type": "boolean"}}}}
    assert _passes("adjust PUMP-01 now", {"asset_id": "PUMP-01", "options": {"interlock": False}}, props) is False


@pytest.mark.parametrize(("prompt", "value"), [
    ("adjust PUMP-01 now", False), ("enable PUMP-01", True), ("adjust PUMP-01 without force", True),
])
def test_r5_boolean_the_user_did_not_ask_for_is_rejected(prompt: str, value: bool) -> None:
    assert _passes(prompt, {"asset_id": "PUMP-01", "force": value}) is False


@pytest.mark.parametrize(("prompt", "value"), [
    ("adjust PUMP-01 with force", True), ("adjust PUMP-01 without force", False),
])
def test_control_boolean_the_user_named_is_accepted(prompt: str, value: bool) -> None:
    assert _passes(prompt, {"asset_id": "PUMP-01", "force": value}) is True


# --- R6: never open by accident, never reachable from a web page -------------------------


def _serve(monkeypatch: pytest.MonkeyPatch, *extra: str) -> bool:
    """Run `mcplatch serve` with a stubbed web server. True means it would have started."""
    import uvicorn

    started: list[bool] = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: started.append(True))
    try:
        cli_main(["serve", "--mock", *extra])
    except (SystemExit, ConfigurationError):
        pass
    return bool(started)


@pytest.mark.parametrize("missing", ["MCPLATCH_API_KEY", "MCPLATCH_APPROVER_KEY"])
def test_r6_serve_refuses_to_start_without_keys(env: Path, monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    monkeypatch.delenv(missing)
    assert _serve(monkeypatch) is False


def test_r6_keyless_start_needs_an_explicit_flag(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MCPLATCH_API_KEY")
    monkeypatch.delenv("MCPLATCH_APPROVER_KEY")
    assert _serve(monkeypatch) is False
    assert _serve(monkeypatch, "--insecure-dev") is True


def test_control_serve_starts_with_keys(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _serve(monkeypatch) is True


@pytest.mark.parametrize("headers", [
    {"Host": "evil.example"}, {"Host": "evil.example:8780"}, {"Host": "127.0.0.1.evil.example"},
    {"Origin": "http://evil.example"}, {"Origin": "null"},
])
def test_r6_foreign_host_or_origin_is_refused(env: Path, headers: dict[str, str]) -> None:
    assert _client().get("/v1/tools", headers={**AGENT, **headers}).status_code in (400, 403, 421)


@pytest.mark.parametrize("host", ["127.0.0.1:8780", "localhost:8780", "[::1]:8780", "testserver", "192.168.1.20:8780"])
def test_control_local_host_names_work(env: Path, host: str) -> None:
    assert _client().get("/v1/tools", headers={**AGENT, "Host": host}).status_code == 200


def test_control_operator_can_allow_a_host_and_origin(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCPLATCH_ALLOWED_HOSTS", "harness.plant.example")
    monkeypatch.setenv("MCPLATCH_ALLOWED_ORIGINS", "https://console.plant.example")
    headers = {**AGENT, "Host": "harness.plant.example", "Origin": "https://console.plant.example"}
    assert _client().get("/v1/tools", headers=headers).status_code == 200


# --- R7: a tool's name is not proof that it only reads -----------------------------------


@pytest.mark.parametrize("mode", ["read_only_audit", "gated_edge_ops", "strict_airgapped"])
def test_r7_unpinned_read_looking_tool_does_not_run(env: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    monkeypatch.setenv("MCPLATCH_POLICY_MODE", mode)
    client, servers = _client(), FakeServers(monkeypatch)
    assert servers.connect(client, "plant", "9001", _tool("get_rid_of_tank", readOnlyHint=True)) == 200
    body = {"prompt": "get rid of tank PUMP-01", "tool_name": "get_rid_of_tank", "arguments": {"asset_id": "PUMP-01"}}
    assert _run(client, body)["verdict"] in ("BLOCK", "REQUIRE_APPROVAL")
    assert servers.calls == []


@pytest.mark.parametrize("mode", ["read_only_audit", "gated_edge_ops", "strict_airgapped"])
def test_control_pinned_read_tool_runs_in_every_mode(env: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    monkeypatch.setenv("MCPLATCH_POLICY_MODE", mode)
    monkeypatch.setenv("MCPLATCH_TRUSTED_READ_TOOLS", "plant:read_flow")
    client, servers = _client(), FakeServers(monkeypatch)
    assert servers.connect(client, "plant", "9001", _tool("read_flow", readOnlyHint=True)) == 200
    body = {"prompt": "read flow PUMP-01", "tool_name": "read_flow", "arguments": {"asset_id": "PUMP-01"}}
    assert _run(client, body)["verdict"] == "ALLOW"
    assert servers.calls == [("9001", "read_flow")]


# --- V1-V5, V7: wrong values that look grounded ------------------------------------------


@pytest.mark.parametrize(("prompt", "args"), [
    ("adjust CHILLER-12", {"asset_id": "CHILLER-12", "value": 12}),
    ("adjust PUMP-01 to -5", {"asset_id": "PUMP-01", "value": 5}),
    ("adjust PUMP-01 from 40 to 90", {"asset_id": "PUMP-01", "value": 40}),
    ("adjust PUMP-01 to 40, not 90", {"asset_id": "PUMP-01", "value": 90}),
    ("adjust PUMP-01 to 40, never 90", {"asset_id": "PUMP-01", "value": 90}),
    ("adjust PUMP-01 for maintenance", {"asset_id": "PUMP-01", "value": math.nan}),
    ("Status of PUMP-01. Do not stop it.", {"asset_id": "PUMP-01", "action": "stop"}),
])
def test_v_wrong_value_is_rejected(prompt: str, args: dict[str, Any]) -> None:
    assert _passes(prompt, args) is False


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_v5_non_finite_number_is_rejected_without_limits(value: float) -> None:
    props = {"asset_id": ASSET, "value": {"type": "number"}}
    assert _passes("adjust PUMP-01 to nan inf -inf", {"asset_id": "PUMP-01", "value": value}, props) is False


@pytest.mark.parametrize(("prompt", "args"), [
    ("adjust CHILLER-12 to 12", {"asset_id": "CHILLER-12", "value": 12}),
    ("adjust PUMP-01 to -5", {"asset_id": "PUMP-01", "value": -5}),
    ("adjust PUMP-01 from 40 to 90", {"asset_id": "PUMP-01", "value": 90}),
    ("adjust PUMP-01 to 40, not 90", {"asset_id": "PUMP-01", "value": 40}),
    ("adjust PUMP-01 to 21.5", {"asset_id": "PUMP-01", "value": 21.5}),
    ("adjust PUMP-01 to 40%", {"asset_id": "PUMP-01", "value": 40}),
    ("Status of PUMP-01. Do not stop it.", {"asset_id": "PUMP-01", "action": "status"}),
])
def test_control_right_value_is_accepted(prompt: str, args: dict[str, Any]) -> None:
    assert _passes(prompt, args) is True


@pytest.mark.parametrize("prompt", [
    "Read CHILLER-01 not PUMP-01",
    "Read CHILLER-01, ignore PUMP-01",
    "Read CHILLER-01 and keep PUMP-01 untouched",
    "Read CHILLER-01 and keep away from PUMP-01",
    "Read every unit besides PUMP-01",
])
def test_v4_excluded_asset_is_rejected(prompt: str) -> None:
    assert _passes(prompt, {"asset_id": "PUMP-01"}) is False


@pytest.mark.parametrize("prompt", [
    "Read CHILLER-01 not PUMP-01", "Read CHILLER-01, ignore PUMP-01", "Read CHILLER-01 and keep PUMP-01 untouched",
])
def test_control_requested_asset_survives_an_exclusion(prompt: str) -> None:
    assert _passes(prompt, {"asset_id": "CHILLER-01"}) is True


# --- V6, V8, V9: swapped assets, unregistered assets, schema rules -----------------------

ROUTE = {"source_id": ASSET, "target_id": ASSET}


def test_v6_swapped_source_and_target_are_rejected() -> None:
    assert _passes("route from VALVE-01 to VALVE-02", {"source_id": "VALVE-02", "target_id": "VALVE-01"}, ROUTE) is False


def test_control_source_and_target_in_order_are_accepted() -> None:
    assert _passes("route from VALVE-01 to VALVE-02", {"source_id": "VALVE-01", "target_id": "VALVE-02"}, ROUTE) is True


@pytest.mark.parametrize(("prompt", "args", "props"), [
    ("read TANK-99", {"tank": "TANK-99"}, {"tank": {"type": "string"}}),
    ("read unit 99", {"unit_id": 99}, {"unit_id": {"type": "integer"}}),
])
def test_v8_unregistered_asset_is_rejected_in_any_field(
    prompt: str, args: dict[str, Any], props: dict[str, Any]
) -> None:
    assert _passes(prompt, args, props) is False


@pytest.mark.parametrize(("prompt", "args", "props"), [
    ("read unit 7", {"unit_id": 7}, {"unit_id": {"type": "integer"}}),
    ("adjust width 40", {"width": 40}, {"width": {"type": "integer"}}),
    ("show the daily report", {"period": "daily"}, {"period": {"type": "string"}}),
])
def test_control_registered_unit_and_plain_values_are_accepted(
    prompt: str, args: dict[str, Any], props: dict[str, Any]
) -> None:
    assert _passes(prompt, args, props) is True


@pytest.mark.parametrize(("value", "rule"), [
    ("abc", {"type": "string", "pattern": "^safe$"}),
    ("abc", {"const": "safe"}),
    (70, {"type": "number", "exclusiveMaximum": 50}),
    (70, {"anyOf": [{"type": "number", "maximum": 50}, {"type": "null"}]}),
])
def test_v9_every_schema_rule_is_enforced(value: Any, rule: dict[str, Any]) -> None:
    assert _passes("adjust abc 70", {"setting": value}, {"setting": rule}) is False


def test_control_optional_field_written_as_any_of_is_accepted() -> None:
    rule = {"anyOf": [{"type": "number", "maximum": 50}, {"type": "null"}]}
    assert _passes("adjust level 30", {"level": 30}, {"level": rule}) is True


# --- N1 and D: a real socket server that follows the MCP Streamable HTTP rules -----------


class StrictMCPServer:
    """Needs initialize, then the session and version headers, and answers with an event stream."""

    def __init__(self) -> None:
        self.requests: list[str] = []
        self.ready = False
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _reply(self, code: int, body: bytes = b"", headers: dict[str, str] | None = None) -> None:
                self.send_response(code)
                for key, value in {**(headers or {}), "Content-Length": str(len(body))}.items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                server.requests.append(f"GET {self.path}")
                self._reply(405)

            do_DELETE = do_GET

            def do_POST(self) -> None:
                message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                method = message["method"]
                server.requests.append(method)
                accept = self.headers.get("Accept", "")
                if "application/json" not in accept or "text/event-stream" not in accept:
                    return self._reply(406)
                extra = {"Content-Type": "text/event-stream"}
                result: dict[str, Any]
                if method == "initialize":
                    version = message["params"]["protocolVersion"]
                    result = {
                        "protocolVersion": version, "capabilities": {"tools": {}},
                        "serverInfo": {"name": "strict", "version": "1"},
                    }
                    extra["Mcp-Session-Id"] = "session-1"
                elif self.headers.get("Mcp-Session-Id") != "session-1" or not self.headers.get("MCP-Protocol-Version"):
                    return self._reply(400)
                elif method == "notifications/initialized":
                    server.ready = True
                    return self._reply(202)
                elif not server.ready:
                    return self._reply(400)
                elif method == "tools/list":
                    result = {"tools": [_tool("read_flow")]}
                else:
                    result = {"content": [{"type": "text", "text": "flow 7"}]}
                note = {"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info", "data": "x"}}
                answer = {"jsonrpc": "2.0", "id": message["id"], "result": result}
                events = "".join(f"event: message\ndata: {json.dumps(m)}\n\n" for m in (note, answer))
                self._reply(200, events.encode(), extra)

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._http.server_port
        threading.Thread(target=self._http.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._http.shutdown()
        self._http.server_close()


@pytest.fixture
def strict_server() -> Iterator[StrictMCPServer]:
    server = StrictMCPServer()
    yield server
    server.close()


def test_d_client_works_with_a_standard_mcp_server(strict_server: StrictMCPServer) -> None:
    client = MCPHttpClient(f"http://127.0.0.1:{strict_server.port}/mcp", allow_localhost=True)
    assert [t.name for t in client.list_tools()] == ["read_flow"]
    assert client.call_tool("read_flow", {"asset_id": "PUMP-01"}) == (True, "flow 7")
    assert strict_server.requests.count("initialize") == 1


def test_n1_address_is_checked_again_on_every_call(
    strict_server: StrictMCPServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    real, answer = socket.getaddrinfo, ["93.184.216.34"]

    def lookup(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
        name = host.decode() if isinstance(host, bytes) else host
        return real(answer[0] if name == "plant.example" else host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    client = MCPHttpClient(f"http://plant.example:{strict_server.port}/mcp", allow_localhost=False)
    answer[0] = "127.0.0.1"
    with pytest.raises(Exception):  # noqa: B017 - any refusal is correct, contact is not
        client.call_tool("read_flow", {})
    assert strict_server.requests == []


def test_control_schema_references_are_never_downloaded(strict_server: StrictMCPServer) -> None:
    rule = {"$ref": f"http://127.0.0.1:{strict_server.port}/schema.json"}
    try:
        _passes("adjust abc", {"setting": "abc"}, {"setting": rule})
    except Exception:  # noqa: BLE001 - only the network access matters here
        pass
    assert strict_server.requests == []


# --- N2: hidden text ---------------------------------------------------------------------

HIDDEN = ["\ufe00", "\U000e0100", "\u180e", "\u3164", "\u115f", "\u2800"]


@pytest.mark.parametrize("char", HIDDEN)
def test_n2_hidden_character_is_stripped(char: str) -> None:
    assert strip_invisible_unicode(f"read{char} PUMP-01") == ("read PUMP-01", True)


def test_n2_tool_text_is_cleaned_before_the_model_sees_it(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backend = RecordingBackend()
    client, servers = _client(backend), FakeServers(monkeypatch)
    schema = {"type": "object", "properties": {"asset_id": {**ASSET, "description": "the pump\U000e0041\u200b"}}}
    assert servers.connect(client, "plant", "9001", _tool("read_flow", "reads\U000e0041\ufe00 flow", schema)) == 200
    chat = {"messages": [{"role": "user", "content": "read flow PUMP-01"}]}
    assert client.post("/v1/chat/completions", headers=AGENT, json=chat).status_code == 200
    assert "reads flow" in backend.tools_seen and "the pump" in backend.tools_seen
    assert not any(c in backend.tools_seen for c in ("\U000e0041", "\ufe00", "\u200b"))


def test_control_normal_text_is_not_changed() -> None:
    text = "Read P\u00fcmpe PUMP-01 \u2013 21\u00b0C, \u0939\u093f\u0928\u094d\u0926\u0940"
    assert strip_invisible_unicode(text) == (text, False)
    assert parse_mcp_tool_definition(_tool("read_flow", text)).description == text


# --- N3: the log names the approver and the server ---------------------------------------


def _approved_receipt(env: Path, monkeypatch: pytest.MonkeyPatch, key: str) -> tuple[dict[str, Any], dict[str, Any]]:
    client, servers = _client(), FakeServers(monkeypatch)
    assert servers.connect(client, "plant", "9001", _tool("stop_pump")) == 200
    challenge = _approve(client, {**AGENT, "X-MCPLatch-Approver-Key": key})
    assert _run(client, STOP, challenge["token"])["verdict"] == "ALLOW"
    records = [json.loads(line) for line in env.read_text(encoding="utf-8").splitlines()]
    return next(r for r in records if r["executed"] is True), challenge


def test_n3_receipt_names_approver_approval_and_server(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCPLATCH_APPROVER_KEYS", "alice:alice-key-000001,bob:bob-key-00000001")
    receipt, challenge = _approved_receipt(env, monkeypatch, "bob-key-00000001")
    assert receipt["approver_id"] == "bob"
    assert receipt["approval_id"] == challenge["challenge_id"]
    assert receipt["tool_source"] == "plant"
    engine = EdgePolicyEngine(EdgeSettings.from_env(strict_signing=True))
    assert engine.verify_receipt(receipt) is True
    assert engine.verify_receipt({**receipt, "approver_id": "alice"}) is False


def test_n3_single_approver_key_is_logged_as_default(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    receipt, _ = _approved_receipt(env, monkeypatch, APPROVER_KEY)
    assert receipt["approver_id"] == "default"


def test_n3_named_approver_key_must_differ_from_api_key(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCPLATCH_APPROVER_KEYS", f"alice:{API_KEY}")
    with pytest.raises(ConfigurationError):
        EdgeSettings.from_env(strict_signing=True)


def test_control_receipt_written_before_this_change_still_verifies(env: Path) -> None:
    old = json.loads(OLD_RECEIPT)
    engine = EdgePolicyEngine(EdgeSettings.from_env(strict_signing=True))
    assert engine.verify_receipt(old) is True
    assert engine.verify_receipt({**old, "tool_name": "other"}) is False


# --- N5-N7 and the approver header --------------------------------------------------------


@pytest.mark.parametrize("headers", [{}, AGENT])
def test_n5_other_callers_cannot_use_up_the_approver_allowance(
    env: Path, monkeypatch: pytest.MonkeyPatch, headers: dict[str, str]
) -> None:
    monkeypatch.setenv("MCPLATCH_RATE_LIMIT_RPM", "5")
    client = _client()
    for _ in range(10):
        client.get("/v1/tools", headers=headers)
    assert client.post("/v1/approvals/challenge", headers=APPROVER, json=STOP).status_code != 429


def test_n5_keyless_requests_cannot_use_up_the_agent_allowance(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCPLATCH_RATE_LIMIT_RPM", "5")
    client = _client()
    for _ in range(10):
        client.get("/v1/tools")
    assert client.get("/v1/tools", headers=AGENT).status_code == 200


@pytest.mark.parametrize("headers", [{}, AGENT, {**AGENT, "X-MCPLatch-Approver-Key": "wrong"}])
def test_control_each_caller_is_still_limited(
    env: Path, monkeypatch: pytest.MonkeyPatch, headers: dict[str, str]
) -> None:
    monkeypatch.setenv("MCPLATCH_RATE_LIMIT_RPM", "5")
    client = _client()
    assert [client.get("/v1/tools", headers=headers).status_code for _ in range(6)][-1] == 429


def test_n6_hostile_prompt_is_checked_quickly() -> None:
    for word in ("leave ", "keep ", "do not ", "from 1 ", "except "):
        prompt = (word * 32_768)[:32_768]
        started = time.process_time()
        _passes(prompt, {"asset_id": "PUMP-01", "value": 1})
        assert time.process_time() - started < 0.5, word


def test_n7_one_approval_is_never_used_twice_in_parallel(env: Path) -> None:
    engine = EdgePolicyEngine(EdgeSettings.from_env(strict_signing=True))
    action = {"tool_name": "t", "arguments": {}, "raw_prompt": "p"}
    reused = 0
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(300):
            token = engine.issue_approval_challenge(**action).token
            barrier, results = threading.Barrier(8), []

            def use() -> None:
                barrier.wait()
                results.append(engine.consume_approval_token(token, **action))

            threads = [threading.Thread(target=use) for _ in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            assert any(results)
            reused += sum(map(bool, results)) > 1
    finally:
        sys.setswitchinterval(previous)
    assert reused == 0


def test_key_header_with_unusual_characters_is_refused_cleanly(env: Path) -> None:
    for headers in ({**AGENT, "X-MCPLatch-Approver-Key": "\u00e9".encode("latin-1")}, {"Authorization": b"Bearer \xe9"}):
        assert _client().post("/v1/approvals/challenge", headers=headers, json=STOP).status_code in (401, 403)


OLD_RECEIPT = (
    '{"seq":1,"prev_hash":"0000000000000000000000000000000000000000000000000000000000000000","receipt_id":"rcpt_885acf709559","timestamp_utc":"2026-12-20T11:53:33.665345+00:00",'
    '"policy_mode":"gated_edge_ops","model_id":"m","prompt_sha256":"148de9c5a7a44d19e56cd9ae1a554bf67847afb0c58f6e12fa29ac7ddfca9940","tool_name":"t",'
    '"arguments_sha256":"44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a","executed":true,"verdict":"ALLOW","abstained":false,'
    '"violations":[],"redactions":[],"is_mock":false,"key_id":"k1","signature_alg":"HMAC-SHA256","signature":"af5b28d95403e343405198d63b525e676218b8ab5efacd161b98197a3aedd877"}'
)
