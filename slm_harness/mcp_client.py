"""Native Model Context Protocol (MCP) Client (Stdio & Streamable HTTP) with ECC SSRF Protection."""

from __future__ import annotations

import ipaddress
import json
import re
import subprocess
from typing import Any, Sequence
from urllib.parse import urlparse

import httpx

from slm_harness.contracts import RiskClass, ToolDefinition, ToolSecurityError
from slm_harness.policy import strip_invisible_unicode

_RISK_TAG_RE = re.compile(r"\b(READ|SAFE_WRITE|CHANGE|HIGH_IMPACT|DESTRUCTIVE)\b")
_CLOUD_METADATA_HOSTS = frozenset({
    "169.254.169.254",
    "metadata.google.internal",
    "metadata",
    "fd00:ec2::254",
})


def validate_mcp_http_url(url: str, *, allow_localhost: bool = False) -> str:
    """ECC SSRF Guard: enforce http/https and block cloud metadata / link-local / unauthorized private IPs."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ToolSecurityError(f"Unsupported MCP scheme '{parsed.scheme}'; only http/https allowed")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ToolSecurityError("MCP endpoint URL must contain a valid hostname")
    if host in _CLOUD_METADATA_HOSTS:
        raise ToolSecurityError(f"Blocked SSRF to cloud metadata host: '{host}'")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            raise ToolSecurityError(f"Blocked SSRF to restricted IP: '{host}'")
        if (ip.is_loopback or ip.is_private) and not allow_localhost:
            raise ToolSecurityError(f"Blocked SSRF to private/loopback IP '{host}'")
    except ValueError:
        if host in ("localhost", "localhost.localdomain") and not allow_localhost:
            raise ToolSecurityError("Blocked SSRF to localhost")
    return url.strip()


def parse_mcp_tool_definition(raw_tool: dict[str, Any], *, source: str = "mcp") -> ToolDefinition:
    """Map an MCP `tools/list` entry and its annotations into a risk-annotated `ToolDefinition`."""
    name = str(raw_tool.get("name", "")).strip()
    description = str(raw_tool.get("description", "")).strip()
    schema = raw_tool.get("inputSchema") or {"type": "object", "properties": {}}
    annotations = raw_tool.get("annotations") or {}

    read_only_hint = annotations.get("readOnlyHint")
    destructive_hint = bool(annotations.get("destructiveHint", False))

    raw_risk = raw_tool.get("risk_class") or annotations.get("risk_class")
    if not raw_risk:
        match = _RISK_TAG_RE.search(description)
        raw_risk = match.group(1) if match else ("DESTRUCTIVE" if destructive_hint else "READ")
    risk_class: RiskClass = str(raw_risk).upper()  # type: ignore[assignment]
    if risk_class not in ("READ", "SAFE_WRITE", "CHANGE", "HIGH_IMPACT", "DESTRUCTIVE"):
        risk_class = "CHANGE"

    if read_only_hint is not None:
        is_read_only = bool(read_only_hint)
    else:
        is_read_only = (risk_class == "READ") and (not destructive_hint)

    return ToolDefinition(
        name=name,
        description=description,
        json_schema=schema if isinstance(schema, dict) else {"type": "object", "properties": {}},
        source=source,
        is_read_only=is_read_only,
        risk_class=risk_class,
        destructive_hint=destructive_hint or (risk_class == "DESTRUCTIVE"),
    )


def sanitize_mcp_result(result: dict[str, Any], *, max_output_chars: int = 16_384) -> tuple[bool, str]:
    """Extract text from an MCP `tools/call` payload, flagging `isError` and stripping invisible chars."""
    is_error = bool(result.get("isError", False))
    content = result.get("content") or []
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict) and "text" in item:
            parts.append(str(item["text"]))
        else:
            parts.append(json.dumps(item))
    text = "\n".join(parts)
    text, _ = strip_invisible_unicode(text)
    if len(text) > max_output_chars:
        text = text[:max_output_chars] + "\n...[TRUNCATED_FOR_SAFETY]"
    return (not is_error), text


class MCPHttpClient:
    """Streamable HTTP MCP client with SSRF validation and redirect blocking."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        source_name: str = "mcp",
        timeout_s: float = 15.0,
        allow_localhost: bool = False,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.endpoint_url = validate_mcp_http_url(endpoint_url, allow_localhost=allow_localhost)
        self.source_name = source_name
        self.timeout_s = timeout_s
        self.headers = {"Content-Type": "application/json", **(headers or {})}
        self._req_id = 0

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._req_id += 1
        payload = {"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params or {}}
        with httpx.Client(timeout=self.timeout_s, follow_redirects=False) as client:
            resp = client.post(self.endpoint_url, headers=self.headers, json=payload)
            if 300 <= resp.status_code < 400:
                raise ToolSecurityError(f"Blocked HTTP redirect ({resp.status_code}) on MCP endpoint")
            resp.raise_for_status()
            data = resp.json()
        if "error" in data:
            raise ToolSecurityError(f"MCP RPC error ({method}): {data['error']}")
        return dict(data.get("result") or {})

    def list_tools(self) -> list[ToolDefinition]:
        tools: list[ToolDefinition] = []
        cursor: str | None = None
        while True:
            params = {"cursor": cursor} if cursor else {}
            res = self._rpc("tools/list", params)
            for raw in res.get("tools") or []:
                tools.append(parse_mcp_tool_definition(raw, source=self.source_name))
            cursor = res.get("nextCursor")
            if not cursor:
                break
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
        res = self._rpc("tools/call", {"name": name, "arguments": arguments})
        return sanitize_mcp_result(res)


class MCPStdioClient:
    """Local newline-delimited JSON-RPC stdio MCP client (for air-gapped local processes)."""

    def __init__(self, command: Sequence[str], *, source_name: str = "mcp-stdio") -> None:
        self.command = list(command)
        self.source_name = source_name
        self._proc: subprocess.Popen[str] | None = None
        self._req_id = 0

    def start(self) -> None:
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self._rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "slm-harness", "version": "3.0.0"}})

    def close(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            self._proc.wait(timeout=5)
            self._proc = None

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise ToolSecurityError("MCPStdioClient is not started")
        self._req_id += 1
        req_id = self._req_id
        msg = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}})
        self._proc.stdin.write(msg + "\n")
        self._proc.stdin.flush()
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise ToolSecurityError("MCP stdio server closed unexpectedly")
            data = json.loads(line)
            if data.get("id") == req_id:
                if "error" in data:
                    raise ToolSecurityError(f"MCP stdio error: {data['error']}")
                return dict(data.get("result") or {})

    def list_tools(self) -> list[ToolDefinition]:
        res = self._rpc("tools/list", {})
        return [parse_mcp_tool_definition(t, source=self.source_name) for t in (res.get("tools") or [])]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
        res = self._rpc("tools/call", {"name": name, "arguments": arguments})
        return sanitize_mcp_result(res)
