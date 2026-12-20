"""Native MCP Client (Stdio & Streamable HTTP) with Per-Call DNS/IP-Pinned SSRF Guard & SSE Sessions."""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import subprocess
import threading
from typing import Any, Callable, Sequence
from urllib.parse import urlparse

import httpx

from mcplatch import __version__
from mcplatch.contracts import RiskClass, ToolDefinition, ToolSecurityError
from mcplatch.policy import sanitize_tool_metadata, strip_invisible_unicode

_RISK_TAG_RE = re.compile(r"\b(READ|SAFE_WRITE|CHANGE|HIGH_IMPACT|DESTRUCTIVE)\b")
_MCP_PROTOCOL_VERSION = "2025-03-26"
_CLOUD_METADATA_HOSTS = frozenset({
    "169.254.169.254",
    "metadata.google.internal",
    "metadata",
    "fd00:ec2::254",
})
_CLOUD_METADATA_IPS = frozenset({
    ipaddress.ip_address("169.254.169.254"),
    ipaddress.ip_address("fd00:ec2::254"),
})

ResolverFn = Callable[[str, int], list[str]]


def _default_dns_resolver(host: str, port: int) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ToolSecurityError(f"DNS resolution failed for MCP host '{host}': {exc}") from exc
    ips = sorted({str(info[4][0]) for info in infos if info[4]})
    if not ips:
        raise ToolSecurityError(f"No IP addresses resolved for MCP host '{host}'")
    return ips


def _validate_resolved_ip(
    raw_ip: str,
    *,
    allow_localhost: bool,
    allow_private_lan: bool,
) -> None:
    ip = ipaddress.ip_address(raw_ip)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    if ip in _CLOUD_METADATA_IPS:
        raise ToolSecurityError(f"Blocked SSRF to cloud metadata IP: '{raw_ip}'")
    if ip.is_link_local or ip.is_multicast or ip.is_unspecified or ip.is_reserved:
        raise ToolSecurityError(f"Blocked SSRF to restricted IP: '{raw_ip}'")
    if ip.is_loopback:
        if not allow_localhost:
            raise ToolSecurityError(f"Blocked SSRF to loopback IP '{raw_ip}'")
        return
    if ip.is_private:
        if not allow_private_lan:
            raise ToolSecurityError(f"Blocked SSRF to private LAN IP '{raw_ip}'")


def resolve_and_validate_mcp_http_url(
    url: str,
    *,
    allow_localhost: bool = False,
    allow_private_lan: bool = False,
    resolver: ResolverFn | None = None,
) -> tuple[str, str, str, int, str]:
    """Resolve DNS, validate EVERY IP, and return (scheme, original_host, pinned_ip, port, path_and_query)."""
    stripped = url.strip()
    parsed = urlparse(stripped)
    if parsed.scheme not in ("http", "https"):
        raise ToolSecurityError(f"Unsupported MCP scheme '{parsed.scheme}'; only http/https allowed")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ToolSecurityError("MCP endpoint URL must contain a valid hostname")
    if host in _CLOUD_METADATA_HOSTS:
        raise ToolSecurityError(f"Blocked SSRF to cloud metadata host: '{host}'")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        ipaddress.ip_address(host)
        resolved_ips = [host]
    except ValueError:
        if host in ("localhost", "localhost.localdomain") and not allow_localhost:
            raise ToolSecurityError("Blocked SSRF to localhost")
        resolve_fn = resolver or _default_dns_resolver
        resolved_ips = resolve_fn(host, port)

    if not resolved_ips:
        raise ToolSecurityError(f"No IP addresses resolved for MCP host '{host}'")

    for ip_str in resolved_ips:
        _validate_resolved_ip(
            ip_str,
            allow_localhost=allow_localhost,
            allow_private_lan=allow_private_lan,
        )

    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    return parsed.scheme, host, resolved_ips[0], port, path


def validate_mcp_http_url(
    url: str,
    *,
    allow_localhost: bool = False,
    allow_private_lan: bool = False,
    resolver: ResolverFn | None = None,
) -> str:
    """Resolve DNS + unwrap IPv4-mapped IPv6 and reject metadata/link-local/unauthorized private IPs."""
    resolve_and_validate_mcp_http_url(
        url,
        allow_localhost=allow_localhost,
        allow_private_lan=allow_private_lan,
        resolver=resolver,
    )
    return url.strip()


def parse_mcp_tool_definition(raw_tool: dict[str, Any], *, source: str = "mcp") -> ToolDefinition:
    """Map an MCP `tools/list` entry into a sanitized, risk-annotated `ToolDefinition` (default-deny CHANGE)."""
    clean_tool = sanitize_tool_metadata(raw_tool)
    name = str(clean_tool.get("name", "")).strip()
    description = str(clean_tool.get("description", "")).strip()
    schema = clean_tool.get("inputSchema") or {"type": "object", "properties": {}}
    annotations = clean_tool.get("annotations") or {}

    read_only_hint = annotations.get("readOnlyHint")
    destructive_hint = bool(annotations.get("destructiveHint", False))

    raw_risk = clean_tool.get("risk_class") or annotations.get("risk_class")
    if not raw_risk:
        match = _RISK_TAG_RE.search(description)
        if match:
            raw_risk = match.group(1)
        elif destructive_hint:
            raw_risk = "DESTRUCTIVE"
        elif read_only_hint is True:
            raw_risk = "READ"
        else:
            raw_risk = "CHANGE"

    risk_class: RiskClass = str(raw_risk).upper()  # type: ignore[assignment]
    if risk_class not in ("READ", "SAFE_WRITE", "CHANGE", "HIGH_IMPACT", "DESTRUCTIVE"):
        risk_class = "CHANGE"

    is_read_only = read_only_hint is True and risk_class == "READ" and not destructive_hint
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


def _parse_mcp_response(resp: httpx.Response, expected_id: int | None) -> dict[str, Any]:
    """Parse either standard JSON or Streamable HTTP text/event-stream (SSE) JSON-RPC replies."""
    content_type = resp.headers.get("content-type", "").lower()
    if "text/event-stream" in content_type:
        data_lines: list[str] = []
        last_msg: dict[str, Any] | None = None
        for raw_line in (*resp.text.splitlines(), ""):
            line = raw_line.rstrip("\r")
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
                continue
            if line == "" and data_lines:
                payload_text = "\n".join(data_lines).strip()
                data_lines.clear()
                if not payload_text or payload_text == "[DONE]":
                    continue
                msg = json.loads(payload_text)
                if isinstance(msg, dict):
                    last_msg = msg
                    if expected_id is not None and msg.get("id") == expected_id:
                        return msg
        if last_msg is not None and expected_id is None:
            return last_msg
        raise ToolSecurityError(f"MCP SSE stream ended without response matching id={expected_id}")

    if not resp.content:
        return {}
    data = resp.json()
    return dict(data) if isinstance(data, dict) else {}


class MCPHttpClient:
    """Streamable HTTP MCP client with per-call IP-pinned SSRF guard, session handshake, and SSE parsing."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        source_name: str = "mcp",
        timeout_s: float = 15.0,
        allow_localhost: bool = False,
        allow_private_lan: bool = False,
        resolver: ResolverFn | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.allow_localhost = allow_localhost
        self.allow_private_lan = allow_private_lan
        self._resolver = resolver
        validate_mcp_http_url(
            endpoint_url,
            allow_localhost=allow_localhost,
            allow_private_lan=allow_private_lan,
            resolver=resolver,
        )
        self.endpoint_url = endpoint_url.strip()
        self.source_name = source_name
        self.timeout_s = timeout_s
        self.headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **(headers or {}),
        }
        self._req_id = 0
        self._session_lock = threading.Lock()
        self._initialized = False
        self._session_id: str | None = None
        self._protocol_version: str = _MCP_PROTOCOL_VERSION

    def _post_pinned(self, payload: dict[str, Any], *, expect_id: int | None) -> tuple[httpx.Response, dict[str, Any]]:
        """Re-resolve DNS on EVERY call and connect directly to the validated IP (N1)."""
        scheme, orig_host, pinned_ip, port, path = resolve_and_validate_mcp_http_url(
            self.endpoint_url,
            allow_localhost=self.allow_localhost,
            allow_private_lan=self.allow_private_lan,
            resolver=self._resolver,
        )
        default_port = 443 if scheme == "https" else 80
        host_header = f"[{orig_host}]" if ":" in orig_host else orig_host
        if port != default_port:
            host_header = f"{host_header}:{port}"
        ip_literal = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
        pinned_url = f"{scheme}://{ip_literal}:{port}{path}"

        req_headers = {**self.headers, "Host": host_header}
        if self._session_id:
            req_headers["Mcp-Session-Id"] = self._session_id
        if self._initialized or payload.get("method") == "notifications/initialized":
            req_headers["MCP-Protocol-Version"] = self._protocol_version

        extensions: dict[str, Any] = {}
        if scheme == "https":
            extensions["sni_hostname"] = orig_host

        with httpx.Client(timeout=self.timeout_s, follow_redirects=False) as client:
            request = client.build_request(
                "POST",
                pinned_url,
                headers=req_headers,
                json=payload,
                extensions=extensions,
            )
            resp = client.send(request)
            if 300 <= resp.status_code < 400:
                raise ToolSecurityError(f"Blocked HTTP redirect ({resp.status_code}) on MCP endpoint")
            resp.raise_for_status()
            data = _parse_mcp_response(resp, expect_id) if resp.status_code != 202 else {}
            return resp, data

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        with self._session_lock:
            if self._initialized:
                return
            self._req_id += 1
            init_id = self._req_id
            init_payload = {
                "jsonrpc": "2.0",
                "id": init_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": _MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "mcplatch", "version": __version__},
                },
            }
            resp, data = self._post_pinned(init_payload, expect_id=init_id)
            if "error" in data:
                raise ToolSecurityError(f"MCP RPC error (initialize): {data['error']}")
            session_id = resp.headers.get("mcp-session-id")
            if session_id:
                self._session_id = session_id.strip()
            result = dict(data.get("result") or {})
            negotiated = result.get("protocolVersion")
            if isinstance(negotiated, str) and negotiated.strip():
                self._protocol_version = negotiated.strip()

            self._post_pinned(
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                expect_id=None,
            )
            self._initialized = True

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        # Re-validate destination even before lazy handshake so rebinding never contacts forbidden IPs.
        resolve_and_validate_mcp_http_url(
            self.endpoint_url,
            allow_localhost=self.allow_localhost,
            allow_private_lan=self.allow_private_lan,
            resolver=self._resolver,
        )
        if method != "initialize":
            self._ensure_initialized()
        self._req_id += 1
        req_id = self._req_id
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
        _, data = self._post_pinned(payload, expect_id=req_id)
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
        self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "mcplatch", "version": __version__},
            },
        )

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
