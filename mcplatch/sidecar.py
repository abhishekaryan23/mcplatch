"""Air-Gapped Fail-Closed MCP Execution Proxy & Governance Sidecar (FastAPI)."""

from __future__ import annotations

import dataclasses
import hashlib
import ipaddress
import json
import threading
import time
import uuid
from collections import defaultdict, deque
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from mcplatch import __version__
from mcplatch.backend import DeterministicMockBackend, InferenceBackend, OpenAICompatibleLocalBackend
from mcplatch.config import EdgeSettings, load_asset_ids_from_file
from mcplatch.contracts import (
    AssetRegistry,
    LedgerIntegrityError,
    RiskClass,
    System1Audit,
    ToolDefinition,
    ToolSecurityError,
    Verdict,
)
from mcplatch.gbnf import compile_tool_gbnf
from mcplatch.grounding import verify_tool_call_grounded
from mcplatch.mcp_client import MCPHttpClient, MCPStdioClient, validate_mcp_http_url
from mcplatch.policy import EdgePolicyEngine, const_eq_utf8, sanitize_tool_metadata, tool_definition_sha256
from mcplatch.result_store import ResultStore
from mcplatch.system1 import HttpSystem1Engine, LayaSystem1Engine, System1Engine, make_error_audit

_CLEAR_READ_TOOL_PREFIXES: tuple[str, ...] = ("read_", "get_", "list_")
_RESERVED_SERVER_NAMES: frozenset[str] = frozenset({"request", "built-in"})


def _extract_host_without_port(raw_host: str) -> str:
    host = raw_host.strip().lower()
    if not host:
        return ""
    if host.startswith("["):
        end = host.find("]")
        if end == -1:
            return host
        return host[1:end]
    if ":" in host:
        return host.rsplit(":", 1)[0]
    return host


def _is_host_allowed(raw_host: str | None, allowed_hosts: frozenset[str]) -> bool:
    if not raw_host:
        return False
    hostname = _extract_host_without_port(raw_host)
    if not hostname:
        return False
    if allowed_hosts:
        return raw_host.strip().lower() in allowed_hosts or hostname in allowed_hosts
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return "." not in hostname


def _is_origin_allowed(raw_origin: str | None, allowed_origins: frozenset[str]) -> bool:
    if raw_origin is None:
        return True
    if not allowed_origins:
        return False
    return raw_origin.strip().lower() in allowed_origins


def _sanitize_tool_def(td: ToolDefinition) -> ToolDefinition:
    return dataclasses.replace(
        td,
        name=sanitize_tool_metadata(td.name),
        description=sanitize_tool_metadata(td.description),
        json_schema=sanitize_tool_metadata(td.json_schema),
    )


class DuplicateToolError(ValueError):
    """Raised when a second MCP server attempts to register an already-owned tool name."""


class VerifyToolCallRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=32_768)
    tool_name: str = Field(..., min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)
    from_results: dict[str, str] = Field(default_factory=dict)
    human_approved: bool = Field(default=False)
    execute: bool = Field(default=True)


class ApprovalChallengeRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=32_768)
    tool_name: str = Field(..., min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)
    from_results: dict[str, str] = Field(default_factory=dict)
    ttl_s: int | None = Field(default=None, ge=5, le=300)


class ChatMessage(BaseModel):
    role: str
    content: str | None = None


class ChatCompletionRequest(BaseModel):
    model: str | None = Field(default=None, max_length=128)
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=64)
    tools: list[dict[str, Any]] | None = Field(default=None, max_length=128)
    human_approved: bool = Field(default=False)


class MCPServerConnectRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    url: str = Field(..., min_length=8, max_length=512)


class VerifyReceiptRequest(BaseModel):
    receipt: dict[str, Any]


class AssetRegistryUpdateRequest(BaseModel):
    asset_ids: list[str] = Field(..., max_length=10_000)


def _openai_tools_to_defs(raw_tools: list[dict[str, Any]]) -> list[ToolDefinition]:
    """Fail-closed conversion: caller-supplied tools can NEVER lower risk below CHANGE."""
    defs: list[ToolDefinition] = []
    for raw in raw_tools:
        fn = raw.get("function", raw) if isinstance(raw, dict) else {}
        name = str(fn.get("name", "")).strip()
        if not name:
            continue
        ann = fn.get("annotations") or raw.get("annotations") or {}
        raw_risk = str(ann.get("risk_class") or raw.get("risk_class") or "CHANGE").upper()
        destructive = bool(ann.get("destructiveHint", False)) or raw_risk == "DESTRUCTIVE"
        if destructive:
            risk: RiskClass = "DESTRUCTIVE"
        elif raw_risk == "HIGH_IMPACT":
            risk = "HIGH_IMPACT"
        else:
            risk = "CHANGE"
        defs.append(
            _sanitize_tool_def(
                ToolDefinition(
                    name=name,
                    description=str(fn.get("description", "")).strip(),
                    json_schema=fn.get("parameters") or {"type": "object", "properties": {}},
                    source="request",
                    is_read_only=False,
                    risk_class=risk,
                    destructive_hint=destructive,
                )
            )
        )
    return defs


class EdgeSidecarRuntime:
    """Owns the model-agnostic backend, live MCP clients, AssetRegistry, and EdgePolicyEngine."""

    def __init__(
        self,
        settings: EdgeSettings,
        *,
        backend: InferenceBackend | None = None,
        mock_mode: bool = False,
        asset_registry: AssetRegistry | None = None,
        initial_tools: list[ToolDefinition] | None = None,
        system1_engine: System1Engine | None = None,
    ) -> None:
        self.settings = settings.validate()
        self.mock_mode = mock_mode
        self.backend: InferenceBackend = backend or (
            DeterministicMockBackend(model_id=self.settings.backend_model)
            if mock_mode
            else OpenAICompatibleLocalBackend(
                self.settings.backend_url,
                self.settings.backend_model,
                timeout_s=self.settings.backend_timeout_s,
                max_retries=self.settings.max_retries,
            )
        )
        self.system1: System1Engine | None = system1_engine
        if self.system1 is None and self.settings.system1_mode != "off":
            if self.settings.system1_model:
                self.system1 = LayaSystem1Engine(self.settings.system1_model)
            elif self.settings.system1_url:
                self.system1 = HttpSystem1Engine(
                    self.settings.system1_url,
                    timeout_s=self.settings.system1_timeout_s,
                    allow_localhost=self.settings.allow_localhost_mcp,
                    allow_private_lan=self.settings.allow_private_lan_mcp,
                )
        self.policy = EdgePolicyEngine(self.settings, is_mock=mock_mode)
        if asset_registry is not None:
            self.asset_registry = asset_registry
        elif self.settings.asset_registry_path is not None:
            self.asset_registry = AssetRegistry(asset_ids=load_asset_ids_from_file(self.settings.asset_registry_path))
        else:
            self.asset_registry = AssetRegistry()
        self.tools: dict[str, ToolDefinition] = {}
        self.tools_by_key: dict[str, ToolDefinition] = {}
        for t in (initial_tools or []):
            clean = _sanitize_tool_def(t)
            self.tools[clean.name] = clean
            self.tools_by_key[f"{clean.source}:{clean.name}"] = clean
        self.mcp_servers: dict[str, dict[str, Any]] = {}
        self.mcp_clients: dict[str, MCPHttpClient | MCPStdioClient] = {}
        self.result_store = ResultStore(ttl_s=self.settings.result_ttl_s)
        self.stats: dict[str, int] = {
            "total_requests": 0,
            "allowed": 0,
            "executed": 0,
            "abstained": 0,
            "approval_required": 0,
            "blocked": 0,
        }

    def resolve_tool(self, tool_name: str) -> ToolDefinition | None:
        return self.tools_by_key.get(tool_name) or self.tools.get(tool_name)

    def register_mcp_client(self, name: str, client: MCPHttpClient | MCPStdioClient, *, url: str = "stdio") -> int:
        """Discover tools from a live MCP client and retain the client for real tool execution."""
        if name.strip().lower() in _RESERVED_SERVER_NAMES:
            raise ValueError(f"MCP server name '{name}' is reserved")
        discovered = [_sanitize_tool_def(td) for td in client.list_tools()]

        # R4: Reject duplicate tool names owned by a different server BEFORE mutating state.
        for td in discovered:
            existing = self.tools.get(td.name)
            if existing is not None and existing.source != name:
                raise DuplicateToolError(
                    f"Tool '{td.name}' is already registered by server '{existing.source}'"
                )

        # R4 & A8: Cancel pending approvals and forget cached results bound to this server whenever it changes.
        self.policy.revoke_approvals_for_source(name)
        self.result_store.forget_server(name)

        for existing_name in [k for k, v in self.tools.items() if v.source == name]:
            del self.tools[existing_name]
        for existing_key in [k for k, v in self.tools_by_key.items() if v.source == name]:
            del self.tools_by_key[existing_key]

        keyless_dev = (self.settings.api_key is None) and (self.settings.policy_mode != "strict_airgapped")
        for td in discovered:
            if td.destructive_hint or td.risk_class in ("HIGH_IMPACT", "DESTRUCTIVE"):
                if td.is_read_only:
                    td = dataclasses.replace(td, is_read_only=False)
            elif td.is_read_only and td.risk_class == "READ":
                is_pinned = f"{name}:{td.name}" in self.settings.trusted_read_tools
                has_clear_read_name = td.name.lower().startswith(_CLEAR_READ_TOOL_PREFIXES)
                allow_read = is_pinned or (keyless_dev and has_clear_read_name)
                if not allow_read:
                    td = dataclasses.replace(td, is_read_only=False, risk_class="CHANGE")
            else:
                # Server labels such as SAFE_WRITE may never lower a tool below CHANGE.
                td = dataclasses.replace(td, is_read_only=False, risk_class="CHANGE")
            self.tools[td.name] = td
            self.tools_by_key[f"{name}:{td.name}"] = td
        self.mcp_clients[name] = client
        self.mcp_servers[name] = {"name": name, "url": url, "tool_count": len(discovered)}
        return len(discovered)

    def resolve_from_results(
        self,
        arguments: dict[str, Any],
        from_results: dict[str, str] | None,
    ) -> tuple[dict[str, dict[str, str]], list[str]]:
        """Validate caller's from_results map against in-memory MCPLatch-executed results (A8)."""
        if not from_results:
            return {}, []
        if not isinstance(arguments, dict):
            return {}, ["Arguments must be a JSON object when using from_results"]
        resolved: dict[str, dict[str, str]] = {}
        errors: list[str] = []
        for arg_name, result_id in from_results.items():
            if not isinstance(arg_name, str) or arg_name not in arguments:
                errors.append(f"from_results references absent top-level argument '{arg_name}'")
                continue
            entry = self.result_store.get(result_id) if isinstance(result_id, str) else None
            if entry is None:
                errors.append(f"Unknown or expired result_id '{result_id}' for argument '{arg_name}'")
                continue
            val = arguments[arg_name]
            if not entry.contains_value(val):
                errors.append(
                    f"Argument '{arg_name}' value is not a whole text or number in result '{result_id}'"
                )
                continue
            resolved[arg_name] = entry.metadata()
        return resolved, errors

    def evaluate_system1(
        self,
        *,
        prompt: str,
        tool: ToolDefinition,
        arguments: dict[str, Any],
    ) -> System1Audit | None:
        """Run optional Layer 2 System 1 check with fail-closed error handling."""
        if self.system1 is None or self.settings.system1_mode == "off":
            return None
        t0 = time.perf_counter()
        try:
            return self.system1.evaluate_call(
                prompt=prompt,
                tool=tool,
                arguments=arguments,
                threshold=self.settings.system1_threshold,
                mode=self.settings.system1_mode,
            )
        except Exception as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            return make_error_audit(
                model_id=getattr(self.system1, "model_id", "system1"),
                weights_sha256=getattr(self.system1, "weights_sha256", ""),
                mode=self.settings.system1_mode,
                threshold=self.settings.system1_threshold,
                reason=f"System 1 check failed closed ({type(exc).__name__}): {exc}",
                latency_ms=ms,
            )

    def verify_and_execute_tool(
        self,
        *,
        prompt: str,
        tool: ToolDefinition,
        arguments: dict[str, Any],
        human_approved: bool = False,
        approval_token: str | None = None,
        execute: bool = True,
        from_results: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Fail-closed verification gate + live MCP execution when backed by a connected MCP client."""
        self.stats["total_requests"] += 1
        pre = self.policy.pre_flight(prompt)

        resolved_meta, result_errors = self.resolve_from_results(arguments, from_results)
        if result_errors:
            self.stats["abstained"] += 1
            receipt = self.policy.sign_receipt(
                model_id=self.backend.model_id,
                raw_prompt=prompt,
                tool_name=tool.name,
                arguments=arguments if isinstance(arguments, dict) else {},
                executed=False,
                verdict="ABSTAIN",
                abstained=True,
                violations=tuple(result_errors),
                redactions=pre.redactions,
                tool_source=tool.source,
                values_from_results={},
            )
            return {
                "verdict": "ABSTAIN",
                "tool_name": tool.name,
                "cleaned_arguments": {},
                "executed": False,
                "tool_output": None,
                "result_id": None,
                "values_from_results": {},
                "violations": result_errors,
                "compound_write_blocked": False,
                "receipt": receipt.to_dict(),
            }

        verified_from_results = {k: meta["result_id"] for k, meta in resolved_meta.items()}

        gv = verify_tool_call_grounded(
            pre.sanitized_prompt,
            tool,
            arguments,
            asset_registry=self.asset_registry,
            allow_empty_asset_registry=self.settings.allow_empty_asset_registry,
            result_grounded_keys=frozenset(resolved_meta.keys()),
        )
        if not gv.passed:
            self.stats["abstained"] += 1
            receipt = self.policy.sign_receipt(
                model_id=self.backend.model_id,
                raw_prompt=prompt,
                tool_name=tool.name,
                arguments=arguments if isinstance(arguments, dict) else {},
                executed=False,
                verdict="ABSTAIN",
                abstained=True,
                violations=gv.reasons,
                redactions=pre.redactions,
                tool_source=tool.source,
                values_from_results=verified_from_results,
            )
            return {
                "verdict": "ABSTAIN",
                "tool_name": tool.name,
                "cleaned_arguments": {},
                "executed": False,
                "tool_output": None,
                "result_id": None,
                "values_from_results": resolved_meta,
                "violations": list(gv.reasons),
                "compound_write_blocked": gv.compound_write_blocked,
                "receipt": receipt.to_dict(),
            }

        # Layer 2: optional monotonic System 1 semantic gate (runs ONLY after Layer 1 passes).
        s1_audit = self.evaluate_system1(
            prompt=pre.sanitized_prompt,
            tool=tool,
            arguments=gv.cleaned_arguments,
        )
        s1_dict = s1_audit.to_dict() if s1_audit is not None else None
        if s1_audit is not None and s1_audit.vetoed:
            self.stats["abstained"] += 1
            receipt = self.policy.sign_receipt(
                model_id=self.backend.model_id,
                raw_prompt=prompt,
                tool_name=tool.name,
                arguments=gv.cleaned_arguments,
                executed=False,
                verdict="ABSTAIN",
                abstained=True,
                violations=(s1_audit.reason,),
                redactions=pre.redactions,
                tool_source=tool.source,
                values_from_results=verified_from_results,
                system1_audit=s1_dict,
            )
            return {
                "verdict": "ABSTAIN",
                "tool_name": tool.name,
                "cleaned_arguments": {},
                "executed": False,
                "tool_output": None,
                "result_id": None,
                "values_from_results": resolved_meta,
                "system1": s1_dict,
                "violations": [s1_audit.reason],
                "compound_write_blocked": False,
                "receipt": receipt.to_dict(),
            }

        server_url = self.mcp_servers.get(tool.source, {}).get("url", "")
        def_hash = tool_definition_sha256(tool)
        cross_server_result = any(meta["server"] != tool.source for meta in resolved_meta.values())
        is_pinned_read = f"{tool.source}:{tool.name}" in self.settings.trusted_read_tools
        requires_result_approval = bool(resolved_meta) and (cross_server_result or not is_pinned_read)
        s1_escalation_reason = s1_audit.reason if (s1_audit is not None and s1_audit.escalated) else None
        pol = self.policy.evaluate_tool_risk(
            tool,
            arguments=gv.cleaned_arguments,
            raw_prompt=prompt,
            human_approved=human_approved,
            approval_token=approval_token,
            tool_source=tool.source,
            server_url=server_url,
            tool_def_sha256=def_hash,
            from_results=verified_from_results,
            cross_server_result=requires_result_approval,
            force_approval_reason=s1_escalation_reason,
        )
        verdict: Verdict = pol.verdict
        abstained = verdict != "ALLOW"
        executed = False
        tool_output: str | None = None
        result_id: str | None = None
        violations = list(pol.violations)

        if verdict == "ALLOW":
            self.stats["allowed"] += 1
            mcp_client = None if tool.source.lower() in _RESERVED_SERVER_NAMES else self.mcp_clients.get(tool.source)
            if execute and mcp_client is not None:
                # Write-ahead intent record: must be flushed to the ledger BEFORE running the tool.
                self.policy.sign_receipt(
                    model_id=self.backend.model_id,
                    raw_prompt=prompt,
                    tool_name=tool.name,
                    arguments=gv.cleaned_arguments,
                    executed=False,
                    verdict="ALLOW",
                    abstained=False,
                    violations=(),
                    redactions=pre.redactions,
                    persist=True,
                    approver_id=pol.approver_id,
                    approval_id=pol.approval_id,
                    tool_source=tool.source,
                    values_from_results=verified_from_results,
                    system1_audit=s1_dict,
                )
                try:
                    ok, out_text = mcp_client.call_tool(tool.name, gv.cleaned_arguments)
                except Exception as exc:
                    self.policy.sign_receipt(
                        model_id=self.backend.model_id,
                        raw_prompt=prompt,
                        tool_name=tool.name,
                        arguments=gv.cleaned_arguments,
                        executed="unknown",
                        verdict="ALLOW",
                        abstained=False,
                        violations=(f"MCP tool '{tool.name}' execution outcome unknown after error: {exc}",),
                        redactions=pre.redactions,
                        persist=True,
                        approver_id=pol.approver_id,
                        approval_id=pol.approval_id,
                        tool_source=tool.source,
                        values_from_results=verified_from_results,
                        system1_audit=s1_dict,
                    )
                    raise
                executed = True
                tool_output = out_text
                self.stats["executed"] += 1
                if ok and out_text is not None:
                    stored = self.result_store.store_json_result(
                        server=tool.source,
                        tool_name=tool.name,
                        raw_output=out_text,
                    )
                    if stored is not None:
                        result_id = stored.result_id
                elif not ok:
                    violations.append(f"MCP tool '{tool.name}' returned isError=true")
        elif verdict == "REQUIRE_APPROVAL":
            self.stats["approval_required"] += 1
        else:
            self.stats["blocked"] += 1

        receipt = self.policy.sign_receipt(
            model_id=self.backend.model_id,
            raw_prompt=prompt,
            tool_name=tool.name,
            arguments=gv.cleaned_arguments if verdict == "ALLOW" else (arguments if isinstance(arguments, dict) else {}),
            executed=executed,
            verdict=verdict,
            abstained=abstained,
            violations=tuple(violations),
            redactions=pre.redactions,
            approver_id=pol.approver_id,
            approval_id=pol.approval_id,
            tool_source=tool.source,
            values_from_results=verified_from_results,
            system1_audit=s1_dict,
        )
        response: dict[str, Any] = {
            "verdict": verdict,
            "tool_name": tool.name,
            "cleaned_arguments": gv.cleaned_arguments if verdict == "ALLOW" else {},
            "executed": executed,
            "tool_output": tool_output,
            "result_id": result_id,
            "values_from_results": resolved_meta,
            "violations": violations,
            "requires_human_approval": pol.requires_human_approval,
            "receipt": receipt.to_dict(),
        }
        if s1_dict is not None:
            response["system1"] = s1_dict
        return response


def create_sidecar_app(
    settings: EdgeSettings | None = None,
    *,
    backend: InferenceBackend | None = None,
    mock_mode: bool = False,
    asset_registry: AssetRegistry | None = None,
    initial_tools: list[ToolDefinition] | None = None,
    system1_engine: System1Engine | None = None,
) -> FastAPI:
    cfg = (settings or EdgeSettings()).validate()
    runtime = EdgeSidecarRuntime(
        cfg,
        backend=backend,
        mock_mode=mock_mode,
        asset_registry=asset_registry,
        initial_tools=initial_tools,
        system1_engine=system1_engine,
    )
    app = FastAPI(title="MCPLatch Edge Governance Sidecar", version=__version__)
    rate_lock = threading.Lock()
    rate_buckets: dict[str, deque[float]] = defaultdict(deque)

    def _safe_header_str(request: Request, name: str) -> str | None:
        raw = request.headers.get(name)
        if raw is None:
            return None
        return raw

    def _rate_bucket_key(request: Request) -> str:
        """Partition rate-limit buckets by caller identity (N5) so anon cannot lock out approvers."""
        ip = request.client.host if request.client else "unknown"
        auth = _safe_header_str(request, "authorization")
        bearer_valid = False
        token = ""
        if auth and auth.startswith("Bearer "):
            token = auth.split(" ", 1)[1].strip()
            if cfg.api_key and const_eq_utf8(token, cfg.api_key):
                bearer_valid = True

        approver_hdr = _safe_header_str(request, "x-mcplatch-approver-key")
        approver_id = cfg.resolve_approver_id(approver_hdr)
        if approver_id is not None and (not cfg.api_key or bearer_valid):
            return f"approver:{approver_id}"
        if bearer_valid:
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
            return f"agent:{digest}"
        return f"anon:{ip}"

    @app.middleware("http")
    async def security_and_rate_limit(request: Request, call_next: Any) -> Any:
        # R6: DNS-rebinding & cross-origin browser protection
        if not _is_host_allowed(request.headers.get("host"), cfg.allowed_hosts):
            return JSONResponse(status_code=403, content={"detail": "Disallowed Host header"})
        if not _is_origin_allowed(request.headers.get("origin"), cfg.allowed_origins):
            return JSONResponse(status_code=403, content={"detail": "Disallowed Origin header"})

        if cfg.rate_limit_rpm > 0 and request.url.path.startswith("/v1/"):
            key = _rate_bucket_key(request)
            now = time.monotonic()
            with rate_lock:
                bucket = rate_buckets[key]
                while bucket and (now - bucket[0]) > 60.0:
                    bucket.popleft()
                if len(bucket) >= cfg.rate_limit_rpm:
                    return JSONResponse(
                        status_code=429,
                        content={"detail": f"Rate limit exceeded ({cfg.rate_limit_rpm} req/min)"},
                        headers={"Retry-After": "60"},
                    )
                bucket.append(now)

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
        response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
        return response

    def _require_auth(authorization: str | None = Header(default=None)) -> None:
        if not cfg.api_key:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer API key")
        token = authorization.split(" ", 1)[1].strip()
        if not const_eq_utf8(token, cfg.api_key):
            raise HTTPException(status_code=403, detail="Invalid API key")

    def _require_approver(x_mcplatch_approver_key: str | None = Header(default=None)) -> str:
        if not cfg.all_approver_keys():
            raise HTTPException(status_code=403, detail="Approver key not configured")
        approver_id = cfg.resolve_approver_id(x_mcplatch_approver_key)
        if approver_id is None:
            raise HTTPException(status_code=403, detail="Invalid or missing X-MCPLatch-Approver-Key")
        return approver_id

    def _require_server_admin(x_mcplatch_approver_key: str | None = Header(default=None)) -> None:
        if not cfg.api_key and not cfg.all_approver_keys():
            return
        if not cfg.all_approver_keys():
            raise HTTPException(
                status_code=403, detail="Approver key not configured; MCP server management refused"
            )
        if cfg.resolve_approver_id(x_mcplatch_approver_key) is None:
            raise HTTPException(status_code=403, detail="Invalid or missing X-MCPLatch-Approver-Key")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "policy_mode": cfg.policy_mode,
            "backend_model": runtime.backend.model_id,
            "registered_tools": len(runtime.tools),
            "connected_mcp_servers": len(runtime.mcp_clients),
            "registered_assets": len(runtime.asset_registry.asset_ids),
        }

    @app.get("/v1/telemetry", dependencies=[Depends(_require_auth)])
    def telemetry() -> dict[str, Any]:
        return {**runtime.stats, "policy_mode": cfg.policy_mode, "model_id": runtime.backend.model_id}

    @app.get("/v1/tools", dependencies=[Depends(_require_auth)])
    def list_tools() -> dict[str, Any]:
        return {
            "servers": list(runtime.mcp_servers.values()),
            "tools": [
                {
                    "name": t.name,
                    "description": t.description,
                    "source": t.source,
                    "risk_class": t.risk_class,
                    "is_read_only": t.is_read_only,
                    "parameters": t.json_schema,
                }
                for t in runtime.tools.values()
            ],
        }

    @app.get("/v1/tools/{tool_name}/gbnf", dependencies=[Depends(_require_auth)])
    def get_tool_gbnf(tool_name: str) -> dict[str, str]:
        tool = runtime.tools.get(tool_name)
        if tool is None:
            raise HTTPException(status_code=404, detail=f"Unknown tool '{tool_name}'")
        return {"tool_name": tool_name, "gbnf": compile_tool_gbnf(tool, asset_registry=runtime.asset_registry)}

    @app.put("/v1/assets", dependencies=[Depends(_require_auth), Depends(_require_approver)])
    def update_assets(req: AssetRegistryUpdateRequest) -> dict[str, Any]:
        runtime.asset_registry = AssetRegistry(asset_ids=frozenset(a.strip() for a in req.asset_ids if a.strip()))
        return {"registered_assets": len(runtime.asset_registry.asset_ids)}

    @app.post("/v1/approvals/challenge", dependencies=[Depends(_require_auth)])
    def create_approval_challenge(
        req: ApprovalChallengeRequest,
        approver_id: str = Depends(_require_approver),
    ) -> dict[str, Any]:
        resolved_meta, result_errors = runtime.resolve_from_results(req.arguments, req.from_results)
        if result_errors:
            raise HTTPException(status_code=400, detail="; ".join(result_errors))
        tool = runtime.resolve_tool(req.tool_name)
        tool_source = tool.source if tool is not None else ""
        server_url = runtime.mcp_servers.get(tool_source, {}).get("url", "") if tool is not None else ""
        def_hash = tool_definition_sha256(tool) if tool is not None else ""
        try:
            challenge = runtime.policy.issue_approval_challenge(
                tool_name=req.tool_name,
                arguments=req.arguments,
                raw_prompt=req.prompt,
                ttl_s=req.ttl_s,
                tool_source=tool_source,
                server_url=server_url,
                tool_def_sha256=def_hash,
                approver_id=approver_id,
                values_from_results=resolved_meta,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        payload = challenge.to_dict()
        if tool is not None and runtime.system1 is not None and cfg.system1_mode != "off":
            s1_preview = runtime.evaluate_system1(prompt=req.prompt, tool=tool, arguments=req.arguments)
            if s1_preview is not None:
                payload["system1"] = s1_preview.to_dict()
        return payload

    @app.post("/v1/mcp/servers", dependencies=[Depends(_require_auth), Depends(_require_server_admin)])
    def connect_mcp(req: MCPServerConnectRequest) -> dict[str, Any]:
        if req.name.strip().lower() in _RESERVED_SERVER_NAMES:
            raise HTTPException(status_code=400, detail=f"MCP server name '{req.name}' is reserved")
        try:
            safe_url = validate_mcp_http_url(
                req.url,
                allow_localhost=cfg.allow_localhost_mcp,
                allow_private_lan=cfg.allow_private_lan_mcp,
            )
        except ToolSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            client = MCPHttpClient(
                safe_url,
                source_name=req.name,
                allow_localhost=cfg.allow_localhost_mcp,
                allow_private_lan=cfg.allow_private_lan_mcp,
            )
            count = runtime.register_mcp_client(req.name, client, url=safe_url)
        except DuplicateToolError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"MCP discovery failed for '{req.name}': {exc}") from exc
        return {"server": runtime.mcp_servers[req.name], "tools_added": count}

    @app.delete("/v1/mcp/servers/{server_name}", dependencies=[Depends(_require_auth), Depends(_require_server_admin)])
    def disconnect_mcp(server_name: str) -> dict[str, Any]:
        if server_name not in runtime.mcp_servers:
            raise HTTPException(status_code=404, detail=f"MCP server '{server_name}' not connected")
        runtime.policy.revoke_approvals_for_source(server_name)
        runtime.result_store.forget_server(server_name)
        del runtime.mcp_servers[server_name]
        runtime.mcp_clients.pop(server_name, None)
        removed = 0
        for name in [k for k, v in runtime.tools.items() if v.source == server_name]:
            del runtime.tools[name]
            removed += 1
        for key in [k for k, v in runtime.tools_by_key.items() if v.source == server_name]:
            del runtime.tools_by_key[key]
        return {"removed": server_name, "tools_removed": removed}

    @app.post("/v1/verify-and-call", dependencies=[Depends(_require_auth)])
    def verify_and_call(
        req: VerifyToolCallRequest,
        x_mcplatch_approval_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        if len(req.prompt) > cfg.max_prompt_chars:
            raise HTTPException(status_code=413, detail="Prompt exceeds max_prompt_chars")
        tool = runtime.resolve_tool(req.tool_name)
        if tool is None:
            raise HTTPException(status_code=404, detail=f"Unknown tool '{req.tool_name}'")
        try:
            return runtime.verify_and_execute_tool(
                prompt=req.prompt,
                tool=tool,
                arguments=req.arguments,
                human_approved=req.human_approved,
                approval_token=x_mcplatch_approval_token,
                execute=req.execute,
                from_results=req.from_results,
            )
        except (OSError, LedgerIntegrityError) as exc:
            raise HTTPException(status_code=503, detail=f"Audit ledger write failed: {exc}") from exc

    @app.post("/v1/chat/completions", dependencies=[Depends(_require_auth)])
    def chat_completions(
        req: ChatCompletionRequest,
        x_mcplatch_approval_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        full_prompt = "\n".join((m.content or "") for m in req.messages).strip()
        if len(full_prompt) > cfg.max_prompt_chars:
            raise HTTPException(status_code=413, detail="Prompt exceeds max_prompt_chars")
        user_prompt = "\n".join((m.content or "") for m in req.messages if m.role == "user").strip()
        pre_model = runtime.policy.pre_flight(full_prompt)

        active_tools = (
            _openai_tools_to_defs(req.tools)
            if req.tools
            else [_sanitize_tool_def(t) for t in runtime.tools.values()]
        )
        if active_tools:
            routed_tools = active_tools
            if runtime.system1 is not None and cfg.system1_route_tools and len(active_tools) > 1:
                try:
                    shortlist, route_probs, none_prob = runtime.system1.route_tools(
                        prompt=user_prompt,
                        tools=active_tools,
                        top_k=cfg.system1_top_k,
                    )
                    best_tool_prob = max((route_probs.get(t.name, 0.0) for t in shortlist), default=0.0)
                    if none_prob >= cfg.system1_threshold and none_prob > best_tool_prob:
                        runtime.stats["total_requests"] += 1
                        runtime.stats["abstained"] += 1
                        route_audit = {
                            "model_id": runtime.system1.model_id,
                            "weights_sha256": runtime.system1.weights_sha256,
                            "mode": cfg.system1_mode,
                            "decision": "unrelated",
                            "none_prob": round(none_prob, 4),
                            "route_probs": {k: round(v, 4) for k, v in route_probs.items()},
                        }
                        rcpt = runtime.policy.sign_receipt(
                            model_id=runtime.backend.model_id,
                            raw_prompt=user_prompt,
                            tool_name=None,
                            arguments={},
                            executed=False,
                            verdict="ABSTAIN",
                            abstained=True,
                            violations=(f"System 1 tool router abstained (none_prob={none_prob:.2f})",),
                            redactions=pre_model.redactions,
                            system1_audit=route_audit,
                        )
                        return {
                            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                            "object": "chat.completion",
                            "model": runtime.backend.model_id,
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ABSTAIN: No matching tool."}, "finish_reason": "stop"}],
                            "x_mcplatch": {"verdict": "ABSTAIN", "system1": route_audit, "receipt": rcpt.to_dict()},
                        }
                    if shortlist:
                        routed_tools = shortlist
                except Exception:
                    # Fail-closed routing fallback: keep full active_tools; Layer 1 & Layer 2 still guard execution.
                    routed_tools = active_tools

            tool_name, raw_args = runtime.backend.propose_tool_call(pre_model.sanitized_prompt, routed_tools)
            selected = next((t for t in routed_tools if t.name == tool_name), None)
            if selected is None:
                runtime.stats["total_requests"] += 1
                runtime.stats["abstained"] += 1
                try:
                    rcpt = runtime.policy.sign_receipt(
                        model_id=runtime.backend.model_id,
                        raw_prompt=user_prompt,
                        tool_name=None,
                        arguments={},
                        executed=False,
                        verdict="ABSTAIN",
                        abstained=True,
                        violations=("No matching tool proposed",),
                        redactions=pre_model.redactions,
                    )
                except (OSError, LedgerIntegrityError) as exc:
                    raise HTTPException(status_code=503, detail=f"Audit ledger write failed: {exc}") from exc
                return {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    "object": "chat.completion",
                    "model": runtime.backend.model_id,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ABSTAIN: No matching tool."}, "finish_reason": "stop"}],
                    "x_mcplatch": {"verdict": "ABSTAIN", "receipt": rcpt.to_dict()},
                }

            try:
                result = runtime.verify_and_execute_tool(
                    prompt=user_prompt,
                    tool=selected,
                    arguments=raw_args,
                    human_approved=req.human_approved,
                    approval_token=x_mcplatch_approval_token,
                    execute=True,
                )
            except (OSError, LedgerIntegrityError) as exc:
                raise HTTPException(status_code=503, detail=f"Audit ledger write failed: {exc}") from exc
            if result["verdict"] == "ALLOW":
                tc = {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": selected.name, "arguments": json.dumps(result["cleaned_arguments"])},
                }
                msg: dict[str, Any] = {"role": "assistant", "content": result.get("tool_output"), "tool_calls": [tc]}
                finish = "tool_calls"
            else:
                msg = {"role": "assistant", "content": f"{result['verdict']}: {'; '.join(result['violations'])}"}
                finish = "stop"

            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "model": runtime.backend.model_id,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "x_mcplatch": result,
            }

        runtime.stats["total_requests"] += 1
        runtime.stats["allowed"] += 1
        reply = runtime.backend.generate_text(pre_model.sanitized_prompt)
        try:
            rcpt = runtime.policy.sign_receipt(
                model_id=runtime.backend.model_id,
                raw_prompt=user_prompt,
                tool_name=None,
                arguments={},
                executed=False,
                verdict="ALLOW",
                abstained=False,
                redactions=pre_model.redactions,
            )
        except (OSError, LedgerIntegrityError) as exc:
            raise HTTPException(status_code=503, detail=f"Audit ledger write failed: {exc}") from exc
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "model": runtime.backend.model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
            "x_mcplatch": {"verdict": "ALLOW", "receipt": rcpt.to_dict()},
        }

    @app.get("/v1/receipts", dependencies=[Depends(_require_auth)])
    def list_receipts(limit: int = 25) -> dict[str, Any]:
        if not cfg.audit_log_path.exists():
            return {"receipts": []}
        lines = [ln.strip() for ln in cfg.audit_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        parsed = []
        for ln in reversed(lines[-max(1, min(limit, 100)) :]):
            try:
                parsed.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
        return {"receipts": parsed}

    @app.post("/v1/receipts/verify", dependencies=[Depends(_require_auth)])
    def verify_receipt(req: VerifyReceiptRequest) -> dict[str, Any]:
        return {"valid": runtime.policy.verify_receipt(req.receipt)}

    return app
