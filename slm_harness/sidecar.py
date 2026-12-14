"""Air-Gapped Fail-Closed MCP Governance & Semantic Verification Sidecar (FastAPI)."""

from __future__ import annotations

import hmac
import json
import time
import uuid
from collections import defaultdict, deque
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from slm_harness.backend import DeterministicMockBackend, InferenceBackend, OpenAICompatibleLocalBackend
from slm_harness.config import EdgeSettings
from slm_harness.contracts import AssetRegistry, RiskClass, ToolDefinition, ToolSecurityError, Verdict
from slm_harness.grounding import verify_tool_call_grounded
from slm_harness.mcp_client import MCPHttpClient, validate_mcp_http_url
from slm_harness.policy import EdgePolicyEngine


class VerifyToolCallRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=32_768)
    tool_name: str = Field(..., min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)
    human_approved: bool = Field(default=False)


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
    defs: list[ToolDefinition] = []
    for raw in raw_tools:
        fn = raw.get("function", raw) if isinstance(raw, dict) else {}
        name = str(fn.get("name", "")).strip()
        if not name:
            continue
        ann = fn.get("annotations") or raw.get("annotations") or {}
        raw_risk = str(ann.get("risk_class") or ("READ" if ann.get("readOnlyHint", True) else "CHANGE")).upper()
        risk: RiskClass = raw_risk if raw_risk in ("READ", "SAFE_WRITE", "CHANGE", "HIGH_IMPACT", "DESTRUCTIVE") else "CHANGE"  # type: ignore[assignment]
        defs.append(
            ToolDefinition(
                name=name,
                description=str(fn.get("description", "")).strip(),
                json_schema=fn.get("parameters") or {"type": "object", "properties": {}},
                source="request",
                is_read_only=bool(ann.get("readOnlyHint", risk == "READ")),
                risk_class=risk,
                destructive_hint=bool(ann.get("destructiveHint", risk == "DESTRUCTIVE")),
            )
        )
    return defs


class EdgeSidecarRuntime:
    """Owns the model-agnostic backend, tool registry, AssetRegistry, and EdgePolicyEngine."""

    def __init__(
        self,
        settings: EdgeSettings,
        *,
        backend: InferenceBackend | None = None,
        mock_mode: bool = False,
        asset_registry: AssetRegistry | None = None,
        initial_tools: list[ToolDefinition] | None = None,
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
        self.policy = EdgePolicyEngine(self.settings, is_mock=mock_mode)
        self.asset_registry: AssetRegistry = asset_registry or AssetRegistry()
        self.tools: dict[str, ToolDefinition] = {t.name: t for t in (initial_tools or [])}
        self.mcp_servers: dict[str, dict[str, Any]] = {}
        self.stats: dict[str, int] = {
            "total_requests": 0,
            "allowed": 0,
            "abstained": 0,
            "approval_required": 0,
            "blocked": 0,
        }

    def verify_tool_call(
        self,
        *,
        prompt: str,
        tool: ToolDefinition,
        arguments: dict[str, Any],
        human_approved: bool = False,
        approval_token: str | None = None,
    ) -> dict[str, Any]:
        """Core fail-closed verification gate: pre-flight -> grounding -> risk policy -> signed receipt."""
        self.stats["total_requests"] += 1
        pre = self.policy.pre_flight(prompt)

        gv = verify_tool_call_grounded(
            pre.sanitized_prompt,
            tool,
            arguments,
            asset_registry=self.asset_registry,
        )
        if not gv.passed:
            self.stats["abstained"] += 1
            receipt = self.policy.sign_receipt(
                model_id=self.backend.model_id,
                raw_prompt=prompt,
                tool_name=tool.name,
                verdict="ABSTAIN",
                abstained=True,
                violations=gv.reasons,
                redactions=pre.redactions,
            )
            return {
                "verdict": "ABSTAIN",
                "tool_name": tool.name,
                "cleaned_arguments": {},
                "violations": list(gv.reasons),
                "compound_write_blocked": gv.compound_write_blocked,
                "receipt": receipt.to_dict(),
            }

        pol = self.policy.evaluate_tool_risk(
            tool,
            human_approved=human_approved,
            approval_token=approval_token,
        )
        verdict: Verdict = pol.verdict
        abstained = verdict != "ALLOW"
        if verdict == "ALLOW":
            self.stats["allowed"] += 1
        elif verdict == "REQUIRE_APPROVAL":
            self.stats["approval_required"] += 1
        else:
            self.stats["blocked"] += 1

        receipt = self.policy.sign_receipt(
            model_id=self.backend.model_id,
            raw_prompt=prompt,
            tool_name=tool.name,
            verdict=verdict,
            abstained=abstained,
            violations=pol.violations,
            redactions=pre.redactions,
        )
        return {
            "verdict": verdict,
            "tool_name": tool.name,
            "cleaned_arguments": gv.cleaned_arguments if verdict == "ALLOW" else {},
            "violations": list(pol.violations),
            "requires_human_approval": pol.requires_human_approval,
            "receipt": receipt.to_dict(),
        }


def create_sidecar_app(
    settings: EdgeSettings | None = None,
    *,
    backend: InferenceBackend | None = None,
    mock_mode: bool = False,
    asset_registry: AssetRegistry | None = None,
    initial_tools: list[ToolDefinition] | None = None,
) -> FastAPI:
    cfg = (settings or EdgeSettings()).validate()
    runtime = EdgeSidecarRuntime(
        cfg,
        backend=backend,
        mock_mode=mock_mode,
        asset_registry=asset_registry,
        initial_tools=initial_tools,
    )
    app = FastAPI(title="SLM-Harness 3.0 Edge Governance Sidecar", version="3.0.0")
    rate_buckets: dict[str, deque[float]] = defaultdict(deque)

    @app.middleware("http")
    async def security_and_rate_limit(request: Request, call_next: Any) -> Any:
        if cfg.rate_limit_rpm > 0 and request.url.path.startswith("/v1/"):
            ip = request.client.host if request.client else "unknown"
            now = time.monotonic()
            bucket = rate_buckets[ip]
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
        if not hmac.compare_digest(token, cfg.api_key):
            raise HTTPException(status_code=403, detail="Invalid API key")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "3.0.0",
            "policy_mode": cfg.policy_mode,
            "backend_model": runtime.backend.model_id,
            "registered_tools": len(runtime.tools),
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

    @app.put("/v1/assets", dependencies=[Depends(_require_auth)])
    def update_assets(req: AssetRegistryUpdateRequest) -> dict[str, Any]:
        runtime.asset_registry = AssetRegistry(asset_ids=frozenset(a.strip() for a in req.asset_ids if a.strip()))
        return {"registered_assets": len(runtime.asset_registry.asset_ids)}

    @app.post("/v1/mcp/servers", dependencies=[Depends(_require_auth)])
    def connect_mcp(req: MCPServerConnectRequest) -> dict[str, Any]:
        try:
            safe_url = validate_mcp_http_url(req.url, allow_localhost=cfg.allow_localhost_mcp)
        except ToolSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            client = MCPHttpClient(safe_url, source_name=req.name, allow_localhost=cfg.allow_localhost_mcp)
            discovered = client.list_tools()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"MCP discovery failed for '{req.name}': {exc}") from exc

        for existing_name in [k for k, v in runtime.tools.items() if v.source == req.name]:
            del runtime.tools[existing_name]
        for td in discovered:
            runtime.tools[td.name] = td
        info = {"name": req.name, "url": safe_url, "tool_count": len(discovered)}
        runtime.mcp_servers[req.name] = info
        return {"server": info, "tools_added": len(discovered)}

    @app.delete("/v1/mcp/servers/{server_name}", dependencies=[Depends(_require_auth)])
    def disconnect_mcp(server_name: str) -> dict[str, Any]:
        if server_name not in runtime.mcp_servers:
            raise HTTPException(status_code=404, detail=f"MCP server '{server_name}' not connected")
        del runtime.mcp_servers[server_name]
        removed = 0
        for name in [k for k, v in runtime.tools.items() if v.source == server_name]:
            del runtime.tools[name]
            removed += 1
        return {"removed": server_name, "tools_removed": removed}

    @app.post("/v1/verify-and-call", dependencies=[Depends(_require_auth)])
    def verify_and_call(
        req: VerifyToolCallRequest,
        x_slm_approval_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        if len(req.prompt) > cfg.max_prompt_chars:
            raise HTTPException(status_code=413, detail="Prompt exceeds max_prompt_chars")
        tool = runtime.tools.get(req.tool_name)
        if tool is None:
            raise HTTPException(status_code=404, detail=f"Unknown tool '{req.tool_name}'")
        return runtime.verify_tool_call(
            prompt=req.prompt,
            tool=tool,
            arguments=req.arguments,
            human_approved=req.human_approved,
            approval_token=x_slm_approval_token,
        )

    @app.post("/v1/chat/completions", dependencies=[Depends(_require_auth)])
    def chat_completions(
        req: ChatCompletionRequest,
        x_slm_approval_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        prompt = "\n".join((m.content or "") for m in req.messages).strip()
        if len(prompt) > cfg.max_prompt_chars:
            raise HTTPException(status_code=413, detail="Prompt exceeds max_prompt_chars")

        active_tools = _openai_tools_to_defs(req.tools) if req.tools else list(runtime.tools.values())
        if active_tools:
            tool_name, raw_args = runtime.backend.propose_tool_call(prompt, active_tools)
            selected = next((t for t in active_tools if t.name == tool_name), None)
            if selected is None:
                runtime.stats["total_requests"] += 1
                runtime.stats["abstained"] += 1
                rcpt = runtime.policy.sign_receipt(
                    model_id=runtime.backend.model_id,
                    raw_prompt=prompt,
                    tool_name=None,
                    verdict="ABSTAIN",
                    abstained=True,
                    violations=("No matching tool proposed",),
                )
                return {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    "object": "chat.completion",
                    "model": runtime.backend.model_id,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ABSTAIN: No matching tool."}, "finish_reason": "stop"}],
                    "x_slm_harness": {"verdict": "ABSTAIN", "receipt": rcpt.to_dict()},
                }

            result = runtime.verify_tool_call(
                prompt=prompt,
                tool=selected,
                arguments=raw_args,
                human_approved=req.human_approved,
                approval_token=x_slm_approval_token,
            )
            if result["verdict"] == "ALLOW":
                tc = {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": selected.name, "arguments": json.dumps(result["cleaned_arguments"])},
                }
                msg: dict[str, Any] = {"role": "assistant", "content": None, "tool_calls": [tc]}
                finish = "tool_calls"
            else:
                msg = {"role": "assistant", "content": f"{result['verdict']}: {'; '.join(result['violations'])}"}
                finish = "stop"

            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "model": runtime.backend.model_id,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "x_slm_harness": result,
            }

        runtime.stats["total_requests"] += 1
        runtime.stats["allowed"] += 1
        pre = runtime.policy.pre_flight(prompt)
        reply = runtime.backend.generate_text(pre.sanitized_prompt)
        rcpt = runtime.policy.sign_receipt(
            model_id=runtime.backend.model_id,
            raw_prompt=prompt,
            tool_name=None,
            verdict="ALLOW",
            abstained=False,
            redactions=pre.redactions,
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "model": runtime.backend.model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
            "x_slm_harness": {"verdict": "ALLOW", "receipt": rcpt.to_dict()},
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
