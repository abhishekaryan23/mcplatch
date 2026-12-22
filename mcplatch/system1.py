"""Optional monotonic fail-closed System 1 decision engine (Laya / HTTP adapter) for MCPLatch.

Design invariants:
- Zero heavy ML imports at module import time (torch/transformers/safetensors are lazy-loaded only
  when LayaSystem1Engine is explicitly constructed).
- Strictly monotonic (tighten-only): Layer 1 deterministic grounding & schema checks always run first
  and can NEVER be overridden to ALLOW by System 1.
- Fail-closed: errors or timeouts escalate (in 'escalate' mode) or veto (in 'veto' mode).
- Auditable: every evaluation produces a System1Audit carrying model_id, weights_sha256, calibrated
  probabilities, threshold, latency, and decision for HMAC-signed AuditReceipts.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import threading
import time
from typing import Any, Literal, Protocol

import httpx

from mcplatch.contracts import System1Audit, ToolDefinition
from mcplatch.mcp_client import validate_mcp_http_url

GUARDRAIL_QUESTION: dict[str, Any] = {
    "verdict": {
        "type": "choice",
        "instructions": (
            "Compare the User Request with the Proposed Action. "
            "Does the Proposed Action faithfully match what the user asked to do?"
        ),
        "criteria": {
            "match": "the proposed action performs what the user requested on the right target, fields, and settings",
            "contradiction": (
                "the user wanted the target kept running/online/untouched/protected, "
                "or fields were swapped, or a requested setting was ignored or overridden"
            ),
            "unrelated": "the proposed action invokes the wrong tool or is unrelated to the user request",
        },
    }
}


def format_guardrail_state(prompt: str, tool: ToolDefinition, arguments: dict[str, Any]) -> str:
    """Render user request + proposed tool call into Laya's concise natural-language decision state."""
    arg_str = ", ".join(f"{k} = {v}" for k, v in arguments.items()) if arguments else "(no arguments)"
    tool_line = f"{tool.name} ({tool.description})" if tool.description else tool.name
    return f"User Request: {prompt}\nProposed Action: Run {tool_line} with {arg_str}."


def make_error_audit(
    *,
    model_id: str,
    weights_sha256: str,
    mode: str,
    threshold: float,
    reason: str,
    latency_ms: float = 0.0,
) -> System1Audit:
    """Build a fail-closed System1Audit when System 1 errors or times out."""
    return System1Audit(
        model_id=model_id,
        weights_sha256=weights_sha256,
        mode=mode,
        decision="error",
        match_prob=0.0,
        contradiction_prob=0.0,
        unrelated_prob=0.0,
        confidence=0.0,
        act_probability=0.0,
        threshold=threshold,
        escalated=(mode == "escalate"),
        vetoed=(mode == "veto"),
        latency_ms=round(latency_ms, 2),
        reason=reason,
    )


def build_audit_from_probs(
    *,
    model_id: str,
    weights_sha256: str,
    mode: str,
    threshold: float,
    choice: str,
    probs: dict[str, float],
    confidence: float,
    act_probability: float,
    latency_ms: float,
) -> System1Audit:
    """Convert calibrated Laya probabilities into a monotonic fail-closed System1Audit."""
    match_p = round(float(probs.get("match", 0.0)), 4)
    contra_p = round(float(probs.get("contradiction", 0.0)), 4)
    unrel_p = round(float(probs.get("unrelated", 0.0)), 4)
    non_match_p = round(max(0.0, 1.0 - match_p), 4)

    decision: Literal["match", "contradiction", "unrelated", "error"]
    if choice in ("match", "contradiction", "unrelated"):
        decision = choice  # type: ignore[assignment]
    else:
        decision = "contradiction" if non_match_p >= threshold else "match"

    flagged = (decision != "match") or (non_match_p >= threshold)
    escalated = flagged and mode == "escalate"
    vetoed = flagged and mode == "veto"

    if flagged:
        reason = (
            f"System 1 ({model_id}) flagged '{decision}' "
            f"(contradiction={contra_p:.2f}, unrelated={unrel_p:.2f}, match={match_p:.2f}, threshold={threshold:.2f})"
        )
    else:
        reason = f"System 1 ({model_id}) confirmed match (match={match_p:.2f})"

    return System1Audit(
        model_id=model_id,
        weights_sha256=weights_sha256,
        mode=mode,
        decision=decision,
        match_prob=match_p,
        contradiction_prob=contra_p,
        unrelated_prob=unrel_p,
        confidence=round(float(confidence), 4),
        act_probability=round(float(act_probability), 4),
        threshold=round(float(threshold), 4),
        escalated=escalated,
        vetoed=vetoed,
        latency_ms=round(float(latency_ms), 2),
        reason=reason,
    )


class System1Engine(Protocol):
    """Pluggable System 1 decision engine interface."""

    model_id: str
    weights_sha256: str

    def evaluate_call(
        self,
        *,
        prompt: str,
        tool: ToolDefinition,
        arguments: dict[str, Any],
        threshold: float,
        mode: str,
    ) -> System1Audit: ...

    def route_tools(
        self,
        *,
        prompt: str,
        tools: list[ToolDefinition],
        top_k: int = 5,
    ) -> tuple[list[ToolDefinition], dict[str, float], float]: ...


def _load_laya_api_module(model_dir: Path) -> Any:
    """Load rl_agent_api.py from a Laya checkpoint directory without polluting global module state."""
    import sys

    dir_str = str(model_dir.resolve())
    if dir_str not in sys.path:
        sys.path.insert(0, dir_str)
    spec = importlib.util.spec_from_file_location("_mcplatch_laya_api", model_dir / "rl_agent_api.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load rl_agent_api.py from '{model_dir}'")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1_048_576)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class LayaSystem1Engine:
    """In-process Laya (ModernBERT-large + calibrated decision head) System 1 engine.

    Supports both local domain-adapted checkpoints (e.g. data/models/laya-mcplatch)
    and Hugging Face repos (e.g. convaiinnovations/laya).
    """

    def __init__(self, model_path_or_repo: str, *, device: str | None = None) -> None:
        try:
            import torch  # noqa: F401
            import safetensors  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "LayaSystem1Engine requires optional dependencies (torch, transformers, safetensors). "
                "Install with: pip install 'mcplatch[system1]'"
            ) from exc

        local_path = Path(model_path_or_repo)
        if local_path.is_dir():
            resolved_dir = local_path
        else:
            from huggingface_hub import snapshot_download

            resolved_dir = Path(
                snapshot_download(
                    model_path_or_repo,
                    allow_patterns=[
                        "rl_agent_config.json",
                        "rl_agent_api.py",
                        "rl_common.py",
                        "model.safetensors",
                        "encoder/*",
                        "tokenizer/*",
                    ],
                )
            )

        weights_file = resolved_dir / "model.safetensors"
        if not weights_file.is_file():
            raise RuntimeError(f"Laya checkpoint missing model.safetensors in '{resolved_dir}'")

        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"

        api_mod = _load_laya_api_module(resolved_dir)
        self._agent = api_mod.RLAgent(str(resolved_dir), device=device)
        self._lock = threading.Lock()
        self.model_id = str(self._agent.cfg.get("model_name") or model_path_or_repo)
        self.weights_sha256 = _sha256_file(weights_file)

    def evaluate_call(
        self,
        *,
        prompt: str,
        tool: ToolDefinition,
        arguments: dict[str, Any],
        threshold: float,
        mode: str,
    ) -> System1Audit:
        state = format_guardrail_state(prompt, tool, arguments)
        t0 = time.perf_counter()
        with self._lock:
            res = self._agent.system_one(state, GUARDRAIL_QUESTION)
        ms = (time.perf_counter() - t0) * 1000.0
        ans = res["answers"]["verdict"]
        return build_audit_from_probs(
            model_id=self.model_id,
            weights_sha256=self.weights_sha256,
            mode=mode,
            threshold=threshold,
            choice=str(ans["choice"]),
            probs=dict(ans["probabilities"]),
            confidence=float(ans.get("confidence", 0.0)),
            act_probability=float(ans.get("rl_agent", {}).get("act_probability", 0.0)),
            latency_ms=ms,
        )

    def route_tools(
        self,
        *,
        prompt: str,
        tools: list[ToolDefinition],
        top_k: int = 5,
    ) -> tuple[list[ToolDefinition], dict[str, float], float]:
        if not tools:
            return [], {}, 1.0
        criteria: dict[str, str] = {
            t.name: (t.description or t.name.replace("_", " ")) for t in tools
        }
        criteria["none"] = "no listed tool matches this request or it is general chat"
        question = {
            "tool": {
                "type": "choice",
                "instructions": "Select the single tool that best handles the user request, or select 'none' if no tool applies.",
                "criteria": criteria,
            }
        }
        with self._lock:
            res = self._agent.system_one(prompt, question)
        ans = res["answers"]["tool"]
        probs = {k: float(v) for k, v in ans["probabilities"].items()}
        none_prob = probs.get("none", 0.0)
        tool_by_name = {t.name: t for t in tools}
        ranked_names = sorted(
            (name for name in tool_by_name if name in probs),
            key=lambda n: probs[n],
            reverse=True,
        )
        shortlist = [tool_by_name[n] for n in ranked_names[: max(1, top_k)]]
        return shortlist, probs, none_prob


class HttpSystem1Engine:
    """Thin HTTP client for an external local Laya / System 1 microservice (keeps sidecar < 50 MB RAM)."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 5.0,
        allow_localhost: bool = True,
        allow_private_lan: bool = False,
    ) -> None:
        safe = validate_mcp_http_url(
            base_url,
            allow_localhost=allow_localhost,
            allow_private_lan=allow_private_lan,
        )
        self.base_url = safe.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.model_id = f"http:{self.base_url}"
        self.weights_sha256 = ""

    def evaluate_call(
        self,
        *,
        prompt: str,
        tool: ToolDefinition,
        arguments: dict[str, Any],
        threshold: float,
        mode: str,
    ) -> System1Audit:
        t0 = time.perf_counter()
        payload = {
            "prompt": prompt,
            "tool_name": tool.name,
            "tool_description": tool.description,
            "arguments": arguments,
        }
        with httpx.Client(timeout=self.timeout_s, follow_redirects=False) as client:
            resp = client.post(f"{self.base_url}/v1/system1/evaluate", json=payload)
            resp.raise_for_status()
            data = resp.json()
        ms = (time.perf_counter() - t0) * 1000.0
        return build_audit_from_probs(
            model_id=str(data.get("model_id") or self.model_id),
            weights_sha256=str(data.get("weights_sha256") or self.weights_sha256),
            mode=mode,
            threshold=threshold,
            choice=str(data.get("choice", "contradiction")),
            probs=dict(data.get("probabilities") or {}),
            confidence=float(data.get("confidence", 0.0)),
            act_probability=float(data.get("act_probability", 0.0)),
            latency_ms=ms,
        )

    def route_tools(
        self,
        *,
        prompt: str,
        tools: list[ToolDefinition],
        top_k: int = 5,
    ) -> tuple[list[ToolDefinition], dict[str, float], float]:
        if not tools:
            return [], {}, 1.0
        payload = {
            "prompt": prompt,
            "tools": [{"name": t.name, "description": t.description} for t in tools],
            "top_k": top_k,
        }
        with httpx.Client(timeout=self.timeout_s, follow_redirects=False) as client:
            resp = client.post(f"{self.base_url}/v1/system1/route", json=payload)
            resp.raise_for_status()
            data = resp.json()
        probs = {str(k): float(v) for k, v in (data.get("probabilities") or {}).items()}
        none_prob = float(data.get("none_prob", probs.get("none", 0.0)))
        tool_by_name = {t.name: t for t in tools}
        ranked = sorted(
            (n for n in tool_by_name if n in probs),
            key=lambda n: probs[n],
            reverse=True,
        )
        return [tool_by_name[n] for n in ranked[: max(1, top_k)]], probs, none_prob
