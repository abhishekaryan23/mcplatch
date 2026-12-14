"""Model-agnostic local inference backend adapter (llama.cpp / Ollama / vLLM / MLX-LM + Mock)."""

from __future__ import annotations

import json
import random
import re
import time
from typing import Any, Protocol

import httpx

from slm_harness.contracts import BackendError, ToolDefinition


class InferenceBackend(Protocol):
    """Protocol implemented by any local inference runtime sitting behind SLM-Harness 3.0."""

    model_id: str

    def propose_tool_call(
        self,
        prompt: str,
        tools: list[ToolDefinition],
    ) -> tuple[str | None, dict[str, Any]]:
        """Propose a (tool_name, raw_arguments) pair for a user prompt."""
        ...

    def generate_text(self, prompt: str, *, system_prompt: str | None = None, max_tokens: int = 256) -> str:
        """Generate a plain text response when no tools are attached."""
        ...


class OpenAICompatibleLocalBackend:
    """Connects to any local OpenAI-compatible runtime (Ollama, llama.cpp server, vLLM, MLX-LM)."""

    def __init__(
        self,
        base_url: str,
        model_id: str,
        *,
        timeout_s: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        last_exc: Exception | None = None
        url = f"{self.base_url}/chat/completions"
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.post(url, json=payload)
                    resp.raise_for_status()
                    return dict(resp.json())
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep((0.25 * (2**attempt)) + random.uniform(0.0, 0.1))
        raise BackendError(f"Local backend {url} failed after {self.max_retries + 1} attempts: {last_exc}")

    def propose_tool_call(
        self,
        prompt: str,
        tools: list[ToolDefinition],
    ) -> tuple[str | None, dict[str, Any]]:
        if not tools:
            return None, {}
        tool_spec = [t.to_openai_dict() for t in tools]
        data = self._post_chat(
            {
                "model": self.model_id,
                "temperature": 0.0,
                "messages": [
                    {
                        "role": "system",
                        "content": "Select the single best tool and extract ONLY arguments explicitly stated in the prompt.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "tools": tool_spec,
            }
        )
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        calls = msg.get("tool_calls") or []
        if not calls:
            return None, {}
        fn = calls[0].get("function") or {}
        name = str(fn.get("name") or "").strip() or None
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args)
            except json.JSONDecodeError:
                raw_args = {}
        return name, raw_args if isinstance(raw_args, dict) else {}

    def generate_text(self, prompt: str, *, system_prompt: str | None = None, max_tokens: int = 256) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        data = self._post_chat(
            {
                "model": self.model_id,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "messages": messages,
            }
        )
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        return str(msg.get("content") or "")


class DeterministicMockBackend:
    """Zero-weight, in-memory backend for offline testing and air-gapped CI qualification."""

    def __init__(self, model_id: str = "mock-edge-4b") -> None:
        self.model_id = model_id

    def propose_tool_call(
        self,
        prompt: str,
        tools: list[ToolDefinition],
    ) -> tuple[str | None, dict[str, Any]]:
        if not tools:
            return None, {}
        p_low = prompt.lower()
        p_tokens = set(re.findall(r"[a-z0-9]+", p_low))

        best_tool: ToolDefinition | None = None
        best_score = 0
        for td in tools:
            t_tokens = set(re.findall(r"[a-z0-9]+", f"{td.name} {td.description}".lower()))
            overlap = len(p_tokens & t_tokens)
            if overlap > best_score:
                best_score = overlap
                best_tool = td

        if best_tool is None or best_score == 0:
            return None, {}

        args: dict[str, Any] = {}
        props = best_tool.json_schema.get("properties") or {}
        for pname, pschema in props.items():
            if not isinstance(pschema, dict):
                continue
            if "enum" in pschema:
                for ev in pschema["enum"]:
                    if str(ev).lower() in p_low:
                        args[pname] = ev
                        break
            elif pschema.get("type") in ("integer", "number"):
                m = re.search(rf"{re.escape(pname)}\s*[:=]\s*(\d+(?:\.\d+)?)", prompt, re.IGNORECASE)
                if m:
                    raw_num = m.group(1)
                    args[pname] = float(raw_num) if "." in raw_num else int(raw_num)
            elif pschema.get("type") == "string":
                m = re.search(rf"{re.escape(pname)}\s*[:=]\s*([^\s,;]+)", prompt, re.IGNORECASE)
                if m:
                    args[pname] = m.group(1)
                else:
                    asset_m = re.search(r"\b[A-Za-z]+-\d+[A-Za-z0-9-]*\b", prompt)
                    if asset_m:
                        args[pname] = asset_m.group(0)
        return best_tool.name, args

    def generate_text(self, prompt: str, *, system_prompt: str | None = None, max_tokens: int = 256) -> str:
        return f"[MOCK {self.model_id}] Verified edge response ({len(prompt)} chars)."
