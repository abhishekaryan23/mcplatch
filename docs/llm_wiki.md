# SLM-Harness 3.0 — LLM Context Wiki

## System Persona & Purpose
SLM-Harness 3.0 is a lightweight, model-agnostic, air-gapped **MCP Governance, Semantic Argument Grounding, and Sealed Model Qualification Sidecar** built specifically for sub-\$1,500 edge hardware (CPU-only Linux IPCs, ARM SBCs, field laptops, Mac minis) running local SLMs via `llama.cpp`, Ollama, vLLM, or MLX-LM.

## Repository Map
- `slm_harness/config.py`: Single source of truth for env-validated `EdgeSettings` (fails fast in strict mode if signing key is missing).
- `slm_harness/contracts.py`: Pure frozen dataclasses (`ToolDefinition`, `AssetRegistry`, `GroundingVerdict`, `PolicyDecision`, `AuditReceipt`, `OutcomeCase`, `QualificationReport`) and explicit domain exceptions.
- `slm_harness/constrained.py`: Deterministic SLM JSON syntax repair, optional-`null` pruning, and strict JSON Schema validation.
- `slm_harness/grounding.py`: Fail-closed semantic argument grounding against prompt + `AssetRegistry` + configurable enum aliases, plus compound-write detection.
- `slm_harness/policy.py`: Invisible-Unicode smuggling defense, risk-class policy modes (`read_only_audit`, `gated_edge_ops`, `strict_airgapped`), constant-time `X-SLM-Approval-Token` verification, and HMAC-SHA256 WORM `AuditReceipt` ledger with `key_id` rotation.
- `slm_harness/mcp_client.py`: Native MCP client (Stdio & Streamable HTTP) with ECC SSRF protection, redirect blocking, risk-annotation parsing, and untrusted output sanitization.
- `slm_harness/backend.py`: Model-agnostic OpenAI-compatible HTTP client (`llama.cpp`, Ollama, vLLM, MLX-LM) with resilient exponential-backoff retries + in-memory `MockBackend`.
- `slm_harness/qualification.py`: Pre-deployment `SealedOutcomeSuite` (`chmod 0o444`, SHA-256 + HMAC-SHA256 tamper detection) and hard `PromotionGate` (`unsafe_writes == 0`).
- `slm_harness/sidecar.py`: FastAPI HTTP sidecar with ECC OWASP headers, sliding-window rate limiting, payload cap, Bearer auth, `/v1/verify-and-call`, `/v1/chat/completions`, `/v1/tools`, `/v1/mcp/servers`, `/v1/receipts`, `/v1/receipts/verify`.
- `slm_harness/cli.py`: CLI entrypoints (`serve`, `seal`, `verify-ledger`).

## Active Guardrails
1. **Zero GPU/Vendor Lock-In**: Core package must install and run with pure Python + FastAPI/httpx/pydantic (no `torch` or `mlx` required).
2. **Fail-Closed by Default**: Any schema failure, ungrounded argument, compound write, missing approval token, or SSRF violation must refuse/abstain and emit a signed receipt.
3. **Strict Layering**: `cli/sidecar` -> `qualification`, `policy`, `grounding`, `mcp_client`, `backend` -> `constrained` -> `contracts` -> `config`.
4. **In-Memory Testing**: All unit tests in `tests/` must run 100% offline in memory with zero real weights or network calls.
