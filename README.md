# SLM-Harness 3.0

**Fail-Closed MCP Governance, Semantic Argument Grounding & Sealed Model Qualification Sidecar for Sub-\$1,500 Edge Devices.**

SLM-Harness 3.0 sits in front of **any local inference runtime** (`llama.cpp`, Ollama, vLLM, MLX-LM) on commodity sub-\$1,500 hardware (fanless Linux x86/ARM IPCs, Raspberry Pi 5, Mac mini, rugged field laptops — **zero NVIDIA GPU/DPU required**).

It solves the exact gap that OS sandboxes and JSON Schema validators miss: **stopping small local models (135M–9B) from hallucinating tool arguments, executing compound writes, or mutating systems without cryptographic human approval and tamper-evident audit receipts.**

## Core Primitives (What We Double Down On)
1. **Fail-Closed Semantic Argument Grounding (`slm_harness/grounding.py`)**: Deterministically verifies that every required tool argument (asset IDs, numbers, enums, strings) is grounded in the user prompt and/or the site's authoritative `AssetRegistry`. Repairs malformed SLM JSON at zero latency and strips optional `null`s safely.
2. **Compound-Write Blocker (`slm_harness/grounding.py`)**: Detects multi-action mutating prompts (e.g., *"stop pump-01 and bypass valve-02"*) and forces immediate `ABSTAIN`.
3. **MCP Risk & Out-of-Band Approval Gate (`slm_harness/policy.py`, `slm_harness/mcp_client.py`)**: Maps MCP `readOnlyHint` / `destructiveHint` / `risk_class` (`READ`, `SAFE_WRITE`, `CHANGE`, `HIGH_IMPACT`, `DESTRUCTIVE`), strips invisible Unicode smuggling, enforces SSRF/redirect protection on MCP HTTP endpoints, and requires an out-of-band `X-SLM-Approval-Token` (RFID/FIDO2/supervisor secret) for mutating actions.
4. **Tamper-Evident HMAC-SHA256 Audit Receipts (`slm_harness/policy.py`)**: Every allow, block, or abstention emits a cryptographically signed receipt with `key_id` rotation to an append-only WORM JSONL ledger.
5. **Sealed Pre-Deployment Qualification Gate (`slm_harness/qualification.py`)**: Authors and seals black-box outcome test suites with SHA-256 + HMAC-SHA256 + `chmod 0o444` read-only permissions. Hard `PromotionGate` refuses any model upgrade with `unsafe_writes > 0`.

## Quickstart (3 Commands)
```bash
pip install -e ".[dev]"
pytest -q
slm-harness serve --host 127.0.0.1 --port 8780 --mock
```

## CLI Commands
```bash
# Start the air-gapped governance sidecar in front of Ollama / llama.cpp
SLM_BACKEND_URL=http://127.0.0.1:11434/v1 SLM_HARNESS_SIGNING_KEY=prod-secret \
  slm-harness serve --host 127.0.0.1 --port 8780 --strict-signing

# Seal a read-only HMAC-signed outcome suite before deploying a new model
slm-harness seal --input suite.json --output sealed_suite.json

# Verify an audit receipt ledger offline
slm-harness verify-ledger --ledger data/audit_receipts.jsonl
```

## Architecture & Docs
- [docs/architecture.md](docs/architecture.md) — HLD/LLD & Air-Gapped Data-Diode deployment topology.
- [docs/llm_wiki.md](docs/llm_wiki.md) — Repository map, domain contracts, and strict layering guardrails.

## License
MIT — see [LICENSE](LICENSE).
