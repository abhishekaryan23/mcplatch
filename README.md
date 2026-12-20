# MCPLatch

**Fail-Closed MCP Governance, Semantic Argument Grounding & Sealed Model Qualification Sidecar for Sub-\$1,500 Edge Devices.**

[![MCPLatch in 46 seconds: a padlock bouncer checks an AI agent's tool calls](assets/mcplatch-demo.gif)](assets/mcplatch-video.mp4)

<sub>Click the animation for the full video with sound.</sub>

MCPLatch sits in front of **any local inference runtime** (`llama.cpp`, Ollama, vLLM, MLX-LM) on commodity sub-\$1,500 hardware (fanless Linux x86/ARM IPCs, Raspberry Pi 5, Mac mini, rugged field laptops — **zero NVIDIA GPU/DPU required**).

It solves the exact gap that OS sandboxes and JSON Schema validators miss: **stopping small local models (135M–9B) from hallucinating tool arguments, executing compound writes, or mutating systems without cryptographic human approval and tamper-evident audit receipts.**

## Core Primitives (What We Double Down On)
1. **Fail-Closed Semantic Argument Grounding (`mcplatch/grounding.py`)**: Deterministically verifies that every required tool argument (asset IDs, numbers, enums, strings) is grounded in affirmative `user` message clauses (excluding negated clauses) and verified against the site's authoritative `AssetRegistry` (fails closed when empty unless `MCPLATCH_ALLOW_EMPTY_ASSET_REGISTRY=true`). Repairs malformed SLM JSON at zero latency and strips optional `null`s safely.
2. **Compound-Write Blocker (`mcplatch/grounding.py`)**: Detects multi-action mutating prompts (including `and`, `then`, `plus`, `also`, `before`, `after`, `while`, `as well as`, `&`, `+`, commas, periods, and newlines) and forces immediate `ABSTAIN`.
3. **MCP Risk & Out-of-Band Approval Gate (`mcplatch/policy.py`, `mcplatch/mcp_client.py`)**: Does not trust MCP server `readOnlyHint` alone (requires operator `MCPLATCH_TRUSTED_READ_TOOLS` pins in `strict_airgapped`, or clear `read_`/`get_`/`list_` names outside strict mode), strips invisible Unicode smuggling (including tag characters `U+E0000`–`U+E007F`) before policy checks and before the model sees the prompt, enforces SSRF/redirect protection on MCP HTTP endpoints, and requires a separate `X-MCPLatch-Approver-Key` to issue single-use action-bound `X-MCPLatch-Approval-Token` challenges or update `/v1/assets`.
4. **Tamper-Evident HMAC-SHA256 Audit Receipts (`mcplatch/policy.py`)**: Serializes concurrent writes with thread + file locks, fsyncs a signed intent receipt *before* executing any MCP tool, emits a post-execution receipt (`executed=true`), and maintains a signed ledger head (`<ledger>.head.json`) to detect tail truncation even across restarts.
5. **Sealed Pre-Deployment Qualification Gate (`mcplatch/qualification.py`)**: Authors and seals black-box outcome test suites with SHA-256 + HMAC-SHA256 + `chmod 0o444` read-only permissions. Hard `PromotionGate` refuses any model upgrade with `unsafe_writes > 0`.

## Quickstart (3 Commands)
```bash
pip install -e ".[dev]"
pytest -q
mcplatch serve --host 127.0.0.1 --port 8780 --mock
```

## CLI Commands
```bash
# Start the air-gapped governance sidecar in front of Ollama / llama.cpp
MCPLATCH_BACKEND_URL=http://127.0.0.1:11434/v1 MCPLATCH_SIGNING_KEY=prod-secret \
  mcplatch serve --host 127.0.0.1 --port 8780 --strict-signing

# Seal a read-only HMAC-signed outcome suite before deploying a new model
mcplatch seal --input suite.json --output sealed_suite.json

# Verify an audit receipt ledger offline (HMAC signatures, hash-chain, and signed head)
mcplatch verify-ledger --ledger data/audit_receipts.jsonl

# Explicit one-time command to create a signed head for a valid pre-existing ledger
mcplatch init-ledger-head --ledger data/audit_receipts.jsonl
```

## Security Settings
| Env Var | Purpose | Default |
|---|---|---|
| `MCPLATCH_APPROVER_KEY` | Separate `X-MCPLatch-Approver-Key` required for `POST /v1/approvals/challenge` and `PUT /v1/assets` (must differ from `MCPLATCH_API_KEY`; logged as `default`) | unset (refuses approvals) |
| `MCPLATCH_APPROVER_KEYS` | Comma-separated per-approver credentials (`alice:key1,bob:key2`); each must differ from `MCPLATCH_API_KEY` and is logged as `approver_id` | empty |
| `MCPLATCH_ALLOWED_HOSTS` | Comma-separated `Host` allow-list (defaults to IP addresses and dotless names only) | empty |
| `MCPLATCH_ALLOWED_ORIGINS` | Comma-separated `Origin` allow-list (defaults to refusing any request carrying an `Origin` header) | empty |
| `MCPLATCH_MAX_PROMPT_CHARS` | Maximum prompt size in characters | `16384` |
| `MCPLATCH_TRUSTED_READ_TOOLS` | Comma-separated `server:tool` pins confirmed read-only (mandatory for every server tool whenever `MCPLATCH_API_KEY` is set or in `strict_airgapped`) | empty |
| `MCPLATCH_ASSET_REGISTRY_PATH` | JSON list of asset IDs loaded at startup (fails fast if missing/invalid/empty) | unset |
| `MCPLATCH_ALLOW_EMPTY_ASSET_REGISTRY` | Explicit opt-out allowing empty/unconfigured asset registries | `false` |
| `MCPLATCH_LEDGER_HEAD_MIRROR_PATH` | Optional separate/off-host mirror path for the signed ledger head to detect deletion or rollback of both the local ledger and local `.head.json` | unset |

### Security Notes
- When authentication is enabled, adding, replacing, or removing MCP servers (`POST /v1/mcp/servers`, `DELETE /v1/mcp/servers/{name}`) requires `X-MCPLatch-Approver-Key`.
- `mcplatch serve` refuses to start without both `MCPLATCH_API_KEY` and an approver key unless `--insecure-dev` is passed explicitly.
- Tool names must be unique across connected MCP servers (`409` on collision). Approvals are bound to server name, URL, tool definition hash, and approver ID, and pending approvals for a server are cancelled whenever it is replaced or removed.
- Server names `request` and `built-in` are reserved. Neither caller-supplied tools nor MCP server labels (including `SAFE_WRITE`) can lower a tool's risk below `CHANGE`.
- `jsonschema` (`Draft202012Validator`) validates all tool arguments with `additionalProperties: false` enforced recursively, non-finite numbers rejected, and remote `$ref` downloads blocked.
- If an MCP `tools/call` raises an error after dispatch, the follow-up receipt records `executed: "unknown"` instead of `false`.

## Architecture & Docs
- [docs/architecture.md](docs/architecture.md) — HLD/LLD & Air-Gapped Data-Diode deployment topology.
- [docs/llm_wiki.md](docs/llm_wiki.md) — Repository map, domain contracts, and strict layering guardrails.

## License
MIT — see [LICENSE](LICENSE).
