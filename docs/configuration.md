# Configuration

MCPLatch reads its settings from environment variables when it starts, and stops with an error if one is invalid. `mcplatch init` creates a `.env` file with new keys, and `mcplatch serve --env-file .env` loads it. `./start.sh` does that for you. A variable that is already set wins over the file.

## Keys

`mcplatch serve` needs an API key and at least one approver key, unless you pass `--insecure-dev` for local testing.

| Variable | Purpose | Default |
|---|---|---|
| `MCPLATCH_API_KEY` | Key the agent sends as `Authorization: Bearer ...` | unset |
| `MCPLATCH_APPROVER_KEY` | Key a person sends as `X-MCPLatch-Approver-Key` to approve actions and manage servers. Must differ from the API key. Logged as `default`. | unset |
| `MCPLATCH_APPROVER_KEYS` | One key per approver, such as `alice:key1,bob:key2`, so the log shows who approved. Each must differ from the API key. | empty |
| `MCPLATCH_APPROVAL_SECRET` | Secret used to sign approval tokens. Approvals are refused without it. | unset |
| `MCPLATCH_APPROVAL_TTL_S` | How long an approval token lasts, in seconds | `60` |
| `MCPLATCH_SIGNING_KEY` | Secret used to sign the log. Without it, a random key is used and the log can't be verified after a restart. | random |
| `MCPLATCH_STRICT_SIGNING` | Refuse to start unless the signing key has at least 16 characters. Same as `--strict-signing`. | `false` |
| `MCPLATCH_KEY_ID` | Name of the current signing key | `k1` |
| `MCPLATCH_KEYRING` | Older signing keys, such as `k0:old-secret`, so old entries still verify | empty |

## Policy and tools

| Variable | Purpose | Default |
|---|---|---|
| `MCPLATCH_POLICY_MODE` | `read_only_audit`, `gated_edge_ops` or `strict_airgapped` | `gated_edge_ops` |
| `MCPLATCH_TRUSTED_READ_TOOLS` | Tools you confirm are read-only, such as `plant:read_pump`. Required for a tool to count as read-only when an API key is set or in `strict_airgapped` mode. | empty |
| `MCPLATCH_ASSET_REGISTRY_PATH` | JSON file with the list of approved asset IDs | unset |
| `MCPLATCH_ALLOW_EMPTY_ASSET_REGISTRY` | Accept asset IDs when no list is set. Less safe. | `false` |
| `MCPLATCH_MAX_PROMPT_CHARS` | Longest prompt accepted, in characters | `16384` |
| `MCPLATCH_RESULT_TTL_S` | How long JSON tool results are kept in memory for `from_results` references, in seconds (must be above `0`) | `600` |

## Network

| Variable | Purpose | Default |
|---|---|---|
| `MCPLATCH_ALLOWED_HOSTS` | Host names clients may use. By default, only IP addresses and names without a dot, such as `localhost`. | empty |
| `MCPLATCH_ALLOWED_ORIGINS` | Browser origins allowed to call the API. By default, any request with an `Origin` header is refused. | empty |
| `MCPLATCH_ALLOW_LOCALHOST_MCP` | Allow MCP servers on this machine | `false` |
| `MCPLATCH_ALLOW_PRIVATE_LAN_MCP` | Allow MCP servers on private network addresses | `false` |
| `MCPLATCH_RATE_LIMIT_RPM` | Requests per minute for each caller. `0` turns the limit off. | `120` |

## Model

| Variable | Purpose | Default |
|---|---|---|
| `MCPLATCH_BACKEND_URL` | OpenAI-compatible server for the local model | `http://127.0.0.1:11434/v1` |
| `MCPLATCH_BACKEND_MODEL` | Model name | `qwen3.5:4b` |

## Optional System 1 Gate (Laya)

| Variable | Purpose | Default |
|---|---|---|
| `MCPLATCH_SYSTEM1_MODE` | `off`, `advise`, `escalate`, or `veto`. Strictly monotonic: never overrides a Layer 1 `ABSTAIN` or `BLOCK`. | `off` |
| `MCPLATCH_SYSTEM1_MODEL` | Local Laya checkpoint directory (e.g. `data/models/laya-mcplatch`) or Hugging Face repo (`convaiinnovations/laya`) | unset |
| `MCPLATCH_SYSTEM1_URL` | Optional local HTTP System 1 sidecar URL (keeps MCPLatch core memory under 50 MB) | unset |
| `MCPLATCH_SYSTEM1_THRESHOLD` | Non-match probability threshold (`0.0 < t < 1.0`) for flagging or abstaining | `0.60` |
| `MCPLATCH_SYSTEM1_ROUTE_TOOLS` | Use System 1 null-aware tool routing before calling the generative model on `/v1/chat/completions` | `false` |
| `MCPLATCH_SYSTEM1_TOP_K` | Maximum number of shortlisted tools passed to the generative model when routing is on | `5` |
| `MCPLATCH_SYSTEM1_TIMEOUT_S` | Timeout in seconds for HTTP System 1 calls (errors/timeouts fail closed in `escalate`/`veto` mode) | `5.0` |

## Audit log

| Variable | Purpose | Default |
|---|---|---|
| `MCPLATCH_AUDIT_LOG_PATH` | Where the signed log is written | `data/audit_receipts.jsonl` |
| `MCPLATCH_LEDGER_HEAD_MIRROR_PATH` | Second copy of the signed end marker. Put it on another disk or machine to detect deletion or rollback of the whole log. | unset |

## Security rules

**Servers and tools**

- With authentication on, connecting, replacing or removing an MCP server needs the approver key.
- Tool names must be unique across servers. A clash returns `409`.
- The server names `request` and `built-in` are reserved.
- A server's own labels, and tools sent by a caller, can't lower a tool's risk below "change".
- Connections to cloud metadata addresses are always blocked, and redirects are refused. Addresses are checked again on every call.

**Arguments**

- Fields that aren't in the tool's schema are refused at every level, and so are non-finite numbers. Remote `$ref` links are never downloaded.
- Invisible Unicode characters are removed from prompts, tool names, descriptions, schemas and tool output.

**Approvals**

- An approval is tied to the prompt, tool, arguments, server address, tool definition, `from_results` sources and approver. If any of them changes, the approval no longer works.
- Replacing or removing a server cancels its pending approvals and forgets cached results from that server.

**Earlier tool results (`from_results`)**

- Successful calls that return a JSON object or array get a random in-memory `result_id` for `MCPLATCH_RESULT_TTL_S` seconds (bounded in count and size; never written to the audit log).
- A follow-up call can pass `from_results: {"arg": "<result_id>"}` for top-level arguments whose value equals one whole text or number from that result.
- Writes and cross-server transfers still need approval; only an operator-pinned read tool on the same server runs without approval. Schema, asset registry and user exclusions still apply.

**Log**

- An entry is written to disk before a tool runs, and another after it finishes.
- If a tool call fails partway, the second entry records `executed: "unknown"`, because the action may have happened.
- If the log can't be written, the tool doesn't run.
