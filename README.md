<div align="center">

# MCPLatch

**A safety latch for AI tool calls.**

MCPLatch checks each tool call against what the user actually asked for,<br>
holds risky actions until a person approves them, and signs a record of every decision.

[![PyPI](https://img.shields.io/pypi/v/mcplatch.svg)](https://pypi.org/project/mcplatch/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![MCP](https://img.shields.io/badge/MCP-Streamable%20HTTP-7B5CFF.svg)](https://modelcontextprotocol.io)

[Quickstart](#quickstart) · [Setup](docs/setup.md) · [How it works](#how-it-works) · [What it fits](#what-it-fits-today) · [API](#http-api) · [Configuration](docs/configuration.md) · [Architecture](docs/architecture.md)

[![MCPLatch in 58 seconds: a padlock bouncer checks an AI agent's tool calls](assets/mcplatch-demo.gif)](assets/mcplatch-video.mp4)

<sub>Click the animation for the full video with sound.</sub>

</div>

## Why MCPLatch

Small local models are good enough to call real tools, but they mishear. You say "Stop PUMP-01" and the model sends `PUMP-07`. The call is valid JSON, matches the schema and has the right permissions, so nothing else stops it.

MCPLatch sits between the model and your [MCP](https://modelcontextprotocol.io) servers and stops it. It runs on your own machine, needs no GPU of its own, and works offline with a local model.

| You say | The model sends | MCPLatch |
|---|---|---|
| Stop PUMP-01 | `stop_pump(pump="PUMP-07")` | **Refuses.** You never mentioned PUMP-07. |
| Stop PUMP-01 | `stop_pump(pump="PUMP-01", safety=false)` | **Refuses.** The tool has no such setting. |
| Stop PUMP-01 | `stop_pump(pump="PUMP-01")` | **Waits for a person**, then runs it once. |
| Read PUMP-01 | `read_pump(pump="PUMP-01")` | **Runs it.** You marked this tool as read-only. |

## Quickstart

You need Python 3.11 or newer. The demo uses a small pretend pump server, so no AI model is required.

**1. Install**

```bash
git clone https://github.com/abhishekaryan23/mcplatch.git
cd mcplatch
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

**2. Start the demo pump server and MCPLatch**

```bash
source examples/demo.env
python3 examples/pump_server.py &
mcplatch serve --port 8780 --mock &
```

`--mock` replaces the AI model with a stand-in. The checks, approvals and log are the real ones.

**3. Connect the pump server**

```bash
curl -s http://127.0.0.1:8780/v1/mcp/servers \
  -H "Authorization: Bearer demo-agent-key" \
  -H "X-MCPLatch-Approver-Key: demo-approver-key" \
  -H "Content-Type: application/json" \
  -d '{"name": "plant", "url": "http://127.0.0.1:8790/mcp"}'
```

**4. Send the wrong pump**

```bash
curl -s http://127.0.0.1:8780/v1/verify-and-call \
  -H "Authorization: Bearer demo-agent-key" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Stop PUMP-01", "tool_name": "stop_pump", "arguments": {"pump": "PUMP-07"}}'
```

The reply has `"verdict": "ABSTAIN"` and `"executed": false`, with this reason:

```text
String argument '$.pump=PUMP-07' not grounded at word boundary in prompt
```

**5. Approve the right pump**

The approver asks for a one-time token for this exact action, and the agent sends it with the call.

```bash
TOKEN=$(curl -s http://127.0.0.1:8780/v1/approvals/challenge \
  -H "Authorization: Bearer demo-agent-key" \
  -H "X-MCPLatch-Approver-Key: demo-approver-key" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Stop PUMP-01", "tool_name": "stop_pump", "arguments": {"pump": "PUMP-01"}}' \
  | python3 -c 'import json, sys; print(json.load(sys.stdin)["token"])')

curl -s http://127.0.0.1:8780/v1/verify-and-call \
  -H "Authorization: Bearer demo-agent-key" \
  -H "X-MCPLatch-Approval-Token: $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Stop PUMP-01", "tool_name": "stop_pump", "arguments": {"pump": "PUMP-01"}, "human_approved": true}'
```

The reply now has `"verdict": "ALLOW"` and `"tool_output": "PUMP-01 is stopped"`. Send the second command again and it is refused, because each token works once.

**6. Check the signed log**

```bash
mcplatch verify-ledger --ledger data/audit_receipts.jsonl
```

To stop the demo, run `kill %1 %2`.

## Set it up for real use

```bash
pip install mcplatch
mcplatch init                    # creates your private keys in .env
mcplatch serve --env-file .env   # starts it at http://127.0.0.1:8780
```

With [uv](https://docs.astral.sh/uv/), install it with `uv tool install mcplatch` instead.

**Where to run it:** on the same computer as your agent if you're trying it out, or on its own small computer or virtual machine near your tools for real work. Either way, the agent must reach your tools only through MCPLatch.

The [setup guide](docs/setup.md) covers connecting your tools and agent, and keeping MCPLatch running.

## How it works

![How MCPLatch works: your app sends the user's words and the tool call. MCPLatch checks the schema, checks that the user asked for it, and checks the risk and approval. Allowed calls go to your MCP servers, and every decision goes to a signed log.](assets/how-it-works.png)

1. **Schema check.** Unknown fields, wrong types and malformed arguments are refused.
2. **Grounding.** Each ID, number and option must appear in the user's own words (whole names, grouped/word numbers, fixed options, or an untouched optional tool default). "Set it to 40, not 90" allows 40 and refuses 90. Asset IDs must also be on your approved list.
3. **Values from earlier results (`from_results`).** Every successful tool call that returns JSON gets a random in-memory `result_id` (kept for `MCPLATCH_RESULT_TTL_S` seconds, default `600`, forgotten when its server changes or disconnects). A follow-up call to `/v1/verify-and-call` or `/v1/approvals/challenge` can pass `from_results: {"car": "<result_id>"}` for top-level arguments whose value equals one whole text or number in that result. Both endpoints return `values_from_results` showing which server and tool each value came from, and every signed receipt records the `result_id` (never the result text). Writes and sending a value to a different server still require human approval; only an operator-pinned read tool on the same server runs without approval.
4. **Optional System 1 semantic gate (Laya).** Disabled by default (`MCPLATCH_SYSTEM1_MODE=off`). When enabled (`advise`, `escalate`, or `veto`) with a local `convaiinnovations/laya` or domain-adapted checkpoint (`pip install "mcplatch[system1]"` or an external HTTP sidecar), a single-pass decision model checks for implicit exclusions, swapped fields, silent default overrides, or wrong-tool calls—and can also route tools before the generative model. It is strictly monotonic (it can never override a Layer 1 refusal or `BLOCK`) and logs its model ID, weights SHA-256, and probabilities into every signed receipt.
5. **One action at a time.** Requests that combine several changes are refused, so each one is checked on its own.
6. **Approval.** Anything not marked as read-only needs a person. A token covers one exact action (including any `from_results` sources), works once and expires after 60 seconds by default.
7. **Signed log.** Each decision is signed and linked to the one before it, so edited or missing entries show up when you verify the log.

### Modes

| `MCPLATCH_POLICY_MODE` | Read-only tools | Changes | Destructive tools |
|---|---|---|---|
| `read_only_audit` | Allowed | Blocked | Blocked |
| `gated_edge_ops` (default) | Allowed | Need approval | Need approval |
| `strict_airgapped` | Allowed | Need approval | Blocked |

When an API key is set, or in `strict_airgapped` mode, a tool counts as read-only only if you list it in `MCPLATCH_TRUSTED_READ_TOOLS`.

## What it fits today

**Good fit:** tools that take exact values, such as IDs, numbers, names and fixed options. Examples are infrastructure, plant equipment, tickets and admin tools.

**Not supported yet:**

- **Text the model writes itself**, such as an email body, code or an SQL query. MCPLatch refuses it because the user never said those words.
- **Use as an MCP server** from Claude Desktop, Cursor or other MCP clients. Apps call the HTTP API instead.
- **Local command-line (stdio) MCP servers.** They can't be connected through the API or settings.

**Known limits:**

- **Rewritten values are refused on purpose.** If a model rewrites "Nashville" to "Nashville, TN" or "March 4" to "2024-03-04", MCPLatch refuses it because it cannot prove the added part.
- **User-named value replaced by a default.** If the user names a value without naming the setting and the model sends the tool's default instead, MCPLatch may not notice.
- **Right words in the wrong field.** A value the user did say can still be placed in a different field; human approval is the safeguard there.
- **Incomplete exclusion phrasing.** No list of exclusion phrases covers every wording—for example, "Keep PUMP-02 running" is not treated as an exclusion.
- **Ambiguous `m` suffix without a currency sign.** `5m` without a currency sign is read as `5`, because it can mean minutes (or millicores) as well as millions.

MCPLatch only protects calls that go through it. Make sure your agent can't reach the MCP servers directly, and that your app sends the user's real words as the prompt.

## Use it with a local model

MCPLatch works with any OpenAI-compatible server, such as Ollama, llama.cpp, vLLM or MLX-LM. Set its address and model name in `.env`:

```bash
MCPLATCH_BACKEND_URL=http://127.0.0.1:11434/v1
MCPLATCH_BACKEND_MODEL=qwen3.5:4b
```

Restart MCPLatch, then send requests to `/v1/chat/completions`. [Configuration](docs/configuration.md) explains every setting. `mcplatch serve` won't start without an API key and an approver key, unless you pass `--insecure-dev` for local testing.

## HTTP API

| Endpoint | What it does |
|---|---|
| `POST /v1/verify-and-call` | Check one tool call and run it if allowed |
| `POST /v1/chat/completions` | Ask the local model for a tool call, then check and run it |
| `POST /v1/approvals/challenge` | Create a one-time approval token (approver only) |
| `POST /v1/mcp/servers` | Connect an MCP server (approver only) |
| `DELETE /v1/mcp/servers/{name}` | Disconnect an MCP server (approver only) |
| `PUT /v1/assets` | Replace the list of approved asset IDs (approver only) |
| `GET /v1/tools` | List connected servers and tools |
| `GET /v1/tools/{name}/gbnf` | Get a grammar that keeps llama.cpp output valid for a tool |
| `GET /v1/receipts` | Read recent log entries |
| `POST /v1/receipts/verify` | Check the signature on one log entry |
| `GET /v1/telemetry` | Read request counters |
| `GET /health` | Health check, no key needed |

## Command line

| Command | What it does |
|---|---|
| `mcplatch init` | Create a private `.env` file with new keys |
| `mcplatch serve` | Start the server |
| `mcplatch verify-ledger --ledger FILE` | Check the log for edits and missing entries |
| `mcplatch init-ledger-head --ledger FILE` | Add a signed end marker to an older log, once |
| `mcplatch seal --input FILE --output FILE` | Sign a set of test cases for checking a new model before you deploy it |

Add `--env-file .env` to any command except `init` to load your settings.

## Documentation

- [Setup guide](docs/setup.md): where to run it, how to install it and how to keep it running
- [Configuration](docs/configuration.md): every setting, plus the security rules
- [Architecture](docs/architecture.md): design and deployment
- [Code map](docs/llm_wiki.md): modules and their contracts

## Development

```bash
pip install -e ".[dev]"
pytest
```

Files named `tests/test_*_immutable.py` are locked security tests. Fix the code to pass them, and don't edit the tests.

## License

[MIT](LICENSE)
