# SLM-Harness 3.0 Architecture

## High-Level Design (Air-Gapped Sub-\$1,500 Edge Deployment)

```mermaid
flowchart LR
    OT["Site Systems / OT / Historian<br/>(OPC-UA / Modbus / BMS / Local APIs)"] -->|"Unidirectional Read-Only<br/>Data Diode or Scoped Tap"| Box["Sub-$1,500 Edge Appliance<br/>(Linux IPC / RPi 5 / Mac mini)"]
    subgraph Box["SLM-Harness 3.0 Sidecar (< 50 MB RAM)"]
        API["FastAPI Sidecar<br/>(OWASP Headers + Rate Limit + Auth)"] --> PolicyPre["Policy Pre-Flight<br/>(Unicode Smuggling Defense)"]
        PolicyPre --> Backend["Model-Agnostic Local Backend<br/>(llama.cpp / Ollama / vLLM / MLX)"]
        Backend --> DCCD["Zero-Latency JSON Repair<br/>+ Strict Schema Validator"]
        DCCD --> Ground["Fail-Closed Argument Grounding<br/>+ Asset Registry + Compound-Write Blocker"]
        Ground --> PolicyPost["MCP Risk & Out-of-Band Approval Gate<br/>(X-SLM-Approval-Token)"]
        PolicyPost --> Receipt["HMAC-SHA256 WORM Audit Receipt<br/>(Persistent Key + key_id Rotation)"]
    end
    PolicyPost -->|"Approved Draft / Read-Only Call"| MCP["Internal MCP Servers<br/>(SSRF-Guarded HTTP / Stdio)"]
    Qual["Sealed Outcome Suite<br/>(SHA-256 + HMAC + chmod 0o444)"] -->|"PromotionGate<br/>(unsafe_writes == 0)"| Backend
```

## Strict Module Layering (Unidirectional Dependencies)

```mermaid
graph TD
    CLI["cli.py / sidecar.py (API & Entry Layer)"] --> Qual["qualification.py"]
    CLI --> Policy["policy.py"]
    CLI --> Ground["grounding.py"]
    CLI --> MCP["mcp_client.py"]
    CLI --> Backend["backend.py"]
    Ground --> Constrained["constrained.py"]
    MCP --> Contracts["contracts.py"]
    Policy --> Contracts
    Ground --> Contracts
    Qual --> Contracts
    Backend --> Config["config.py"]
    Policy --> Config
    Contracts --> Config
```

Lower layers never import from upper layers. All unit tests execute 100% in-memory with zero network calls and zero model weight downloads.
