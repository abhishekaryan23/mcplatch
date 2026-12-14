"""Dynamic GBNF Grammar Compiler for llama.cpp Inference-Time Constrained Decoding.

Compiles a ToolDefinition + live AssetRegistry directly into a GBNF grammar so a local SLM
cannot emit unregistered asset IDs, invalid enums, or malformed JSON at token-generation time.
"""

from __future__ import annotations

import json
import re
from typing import Any

from slm_harness.contracts import AssetRegistry, ToolDefinition
from slm_harness.grounding import _requires_asset_check

_SAFE_RULE_RE = re.compile(r"[^a-zA-Z0-9]")


def _gbnf_literal(value: str) -> str:
    # Escape as a JSON string inside a GBNF double-quoted literal
    return json.dumps(json.dumps(value))


def compile_tool_gbnf(
    tool: ToolDefinition,
    *,
    asset_registry: AssetRegistry | None = None,
) -> str:
    """Generate a llama.cpp-compatible GBNF grammar for `tool.json_schema` bound to `asset_registry`."""
    props: dict[str, Any] = tool.json_schema.get("properties") or {}
    required: list[str] = list(tool.json_schema.get("required") or [])
    ordered_keys = required + [k for k in props if k not in required]

    rules: list[str] = [
        'ws ::= [ \\t\\n]*',
        'string ::= "\\"" ([^"\\\\] | "\\\\" ["\\\\/bfnrt])* "\\""',
        'integer ::= "-"? ("0" | [1-9] [0-9]*)',
        'number ::= integer ("." [0-9]+)?',
        'boolean ::= "true" | "false"',
    ]

    if asset_registry is not None and asset_registry.asset_ids:
        sorted_assets = sorted(asset_registry.asset_ids)
        asset_alts = " | ".join(_gbnf_literal(a) for a in sorted_assets)
        rules.append(f"registered-asset ::= {asset_alts}")

    field_parts: list[str] = []
    for key in ordered_keys:
        pschema = props.get(key) or {}
        rule_name = "val-" + _SAFE_RULE_RE.sub("-", key.lower())

        if "enum" in pschema and isinstance(pschema["enum"], list) and pschema["enum"]:
            alts = " | ".join(_gbnf_literal(str(v)) for v in pschema["enum"])
            rules.append(f"{rule_name} ::= {alts}")
        elif (
            asset_registry is not None
            and asset_registry.asset_ids
            and _requires_asset_check(key, pschema)
            and pschema.get("type", "string") == "string"
        ):
            rules.append(f"{rule_name} ::= registered-asset")
        else:
            ptype = pschema.get("type", "string")
            if isinstance(ptype, list):
                ptype = next((t for t in ptype if t != "null"), "string")
            if ptype == "integer":
                rules.append(f"{rule_name} ::= integer")
            elif ptype == "number":
                rules.append(f"{rule_name} ::= number")
            elif ptype == "boolean":
                rules.append(f"{rule_name} ::= boolean")
            else:
                rules.append(f"{rule_name} ::= string")

        key_lit = _gbnf_literal(key)
        field_parts.append(f'{key_lit} ws ":" ws {rule_name}')

    if field_parts:
        body = ' ws "," ws '.join(field_parts)
        root_rule = f'root ::= "{{" ws {body} ws "}}"'
    else:
        root_rule = 'root ::= "{" ws "}"'

    return "\n".join([root_rule, *rules]) + "\n"
