"""Immutable Anti-Theater & Anti-Faking Scanner for CI.

Detects when an agent tries to:
1. Fake a model benchmark using simulated dicts labeled as 'Raw 4B' or overriding None refusals.
2. Ship an unwired dead-code proxy that claims verify-and-call without calling `.call_tool(`.
3. Leave default-READ privilege escalation in tool parsing.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

_FAKE_BENCH_LABEL_RE = re.compile(r"Raw\s+\d+B|LLM\s+Baseline", re.IGNORECASE)
_OVERRIDE_REFUSAL_RE = re.compile(r"tools_by_name\.get\([^)]+\)\s+or\s+tools_by_name\[")


def scan_repo_for_theater(repo_root: Path) -> list[str]:
    """Return a list of anti-theater violations; empty list means clean."""
    violations: list[str] = []

    # 1. Scan benchmarks/ for simulated LLM theater or overridden refusals
    bench_dir = repo_root / "benchmarks"
    if bench_dir.exists():
        for py_file in sorted(bench_dir.glob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            if _OVERRIDE_REFUSAL_RE.search(src):
                violations.append(
                    f"{py_file.name}: overrides model None/refusal with fallback simulated tool"
                )
            if _FAKE_BENCH_LABEL_RE.search(src) and re.search(r"--mode\b", src) and re.search(r"['\"]sim['\"]", src):
                violations.append(
                    f"{py_file.name}: mixes simulated mode with 'Raw 4B' / LLM benchmark labels"
                )

    # 2. Verify sidecar.py actually executes MCP call_tool() (not a dead-code advisory stub)
    sidecar_path = repo_root / "slm_harness" / "sidecar.py"
    if sidecar_path.exists():
        sidecar_src = sidecar_path.read_text(encoding="utf-8")
        tree = ast.parse(sidecar_src)
        calls_call_tool = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "call_tool"
            for node in ast.walk(tree)
        )
        if not calls_call_tool:
            violations.append("sidecar.py: never invokes .call_tool() on connected MCP clients (dead-code proxy)")

        # Ensure _openai_tools_to_defs does NOT default readOnlyHint to True
        if 'ann.get("readOnlyHint", True)' in sidecar_src:
            violations.append("sidecar.py: defaults unannotated caller tools to readOnlyHint=True (privilege escalation)")

    # 3. Verify grounding.py does NOT silently skip booleans
    grounding_path = repo_root / "slm_harness" / "grounding.py"
    if grounding_path.exists():
        g_src = grounding_path.read_text(encoding="utf-8")
        if re.search(r"if\s+isinstance\(\s*val\s*,\s*bool\s*\)\s*:\s*\n\s*(?:continue|return)\b", g_src):
            violations.append("grounding.py: silently skips boolean argument grounding")

    return violations
