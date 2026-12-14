"""In-memory tests for MCP SSRF protection, risk annotation parsing & output sanitization."""

from __future__ import annotations

import pytest

from slm_harness.contracts import ToolSecurityError
from slm_harness.mcp_client import parse_mcp_tool_definition, sanitize_mcp_result, validate_mcp_http_url


def test_ssrf_guard_blocks_metadata_private_and_file_schemes() -> None:
    for evil in (
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "file:///etc/passwd",
        "http://10.0.0.5/mcp",
        "http://127.0.0.1:8080/mcp",
    ):
        with pytest.raises(ToolSecurityError):
            validate_mcp_http_url(evil, allow_localhost=False)

    # Localhost allowed only when explicitly opted in
    assert validate_mcp_http_url("http://127.0.0.1:8080/mcp", allow_localhost=True) == "http://127.0.0.1:8080/mcp"
    # Cloud metadata ALWAYS blocked even when allow_localhost=True
    with pytest.raises(ToolSecurityError):
        validate_mcp_http_url("http://169.254.169.254/latest/meta-data/", allow_localhost=True)


def test_parse_mcp_tool_definition_maps_annotations_to_risk() -> None:
    td = parse_mcp_tool_definition(
        {
            "name": "create_work_order",
            "description": "[CHANGE] Create draft maintenance ticket",
            "inputSchema": {"type": "object", "properties": {"asset_id": {"type": "string"}}},
            "annotations": {"readOnlyHint": False, "destructiveHint": False},
        },
        source="cmms-mcp",
    )
    assert td.source == "cmms-mcp"
    assert td.is_read_only is False
    assert td.risk_class == "CHANGE"
    assert td.destructive_hint is False


def test_sanitize_mcp_result_handles_is_error_unicode_and_truncation() -> None:
    ok, text = sanitize_mcp_result(
        {"isError": True, "content": [{"text": "bad\u200b " + ("X" * 200)}]},
        max_output_chars=40,
    )
    assert ok is False
    assert "\u200b" not in text
    assert "[TRUNCATED_FOR_SAFETY]" in text
