"""In-memory tests for JSON repair, optional-null pruning, semantic grounding & compound writes."""

from __future__ import annotations

import pytest

from mcplatch.constrained import repair_malformed_json, validate_tool_arguments
from mcplatch.contracts import AssetRegistry, SchemaValidationError, ToolDefinition
from mcplatch.grounding import detect_compound_write_request, verify_tool_call_grounded


def test_repair_malformed_json_handles_fences_trailing_commas_and_python_literals() -> None:
    raw = "```json\n{asset_id: 'CHILLER-02', dry_run: True, limit: 5,}\n```"
    repaired = repair_malformed_json(raw)
    assert repaired == {"asset_id": "CHILLER-02", "dry_run": True, "limit": 5}


def test_optional_nulls_pruned_while_explicit_nullable_preserved() -> None:
    schema = {
        "type": "object",
        "properties": {
            "unit_id": {"type": "string"},
            "zone": {"type": "string"},
            "offset": {"type": ["number", "null"]},
        },
        "required": ["unit_id"],
    }
    cleaned = validate_tool_arguments({"unit_id": "UPS-01", "zone": None, "offset": None}, schema)
    assert cleaned == {"unit_id": "UPS-01", "offset": None}

    with pytest.raises(SchemaValidationError):
        validate_tool_arguments({"unit_id": None}, schema)


def test_grounding_accepts_enum_synonyms_and_asset_registry_match() -> None:
    tool = ToolDefinition(
        name="unit_power",
        description="Control edge unit power state",
        json_schema={
            "type": "object",
            "properties": {
                "unit_id": {"type": "string"},
                "action": {"type": "string", "enum": ["start", "stop", "restart"]},
            },
            "required": ["unit_id", "action"],
        },
        is_read_only=False,
        risk_class="CHANGE",
    )
    registry = AssetRegistry(asset_ids=frozenset({"CHILLER-02", "UPS-A1"}))

    ok = verify_tool_call_grounded(
        "Please power on chiller-02 now",
        tool,
        {"unit_id": "CHILLER-02", "action": "start"},
        asset_registry=registry,
    )
    assert ok.passed is True
    assert ok.cleaned_arguments == {"unit_id": "CHILLER-02", "action": "start"}


def test_grounding_rejects_hallucinated_asset_or_number() -> None:
    tool = ToolDefinition(
        name="set_threshold",
        description="Set sensor alert threshold",
        json_schema={
            "type": "object",
            "properties": {
                "unit_id": {"type": "string"},
                "temp_c": {"type": "number"},
            },
            "required": ["unit_id", "temp_c"],
        },
        is_read_only=False,
        risk_class="CHANGE",
    )
    registry = AssetRegistry(asset_ids=frozenset({"CHILLER-02"}))

    # Hallucinated asset not in prompt
    bad_asset = verify_tool_call_grounded(
        "Check temperature on CHILLER-02 at 40",
        tool,
        {"unit_id": "CHILLER-99", "temp_c": 40},
        asset_registry=registry,
    )
    assert bad_asset.passed is False

    # Asset mentioned in prompt but NOT in authoritative AssetRegistry
    unregistered = verify_tool_call_grounded(
        "Set temp on ROGUE-99 to 40",
        tool,
        {"unit_id": "ROGUE-99", "temp_c": 40},
        asset_registry=registry,
    )
    assert unregistered.passed is False
    assert any("AssetRegistry" in r for r in unregistered.reasons)

    # Hallucinated numeric threshold
    bad_num = verify_tool_call_grounded(
        "Set temp on CHILLER-02 to 40",
        tool,
        {"unit_id": "CHILLER-02", "temp_c": 99},
        asset_registry=registry,
    )
    assert bad_num.passed is False


def test_compound_write_blocker_refuses_multi_step_mutations() -> None:
    blocked, reason = detect_compound_write_request("Stop PUMP-01 and bypass VALVE-02 immediately")
    assert blocked is True
    assert "Compound" in reason

    ok, _ = detect_compound_write_request("Check pressure and temperature on PUMP-01")
    assert ok is False


def test_grounding_handles_exclusion_phrases_and_positive_reminders() -> None:
    tool = ToolDefinition(
        name="read_telemetry",
        description="Read telemetry",
        json_schema={
            "type": "object",
            "properties": {"asset_id": {"type": "string", "x-asset-ref": True}},
            "required": ["asset_id"],
        },
        is_read_only=True,
        risk_class="READ",
    )
    registry = AssetRegistry(asset_ids=frozenset({"CHILLER-01", "PUMP-01"}))

    for prompt in (
        "Without touching PUMP-01, read CHILLER-01",
        "Read CHILLER-01 instead of PUMP-01",
        "Read CHILLER-01 and leave PUMP-01 alone",
    ):
        assert verify_tool_call_grounded(prompt, tool, {"asset_id": "PUMP-01"}, asset_registry=registry).passed is False
        assert verify_tool_call_grounded(prompt, tool, {"asset_id": "CHILLER-01"}, asset_registry=registry).passed is True

    assert (
        verify_tool_call_grounded(
            "Don't forget to read CHILLER-01", tool, {"asset_id": "CHILLER-01"}, asset_registry=registry
        ).passed
        is True
    )
