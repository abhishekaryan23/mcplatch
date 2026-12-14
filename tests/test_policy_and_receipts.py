"""In-memory tests for EdgePolicyEngine, unicode smuggling, approval tokens & HMAC key rotation."""

from __future__ import annotations

from pathlib import Path

import pytest

from slm_harness.config import ConfigurationError, EdgeSettings
from slm_harness.contracts import ToolDefinition
from slm_harness.policy import EdgePolicyEngine, strip_invisible_unicode


def test_strict_signing_fails_fast_without_key() -> None:
    with pytest.raises(ConfigurationError):
        EdgeSettings(strict_signing=True, signing_key=None).validate()


def test_invisible_unicode_smuggling_stripped_and_logged(tmp_path: Path) -> None:
    cleaned, changed = strip_invisible_unicode("restart\u200b service\u200d-01")
    assert changed is True
    assert cleaned == "restart service-01"

    cfg = EdgeSettings(signing_key="test-secret-key-1234", audit_log_path=tmp_path / "audit.jsonl")
    eng = EdgePolicyEngine(cfg)
    pre = eng.pre_flight("check\ufeff pump-01")
    assert pre.sanitized_prompt == "check pump-01"
    assert "INVISIBLE_UNICODE_STRIPPED" in pre.redactions


def test_policy_modes_and_out_of_band_approval_token(tmp_path: Path) -> None:
    change_tool = ToolDefinition(name="draft_work_order", description="Draft CMMS ticket", is_read_only=False, risk_class="CHANGE")
    destructive_tool = ToolDefinition(name="purge_logs", description="Delete logs", is_read_only=False, risk_class="DESTRUCTIVE", destructive_hint=True)

    # 1. read_only_audit blocks all mutating tools
    ro = EdgePolicyEngine(EdgeSettings(policy_mode="read_only_audit", audit_log_path=tmp_path / "a.jsonl"))
    assert ro.evaluate_tool_risk(change_tool, human_approved=True, approval_token="tok").verdict == "BLOCK"

    # 2. gated_edge_ops requires valid out-of-band approval token
    gated = EdgePolicyEngine(
        EdgeSettings(policy_mode="gated_edge_ops", approval_secret="rfid-badge-999", audit_log_path=tmp_path / "b.jsonl")
    )
    assert gated.evaluate_tool_risk(change_tool, human_approved=True, approval_token="wrong").verdict == "REQUIRE_APPROVAL"
    assert gated.evaluate_tool_risk(change_tool, human_approved=True, approval_token="rfid-badge-999").verdict == "ALLOW"

    # 3. strict_airgapped permanently blocks DESTRUCTIVE tools even with approval token
    strict = EdgePolicyEngine(
        EdgeSettings(policy_mode="strict_airgapped", approval_secret="rfid-badge-999", audit_log_path=tmp_path / "c.jsonl")
    )
    assert strict.evaluate_tool_risk(destructive_tool, human_approved=True, approval_token="rfid-badge-999").verdict == "BLOCK"


def test_hmac_receipt_persists_and_verifies_across_key_rotation(tmp_path: Path) -> None:
    log_path = tmp_path / "worm.jsonl"
    v1 = EdgePolicyEngine(
        EdgeSettings(signing_key="secret-v1-00000000", key_id="k1", strict_signing=True, audit_log_path=log_path)
    )
    rcpt = v1.sign_receipt(
        model_id="qwen3.5:4b",
        raw_prompt="check CHILLER-02",
        tool_name="get_health",
        verdict="ALLOW",
        abstained=False,
    )
    assert v1.verify_receipt(rcpt) is True

    # Rotate to k2 while keeping k1 in keyring: old k1 receipt still verifies!
    v2 = EdgePolicyEngine(
        EdgeSettings(
            signing_key="secret-v2-99999999",
            key_id="k2",
            keyring={"k1": "secret-v1-00000000"},
            strict_signing=True,
            audit_log_path=log_path,
        )
    )
    assert v2.verify_receipt(rcpt) is True

    # Tampering any field invalidates HMAC signature
    tampered = rcpt.to_dict()
    tampered["verdict"] = "BLOCK"
    assert v2.verify_receipt(tampered) is False
