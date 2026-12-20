"""In-memory tests for EdgePolicyEngine, unicode smuggling, single-use approvals & HMAC key rotation."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcplatch.config import ConfigurationError, EdgeSettings
from mcplatch.contracts import ToolDefinition
from mcplatch.policy import EdgePolicyEngine, strip_invisible_unicode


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


def test_policy_modes_and_single_use_action_bound_approval(tmp_path: Path) -> None:
    change_tool = ToolDefinition(name="draft_work_order", description="Draft CMMS ticket", is_read_only=False, risk_class="CHANGE")
    destructive_tool = ToolDefinition(name="purge_logs", description="Delete logs", is_read_only=False, risk_class="DESTRUCTIVE", destructive_hint=True)

    ro = EdgePolicyEngine(EdgeSettings(policy_mode="read_only_audit", audit_log_path=tmp_path / "a.jsonl"))
    assert ro.evaluate_tool_risk(change_tool, arguments={}, raw_prompt="p", human_approved=True, approval_token="tok").verdict == "BLOCK"

    gated = EdgePolicyEngine(
        EdgeSettings(policy_mode="gated_edge_ops", approval_secret="rfid-badge-999", audit_log_path=tmp_path / "b.jsonl")
    )
    chg = gated.issue_approval_challenge(tool_name="draft_work_order", arguments={"asset_id": "UPS-A1"}, raw_prompt="draft UPS-A1")
    assert gated.evaluate_tool_risk(change_tool, arguments={"asset_id": "UPS-A1"}, raw_prompt="draft UPS-A1", human_approved=True, approval_token="wrong").verdict == "REQUIRE_APPROVAL"
    assert gated.evaluate_tool_risk(change_tool, arguments={"asset_id": "UPS-A1"}, raw_prompt="draft UPS-A1", human_approved=True, approval_token=chg.token).verdict == "ALLOW"

    strict = EdgePolicyEngine(
        EdgeSettings(policy_mode="strict_airgapped", approval_secret="rfid-badge-999", audit_log_path=tmp_path / "c.jsonl")
    )
    assert strict.evaluate_tool_risk(destructive_tool, arguments={}, raw_prompt="p", human_approved=True, approval_token="any").verdict == "BLOCK"


def test_hmac_receipt_persists_and_verifies_across_key_rotation(tmp_path: Path) -> None:
    log_path = tmp_path / "worm.jsonl"
    v1 = EdgePolicyEngine(
        EdgeSettings(signing_key="secret-v1-00000000", key_id="k1", strict_signing=True, audit_log_path=log_path)
    )
    rcpt = v1.sign_receipt(
        model_id="qwen3.5:4b",
        raw_prompt="check CHILLER-02",
        tool_name="get_health",
        arguments={"asset_id": "CHILLER-02"},
        executed=True,
        verdict="ALLOW",
        abstained=False,
    )
    assert v1.verify_receipt(rcpt) is True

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

    tampered = rcpt.to_dict()
    tampered["verdict"] = "BLOCK"
    assert v2.verify_receipt(tampered) is False


def test_mirror_head_detects_deletion_of_both_ledger_and_local_head(tmp_path: Path) -> None:
    from mcplatch.contracts import LedgerIntegrityError
    from mcplatch.policy import ledger_head_path

    log_path = tmp_path / "local" / "audit.jsonl"
    mirror_path = tmp_path / "remote" / "audit.head.json"
    cfg = EdgeSettings(
        signing_key="mirror-secret-key-0001",
        strict_signing=True,
        audit_log_path=log_path,
        ledger_head_mirror_path=mirror_path,
    )
    eng = EdgePolicyEngine(cfg)
    for idx in range(3):
        eng.sign_receipt(
            model_id="m",
            raw_prompt=f"p{idx}",
            tool_name="t",
            arguments={},
            executed=False,
            verdict="ALLOW",
            abstained=False,
        )
    assert eng.verify_ledger_file(log_path)[0] is True
    assert mirror_path.is_file()

    # Delete BOTH local ledger AND local signed head
    log_path.unlink()
    ledger_head_path(log_path).unlink()

    ok, errors = eng.verify_ledger_file(log_path)
    assert ok is False
    assert any("mirror" in e.lower() for e in errors)

    with pytest.raises(LedgerIntegrityError):
        eng.sign_receipt(
            model_id="m",
            raw_prompt="after-delete",
            tool_name="t",
            arguments={},
            executed=False,
            verdict="ALLOW",
            abstained=False,
        )
