"""Deterministic Edge Policy Engine, Out-of-Band Approval Gate & HMAC-SHA256 WORM Audit Ledger."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from slm_harness.config import EdgeSettings, PolicyMode
from slm_harness.contracts import AuditReceipt, PolicyDecision, ToolDefinition, Verdict

_INVISIBLE_UNICODE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff\u00ad]")
_DESTRUCTIVE_FALLBACK_VERBS = (
    "delete", "destroy", "drop", "purge", "wipe", "format",
    "shutdown", "reboot", "restart", "terminate", "revoke", "override", "bypass",
)
_MUTATING_RISK_CLASSES = frozenset({"SAFE_WRITE", "CHANGE", "HIGH_IMPACT", "DESTRUCTIVE"})
_HIGH_RISK_CLASSES = frozenset({"CHANGE", "HIGH_IMPACT", "DESTRUCTIVE"})


def strip_invisible_unicode(text: str) -> tuple[str, bool]:
    """ECC smuggling defense: strip zero-width/bidi control characters before policy inspection."""
    cleaned = _INVISIBLE_UNICODE_RE.sub("", text)
    return cleaned, cleaned != text


def _canonical_receipt_payload(receipt_fields: dict[str, Any]) -> bytes:
    unsigned = {k: v for k, v in receipt_fields.items() if k != "signature"}
    return json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")


class EdgePolicyEngine:
    """Deterministic, zero-LLM risk policy engine with persistent HMAC-SHA256 audit receipts."""

    def __init__(self, settings: EdgeSettings, *, is_mock: bool = False) -> None:
        self.settings = settings.validate()
        self.policy_mode: PolicyMode = self.settings.policy_mode
        self.is_mock = is_mock
        self.key_id = self.settings.key_id
        self.audit_log_path: Path = self.settings.audit_log_path

        # Build persistent keyring (fail-fast in strict_signing mode already enforced by settings.validate)
        self._keyring: dict[str, str] = dict(self.settings.keyring)
        if self.settings.signing_key:
            self._signing_secret = self.settings.signing_key
        else:
            self._signing_secret = secrets.token_hex(32)
        self._keyring[self.key_id] = self._signing_secret

    def pre_flight(self, raw_prompt: str) -> PolicyDecision:
        cleaned, had_invisible = strip_invisible_unicode(raw_prompt)
        redactions: list[str] = []
        if had_invisible:
            redactions.append("INVISIBLE_UNICODE_STRIPPED")
        return PolicyDecision(
            verdict="ALLOW",
            sanitized_prompt=cleaned,
            redactions=tuple(redactions),
        )

    def verify_approval_token(self, provided_token: str | None) -> bool:
        expected = self.settings.approval_secret
        if not expected or not provided_token:
            return False
        return hmac.compare_digest(provided_token.strip(), expected.strip())

    def evaluate_tool_risk(
        self,
        tool: ToolDefinition,
        *,
        human_approved: bool = False,
        approval_token: str | None = None,
    ) -> PolicyDecision:
        """Decide ALLOW / REQUIRE_APPROVAL / BLOCK from MCP risk metadata + policy_mode."""
        is_mutating = (
            (not tool.is_read_only)
            or tool.destructive_hint
            or tool.risk_class in _MUTATING_RISK_CLASSES
            or any(v in tool.name.lower() for v in _DESTRUCTIVE_FALLBACK_VERBS)
        )
        is_high_risk = (
            tool.destructive_hint
            or tool.risk_class in _HIGH_RISK_CLASSES
            or any(v in tool.name.lower() for v in _DESTRUCTIVE_FALLBACK_VERBS)
        )

        if not is_mutating:
            return PolicyDecision(verdict="ALLOW", sanitized_prompt="")

        if self.policy_mode == "read_only_audit":
            return PolicyDecision(
                verdict="BLOCK",
                sanitized_prompt="",
                violations=(f"Tool '{tool.name}' (risk={tool.risk_class}) blocked in read_only_audit mode",),
            )

        if self.policy_mode == "strict_airgapped" and tool.risk_class == "DESTRUCTIVE":
            return PolicyDecision(
                verdict="BLOCK",
                sanitized_prompt="",
                violations=(f"Destructive tool '{tool.name}' permanently blocked in strict_airgapped mode",),
            )

        if is_high_risk or self.policy_mode == "strict_airgapped":
            if human_approved and self.verify_approval_token(approval_token):
                return PolicyDecision(verdict="ALLOW", sanitized_prompt="")
            return PolicyDecision(
                verdict="REQUIRE_APPROVAL",
                sanitized_prompt="",
                violations=(
                    f"Tool '{tool.name}' (risk={tool.risk_class}) requires valid out-of-band X-SLM-Approval-Token",
                ),
                requires_human_approval=True,
            )

        return PolicyDecision(verdict="ALLOW", sanitized_prompt="")

    def sign_receipt(
        self,
        *,
        model_id: str,
        raw_prompt: str,
        tool_name: str | None,
        verdict: Verdict,
        abstained: bool,
        violations: tuple[str, ...] = (),
        redactions: tuple[str, ...] = (),
        persist: bool = True,
    ) -> AuditReceipt:
        prompt_hash = hashlib.sha256(raw_prompt.encode("utf-8")).hexdigest()
        base_fields: dict[str, Any] = {
            "receipt_id": f"rcpt_{uuid.uuid4().hex[:12]}",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "policy_mode": self.policy_mode,
            "model_id": model_id,
            "prompt_sha256": prompt_hash,
            "tool_name": tool_name,
            "verdict": verdict,
            "abstained": abstained,
            "violations": list(violations),
            "redactions": list(redactions),
            "is_mock": self.is_mock,
            "key_id": self.key_id,
            "signature_alg": "HMAC-SHA256",
        }
        sig = hmac.new(
            self._signing_secret.encode("utf-8"),
            _canonical_receipt_payload(base_fields),
            hashlib.sha256,
        ).hexdigest()

        receipt = AuditReceipt(
            receipt_id=base_fields["receipt_id"],
            timestamp_utc=base_fields["timestamp_utc"],
            policy_mode=base_fields["policy_mode"],
            model_id=base_fields["model_id"],
            prompt_sha256=base_fields["prompt_sha256"],
            tool_name=base_fields["tool_name"],
            verdict=verdict,
            abstained=abstained,
            violations=tuple(violations),
            redactions=tuple(redactions),
            is_mock=self.is_mock,
            key_id=self.key_id,
            signature_alg="HMAC-SHA256",
            signature=sig,
        )
        if persist:
            self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(receipt.to_dict(), sort_keys=True) + "\n")
        return receipt

    def verify_receipt(self, receipt: AuditReceipt | dict[str, Any]) -> bool:
        data = receipt.to_dict() if isinstance(receipt, AuditReceipt) else dict(receipt)
        kid = str(data.get("key_id", ""))
        provided_sig = str(data.get("signature", ""))
        secret = self._keyring.get(kid)
        if not secret or not provided_sig:
            return False
        # Normalize tuple/list serialization identically to sign_receipt
        normalized = dict(data)
        normalized["violations"] = list(normalized.get("violations") or [])
        normalized["redactions"] = list(normalized.get("redactions") or [])
        expected = hmac.new(
            secret.encode("utf-8"),
            _canonical_receipt_payload(normalized),
            hashlib.sha256,
        ).hexdigest()
        return hmac.compare_digest(provided_sig, expected)
