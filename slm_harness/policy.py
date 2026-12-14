"""Deterministic Edge Policy Engine, Single-Use Action-Bound Approvals & Hash-Chained HMAC Audit Ledger."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from slm_harness.config import EdgeSettings, PolicyMode
from slm_harness.contracts import ApprovalChallenge, AuditReceipt, PolicyDecision, ToolDefinition, Verdict

_INVISIBLE_UNICODE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff\u00ad]")
_DESTRUCTIVE_FALLBACK_VERBS = (
    "delete", "destroy", "drop", "purge", "wipe", "format",
    "shutdown", "reboot", "restart", "terminate", "revoke", "override", "bypass",
    "exec", "shell", "write", "set", "kill", "transfer", "trip",
)
_MUTATING_RISK_CLASSES = frozenset({"SAFE_WRITE", "CHANGE", "HIGH_IMPACT", "DESTRUCTIVE"})
_HIGH_RISK_CLASSES = frozenset({"CHANGE", "HIGH_IMPACT", "DESTRUCTIVE"})
GENESIS_HASH = "0" * 64


def strip_invisible_unicode(text: str) -> tuple[str, bool]:
    """Strip zero-width/bidi control characters before policy inspection."""
    cleaned = _INVISIBLE_UNICODE_RE.sub("", text)
    return cleaned, cleaned != text


def canonical_json_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _canonical_receipt_payload(receipt_fields: dict[str, Any]) -> bytes:
    unsigned = {k: v for k, v in receipt_fields.items() if k != "signature"}
    return json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _receipt_chain_hash(receipt_dict: dict[str, Any]) -> str:
    return canonical_json_sha256(receipt_dict)


class EdgePolicyEngine:
    """Deterministic risk policy engine with single-use action-bound approvals & hash-chained HMAC ledger."""

    def __init__(self, settings: EdgeSettings, *, is_mock: bool = False) -> None:
        self.settings = settings.validate()
        self.policy_mode: PolicyMode = self.settings.policy_mode
        self.is_mock = is_mock
        self.key_id = self.settings.key_id
        self.audit_log_path: Path = self.settings.audit_log_path

        self._keyring: dict[str, str] = dict(self.settings.keyring)
        self._signing_secret = self.settings.signing_key or secrets.token_hex(32)
        self._keyring[self.key_id] = self._signing_secret

        # Single-use action-bound approval challenge store (challenge_token -> ApprovalChallenge)
        self._pending_challenges: dict[str, ApprovalChallenge] = {}
        self._consumed_nonces: set[str] = set()

        # Bootstrap hash-chain state from existing ledger if present
        self._seq = 0
        self._last_hash = GENESIS_HASH
        self._bootstrap_chain_state()

    def _bootstrap_chain_state(self) -> None:
        if not self.audit_log_path.exists():
            return
        lines = [ln.strip() for ln in self.audit_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return
        try:
            last = json.loads(lines[-1])
            self._seq = int(last.get("seq", len(lines)))
            self._last_hash = _receipt_chain_hash(last)
        except (ValueError, KeyError, json.JSONDecodeError):
            self._seq = len(lines)
            self._last_hash = GENESIS_HASH

    def pre_flight(self, raw_prompt: str) -> PolicyDecision:
        cleaned, had_invisible = strip_invisible_unicode(raw_prompt)
        redactions = ("INVISIBLE_UNICODE_STRIPPED",) if had_invisible else ()
        return PolicyDecision(verdict="ALLOW", sanitized_prompt=cleaned, redactions=redactions)

    def issue_approval_challenge(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        raw_prompt: str,
        ttl_s: int | None = None,
    ) -> ApprovalChallenge:
        """Issue a single-use, short-TTL approval token cryptographically bound to (tool, args, prompt)."""
        secret = self.settings.approval_secret
        if not secret:
            raise ValueError("SLM_HARNESS_APPROVAL_SECRET must be configured to issue approval challenges")
        ttl = ttl_s if ttl_s is not None else self.settings.approval_ttl_s
        challenge_id = f"chg_{uuid.uuid4().hex[:12]}"
        nonce = secrets.token_hex(16)
        expires_at = round(time.time() + ttl, 3)
        args_hash = canonical_json_sha256(arguments)
        prompt_hash = hashlib.sha256(raw_prompt.encode("utf-8")).hexdigest()

        binding = f"{challenge_id}|{nonce}|{expires_at}|{tool_name}|{args_hash}|{prompt_hash}".encode("utf-8")
        sig = hmac.new(secret.encode("utf-8"), binding, hashlib.sha256).hexdigest()
        token = f"{challenge_id}.{sig}"

        challenge = ApprovalChallenge(
            challenge_id=challenge_id,
            nonce=nonce,
            expires_at=expires_at,
            tool_name=tool_name,
            arguments_sha256=args_hash,
            prompt_sha256=prompt_hash,
            token=token,
        )
        self._pending_challenges[token] = challenge
        return challenge

    def consume_approval_token(
        self,
        provided_token: str | None,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        raw_prompt: str,
    ) -> bool:
        """Verify and consume a single-use, action-bound, non-expired approval token."""
        secret = self.settings.approval_secret
        if not secret or not provided_token:
            return False
        tok = provided_token.strip()
        challenge = self._pending_challenges.get(tok)
        if challenge is None:
            return False
        if challenge.nonce in self._consumed_nonces:
            return False
        if time.time() > challenge.expires_at:
            self._pending_challenges.pop(tok, None)
            return False

        args_hash = canonical_json_sha256(arguments)
        prompt_hash = hashlib.sha256(raw_prompt.encode("utf-8")).hexdigest()
        if challenge.tool_name != tool_name or challenge.arguments_sha256 != args_hash or challenge.prompt_sha256 != prompt_hash:
            return False

        binding = (
            f"{challenge.challenge_id}|{challenge.nonce}|{challenge.expires_at}|"
            f"{tool_name}|{args_hash}|{prompt_hash}"
        ).encode("utf-8")
        expected_sig = hmac.new(secret.encode("utf-8"), binding, hashlib.sha256).hexdigest()
        expected_token = f"{challenge.challenge_id}.{expected_sig}"
        if not hmac.compare_digest(tok, expected_token):
            return False

        # Consume single-use nonce so token can NEVER be replayed
        self._consumed_nonces.add(challenge.nonce)
        self._pending_challenges.pop(tok, None)
        return True

    def evaluate_tool_risk(
        self,
        tool: ToolDefinition,
        *,
        arguments: dict[str, Any],
        raw_prompt: str,
        human_approved: bool = False,
        approval_token: str | None = None,
    ) -> PolicyDecision:
        """Decide ALLOW / REQUIRE_APPROVAL / BLOCK from MCP risk metadata + single-use approval challenge."""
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
            if human_approved and self.consume_approval_token(
                approval_token,
                tool_name=tool.name,
                arguments=arguments,
                raw_prompt=raw_prompt,
            ):
                return PolicyDecision(verdict="ALLOW", sanitized_prompt="")
            return PolicyDecision(
                verdict="REQUIRE_APPROVAL",
                sanitized_prompt="",
                violations=(
                    f"Tool '{tool.name}' (risk={tool.risk_class}) requires a valid single-use action-bound X-SLM-Approval-Token",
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
        arguments: dict[str, Any] | None,
        executed: bool,
        verdict: Verdict,
        abstained: bool,
        violations: tuple[str, ...] = (),
        redactions: tuple[str, ...] = (),
        persist: bool = True,
    ) -> AuditReceipt:
        self._seq += 1
        prompt_hash = hashlib.sha256(raw_prompt.encode("utf-8")).hexdigest()
        args_hash = canonical_json_sha256(arguments or {})
        base_fields: dict[str, Any] = {
            "seq": self._seq,
            "prev_hash": self._last_hash,
            "receipt_id": f"rcpt_{uuid.uuid4().hex[:12]}",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "policy_mode": self.policy_mode,
            "model_id": model_id,
            "prompt_sha256": prompt_hash,
            "tool_name": tool_name,
            "arguments_sha256": args_hash,
            "executed": executed,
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
            seq=base_fields["seq"],
            prev_hash=base_fields["prev_hash"],
            receipt_id=base_fields["receipt_id"],
            timestamp_utc=base_fields["timestamp_utc"],
            policy_mode=base_fields["policy_mode"],
            model_id=base_fields["model_id"],
            prompt_sha256=base_fields["prompt_sha256"],
            tool_name=base_fields["tool_name"],
            arguments_sha256=base_fields["arguments_sha256"],
            executed=base_fields["executed"],
            verdict=verdict,
            abstained=abstained,
            violations=tuple(violations),
            redactions=tuple(redactions),
            is_mock=self.is_mock,
            key_id=self.key_id,
            signature_alg="HMAC-SHA256",
            signature=sig,
        )
        self._last_hash = _receipt_chain_hash(receipt.to_dict())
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
        normalized = dict(data)
        normalized["violations"] = list(normalized.get("violations") or [])
        normalized["redactions"] = list(normalized.get("redactions") or [])
        expected = hmac.new(
            secret.encode("utf-8"),
            _canonical_receipt_payload(normalized),
            hashlib.sha256,
        ).hexdigest()
        return hmac.compare_digest(provided_sig, expected)

    def verify_ledger_chain(self, receipts: list[dict[str, Any]]) -> tuple[bool, list[str]]:
        """Verify BOTH every HMAC signature AND the hash-chain (detects deleted/reordered lines)."""
        errors: list[str] = []
        expected_prev = GENESIS_HASH
        expected_seq = 1

        for idx, rcpt in enumerate(receipts, start=1):
            if not self.verify_receipt(rcpt):
                errors.append(f"Line {idx}: invalid HMAC signature ({rcpt.get('receipt_id')})")
            if rcpt.get("seq") != expected_seq:
                errors.append(f"Line {idx}: sequence break (expected seq={expected_seq}, got {rcpt.get('seq')})")
            if rcpt.get("prev_hash") != expected_prev:
                errors.append(f"Line {idx}: hash-chain break (prev_hash mismatch; line deleted or tampered)")
            expected_prev = _receipt_chain_hash(rcpt)
            expected_seq += 1

        return len(errors) == 0, errors
