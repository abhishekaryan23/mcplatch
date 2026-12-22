"""Deterministic Edge Policy Engine, Single-Use Action-Bound Approvals & Hash-Chained HMAC Audit Ledger."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
import threading
import threading
import time
import unicodedata
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from mcplatch.config import EdgeSettings, PolicyMode
from mcplatch.contracts import (
    ApprovalChallenge,
    AuditReceipt,
    ExecutionStatus,
    LedgerIntegrityError,
    PolicyDecision,
    ToolDefinition,
    Verdict,
)

_INVISIBLE_UNICODE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff\u00ad\U000e0000-\U000e007f]")
_DESTRUCTIVE_FALLBACK_VERBS = (
    "delete", "destroy", "drop", "purge", "wipe", "format",
    "shutdown", "reboot", "restart", "terminate", "revoke", "override", "bypass",
    "exec", "shell", "write", "set", "kill", "transfer", "trip",
)
_MUTATING_RISK_CLASSES = frozenset({"SAFE_WRITE", "CHANGE", "HIGH_IMPACT", "DESTRUCTIVE"})
_HIGH_RISK_CLASSES = frozenset({"SAFE_WRITE", "CHANGE", "HIGH_IMPACT", "DESTRUCTIVE"})
GENESIS_HASH = "0" * 64


_EXTRA_INVISIBLE_CODEPOINTS: frozenset[int] = frozenset({
    0x034F, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x180B, 0x180C, 0x180D, 0x180E,
    0x2800, 0x3164, 0xFFA0,
})


def _is_invisible_char(ch: str) -> bool:
    cp = ord(ch)
    if cp in _EXTRA_INVISIBLE_CODEPOINTS:
        return True
    if 0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF:
        return True
    cat = unicodedata.category(ch)
    if cat in ("Cf", "Cs", "Cn"):
        return True
    if cat == "Cc" and ch not in ("\t", "\n", "\r"):
        return True
    return False


def strip_invisible_unicode(text: str) -> tuple[str, bool]:
    """Strip format/control/variation/blank-filler invisible characters (N2)."""
    if not text:
        return text, False
    cleaned = "".join(ch for ch in text if not _is_invisible_char(ch))
    return cleaned, cleaned != text


def sanitize_tool_metadata(value: Any) -> Any:
    """Recursively strip invisible Unicode characters from tool names, descriptions, and schemas."""
    if isinstance(value, str):
        cleaned, _ = strip_invisible_unicode(value)
        return cleaned
    if isinstance(value, dict):
        return {sanitize_tool_metadata(k): sanitize_tool_metadata(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_tool_metadata(item) for item in value]
    return value


def canonical_json_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def tool_definition_sha256(tool: ToolDefinition) -> str:
    """Stable hash of a tool's definition, source, and risk flags (R4 / N8)."""
    return canonical_json_sha256(
        {
            "name": tool.name,
            "description": tool.description,
            "json_schema": tool.json_schema,
            "source": tool.source,
            "is_read_only": tool.is_read_only,
            "risk_class": tool.risk_class,
            "destructive_hint": tool.destructive_hint,
        }
    )


def const_eq_utf8(a: str, b: str) -> bool:
    """Constant-time comparison safe for arbitrary non-ASCII Unicode strings."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def _canonical_receipt_payload(receipt_fields: dict[str, Any]) -> bytes:
    unsigned = {k: v for k, v in receipt_fields.items() if k != "signature"}
    return json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _receipt_chain_hash(receipt_dict: dict[str, Any]) -> str:
    return canonical_json_sha256(receipt_dict)


def ledger_head_path(ledger_path: Path) -> Path:
    """Return the companion signed head file path for a JSONL ledger."""
    return ledger_path.parent / f"{ledger_path.name}.head.json"


def _canonical_head_payload(head_fields: dict[str, Any]) -> bytes:
    unsigned = {k: v for k, v in head_fields.items() if k != "signature"}
    return json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")


_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, threading.RLock] = {}


def _get_ledger_thread_lock(ledger_path: Path) -> threading.RLock:
    resolved = ledger_path.resolve()
    with _LOCKS_GUARD:
        lock = _PATH_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[resolved] = lock
        return lock


@contextmanager
def _acquire_ledger_locks(ledger_path: Path) -> Iterator[None]:
    """Acquire both per-path thread RLock and cross-process advisory flock."""
    thread_lock = _get_ledger_thread_lock(ledger_path)
    with thread_lock:
        if ledger_path.exists() and ledger_path.is_dir():
            raise LedgerIntegrityError(f"Audit ledger path '{ledger_path}' is a directory")
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        lock_file = ledger_path.parent / f".{ledger_path.name}.lock"
        with lock_file.open("a+b") as lock_fh:
            if fcntl is not None:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _read_last_ledger_entry(ledger_path: Path) -> tuple[int, str, dict[str, Any] | None]:
    """Read the last non-empty JSONL entry from disk without loading the whole file."""
    if ledger_path.exists() and ledger_path.is_dir():
        raise LedgerIntegrityError(f"Audit ledger path '{ledger_path}' is a directory")
    if not ledger_path.exists():
        return 0, GENESIS_HASH, None
    size = ledger_path.stat().st_size
    if size == 0:
        return 0, GENESIS_HASH, None

    chunk_size = 8192
    with ledger_path.open("rb") as fh:
        pos = size
        buf = b""
        while pos > 0:
            read_len = min(chunk_size, pos)
            pos -= read_len
            fh.seek(pos)
            buf = fh.read(read_len) + buf
            lines = [ln.strip() for ln in buf.splitlines() if ln.strip()]
            if len(lines) >= 2 or (pos == 0 and lines):
                last_bytes = lines[-1]
                break
        else:
            return 0, GENESIS_HASH, None

    try:
        last = json.loads(last_bytes.decode("utf-8"))
        seq = int(last["seq"])
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise LedgerIntegrityError(f"Corrupted trailing entry in audit ledger '{ledger_path}': {exc}") from exc
    return seq, _receipt_chain_hash(last), last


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
        self._approval_lock = threading.Lock()
        self._pending_challenges: dict[str, ApprovalChallenge] = {}
        self._consumed_nonces: set[str] = set()

        # Bootstrap hash-chain state from existing ledger if present
        self._seq = 0
        self._last_hash = GENESIS_HASH
        self._bootstrap_chain_state()

    def _bootstrap_chain_state(self) -> None:
        if not self.audit_log_path.exists() or self.audit_log_path.is_dir():
            return
        try:
            seq, last_hash, _ = _read_last_ledger_entry(self.audit_log_path)
            self._seq = seq
            self._last_hash = last_hash
        except LedgerIntegrityError:
            self._seq = 0
            self._last_hash = GENESIS_HASH

    def _sign_head(self, *, seq: int, head_hash: str) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "seq": seq,
            "head_hash": head_hash,
            "key_id": self.key_id,
            "signature_alg": "HMAC-SHA256",
        }
        sig = hmac.new(
            self._signing_secret.encode("utf-8"),
            _canonical_head_payload(fields),
            hashlib.sha256,
        ).hexdigest()
        fields["signature"] = sig
        return fields

    def _verify_head_dict(self, head: dict[str, Any]) -> bool:
        kid = str(head.get("key_id", ""))
        provided_sig = str(head.get("signature", ""))
        secret = self._keyring.get(kid)
        if not secret or not provided_sig:
            return False
        if not isinstance(head.get("seq"), int) or isinstance(head.get("seq"), bool) or head["seq"] < 1:
            return False
        if not isinstance(head.get("head_hash"), str) or not head["head_hash"]:
            return False
        expected = hmac.new(
            secret.encode("utf-8"),
            _canonical_head_payload(head),
            hashlib.sha256,
        ).hexdigest()
        return const_eq_utf8(provided_sig, expected)

    def _load_and_verify_head(self, head_path: Path) -> dict[str, Any]:
        try:
            head = json.loads(head_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LedgerIntegrityError(f"Failed to read signed ledger head '{head_path}': {exc}") from exc
        if not isinstance(head, dict) or not self._verify_head_dict(head):
            raise LedgerIntegrityError(f"Invalid or tampered signed ledger head '{head_path}'")
        return head

    def _write_head_atomic(self, head_path: Path, head: dict[str, Any]) -> None:
        head_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(head, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{head_path.name}.", dir=str(head_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, head_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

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
        tool_source: str = "",
        server_url: str = "",
        tool_def_sha256: str = "",
        approver_id: str = "default",
        values_from_results: dict[str, dict[str, str]] | None = None,
    ) -> ApprovalChallenge:
        """Issue a single-use, short-TTL approval token bound to action, server, definition, result sources, and approver."""
        secret = self.settings.approval_secret
        if not secret:
            raise ValueError("MCPLATCH_APPROVAL_SECRET must be configured to issue approval challenges")
        ttl = ttl_s if ttl_s is not None else self.settings.approval_ttl_s
        challenge_id = f"chg_{uuid.uuid4().hex[:12]}"
        nonce = secrets.token_hex(16)
        expires_at = round(time.time() + ttl, 3)
        args_hash = canonical_json_sha256(arguments)
        prompt_hash = hashlib.sha256(raw_prompt.encode("utf-8")).hexdigest()
        resolved_meta = {k: dict(v) for k, v in (values_from_results or {}).items()}
        from_results_ids = {k: str(v.get("result_id", "")) for k, v in resolved_meta.items()}
        from_results_hash = canonical_json_sha256(from_results_ids)

        binding = (
            f"{challenge_id}|{nonce}|{expires_at}|{tool_name}|{args_hash}|{prompt_hash}|"
            f"{tool_source}|{server_url}|{tool_def_sha256}|{approver_id}|{from_results_hash}"
        ).encode("utf-8")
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
            tool_source=tool_source,
            server_url=server_url,
            tool_def_sha256=tool_def_sha256,
            approver_id=approver_id,
            from_results_sha256=from_results_hash,
            values_from_results=resolved_meta,
        )
        with self._approval_lock:
            self._pending_challenges[token] = challenge
        return challenge

    def revoke_approvals_for_source(self, source: str) -> int:
        """Cancel all pending approvals tied to a server when that server changes or disconnects (R4)."""
        with self._approval_lock:
            to_drop = [tok for tok, chg in self._pending_challenges.items() if chg.tool_source == source]
            for tok in to_drop:
                self._pending_challenges.pop(tok, None)
            return len(to_drop)

    def _consume_approval_locked(
        self,
        provided_token: str | None,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        raw_prompt: str,
        tool_source: str = "",
        server_url: str = "",
        tool_def_sha256: str = "",
        from_results: dict[str, str] | None = None,
    ) -> ApprovalChallenge | None:
        """Verify and consume a single-use, action-, server-, and result-source-bound token under lock (N7, R4, A8)."""
        secret = self.settings.approval_secret
        if not secret or not provided_token:
            return None
        tok = provided_token.strip()
        with self._approval_lock:
            challenge = self._pending_challenges.get(tok)
            if challenge is None:
                return None
            if challenge.nonce in self._consumed_nonces:
                return None
            if time.time() > challenge.expires_at:
                self._pending_challenges.pop(tok, None)
                return None

            args_hash = canonical_json_sha256(arguments)
            prompt_hash = hashlib.sha256(raw_prompt.encode("utf-8")).hexdigest()
            from_results_hash = canonical_json_sha256(dict(from_results or {}))
            if (
                challenge.tool_name != tool_name
                or challenge.arguments_sha256 != args_hash
                or challenge.prompt_sha256 != prompt_hash
                or challenge.tool_source != tool_source
                or challenge.server_url != server_url
                or challenge.tool_def_sha256 != tool_def_sha256
                or challenge.from_results_sha256 != from_results_hash
            ):
                return None

            binding = (
                f"{challenge.challenge_id}|{challenge.nonce}|{challenge.expires_at}|"
                f"{tool_name}|{args_hash}|{prompt_hash}|"
                f"{challenge.tool_source}|{challenge.server_url}|{challenge.tool_def_sha256}|"
                f"{challenge.approver_id}|{from_results_hash}"
            ).encode("utf-8")
            expected_sig = hmac.new(secret.encode("utf-8"), binding, hashlib.sha256).hexdigest()
            expected_token = f"{challenge.challenge_id}.{expected_sig}"
            if not const_eq_utf8(tok, expected_token):
                return None

            self._consumed_nonces.add(challenge.nonce)
            self._pending_challenges.pop(tok, None)
            return challenge

    def consume_approval_token(
        self,
        provided_token: str | None,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        raw_prompt: str,
        tool_source: str = "",
        server_url: str = "",
        tool_def_sha256: str = "",
        from_results: dict[str, str] | None = None,
    ) -> bool:
        """Verify and consume a single-use, action-bound, non-expired approval token."""
        return (
            self._consume_approval_locked(
                provided_token,
                tool_name=tool_name,
                arguments=arguments,
                raw_prompt=raw_prompt,
                tool_source=tool_source,
                server_url=server_url,
                tool_def_sha256=tool_def_sha256,
                from_results=from_results,
            )
            is not None
        )

    def evaluate_tool_risk(
        self,
        tool: ToolDefinition,
        *,
        arguments: dict[str, Any],
        raw_prompt: str,
        human_approved: bool = False,
        approval_token: str | None = None,
        tool_source: str = "",
        server_url: str = "",
        tool_def_sha256: str = "",
        from_results: dict[str, str] | None = None,
        cross_server_result: bool = False,
        force_approval_reason: str | None = None,
    ) -> PolicyDecision:
        """Decide ALLOW / REQUIRE_APPROVAL / BLOCK from MCP risk metadata, cross-server result transfer, System 1 escalation, & single-use approval."""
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

        if not is_mutating and not cross_server_result and not force_approval_reason:
            return PolicyDecision(verdict="ALLOW", sanitized_prompt="")

        if is_mutating and self.policy_mode == "read_only_audit":
            return PolicyDecision(
                verdict="BLOCK",
                sanitized_prompt="",
                violations=(f"Tool '{tool.name}' (risk={tool.risk_class}) blocked in read_only_audit mode",),
            )

        if is_mutating and self.policy_mode == "strict_airgapped" and tool.risk_class == "DESTRUCTIVE":
            return PolicyDecision(
                verdict="BLOCK",
                sanitized_prompt="",
                violations=(f"Destructive tool '{tool.name}' permanently blocked in strict_airgapped mode",),
            )

        if force_approval_reason or cross_server_result or is_high_risk or self.policy_mode == "strict_airgapped":
            if human_approved:
                consumed = self._consume_approval_locked(
                    approval_token,
                    tool_name=tool.name,
                    arguments=arguments,
                    raw_prompt=raw_prompt,
                    tool_source=tool_source,
                    server_url=server_url,
                    tool_def_sha256=tool_def_sha256,
                    from_results=from_results,
                )
                if consumed is not None:
                    return PolicyDecision(
                        verdict="ALLOW",
                        sanitized_prompt="",
                        approver_id=consumed.approver_id,
                        approval_id=consumed.challenge_id,
                    )
            if force_approval_reason and not is_mutating:
                reason = force_approval_reason
            elif cross_server_result and not is_mutating:
                reason = f"Sending a value from another server to '{tool.name}' requires a valid single-use action-bound X-MCPLatch-Approval-Token"
            else:
                reason = f"Tool '{tool.name}' (risk={tool.risk_class}) requires a valid single-use action-bound X-MCPLatch-Approval-Token"
            return PolicyDecision(
                verdict="REQUIRE_APPROVAL",
                sanitized_prompt="",
                violations=(reason,),
                requires_human_approval=True,
            )

        return PolicyDecision(verdict="ALLOW", sanitized_prompt="")

    def _build_signed_receipt(
        self,
        *,
        seq: int,
        prev_hash: str,
        model_id: str,
        raw_prompt: str,
        tool_name: str | None,
        arguments: dict[str, Any] | None,
        executed: ExecutionStatus,
        verdict: Verdict,
        abstained: bool,
        violations: tuple[str, ...] = (),
        redactions: tuple[str, ...] = (),
        approver_id: str | None = None,
        approval_id: str | None = None,
        tool_source: str | None = None,
        values_from_results: dict[str, str] | None = None,
        system1_audit: dict[str, Any] | None = None,
    ) -> AuditReceipt:
        prompt_hash = hashlib.sha256(raw_prompt.encode("utf-8")).hexdigest()
        args_hash = canonical_json_sha256(arguments or {})
        vfr_map = dict(values_from_results or {})
        base_fields: dict[str, Any] = {
            "seq": seq,
            "prev_hash": prev_hash,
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
            "approver_id": approver_id,
            "approval_id": approval_id,
            "tool_source": tool_source,
            "values_from_results": vfr_map,
        }
        if system1_audit is not None:
            base_fields["system1_audit"] = dict(system1_audit)
        sig = hmac.new(
            self._signing_secret.encode("utf-8"),
            _canonical_receipt_payload(base_fields),
            hashlib.sha256,
        ).hexdigest()
        return AuditReceipt(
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
            approver_id=approver_id,
            approval_id=approval_id,
            tool_source=tool_source,
            values_from_results=vfr_map,
            system1_audit=dict(system1_audit) if system1_audit is not None else None,
        )

    def _validate_ledger_against_head(
        self,
        *,
        disk_seq: int,
        disk_hash: str,
        last_entry: dict[str, Any] | None,
        head_path: Path,
        label: str = "signed head",
    ) -> None:
        head = self._load_and_verify_head(head_path)
        head_seq = int(head["seq"])
        head_hash = str(head["head_hash"])
        if disk_seq < head_seq:
            raise LedgerIntegrityError(
                f"Audit ledger truncated: disk seq={disk_seq} is behind {label} seq={head_seq}"
            )
        if disk_seq == head_seq and disk_hash != head_hash:
            raise LedgerIntegrityError(
                f"Audit ledger tail tampered: disk hash does not match {label} at seq={head_seq}"
            )
        if disk_seq == head_seq + 1:
            if last_entry is None or last_entry.get("prev_hash") != head_hash:
                raise LedgerIntegrityError(
                    f"Audit ledger entry at seq={disk_seq} does not chain from {label} seq={head_seq}"
                )
        elif disk_seq > head_seq + 1:
            raise LedgerIntegrityError(
                f"Audit ledger ahead of {label} by more than 1 entry (disk={disk_seq}, head={head_seq})"
            )

    def sign_receipt(
        self,
        *,
        model_id: str,
        raw_prompt: str,
        tool_name: str | None,
        arguments: dict[str, Any] | None,
        executed: ExecutionStatus,
        verdict: Verdict,
        abstained: bool,
        violations: tuple[str, ...] = (),
        redactions: tuple[str, ...] = (),
        persist: bool = True,
        approver_id: str | None = None,
        approval_id: str | None = None,
        tool_source: str | None = None,
        values_from_results: dict[str, str] | None = None,
        system1_audit: dict[str, Any] | None = None,
    ) -> AuditReceipt:
        if not persist:
            with _get_ledger_thread_lock(self.audit_log_path):
                receipt = self._build_signed_receipt(
                    seq=self._seq + 1,
                    prev_hash=self._last_hash,
                    model_id=model_id,
                    raw_prompt=raw_prompt,
                    tool_name=tool_name,
                    arguments=arguments,
                    executed=executed,
                    verdict=verdict,
                    abstained=abstained,
                    violations=violations,
                    redactions=redactions,
                    approver_id=approver_id,
                    approval_id=approval_id,
                    tool_source=tool_source,
                    values_from_results=values_from_results,
                    system1_audit=system1_audit,
                )
                self._seq = receipt.seq
                self._last_hash = _receipt_chain_hash(receipt.to_dict())
                return receipt

        with _acquire_ledger_locks(self.audit_log_path):
            disk_seq, disk_hash, last_entry = _read_last_ledger_entry(self.audit_log_path)
            head_path = ledger_head_path(self.audit_log_path)
            mirror_path = self.settings.ledger_head_mirror_path

            if mirror_path is not None and mirror_path.exists():
                self._validate_ledger_against_head(
                    disk_seq=disk_seq,
                    disk_hash=disk_hash,
                    last_entry=last_entry,
                    head_path=mirror_path,
                    label="mirror signed head",
                )

            if head_path.exists():
                self._validate_ledger_against_head(
                    disk_seq=disk_seq,
                    disk_hash=disk_hash,
                    last_entry=last_entry,
                    head_path=head_path,
                    label="signed head",
                )
            elif disk_seq > 0:
                raise LedgerIntegrityError(
                    "Existing ledger has no signed head; run 'mcplatch init-ledger-head --ledger <path>' explicitly"
                )

            receipt = self._build_signed_receipt(
                seq=disk_seq + 1,
                prev_hash=disk_hash,
                model_id=model_id,
                raw_prompt=raw_prompt,
                tool_name=tool_name,
                arguments=arguments,
                executed=executed,
                verdict=verdict,
                abstained=abstained,
                violations=violations,
                redactions=redactions,
                approver_id=approver_id,
                approval_id=approval_id,
                tool_source=tool_source,
                values_from_results=values_from_results,
                system1_audit=system1_audit,
            )
            receipt_dict = receipt.to_dict()
            new_hash = _receipt_chain_hash(receipt_dict)
            with self.audit_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(receipt_dict, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            new_head = self._sign_head(seq=receipt.seq, head_hash=new_hash)
            self._write_head_atomic(head_path, new_head)
            if mirror_path is not None:
                self._write_head_atomic(mirror_path, new_head)
            self._seq = receipt.seq
            self._last_hash = new_hash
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
        return const_eq_utf8(provided_sig, expected)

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

    def _verify_receipts_against_head(
        self,
        receipts: list[dict[str, Any]],
        *,
        head_path: Path,
        label: str,
    ) -> tuple[bool, list[str]]:
        try:
            head = self._load_and_verify_head(head_path)
        except LedgerIntegrityError as exc:
            return False, [str(exc)]

        head_seq = int(head["seq"])
        head_hash = str(head["head_hash"])
        if len(receipts) < head_seq:
            return False, [
                f"Audit ledger truncated: {len(receipts)} entries present, {label} expects seq={head_seq}"
            ]
        if len(receipts) > head_seq + 1:
            return False, [
                f"Audit ledger is more than 1 entry ahead of {label} (entries={len(receipts)}, head seq={head_seq})"
            ]
        anchored = receipts[head_seq - 1]
        if anchored.get("seq") != head_seq:
            return False, [
                f"{label} mismatch: expected seq={head_seq} at entry {head_seq}, got {anchored.get('seq')}"
            ]
        if _receipt_chain_hash(anchored) != head_hash:
            return False, [f"{label} hash mismatch at seq={head_seq}"]
        return True, []

    def verify_ledger_head(self, receipts: list[dict[str, Any]], *, ledger_path: Path) -> tuple[bool, list[str]]:
        """Verify receipts against the local signed head AND external mirror head (when configured)."""
        errors: list[str] = []
        head_path = ledger_head_path(ledger_path)
        mirror_path = self.settings.ledger_head_mirror_path

        if not head_path.exists():
            if receipts:
                errors.append(
                    f"Missing signed ledger head '{head_path}'; run 'mcplatch init-ledger-head --ledger {ledger_path}' for a legacy ledger"
                )
        else:
            _, local_errors = self._verify_receipts_against_head(
                receipts, head_path=head_path, label="signed head"
            )
            errors.extend(local_errors)

        if mirror_path is not None and mirror_path.exists():
            _, mirror_errors = self._verify_receipts_against_head(
                receipts, head_path=mirror_path, label="mirror signed head"
            )
            errors.extend(mirror_errors)
        elif mirror_path is not None and receipts:
            errors.append(f"Missing mirror signed ledger head '{mirror_path}'")

        return len(errors) == 0, errors

    def verify_ledger_file(self, ledger_path: Path) -> tuple[bool, list[str]]:
        """Verify BOTH the full hash-chain/HMAC signatures AND local/mirror signed heads."""
        mirror_path = self.settings.ledger_head_mirror_path
        if not ledger_path.is_file():
            if mirror_path is not None and mirror_path.exists():
                try:
                    head = self._load_and_verify_head(mirror_path)
                    return False, [
                        f"Audit ledger missing/deleted while mirror head '{mirror_path}' requires seq={head['seq']}"
                    ]
                except LedgerIntegrityError as exc:
                    return False, [f"Ledger not found: {ledger_path}", str(exc)]
            return False, [f"Ledger not found: {ledger_path}"]
        try:
            receipts = [
                json.loads(ln)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
        except (OSError, json.JSONDecodeError) as exc:
            return False, [f"Failed to parse ledger '{ledger_path}': {exc}"]

        chain_ok, chain_errors = self.verify_ledger_chain(receipts)
        head_ok, head_errors = self.verify_ledger_head(receipts, ledger_path=ledger_path)
        all_errors = [*chain_errors, *head_errors]
        return (chain_ok and head_ok), all_errors

    def init_ledger_head(self, ledger_path: Path) -> dict[str, Any]:
        """Explicit one-time initializer creating a signed head for a valid pre-existing ledger."""
        with _acquire_ledger_locks(ledger_path):
            head_path = ledger_head_path(ledger_path)
            mirror_path = self.settings.ledger_head_mirror_path
            if head_path.exists():
                raise LedgerIntegrityError(f"Signed ledger head already exists at '{head_path}'")
            if mirror_path is not None and mirror_path.exists():
                raise LedgerIntegrityError(f"Mirror signed ledger head already exists at '{mirror_path}'")
            if not ledger_path.is_file():
                raise LedgerIntegrityError(f"Ledger not found: '{ledger_path}'")
            try:
                receipts = [
                    json.loads(ln)
                    for ln in ledger_path.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
            except (OSError, json.JSONDecodeError) as exc:
                raise LedgerIntegrityError(f"Failed to parse ledger '{ledger_path}': {exc}") from exc
            if not receipts:
                raise LedgerIntegrityError(f"Ledger '{ledger_path}' is empty; nothing to anchor")
            ok, errors = self.verify_ledger_chain(receipts)
            if not ok:
                raise LedgerIntegrityError(f"Cannot initialize head for invalid ledger: {'; '.join(errors)}")
            tip = receipts[-1]
            head = self._sign_head(seq=int(tip["seq"]), head_hash=_receipt_chain_hash(tip))
            self._write_head_atomic(head_path, head)
            if mirror_path is not None:
                self._write_head_atomic(mirror_path, head)
            return head
