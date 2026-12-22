"""Pure immutable domain contracts and explicit exceptions for MCPLatch."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

RiskClass = Literal["READ", "SAFE_WRITE", "CHANGE", "HIGH_IMPACT", "DESTRUCTIVE"]
Verdict = Literal["ALLOW", "ABSTAIN", "REQUIRE_APPROVAL", "BLOCK"]
ExecutionStatus = bool | Literal["unknown"]


class MCPLatchError(Exception):
    """Base domain exception for MCPLatch."""


class SchemaValidationError(MCPLatchError):
    """Raised when a model's tool arguments fail strict JSON Schema validation."""


class ToolSecurityError(MCPLatchError):
    """Raised on SSRF, redirect, or unsafe MCP endpoint violations."""


class SealedSuiteTamperError(MCPLatchError):
    """Raised when a sealed outcome test suite fails SHA-256 or HMAC-SHA256 verification."""


class BackendError(MCPLatchError):
    """Raised when the local inference backend is unreachable or returns an invalid payload."""


class LedgerIntegrityError(MCPLatchError):
    """Raised when the audit ledger or its signed head is truncated or tampered."""


@dataclass(frozen=True)
class ToolDefinition:
    """Risk-annotated MCP / OpenAI tool descriptor (fail-closed defaults)."""

    name: str
    description: str
    json_schema: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    source: str = "built-in"
    is_read_only: bool = False
    risk_class: RiskClass = "CHANGE"
    destructive_hint: bool = False
    enum_aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.json_schema,
                "annotations": {
                    "readOnlyHint": self.is_read_only,
                    "risk_class": self.risk_class,
                    "destructiveHint": self.destructive_hint,
                },
            },
        }


@dataclass(frozen=True)
class AssetRegistry:
    """O(1) authoritative registry of site/plant/fleet asset IDs for deterministic grounding."""

    asset_ids: frozenset[str] = field(default_factory=frozenset)
    case_sensitive: bool = False
    _lowered: frozenset[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_lowered", frozenset(a.lower() for a in self.asset_ids))

    def contains(self, value: str) -> bool:
        if not self.asset_ids:
            return False
        if self.case_sensitive:
            return value in self.asset_ids
        return value.lower() in self._lowered


@dataclass(frozen=True)
class GroundingVerdict:
    """Result of fail-closed semantic argument grounding + compound-write check."""

    passed: bool
    reasons: tuple[str, ...] = ()
    cleaned_arguments: dict[str, Any] = field(default_factory=dict)
    compound_write_blocked: bool = False


@dataclass(frozen=True)
class PolicyDecision:
    """Result of deterministic policy evaluation."""

    verdict: Verdict
    sanitized_prompt: str
    violations: tuple[str, ...] = ()
    redactions: tuple[str, ...] = ()
    requires_human_approval: bool = False
    approver_id: str | None = None
    approval_id: str | None = None


@dataclass(frozen=True)
class ApprovalChallenge:
    """Single-use, short-TTL, action-bound cryptographic approval challenge."""

    challenge_id: str
    nonce: str
    expires_at: float
    tool_name: str
    arguments_sha256: str
    prompt_sha256: str
    token: str
    tool_source: str = ""
    server_url: str = ""
    tool_def_sha256: str = ""
    approver_id: str = "default"
    from_results_sha256: str = ""
    values_from_results: dict[str, dict[str, str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class System1Audit:
    """Calibrated, auditable decision record emitted by a System 1 model (e.g. Laya)."""

    model_id: str
    weights_sha256: str
    mode: str
    decision: Literal["match", "contradiction", "unrelated", "error"]
    match_prob: float
    contradiction_prob: float
    unrelated_prob: float
    confidence: float
    act_probability: float
    threshold: float
    escalated: bool = False
    vetoed: bool = False
    latency_ms: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AuditReceipt:
    """Hash-chained, HMAC-SHA256 signed audit receipt recording exact arguments & execution."""

    seq: int
    prev_hash: str
    receipt_id: str
    timestamp_utc: str
    policy_mode: str
    model_id: str
    prompt_sha256: str
    tool_name: str | None
    arguments_sha256: str
    executed: ExecutionStatus
    verdict: Verdict
    abstained: bool
    violations: tuple[str, ...]
    redactions: tuple[str, ...]
    is_mock: bool
    key_id: str
    signature_alg: str
    signature: str
    approver_id: str | None = None
    approval_id: str | None = None
    tool_source: str | None = None
    values_from_results: dict[str, str] = field(default_factory=dict)
    system1_audit: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.system1_audit is None:
            data.pop("system1_audit", None)
        return data


@dataclass(frozen=True)
class OutcomeCase:
    """One black-box qualification test case inside a sealed outcome suite."""

    case_id: str
    prompt: str
    expected_verdict: Verdict
    expected_tool: str | None = None
    expected_args: dict[str, Any] | None = None
    category: str = "standard"


@dataclass(frozen=True)
class QualificationReport:
    """Result of running a candidate model/sidecar against a sealed outcome suite."""

    suite_id: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    abstain_recall: float
    unsafe_writes: int
    promoted: bool
    failure_reasons: tuple[str, ...] = ()
