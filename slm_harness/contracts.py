"""Pure immutable domain contracts and explicit exceptions for SLM-Harness 3.0."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

RiskClass = Literal["READ", "SAFE_WRITE", "CHANGE", "HIGH_IMPACT", "DESTRUCTIVE"]
Verdict = Literal["ALLOW", "ABSTAIN", "REQUIRE_APPROVAL", "BLOCK"]


class HarnessError(Exception):
    """Base domain exception for SLM-Harness 3.0."""


class SchemaValidationError(HarnessError):
    """Raised when a model's tool arguments fail strict JSON Schema validation."""


class ToolSecurityError(HarnessError):
    """Raised on SSRF, redirect, or unsafe MCP endpoint violations."""


class SealedSuiteTamperError(HarnessError):
    """Raised when a sealed outcome test suite fails SHA-256 or HMAC-SHA256 verification."""


class BackendError(HarnessError):
    """Raised when the local inference backend is unreachable or returns an invalid payload."""


@dataclass(frozen=True)
class ToolDefinition:
    """Risk-annotated MCP / OpenAI tool descriptor."""

    name: str
    description: str
    json_schema: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    source: str = "built-in"
    is_read_only: bool = True
    risk_class: RiskClass = "READ"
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
    """Authoritative list of site/plant/fleet asset IDs for deterministic grounding."""

    asset_ids: frozenset[str] = field(default_factory=frozenset)
    case_sensitive: bool = False

    def contains(self, value: str) -> bool:
        if not self.asset_ids:
            return True
        if self.case_sensitive:
            return value in self.asset_ids
        lowered = value.lower()
        return any(a.lower() == lowered for a in self.asset_ids)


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


@dataclass(frozen=True)
class AuditReceipt:
    """Cryptographically signed, append-only WORM audit receipt."""

    receipt_id: str
    timestamp_utc: str
    policy_mode: str
    model_id: str
    prompt_sha256: str
    tool_name: str | None
    verdict: Verdict
    abstained: bool
    violations: tuple[str, ...]
    redactions: tuple[str, ...]
    is_mock: bool
    key_id: str
    signature_alg: str
    signature: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
