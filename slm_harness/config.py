"""Single Source of Truth for SLM-Harness 3.0 configuration (env-validated, fail-fast)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

PolicyMode = Literal["read_only_audit", "gated_edge_ops", "strict_airgapped"]

VALID_POLICY_MODES: frozenset[str] = frozenset({"read_only_audit", "gated_edge_ops", "strict_airgapped"})


class ConfigurationError(ValueError):
    """Raised immediately at startup when required configuration is missing or malformed."""


def _parse_keyring(raw: str | None) -> dict[str, str]:
    if not raw or not raw.strip():
        return {}
    ring: dict[str, str] = {}
    for entry in raw.split(","):
        item = entry.strip()
        if not item:
            continue
        if ":" not in item:
            raise ConfigurationError(f"Malformed SLM_HARNESS_KEYRING entry (expected 'key_id:secret'): '{item}'")
        kid, secret = item.split(":", 1)
        kid, secret = kid.strip(), secret.strip()
        if not kid or not secret:
            raise ConfigurationError("SLM_HARNESS_KEYRING entries must have non-empty key_id and secret")
        ring[kid] = secret
    return ring


@dataclass(frozen=True)
class EdgeSettings:
    """Validated runtime configuration for the SLM-Harness 3.0 edge sidecar."""

    backend_url: str = "http://127.0.0.1:11434/v1"
    backend_model: str = "qwen3.5:4b"
    policy_mode: PolicyMode = "gated_edge_ops"
    signing_key: str | None = None
    key_id: str = "k1"
    keyring: dict[str, str] = field(default_factory=dict)
    strict_signing: bool = False
    approval_secret: str | None = None
    approval_ttl_s: int = 60
    api_key: str | None = None
    audit_log_path: Path = Path("data/audit_receipts.jsonl")
    rate_limit_rpm: int = 120
    max_prompt_chars: int = 32_768
    allow_localhost_mcp: bool = False
    allow_private_lan_mcp: bool = False
    backend_timeout_s: float = 30.0
    max_retries: int = 2

    def validate(self) -> "EdgeSettings":
        if self.policy_mode not in VALID_POLICY_MODES:
            raise ConfigurationError(
                f"Invalid policy_mode '{self.policy_mode}'; expected one of {sorted(VALID_POLICY_MODES)}"
            )
        if self.strict_signing and not (self.signing_key and len(self.signing_key.strip()) >= 16):
            raise ConfigurationError(
                "SLM_HARNESS_SIGNING_KEY (>= 16 chars) is required when strict_signing=True"
            )
        if not self.key_id.strip():
            raise ConfigurationError("key_id must be a non-empty string")
        if self.rate_limit_rpm < 0:
            raise ConfigurationError("rate_limit_rpm must be >= 0")
        if self.max_prompt_chars < 256:
            raise ConfigurationError("max_prompt_chars must be >= 256")
        if self.approval_ttl_s <= 0:
            raise ConfigurationError("approval_ttl_s must be > 0")
        if self.backend_timeout_s <= 0:
            raise ConfigurationError("backend_timeout_s must be > 0")
        return self

    @classmethod
    def from_env(cls, *, strict_signing: bool | None = None) -> "EdgeSettings":
        env_strict = os.environ.get("SLM_HARNESS_STRICT_SIGNING", "").lower() in ("1", "true", "yes")
        resolved_strict = env_strict if strict_signing is None else strict_signing
        mode = os.environ.get("SLM_POLICY_MODE", "gated_edge_ops").strip()
        settings = cls(
            backend_url=os.environ.get("SLM_BACKEND_URL", "http://127.0.0.1:11434/v1").strip(),
            backend_model=os.environ.get("SLM_BACKEND_MODEL", "qwen3.5:4b").strip(),
            policy_mode=mode,  # type: ignore[arg-type]
            signing_key=os.environ.get("SLM_HARNESS_SIGNING_KEY") or None,
            key_id=os.environ.get("SLM_HARNESS_KEY_ID", "k1").strip(),
            keyring=_parse_keyring(os.environ.get("SLM_HARNESS_KEYRING")),
            strict_signing=resolved_strict,
            approval_secret=os.environ.get("SLM_HARNESS_APPROVAL_SECRET") or None,
            approval_ttl_s=int(os.environ.get("SLM_APPROVAL_TTL_S", "60")),
            api_key=os.environ.get("SLM_HARNESS_API_KEY") or None,
            audit_log_path=Path(os.environ.get("SLM_AUDIT_LOG_PATH", "data/audit_receipts.jsonl")),
            rate_limit_rpm=int(os.environ.get("SLM_RATE_LIMIT_RPM", "120")),
            max_prompt_chars=int(os.environ.get("SLM_MAX_PROMPT_CHARS", "32768")),
            allow_localhost_mcp=os.environ.get("SLM_ALLOW_LOCALHOST_MCP", "false").lower() in ("1", "true", "yes"),
            allow_private_lan_mcp=os.environ.get("SLM_ALLOW_PRIVATE_LAN_MCP", "false").lower() in ("1", "true", "yes"),
        )
        return settings.validate()
