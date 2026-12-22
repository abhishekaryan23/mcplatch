"""Single Source of Truth for MCPLatch configuration (env-validated, fail-fast)."""

from __future__ import annotations

import hmac
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

PolicyMode = Literal["read_only_audit", "gated_edge_ops", "strict_airgapped"]
System1Mode = Literal["off", "advise", "escalate", "veto"]

VALID_POLICY_MODES: frozenset[str] = frozenset({"read_only_audit", "gated_edge_ops", "strict_airgapped"})
VALID_SYSTEM1_MODES: frozenset[str] = frozenset({"off", "advise", "escalate", "veto"})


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
            raise ConfigurationError(f"Malformed MCPLATCH_KEYRING entry (expected 'key_id:secret'): '{item}'")
        kid, secret = item.split(":", 1)
        kid, secret = kid.strip(), secret.strip()
        if not kid or not secret:
            raise ConfigurationError("MCPLATCH_KEYRING entries must have non-empty key_id and secret")
        ring[kid] = secret
    return ring


def _const_eq_utf8(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def _parse_approver_keys(raw: str | None) -> dict[str, str]:
    """Parse comma-separated 'approver_id:key' pairs from MCPLATCH_APPROVER_KEYS."""
    if not raw or not raw.strip():
        return {}
    keys: dict[str, str] = {}
    for entry in raw.split(","):
        item = entry.strip()
        if not item:
            continue
        if ":" not in item:
            raise ConfigurationError(f"Malformed MCPLATCH_APPROVER_KEYS entry (expected 'id:key'): '{item}'")
        aid, secret = item.split(":", 1)
        aid, secret = aid.strip(), secret.strip()
        if not aid or not secret:
            raise ConfigurationError("MCPLATCH_APPROVER_KEYS entries must have non-empty id and key")
        keys[aid] = secret
    return keys


def _parse_csv_set(raw: str | None, *, lower: bool = True) -> frozenset[str]:
    if not raw or not raw.strip():
        return frozenset()
    items = set()
    for entry in raw.split(","):
        val = entry.strip()
        if val:
            items.add(val.lower() if lower else val)
    return frozenset(items)


def _parse_trusted_read_tools(raw: str | None) -> frozenset[str]:
    if not raw or not raw.strip():
        return frozenset()
    pinned: set[str] = set()
    for entry in raw.split(","):
        item = entry.strip()
        if not item:
            continue
        if ":" not in item:
            raise ConfigurationError(f"Malformed MCPLATCH_TRUSTED_READ_TOOLS entry (expected 'server:tool'): '{item}'")
        server, tool = item.split(":", 1)
        server, tool = server.strip(), tool.strip()
        if not server or not tool:
            raise ConfigurationError("MCPLATCH_TRUSTED_READ_TOOLS entries must have non-empty server and tool names")
        pinned.add(f"{server}:{tool}")
    return frozenset(pinned)


def load_asset_ids_from_file(path: Path) -> frozenset[str]:
    """Load and strictly validate a JSON list of registered asset IDs from disk."""
    if not path.is_file():
        raise ConfigurationError(f"MCPLATCH_ASSET_REGISTRY_PATH file does not exist: '{path}'")
    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"Failed to read MCPLATCH_ASSET_REGISTRY_PATH '{path}': {exc}") from exc
    if not isinstance(data, list):
        raise ConfigurationError(f"MCPLATCH_ASSET_REGISTRY_PATH '{path}' must contain a JSON list of strings")
    assets: set[str] = set()
    for item in data:
        if not isinstance(item, str):
            raise ConfigurationError(f"MCPLATCH_ASSET_REGISTRY_PATH '{path}' must contain only string asset IDs")
        cleaned = item.strip()
        if cleaned:
            assets.add(cleaned)
    if not assets:
        raise ConfigurationError(f"MCPLATCH_ASSET_REGISTRY_PATH '{path}' must contain at least one asset ID")
    return frozenset(assets)


@dataclass(frozen=True)
class EdgeSettings:
    """Validated runtime configuration for the MCPLatch edge sidecar."""

    backend_url: str = "http://127.0.0.1:11434/v1"
    backend_model: str = "qwen3.5:4b"
    policy_mode: PolicyMode = "gated_edge_ops"
    signing_key: str | None = None
    key_id: str = "k1"
    keyring: dict[str, str] = field(default_factory=dict)
    strict_signing: bool = False
    approval_secret: str | None = None
    approval_ttl_s: int = 60
    result_ttl_s: int = 600
    api_key: str | None = None
    approver_key: str | None = None
    approver_keys: dict[str, str] = field(default_factory=dict)
    allowed_hosts: frozenset[str] = field(default_factory=frozenset)
    allowed_origins: frozenset[str] = field(default_factory=frozenset)
    trusted_read_tools: frozenset[str] = field(default_factory=frozenset)
    asset_registry_path: Path | None = None
    allow_empty_asset_registry: bool = False
    audit_log_path: Path = Path("data/audit_receipts.jsonl")
    ledger_head_mirror_path: Path | None = None
    rate_limit_rpm: int = 120
    max_prompt_chars: int = 16_384

    def all_approver_keys(self) -> dict[str, str]:
        """Return effective approver map; MCPLATCH_APPROVER_KEY maps to 'default'."""
        merged: dict[str, str] = {}
        if self.approver_key:
            merged["default"] = self.approver_key
        for aid, secret in self.approver_keys.items():
            merged[aid] = secret
        return merged

    def resolve_approver_id(self, provided_key: str | None) -> str | None:
        if not provided_key:
            return None
        candidate = provided_key.strip()
        if not candidate:
            return None
        matched: str | None = None
        for aid, secret in self.all_approver_keys().items():
            if _const_eq_utf8(candidate, secret):
                matched = aid
        return matched
    allow_localhost_mcp: bool = False
    allow_private_lan_mcp: bool = False
    backend_timeout_s: float = 30.0
    max_retries: int = 2
    system1_mode: System1Mode = "off"
    system1_model: str | None = None
    system1_url: str | None = None
    system1_threshold: float = 0.60
    system1_route_tools: bool = False
    system1_top_k: int = 5
    system1_timeout_s: float = 5.0

    def validate(self) -> "EdgeSettings":
        if self.policy_mode not in VALID_POLICY_MODES:
            raise ConfigurationError(
                f"Invalid policy_mode '{self.policy_mode}'; expected one of {sorted(VALID_POLICY_MODES)}"
            )
        if self.strict_signing and not (self.signing_key and len(self.signing_key.strip()) >= 16):
            raise ConfigurationError(
                "MCPLATCH_SIGNING_KEY (>= 16 chars) is required when strict_signing=True"
            )
        if self.api_key:
            for aid, secret in self.all_approver_keys().items():
                if _const_eq_utf8(secret, self.api_key):
                    raise ConfigurationError(
                        f"Approver key '{aid}' must differ from MCPLATCH_API_KEY"
                    )
        if self.asset_registry_path is not None:
            load_asset_ids_from_file(self.asset_registry_path)
        if not self.key_id.strip():
            raise ConfigurationError("key_id must be a non-empty string")
        if self.rate_limit_rpm < 0:
            raise ConfigurationError("rate_limit_rpm must be >= 0")
        if self.max_prompt_chars < 256:
            raise ConfigurationError("max_prompt_chars must be >= 256")
        if self.approval_ttl_s <= 0:
            raise ConfigurationError("approval_ttl_s must be > 0")
        if self.result_ttl_s <= 0:
            raise ConfigurationError("result_ttl_s must be > 0")
        if self.backend_timeout_s <= 0:
            raise ConfigurationError("backend_timeout_s must be > 0")
        if self.system1_mode not in VALID_SYSTEM1_MODES:
            raise ConfigurationError(
                f"Invalid system1_mode '{self.system1_mode}'; expected one of {sorted(VALID_SYSTEM1_MODES)}"
            )
        if not (0.0 < self.system1_threshold < 1.0):
            raise ConfigurationError("system1_threshold must be strictly between 0.0 and 1.0")
        if self.system1_top_k < 1:
            raise ConfigurationError("system1_top_k must be >= 1")
        if self.system1_timeout_s <= 0:
            raise ConfigurationError("system1_timeout_s must be > 0")
        return self

    @classmethod
    def from_env(cls, *, strict_signing: bool | None = None) -> "EdgeSettings":
        env_strict = os.environ.get("MCPLATCH_STRICT_SIGNING", "").lower() in ("1", "true", "yes")
        resolved_strict = env_strict if strict_signing is None else strict_signing
        mode = os.environ.get("MCPLATCH_POLICY_MODE", "gated_edge_ops").strip()
        raw_result_ttl = os.environ.get("MCPLATCH_RESULT_TTL_S", "600").strip()
        try:
            result_ttl_s = int(raw_result_ttl)
        except ValueError as exc:
            raise ConfigurationError(f"Invalid MCPLATCH_RESULT_TTL_S '{raw_result_ttl}': must be an integer > 0") from exc
        raw_s1_thresh = os.environ.get("MCPLATCH_SYSTEM1_THRESHOLD", "0.60").strip()
        try:
            system1_threshold = float(raw_s1_thresh)
        except ValueError as exc:
            raise ConfigurationError(f"Invalid MCPLATCH_SYSTEM1_THRESHOLD '{raw_s1_thresh}'") from exc
        raw_s1_topk = os.environ.get("MCPLATCH_SYSTEM1_TOP_K", "5").strip()
        try:
            system1_top_k = int(raw_s1_topk)
        except ValueError as exc:
            raise ConfigurationError(f"Invalid MCPLATCH_SYSTEM1_TOP_K '{raw_s1_topk}'") from exc
        raw_s1_timeout = os.environ.get("MCPLATCH_SYSTEM1_TIMEOUT_S", "5.0").strip()
        try:
            system1_timeout_s = float(raw_s1_timeout)
        except ValueError as exc:
            raise ConfigurationError(f"Invalid MCPLATCH_SYSTEM1_TIMEOUT_S '{raw_s1_timeout}'") from exc
        s1_mode = os.environ.get("MCPLATCH_SYSTEM1_MODE", "off").strip().lower()
        settings = cls(
            backend_url=os.environ.get("MCPLATCH_BACKEND_URL", "http://127.0.0.1:11434/v1").strip(),
            backend_model=os.environ.get("MCPLATCH_BACKEND_MODEL", "qwen3.5:4b").strip(),
            policy_mode=mode,  # type: ignore[arg-type]
            signing_key=os.environ.get("MCPLATCH_SIGNING_KEY") or None,
            key_id=os.environ.get("MCPLATCH_KEY_ID", "k1").strip(),
            keyring=_parse_keyring(os.environ.get("MCPLATCH_KEYRING")),
            strict_signing=resolved_strict,
            approval_secret=os.environ.get("MCPLATCH_APPROVAL_SECRET") or None,
            approval_ttl_s=int(os.environ.get("MCPLATCH_APPROVAL_TTL_S", "60")),
            result_ttl_s=result_ttl_s,
            api_key=os.environ.get("MCPLATCH_API_KEY") or None,
            approver_key=os.environ.get("MCPLATCH_APPROVER_KEY") or None,
            approver_keys=_parse_approver_keys(os.environ.get("MCPLATCH_APPROVER_KEYS")),
            allowed_hosts=_parse_csv_set(os.environ.get("MCPLATCH_ALLOWED_HOSTS"), lower=True),
            allowed_origins=_parse_csv_set(os.environ.get("MCPLATCH_ALLOWED_ORIGINS"), lower=True),
            trusted_read_tools=_parse_trusted_read_tools(os.environ.get("MCPLATCH_TRUSTED_READ_TOOLS")),
            asset_registry_path=(
                Path(os.environ["MCPLATCH_ASSET_REGISTRY_PATH"].strip())
                if os.environ.get("MCPLATCH_ASSET_REGISTRY_PATH", "").strip()
                else None
            ),
            allow_empty_asset_registry=os.environ.get("MCPLATCH_ALLOW_EMPTY_ASSET_REGISTRY", "false").lower() in ("1", "true", "yes"),
            audit_log_path=Path(os.environ.get("MCPLATCH_AUDIT_LOG_PATH", "data/audit_receipts.jsonl")),
            ledger_head_mirror_path=(
                Path(os.environ["MCPLATCH_LEDGER_HEAD_MIRROR_PATH"].strip())
                if os.environ.get("MCPLATCH_LEDGER_HEAD_MIRROR_PATH", "").strip()
                else None
            ),
            rate_limit_rpm=int(os.environ.get("MCPLATCH_RATE_LIMIT_RPM", "120")),
            max_prompt_chars=int(os.environ.get("MCPLATCH_MAX_PROMPT_CHARS", "16384")),
            allow_localhost_mcp=os.environ.get("MCPLATCH_ALLOW_LOCALHOST_MCP", "false").lower() in ("1", "true", "yes"),
            allow_private_lan_mcp=os.environ.get("MCPLATCH_ALLOW_PRIVATE_LAN_MCP", "false").lower() in ("1", "true", "yes"),
            system1_mode=s1_mode,  # type: ignore[arg-type]
            system1_model=os.environ.get("MCPLATCH_SYSTEM1_MODEL") or None,
            system1_url=os.environ.get("MCPLATCH_SYSTEM1_URL") or None,
            system1_threshold=system1_threshold,
            system1_route_tools=os.environ.get("MCPLATCH_SYSTEM1_ROUTE_TOOLS", "false").lower() in ("1", "true", "yes"),
            system1_top_k=system1_top_k,
            system1_timeout_s=system1_timeout_s,
        )
        return settings.validate()
