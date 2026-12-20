"""Create and load the private `.env` settings file."""

from __future__ import annotations

import os
import secrets
import stat
import sys
from pathlib import Path

from mcplatch.config import ConfigurationError

_TEMPLATE = """\
# Private MCPLatch settings. Never commit or share this file.
# Every setting is explained in https://github.com/abhishekaryan23/mcplatch/blob/main/docs/configuration.md

# The agent or app sends this key.
MCPLATCH_API_KEY={api_key}
# Only the person who approves actions gets this key. Never give it to the agent.
MCPLATCH_APPROVER_KEY={approver_key}
# Used inside MCPLatch to sign approvals and the log. Back up the signing key.
MCPLATCH_APPROVAL_SECRET={approval_secret}
MCPLATCH_SIGNING_KEY={signing_key}
MCPLATCH_STRICT_SIGNING=true

# Your local model (Ollama's address by default).
MCPLATCH_BACKEND_URL=http://127.0.0.1:11434/v1
MCPLATCH_BACKEND_MODEL=qwen3.5:4b

# Set to true if your MCP servers run on this computer or on your private network.
MCPLATCH_ALLOW_LOCALHOST_MCP=false
MCPLATCH_ALLOW_PRIVATE_LAN_MCP=false

# Tools you have checked are read-only, as server:tool,server:tool
MCPLATCH_TRUSTED_READ_TOOLS=
# JSON list of the IDs your tools may use, such as ["PUMP-01", "PUMP-07"]
MCPLATCH_ASSET_REGISTRY_PATH=
"""


def create_env_file(path: Path) -> bool:
    """Write a settings file with new random keys, readable only by its owner.

    Returns False, and changes nothing, if the path already exists.
    """
    content = _TEMPLATE.format(
        api_key=secrets.token_hex(32),
        approver_key=secrets.token_hex(32),
        approval_secret=secrets.token_hex(32),
        signing_key=secrets.token_hex(32),
    )
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return False
    except OSError as exc:
        raise ConfigurationError(f"Could not create {path}: {exc.strerror}") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(content)
    return True


def load_env_file(path: Path) -> None:
    """Load MCPLATCH_* settings from a file. Variables that are already set win."""
    try:
        text = path.read_text(encoding="utf-8")
        mode = path.stat().st_mode
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigurationError(f"Could not read settings file {path}. Create one with: mcplatch init") from exc
    if os.name == "posix" and mode & (stat.S_IRWXG | stat.S_IRWXO):
        print(f"Warning: other users may be able to read {path}. Run: chmod 600 {path}", file=sys.stderr)
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip().removeprefix("export ").lstrip()
        if not line or line.startswith("#"):
            continue
        name, separator, value = line.partition("=")
        if not separator:
            raise ConfigurationError(f"{path} line {number} is not in the form NAME=value")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name.startswith("MCPLATCH_"):
            os.environ.setdefault(name, value)
