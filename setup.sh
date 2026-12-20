#!/usr/bin/env bash
# Set up MCPLatch in this folder: install it and create private keys in .env.
# Safe to run again. It never changes an existing .env.
set -euo pipefail
cd "$(dirname "$0")"

find_python() {
  local candidate
  for candidate in "${PYTHON:-}" python3 python3.14 python3.13 python3.12 python3.11; do
    [ -n "$candidate" ] || continue
    if "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
      echo "$candidate"
      return
    fi
  done
  echo "MCPLatch needs Python 3.11 or newer. Install it from https://www.python.org/downloads/ and run this again." >&2
  return 1
}

if [ ! -x .venv/bin/mcplatch ]; then
  python=$(find_python)
  echo "Installing MCPLatch..."
  "$python" -m venv .venv
  .venv/bin/python -m pip install --quiet --disable-pip-version-check -e .
fi

if [ -e .env ]; then
  echo "Keeping your existing .env file."
else
  umask 077
  new_key() { .venv/bin/python -c 'import secrets; print(secrets.token_hex(32))'; }
  cat > .env <<EOF
# Private MCPLatch settings. Never commit or share this file.
# Every setting is explained in docs/configuration.md.

# The agent or app sends this key.
MCPLATCH_API_KEY=$(new_key)
# Only the person who approves actions gets this key. Never give it to the agent.
MCPLATCH_APPROVER_KEY=$(new_key)
# Used inside MCPLatch to sign approvals and the log. Back up the signing key.
MCPLATCH_APPROVAL_SECRET=$(new_key)
MCPLATCH_SIGNING_KEY=$(new_key)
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
EOF
  echo "Created .env with new private keys."
fi

echo "Done. Start MCPLatch with: ./start.sh"
