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

.venv/bin/mcplatch init

echo "Done. Start MCPLatch with: ./start.sh"
