#!/usr/bin/env bash
# Start MCPLatch with the settings in .env. Extra options go to `mcplatch serve`.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/mcplatch ] || [ ! -f .env ]; then
  echo "Run ./setup.sh first." >&2
  exit 1
fi

set -a
# shellcheck disable=SC1091
source ./.env
set +a
exec .venv/bin/mcplatch serve "$@"
