#!/usr/bin/env bash
set -euo pipefail
rs_server_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
if [[ ! -x "$rs_server_dir/.venv/bin/python" ]]; then
    printf '%s\n' 'Runtime missing: run uv sync --frozen in mcp_server.' >&2
    exit 1
fi
exec "$rs_server_dir/.venv/bin/python" -u -m rs_benchmark_mcp "$@"
