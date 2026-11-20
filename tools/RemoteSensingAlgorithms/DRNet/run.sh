#!/usr/bin/env bash
set -euo pipefail
drnet_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$drnet_root"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$drnet_root/.cache/matplotlib"
if [[ ! -x .venv/bin/python ]]; then
    printf '%s\n' 'DRNet environment is missing. Run scripts/install.sh first.' >&2
    exit 1
fi
exec .venv/bin/python -u -m drnet_tool.server "$@"
