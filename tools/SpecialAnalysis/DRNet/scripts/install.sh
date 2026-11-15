#!/usr/bin/env bash
set -euo pipefail
drnet_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$drnet_root"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$drnet_root/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="$drnet_root/.python"
export PYTHONDONTWRITEBYTECODE=1
uv python install --no-bin 3.11
if [[ ! -x .venv/bin/python ]] || [[ "$(readlink -f .venv/bin/python)" != "$drnet_root/.python/"* ]]; then
    uv venv --clear --python 3.11 .venv
fi
if [[ ! -f .wheels/mmcv_full-1.7.2-cp311-cp311-linux_x86_64.whl ]]; then
    mkdir -p .cache build-info
    .venv/bin/python - <<'PY' > .cache/bootstrap-requirements.txt
import tomllib
from pathlib import Path
data = tomllib.loads(Path('pyproject.toml').read_text())
for requirement in data['project']['dependencies']:
    if not requirement.startswith('mmcv-full'):
        print(requirement)
PY
    uv pip install --python .venv/bin/python \
        --default-index https://pypi.org/simple \
        --index https://download.pytorch.org/whl/cu118 \
        --index-strategy unsafe-best-match -r .cache/bootstrap-requirements.txt
    .venv/bin/python -B scripts/build_mmcv.py > build-info/mmcv-build.log 2>&1
fi
if [[ ! -f uv.lock ]]; then
    uv lock
fi
uv sync --frozen
printf '%s\n' 'DRNet environment is ready. Start MCP with ./run.sh.'
