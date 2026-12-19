#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_PYTHON=3.11
install_env() {
    local dest=$1 spec=$2
    shift 2
    if [[ ! -x "$dest/bin/python" ]]; then uv venv --python 3.11 "$dest"; fi
    uv pip install --python "$dest/bin/python" -r "deploy/$spec.txt" "$@"
}
install_env .venv-learn learn --index https://download.pytorch.org/whl/cu121
if [[ "${1:-all}" == all ]]; then
    install_env .venv render
fi
